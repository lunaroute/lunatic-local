//! Persistent lightweight worker pool for TinyASR CPU kernels.
//! Workers sleep on a condvar when idle and wake with zero OS thread-creation overhead.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

thread_local! {
    static THREADS: Cell<usize> = const { Cell::new(1) };
    static IN_WORKER: Cell<bool> = const { Cell::new(false) };
}

pub fn with_threads<R>(threads: usize, body: impl FnOnce() -> R) -> R {
    let prev = THREADS.with(|t| t.replace(threads.max(1)));
    let res = body();
    THREADS.with(|t| t.set(prev));
    res
}

fn current_threads() -> usize {
    THREADS.with(Cell::get)
}

type JobFn = unsafe fn(*const (), usize);

struct Shared {
    epoch: usize,
    func: Option<JobFn>,
    ctx: *const (),
    total: usize,
    active_workers: usize,
}

unsafe impl Send for Shared {}

struct Pool {
    shared: Mutex<Shared>,
    cv_start: Condvar,
    done_lock: Mutex<()>,
    cv_done: Condvar,
    next: AtomicUsize,
    remaining: AtomicUsize,
    busy: AtomicBool,
    n_workers: usize,
}

unsafe impl Sync for Pool {}

impl Pool {
    fn new(n_workers: usize) -> Arc<Self> {
        let pool = Arc::new(Self {
            shared: Mutex::new(Shared {
                epoch: 0,
                func: None,
                ctx: std::ptr::null(),
                total: 0,
                active_workers: 0,
            }),
            cv_start: Condvar::new(),
            done_lock: Mutex::new(()),
            cv_done: Condvar::new(),
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
            n_workers,
        });
        for worker_id in 0..n_workers {
            let p = Arc::clone(&pool);
            std::thread::Builder::new()
                .name(format!("tinyasr-w{worker_id}"))
                .spawn(move || {
                    IN_WORKER.with(|w| w.set(true));
                    let mut last_epoch = 0usize;
                    loop {
                        let (func, ctx, total, active) = {
                            let mut g = p.shared.lock().unwrap();
                            while g.epoch == last_epoch {
                                g = p.cv_start.wait(g).unwrap();
                            }
                            last_epoch = g.epoch;
                            (g.func, g.ctx, g.total, g.active_workers)
                        };
                        if worker_id < active {
                            if let Some(f) = func {
                                loop {
                                    let idx = p.next.fetch_add(1, Ordering::Relaxed);
                                    if idx >= total {
                                        break;
                                    }
                                    unsafe { f(ctx, idx) };
                                }
                                if p.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                                    let _d = p.done_lock.lock().unwrap();
                                    p.cv_done.notify_one();
                                }
                            }
                        }
                    }
                })
                .expect("spawn tinyasr worker");
        }
        pool
    }

    fn run<F: Fn(usize) + Sync>(&self, n_tasks: usize, workers: usize, f: &F) {
        let active_workers = workers.saturating_sub(1).min(self.n_workers);
        if active_workers == 0
            || self
                .busy
                .compare_exchange(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_err()
        {
            for i in 0..n_tasks {
                f(i);
            }
            return;
        }

        unsafe fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
            let f = unsafe { &*(ctx as *const F) };
            f(idx);
        }

        self.next.store(0, Ordering::Relaxed);
        self.remaining.store(active_workers, Ordering::Release);
        {
            let mut g = self.shared.lock().unwrap();
            g.func = Some(trampoline::<F>);
            g.ctx = (f as *const F) as *const ();
            g.total = n_tasks;
            g.active_workers = active_workers;
            g.epoch += 1;
            self.cv_start.notify_all();
        }

        // Calling thread participates in work stealing.
        loop {
            let idx = self.next.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            f(idx);
        }

        // Brief spin before sleeping on condvar for low-latency small matmuls.
        for _ in 0..128 {
            if self.remaining.load(Ordering::Acquire) == 0 {
                break;
            }
            std::hint::spin_loop();
        }
        if self.remaining.load(Ordering::Acquire) > 0 {
            let mut d = self.done_lock.lock().unwrap();
            while self.remaining.load(Ordering::Acquire) > 0 {
                d = self.cv_done.wait(d).unwrap();
            }
        }

        self.busy.store(false, Ordering::Release);
    }
}

fn global_pool() -> &'static Arc<Pool> {
    static POOL: OnceLock<Arc<Pool>> = OnceLock::new();
    POOL.get_or_init(|| {
        let max_w = std::thread::available_parallelism()
            .map(|n| n.get().clamp(2, 16) - 1)
            .unwrap_or(3);
        Pool::new(max_w)
    })
}

/// Run `f(task_idx)` for `0..n_tasks` in parallel when `work_ops >= 100_000` and `threads > 1`.
pub fn par_for(n_tasks: usize, work_ops: usize, f: impl Fn(usize) + Sync) {
    let threads = current_threads();
    if threads <= 1 || n_tasks <= 1 || work_ops < 100_000 || IN_WORKER.with(Cell::get) {
        for i in 0..n_tasks {
            f(i);
        }
        return;
    }
    let workers = threads.min(n_tasks);
    global_pool().run(n_tasks, workers, &f);
}

/// Split `slice` into chunks of `chunk_len` and run `f(chunk_idx, chunk)` in parallel when
/// `work_ops >= 100_000` and `threads > 1`.
pub fn par_chunks_mut<T: Send>(
    slice: &mut [T],
    chunk_len: usize,
    work_ops: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    if slice.is_empty() || chunk_len == 0 {
        return;
    }
    let threads = current_threads();
    let n_chunks = slice.len().div_ceil(chunk_len);
    if threads <= 1
        || n_chunks <= 1
        || work_ops < 100_000
        || IN_WORKER.with(Cell::get)
    {
        for (i, ch) in slice.chunks_mut(chunk_len).enumerate() {
            f(i, ch);
        }
        return;
    }
    let base_ptr = slice.as_mut_ptr() as usize;
    let total_len = slice.len();
    let workers = threads.min(n_chunks);
    global_pool().run(n_chunks, workers, &|idx| {
        let start = idx * chunk_len;
        let len = chunk_len.min(total_len - start);
        let chunk = unsafe { std::slice::from_raw_parts_mut((base_ptr as *mut T).add(start), len) };
        f(idx, chunk);
    });
}
