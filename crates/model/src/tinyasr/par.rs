//! Persistent lightweight worker pool for TinyASR CPU kernels.
//! Uses per-worker atomic epoch slots with brief spin-before-park:
//! - Only the `active_workers` participating in a job are ever signaled (idle cores stay parked).
//! - Consecutive matmuls inside an utterance pay sub-microsecond atomic wakeups (zero mutexes).
//! - After ~50 us of inactivity, workers park on their condvar at 0% idle CPU.

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

thread_local! {
    static THREADS: Cell<usize> = const { Cell::new(1) };
    static IN_WORKER: Cell<bool> = const { Cell::new(false) };
}

/// Minimum MACs/ops before fanning out to worker threads.
/// Under x86_64 AVX2/AVX-512 and AArch64 NEON+i8mm, <400K ops finishes in a few us on a single core.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const MIN_PAR_WORK: usize = 400_000;
#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
const MIN_PAR_WORK: usize = 100_000;

#[cfg(target_os = "linux")]
fn p_core_mask() -> Option<&'static (libc::cpu_set_t, usize)> {
    static MASK: OnceLock<Option<(libc::cpu_set_t, usize)>> = OnceLock::new();
    MASK.get_or_init(|| unsafe {
        let mut allowed: libc::cpu_set_t = std::mem::zeroed();
        if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut allowed) != 0 {
            return None;
        }
        let mut freqs: Vec<(usize, u64)> = Vec::new();
        for cpu in 0..libc::CPU_SETSIZE as usize {
            if !libc::CPU_ISSET(cpu, &allowed) {
                continue;
            }
            let path = format!("/sys/devices/system/cpu/cpu{cpu}/cpufreq/cpuinfo_max_freq");
            if let Ok(s) = std::fs::read_to_string(&path) {
                if let Ok(f) = s.trim().parse::<u64>() {
                    if f > 0 {
                        freqs.push((cpu, f));
                    }
                }
            }
        }
        if freqs.len() < 2 {
            return None;
        }
        let min_f = freqs.iter().map(|&(_, f)| f).min().unwrap_or(0);
        let max_f = freqs.iter().map(|&(_, f)| f).max().unwrap_or(0);
        if max_f <= min_f {
            return None;
        }
        let cutoff = max_f.saturating_mul(95) / 100;
        let mut pset: libc::cpu_set_t = std::mem::zeroed();
        let mut count = 0usize;
        for (cpu, f) in freqs {
            if f >= cutoff {
                libc::CPU_SET(cpu, &mut pset);
                count += 1;
            }
        }
        if count >= 2 {
            Some((pset, count))
        } else {
            None
        }
    })
    .as_ref()
}

#[cfg(target_os = "linux")]
struct AffinityGuard(Option<libc::cpu_set_t>);

#[cfg(target_os = "linux")]
impl AffinityGuard {
    fn pin_p_cores(threads: usize) -> Self {
        let Some((pmask, pcount)) = p_core_mask() else {
            return Self(None);
        };
        if threads > *pcount {
            return Self(None);
        }
        unsafe {
            let mut prev: libc::cpu_set_t = std::mem::zeroed();
            if libc::sched_getaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &mut prev) != 0 {
                return Self(None);
            }
            if libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), pmask) == 0 {
                Self(Some(prev))
            } else {
                Self(None)
            }
        }
    }
}

#[cfg(target_os = "linux")]
impl Drop for AffinityGuard {
    fn drop(&mut self) {
        if let Some(prev) = self.0 {
            unsafe {
                let _ = libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &prev);
            }
        }
    }
}

pub fn with_threads<R>(threads: usize, body: impl FnOnce() -> R) -> R {
    let t = threads.max(1);
    #[cfg(target_os = "linux")]
    let _affinity = AffinityGuard::pin_p_cores(t);
    let prev = THREADS.with(|c| c.replace(t));
    let res = body();
    THREADS.with(|c| c.set(prev));
    res
}

pub(crate) fn current_threads() -> usize {
    THREADS.with(Cell::get)
}

type JobFn = unsafe fn(*const (), usize);

struct Job {
    func: Option<JobFn>,
    ctx: *const (),
    total: usize,
}

#[repr(align(64))]
struct WorkerSlot {
    epoch: AtomicUsize,
    sleeping: AtomicBool,
    mu: Mutex<()>,
    cv: Condvar,
}

impl WorkerSlot {
    fn new() -> Self {
        Self {
            epoch: AtomicUsize::new(0),
            sleeping: AtomicBool::new(false),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        }
    }
}

struct Pool {
    // Written exclusively while `busy == true` and `remaining == 0` before any participating
    // worker's `slot.epoch` is incremented; every signaled worker finishes reading `job` and
    // decrements `remaining` before `run()` returns.
    job: UnsafeCell<Job>,
    slots: Vec<WorkerSlot>,
    caller_sleeping: AtomicBool,
    done_lock: Mutex<()>,
    cv_done: Condvar,
    next: AtomicUsize,
    remaining: AtomicUsize,
    busy: AtomicBool,
}

unsafe impl Sync for Pool {}
unsafe impl Send for Pool {}

impl Pool {
    fn new(n_workers: usize) -> Arc<Self> {
        let slots = (0..n_workers).map(|_| WorkerSlot::new()).collect();
        let pool = Arc::new(Self {
            job: UnsafeCell::new(Job {
                func: None,
                ctx: std::ptr::null(),
                total: 0,
            }),
            slots,
            caller_sleeping: AtomicBool::new(false),
            done_lock: Mutex::new(()),
            cv_done: Condvar::new(),
            next: AtomicUsize::new(0),
            remaining: AtomicUsize::new(0),
            busy: AtomicBool::new(false),
        });
        for worker_id in 0..n_workers {
            let p = Arc::clone(&pool);
            std::thread::Builder::new()
                .name(format!("tinyasr-w{worker_id}"))
                .spawn(move || {
                    IN_WORKER.with(|w| w.set(true));
                    #[cfg(target_os = "linux")]
                    if let Some((pmask, pcount)) = p_core_mask() {
                        if worker_id + 1 < *pcount {
                            unsafe {
                                let _ = libc::sched_setaffinity(
                                    0,
                                    std::mem::size_of::<libc::cpu_set_t>(),
                                    pmask,
                                );
                            }
                        }
                    }
                    let slot = &p.slots[worker_id];
                    let mut last_epoch = 0usize;
                    loop {
                        let mut cur = slot.epoch.load(Ordering::Acquire);
                        if cur == last_epoch {
                            for _ in 0..4096 {
                                std::hint::spin_loop();
                                cur = slot.epoch.load(Ordering::Acquire);
                                if cur != last_epoch {
                                    break;
                                }
                            }
                        }
                        if cur == last_epoch {
                            slot.sleeping.store(true, Ordering::SeqCst);
                            {
                                let mut g = slot.mu.lock().unwrap();
                                while slot.epoch.load(Ordering::Acquire) == last_epoch {
                                    g = slot.cv.wait(g).unwrap();
                                }
                            }
                            slot.sleeping.store(false, Ordering::Relaxed);
                            cur = slot.epoch.load(Ordering::Acquire);
                        }
                        last_epoch = cur;
                        let (func, ctx, total) = unsafe {
                            let j = &*p.job.get();
                            (j.func, j.ctx, j.total)
                        };
                        if let Some(f) = func {
                            loop {
                                let idx = p.next.fetch_add(1, Ordering::Relaxed);
                                if idx >= total {
                                    break;
                                }
                                unsafe { f(ctx, idx) };
                            }
                        }
                        if p.remaining.fetch_sub(1, Ordering::SeqCst) == 1
                            && p.caller_sleeping.load(Ordering::SeqCst)
                        {
                            let _d = p.done_lock.lock().unwrap();
                            p.cv_done.notify_one();
                        }
                    }
                })
                .expect("spawn tinyasr worker");
        }
        pool
    }

    fn run<F: Fn(usize) + Sync>(&self, n_tasks: usize, workers: usize, f: &F) {
        let active_workers = workers.saturating_sub(1).min(self.slots.len());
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
        unsafe {
            let j = &mut *self.job.get();
            j.func = Some(trampoline::<F>);
            j.ctx = (f as *const F) as *const ();
            j.total = n_tasks;
        }
        // Signal ONLY the `active_workers` slots; remaining workers never wake or read `job`.
        for slot in &self.slots[..active_workers] {
            slot.epoch.fetch_add(1, Ordering::SeqCst);
            if slot.sleeping.load(Ordering::SeqCst) {
                let _g = slot.mu.lock().unwrap();
                slot.cv.notify_one();
            }
        }

        // Calling thread participates in work stealing.
        loop {
            let idx = self.next.fetch_add(1, Ordering::Relaxed);
            if idx >= n_tasks {
                break;
            }
            f(idx);
        }

        if self.remaining.load(Ordering::Acquire) > 0 {
            for _ in 0..2048 {
                if self.remaining.load(Ordering::Acquire) == 0 {
                    break;
                }
                std::hint::spin_loop();
            }
        }
        if self.remaining.load(Ordering::Acquire) > 0 {
            self.caller_sleeping.store(true, Ordering::SeqCst);
            let mut d = self.done_lock.lock().unwrap();
            while self.remaining.load(Ordering::Acquire) > 0 {
                d = self.cv_done.wait(d).unwrap();
            }
            self.caller_sleeping.store(false, Ordering::Relaxed);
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

/// Run `f(task_idx)` for `0..n_tasks` in parallel when `work_ops >= MIN_PAR_WORK` and `threads > 1`.
pub fn par_for(n_tasks: usize, work_ops: usize, f: impl Fn(usize) + Sync) {
    let threads = current_threads();
    if threads <= 1 || n_tasks <= 1 || work_ops < MIN_PAR_WORK || IN_WORKER.with(Cell::get) {
        for i in 0..n_tasks {
            f(i);
        }
        return;
    }
    let workers = threads.min(n_tasks);
    global_pool().run(n_tasks, workers, &f);
}

/// Split `slice` into chunks of `chunk_len` and run `f(chunk_idx, chunk)` in parallel when
/// `work_ops >= MIN_PAR_WORK` and `threads > 1`.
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
        || work_ops < MIN_PAR_WORK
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_stress_varying_thread_counts_and_sleep_transitions() {
        for round in 0..400 {
            let t = [1, 2, 4, 8, 3, 6][round % 6];
            let n = (round % 32) + 1;
            let mut out = vec![0usize; n];
            with_threads(t, || {
                par_chunks_mut(&mut out, 1, 1_000_000, |i, slot| {
                    slot[0] = i * 7 + round;
                });
            });
            for (i, &v) in out.iter().enumerate() {
                assert_eq!(v, i * 7 + round);
            }
            if round % 80 == 79 {
                // Force workers to park on condvar and wake back up cleanly.
                std::thread::sleep(std::time::Duration::from_millis(2));
            }
        }
    }
}
