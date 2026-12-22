//! Small reusable worker pool for CPU ASR operators.
//!
//! Workers spin briefly between jobs and park on a condvar when idle, so the
//! frequent short barriers in decoding do not pay a futex wake per call.

use std::any::Any;
use std::cell::UnsafeCell;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

type PanicPayload = Box<dyn Any + Send + 'static>;

struct ErasedJob {
    data: *const (),
    call: unsafe fn(*const (), usize),
}

// SAFETY: `data` points to the task borrowed by `run`, which waits for every
// dispatched worker's completion ack (even on panics) before returning or
// unwinding; no job outlives its `run` call.
unsafe impl Send for ErasedJob {}

impl Clone for ErasedJob {
    fn clone(&self) -> Self {
        Self { data: self.data, call: self.call }
    }
}

const SPIN_LIMIT: usize = 65536;

struct Shared {
    generation: AtomicUsize,
    job: UnsafeCell<Option<ErasedJob>>,
    done: AtomicUsize,
    has_panic: AtomicBool,
    panic: Mutex<Option<PanicPayload>>,
    wait_mu: Mutex<()>,
    wait_cv: Condvar,
    sleeping: AtomicUsize,
    shutdown: AtomicBool,
}

// SAFETY: `job` is only written by the pool owner before publishing
// `generation` and read by workers after acquiring the new generation.
unsafe impl Sync for Shared {}

struct Worker {
    handle: Option<JoinHandle<()>>,
}

fn worker_loop(sh: Arc<Shared>, id: usize) {
    let mut seen = 0usize;
    loop {
        let mut spins = 0usize;
        loop {
            if sh.shutdown.load(Ordering::Acquire) {
                return;
            }
            let g = sh.generation.load(Ordering::Acquire);
            if g != seen {
                seen = g;
                break;
            }
            if spins < SPIN_LIMIT {
                std::hint::spin_loop();
                spins += 1;
                continue;
            }
            let guard = sh.wait_mu.lock().unwrap();
            if sh.shutdown.load(Ordering::Acquire) {
                return;
            }
            let g2 = sh.generation.load(Ordering::Acquire);
            if g2 != seen {
                seen = g2;
                break;
            }
            sh.sleeping.fetch_add(1, Ordering::AcqRel);
            drop(sh.wait_cv.wait(guard));
            sh.sleeping.fetch_sub(1, Ordering::AcqRel);
            spins = 0;
        }
        let job = unsafe { (*sh.job.get()).clone().unwrap() };
        let result = catch_unwind(AssertUnwindSafe(|| unsafe {
            (job.call)(job.data, id)
        }));
        if let Err(payload) = result {
            let mut slot = sh.panic.lock().unwrap();
            if slot.is_none() {
                *slot = Some(payload);
            }
            sh.has_panic.store(true, Ordering::Release);
        }
        sh.done.fetch_add(1, Ordering::Release);
    }
}

pub(crate) struct Pool {
    pub(crate) vnni: super::kernels::Vnni,
    workers: Vec<Worker>,
    shared: Arc<Shared>,
    threads: usize,
}

impl Pool {
    pub(crate) fn new(threads: usize) -> anyhow::Result<Self> {
        let threads = threads.max(1);
        let shared = Arc::new(Shared {
            generation: AtomicUsize::new(0),
            job: UnsafeCell::new(None),
            done: AtomicUsize::new(0),
            has_panic: AtomicBool::new(false),
            panic: Mutex::new(None),
            wait_mu: Mutex::new(()),
            wait_cv: Condvar::new(),
            sleeping: AtomicUsize::new(0),
            shutdown: AtomicBool::new(false),
        });
        let mut workers = Vec::with_capacity(threads - 1);
        for id in 1..threads {
            let sh = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("asr-cpu-{id}"))
                .spawn(move || worker_loop(sh, id))?;
            workers.push(Worker { handle: Some(handle) });
        }
        Ok(Self { workers, shared, threads, vnni: Default::default() })
    }

    #[allow(dead_code)]
    pub(crate) fn threads(&self) -> usize {
        self.threads
    }

    pub(crate) fn run<F: Fn(usize) + Sync>(&self, task: &F) {
        if self.threads == 1 {
            task(0);
            return;
        }
        unsafe fn call<F: Fn(usize) + Sync>(data: *const (), id: usize) {
            // SAFETY: `data` is `&F` for the lifetime of the enclosing `run`.
            unsafe { (*(data as *const F))(id) };
        }
        let job = ErasedJob { data: task as *const F as *const (), call: call::<F> };
        unsafe { *self.shared.job.get() = Some(job) };
        self.shared.done.store(0, Ordering::Release);
        self.shared.has_panic.store(false, Ordering::Release);
        self.shared.generation.fetch_add(1, Ordering::AcqRel);
        if self.shared.sleeping.load(Ordering::Acquire) > 0 {
            let _g = self.shared.wait_mu.lock().unwrap();
            if self.shared.sleeping.load(Ordering::Acquire) > 0 {
                self.shared.wait_cv.notify_all();
            }
        }
        let main_result = catch_unwind(AssertUnwindSafe(|| task(0)));
        let n = self.threads - 1;
        let mut spins = 0usize;
        while self.shared.done.load(Ordering::Acquire) < n {
            if spins < SPIN_LIMIT {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
        let payload = if self.shared.has_panic.load(Ordering::Acquire) {
            self.shared.panic.lock().unwrap().take()
        } else {
            None
        };
        if let Err(payload) = main_result {
            std::panic::resume_unwind(payload);
        }
        if let Some(payload) = payload {
            std::panic::resume_unwind(payload);
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        {
            let _g = self.shared.wait_mu.lock().unwrap();
            self.shared.wait_cv.notify_all();
        }
        for w in &mut self.workers {
            if let Some(h) = w.handle.take() {
                let _ = h.join();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Pool;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    static CALLER_PANIC_DONE: AtomicUsize = AtomicUsize::new(0);
    static CALLER_PANIC_OK: AtomicUsize = AtomicUsize::new(0);
    static WORKER_PANIC_DONE: AtomicUsize = AtomicUsize::new(0);
    static WORKER_PANIC_OK: AtomicUsize = AtomicUsize::new(0);

    #[test]
    fn pool_runs_every_worker_and_reuses_threads() {
        let pool = Pool::new(4).unwrap();
        let sum = AtomicUsize::new(0);
        let count = AtomicUsize::new(0);
        let mut expected_sum = 0usize;
        for iter in 0..10 {
            pool.run(&|worker| {
                sum.fetch_add(worker, Ordering::Relaxed);
                count.fetch_add(1, Ordering::Relaxed);
            });
            expected_sum += 0 + 1 + 2 + 3;
            assert_eq!(sum.load(Ordering::Relaxed), expected_sum, "iter {iter}");
            assert_eq!(count.load(Ordering::Relaxed), 4 * (iter + 1), "iter {iter}");
        }
        assert_eq!(pool.threads(), 4);
    }

    #[test]
    fn pool_single_thread_runs_inline() {
        let pool = Pool::new(1).unwrap();
        assert_eq!(pool.threads(), 1);
        let seen = AtomicUsize::new(0);
        pool.run(&|worker| {
            assert_eq!(worker, 0);
            seen.fetch_add(1, Ordering::Relaxed);
        });
        assert_eq!(seen.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn pool_clamps_zero_threads() {
        let pool = Pool::new(0).unwrap();
        assert_eq!(pool.threads(), 1);
    }

    #[test]
    fn pool_waits_for_workers_before_propagating_caller_panic() {
        let pool = Pool::new(4).unwrap();
        CALLER_PANIC_DONE.store(0, Ordering::SeqCst);
        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.run(&|worker| {
                if worker == 0 {
                    panic!("caller boom");
                }
                std::thread::sleep(Duration::from_millis(30));
                CALLER_PANIC_DONE.fetch_add(1, Ordering::SeqCst);
            });
        }));
        assert!(res.is_err());
        assert_eq!(CALLER_PANIC_DONE.load(Ordering::SeqCst), 3);
        CALLER_PANIC_OK.store(0, Ordering::SeqCst);
        pool.run(&|_| {
            CALLER_PANIC_OK.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(CALLER_PANIC_OK.load(Ordering::SeqCst), 4);
    }

    #[test]
    fn pool_waits_for_workers_before_propagating_worker_panic() {
        let pool = Pool::new(4).unwrap();
        WORKER_PANIC_DONE.store(0, Ordering::SeqCst);
        let res = catch_unwind(AssertUnwindSafe(|| {
            pool.run(&|worker| {
                if worker == 1 {
                    panic!("worker boom");
                }
                if worker != 0 {
                    std::thread::sleep(Duration::from_millis(30));
                    WORKER_PANIC_DONE.fetch_add(1, Ordering::SeqCst);
                }
            });
        }));
        assert!(res.is_err());
        assert_eq!(WORKER_PANIC_DONE.load(Ordering::SeqCst), 2);
        WORKER_PANIC_OK.store(0, Ordering::SeqCst);
        pool.run(&|_| {
            WORKER_PANIC_OK.fetch_add(1, Ordering::SeqCst);
        });
        assert_eq!(WORKER_PANIC_OK.load(Ordering::SeqCst), 4);
    }
}
