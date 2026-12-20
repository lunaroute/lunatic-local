//! Small reusable worker pool for CPU ASR operators.

use std::any::Any;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::mpsc;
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

struct Worker {
    tx: Option<mpsc::Sender<ErasedJob>>,
    handle: Option<JoinHandle<()>>,
}

pub(crate) struct Pool {
    workers: Vec<Worker>,
    done_rx: mpsc::Receiver<Result<(), PanicPayload>>,
    threads: usize,
}

impl Pool {
    pub(crate) fn new(threads: usize) -> anyhow::Result<Self> {
        let threads = threads.max(1);
        let (done_tx, done_rx) = mpsc::channel::<Result<(), PanicPayload>>();
        let mut workers = Vec::with_capacity(threads - 1);
        for id in 1..threads {
            let (tx, rx) = mpsc::channel::<ErasedJob>();
            let done = done_tx.clone();
            let handle = thread::Builder::new()
                .name(format!("asr-cpu-{id}"))
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let result = catch_unwind(AssertUnwindSafe(|| unsafe {
                            (job.call)(job.data, id)
                        }));
                        if done.send(result).is_err() {
                            break;
                        }
                    }
                })?;
            workers.push(Worker { tx: Some(tx), handle: Some(handle) });
        }
        drop(done_tx);
        Ok(Self { workers, done_rx, threads })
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
        let mut sent = 0usize;
        let mut send_failed = false;
        for w in &self.workers {
            match w
                .tx
                .as_ref()
                .expect("worker channel open until Drop")
                .send(job.clone())
            {
                Ok(()) => sent += 1,
                Err(_) => {
                    send_failed = true;
                    break;
                }
            }
        }
        let main_result = if send_failed {
            Ok(())
        } else {
            catch_unwind(AssertUnwindSafe(|| task(0)))
        };
        let mut worker_panic: Option<PanicPayload> = None;
        for _ in 0..sent {
            match self.done_rx.recv() {
                Ok(Ok(())) => {}
                Ok(Err(payload)) => {
                    if worker_panic.is_none() {
                        worker_panic = Some(payload);
                    }
                }
                Err(_) => {
                    if worker_panic.is_none() {
                        worker_panic = Some(Box::new("cpu worker exited during run"));
                    }
                }
            }
        }
        if let Err(payload) = main_result {
            std::panic::resume_unwind(payload);
        }
        if let Some(payload) = worker_panic {
            std::panic::resume_unwind(payload);
        }
        if send_failed {
            panic!("cpu worker channel closed");
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        for w in &mut self.workers {
            w.tx.take();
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
