//! Small reusable worker pool for CPU ASR operators.

use std::sync::mpsc;
use std::thread::{self, JoinHandle};

struct ErasedJob {
    data: *const (),
    call: unsafe fn(*const (), usize),
}

// SAFETY: `data` points to the task borrowed by `run`, which waits for every
// worker's completion ack before returning; no job outlives its `run` call.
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
    done_rx: mpsc::Receiver<()>,
    threads: usize,
}

impl Pool {
    pub(crate) fn new(threads: usize) -> anyhow::Result<Self> {
        let threads = threads.max(1);
        let (done_tx, done_rx) = mpsc::channel::<()>();
        let mut workers = Vec::with_capacity(threads - 1);
        for id in 1..threads {
            let (tx, rx) = mpsc::channel::<ErasedJob>();
            let done = done_tx.clone();
            let handle = thread::Builder::new()
                .name(format!("asr-cpu-{id}"))
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        // SAFETY: the job pointer and task are valid until `run` gets this
                        // worker's ack below.
                        unsafe { (job.call)(job.data, id) };
                        if done.send(()).is_err() {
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
        for w in &self.workers {
            w.tx.as_ref()
                .expect("worker channel open until Drop")
                .send(job.clone())
                .expect("cpu worker exited");
        }
        task(0);
        for _ in 0..self.workers.len() {
            self.done_rx.recv().expect("cpu worker exited during run");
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
    use std::sync::atomic::{AtomicUsize, Ordering};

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
}
