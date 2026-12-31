//! Server-lifetime counters for `GET /status`, shared by the HTTP handler and every queued
//! generation request.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Counters since server start. Every queued generation request counts once in `submitted` and
/// once in exactly one of `completed`, `cancelled` or `failed` when it ends.
///
/// `decode_tokens` and `decode_wall_ms` cover the decode phase only: tokens sent to the client
/// after the first, and the wall-clock span between the first and the last token sent. The first
/// token's time (prefill) is excluded, as in the `lunatic: done` log line, and so are queued
/// requests that never wrote a token and replies of one token or less.
///
/// `emitted_tokens` increments immediately on every token sent to a client (including in-flight
/// requests), so live dashboards can compute instantaneous aggregate throughput without waiting
/// for long turns to finish.
#[derive(Default)]
pub struct StatusCounters {
    submitted: AtomicU64,
    completed: AtomicU64,
    cancelled: AtomicU64,
    failed: AtomicU64,
    decode_tokens: AtomicU64,
    decode_nanos: AtomicU64,
    emitted_tokens: AtomicU64,
}

/// A point-in-time copy of [`StatusCounters`], as `/status` reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct StatusSnapshot {
    pub submitted: u64,
    pub completed: u64,
    pub cancelled: u64,
    pub failed: u64,
    pub decode_tokens: u64,
    pub decode_wall_ms: u64,
    pub emitted_tokens: u64,
}

impl StatusCounters {
    pub fn snapshot(&self) -> StatusSnapshot {
        let nanos = self.decode_nanos.load(Ordering::Relaxed);
        StatusSnapshot {
            submitted: self.submitted.load(Ordering::Relaxed),
            completed: self.completed.load(Ordering::Relaxed),
            cancelled: self.cancelled.load(Ordering::Relaxed),
            failed: self.failed.load(Ordering::Relaxed),
            decode_tokens: self.decode_tokens.load(Ordering::Relaxed),
            decode_wall_ms: (nanos + 500_000) / 1_000_000,
            emitted_tokens: self.emitted_tokens.load(Ordering::Relaxed),
        }
    }
}

/// The token sink handed to the generation worker for one queued request. Every path that sends
/// (or drops) a request's tokens owns a handle; the request's outcome and decode timing are
/// counted once, when the last handle drops.
#[derive(Clone)]
pub struct JobSender {
    inner: Arc<JobSenderInner>,
}

struct JobSenderInner {
    tx: tokio::sync::mpsc::UnboundedSender<u32>,
    status: Arc<StatusCounters>,
    error_out: Option<Arc<Mutex<Option<String>>>>,
    cancel: Arc<AtomicBool>,
    base: Instant,
    tokens: AtomicU64,
    first_ns: AtomicU64,
    last_ns: AtomicU64,
    failed: AtomicBool,
}

impl JobSender {
    pub fn new(
        tx: tokio::sync::mpsc::UnboundedSender<u32>,
        status: Arc<StatusCounters>,
        error_out: Option<Arc<Mutex<Option<String>>>>,
        cancel: Arc<AtomicBool>,
    ) -> Self {
        status.submitted.fetch_add(1, Ordering::Relaxed);
        Self {
            inner: Arc::new(JobSenderInner {
                tx,
                status,
                error_out,
                cancel,
                base: Instant::now(),
                tokens: AtomicU64::new(0),
                first_ns: AtomicU64::new(0),
                last_ns: AtomicU64::new(0),
                failed: AtomicBool::new(false),
            }),
        }
    }

    /// Send one token to the client, counting it and its timestamp when it is written.
    pub fn send(&self, tok: u32) -> Result<(), ()> {
        self.inner.tx.send(tok).map_err(|_| ())?;
        self.inner.status.emitted_tokens.fetch_add(1, Ordering::Relaxed);
        let now = self.inner.base.elapsed().as_nanos() as u64;
        if self.inner.tokens.fetch_add(1, Ordering::Relaxed) == 0 {
            self.inner.first_ns.store(now, Ordering::Relaxed);
        }
        self.inner.last_ns.store(now, Ordering::Release);
        Ok(())
    }

    pub fn is_closed(&self) -> bool {
        self.inner.tx.is_closed()
    }

    pub fn mark_failed(&self) {
        self.inner.failed.store(true, Ordering::Release);
    }

    #[cfg(test)]
    pub fn untracked(tx: tokio::sync::mpsc::UnboundedSender<u32>) -> Self {
        Self::new(tx, Arc::new(StatusCounters::default()), None, Arc::new(AtomicBool::new(false)))
    }
}

impl Drop for JobSenderInner {
    fn drop(&mut self) {
        let tokens = self.tokens.load(Ordering::Relaxed);
        if tokens >= 2 {
            let first = self.first_ns.load(Ordering::Relaxed);
            let last = self.last_ns.load(Ordering::Acquire);
            self.status.decode_tokens.fetch_add(tokens - 1, Ordering::Relaxed);
            self.status.decode_nanos.fetch_add(last.saturating_sub(first), Ordering::Relaxed);
        }
        let failed = self.failed.load(Ordering::Acquire)
            || self.error_out.as_ref().is_some_and(|e| e.lock().map_or(false, |g| g.is_some()));
        if failed {
            self.status.failed.fetch_add(1, Ordering::Relaxed);
        } else if self.cancel.load(Ordering::Acquire) {
            self.status.cancelled.fetch_add(1, Ordering::Relaxed);
        } else {
            self.status.completed.fetch_add(1, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn setup() -> (Arc<StatusCounters>, JobSender, tokio::sync::mpsc::UnboundedReceiver<u32>, Arc<Mutex<Option<String>>>, Arc<AtomicBool>) {
        let status = Arc::new(StatusCounters::default());
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let error = Arc::new(Mutex::new(None));
        let cancel = Arc::new(AtomicBool::new(false));
        let tx = JobSender::new(tx, status.clone(), Some(error.clone()), cancel.clone());
        (status, tx, rx, error, cancel)
    }

    #[test]
    fn queuing_a_request_counts_it_as_submitted_once() {
        let (status, tx, _rx, _, _) = setup();
        let second = tx.clone();
        let s = status.snapshot();
        assert_eq!((s.submitted, s.completed, s.cancelled, s.failed), (1, 0, 0, 0));
        drop((tx, second));
        let s = status.snapshot();
        assert_eq!((s.submitted, s.completed), (1, 1), "the clone shares one request");
    }

    #[test]
    fn a_completed_reply_counts_tokens_after_the_first_and_the_first_to_last_span() {
        let (status, tx, mut rx, _, _) = setup();
        assert_eq!(tx.send(1), Ok(()));
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert_eq!(tx.send(2), Ok(()));
        std::thread::sleep(std::time::Duration::from_millis(5));
        assert_eq!(tx.send(3), Ok(()));
        drop(tx);
        let s = status.snapshot();
        assert_eq!((s.completed, s.cancelled, s.failed), (1, 0, 0));
        assert_eq!(s.decode_tokens, 2, "only tokens after the first are decode tokens");
        assert!(s.decode_wall_ms >= 10, "first-to-last token span was {} ms", s.decode_wall_ms);
        let got: Vec<u32> = std::iter::from_fn(|| rx.try_recv().ok()).collect();
        assert_eq!(got, vec![1, 2, 3]);
    }

    #[test]
    fn a_single_token_reply_adds_no_decode_tokens_or_time() {
        let (status, tx, _rx, _, _) = setup();
        assert_eq!(tx.send(7), Ok(()));
        drop(tx);
        let s = status.snapshot();
        assert_eq!((s.completed, s.decode_tokens, s.decode_wall_ms), (1, 0, 0));
    }

    #[test]
    fn stopping_early_on_receiver_without_cancel_still_counts_as_completed() {
        // Matches stop-string / Inkling / Mistral early exit: handler disarms cancel and drops rx.
        let (status, tx, rx, _, _) = setup();
        assert_eq!(tx.send(1), Ok(()));
        drop(rx);
        assert!(tx.send(2).is_err(), "nothing left to receive it");
        drop(tx);
        let s = status.snapshot();
        assert_eq!((s.completed, s.cancelled, s.failed), (1, 0, 0));
        assert_eq!(s.decode_tokens, 0, "the failed send did not write a token");
    }

    #[test]
    fn a_reply_the_worker_cancelled_counts_as_cancelled() {
        let (status, tx, _rx, _, cancel) = setup();
        cancel.store(true, Ordering::Release);
        drop(tx);
        let s = status.snapshot();
        assert_eq!((s.completed, s.cancelled, s.failed), (0, 1, 0));
    }

    #[test]
    fn a_reply_with_a_worker_error_counts_as_failed() {
        let (status, tx, _rx, error, _) = setup();
        *error.lock().unwrap() = Some("boom".into());
        drop(tx);
        let s = status.snapshot();
        assert_eq!((s.completed, s.cancelled, s.failed), (0, 0, 1));
    }

    #[test]
    fn a_reply_marked_failed_without_an_error_message_counts_as_failed() {
        let (status, tx, _rx, _, _) = setup();
        tx.mark_failed();
        drop(tx);
        let s = status.snapshot();
        assert_eq!((s.completed, s.cancelled, s.failed), (0, 0, 1));
    }

    #[test]
    fn emitted_tokens_increments_live_while_in_flight_and_ignores_failed_send() {
        let (status, tx, rx, _, _) = setup();
        assert_eq!(status.snapshot().emitted_tokens, 0);
        assert_eq!(tx.send(10), Ok(()));
        assert_eq!(tx.send(20), Ok(()));
        let mid = status.snapshot();
        assert_eq!(mid.emitted_tokens, 2, "must update live before request drops");
        assert_eq!(mid.decode_tokens, 0, "decode_tokens stays drop-time for decode_rate accuracy");
        drop(rx);
        assert!(tx.send(30).is_err());
        assert_eq!(status.snapshot().emitted_tokens, 2, "failed send must not count");
        drop(tx);
        let done = status.snapshot();
        assert_eq!(done.emitted_tokens, 2);
        assert_eq!(done.decode_tokens, 1);
    }
}
