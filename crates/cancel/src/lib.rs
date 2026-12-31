//! Cancellation for the request running on this compute thread.
//!
//! Different engines can run at the same time. Keep each active scope on its
//! synchronous worker. The HTTP handler can still signal a disconnect from any
//! thread through the shared flag.

use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

thread_local! {
    static ACTIVE: RefCell<Option<Arc<AtomicBool>>> = const { RefCell::new(None) };
}

/// Install a request on this thread. Drop nested scopes in reverse order.
/// A worker that takes over a request must install its own scope with the same flag.
pub fn scope(flag: Arc<AtomicBool>) -> Scope {
    Scope { prev: ACTIVE.replace(Some(flag)), _thread: PhantomData }
}

#[must_use = "keep the guard alive for the duration of the request"]
pub struct Scope {
    prev: Option<Arc<AtomicBool>>,
    // Dropping this guard restores thread-local state, so it must not move to another thread.
    _thread: PhantomData<*mut ()>,
}

impl Drop for Scope {
    fn drop(&mut self) {
        // If this guard is itself in TLS, ACTIVE may already be gone at thread exit.
        let _ = ACTIVE.try_with(|active| *active.borrow_mut() = self.prev.take());
    }
}

/// True when this thread's active request has been cancelled.
pub fn is_cancelled() -> bool {
    ACTIVE.with_borrow(|active| active.as_ref().is_some_and(|flag| flag.load(Ordering::Acquire)))
}

/// Returns `Err("generation cancelled")` when the active request has been cancelled.
pub fn check() -> anyhow::Result<()> {
    if is_cancelled() {
        anyhow::bail!("generation cancelled");
    }
    Ok(())
}

/// Check cancellation only for a single-rank engine (`distributed == false`). Distributed TP/PP
/// engines synchronize inside device-side collectives per layer and have no host barrier at chunk
/// boundaries, so one rank bailing between chunks while a peer launches the next chunk would
/// strand that peer in a collective spin; they keep token-sink cancellation only.
pub fn check_single_rank(distributed: bool) -> anyhow::Result<()> {
    if !distributed {
        check()?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scope_installs_observes_and_restores() {
        assert!(!is_cancelled());
        assert!(check().is_ok());

        let outer = Arc::new(AtomicBool::new(false));
        {
            let _s = scope(outer.clone());
            assert!(!is_cancelled());
            assert!(check().is_ok());
            outer.store(true, Ordering::Release);
            assert!(is_cancelled());
            let err = check().unwrap_err();
            assert!(format!("{err}").contains("cancelled"));

            // Nested scope shadows the outer token and restores it on drop.
            // Distributed engines skip the chunk-boundary check even when the token is set.
            let inner = Arc::new(AtomicBool::new(false));
            {
                let _s2 = scope(inner.clone());
                assert!(!is_cancelled(), "nested scope must shadow the outer token");
                inner.store(true, Ordering::Release);
                assert!(is_cancelled());
                assert!(check_single_rank(false).is_err());
                assert!(check_single_rank(true).is_ok());
            }
            assert!(is_cancelled(), "outer token restored after inner drop");
        }

        assert!(!is_cancelled(), "no active token after outermost drop");
        assert!(check().is_ok());
    }

    #[test]
    fn overlapping_workers_keep_their_own_requests() {
        use std::sync::Barrier;

        let sync = Barrier::new(2);
        let flag = Arc::new(AtomicBool::new(false));
        let outer = scope(flag.clone());
        let observed = std::thread::scope(|threads| {
            let other = threads.spawn(|| {
                let before = is_cancelled();
                let inner = scope(Arc::new(AtomicBool::new(false)));
                flag.store(true, Ordering::Release); // disconnect from a different thread
                sync.wait();
                sync.wait();
                let during = is_cancelled();
                drop(inner);
                (before, during, is_cancelled())
            });
            sync.wait();
            let cancelled = is_cancelled();
            drop(outer);
            sync.wait();
            (cancelled, other.join().unwrap())
        });
        assert_eq!(observed, (true, (false, false, false)));
        assert!(!is_cancelled());
    }
}
