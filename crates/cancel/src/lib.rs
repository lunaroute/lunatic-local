//! Process-wide cancellation token for the engine's active request.
//!
//! The engine mutex serializes client requests, so at most one request is ever inside
//! engine compute. Cancellation therefore has one owner: the active token installed by
//! `scope` for the duration of that request. Engine chunked-prefill loops call `check()`
//! to abort promptly after a client disconnect instead of running the whole prefill while
//! holding the lock.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

static ACTIVE: Mutex<Option<Arc<AtomicBool>>> = Mutex::new(None);

/// Installs `flag` as the active cancellation token until the returned guard drops,
/// restoring the previous token (supports nesting).
pub fn scope(flag: Arc<AtomicBool>) -> Scope {
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    let prev = active.replace(flag);
    Scope { prev }
}

pub struct Scope {
    prev: Option<Arc<AtomicBool>>,
}

impl Drop for Scope {
    fn drop(&mut self) {
        let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
        *active = self.prev.take();
    }
}

/// True when the active request has been cancelled (no active token → false).
pub fn is_cancelled() -> bool {
    let active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    match active.as_ref() {
        Some(flag) => flag.load(Ordering::Acquire),
        None => false,
    }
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

    // One test covers the whole surface: the token is process-wide, so parallel tests
    // would race on the static.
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
}
