//! Decode slices (`LUNATIC_DECODE_SLICE=<tokens>`, unset or `0` = off).
//!
//! An engine that runs one sequence at a time makes a second caller wait for the whole of the first caller's
//! answer, even when the second caller's prompt is already in the prefix cache and it could start at once. With
//! decode slices a writer that has written a slice steps aside for such a waiter and rejoins the queue as an
//! ordinary request: its prompt plus the tokens it has written so far, which the prefix cache restores. Loaded
//! callers therefore write by turns and every one of them starts within about a slice.
//!
//! The rules here are pure: which waiter a writer gives way to, and which queued request runs next. The server
//! loop supplies the queue; the engine pins the paused answer so it cannot be evicted while it waits.

/// A waiter is ready when this many prompt tokens or fewer are outside the prefix cache: it can start writing
/// after a fraction of a second of prefill. A writer does not pause for a waiter that still has a long prompt
/// to read; that waiter keeps its place in the queue's normal order.
pub const READY_TOKENS: usize = 1024;

/// The slice length in tokens: `LUNATIC_DECODE_SLICE`, `0` when unset or not a number (decode slices off).
pub fn slice_tokens() -> usize {
    parse_slice(std::env::var("LUNATIC_DECODE_SLICE").ok().as_deref())
}

fn parse_slice(v: Option<&str>) -> usize {
    v.and_then(|s| s.trim().parse().ok()).unwrap_or(0)
}

/// A queued request as the writer sees it at a slice boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Waiter {
    /// A multimodal request: an image prefill is long, so nobody steps aside for it.
    pub image: bool,
    /// Seen at the last pick with more than `READY_TOKENS` uncached. A request not yet seen is not cold.
    pub cold: bool,
    /// Has already written part of its answer (it stepped aside earlier). One that has not spoken yet is owed its
    /// first tokens sooner than a writer is owed its next slice.
    pub spoken: bool,
}

/// How much of a slice a writer finishes before it steps aside for a waiter that has not spoken yet: a quarter.
/// Time to first token is what a caller waits on; a writer still always moves forward before it gives way.
pub fn first_words_after(slice_q: usize) -> usize {
    (slice_q / 4).max(1)
}

/// Does the writer step aside now? `written` is what it has written in this segment and `slice_q` the slice: a
/// ready waiter that has spoken is owed after a whole slice, one that has not after `first_words_after`.
pub fn steps_aside(written: usize, slice_q: usize, waiters: &[Waiter]) -> bool {
    waiters.iter().any(|w| {
        !w.image && !w.cold && written >= if w.spoken { slice_q } else { first_words_after(slice_q) }
    })
}

/// Where a queued request is in its answer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Queued {
    /// Has not written anything yet.
    New,
    /// Stepped aside mid-answer; the engine holds its answer so far.
    Parked,
    /// Stepped aside but the engine could not hold its answer: it runs next, before the state it left is replaced.
    Hold,
}

/// Which queued request runs next: a held one first; else a request that has not spoken and is `overdue` (it has
/// waited past the queue's starvation bound, ready or not); else a ready request that has not spoken yet; else
/// the ready request that has waited longest. The queue is in arrival order and a writer that stepped aside
/// rejoins at the back, so the first ready index is the longest waiter and writers rotate. `None` when nobody is
/// ready: the queue's existing order then decides.
pub fn pick_ready(uncached: &[usize], state: &[Queued], overdue: &[bool]) -> Option<usize> {
    if let Some(i) = state.iter().position(|s| *s == Queued::Hold) {
        return Some(i);
    }
    if let Some(i) = (0..uncached.len()).find(|&i| overdue[i] && state[i] == Queued::New) {
        return Some(i);
    }
    let ready = |i: usize| uncached[i] <= READY_TOKENS;
    (0..uncached.len())
        .find(|&i| ready(i) && state[i] == Queued::New)
        .or_else(|| (0..uncached.len()).find(|&i| ready(i)))
}

/// What a sliced request carries from its earlier segments, so it still reports as one request.
#[derive(Clone, Copy, Debug)]
pub struct SliceCarry {
    /// The caller's own prompt length, before any written tokens joined it.
    pub prompt_len: usize,
    /// Prompt tokens the first segment found in the prefix cache.
    pub cached: usize,
    /// When the first segment started.
    pub started: std::time::Instant,
    /// First-token time of the first segment, in ms from `started`.
    pub first_ms: Option<u128>,
    /// Tokens written in earlier segments.
    pub written: usize,
    /// Times it has stepped aside.
    pub slices: u32,
    /// The engine could not hold the answer so far when it last stepped aside (`Queued::Hold`).
    pub hold: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    const Q: usize = 64;

    fn spoken(cold: bool) -> Waiter {
        Waiter { image: false, cold, spoken: true }
    }

    fn newcomer() -> Waiter {
        Waiter { image: false, cold: false, spoken: false }
    }

    #[test]
    fn unset_or_bad_value_is_off() {
        assert_eq!(parse_slice(None), 0);
        assert_eq!(parse_slice(Some("")), 0);
        assert_eq!(parse_slice(Some("fast")), 0);
        assert_eq!(parse_slice(Some(" 64 ")), 64);
    }

    #[test]
    fn nobody_waiting_nobody_steps_aside() {
        assert!(!steps_aside(Q, Q, &[]));
    }

    #[test]
    fn a_writer_steps_aside_for_a_ready_waiter() {
        assert!(steps_aside(Q, Q, &[spoken(false)]));
    }

    #[test]
    fn a_writer_finishes_its_slice_before_another_writer_gets_a_turn() {
        assert!(!steps_aside(Q - 1, Q, &[spoken(false)]));
    }

    #[test]
    fn a_waiter_that_has_not_spoken_is_owed_after_a_quarter_slice() {
        assert!(!steps_aside(15, Q, &[newcomer()]));
        assert!(steps_aside(16, Q, &[newcomer()]));
        assert_eq!(first_words_after(2), 1);
    }

    #[test]
    fn a_writer_keeps_writing_when_the_waiter_cannot_speak_soon() {
        assert!(!steps_aside(Q, Q, &[spoken(true)]));
        assert!(!steps_aside(Q, Q, &[Waiter { image: false, cold: true, spoken: false }]));
    }

    #[test]
    fn nobody_steps_aside_for_an_image_request() {
        assert!(!steps_aside(Q, Q, &[Waiter { image: true, cold: false, spoken: false }]));
    }

    #[test]
    fn one_ready_waiter_among_cold_ones_is_enough() {
        assert!(steps_aside(Q, Q, &[spoken(true), spoken(false)]));
    }

    const N: Queued = Queued::New;
    const P: Queued = Queued::Parked;

    #[test]
    fn the_longest_waiting_ready_request_runs_next() {
        // Three parked writers rotate: whoever is at the front goes.
        assert_eq!(pick_ready(&[0, 0, 0], &[P, P, P], &[false, false, false]), Some(0));
        assert_eq!(pick_ready(&[20, 30], &[N, N], &[false, false]), Some(0));
    }

    #[test]
    fn a_request_that_has_not_spoken_goes_before_a_parked_writer() {
        assert_eq!(pick_ready(&[0, 20], &[P, N], &[false, false]), Some(1));
    }

    #[test]
    fn a_cold_request_does_not_go_ahead_of_a_ready_one() {
        assert_eq!(pick_ready(&[13_000, 0], &[N, P], &[false, false]), Some(1));
    }

    #[test]
    fn the_existing_order_decides_when_nobody_is_ready() {
        assert_eq!(pick_ready(&[5_000, 9_000], &[N, N], &[false, false]), None);
        assert_eq!(pick_ready(&[], &[], &[]), None);
    }

    #[test]
    fn a_request_the_engine_could_not_hold_runs_at_once() {
        assert_eq!(pick_ready(&[1, 1, 1], &[N, Queued::Hold, N], &[false, false, false]), Some(1));
    }

    #[test]
    fn a_request_past_the_starvation_bound_goes_before_ready_ones_even_cold() {
        assert_eq!(pick_ready(&[0, 13_000], &[N, N], &[false, true]), Some(1));
        // A parked writer has waited long by construction: the bound is for requests that have not started.
        assert_eq!(pick_ready(&[0, 20], &[P, N], &[true, false]), Some(1));
        assert_eq!(pick_ready(&[0, 13_000], &[P, N], &[true, false]), Some(0));
    }

    #[test]
    fn ready_is_the_margin() {
        assert_eq!(pick_ready(&[READY_TOKENS], &[N], &[false]), Some(0));
        assert_eq!(pick_ready(&[READY_TOKENS + 1], &[N], &[false]), None);
    }
}
