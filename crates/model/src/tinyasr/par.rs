//! Lightweight scoped multi-threading for TinyASR CPU kernels.
use std::cell::Cell;

thread_local! {
    static THREADS: Cell<usize> = const { Cell::new(1) };
}

/// Run `body` with the given thread count active for `par_chunks_mut` / `par_for`.
pub fn with_threads<R>(threads: usize, body: impl FnOnce() -> R) -> R {
    let prev = THREADS.with(|t| t.replace(threads.max(1)));
    let res = body();
    THREADS.with(|t| t.set(prev));
    res
}

fn current_threads() -> usize {
    THREADS.with(Cell::get)
}

/// Split `slice` into chunks of `chunk_len` and run `f(chunk_idx, chunk)` in parallel when
/// `work_ops >= 200_000` and `threads > 1`.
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
    if threads <= 1 || n_chunks <= 1 || work_ops < 200_000 {
        for (i, ch) in slice.chunks_mut(chunk_len).enumerate() {
            f(i, ch);
        }
        return;
    }
    let workers = threads.min(n_chunks);
    let per_worker = n_chunks.div_ceil(workers);
    let f_ref = &f;
    std::thread::scope(|s| {
        let mut rem = slice;
        let mut base_idx = 0usize;
        for _ in 0..workers {
            if rem.is_empty() {
                break;
            }
            let take_chunks = per_worker.min(n_chunks - base_idx);
            let take_elems = (take_chunks * chunk_len).min(rem.len());
            let (part, rest) = rem.split_at_mut(take_elems);
            rem = rest;
            let start = base_idx;
            base_idx += take_chunks;
            s.spawn(move || {
                for (j, ch) in part.chunks_mut(chunk_len).enumerate() {
                    f_ref(start + j, ch);
                }
            });
        }
    });
}
