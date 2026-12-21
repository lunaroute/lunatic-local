//! Streaming speaker cache (Arrival-Order Speaker Cache plus FIFO) over source indices.
//!
//! Port of `Nemotron3DiarizationSpeakerCache` (`update`, `_get_frame_scores`, `_boost_scores`,
//! `_compress`) in offline mode with no look-back. Every cache and FIFO row of the reference is a copy
//! of an input encoder embedding or of `silence_embeds`, so this tracks each row's source encoder
//! frame (`SILENCE` for the silence embedding) and the probabilities stored with it; the GPU gathers
//! the rows from the resident embeddings.

use super::{Nemotron3DiarConfig, N_SPK};
use std::cmp::Ordering;

/// Source id of a row filled with `silence_embeds`.
pub const SILENCE: i32 = -1;

pub struct SpeakerCache {
    fifo_len: usize,
    update_period: usize,
    cache_len: usize,
    silence_per_spk: usize,
    threshold: f32,
    latest_boost: f32,
    min_positive: usize,
    strong_boosted: usize,
    weak_boosted: usize,
    /// Cache rows: source frame and the speaker probabilities stored with it.
    cache: Vec<(i32, [f32; N_SPK])>,
    fifo: Vec<i32>,
    is_compressed: bool,
    /// Candidates of the last compression (cache rows then popped rows; the silence row is implied).
    candidates: Vec<(i32, [f32; N_SPK])>,
    /// Scores of the last compression after the latest-frames boost and before the top-k boosts,
    /// speaker-major: `[spk * n_scored + frame]`, `n_scored = candidates + silence_per_spk`.
    base_scores: Vec<f32>,
}

/// Outcome of one `update`. `kept` (empty unless `compressed`) indexes the compression candidates:
/// the cache rows, then the rows popped from the FIFO, then the silence row (index = candidate count).
#[derive(Debug, Clone, PartialEq)]
pub struct CacheUpdate {
    pub compressed: bool,
    pub kept: Vec<usize>,
}

/// Larger score first; equal scores by lowest index (`torch.topk(sorted=False)` leaves their order
/// undefined). `-0.0 == 0.0`, as in torch.
fn by_score_desc(scores: &[f32]) -> impl Fn(&usize, &usize) -> Ordering + '_ {
    move |&a, &b| scores[b].partial_cmp(&scores[a]).unwrap_or(Ordering::Equal).then(a.cmp(&b))
}

/// Indices of the `k` largest of `scores` (all of them when `k >= len`), in no particular order.
fn topk(scores: &[f32], k: usize) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..scores.len()).collect();
    let k = k.min(idx.len());
    if k < idx.len() && k > 0 {
        idx.select_nth_unstable_by(k - 1, by_score_desc(scores));
    }
    idx.truncate(k);
    idx
}

impl SpeakerCache {
    pub fn new(cfg: &Nemotron3DiarConfig) -> Self {
        Self {
            fifo_len: cfg.fifo_len,
            update_period: cfg.update_period,
            cache_len: cfg.cache_len,
            silence_per_spk: cfg.silence_per_spk,
            threshold: cfg.score_threshold,
            latest_boost: cfg.latest_boost,
            min_positive: cfg.min_positive,
            strong_boosted: cfg.strong_boosted,
            weak_boosted: cfg.weak_boosted,
            cache: Vec::with_capacity(cfg.cache_len),
            fifo: Vec::new(),
            is_compressed: false,
            candidates: Vec::new(),
            base_scores: Vec::new(),
        }
    }

    /// Source ids of the rows the next step attends to ahead of its chunk: cache rows, then FIFO rows.
    pub fn step_sources(&self) -> Vec<i32> {
        self.cache.iter().map(|r| r.0).chain(self.fifo.iter().copied()).collect()
    }

    pub fn cache_sources(&self) -> Vec<i32> {
        self.cache.iter().map(|r| r.0).collect()
    }

    /// Cache rows with their stored probabilities (zero for silence rows).
    pub fn cache_rows(&self) -> &[(i32, [f32; N_SPK])] {
        &self.cache
    }

    fn num_popped(&self, n_fifo: usize) -> usize {
        if n_fifo <= self.fifo_len {
            return 0;
        }
        self.update_period.max(n_fifo - self.fifo_len).min(n_fifo)
    }

    /// Push a processed step. `probs80` holds the pooled probabilities of the whole step input in
    /// order: cache rows, FIFO rows, the chunk, its look-ahead. The chunk's `num_chunk_frames` frames
    /// (sources `chunk_src0..`) join the FIFO; on overflow its oldest frames move to the cache, which
    /// is compressed once it holds more than `cache_len` rows.
    pub fn update(&mut self, probs80: &[[f32; N_SPK]], chunk_src0: i32, num_chunk_frames: usize) -> CacheUpdate {
        let (n_cache, n_fifo) = (self.cache.len(), self.fifo.len());
        let chunk_start = n_cache + n_fifo;
        assert!(
            probs80.len() >= chunk_start + num_chunk_frames,
            "probs80 has {} rows, step needs {}",
            probs80.len(),
            chunk_start + num_chunk_frames
        );
        let mut fifo: Vec<i32> = std::mem::take(&mut self.fifo);
        fifo.extend((0..num_chunk_frames as i32).map(|j| chunk_src0 + j));
        let n_popped = self.num_popped(fifo.len());
        let mut out = CacheUpdate { compressed: false, kept: Vec::new() };
        if n_popped > 0 {
            // FIFO rows' probabilities: the FIFO part then the chunk part of this step's input.
            let fifo_probs = probs80[n_cache..n_cache + n_fifo].iter().chain(&probs80[chunk_start..chunk_start + num_chunk_frames]);
            // An uncompressed cache holds plain chunk frames, whose probabilities this step re-estimates;
            // a compressed one keeps the probabilities stored with its rows.
            let mut cand: Vec<(i32, [f32; N_SPK])> = Vec::with_capacity(n_cache + n_popped);
            if self.is_compressed {
                cand.extend_from_slice(&self.cache);
            } else {
                cand.extend(self.cache.iter().zip(&probs80[..n_cache]).map(|(r, p)| (r.0, *p)));
            }
            cand.extend(fifo[..n_popped].iter().copied().zip(fifo_probs.copied()));
            fifo.drain(..n_popped);
            if cand.len() > self.cache_len {
                self.candidates = cand;
                out.kept = self.compress();
                out.compressed = true;
                self.is_compressed = true;
                self.apply_kept(&out.kept);
            } else {
                self.cache = cand;
            }
        }
        self.fifo = fifo;
        out
    }

    /// `_get_frame_scores` plus the latest-frames boost, speaker-major with `silence_per_spk` `+inf`
    /// rows after each speaker's frames.
    fn base_scores(&self) -> Vec<f32> {
        let n = self.candidates.len();
        let n_scored = n + self.silence_per_spk;
        let t = self.threshold;
        let ln_half = 0.5f64.ln() as f32;
        let mut s = vec![f32::INFINITY; N_SPK * n_scored];
        let mut n_positive = [0usize; N_SPK];
        for (f, (_, p)) in self.candidates.iter().enumerate() {
            let lp: [f32; N_SPK] = std::array::from_fn(|k| p[k].max(t).ln());
            let lc: [f32; N_SPK] = std::array::from_fn(|k| (1.0 - p[k]).max(t).ln());
            let sum_lc = lc.iter().fold(0.0f32, |a, &v| a + v); // torch sums the 8 sequentially
            for k in 0..N_SPK {
                let v = if p[k] > 0.5 { lp[k] - lc[k] + sum_lc - ln_half } else { f32::NEG_INFINITY };
                if v > 0.0 {
                    n_positive[k] += 1;
                }
                s[k * n_scored + f] = v;
            }
        }
        for k in 0..N_SPK {
            let enough = n_positive[k] >= self.min_positive;
            for (f, (_, p)) in self.candidates.iter().enumerate() {
                let v = &mut s[k * n_scored + f];
                // speech frames that do not score positive are dropped once the speaker has enough that do
                if enough && p[k] > 0.5 && !(*v > 0.0) {
                    *v = f32::NEG_INFINITY;
                }
                // frames beyond the cache capacity are the ones popped from the FIFO
                if f >= self.cache_len {
                    *v += self.latest_boost;
                }
            }
        }
        s
    }

    /// `_compress`: returns the kept candidate indices (silence row = candidate count).
    fn compress(&mut self) -> Vec<usize> {
        let n = self.candidates.len();
        let n_scored = n + self.silence_per_spk;
        self.base_scores = self.base_scores();
        let mut s = self.base_scores.clone();
        let ln_half = 0.5f64.ln();
        for (count, boost) in [(self.strong_boosted, (-2.0 * ln_half) as f32), (self.weak_boosted, (-ln_half) as f32)] {
            for k in 0..N_SPK {
                let col = &mut s[k * n_scored..k * n_scored + n];
                for f in topk(col, count) {
                    col[f] += boost;
                }
            }
        }
        let sentinel = n_scored * N_SPK;
        let mut picks: Vec<usize> =
            topk(&s, self.cache_len).into_iter().map(|i| if s[i] == f32::NEG_INFINITY { sentinel } else { i }).collect();
        picks.sort_unstable();
        picks.into_iter().map(|i| if i == sentinel { n } else { (i % n_scored).min(n) }).collect()
    }

    fn apply_kept(&mut self, kept: &[usize]) {
        let n = self.candidates.len();
        self.cache.clear();
        self.cache.extend(kept.iter().map(|&k| if k >= n { (SILENCE, [0.0; N_SPK]) } else { self.candidates[k] }));
    }

    /// Scores of the last compression before the top-k boosts (they do not depend on how ties are
    /// broken), speaker-major `[spk * n_scored + frame]`, with `+inf` silence rows. For replay tests.
    pub fn last_base_scores(&self) -> &[f32] {
        &self.base_scores
    }

    /// Number of candidates of the last compression (the silence row's index in `kept`).
    pub fn last_n_candidates(&self) -> usize {
        self.candidates.len()
    }

    /// Rebuild the cache from the last compression's candidates with another selection, e.g. a
    /// reference's whose equal scores were ordered differently.
    pub fn replace_kept(&mut self, kept: &[usize]) {
        assert!(self.is_compressed, "replace_kept before any compression");
        self.apply_kept(kept);
    }
}
