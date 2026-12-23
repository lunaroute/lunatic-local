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
    /// speaker-major: `[spk * n_scored + frame]`, `n_scored = candidates + silence_per_spk`. Kept for
    /// the replay test only.
    #[cfg(test)]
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
    move |&a, &b| {
        let sa = if scores[a] == 0.0 { 0.0 } else { scores[a] };
        let sb = if scores[b] == 0.0 { 0.0 } else { scores[b] };
        sb.total_cmp(&sa).then(a.cmp(&b))
    }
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
            #[cfg(test)]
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
        let mut s = self.base_scores();
        #[cfg(test)]
        {
            self.base_scores = s.clone();
        }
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nemotron3_diar::refdata::RefDir;
    use std::path::Path;

    const REAL_CONFIG: &str = include_str!("../../tests/fixtures/nemotron3_diar_config.json");

    fn real_cfg() -> Nemotron3DiarConfig {
        Nemotron3DiarConfig::from_json(REAL_CONFIG).unwrap()
    }

    impl SpeakerCache {
        /// Rebuild the cache from the last compression's candidates with another selection, e.g. a
        /// reference's whose equal scores were ordered differently.
        fn replace_kept(&mut self, kept: &[usize]) {
            assert!(self.is_compressed, "replace_kept before any compression");
            let n = self.candidates.len();
            assert!(kept.len() == self.cache_len && kept.iter().all(|&k| k <= n), "bad kept list");
            self.apply_kept(kept);
        }
    }

    #[test]
    fn silence_rows_store_zero_probabilities() {
        let mut p = vec![[0.01f32; 8]; 380];
        p.iter_mut().for_each(|r| r[0] = 0.9);
        let mut c = SpeakerCache::new(&real_cfg());
        assert!(c.update(&p, 0, 340).compressed);
        let n_silence = c.cache.iter().filter(|(s, _)| *s == SILENCE).count();
        assert_eq!(n_silence, 8);
        assert!(c.cache.iter().filter(|(s, _)| *s == SILENCE).all(|(_, p)| *p == [0.0f32; 8]));
    }

    /// Multiset (sorted bit patterns) of the base scores of a kept list. Kept entries are speaker-major
    /// candidate frame indices; the candidate count `n` marks a speaker's silence row (+inf) for the first
    /// 8 occurrences and a sentinel (-inf pick) after them.
    fn base_multiset(c: &SpeakerCache, kept: &[usize]) -> Vec<u32> {
        let (base, n) = (&c.base_scores, c.candidates.len());
        let n_scored = base.len() / 8;
        let mut spk = 0;
        let mut out: Vec<f32> = kept
            .iter()
            .map(|&k| {
                if k == n {
                    spk += 1;
                    if spk <= 8 { f32::INFINITY } else { f32::NEG_INFINITY }
                } else {
                    assert!(spk < 8 && k < n, "kept index {k} after all speaker groups");
                    base[spk * n_scored + k]
                }
            })
            .collect();
        out.sort_by(|a, b| a.total_cmp(b));
        out.iter().map(|v| v.to_bits()).collect()
    }

    #[test]
    fn replay_matches_reference_steps() {
        let Ok(root) = std::env::var("NEMOTRON_DIAR_REF") else {
            eprintln!("skip: NEMOTRON_DIAR_REF not set");
            return;
        };
        let cfg = real_cfg();
        for clip in ["lisp2m", "en2002b"] {
            let r = RefDir::open(&Path::new(&root).join(clip)).unwrap();
            let n_steps = r.n_steps();
            assert!(n_steps > 0, "{clip}: no steps");
            let mut c = SpeakerCache::new(&cfg);
            let (mut n_compressed, mut n_tie) = (0, 0);
            for i in 0..n_steps {
                let name = |f: &str| format!("step{i:05}_{f}");
                let mut want = r.i32(&name("cache_src")).unwrap().0;
                want.extend(r.i32(&name("fifo_src")).unwrap().0);
                assert_eq!(c.step_sources(), want, "{clip} step {i}: step input rows");
                let (p, shape) = r.f32(&name("probs80")).unwrap();
                assert_eq!(shape[1], 8);
                let probs: Vec<[f32; 8]> = p.chunks_exact(8).map(|r| r.try_into().unwrap()).collect();
                let chunk_start = r.scalar(&name("chunk_start")).unwrap() as i32;
                let n_chunk = r.scalar(&name("num_chunk_frames")).unwrap() as usize;
                let up = c.update(&probs, chunk_start, n_chunk);
                assert_eq!(up.compressed, r.scalar(&name("compressed")).unwrap() != 0, "{clip} step {i}");
                let want_after = r.i32(&name("cache_src_after")).unwrap().0;
                if up.compressed {
                    n_compressed += 1;
                    let ref_kept: Vec<usize> = r.i32(&name("kept")).unwrap().0.iter().map(|&k| k as usize).collect();
                    let mine = base_multiset(&c, &up.kept); // also checks the speaker-group layout of `kept`
                    if up.kept != ref_kept {
                        // torch.topk(sorted=False) leaves the order among equal scores undefined. Accept a
                        // selection whose scores before the top-k boosts (which do not depend on how ties were
                        // broken) form the same multiset as the reference's; then adopt the reference's.
                        let theirs = base_multiset(&c, &ref_kept);
                        assert_eq!(mine, theirs, "{clip} step {i}: kept sets differ beyond ties");
                        n_tie += 1;
                        c.replace_kept(&ref_kept);
                    }
                }
                assert_eq!(c.cache_sources(), want_after, "{clip} step {i}: cache after update");
            }
            println!("{clip}: replayed {n_steps} steps, {n_compressed} compressions, {n_tie} needed the tie rule");
        }
    }
}
