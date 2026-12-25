//! Cohere Transcribe 2.0 (`cohere_asr_v2`, both Nano 0.45B and Full 2.15B) config and tokenizer.

use anyhow::{bail, Context, Result};
use half::f16;
use std::collections::HashMap;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WeightFmt {
    Bf16,
    F16,
    Q8_0,
    Q5_0,
    Q4_1,
    Q4_0,
}

impl WeightFmt {
    pub fn from_str(s: &str) -> Result<Self> {
        match s.to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "f16" | "fp16" => Ok(Self::F16),
            "q8" | "q8_0" => Ok(Self::Q8_0),
            "q5" | "q5_0" => Ok(Self::Q5_0),
            "q4_1" => Ok(Self::Q4_1),
            "q4" | "q4_0" => Ok(Self::Q4_0),
            other => bail!("unknown weight format '{other}' (expected bf16, f16, q8_0, q5_0, q4_1, q4_0)"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CohereQuant {
    pub enc: WeightFmt,
    pub dec: WeightFmt,
}

impl CohereQuant {
    /// Parse a preset (`hybrid_q4`, `hybrid_q4_1`, `hybrid`, `q8_q4`, `q8_q4_1`, `q5_q4`,
    /// `bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`/`q4`) or explicit `<enc>:<dec>` pair.
    pub fn from_str(s: &str) -> Result<Self> {
        let lower = s.to_ascii_lowercase();
        if let Some((e, d)) = lower.split_once(':') {
            return Ok(Self { enc: WeightFmt::from_str(e)?, dec: WeightFmt::from_str(d)? });
        }
        match lower.as_str() {
            "hybrid_q4" | "auto" | "f16_q4" => Ok(Self { enc: WeightFmt::F16, dec: WeightFmt::Q4_0 }),
            "hybrid_q4_1" | "f16_q4_1" => Ok(Self { enc: WeightFmt::F16, dec: WeightFmt::Q4_1 }),
            "hybrid" | "f16_q8" => Ok(Self { enc: WeightFmt::F16, dec: WeightFmt::Q8_0 }),
            "q8_q4" => Ok(Self { enc: WeightFmt::Q8_0, dec: WeightFmt::Q4_0 }),
            "q8_q4_1" => Ok(Self { enc: WeightFmt::Q8_0, dec: WeightFmt::Q4_1 }),
            "q5_q4" => Ok(Self { enc: WeightFmt::Q5_0, dec: WeightFmt::Q4_0 }),
            "q5_q4_1" => Ok(Self { enc: WeightFmt::Q5_0, dec: WeightFmt::Q4_1 }),
            "bf16" => Ok(Self { enc: WeightFmt::Bf16, dec: WeightFmt::Bf16 }),
            "f16" | "fp16" => Ok(Self { enc: WeightFmt::F16, dec: WeightFmt::F16 }),
            "q8" | "q8_0" => Ok(Self { enc: WeightFmt::Q8_0, dec: WeightFmt::Q8_0 }),
            "q5" | "q5_0" => Ok(Self { enc: WeightFmt::Q5_0, dec: WeightFmt::Q5_0 }),
            "q4_1" => Ok(Self { enc: WeightFmt::Q4_1, dec: WeightFmt::Q4_1 }),
            "q4" | "q4_0" => Ok(Self { enc: WeightFmt::Q4_0, dec: WeightFmt::Q4_0 }),
            other => bail!(
                "unknown Cohere quant '{other}' (expected bf16, f16, q8_0, q5_0, q4_1, q4_0, hybrid, hybrid_q4, q8_q4, q8_q4_1, or <enc>:<dec>)"
            ),
        }
    }
}

#[derive(Debug, Clone)]
pub struct WordTimestamp {
    pub word: String,
    pub start: f64,
    pub end: f64,
}

#[derive(Debug, Clone, Default)]
pub struct CohereTiming {
    pub audio_s: f64,
    pub mel_ms: f64,
    pub enc_ms: f64,
    pub dec_ms: f64,
    pub total_ms: f64,
    pub enc_frames: usize,
    pub n_tokens: usize,
    pub words: Vec<WordTimestamp>,
    pub timestamps_exact: bool,
    /// Whisper decoder silence probability at `<|startoftranscript|>` (`None` for non-Whisper or models without `<|nospeech|>`).
    pub no_speech_prob: Option<f32>,
    /// Mean log-probability of Whisper generated tokens (including EOS).
    pub avg_logprob: Option<f32>,
    /// Text compression ratio for Whisper hallucination-loop detection.
    pub compression_ratio: Option<f32>,
    /// Pre-ASR Silero VAD elapsed time in milliseconds (`0.0` when VAD did not run).
    pub vad_ms: f64,
}

/// Character-proportional fallback word timestamps over `[offset_s, offset_s + duration_s]`.
pub fn estimate_word_timestamps(text: &str, offset_s: f64, duration_s: f64) -> Vec<WordTimestamp> {
    let words: Vec<&str> = text.split_whitespace().collect();
    if words.is_empty() || duration_s <= 0.0 {
        return Vec::new();
    }
    let total_chars: usize = words.iter().map(|w| w.chars().count().max(1)).sum();
    let mut out = Vec::with_capacity(words.len());
    let mut acc = 0usize;
    for w in words {
        let len = w.chars().count().max(1);
        let start = offset_s + duration_s * (acc as f64 / total_chars as f64);
        acc += len;
        let end = offset_s + duration_s * (acc as f64 / total_chars as f64);
        out.push(WordTimestamp {
            word: w.to_string(),
            start: (start * 100.0).round() / 100.0,
            end: (end * 100.0).round() / 100.0,
        });
    }
    out
}

/// Choose a peak within the inclusive DTW span, keeping the earliest frame on ties.
fn dtw_trim_peak(row: &[f32], start: usize, end: usize) -> usize {
    let peak = |lo: usize, hi: usize| {
        (lo..=hi).fold(lo, |best, f| if row[f] > row[best] { f } else { best })
    };
    let strongest = peak(start, end);
    // The three-frame median can leave a residual sink in the first or last
    // two encoder frames. Only reconsider such peaks, and only if there is
    // room for two distinct five-frame (~400 ms) regions. Interior peaks and
    // short spans keep their original timing, important for streaming overlap.
    const WIDTH: usize = 5;
    let at_edge = |f: usize| f < 2 || f + 2 >= row.len();
    if !at_edge(strongest) || end - start + 1 < 2 * WIDTH {
        return strongest;
    }
    // Rank by local support rather than one tall spike. Discount boundary
    // frames only for ranking; trim with the unmodified peak and weights so
    // real speech can still extend all the way to the clip boundary.
    let mut best_start = start;
    let mut best_mass = 0.0;
    for lo in start..=end + 1 - WIDTH {
        let mass = (lo..lo + WIDTH)
            .map(|f| if at_edge(f) { 0.25 * row[f] } else { row[f] })
            .sum::<f32>();
        if mass > best_mass {
            best_mass = mass;
            best_start = lo;
        }
    }
    peak(best_start, best_start + WIDTH - 1)
}

/// Align generated Cohere ASR tokens to encoder frames via monotonic DTW over
/// layer/head-averaged cross-attention weights, then group SentencePiece tokens
/// into word-level timestamps (`[offset_s, offset_s + duration_s]`).
///
/// `attn_weights` has layout `[out_ids.len(), n_heads, stride]` where only the
/// first `t_enc` frames per head are valid.
pub fn align_word_timestamps_dtw(
    tok: &CohereAsrTokenizer,
    out_ids: &[u32],
    attn_weights: &[f32],
    n_heads: usize,
    t_enc: usize,
    stride: usize,
    offset_s: f64,
    duration_s: f64,
) -> Vec<WordTimestamp> {
    if out_ids.is_empty() || n_heads == 0 || t_enc == 0 || stride < t_enc || duration_s <= 0.0 {
        return Vec::new();
    }
    let word_spans = tok.decode_word_token_spans(out_ids);
    if word_spans.is_empty() {
        return Vec::new();
    }

    // Collect only non-special token indices that participate in words.
    let mut tok_indices: Vec<usize> = Vec::with_capacity(out_ids.len());
    for &(ref _w, s, e) in &word_spans {
        for idx in s..=e {
            if tok_indices.last().copied() != Some(idx) {
                tok_indices.push(idx);
            }
        }
    }
    let n_tok = tok_indices.len();
    if n_tok == 0 {
        return Vec::new();
    }

    // 1. Average cross-attention weights across heads into [n_tok, t_enc].
    let mut clean = vec![0.0f32; n_tok * t_enc];
    let inv_h = 1.0f32 / n_heads as f32;
    for (row_i, &orig_i) in tok_indices.iter().enumerate() {
        let base_tok = orig_i * n_heads * stride;
        if base_tok + n_heads * stride > attn_weights.len() {
            return estimate_word_timestamps(&tok.decode(out_ids), offset_s, duration_s);
        }
        let row = &mut clean[row_i * t_enc..(row_i + 1) * t_enc];
        for p in 0..t_enc {
            let mut acc = 0.0f32;
            for h in 0..n_heads {
                let w = attn_weights[base_tok + h * stride + p];
                if w.is_finite() && w > 0.0 {
                    acc += w;
                }
            }
            row[p] = acc * inv_h;
        }
    }

    // 2. Suppress stationary cross-token attention sinks (frame 0 and interior
    //    silence/register frames that attract high mass on every token regardless
    //    of word position, especially in Cohere Transcribe 2.0 Full's 8-layer
    //    decoder). Using the per-frame median across tokens leaves localized speech
    //    peaks intact while removing constant sinks of any frame width.
    if n_tok >= 3 {
        let mut col = vec![0.0f32; n_tok];
        let mid = n_tok / 2;
        for p in 0..t_enc {
            for r in 0..n_tok {
                col[r] = clean[r * t_enc + p];
            }
            let (_, hi_ref, _) = col.select_nth_unstable_by(mid, f32::total_cmp);
            let hi = *hi_ref;
            let med = if n_tok % 2 == 1 {
                hi
            } else {
                let lo = col[..mid].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                0.5 * (lo + hi)
            };
            for r in 0..n_tok {
                let v = &mut clean[r * t_enc + p];
                *v = (*v - med).max(0.0);
            }
        }
    }

    // 3. Smooth each token row with a zero-padded 3-frame median filter (240ms at
    //    12.5 Hz) *before* z-scoring. Zero-padding the edges crushes isolated
    //    single-frame boundary spikes (e.g. residual frame-0 / end-frame sink
    //    variance, or sinks on 1-2 token clips) before they can inflate row
    //    variance or lure DTW into vertical stalls, while preserving genuine
    //    multi-frame speech starting at frame 0 or ending at t_enc - 1.
    if t_enc >= 3 {
        let mut tmp = vec![0.0f32; t_enc];
        let med3 = |a: f32, b: f32, c: f32| a.max(b).min(b.max(c)).min(a.max(c));
        for row_i in 0..n_tok {
            let row = &mut clean[row_i * t_enc..(row_i + 1) * t_enc];
            tmp[0] = med3(0.0, row[0], row[1]);
            tmp[t_enc - 1] = med3(row[t_enc - 2], row[t_enc - 1], 0.0);
            for p in 1..(t_enc - 1) {
                tmp[p] = med3(row[p - 1], row[p], row[p + 1]);
            }
            row.copy_from_slice(&tmp);
        }
    }

    // 4. Z-score normalize each cleaned token row across 0..t_enc for DTW.
    let mut mat = vec![0.0f32; n_tok * t_enc];
    for row_i in 0..n_tok {
        let src = &clean[row_i * t_enc..(row_i + 1) * t_enc];
        let dst = &mut mat[row_i * t_enc..(row_i + 1) * t_enc];
        let sum: f64 = src.iter().map(|&v| v as f64).sum();
        let mean = (sum / t_enc as f64) as f32;
        let var: f64 = src.iter().map(|&v| {
            let d = (v - mean) as f64;
            d * d
        }).sum();
        let std = (var / t_enc as f64).sqrt();
        if std >= 1e-6 {
            let inv_std = (1.0 / std) as f32;
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = (s - mean) * inv_std;
            }
        }
    }

    // 5. Monotonic DTW on cost = -mat from (0, 0) to (n_tok, t_enc).
    let cols = t_enc + 1;
    let mut dp = vec![f32::INFINITY; (n_tok + 1) * cols];
    let mut trace = vec![0u8; (n_tok + 1) * cols]; // 0 = diag, 1 = up (adv tok), 2 = left (adv frame)
    dp[0] = 0.0;
    for i in 1..=n_tok {
        for j in 1..=t_enc {
            let cost = -mat[(i - 1) * t_enc + (j - 1)];
            let c_diag = dp[(i - 1) * cols + (j - 1)];
            let c_up = dp[(i - 1) * cols + j];
            let c_left = dp[i * cols + (j - 1)];
            let (best, dir) = if c_diag <= c_up && c_diag <= c_left {
                (c_diag, 0u8)
            } else if c_up <= c_left {
                (c_up, 1u8)
            } else {
                (c_left, 2u8)
            };
            dp[i * cols + j] = cost + best;
            trace[i * cols + j] = dir;
        }
    }

    // Backtrack to find [start_frame, end_frame] (inclusive) for each row_i in 0..n_tok.
    let mut tok_start = vec![usize::MAX; n_tok];
    let mut tok_end = vec![0usize; n_tok];
    let mut i = n_tok;
    let mut j = t_enc;
    while i > 0 && j > 0 {
        let r = i - 1;
        let f = j - 1;
        if f < tok_start[r] {
            tok_start[r] = f;
        }
        if f > tok_end[r] {
            tok_end[r] = f;
        }
        match trace[i * cols + j] {
            0 => {
                i -= 1;
                j -= 1;
            }
            1 => {
                i -= 1;
            }
            _ => {
                j -= 1;
            }
        }
    }

    // 6. Trim leading/trailing silence and inter-word pauses absorbed by a token's
    //    DTW span by expanding outward from the token's local attention peak
    //    within [s, e]. Because [ns, ne] is a subset of [s, e], monotonicity is
    //    preserved while words no longer swallow multi-second pauses.
    for r in 0..n_tok {
        let s = tok_start[r];
        let e = tok_end[r];
        if s < e {
            let row = &clean[r * t_enc..(r + 1) * t_enc];
            let pk_f = dtw_trim_peak(row, s, e);
            let pk = row[pk_f];
            if pk > 1e-6 {
                let thr = 0.25 * pk;
                let mut ns = pk_f;
                while ns > s && row[ns - 1] >= thr {
                    ns -= 1;
                }
                let mut ne = pk_f;
                while ne < e && row[ne + 1] >= thr {
                    ne += 1;
                }
                tok_start[r] = ns.saturating_sub(1).max(s);
                tok_end[r] = (ne + 1).min(e);
            }
        }
    }

    // Build lookup from original token index -> row_i in tok_indices.
    let mut orig_to_row = vec![usize::MAX; out_ids.len()];
    for (row_i, &orig_i) in tok_indices.iter().enumerate() {
        orig_to_row[orig_i] = row_i;
    }

    let frame_s = duration_s / t_enc as f64;
    let mut out = Vec::with_capacity(word_spans.len());
    let mut prev_end = offset_s;
    for (word, s_idx, e_idx) in word_spans {
        let mut f_min = usize::MAX;
        let mut f_max = 0usize;
        for orig_i in s_idx..=e_idx {
            let r = orig_to_row[orig_i];
            if r != usize::MAX && tok_start[r] != usize::MAX {
                f_min = f_min.min(tok_start[r]);
                f_max = f_max.max(tok_end[r]);
            }
        }
        let (start, end) = if f_min == usize::MAX {
            (prev_end, (prev_end + frame_s).min(offset_s + duration_s))
        } else {
            let st = (offset_s + f_min as f64 * frame_s)
                .max(prev_end)
                .min(offset_s + duration_s);
            let en = (offset_s + (f_max + 1) as f64 * frame_s)
                .max(st)
                .min(offset_s + duration_s);
            (st, en)
        };
        prev_end = end;
        out.push(WordTimestamp {
            word,
            start: (start * 100.0).round() / 100.0,
            end: (end * 100.0).round() / 100.0,
        });
    }
    out
}

impl CohereTiming {
    pub fn rtfx(&self) -> f64 {
        if self.total_ms > 0.0 {
            self.audio_s / (self.total_ms * 1e-3)
        } else {
            0.0
        }
    }
    pub fn dec_tok_s(&self) -> f64 {
        if self.dec_ms > 0.0 {
            self.n_tokens as f64 / (self.dec_ms * 1e-3)
        } else {
            0.0
        }
    }
}

/// Quantize a `[rows, k]` F32 matrix into Q8_0 (`codes: i8 [rows*k]`, `params: f16 [rows*(k/32)]`) in parallel.
pub fn quantize_q8_0_rows(data: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u16>) {
    debug_assert_eq!(data.len(), rows * k);
    debug_assert_eq!(k % 32, 0);
    let nb = k / 32;
    let mut codes = vec![0u8; rows * k];
    let mut params = vec![0u16; rows * nb];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(12);
    let chunk_rows = rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= rows {
                break;
            }
            let cnt = chunk_rows.min(rows - r0);
            let (cc, ct) = c_rest.split_at_mut(cnt * k);
            let (pc, pt) = p_rest.split_at_mut(cnt * nb);
            c_rest = ct;
            p_rest = pt;
            let src = &data[r0 * k..(r0 + cnt) * k];
            s.spawn(move || {
                for r in 0..cnt {
                    let sr = &src[r * k..(r + 1) * k];
                    let cr = &mut cc[r * k..(r + 1) * k];
                    let pr = &mut pc[r * nb..(r + 1) * nb];
                    for b in 0..nb {
                        let sb = &sr[b * 32..(b + 1) * 32];
                        let mut amax = 0.0f32;
                        for &v in sb {
                            amax = amax.max(v.abs());
                        }
                        let d_h = f16::from_f32(amax * (1.0 / 127.0));
                        pr[b] = d_h.to_bits();
                        let d = d_h.to_f32();
                        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                        let cb = &mut cr[b * 32..(b + 1) * 32];
                        for j in 0..32 {
                            let q = (sb[j] * inv_d).round().clamp(-127.0, 127.0) as i8;
                            cb[j] = q as u8;
                        }
                    }
                }
            });
        }
    });
    (codes, params)
}

/// Quantize a `[rows, k]` F32 matrix into GGUF Q4_1 (`codes: [rows*(k/2)]` + `params: [rows*(k/32)]` half2(d, m)).
pub fn quantize_q4_1_rows(data: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u16>) {
    debug_assert_eq!(data.len(), rows * k);
    debug_assert_eq!(k % 32, 0);
    let nb = k / 32;
    let mut codes = vec![0u8; rows * (k / 2)];
    let mut params = vec![0u16; rows * nb * 2];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(12);
    let chunk_rows = rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= rows {
                break;
            }
            let cnt = chunk_rows.min(rows - r0);
            let (cc, ct) = c_rest.split_at_mut(cnt * (k / 2));
            let (pc, pt) = p_rest.split_at_mut(cnt * nb * 2);
            c_rest = ct;
            p_rest = pt;
            let src = &data[r0 * k..(r0 + cnt) * k];
            s.spawn(move || {
                for r in 0..cnt {
                    let sr = &src[r * k..(r + 1) * k];
                    let cr = &mut cc[r * (k / 2)..(r + 1) * (k / 2)];
                    let pr = &mut pc[r * nb * 2..(r + 1) * nb * 2];
                    for b in 0..nb {
                        let sb = &sr[b * 32..(b + 1) * 32];
                        let mut vmin = f32::INFINITY;
                        let mut vmax = f32::NEG_INFINITY;
                        for &v in sb {
                            if v < vmin {
                                vmin = v;
                            }
                            if v > vmax {
                                vmax = v;
                            }
                        }
                        let d_h = f16::from_f32((vmax - vmin) * (1.0 / 15.0));
                        let m_h = f16::from_f32(vmin);
                        pr[b * 2] = d_h.to_bits();
                        pr[b * 2 + 1] = m_h.to_bits();
                        let d = d_h.to_f32();
                        let m = m_h.to_f32();
                        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                        let cb = &mut cr[b * 16..(b + 1) * 16];
                        for j in 0..16 {
                            let q0 = ((sb[j] - m) * inv_d).round().clamp(0.0, 15.0) as u8;
                            let q1 = ((sb[j + 16] - m) * inv_d).round().clamp(0.0, 15.0) as u8;
                            cb[j] = q0 | (q1 << 4);
                        }
                    }
                }
            });
        }
    });
    (codes, params)
}

/// Quantize a `[rows, k]` F32 matrix into GGUF Q5_0 (`codes: [rows*(k/2)]` + `params: [rows*(k/32)]` 6B = [d_f16, qh_u32]).
pub fn quantize_q5_0_rows(data: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u16>) {
    debug_assert_eq!(data.len(), rows * k);
    debug_assert_eq!(k % 32, 0);
    let nb = k / 32;
    let mut codes = vec![0u8; rows * (k / 2)];
    let mut params = vec![0u16; rows * nb * 3];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(12);
    let chunk_rows = rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= rows {
                break;
            }
            let cnt = chunk_rows.min(rows - r0);
            let (cc, ct) = c_rest.split_at_mut(cnt * (k / 2));
            let (pc, pt) = p_rest.split_at_mut(cnt * nb * 3);
            c_rest = ct;
            p_rest = pt;
            let src = &data[r0 * k..(r0 + cnt) * k];
            s.spawn(move || {
                for r in 0..cnt {
                    let sr = &src[r * k..(r + 1) * k];
                    let cr = &mut cc[r * (k / 2)..(r + 1) * (k / 2)];
                    let pr = &mut pc[r * nb * 3..(r + 1) * nb * 3];
                    for b in 0..nb {
                        let sb = &sr[b * 32..(b + 1) * 32];
                        let mut amax = 0.0f32;
                        for &v in sb {
                            amax = amax.max(v.abs());
                        }
                        let d_h = f16::from_f32(amax * (1.0 / 15.5));
                        let d = d_h.to_f32();
                        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                        let cb = &mut cr[b * 16..(b + 1) * 16];
                        let mut qh = 0u32;
                        for j in 0..16 {
                            let q0 = ((sb[j] * inv_d).round() as i32 + 16).clamp(0, 31) as u32;
                            let q1 = ((sb[j + 16] * inv_d).round() as i32 + 16).clamp(0, 31) as u32;
                            cb[j] = ((q0 & 0xF) | ((q1 & 0xF) << 4)) as u8;
                            qh |= ((q0 >> 4) & 1) << j;
                            qh |= ((q1 >> 4) & 1) << (j + 16);
                        }
                        pr[b * 3] = d_h.to_bits();
                        pr[b * 3 + 1] = (qh & 0xFFFF) as u16;
                        pr[b * 3 + 2] = (qh >> 16) as u16;
                    }
                }
            });
        }
    });
    (codes, params)
}

/// Quantize a `[rows, k]` F32 matrix into GGUF Q4_0 (`codes: [rows*(k/2)]` + `params: f16 [rows*(k/32)]`).
pub fn quantize_q4_0_rows(data: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<u16>) {
    debug_assert_eq!(data.len(), rows * k);
    debug_assert_eq!(k % 32, 0);
    let nb = k / 32;
    let mut codes = vec![0u8; rows * (k / 2)];
    let mut params = vec![0u16; rows * nb];
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(12);
    let chunk_rows = rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= rows {
                break;
            }
            let cnt = chunk_rows.min(rows - r0);
            let (cc, ct) = c_rest.split_at_mut(cnt * (k / 2));
            let (pc, pt) = p_rest.split_at_mut(cnt * nb);
            c_rest = ct;
            p_rest = pt;
            let src = &data[r0 * k..(r0 + cnt) * k];
            s.spawn(move || {
                for r in 0..cnt {
                    let sr = &src[r * k..(r + 1) * k];
                    let cr = &mut cc[r * (k / 2)..(r + 1) * (k / 2)];
                    let pr = &mut pc[r * nb..(r + 1) * nb];
                    for b in 0..nb {
                        let sb = &sr[b * 32..(b + 1) * 32];
                        let mut amax = 0.0f32;
                        for &v in sb {
                            amax = amax.max(v.abs());
                        }
                        let d_h = f16::from_f32(amax * (1.0 / 7.5));
                        pr[b] = d_h.to_bits();
                        let d = d_h.to_f32();
                        let inv_d = if d > 0.0 { 1.0 / d } else { 0.0 };
                        let cb = &mut cr[b * 16..(b + 1) * 16];
                        for j in 0..16 {
                            let q0 = ((sb[j] * inv_d).round() as i32 + 8).clamp(0, 15) as u8;
                            let q1 = ((sb[j + 16] * inv_d).round() as i32 + 8).clamp(0, 15) as u8;
                            cb[j] = q0 | (q1 << 4);
                        }
                    }
                }
            });
        }
    });
    (codes, params)
}

#[derive(Debug, Clone)]
pub struct CohereAsrConfig {
    pub enc_layers: usize,
    pub enc_dim: usize,
    pub enc_heads: usize,
    pub enc_head_dim: usize,
    pub enc_inter: usize,
    pub enc_conv_kernel: usize,
    pub enc_ff_scale: f32,
    pub enc_rms_eps: f32,
    pub enc_rope_theta: f32,
    pub enc_sub_channels: usize,
    pub enc_sub_factor: usize,
    pub num_mel_bins: usize,

    pub dec_layers: usize,
    pub dec_dim: usize,
    pub dec_heads: usize,
    pub dec_kv_heads: usize,
    pub dec_head_dim: usize,
    pub dec_inter: usize,
    pub dec_rms_eps: f32,
    pub dec_rope_theta: f32,
    pub dec_max_pos: usize,
    pub vocab_size: usize,
    pub eos_token_id: u32,
    pub bos_token_id: u32,
    pub decoder_start_token_id: u32,
}

impl CohereAsrConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("config.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let root: serde_json::Value = serde_json::from_str(&txt).context("parse config.json")?;
        let mt = root.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
        if mt != "cohere_asr_v2" {
            bail!("expected model_type=\"cohere_asr_v2\", got \"{mt}\"");
        }
        let enc = root.get("encoder_config").context("missing encoder_config")?;
        let dec = root.get("decoder_config").context("missing decoder_config")?;

        let u = |v: &serde_json::Value, k: &str, def: usize| {
            v.get(k).and_then(|x| x.as_u64()).map(|x| x as usize).unwrap_or(def)
        };
        let f = |v: &serde_json::Value, k: &str, def: f32| {
            v.get(k).and_then(|x| x.as_f64()).map(|x| x as f32).unwrap_or(def)
        };
        let rope_theta = |v: &serde_json::Value| {
            v.get("rope_parameters")
                .and_then(|r| r.get("rope_theta"))
                .and_then(|x| x.as_f64())
                .map(|x| x as f32)
                .unwrap_or(10_000.0)
        };

        let enc_dim = u(enc, "hidden_size", 768);
        let enc_heads = u(enc, "num_attention_heads", 8);
        let enc_head_dim = u(enc, "head_dim", enc_dim / enc_heads);

        let dec_dim = u(dec, "hidden_size", 1024);
        let dec_heads = u(dec, "num_attention_heads", 8);
        let dec_kv_heads = u(dec, "num_key_value_heads", 4);
        let dec_head_dim = u(dec, "head_dim", dec_dim / dec_heads);

        Ok(Self {
            enc_layers: u(enc, "num_hidden_layers", 24),
            enc_dim,
            enc_heads,
            enc_head_dim,
            enc_inter: u(enc, "intermediate_size", enc_dim * 3),
            enc_conv_kernel: u(enc, "conv_kernel_size", 9),
            enc_ff_scale: f(enc, "feed_forward_residual_scale", 0.5),
            enc_rms_eps: f(enc, "rms_norm_eps", 2.44140625e-10),
            enc_rope_theta: rope_theta(enc),
            enc_sub_channels: u(enc, "subsampling_conv_channels", 256),
            enc_sub_factor: u(enc, "subsampling_factor", 8),
            num_mel_bins: u(enc, "num_mel_bins", 128),

            dec_layers: u(dec, "num_hidden_layers", 4),
            dec_dim,
            dec_heads,
            dec_kv_heads,
            dec_head_dim,
            dec_inter: u(dec, "intermediate_size", 3072),
            dec_rms_eps: f(dec, "rms_norm_eps", 2.44140625e-10),
            dec_rope_theta: rope_theta(dec),
            dec_max_pos: u(dec, "max_position_embeddings", 4096),
            vocab_size: u(dec, "vocab_size", u(&root, "vocab_size", 16_384)),
            eos_token_id: u(&root, "eos_token_id", 3) as u32,
            bos_token_id: u(&root, "bos_token_id", 4) as u32,
            decoder_start_token_id: u(&root, "decoder_start_token_id", 13_764) as u32,
        })
    }

    /// Output frame count after 3 stride-2 3x3 (pad=1) Conv2D subsampling layers.
    pub fn subsampled_len(&self, mel_frames: usize) -> usize {
        let mut t = mel_frames;
        let n_down = self.enc_sub_factor.trailing_zeros();
        for _ in 0..n_down {
            // floor((t + 2*1 - 3) / 2) + 1 = (t - 1) / 2 + 1 = (t + 1) / 2
            t = (t + 1) / 2;
        }
        t
    }
}

/// Minimal HuggingFace `tokenizer.json` decoder + prompt builder for Cohere Transcribe 2.0.
pub struct CohereAsrTokenizer {
    id_to_piece: Vec<String>,
    piece_to_id: HashMap<String, u32>,
    special_ids: std::collections::HashSet<u32>,
}

impl CohereAsrTokenizer {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let p = dir.join("tokenizer.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let root: serde_json::Value = serde_json::from_str(&txt).context("parse tokenizer.json")?;
        let vocab_obj = root
            .get("model")
            .and_then(|m| m.get("vocab"))
            .and_then(|v| v.as_object())
            .context("tokenizer.json missing model.vocab object")?;

        let mut max_id = vocab_obj.len();
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for a in added {
                if let Some(id) = a.get("id").and_then(|x| x.as_u64()) {
                    max_id = max_id.max(id as usize + 1);
                }
            }
        }
        let mut id_to_piece = vec![String::new(); max_id];
        let mut piece_to_id = HashMap::with_capacity(max_id);
        let mut special_ids = std::collections::HashSet::new();

        for (piece, id_v) in vocab_obj {
            if let Some(id) = id_v.as_u64() {
                let id_u = id as usize;
                if id_u < id_to_piece.len() {
                    id_to_piece[id_u] = piece.clone();
                }
                piece_to_id.insert(piece.clone(), id as u32);
            }
        }
        if let Some(added) = root.get("added_tokens").and_then(|v| v.as_array()) {
            for a in added {
                if let (Some(id), Some(content)) = (
                    a.get("id").and_then(|x| x.as_u64()),
                    a.get("content").and_then(|x| x.as_str()),
                ) {
                    let id_u = id as usize;
                    if id_u < id_to_piece.len() {
                        id_to_piece[id_u] = content.to_string();
                    }
                    piece_to_id.insert(content.to_string(), id as u32);
                    if a.get("special").and_then(|x| x.as_bool()).unwrap_or(false) {
                        special_ids.insert(id as u32);
                    }
                }
            }
        }
        Ok(Self { id_to_piece, piece_to_id, special_ids })
    }

    pub fn token_id(&self, piece: &str) -> Result<u32> {
        self.piece_to_id
            .get(piece)
            .copied()
            .with_context(|| format!("unknown Cohere ASR token '{piece}'"))
    }

    /// Build the 6-token prompt: `▁`, `<|startofcontext|>`, `<|startoftranscript|>`, `<|pnc|>`,
    /// `<|{mode}|>`, `<|{lang}|>`. Pass `lang = None` for automatic language (`<|unklang|>`).
    pub fn build_prompt(&self, lang: Option<&str>, mode: &str, pnc: bool) -> Result<Vec<u32>> {
        let lang_tok = match lang {
            Some(l) if !l.is_empty() && l != "auto" => format!("<|{l}|>"),
            _ => "<|unklang|>".to_string(),
        };
        let mode_tok = format!("<|{mode}|>");
        let pnc_tok = if pnc { "<|pnc|>" } else { "<|nopnc|>" };
        Ok(vec![
            self.token_id("▁")?,
            self.token_id("<|startofcontext|>")?,
            self.token_id("<|startoftranscript|>")?,
            self.token_id(pnc_tok)?,
            self.token_id(&mode_tok)?,
            self.token_id(&lang_tok)?,
        ])
    }

    /// Decode generated token IDs (skipping special tokens, applying SentencePiece `▁` -> space + `<0xXX>` byte fallback).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    bytes.push(b);
                    continue;
                }
            }
            for ch in piece.chars() {
                if ch == '▁' {
                    bytes.push(b' ');
                } else {
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        let s = String::from_utf8_lossy(&bytes);
        s.strip_prefix(' ').unwrap_or(&s).to_string()
    }

    /// Group generated token IDs into `(word, first_tok_idx, last_tok_idx)` spans
    /// using SentencePiece `▁` word boundaries (matching `decode()`), while emitting
    /// per-token (or per-character for byte-fallback) spans for CJK scripts that do not
    /// use whitespace separators.
    pub fn decode_word_token_spans(&self, ids: &[u32]) -> Vec<(String, usize, usize)> {
        let mut out: Vec<(String, usize, usize)> = Vec::new();
        let mut cur_bytes: Vec<u8> = Vec::new();
        let mut cur_start: Option<usize> = None;
        let mut cur_end: usize = 0;
        let mut byte_buf: Vec<u8> = Vec::new();
        let mut byte_start: Option<usize> = None;

        let flush = |out: &mut Vec<(String, usize, usize)>,
                     cur_bytes: &mut Vec<u8>,
                     cur_start: &mut Option<usize>,
                     cur_end: usize| {
            if let Some(st) = cur_start.take() {
                let s = String::from_utf8_lossy(cur_bytes);
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    out.push((trimmed.to_string(), st, cur_end));
                }
            }
            cur_bytes.clear();
        };

        for (i, &id) in ids.iter().enumerate() {
            if self.special_ids.contains(&id) {
                continue;
            }
            let Some(piece) = self.id_to_piece.get(id as usize) else {
                continue;
            };
            if piece.len() == 6 && piece.starts_with("<0x") && piece.ends_with('>') {
                if let Ok(b) = u8::from_str_radix(&piece[3..5], 16) {
                    if byte_start.is_none() {
                        byte_start = Some(i);
                    }
                    byte_buf.push(b);
                    if let Ok(s) = std::str::from_utf8(&byte_buf) {
                        let b_st = byte_start.take().unwrap_or(i);
                        if s.chars().any(is_cjk_char) {
                            flush(&mut out, &mut cur_bytes, &mut cur_start, cur_end);
                            out.push((s.to_string(), b_st, i));
                        } else if s.chars().all(is_cjk_punct) {
                            flush(&mut out, &mut cur_bytes, &mut cur_start, cur_end);
                            if let Some(prev) = out.last_mut() {
                                prev.0.push_str(s);
                                prev.2 = i;
                            } else {
                                out.push((s.to_string(), b_st, i));
                            }
                        } else {
                            if cur_start.is_none() {
                                cur_start = Some(b_st);
                            }
                            cur_end = i;
                            cur_bytes.extend_from_slice(&byte_buf);
                        }
                        byte_buf.clear();
                    }
                    continue;
                }
            }
            if !byte_buf.is_empty() {
                let b_st = byte_start.take().unwrap_or(i);
                if cur_start.is_none() {
                    cur_start = Some(b_st);
                }
                cur_end = i.saturating_sub(1);
                cur_bytes.extend_from_slice(&byte_buf);
                byte_buf.clear();
            }

            let mut cjk_buf = String::new();
            let flush_cjk = |out: &mut Vec<(String, usize, usize)>, cjk_buf: &mut String, idx: usize| {
                if !cjk_buf.is_empty() {
                    out.push((std::mem::take(cjk_buf), idx, idx));
                }
            };

            for ch in piece.chars() {
                if ch == '▁' || ch.is_whitespace() {
                    flush_cjk(&mut out, &mut cjk_buf, i);
                    flush(&mut out, &mut cur_bytes, &mut cur_start, cur_end);
                } else if is_cjk_char(ch) {
                    flush(&mut out, &mut cur_bytes, &mut cur_start, cur_end);
                    cjk_buf.push(ch);
                } else if is_cjk_punct(ch) {
                    flush_cjk(&mut out, &mut cjk_buf, i);
                    flush(&mut out, &mut cur_bytes, &mut cur_start, cur_end);
                    if let Some(prev) = out.last_mut() {
                        prev.0.push(ch);
                        prev.2 = i;
                    } else {
                        out.push((ch.to_string(), i, i));
                    }
                } else {
                    flush_cjk(&mut out, &mut cjk_buf, i);
                    if cur_start.is_none() {
                        cur_start = Some(i);
                    }
                    cur_end = i;
                    let mut buf = [0u8; 4];
                    cur_bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                }
            }
            flush_cjk(&mut out, &mut cjk_buf, i);
        }
        flush(&mut out, &mut cur_bytes, &mut cur_start, cur_end);
        out
    }
}

/// True for CJK ideographs, Kana, and Hangul scripts that do not use spaces between words.
pub fn is_cjk_char(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3040..=0x309F   // Hiragana
        | 0x30A0..=0x30FF // Katakana
        | 0x3400..=0x4DBF // CJK Unified Ideographs Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xAC00..=0xD7AF // Hangul Syllables
        | 0x1100..=0x11FF // Hangul Jamo
        | 0xF900..=0xFAFF // CJK Compatibility Ideographs
        | 0x20000..=0x2FA1F // CJK Extensions B..F & Compatibility Supplement
    )
}

fn is_cjk_punct(ch: char) -> bool {
    matches!(
        ch as u32,
        0x3000..=0x303F   // CJK Symbols and Punctuation (、。「」 etc.)
        | 0xFF01..=0xFF0F // Fullwidth punctuation (！＂＃...／)
        | 0xFF1A..=0xFF20 // Fullwidth ：；＜＝＞？＠
        | 0xFF3B..=0xFF40
        | 0xFF5B..=0xFF65
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subsampled_len_matches_three_stride2_convs() {
        let cfg = CohereAsrConfig {
            enc_layers: 24, enc_dim: 768, enc_heads: 8, enc_head_dim: 96, enc_inter: 2304,
            enc_conv_kernel: 9, enc_ff_scale: 0.5, enc_rms_eps: 2.44140625e-10, enc_rope_theta: 10_000.0,
            enc_sub_channels: 256, enc_sub_factor: 8, num_mel_bins: 128,
            dec_layers: 4, dec_dim: 1024, dec_heads: 8, dec_kv_heads: 4, dec_head_dim: 128,
            dec_inter: 3072, dec_rms_eps: 2.44140625e-10, dec_rope_theta: 10_000.0, dec_max_pos: 4096,
            vocab_size: 16384, eos_token_id: 3, bos_token_id: 4, decoder_start_token_id: 13764,
        };
        assert_eq!(cfg.subsampled_len(1002), 126);
        assert_eq!(cfg.subsampled_len(2568), 321);
        assert_eq!(cfg.subsampled_len(3500), 438);
    }

    #[test]
    fn tokenizer_decodes_sentencepiece_and_byte_fallback() {
        let tok = CohereAsrTokenizer {
            id_to_piece: vec![
                "<|endoftext|>".into(),
                "▁Hello".into(),
                "▁".into(),
                "<0xC3>".into(),
                "<0xA9>".into(),
            ],
            piece_to_id: HashMap::new(),
            special_ids: [0u32].into_iter().collect(),
        };
        assert_eq!(tok.decode(&[1, 2, 3, 4, 0]), "Hello é");
    }

    #[test]
    fn dtw_word_timestamps_track_cross_attention_peaks_with_trailing_silence() {
        let tok = CohereAsrTokenizer {
            id_to_piece: vec![
                "<|endoftext|>".into(),
                "▁hello".into(),
                "▁wor".into(),
                "ld".into(),
            ],
            piece_to_id: HashMap::new(),
            special_ids: [0u32].into_iter().collect(),
        };
        // 50 encoder frames = 4.0s (0.08s/frame); speech happens in frames 5..20,
        // followed by 2.4s of trailing silence (frames 20..50).
        let ids = [1u32, 2, 3];
        let n_heads = 2;
        let t_enc = 50;
        let stride = 64;
        let mut w = vec![0.01f32; ids.len() * n_heads * stride];
        // Token 0 ("▁hello") peaks around frames 6..10
        for h in 0..n_heads {
            for p in 6..=10 {
                w[(0 * n_heads + h) * stride + p] = 0.25;
            }
            // Token 1 ("▁wor") peaks around frames 12..15
            for p in 12..=15 {
                w[(1 * n_heads + h) * stride + p] = 0.25;
            }
            // Token 2 ("ld") peaks around frames 16..19
            for p in 16..=19 {
                w[(2 * n_heads + h) * stride + p] = 0.25;
            }
        }
        let words = align_word_timestamps_dtw(&tok, &ids, &w, n_heads, t_enc, stride, 0.0, 4.0);
        assert_eq!(words.len(), 2);
        assert_eq!(words[0].word, "hello");
        assert_eq!(words[1].word, "world");
        // "hello" must finish well before the 2.4s trailing silence (unlike linear estimation which puts it at ~2.0s)
        assert!(words[0].end < 1.2, "hello end should be < 1.2s, got {}", words[0].end);
        assert!(words[1].start >= words[0].end);
        assert!(words[1].start < 1.5, "world start should be < 1.5s, got {}", words[1].start);
    }

    #[test]
    fn cjk_word_spans_emit_per_token_and_handle_mixed_latin_and_byte_fallback() {
        let tok = CohereAsrTokenizer {
            id_to_piece: vec![
                "<|endoftext|>".into(), // 0
                "今天".into(),          // 1 (2-char CJK token)
                "天".into(),            // 2
                "氣".into(),            // 3
                "。".into(),            // 4 (CJK punct attaches to previous)
                "我".into(),            // 5
                "用".into(),            // 6
                "i".into(),             // 7
                "Phone".into(),         // 8
                "<0xE5>".into(),        // 9  \
                "<0xA5>".into(),        // 10  } byte-fallback "好" (U+597D = E5 A5 BD)
                "<0xBD>".into(),        // 11 /
            ],
            piece_to_id: HashMap::new(),
            special_ids: [0u32].into_iter().collect(),
        };
        let ids = [1u32, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let spans = tok.decode_word_token_spans(&ids);
        let words: Vec<&str> = spans.iter().map(|(w, _, _)| w.as_str()).collect();
        assert_eq!(words, vec!["今天", "天", "氣。", "我", "用", "iPhone", "好"]);
        assert_eq!(spans[0], ("今天".into(), 0, 0));
        assert_eq!(spans[2], ("氣。".into(), 2, 3));
        assert_eq!(spans[5], ("iPhone".into(), 6, 7));
        assert_eq!(spans[6], ("好".into(), 8, 10));
    }

    fn test_tokenizer(pieces: &[&str]) -> CohereAsrTokenizer {
        CohereAsrTokenizer {
            id_to_piece: pieces.iter().map(|s| (*s).to_string()).collect(),
            piece_to_id: HashMap::new(),
            special_ids: [0u32].into_iter().collect(),
        }
    }

    #[test]
    fn dtw_resists_strong_frame0_attention_sink_across_all_heads() {
        // Reproduces Cohere Transcribe 2.0 Full's cross-attention sink where
        // ~20-35% of attention mass across every head and token lands on frame 0
        // (with token-to-token amplitude variance), while true speech peaks sit
        // monotonically across the utterance.
        let tok = test_tokenizer(&[
            "<|endoftext|>",
            "▁one",
            "▁two",
            "▁three",
            "▁four",
            "▁five",
            "▁six",
        ]);
        let ids = [1u32, 2, 3, 4, 5, 6];
        let n_heads = 8;
        let t_enc = 150; // 12.0s at 0.08s/frame
        let stride = 160;
        let mut w = vec![0.01f32; ids.len() * n_heads * stride];
        let centers = [20usize, 40, 60, 80, 100, 125];
        for (ti, &center) in centers.iter().enumerate() {
            // Vary the frame-0 sink amplitude across tokens (1.5..3.0) just like
            // real 8-layer summed cross-attention weights.
            let sink_amp = 1.5 + 0.3 * ti as f32;
            for h in 0..n_heads {
                let row_off = (ti * n_heads + h) * stride;
                w[row_off] = sink_amp;
                for p in (center - 1)..=(center + 1) {
                    w[row_off + p] = 0.85;
                }
            }
        }
        let words = align_word_timestamps_dtw(&tok, &ids, &w, n_heads, t_enc, stride, 0.0, 12.0);
        assert_eq!(words.len(), 6);
        let frame_s = 12.0 / t_enc as f64;
        for (i, (&center, word)) in centers.iter().zip(&words).enumerate() {
            let expected = center as f64 * frame_s;
            assert!(
                (word.start - expected).abs() < 0.35,
                "word {i} '{}' start={} expected ~{expected:.2} (collapsed to frame 0?)",
                word.word,
                word.start
            );
            assert!(
                word.end > word.start,
                "word {i} '{}' has zero/negative duration [{}, {}]",
                word.word,
                word.start,
                word.end
            );
            if i > 0 {
                assert!(word.start >= words[i - 1].end);
            }
        }
    }

    #[test]
    fn dtw_resists_end_frame_and_multiframe_interior_attention_sinks() {
        let tok = test_tokenizer(&[
            "<|endoftext|>",
            "▁alpha",
            "▁beta",
            "▁gamma",
            "▁delta",
            "▁epsilon",
        ]);
        let ids = [1u32, 2, 3, 4, 5];
        let n_heads = 4;
        let t_enc = 100; // 8.0s at 0.08s/frame
        let stride = 128;
        let mut w = vec![0.01f32; ids.len() * n_heads * stride];
        let centers = [12usize, 28, 45, 72, 86];
        for (ti, &center) in centers.iter().enumerate() {
            for h in 0..n_heads {
                let row_off = (ti * n_heads + h) * stride;
                // End-frame 1-frame sink + 2-frame interior silence sink at 58..=59.
                w[row_off + (t_enc - 1)] = 2.2;
                w[row_off + 58] = 0.7;
                w[row_off + 59] = 0.7;
                for p in (center - 1)..=(center + 1) {
                    w[row_off + p] = 0.9;
                }
            }
        }
        let words = align_word_timestamps_dtw(&tok, &ids, &w, n_heads, t_enc, stride, 0.0, 8.0);
        assert_eq!(words.len(), 5);
        let frame_s = 8.0 / t_enc as f64;
        for (i, (&center, word)) in centers.iter().zip(&words).enumerate() {
            let expected = center as f64 * frame_s;
            assert!(
                (word.start - expected).abs() < 0.35,
                "word {i} '{}' start={} expected ~{expected:.2}",
                word.word,
                word.start
            );
            assert!(word.end > word.start);
        }
    }

    #[test]
    fn dtw_preserves_real_speech_at_frame_zero_and_trims_long_pauses() {
        let tok = test_tokenizer(&["<|endoftext|>", "▁start", "▁after", "▁pause"]);
        let ids = [1u32, 2, 3];
        let n_heads = 2;
        let t_enc = 125; // 10.0s at 0.08s/frame
        let stride = 128;
        let mut w = vec![0.005f32; ids.len() * n_heads * stride];
        for h in 0..n_heads {
            // Word 0 starts immediately at frame 0 (0.00s..0.32s), followed by a 5s pause.
            for p in 0..=3 {
                w[(0 * n_heads + h) * stride + p] = 0.9;
            }
            // Word 1 at frames 70..=74 (5.60s..6.00s).
            for p in 70..=74 {
                w[(1 * n_heads + h) * stride + p] = 0.9;
            }
            // Word 2 at frames 78..=82 (6.24s..6.64s), followed by 3.3s trailing silence.
            for p in 78..=82 {
                w[(2 * n_heads + h) * stride + p] = 0.9;
            }
        }
        let words = align_word_timestamps_dtw(&tok, &ids, &w, n_heads, t_enc, stride, 0.0, 10.0);
        assert_eq!(words.len(), 3);
        assert!(words[0].start <= 0.08, "real frame-0 speech start={}", words[0].start);
        assert!(words[0].end < 0.8, "word 0 should not swallow 5s pause, end={}", words[0].end);
        assert!(words[1].start >= 5.2 && words[1].start <= 5.8, "word 1 start={}", words[1].start);
        assert!(words[2].end < 7.2, "word 2 should not swallow trailing silence, end={}", words[2].end);
    }

    #[test]
    fn dtw_trim_keeps_short_and_interior_peaks() {
        // Do not move a streaming boundary word to a broader neighboring peak.
        let mut row = [0.0; 24];
        row[..2].fill(0.8);
        row[4..9].fill(0.6);
        assert_eq!(dtw_trim_peak(&row, 0, 8), 0);
        row[18..20].fill(0.8);
        assert_eq!(dtw_trim_peak(&row, 3, 23), 18);
    }

    #[test]
    fn dtw_trims_to_supported_speech_instead_of_a_stronger_boundary_sink() {
        // Cohere Full on a short phrase padded with silence: after the median
        // filter, the residual at frames 0..1 (~0.32) beats the highest speech
        // frame (~0.28), but the speech lobe has more support over frames 40..44.
        let tok = test_tokenizer(&["<|endoftext|>", "▁What", "▁your", "▁country."]);
        let ids = [1, 2, 3];
        let n = 100;
        let mut w = vec![0.0; ids.len() * n];
        for row in w.chunks_exact_mut(n) {
            row[0] = 2.0;
        }
        w[..5].copy_from_slice(&[2.58, 0.318, 0.172, 0.088, 0.038]);
        w[40..45].copy_from_slice(&[0.144, 0.176, 0.253, 0.45, 0.279]);
        w[n + 46..n + 50].fill(0.5);
        w[2 * n + 52..2 * n + 58].fill(0.5);
        for gain in [1.0, 0.7] {
            // At lower gain even the unweighted five-frame sum favors the sink.
            let mut weights = w.clone();
            for v in &mut weights[40..45] {
                *v *= gain;
            }
            for (index, center) in [(0, 3.4), (2, 4.6)] {
                let words = align_word_timestamps_dtw(&tok, &ids, &weights, 1, n, n, 0.0, 8.0);
                assert_eq!(words.len(), 3);
                let word = &words[index];
                assert!(word.start <= center && word.end >= center, "missed speech: {word:?}");
                assert!(word.end - word.start < 0.8, "absorbed silence: {word:?}");
                weights.reverse(); // Mirror token order and time to test the trailing edge.
            }
        }
    }

    #[test]
    fn dtw_handles_degenerate_sizes_constant_rows_nans_and_cjk_with_sink() {
        let tok = test_tokenizer(&["<|endoftext|>", "▁hi", "今天", "氣", "。"]);

        // Empty / invalid inputs
        assert!(align_word_timestamps_dtw(&tok, &[], &[], 2, 10, 10, 0.0, 1.0).is_empty());
        assert!(align_word_timestamps_dtw(&tok, &[1], &[1.0; 10], 0, 10, 10, 0.0, 1.0).is_empty());
        assert!(align_word_timestamps_dtw(&tok, &[1], &[1.0; 10], 1, 0, 10, 0.0, 1.0).is_empty());
        assert!(align_word_timestamps_dtw(&tok, &[1], &[1.0; 10], 1, 10, 10, 0.0, 0.0).is_empty());

        // t_enc == 1, 2 with n_tok == 1, n_heads == 1
        let w1 = align_word_timestamps_dtw(&tok, &[1], &[0.5], 1, 1, 1, 1.0, 0.08);
        assert_eq!(w1.len(), 1);
        assert!(w1[0].start >= 1.0 && w1[0].end <= 1.08);

        let w2 = align_word_timestamps_dtw(&tok, &[1], &[0.2, 0.8], 1, 2, 2, 0.0, 0.16);
        assert_eq!(w2.len(), 1);
        assert!(w2[0].start >= 0.0 && w2[0].end <= 0.16);

        // Single token with strong frame-0 sink and speech at frames 12..=15
        let mut w_single = vec![0.01f32; 30];
        w_single[0] = 3.0;
        for p in 12..=15 {
            w_single[p] = 0.6;
        }
        let ws = align_word_timestamps_dtw(&tok, &[1], &w_single, 1, 30, 30, 0.0, 2.4);
        assert_eq!(ws.len(), 1);
        assert!(ws[0].start >= 0.7 && ws[0].start <= 1.1, "single-token start={}", ws[0].start);

        // All-zero / constant / NaN / Inf rows never panic or emit NaN
        let mut w_bad = vec![0.0f32; 3 * 2 * 16];
        w_bad[0] = f32::NAN;
        w_bad[1] = f32::INFINITY;
        w_bad[2] = f32::NEG_INFINITY;
        let wb = align_word_timestamps_dtw(&tok, &[1, 2, 3], &w_bad, 2, 16, 16, 0.0, 1.28);
        assert_eq!(wb.len(), 3);
        for w in &wb {
            assert!(w.start.is_finite() && w.end.is_finite() && w.end >= w.start);
        }

        // CJK + punctuation with strong frame-0 sink
        let cjk_ids = [2u32, 3, 4]; // "今天", "氣。"
        let mut w_cjk = vec![0.01f32; cjk_ids.len() * 2 * 40];
        for (ti, center) in [10usize, 22, 24].iter().enumerate() {
            for h in 0..2 {
                let off = (ti * 2 + h) * 40;
                w_cjk[off] = 2.5;
                for p in (center - 1)..=(center + 1) {
                    w_cjk[off + p] = 0.8;
                }
            }
        }
        let wc = align_word_timestamps_dtw(&tok, &cjk_ids, &w_cjk, 2, 40, 40, 0.0, 3.2);
        assert_eq!(wc.len(), 2);
        assert_eq!(wc[0].word, "今天");
        assert_eq!(wc[1].word, "氣。");
        assert!(wc[0].start >= 0.5 && wc[0].end < 1.3);
        assert!(wc[1].start >= 1.4 && wc[1].end > wc[1].start);
    }
}
