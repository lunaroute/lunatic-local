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

    // 1. Average across heads and z-score normalize each token row across 0..t_enc.
    let mut mat = vec![0.0f32; n_tok * t_enc];
    let inv_h = 1.0f32 / n_heads as f32;
    for (row_i, &orig_i) in tok_indices.iter().enumerate() {
        let base_tok = orig_i * n_heads * stride;
        if base_tok + n_heads * stride > attn_weights.len() {
            return estimate_word_timestamps(&tok.decode(out_ids), offset_s, duration_s);
        }
        let row = &mut mat[row_i * t_enc..(row_i + 1) * t_enc];
        let mut sum = 0.0f64;
        for p in 0..t_enc {
            let mut acc = 0.0f32;
            for h in 0..n_heads {
                acc += attn_weights[base_tok + h * stride + p];
            }
            let v = acc * inv_h;
            row[p] = v;
            sum += v as f64;
        }
        let mean = (sum / t_enc as f64) as f32;
        let mut var = 0.0f64;
        for &v in row.iter() {
            let d = (v - mean) as f64;
            var += d * d;
        }
        let std = (var / t_enc as f64).sqrt().max(1e-6) as f32;
        for v in row.iter_mut() {
            *v = (*v - mean) / std;
        }
    }

    // 2. Smooth each token row with a 3-frame median filter (240ms at 12.5 Hz) to
    //    suppress isolated attention spikes without smearing word boundaries.
    if t_enc >= 3 {
        let mut tmp = vec![0.0f32; t_enc];
        for row_i in 0..n_tok {
            let row = &mut mat[row_i * t_enc..(row_i + 1) * t_enc];
            tmp[0] = row[0];
            tmp[t_enc - 1] = row[t_enc - 1];
            for p in 1..(t_enc - 1) {
                let (a, b, c) = (row[p - 1], row[p], row[p + 1]);
                tmp[p] = a.max(b).min(b.max(c)).min(a.max(c));
            }
            row.copy_from_slice(&tmp);
        }
    }

    // 3. Monotonic DTW on cost = -mat from (0, 0) to (n_tok, t_enc).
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
}
