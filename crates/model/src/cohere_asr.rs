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

#[derive(Debug, Clone, Default)]
pub struct CohereTiming {
    pub audio_s: f64,
    pub mel_ms: f64,
    pub enc_ms: f64,
    pub dec_ms: f64,
    pub total_ms: f64,
    pub enc_frames: usize,
    pub n_tokens: usize,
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
}
