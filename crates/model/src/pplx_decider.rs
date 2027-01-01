//! Perplexity `pplx-decider-v4` (`pplx-decider-v1.3` 27B & `pplx-decider-flash-v1.3` 5B)
//! configuration, GGUF detection, `separate`/`isolated` batch packing, and pure-Rust F32 CPU oracle.
//!
//! Architecture: dense `Qwen3.5`/`Qwen3.8` hybrid backbone (causal Gated DeltaNet on 3/4 layers,
//! non-causal bidirectional output-gated full attention on every 4th layer with partial 3D
//! interleaved M-RoPE) + a 255-way linear readout head applied at `<|fim_suffix|>` markers.

use crate::nemotron_decision::DecisionSegment;
use crate::qwen35::{Qwen35Config, Qwen35Ffn};
use anyhow::{Context, Result, bail};
use half::bf16;
use std::path::Path;

use gguf::Gguf;
use quant::{Canonical, dequant_row};

pub const PPLX_MAX_OPTIONS: usize = 255;
pub const PPLX_DEFAULT_MARKER: &str = "<|fim_suffix|>";
pub const PPLX_DEFAULT_SEPARATOR: &str = "<|fim_middle|>";
pub const PPLX_DEFAULT_MIN_PIXELS: usize = 65_536;
pub const PPLX_DEFAULT_MAX_PIXELS: usize = 1_638_400;

/// Multi-question execution layout matching Perplexity's `pplx_decider` reference package.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PplxDeciderMode {
    /// Default: each question runs as an independent sequence (`context + question`),
    /// giving exact `0.000000` order invariance matching Perplexity's evaluated scores.
    Separate,
    /// Opt-in (`LUNATIC_PPLX_DECIDER_MODE=isolated`): single shared-state sequence
    /// (`context + q0 + q1 + ...`) with bidirectional context-to-all full attention
    /// and context-restarted causal GDN per question block.
    Isolated,
}

impl PplxDeciderMode {
    pub fn from_env() -> Self {
        match std::env::var("LUNATIC_PPLX_DECIDER_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("isolated") => Self::Isolated,
            _ => Self::Separate,
        }
    }
}

/// Canonical 255 answer codes (`A..Z`, `AA..IU`) matching `decision_config.json`.
pub fn canonical_pplx_codes() -> Vec<String> {
    let mut codes = Vec::with_capacity(PPLX_MAX_OPTIONS);
    for a in b'A'..=b'Z' {
        codes.push((a as char).to_string());
    }
    'outer: for a in b'A'..=b'Z' {
        for b in b'A'..=b'Z' {
            if codes.len() >= PPLX_MAX_OPTIONS {
                break 'outer;
            }
            let mut s = String::with_capacity(2);
            s.push(a as char);
            s.push(b as char);
            codes.push(s);
        }
    }
    codes
}

/// Returns `true` when `g` is a `pplx-decider-v4` decision-only GGUF.
pub fn is_pplx_decider_v4_gguf(g: &Gguf) -> bool {
    if g.meta.get_str("general.architecture") != Some("qwen35") {
        return false;
    }
    if g.meta.get_str("qwen35.decision.type") == Some("pplx-decider-v4") {
        return true;
    }
    if g.meta.get_bool("qwen35.attention.causal") == Some(false) {
        let has_readout = g.tensors.iter().any(|t| t.name == "readout.weight");
        let is_pplx_type = g
            .meta
            .get_str("qwen35.decision.type")
            .is_some_and(|s| s.starts_with("pplx-decider"));
        return has_readout || is_pplx_type;
    }
    false
}

/// Parsed hyperparameters and decision metadata for a `pplx-decider-v4` checkpoint.
#[derive(Debug, Clone)]
pub struct PplxDeciderConfig {
    pub qwen35: Qwen35Config,
    pub temperature: f32,
    pub codes: Vec<String>,
    pub min_pixels: usize,
    pub max_pixels: usize,
    pub marker_token: String,
    pub separator_token: String,
    /// `true` when GGUF stores a compact `readout.weight` (`[n_embd, n_codes]`),
    /// `false` when readout rows are placed inside `output.weight` at the label token IDs.
    pub has_compact_readout: bool,
}

impl PplxDeciderConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        if !is_pplx_decider_v4_gguf(g) {
            bail!("not a pplx-decider-v4 GGUF");
        }
        let qwen35 = Qwen35Config::from_gguf(g)?;
        if !matches!(qwen35.ffn, Qwen35Ffn::Dense { .. }) {
            bail!("pplx-decider-v4 requires a dense qwen35 backbone");
        }
        if g.meta.get_bool("qwen35.attention.causal") == Some(true) {
            bail!(
                "pplx-decider-v4 requires non-causal full attention (qwen35.attention.causal=false)"
            );
        }
        let m = &g.meta;
        let temperature = m
            .get_f32("qwen35.decision.temperature.choice")
            .or_else(|| m.get_f32("qwen35.decision.temperature.noul"))
            .or_else(|| m.get_f32("qwen35.decision.temperature.score"))
            .or_else(|| m.get_f32("qwen35.decision.temperature"))
            .unwrap_or(1.0);
        if !temperature.is_finite() || temperature <= 0.0 {
            bail!("invalid pplx-decider-v4 temperature: {temperature}");
        }
        let min_pixels = m
            .get_u32("qwen35.decision.min_pixels")
            .map(|v| v as usize)
            .unwrap_or(PPLX_DEFAULT_MIN_PIXELS);
        let max_pixels = m
            .get_u32("qwen35.decision.max_pixels")
            .map(|v| v as usize)
            .unwrap_or(PPLX_DEFAULT_MAX_PIXELS);
        let marker_token = m
            .get_str("qwen35.decision.marker")
            .unwrap_or(PPLX_DEFAULT_MARKER)
            .to_string();
        let separator_token = m
            .get_str("qwen35.decision.separator")
            .unwrap_or(PPLX_DEFAULT_SEPARATOR)
            .to_string();

        let readout_tensor = g.tensors.iter().find(|t| t.name == "readout.weight");
        let has_compact_readout = readout_tensor.is_some();
        let mut codes = if let Some(gguf::Value::Arr(arr)) = m.get("qwen35.decision.codes") {
            let parsed: Vec<String> = arr
                .iter()
                .filter_map(|v| match v {
                    gguf::Value::Str(s) => Some(s.clone()),
                    _ => None,
                })
                .collect();
            if parsed.is_empty() {
                canonical_pplx_codes()
            } else {
                parsed
            }
        } else {
            canonical_pplx_codes()
        };
        if let Some(rt) = readout_tensor {
            let n_codes = rt.dims.get(1).copied().unwrap_or(0) as usize;
            if n_codes == 0 || n_codes > PPLX_MAX_OPTIONS {
                bail!("invalid readout.weight rows: {n_codes}");
            }
            if codes.len() < n_codes {
                bail!(
                    "qwen35.decision.codes has {} entries but readout.weight has {n_codes} rows",
                    codes.len()
                );
            }
            codes.truncate(n_codes);
        }

        Ok(Self {
            qwen35,
            temperature,
            codes,
            min_pixels,
            max_pixels,
            marker_token,
            separator_token,
            has_compact_readout,
        })
    }

    pub fn n_codes(&self) -> usize {
        self.codes.len()
    }
}

/// Extract the `[n_codes, n_embd]` F32 readout projection matrix from either
/// compact `readout.weight` or sparse rows of `output.weight` indexed by `code_token_ids`.
pub fn read_pplx_readout_weights_f32(
    g: &Gguf,
    cfg: &PplxDeciderConfig,
    code_token_ids: &[u32],
) -> Result<Vec<f32>> {
    let e = cfg.qwen35.n_embd as usize;
    if cfg.has_compact_readout {
        let t = g
            .tensors
            .iter()
            .find(|t| t.name == "readout.weight")
            .context("missing readout.weight")?;
        if t.dims.len() != 2 || t.dims[0] as usize != e {
            bail!(
                "readout.weight shape {:?} incompatible with n_embd={e}",
                t.dims
            );
        }
        let n_codes = t.dims[1] as usize;
        let ty = t.ty.context("unsupported readout.weight type")?;
        let canon = Canonical::from_ggml(ty)
            .with_context(|| format!("unmapped readout.weight type {ty:?}"))?;
        let row_bytes = (e / canon.block_elems() as usize) * canon.block_bytes() as usize;
        let raw = g.tensor_bytes("readout.weight")?;
        let mut out = vec![0.0f32; n_codes * e];
        for r in 0..n_codes {
            dequant_row(
                canon,
                &raw[r * row_bytes..(r + 1) * row_bytes],
                &mut out[r * e..(r + 1) * e],
            );
        }
        Ok(out)
    } else {
        if code_token_ids.is_empty() {
            bail!("pplx-decider-v4 GGUF without readout.weight requires code_token_ids");
        }
        let t = g
            .tensors
            .iter()
            .find(|t| t.name == "output.weight")
            .context("missing output.weight for pplx-decider-v4 readout")?;
        if t.dims.len() != 2 || t.dims[0] as usize != e {
            bail!(
                "output.weight shape {:?} incompatible with n_embd={e}",
                t.dims
            );
        }
        let vocab = t.dims[1] as usize;
        let ty = t.ty.context("unsupported output.weight type")?;
        let canon = Canonical::from_ggml(ty)
            .with_context(|| format!("unmapped output.weight type {ty:?}"))?;
        let row_bytes = (e / canon.block_elems() as usize) * canon.block_bytes() as usize;
        let raw = g.tensor_bytes("output.weight")?;
        let mut out = vec![0.0f32; code_token_ids.len() * e];
        for (i, &tid) in code_token_ids.iter().enumerate() {
            let tid = tid as usize;
            if tid >= vocab {
                bail!("code token id {tid} out of range (vocab={vocab})");
            }
            dequant_row(
                canon,
                &raw[tid * row_bytes..(tid + 1) * row_bytes],
                &mut out[i * e..(i + 1) * e],
            );
        }
        Ok(out)
    }
}

/// Packed batch descriptor for one forward pass of `PplxDeciderCpu` / `PplxDeciderGpu`.
///
/// Assumes caller source embeddings are concatenated as `[ctx (0..ctx_len), suf_0, suf_1, ...]`.
#[derive(Debug, Clone)]
pub struct PackedPplxBatch {
    /// Indices into the caller's concatenated `[ctx, suf_0, suf_1, ...]` token array.
    pub token_indices: Vec<usize>,
    /// Per-packed-token 3D M-RoPE positions `[t, y, x]`.
    pub mrope_pos: Vec<[u32; 3]>,
    /// Non-causal full-attention segments (`DecisionSegment`).
    pub attn_segments: Vec<DecisionSegment>,
    /// In `Isolated` mode: context prefix length (`> 0`) run once per GDN layer before
    /// segmented question blocks restart from context's final `(gdn_state, gdn_conv)`.
    /// In `Separate` mode: `0` (every segment in `gdn_seg_starts` starts from zero state).
    pub gdn_ctx_len: usize,
    /// Start token offsets of each GDN segment (`Separate`: one per packed sequence;
    /// `Isolated`: one per question suffix, all `>= gdn_ctx_len`).
    pub gdn_seg_starts: Vec<usize>,
    /// Packed token positions of the `<|fim_suffix|>` markers (one per question).
    pub readout_positions: Vec<u32>,
    /// `true` for `Isolated`, `false` for `Separate`.
    pub isolated: bool,
}

impl PackedPplxBatch {
    pub fn n_tokens(&self) -> usize {
        self.token_indices.len()
    }
}

/// Pack multiple completely independent `(ctx + question)` units (from one or more HTTP requests)
/// into a single `PackedPplxBatch` with disjoint attention & GDN segments (`isolated = false`).
/// Each unit `u` supplies `(src_token_offset, mrope_pos_slice)`; its readout is its final token.
pub fn pack_pplx_multi_units(units: &[(usize, &[[u32; 3]])]) -> PackedPplxBatch {
    let total: usize = units.iter().map(|(_, m)| m.len()).sum();
    let mut token_indices = Vec::with_capacity(total);
    let mut mrope_pos = Vec::with_capacity(total);
    let mut attn_segments = Vec::with_capacity(units.len());
    let mut gdn_seg_starts = Vec::with_capacity(units.len());
    let mut readout_positions = Vec::with_capacity(units.len());

    for &(src_off, mrope) in units {
        let s = token_indices.len();
        gdn_seg_starts.push(s);
        for (i, &pos) in mrope.iter().enumerate() {
            token_indices.push(src_off + i);
            mrope_pos.push(pos);
        }
        let e = token_indices.len();
        attn_segments.push(DecisionSegment::new(
            s as u32, e as u32, s as u32, e as u32, 0, 0,
        ));
        if e > s {
            readout_positions.push((e - 1) as u32);
        }
    }
    PackedPplxBatch {
        token_indices,
        mrope_pos,
        attn_segments,
        gdn_ctx_len: 0,
        gdn_seg_starts,
        readout_positions,
        isolated: false,
    }
}

/// Pack a shared context (`ctx_len` tokens with 3D M-RoPE positions `ctx_mrope`) and
/// `suffix_lens.len()` question chunks into a `PackedPplxBatch`.
pub fn pack_pplx_batch(
    mode: PplxDeciderMode,
    ctx_len: usize,
    ctx_mrope: &[[u32; 3]],
    suffix_lens: &[usize],
) -> PackedPplxBatch {
    assert_eq!(
        ctx_mrope.len(),
        ctx_len,
        "ctx_mrope length must match ctx_len"
    );
    let last_ctx_pos = ctx_mrope.last().copied().unwrap_or([0, 0, 0]);
    let next_base = if ctx_len == 0 {
        [0, 0, 0]
    } else {
        [
            last_ctx_pos[0] + 1,
            last_ctx_pos[1] + 1,
            last_ctx_pos[2] + 1,
        ]
    };

    match mode {
        PplxDeciderMode::Separate => {
            let total: usize = suffix_lens.iter().map(|&l| ctx_len + l).sum();
            let mut token_indices = Vec::with_capacity(total);
            let mut mrope_pos = Vec::with_capacity(total);
            let mut attn_segments = Vec::with_capacity(suffix_lens.len());
            let mut gdn_seg_starts = Vec::with_capacity(suffix_lens.len());
            let mut readout_positions = Vec::with_capacity(suffix_lens.len());

            let mut src_suf_off = ctx_len;
            for &slen in suffix_lens {
                let seq_start = token_indices.len();
                gdn_seg_starts.push(seq_start);
                for i in 0..ctx_len {
                    token_indices.push(i);
                    mrope_pos.push(ctx_mrope[i]);
                }
                for j in 0..slen {
                    token_indices.push(src_suf_off + j);
                    let jo = j as u32;
                    mrope_pos.push([next_base[0] + jo, next_base[1] + jo, next_base[2] + jo]);
                }
                let seq_end = token_indices.len();
                attn_segments.push(DecisionSegment::new(
                    seq_start as u32,
                    seq_end as u32,
                    seq_start as u32,
                    seq_end as u32,
                    0,
                    0,
                ));
                if seq_end > seq_start {
                    readout_positions.push((seq_end - 1) as u32);
                }
                src_suf_off += slen;
            }
            PackedPplxBatch {
                token_indices,
                mrope_pos,
                attn_segments,
                gdn_ctx_len: 0,
                gdn_seg_starts,
                readout_positions,
                isolated: false,
            }
        }
        PplxDeciderMode::Isolated => {
            let total = ctx_len + suffix_lens.iter().sum::<usize>();
            let mut token_indices = Vec::with_capacity(total);
            let mut mrope_pos = Vec::with_capacity(total);
            let mut attn_segments = Vec::with_capacity(suffix_lens.len() + 1);
            let mut gdn_seg_starts = Vec::with_capacity(suffix_lens.len());
            let mut readout_positions = Vec::with_capacity(suffix_lens.len());

            for i in 0..ctx_len {
                token_indices.push(i);
                mrope_pos.push(ctx_mrope[i]);
            }
            if ctx_len > 0 {
                // Context attends to everything (itself + all questions), matching `pplx_model.py`.
                attn_segments.push(DecisionSegment::new(
                    0,
                    ctx_len as u32,
                    0,
                    total as u32,
                    0,
                    0,
                ));
            }
            let mut src_suf_off = ctx_len;
            for &slen in suffix_lens {
                let q_start = token_indices.len();
                gdn_seg_starts.push(q_start);
                for j in 0..slen {
                    token_indices.push(src_suf_off + j);
                    let jo = j as u32;
                    mrope_pos.push([next_base[0] + jo, next_base[1] + jo, next_base[2] + jo]);
                }
                let q_end = token_indices.len();
                attn_segments.push(DecisionSegment::new(
                    q_start as u32,
                    q_end as u32,
                    0,
                    ctx_len as u32,
                    q_start as u32,
                    q_end as u32,
                ));
                if q_end > q_start {
                    readout_positions.push((q_end - 1) as u32);
                }
                src_suf_off += slen;
            }
            PackedPplxBatch {
                token_indices,
                mrope_pos,
                attn_segments,
                gdn_ctx_len: ctx_len,
                gdn_seg_starts,
                readout_positions,
                isolated: true,
            }
        }
    }
}

fn read_1d_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let ty = t.ty.with_context(|| format!("unsupported ty for {name}"))?;
    let canon =
        Canonical::from_ggml(ty).with_context(|| format!("unmapped ty {ty:?} for {name}"))?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn matmul_rows_2d(g: &Gguf, name: &str, xs: &[f32], n_tok: usize) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing tensor {name}"))?;
    let k = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    let ty = t.ty.with_context(|| format!("unsupported ty for {name}"))?;
    let canon =
        Canonical::from_ggml(ty).with_context(|| format!("unmapped ty {ty:?} for {name}"))?;
    let row_bytes = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let raw = g.tensor_bytes(name)?;
    let mut w_row = vec![0.0f32; k];
    let mut out = vec![0.0f32; n_tok * rows];
    for r in 0..rows {
        dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], &mut w_row);
        for ti in 0..n_tok {
            let x = &xs[ti * k..(ti + 1) * k];
            let mut s = 0.0f64;
            for j in 0..k {
                s += w_row[j] as f64 * x[j] as f64;
            }
            out[ti * rows + r] = s as f32;
        }
    }
    Ok(out)
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let inv = ((ss / x.len() as f64) + eps as f64).sqrt().recip() as f32;
    x.iter().zip(w.iter()).map(|(&a, &b)| a * inv * b).collect()
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn softplus(v: f32) -> f32 {
    if v > 20.0 { v } else { (1.0 + v.exp()).ln() }
}

/// Apply partial interleaved 3D M-RoPE (`sections = [s0, s1, s2]`, e.g. `[11, 11, 10]`)
/// matching `qwen4_qsa.metal::apply_partial_imrope`.
pub fn apply_partial_imrope_cpu(
    v: &mut [f32],
    pos: [u32; 3],
    n_rot: usize,
    sections: [i32; 4],
    base: f32,
) {
    let half = n_rot / 2;
    let s1_lim = (sections[1].max(0) as usize) * 3;
    let s2_lim = (sections[2].max(0) as usize) * 3;
    for pair in 0..half {
        let r = pair % 3;
        let p = if r == 1 && pair < s1_lim {
            pos[1]
        } else if r == 2 && pair < s2_lim {
            pos[2]
        } else {
            pos[0]
        };
        let freq = (base as f64).powf(-2.0 * pair as f64 / n_rot as f64);
        let ang = p as f64 * freq;
        let (s, c) = (ang.sin(), ang.cos());
        let x0 = v[pair] as f64;
        let x1 = v[pair + half] as f64;
        v[pair] = (x0 * c - x1 * s) as f32;
        v[pair + half] = (x0 * s + x1 * c) as f32;
    }
}

/// Streaming pure-Rust F32 CPU reference oracle for `pplx-decider-v4`.
pub struct PplxDeciderCpu {
    pub cfg: PplxDeciderConfig,
}

impl PplxDeciderCpu {
    pub fn new(cfg: PplxDeciderConfig) -> Self {
        Self { cfg }
    }

    /// Evaluate packed embeddings `[batch.n_tokens() * n_embd]` F32 and return
    /// `[batch.readout_positions.len()][n_codes]` raw readout logits (before temperature).
    pub fn eval_readouts(
        &self,
        g: &Gguf,
        embeds_f32: &[f32],
        batch: &PackedPplxBatch,
        readout_weights_f32: &[f32],
    ) -> Result<Vec<Vec<f32>>> {
        let q = &self.cfg.qwen35;
        let n_tok = batch.n_tokens();
        let e = q.n_embd as usize;
        if embeds_f32.len() != n_tok * e {
            bail!(
                "embeds_f32 len {} != n_tok({n_tok}) * n_embd({e})",
                embeds_f32.len()
            );
        }
        if readout_weights_f32.len() % e != 0 {
            bail!(
                "readout_weights_f32 len {} not divisible by n_embd {e}",
                readout_weights_f32.len()
            );
        }
        let n_codes = readout_weights_f32.len() / e;
        let mut h = embeds_f32.to_vec();

        let ds = q.d_state as usize;
        let nk = q.n_group as usize;
        let nv = q.dt_rank as usize;
        let kd = q.key_dim() as usize;
        let vd = q.d_inner as usize;
        let cd = q.conv_dim() as usize;
        let ck = q.conv_kernel as usize;
        let hd = q.head_dim as usize;
        let nh = q.head_count as usize;
        let nkv = q.head_count_kv as usize;

        // Precompute per-GDN-segment ranges.
        let mut gdn_ranges: Vec<(usize, usize)> = Vec::new();
        if !batch.gdn_seg_starts.is_empty() {
            for i in 0..batch.gdn_seg_starts.len() {
                let s = batch.gdn_seg_starts[i];
                let end = if i + 1 < batch.gdn_seg_starts.len() {
                    batch.gdn_seg_starts[i + 1]
                } else {
                    n_tok
                };
                gdn_ranges.push((s, end));
            }
        }

        for il in 0..q.n_layer() as usize {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let an_w = read_1d_f32(g, &pfx("attn_norm.weight"))?;
            let mut xn = vec![0.0f32; n_tok * e];
            for ti in 0..n_tok {
                let norm = rms_norm(&h[ti * e..(ti + 1) * e], &an_w, q.rms_eps);
                xn[ti * e..(ti + 1) * e].copy_from_slice(&norm);
            }

            let sub = if q.is_recr[il] {
                let (qkv_all, z_all) = if g
                    .tensors
                    .iter()
                    .any(|t| t.name == pfx("attn_qkv_gate.weight"))
                {
                    let qz = matmul_rows_2d(g, &pfx("attn_qkv_gate.weight"), &xn, n_tok)?;
                    let stride = cd + vd;
                    let mut qkv = vec![0.0f32; n_tok * cd];
                    let mut z = vec![0.0f32; n_tok * vd];
                    for ti in 0..n_tok {
                        qkv[ti * cd..(ti + 1) * cd]
                            .copy_from_slice(&qz[ti * stride..ti * stride + cd]);
                        z[ti * vd..(ti + 1) * vd]
                            .copy_from_slice(&qz[ti * stride + cd..(ti + 1) * stride]);
                    }
                    (qkv, z)
                } else {
                    (
                        matmul_rows_2d(g, &pfx("attn_qkv.weight"), &xn, n_tok)?,
                        matmul_rows_2d(g, &pfx("attn_gate.weight"), &xn, n_tok)?,
                    )
                };
                let (beta_all, alpha_all) = if g
                    .tensors
                    .iter()
                    .any(|t| t.name == pfx("ssm_beta_alpha.weight"))
                {
                    let ba = matmul_rows_2d(g, &pfx("ssm_beta_alpha.weight"), &xn, n_tok)?;
                    let stride = 2 * nv;
                    let mut beta = vec![0.0f32; n_tok * nv];
                    let mut alpha = vec![0.0f32; n_tok * nv];
                    for ti in 0..n_tok {
                        beta[ti * nv..(ti + 1) * nv]
                            .copy_from_slice(&ba[ti * stride..ti * stride + nv]);
                        alpha[ti * nv..(ti + 1) * nv]
                            .copy_from_slice(&ba[ti * stride + nv..(ti + 1) * stride]);
                    }
                    (beta, alpha)
                } else {
                    (
                        matmul_rows_2d(g, &pfx("ssm_beta.weight"), &xn, n_tok)?,
                        matmul_rows_2d(g, &pfx("ssm_alpha.weight"), &xn, n_tok)?,
                    )
                };
                let dt = read_1d_f32(g, &pfx("ssm_dt.bias"))?;
                let ssm_a = read_1d_f32(g, &pfx("ssm_a"))?;
                let conv_w = read_1d_f32(g, &pfx("ssm_conv1d.weight"))?;
                let ssm_norm = read_1d_f32(g, &pfx("ssm_norm.weight"))?;

                let mut gdn_out_all = vec![0.0f32; n_tok * vd];
                let scale = (ds as f32).sqrt().recip();

                let run_gdn_range = |start: usize,
                                     end: usize,
                                     hist: &mut Vec<f32>,
                                     state: &mut Vec<f32>,
                                     out_all: &mut [f32]| {
                    for ti in start..end {
                        let qkv_raw = &qkv_all[ti * cd..(ti + 1) * cd];
                        let z = &z_all[ti * vd..(ti + 1) * vd];
                        let beta_raw = &beta_all[ti * nv..(ti + 1) * nv];
                        let alpha = &alpha_all[ti * nv..(ti + 1) * nv];

                        let mut conv_out = vec![0.0f32; cd];
                        for ch in 0..cd {
                            let mut acc = 0.0f32;
                            for k in 0..ck - 1 {
                                acc += hist[k * cd + ch] * conv_w[ch * ck + k];
                            }
                            acc += qkv_raw[ch] * conv_w[ch * ck + (ck - 1)];
                            conv_out[ch] = silu(acc);
                        }
                        for k in 0..ck - 2 {
                            let (dst, src) = hist.split_at_mut((k + 1) * cd);
                            dst[k * cd..(k + 1) * cd].copy_from_slice(&src[..cd]);
                        }
                        hist[(ck - 2) * cd..(ck - 1) * cd].copy_from_slice(qkv_raw);

                        for hk in 0..nk {
                            for base in [hk * ds, kd + hk * ds] {
                                let ss: f64 = conv_out[base..base + ds]
                                    .iter()
                                    .map(|&v| (v as f64) * (v as f64))
                                    .sum();
                                let inv = (ss + q.rms_eps as f64).sqrt().recip() as f32;
                                for d in 0..ds {
                                    conv_out[base + d] *= inv;
                                }
                            }
                        }

                        let out_tok = &mut out_all[ti * vd..(ti + 1) * vd];
                        for hv in 0..nv {
                            let hk = hv % nk;
                            let decay = (ssm_a[hv] * softplus(alpha[hv] + dt[hv])).exp();
                            let beta = sigmoid(beta_raw[hv]);
                            let qh = &conv_out[hk * ds..(hk + 1) * ds];
                            let kh = &conv_out[kd + hk * ds..kd + (hk + 1) * ds];
                            let vh = &conv_out[2 * kd + hv * ds..2 * kd + (hv + 1) * ds];
                            let sb = hv * ds * ds;
                            for j in 0..ds {
                                let row = &mut state[sb + j * ds..sb + (j + 1) * ds];
                                let mut dot_k = 0.0f64;
                                for i in 0..ds {
                                    row[i] *= decay;
                                    dot_k += row[i] as f64 * kh[i] as f64;
                                }
                                let delta = (vh[j] - dot_k as f32) * beta;
                                let mut dot_q = 0.0f64;
                                for i in 0..ds {
                                    row[i] += kh[i] * delta;
                                    dot_q += row[i] as f64 * qh[i] as f64;
                                }
                                out_tok[hv * ds + j] = (dot_q as f32) * scale;
                            }
                            let normed =
                                rms_norm(&out_tok[hv * ds..(hv + 1) * ds], &ssm_norm, q.rms_eps);
                            for j in 0..ds {
                                out_tok[hv * ds + j] = normed[j] * silu(z[hv * ds + j]);
                            }
                        }
                    }
                };

                if batch.isolated {
                    let mut ctx_hist = vec![0.0f32; (ck - 1) * cd];
                    let mut ctx_state = vec![0.0f32; nv * ds * ds];
                    if batch.gdn_ctx_len > 0 {
                        run_gdn_range(
                            0,
                            batch.gdn_ctx_len,
                            &mut ctx_hist,
                            &mut ctx_state,
                            &mut gdn_out_all,
                        );
                    }
                    for &(s, end) in &gdn_ranges {
                        let mut seg_hist = ctx_hist.clone();
                        let mut seg_state = ctx_state.clone();
                        run_gdn_range(s, end, &mut seg_hist, &mut seg_state, &mut gdn_out_all);
                    }
                } else {
                    for &(s, end) in &gdn_ranges {
                        let mut seg_hist = vec![0.0f32; (ck - 1) * cd];
                        let mut seg_state = vec![0.0f32; nv * ds * ds];
                        run_gdn_range(s, end, &mut seg_hist, &mut seg_state, &mut gdn_out_all);
                    }
                }

                matmul_rows_2d(g, &pfx("ssm_out.weight"), &gdn_out_all, n_tok)?
            } else {
                let qg_all = matmul_rows_2d(g, &pfx("attn_q.weight"), &xn, n_tok)?;
                let mut k_all = matmul_rows_2d(g, &pfx("attn_k.weight"), &xn, n_tok)?;
                let v_all = matmul_rows_2d(g, &pfx("attn_v.weight"), &xn, n_tok)?;
                let qnw = read_1d_f32(g, &pfx("attn_q_norm.weight"))?;
                let knw = read_1d_f32(g, &pfx("attn_k_norm.weight"))?;

                let mut q_all = vec![0.0f32; n_tok * nh * hd];
                let mut gate_all = vec![0.0f32; n_tok * nh * hd];
                for ti in 0..n_tok {
                    let pos = batch.mrope_pos[ti];
                    for hi in 0..nh {
                        let qg_base = ti * nh * 2 * hd + hi * 2 * hd;
                        let q_dst = &mut q_all[(ti * nh + hi) * hd..(ti * nh + hi + 1) * hd];
                        let qn = rms_norm(&qg_all[qg_base..qg_base + hd], &qnw, q.rms_eps);
                        q_dst.copy_from_slice(&qn);
                        apply_partial_imrope_cpu(
                            q_dst,
                            pos,
                            q.rope_dims as usize,
                            q.rope_sections,
                            q.rope_base,
                        );
                        gate_all[(ti * nh + hi) * hd..(ti * nh + hi + 1) * hd]
                            .copy_from_slice(&qg_all[qg_base + hd..qg_base + 2 * hd]);
                    }
                    for kh in 0..nkv {
                        let k_dst = &mut k_all[(ti * nkv + kh) * hd..(ti * nkv + kh + 1) * hd];
                        let kn = rms_norm(k_dst, &knw, q.rms_eps);
                        k_dst.copy_from_slice(&kn);
                        apply_partial_imrope_cpu(
                            k_dst,
                            pos,
                            q.rope_dims as usize,
                            q.rope_sections,
                            q.rope_base,
                        );
                    }
                }

                // Bidirectional segment attention over DecisionSegment spans (no causal mask).
                let gqa = nh / nkv;
                let scale = (hd as f64).sqrt().recip();
                let mut attn_out = vec![0.0f32; n_tok * nh * hd];
                for seg in &batch.attn_segments {
                    let k_spans = [
                        (seg.k0_start as usize, seg.k0_end as usize),
                        (seg.k1_start as usize, seg.k1_end as usize),
                    ];
                    let total_k: usize = k_spans.iter().map(|&(a, b)| b.saturating_sub(a)).sum();
                    for qi in seg.q_start as usize..seg.q_end as usize {
                        for hi in 0..nh {
                            let kh = hi / gqa;
                            let qv = &q_all[(qi * nh + hi) * hd..(qi * nh + hi + 1) * hd];
                            let mut scores = Vec::with_capacity(total_k);
                            let mut mx = f64::NEG_INFINITY;
                            for &(ks, ke) in &k_spans {
                                for ki in ks..ke {
                                    let kv = &k_all[(ki * nkv + kh) * hd..(ki * nkv + kh + 1) * hd];
                                    let mut d = 0.0f64;
                                    for j in 0..hd {
                                        d += qv[j] as f64 * kv[j] as f64;
                                    }
                                    let sc = d * scale;
                                    mx = mx.max(sc);
                                    scores.push((ki, sc));
                                }
                            }
                            let mut denom = 0.0f64;
                            let mut acc = vec![0.0f64; hd];
                            for &(ki, sc) in &scores {
                                let p = (sc - mx).exp();
                                denom += p;
                                let vv = &v_all[(ki * nkv + kh) * hd..(ki * nkv + kh + 1) * hd];
                                for j in 0..hd {
                                    acc[j] += p * vv[j] as f64;
                                }
                            }
                            let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                            let dst = &mut attn_out[(qi * nh + hi) * hd..(qi * nh + hi + 1) * hd];
                            let gv = &gate_all[(qi * nh + hi) * hd..(qi * nh + hi + 1) * hd];
                            for j in 0..hd {
                                dst[j] = (acc[j] * inv) as f32 * sigmoid(gv[j]);
                            }
                        }
                    }
                }

                matmul_rows_2d(g, &pfx("attn_output.weight"), &attn_out, n_tok)?
            };

            for i in 0..n_tok * e {
                h[i] += sub[i];
            }

            // SwiGLU dense MLP
            let pn_w = read_1d_f32(g, &pfx("post_attention_norm.weight"))?;
            let mut x2 = vec![0.0f32; n_tok * e];
            for ti in 0..n_tok {
                let norm = rms_norm(&h[ti * e..(ti + 1) * e], &pn_w, q.rms_eps);
                x2[ti * e..(ti + 1) * e].copy_from_slice(&norm);
            }
            let fg = matmul_rows_2d(g, &pfx("ffn_gate.weight"), &x2, n_tok)?;
            let fu = matmul_rows_2d(g, &pfx("ffn_up.weight"), &x2, n_tok)?;
            let mut ffn_mid = vec![0.0f32; fg.len()];
            for i in 0..fg.len() {
                ffn_mid[i] = silu(fg[i]) * fu[i];
            }
            let ffn_out = matmul_rows_2d(g, &pfx("ffn_down.weight"), &ffn_mid, n_tok)?;
            for i in 0..n_tok * e {
                h[i] += ffn_out[i];
            }
        }

        // Final RMSNorm + readout projection at marker positions
        let out_nw = read_1d_f32(g, "output_norm.weight")?;
        let mut results = Vec::with_capacity(batch.readout_positions.len());
        for &rpos in &batch.readout_positions {
            let ri = rpos as usize;
            let hn = rms_norm(&h[ri * e..(ri + 1) * e], &out_nw, q.rms_eps);
            let mut logits = vec![0.0f32; n_codes];
            for c in 0..n_codes {
                let rw = &readout_weights_f32[c * e..(c + 1) * e];
                let mut s = 0.0f64;
                for j in 0..e {
                    s += hn[j] as f64 * rw[j] as f64;
                }
                logits[c] = s as f32;
            }
            results.push(logits);
        }
        Ok(results)
    }
}

// --------------------------------------------------------------------------------------------
// Synthetic tiny `pplx-decider-v4` checkpoint writer (and its byte/KV helpers) shared by the
// Metal/Vulkan and CUDA parity tests.
// --------------------------------------------------------------------------------------------

fn put_u32(v: &mut Vec<u8>, x: u32) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_u64(v: &mut Vec<u8>, x: u64) {
    v.extend_from_slice(&x.to_le_bytes());
}
fn put_str(v: &mut Vec<u8>, s: &str) {
    put_u64(v, s.len() as u64);
    v.extend_from_slice(s.as_bytes());
}
pub fn put_kv_str(v: &mut Vec<u8>, k: &str, val: &str) {
    put_str(v, k);
    put_u32(v, 8);
    put_str(v, val);
}
pub fn put_kv_u32(v: &mut Vec<u8>, k: &str, val: u32) {
    put_str(v, k);
    put_u32(v, 4);
    put_u32(v, val);
}
pub fn put_kv_f32(v: &mut Vec<u8>, k: &str, val: f32) {
    put_str(v, k);
    put_u32(v, 6);
    v.extend_from_slice(&val.to_le_bytes());
}
pub fn put_kv_bool(v: &mut Vec<u8>, k: &str, val: bool) {
    put_str(v, k);
    put_u32(v, 7);
    v.push(u8::from(val));
}
pub fn put_kv_i32_arr(v: &mut Vec<u8>, k: &str, vals: &[i32]) {
    put_str(v, k);
    put_u32(v, 9); // GGUF_TYPE_ARRAY
    put_u32(v, 5); // GGUF_TYPE_INT32
    put_u64(v, vals.len() as u64);
    for &x in vals {
        v.extend_from_slice(&x.to_le_bytes());
    }
}

pub fn ggml_type_id(c: Canonical) -> u32 {
    let want = c.ggml();
    (0..=50u32)
        .find(|&id| gguf::GgufType::from_u32(id) == Some(want))
        .expect("ggml type id")
}

pub fn synth_bf16_bytes(n_elems: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
    let mut out = Vec::with_capacity(n_elems * 2);
    for _ in 0..n_elems {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32) - 0.5;
        out.extend_from_slice(&bf16::from_f32(u * scale).to_bits().to_le_bytes());
    }
    out
}

/// Deterministic Q8_0 GGUF tensor bytes (per 32-block: f16 scale + 32 int8 codes).
pub fn synth_q8_bytes(n_elems: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15) | 1;
    let mut vals = Vec::with_capacity(n_elems);
    for _ in 0..n_elems {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let u = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32) - 0.5;
        vals.push(u * scale);
    }
    let mut out = Vec::with_capacity(n_elems / 32 * 34);
    for chunk in vals.chunks(32) {
        let amax = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let d = amax / 127.0;
        out.extend_from_slice(&half::f16::from_f32(d).to_bits().to_le_bytes());
        let inv = if d > 0.0 { 1.0 / d } else { 0.0 };
        for &v in chunk {
            out.push((v * inv).round().clamp(-127.0, 127.0) as i8 as u8);
        }
    }
    out
}

pub fn f32_bytes(vals: &[f32]) -> Vec<u8> {
    bytemuck::cast_slice(vals).to_vec()
}

pub fn gen_f32_vec(n: usize, seed: u64, base: f32, amp: f32) -> Vec<f32> {
    let mut s = seed.wrapping_add(0xD1B5_4A32_D192_ED03) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = ((s >> 40) as u32) as f32 / ((1u32 << 24) as f32) - 0.5;
            base + u * amp
        })
        .collect()
}

pub struct TensorDef {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub bytes: Vec<u8>,
}

pub fn write_gguf(path: &Path, kvs: &[u8], n_kv: u64, tensors: &[TensorDef]) -> Result<()> {
    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    put_u32(&mut buf, 3);
    put_u64(&mut buf, tensors.len() as u64);
    put_u64(&mut buf, n_kv);
    buf.extend_from_slice(kvs);

    let mut off = 0u64;
    for t in tensors {
        put_str(&mut buf, &t.name);
        put_u32(&mut buf, t.dims.len() as u32);
        for &d in &t.dims {
            put_u64(&mut buf, d);
        }
        put_u32(&mut buf, t.ty);
        put_u64(&mut buf, off);
        let aligned = (t.bytes.len() as u64).next_multiple_of(32);
        off += aligned;
    }
    while buf.len() % 32 != 0 {
        buf.push(0);
    }
    for t in tensors {
        buf.extend_from_slice(&t.bytes);
        while buf.len() % 32 != 0 {
            buf.push(0);
        }
    }
    std::fs::write(path, buf)?;
    Ok(())
}

/// Build a tiny 4-layer `pplx-decider-v4` GGUF (3 GDN layers + 1 noncausal full-attention layer)
/// using real `d_state = 128`, `head_dim = 256`, `rope_dims = 64`, `n_embd = 256`, `n_ff = 256`.
pub fn write_toy_pplx_v4_gguf(path: &Path, is_decision: bool, compact_readout: bool) -> Result<()> {
    write_toy_pplx_v4_gguf_with_interval(path, is_decision, compact_readout, 4)
}

/// Same toy checkpoint with a custom `full_attention_interval` (`1` -> every layer full attention,
/// `> n_layer` -> every layer GDN) to isolate the two mixer paths in parity tests.
pub fn write_toy_pplx_v4_gguf_with_interval(
    path: &Path,
    is_decision: bool,
    compact_readout: bool,
    interval: u32,
) -> Result<()> {
    write_toy_pplx_v4_gguf_quant(path, is_decision, compact_readout, interval, false)
}

/// Same toy checkpoint with optional `Q8_0` 2D projection weights (`q8_weights = true`).
pub fn write_toy_pplx_v4_gguf_quant(
    path: &Path,
    is_decision: bool,
    compact_readout: bool,
    interval: u32,
    q8_weights: bool,
) -> Result<()> {
    let e = 256usize;
    let ff = 256usize;
    let n_layer = 4usize;
    let n_head = 2usize;
    let n_kv = 1usize;
    let hd = 256usize;
    let ds = 128usize;
    let nk = 1usize;
    let nv = 2usize;
    let ck = 4usize;
    let kd = nk * ds;
    let vd = nv * ds;
    let cd = 2 * kd + vd;
    let vocab = 64usize;
    let n_codes = 8usize;

    let mut kvs = Vec::new();
    let mut n_kv_cnt = 0u64;
    macro_rules! kv {
        ($f:ident, $k:expr, $v:expr) => {{
            $f(&mut kvs, $k, $v);
            n_kv_cnt += 1;
        }};
    }
    kv!(put_kv_str, "general.architecture", "qwen35");
    kv!(put_kv_u32, "qwen35.block_count", n_layer as u32);
    kv!(put_kv_u32, "qwen35.embedding_length", e as u32);
    kv!(put_kv_u32, "qwen35.feed_forward_length", ff as u32);
    kv!(put_kv_u32, "qwen35.attention.head_count", n_head as u32);
    kv!(put_kv_u32, "qwen35.attention.head_count_kv", n_kv as u32);
    kv!(put_kv_u32, "qwen35.attention.key_length", hd as u32);
    kv!(put_kv_u32, "qwen35.attention.value_length", hd as u32);
    kv!(put_kv_f32, "qwen35.attention.layer_norm_rms_epsilon", 1e-6);
    kv!(put_kv_u32, "qwen35.rope.dimension_count", 64);
    kv!(put_kv_f32, "qwen35.rope.freq_base", 10_000_000.0);
    kv!(
        put_kv_i32_arr,
        "qwen35.rope.dimension_sections",
        &[11, 11, 10, 0]
    );
    kv!(put_kv_u32, "qwen35.full_attention_interval", interval);
    kv!(put_kv_u32, "qwen35.ssm.conv_kernel", ck as u32);
    kv!(put_kv_u32, "qwen35.ssm.state_size", ds as u32);
    kv!(put_kv_u32, "qwen35.ssm.group_count", nk as u32);
    kv!(put_kv_u32, "qwen35.ssm.time_step_rank", nv as u32);
    kv!(put_kv_u32, "qwen35.ssm.inner_size", vd as u32);
    kv!(put_kv_u32, "qwen35.context_length", 1024);
    if is_decision {
        kv!(put_kv_str, "qwen35.decision.type", "pplx-decider-v4");
        kv!(put_kv_bool, "qwen35.attention.causal", false);
        kv!(put_kv_f32, "qwen35.decision.temperature.choice", 1.226388);
        kv!(put_kv_f32, "qwen35.decision.temperature.score", 1.226388);
        kv!(put_kv_f32, "qwen35.decision.temperature.noul", 1.226388);
    }

    let bf16_ty = ggml_type_id(Canonical::Bf16);
    let f32_ty = ggml_type_id(Canonical::F32);
    let wty = if q8_weights { ggml_type_id(Canonical::Q8) } else { bf16_ty };
    let wb = |n: usize, seed: u64, scale: f32| -> Vec<u8> {
        if q8_weights {
            synth_q8_bytes(n, seed, scale)
        } else {
            synth_bf16_bytes(n, seed, scale)
        }
    };
    let mut tensors = Vec::new();
    let mut seed = 100u64;
    let mut next_seed = || {
        seed += 17;
        seed
    };

    tensors.push(TensorDef {
        name: "token_embd.weight".into(),
        dims: vec![e as u64, vocab as u64],
        ty: bf16_ty,
        bytes: synth_bf16_bytes(e * vocab, next_seed(), 0.25),
    });

    for il in 0..n_layer {
        let p = |s: &str| format!("blk.{il}.{s}");
        tensors.push(TensorDef {
            name: p("attn_norm.weight"),
            dims: vec![e as u64],
            ty: f32_ty,
            bytes: f32_bytes(&gen_f32_vec(e, next_seed(), 1.0, 0.2)),
        });
        let is_full = (il + 1) % interval as usize == 0;
        if !is_full {
            tensors.push(TensorDef {
                name: p("attn_qkv.weight"),
                dims: vec![e as u64, cd as u64],
                ty: wty,
                bytes: wb(e * cd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_gate.weight"),
                dims: vec![e as u64, vd as u64],
                ty: wty,
                bytes: wb(e * vd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("ssm_beta.weight"),
                dims: vec![e as u64, nv as u64],
                ty: wty,
                bytes: wb(e * nv, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("ssm_alpha.weight"),
                dims: vec![e as u64, nv as u64],
                ty: wty,
                bytes: wb(e * nv, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("ssm_dt.bias"),
                dims: vec![nv as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(nv, next_seed(), -0.5, 0.4)),
            });
            tensors.push(TensorDef {
                name: p("ssm_a"),
                dims: vec![nv as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(nv, next_seed(), -0.8, 0.4)),
            });
            tensors.push(TensorDef {
                name: p("ssm_conv1d.weight"),
                dims: vec![ck as u64, cd as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(ck * cd, next_seed(), 0.0, 0.2)),
            });
            tensors.push(TensorDef {
                name: p("ssm_norm.weight"),
                dims: vec![ds as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(ds, next_seed(), 1.0, 0.2)),
            });
            tensors.push(TensorDef {
                name: p("ssm_out.weight"),
                dims: vec![vd as u64, e as u64],
                ty: wty,
                bytes: wb(vd * e, next_seed(), 0.08),
            });
        } else {
            tensors.push(TensorDef {
                name: p("attn_q.weight"),
                dims: vec![e as u64, (2 * n_head * hd) as u64],
                ty: wty,
                bytes: wb(e * 2 * n_head * hd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_k.weight"),
                dims: vec![e as u64, (n_kv * hd) as u64],
                ty: wty,
                bytes: wb(e * n_kv * hd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_v.weight"),
                dims: vec![e as u64, (n_kv * hd) as u64],
                ty: wty,
                bytes: wb(e * n_kv * hd, next_seed(), 0.08),
            });
            tensors.push(TensorDef {
                name: p("attn_q_norm.weight"),
                dims: vec![hd as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(hd, next_seed(), 1.0, 0.2)),
            });
            tensors.push(TensorDef {
                name: p("attn_k_norm.weight"),
                dims: vec![hd as u64],
                ty: f32_ty,
                bytes: f32_bytes(&gen_f32_vec(hd, next_seed(), 1.0, 0.2)),
            });
            tensors.push(TensorDef {
                name: p("attn_output.weight"),
                dims: vec![(n_head * hd) as u64, e as u64],
                ty: wty,
                bytes: wb(n_head * hd * e, next_seed(), 0.08),
            });
        }
        tensors.push(TensorDef {
            name: p("post_attention_norm.weight"),
            dims: vec![e as u64],
            ty: f32_ty,
            bytes: f32_bytes(&gen_f32_vec(e, next_seed(), 1.0, 0.2)),
        });
        tensors.push(TensorDef {
            name: p("ffn_gate.weight"),
            dims: vec![e as u64, ff as u64],
            ty: wty,
            bytes: wb(e * ff, next_seed(), 0.08),
        });
        tensors.push(TensorDef {
            name: p("ffn_up.weight"),
            dims: vec![e as u64, ff as u64],
            ty: wty,
            bytes: wb(e * ff, next_seed(), 0.08),
        });
        tensors.push(TensorDef {
            name: p("ffn_down.weight"),
            dims: vec![ff as u64, e as u64],
            ty: wty,
            bytes: wb(ff * e, next_seed(), 0.08),
        });
    }

    tensors.push(TensorDef {
        name: "output_norm.weight".into(),
        dims: vec![e as u64],
        ty: f32_ty,
        bytes: f32_bytes(&gen_f32_vec(e, next_seed(), 1.0, 0.2)),
    });
    if compact_readout {
        tensors.push(TensorDef {
            name: "readout.weight".into(),
            dims: vec![e as u64, n_codes as u64],
            ty: f32_ty,
            bytes: f32_bytes(&gen_f32_vec(e * n_codes, next_seed(), 0.0, 0.2)),
        });
    } else {
        tensors.push(TensorDef {
            name: "output.weight".into(),
            dims: vec![e as u64, vocab as u64],
            ty: bf16_ty,
            bytes: synth_bf16_bytes(e * vocab, next_seed(), 0.15),
        });
    }

    write_gguf(path, &kvs, n_kv_cnt, &tensors)
}
