//! NVIDIA Nemotron 3.5 Decision 8B (`mistral3` bidirectional Ministral-3 decision model)
//! config, YaRN RoPE + Llama-4 temperature scaling, attention segment layouts, and CPU F32 oracle.

use anyhow::{bail, Context, Result};
use gguf::Gguf;
use quant::{dequant_row, Canonical};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecisionAttnLayoutKind {
    /// Independent bidirectional sequence per question (checkpoint default; 100% NVIDIA parity).
    StateSeesOwnQuestion,
    /// Shared state attends only to itself; each question attends to shared state + itself.
    StateSeesNoQuestions,
    /// Shared state attends to all tokens; each question attends to shared state + itself.
    StateSeesAllQuestions,
}

impl DecisionAttnLayoutKind {
    pub fn from_env() -> Self {
        match std::env::var("LUNATIC_NEMOTRON_DECISION_LAYOUT")
            .ok()
            .as_deref()
            .map(str::trim)
        {
            Some("state_sees_no_questions") => Self::StateSeesNoQuestions,
            Some("state_sees_all_questions") => Self::StateSeesAllQuestions,
            _ => Self::StateSeesOwnQuestion,
        }
    }
}

/// Packed segment attention descriptor: queries `[q_start, q_end)` attend to keys
/// `[k0_start, k0_end) ∪ [k1_start, k1_end)` without a causal mask.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DecisionSegment {
    pub q_start: u32,
    pub q_end: u32,
    pub k0_start: u32,
    pub k0_end: u32,
    pub k1_start: u32,
    pub k1_end: u32,
    pub pad0: u32,
    pub pad1: u32,
}

impl DecisionSegment {
    pub fn new(q_start: u32, q_end: u32, k0_start: u32, k0_end: u32, k1_start: u32, k1_end: u32) -> Self {
        Self { q_start, q_end, k0_start, k0_end, k1_start, k1_end, pad0: 0, pad1: 0 }
    }
}

/// Hyperparameters and decision configuration parsed from a `Nemotron-3.5-Decision` GGUF.
#[derive(Debug, Clone)]
pub struct NemotronDecisionConfig {
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub vocab_size: u32,
    pub ctx_len: u32,
    pub rms_eps: f32,
    pub is_causal: bool,
    pub rope_dims: u32,
    pub rope_base: f32,
    pub is_yarn: bool,
    pub rope_scaling_factor: f32,
    pub rope_orig_ctx: u32,
    pub yarn_beta_fast: f32,
    pub yarn_beta_slow: f32,
    pub yarn_log_mul: f32,
    pub attn_temp_scale: f32,
    pub state_end_token_id: Option<u32>,
    pub readout_token_id: u32,
    pub labels: Vec<String>,
    pub temp_choice: f32,
    pub temp_score: f32,
    pub temp_noul: f32,
}

/// Returns `true` when `g` is a `Nemotron-3.5-Decision` GGUF (`mistral3` + `decision.type`).
pub fn is_nemotron_decision_gguf(g: &Gguf) -> bool {
    g.meta.get_str("general.architecture") == Some("mistral3")
        && g.meta.get_str("mistral3.decision.type") == Some("nvidia-nemotron-decision")
}

impl NemotronDecisionConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g.meta.get_str("general.architecture").context("missing general.architecture")?;
        if arch != "mistral3" {
            bail!("expected general.architecture=mistral3, got {arch:?}");
        }
        let dec_type = g.meta.get_str("mistral3.decision.type").unwrap_or("");
        if dec_type != "nvidia-nemotron-decision" {
            bail!("expected mistral3.decision.type=\"nvidia-nemotron-decision\", got {dec_type:?}");
        }
        let m = &g.meta;
        let req = |k: &str| -> Result<u32> {
            m.get_u32(&format!("mistral3.{k}"))
                .with_context(|| format!("missing mistral3.{k}"))
        };

        let n_embd = req("embedding_length")?;
        let n_head = req("attention.head_count")?;
        let n_kv = req("attention.head_count_kv")?;
        let head_dim = m.get_u32("mistral3.attention.key_length").unwrap_or(n_embd / n_head);
        let value_len = m.get_u32("mistral3.attention.value_length").unwrap_or(head_dim);
        if head_dim != value_len {
            bail!("key_length {head_dim} != value_length {value_len}");
        }
        let vocab_size = m
            .get_u32("mistral3.vocab_size")
            .or_else(|| g.tensors.iter().find(|t| t.name == "token_embd.weight").and_then(|t| t.dims.get(1).copied()).map(|v| v as u32))
            .context("missing vocab_size")?;
        let is_causal = m.get_bool("mistral3.attention.causal").unwrap_or(false);
        if is_causal {
            bail!("Nemotron-3.5-Decision requires bidirectional attention (mistral3.attention.causal=false)");
        }
        let is_yarn = m.get_str("mistral3.rope.scaling.type") == Some("yarn");
        let state_end_token_id = m.get_u32("mistral3.decision.state_end_token_id").or_else(|| {
            m.get_str("mistral3.decision.state_end_token_id")
                .and_then(|s| s.parse::<u32>().ok())
        });
        let readout_token_id = m.get_u32("tokenizer.ggml.mask_token_id").unwrap_or(100);
        let labels = m
            .get_str_array("mistral3.decision.labels")
            .filter(|v| !v.is_empty())
            .unwrap_or_else(default_decision_labels);

        Ok(Self {
            n_layer: req("block_count")?,
            n_embd,
            n_ff: req("feed_forward_length")?,
            n_head,
            n_kv,
            head_dim,
            vocab_size,
            ctx_len: m.get_u32("mistral3.context_length").unwrap_or(131_072),
            rms_eps: m.get_f32("mistral3.attention.layer_norm_rms_epsilon").unwrap_or(1e-5),
            is_causal,
            rope_dims: m.get_u32("mistral3.rope.dimension_count").unwrap_or(head_dim),
            rope_base: m.get_f32("mistral3.rope.freq_base").unwrap_or(5_000_000.0),
            is_yarn,
            rope_scaling_factor: m.get_f32("mistral3.rope.scaling.factor").unwrap_or(1.0),
            rope_orig_ctx: m.get_u32("mistral3.rope.scaling.original_context_length").unwrap_or(16_384),
            yarn_beta_fast: m.get_f32("mistral3.rope.scaling.yarn_beta_fast").unwrap_or(32.0),
            yarn_beta_slow: m.get_f32("mistral3.rope.scaling.yarn_beta_slow").unwrap_or(1.0),
            yarn_log_mul: m.get_f32("mistral3.rope.scaling.yarn_log_multiplier").unwrap_or(1.0),
            attn_temp_scale: m.get_f32("mistral3.attention.temperature_scale").unwrap_or(0.0),
            state_end_token_id,
            readout_token_id,
            labels,
            temp_choice: m.get_f32("mistral3.decision.temperature.choice").unwrap_or(1.0),
            temp_score: m.get_f32("mistral3.decision.temperature.score").unwrap_or(1.0),
            temp_noul: m.get_f32("mistral3.decision.temperature.noul").unwrap_or(1.0),
        })
    }

    pub fn q_dim(&self) -> u32 {
        self.n_head * self.head_dim
    }

    pub fn kv_dim(&self) -> u32 {
        self.n_kv * self.head_dim
    }
}

pub fn default_decision_labels() -> Vec<String> {
    let mut out = Vec::with_capacity(256);
    for c in 'A'..='Z' {
        out.push(c.to_string());
    }
    for c in 'a'..='z' {
        out.push(c.to_string());
    }
    for d in '0'..='9' {
        out.push(d.to_string());
    }
    // Two-letter codes matching decision.json order up to 256 entries are read from GGUF when present.
    out
}

/// Exact YaRN inverse frequencies `inv_freq[rope_dims / 2]` and `attn_factor` matching
/// `llama.cpp` (`get_yarn_attn_factor` + `ggml_rope_yarn_corr_dims`) and HuggingFace `Ministral3`.
pub fn yarn_inv_freqs(cfg: &NemotronDecisionConfig) -> (Vec<f32>, f32) {
    let n_dims = cfg.rope_dims as usize;
    let half = n_dims / 2;
    let mut inv_freq = Vec::with_capacity(half);

    if !cfg.is_yarn || cfg.rope_scaling_factor <= 1.0 {
        for k in 0..half {
            let theta = (cfg.rope_base as f64).powf(-(2.0 * k as f64) / n_dims as f64);
            inv_freq.push(theta as f32);
        }
        return (inv_freq, 1.0);
    }

    let freq_scale = 1.0f32 / cfg.rope_scaling_factor;
    let corr_dim = |n_rot: f32| -> f32 {
        (n_dims as f32)
            * ((cfg.rope_orig_ctx as f32) / (n_rot * 2.0 * std::f32::consts::PI)).ln()
            / (2.0 * cfg.rope_base.ln())
    };
    let low = corr_dim(cfg.yarn_beta_fast).floor().max(0.0);
    let high = corr_dim(cfg.yarn_beta_slow).ceil().min((n_dims - 1) as f32);
    let span = (high - low).max(0.001);

    for k in 0..half {
        let theta_extrap = (cfg.rope_base as f64).powf(-(2.0 * k as f64) / n_dims as f64) as f32;
        let theta_interp = freq_scale * theta_extrap;
        let ramp_mix = 1.0 - ((k as f32 - low) / span).clamp(0.0, 1.0);
        inv_freq.push(theta_interp * (1.0 - ramp_mix) + theta_extrap * ramp_mix);
    }

    let get_mscale = |scale: f32, mscale: f32| -> f32 {
        if scale <= 1.0 { 1.0 } else { 0.1 * mscale * scale.ln() + 1.0 }
    };
    let attn_factor = if cfg.yarn_log_mul != 0.0 {
        get_mscale(cfg.rope_scaling_factor, 1.0) / get_mscale(cfg.rope_scaling_factor, cfg.yarn_log_mul)
    } else {
        get_mscale(cfg.rope_scaling_factor, 1.0)
    };
    (inv_freq, attn_factor)
}

/// Ministral-3 / Llama-4 per-position query scaling:
/// `1.0 + beta * ln(1.0 + floor(pos / orig_max_pos))`.
#[inline]
pub fn llama4_q_scale(pos: u32, beta: f32, orig_ctx: u32) -> f32 {
    if beta == 0.0 || orig_ctx == 0 {
        1.0
    } else {
        1.0 + beta * (1.0 + (pos / orig_ctx) as f32).ln()
    }
}

/// Pack multi-question `(state_ids, suffix_ids_list)` according to `layout` into
/// `(flat_input_ids, position_ids, segments, readout_positions)`.
pub fn pack_decision_batch(
    layout: DecisionAttnLayoutKind,
    state_ids: &[u32],
    suffixes: &[&[u32]],
) -> (Vec<u32>, Vec<u32>, Vec<DecisionSegment>, Vec<u32>) {
    if suffixes.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    }
    match layout {
        DecisionAttnLayoutKind::StateSeesOwnQuestion => {
            let total: usize = suffixes.iter().map(|s| state_ids.len() + s.len()).sum();
            let mut input_ids = Vec::with_capacity(total);
            let mut position_ids = Vec::with_capacity(total);
            let mut segments = Vec::with_capacity(suffixes.len());
            let mut readouts = Vec::with_capacity(suffixes.len());
            for suf in suffixes {
                let q_start = input_ids.len() as u32;
                let seq_len = state_ids.len() + suf.len();
                input_ids.extend_from_slice(state_ids);
                input_ids.extend_from_slice(suf);
                position_ids.extend(0..seq_len as u32);
                let q_end = input_ids.len() as u32;
                segments.push(DecisionSegment::new(q_start, q_end, q_start, q_end, 0, 0));
                readouts.push(q_end - 1);
            }
            (input_ids, position_ids, segments, readouts)
        }
        DecisionAttnLayoutKind::StateSeesNoQuestions | DecisionAttnLayoutKind::StateSeesAllQuestions => {
            let state_len = state_ids.len() as u32;
            let total: usize = state_ids.len() + suffixes.iter().map(|s| s.len()).sum::<usize>();
            let mut input_ids = Vec::with_capacity(total);
            let mut position_ids = Vec::with_capacity(total);
            let mut segments = Vec::with_capacity(suffixes.len() + 1);
            let mut readouts = Vec::with_capacity(suffixes.len());

            input_ids.extend_from_slice(state_ids);
            position_ids.extend(0..state_len);
            let total_u32 = total as u32;
            let state_k_end = if layout == DecisionAttnLayoutKind::StateSeesAllQuestions {
                total_u32
            } else {
                state_len
            };
            segments.push(DecisionSegment::new(0, state_len, 0, state_k_end, 0, 0));

            for suf in suffixes {
                let q_start = input_ids.len() as u32;
                input_ids.extend_from_slice(suf);
                position_ids.extend(state_len..state_len + suf.len() as u32);
                let q_end = input_ids.len() as u32;
                segments.push(DecisionSegment::new(q_start, q_end, 0, state_len, q_start, q_end));
                readouts.push(q_end - 1);
            }
            (input_ids, position_ids, segments, readouts)
        }
    }
}

/// Pre-dequantize specific rows from `output.weight` (falling back to `token_embd.weight` if tied).
pub fn read_decision_output_rows(
    g: &Gguf,
    cfg: &NemotronDecisionConfig,
    token_ids: &[u32],
) -> Result<Vec<f32>> {
    let name = if g.tensors.iter().any(|t| t.name == "output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("missing {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let n_embd = cfg.n_embd as usize;
    let row_bytes = (n_embd / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let bytes = g.tensor_bytes(name)?;
    let scale = crate::flint::read_weight_scale_scalar(g, name)?;

    let mut out = vec![0.0f32; token_ids.len() * n_embd];
    for (idx, &tid) in token_ids.iter().enumerate() {
        let tid_u = tid as usize;
        if (tid_u + 1) * row_bytes > bytes.len() {
            bail!("token_id {tid} out of range for {name}");
        }
        let dst = &mut out[idx * n_embd..(idx + 1) * n_embd];
        dequant_row(canon, &bytes[tid_u * row_bytes..(tid_u + 1) * row_bytes], dst);
        if scale != 1.0 {
            for v in dst.iter_mut() {
                *v *= scale;
            }
        }
    }
    Ok(out)
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    let scale = crate::flint::read_weight_scale_scalar(g, name)?;
    if scale != 1.0 {
        for v in out.iter_mut() {
            *v *= scale;
        }
    }
    Ok(out)
}

fn dequant_gguf_row_f32(g: &Gguf, name: &str, row: usize, cols: usize, out: &mut [f32]) -> Result<()> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let row_bytes = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let bytes = g.tensor_bytes(name)?;
    dequant_row(canon, &bytes[row * row_bytes..(row + 1) * row_bytes], out);
    let scale = crate::flint::read_weight_scale_scalar(g, name)?;
    if scale != 1.0 {
        for v in out.iter_mut() {
            *v *= scale;
        }
    }
    Ok(())
}

fn rmsnorm_row(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let ss: f32 = x.iter().map(|&v| v * v).sum::<f32>() / x.len() as f32;
    let inv = 1.0 / (ss + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * w[i];
    }
}

fn matmul_t(x: &[f32], w: &[f32], n_tok: usize, rows: usize, k: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; n_tok * rows];
    for t in 0..n_tok {
        let xr = &x[t * k..(t + 1) * k];
        for r in 0..rows {
            let wr = &w[r * k..(r + 1) * k];
            let mut acc = 0.0f32;
            for c in 0..k {
                acc += xr[c] * wr[c];
            }
            out[t * rows + r] = acc;
        }
    }
    out
}

/// Apply normal (adjacent-pair) YaRN RoPE in-place to `[n_tok, n_h, hd]`.
fn apply_norm_rope(
    buf: &mut [f32],
    pos_ids: &[u32],
    n_h: usize,
    hd: usize,
    rope_dims: usize,
    inv_freq: &[f32],
    attn_factor: f32,
) {
    let half = rope_dims / 2;
    for (t, &pos) in pos_ids.iter().enumerate() {
        let p = pos as f32;
        for h in 0..n_h {
            let head = &mut buf[(t * n_h + h) * hd..(t * n_h + h + 1) * hd];
            for k in 0..half {
                let ang = p * inv_freq[k];
                let c = ang.cos() * attn_factor;
                let s = ang.sin() * attn_factor;
                let x0 = head[2 * k];
                let x1 = head[2 * k + 1];
                head[2 * k] = x0 * c - x1 * s;
                head[2 * k + 1] = x0 * s + x1 * c;
            }
        }
    }
}

/// Streaming CPU F32 reference oracle for `Nemotron-3.5-Decision-8B`.
/// Streams layer weights directly from GGUF one layer at a time so even full 8.5B Q8_0
/// parity checks run with minimal host RAM overhead.
pub struct NemotronDecisionCpu {
    pub cfg: NemotronDecisionConfig,
    pub inv_freq: Vec<f32>,
    pub attn_factor: f32,
}

impl NemotronDecisionCpu {
    pub fn new(cfg: NemotronDecisionConfig) -> Self {
        let (inv_freq, attn_factor) = yarn_inv_freqs(&cfg);
        Self { cfg, inv_freq, attn_factor }
    }

    /// Evaluate forward pass on `input_ids` with `position_ids` and `segments`, returning
    /// `[readouts.len()][candidate_ids[r].len()]` (or full `vocab_size` if `candidate_ids` is `None`).
    pub fn eval_readouts(
        &self,
        g: &Gguf,
        input_ids: &[u32],
        position_ids: &[u32],
        segments: &[DecisionSegment],
        readouts: &[u32],
        candidate_ids: Option<&[&[u32]]>,
    ) -> Result<Vec<Vec<f32>>> {
        let n = input_ids.len();
        anyhow::ensure!(n > 0 && position_ids.len() == n, "input/pos length mismatch");
        let e = self.cfg.n_embd as usize;
        let nh = self.cfg.n_head as usize;
        let nkv = self.cfg.n_kv as usize;
        let hd = self.cfg.head_dim as usize;
        let qd = self.cfg.q_dim() as usize;
        let kvd = self.cfg.kv_dim() as usize;
        let n_ff = self.cfg.n_ff as usize;
        let gqa = nh / nkv;
        let scale = 1.0f32 / (hd as f32).sqrt();

        let mut x = vec![0.0f32; n * e];
        for (t, &tok) in input_ids.iter().enumerate() {
            dequant_gguf_row_f32(g, "token_embd.weight", tok as usize, e, &mut x[t * e..(t + 1) * e])?;
        }

        let mut xn = vec![0.0f32; n * e];
        let mut mid = vec![0.0f32; n * n_ff];
        let mut attn_out = vec![0.0f32; n * qd];

        for il in 0..self.cfg.n_layer {
            let an = dequant_gguf_f32(g, &format!("blk.{il}.attn_norm.weight"))?;
            for t in 0..n {
                rmsnorm_row(&x[t * e..(t + 1) * e], &an, self.cfg.rms_eps, &mut xn[t * e..(t + 1) * e]);
            }

            let wq = dequant_gguf_f32(g, &format!("blk.{il}.attn_q.weight"))?;
            let wk = dequant_gguf_f32(g, &format!("blk.{il}.attn_k.weight"))?;
            let wv = dequant_gguf_f32(g, &format!("blk.{il}.attn_v.weight"))?;
            let wo = dequant_gguf_f32(g, &format!("blk.{il}.attn_output.weight"))?;

            let mut q = matmul_t(&xn, &wq, n, qd, e);
            let mut k = matmul_t(&xn, &wk, n, kvd, e);
            let v = matmul_t(&xn, &wv, n, kvd, e);

            apply_norm_rope(&mut q, position_ids, nh, hd, self.cfg.rope_dims as usize, &self.inv_freq, self.attn_factor);
            apply_norm_rope(&mut k, position_ids, nkv, hd, self.cfg.rope_dims as usize, &self.inv_freq, self.attn_factor);

            for (t, &pos) in position_ids.iter().enumerate() {
                let qs = llama4_q_scale(pos, self.cfg.attn_temp_scale, self.cfg.rope_orig_ctx);
                if qs != 1.0 {
                    for val in &mut q[t * qd..(t + 1) * qd] {
                        *val *= qs;
                    }
                }
            }

            attn_out.fill(0.0);
            for seg in segments {
                for qt in seg.q_start..seg.q_end {
                    let qt_u = qt as usize;
                    for h in 0..nh {
                        let kvh = h / gqa;
                        let qv = &q[(qt_u * nh + h) * hd..(qt_u * nh + h + 1) * hd];
                        let k_ranges = [seg.k0_start..seg.k0_end, seg.k1_start..seg.k1_end];
                        let mut mx = f32::NEG_INFINITY;
                        for r in &k_ranges {
                            for kt in r.clone() {
                                let kv = &k[(kt as usize * nkv + kvh) * hd..(kt as usize * nkv + kvh + 1) * hd];
                                let dot: f32 = qv.iter().zip(kv).map(|(&a, &b)| a * b).sum();
                                mx = mx.max(dot * scale);
                            }
                        }
                        let mut denom = 0.0f32;
                        let out_h = &mut attn_out[(qt_u * nh + h) * hd..(qt_u * nh + h + 1) * hd];
                        for r in &k_ranges {
                            for kt in r.clone() {
                                let kv = &k[(kt as usize * nkv + kvh) * hd..(kt as usize * nkv + kvh + 1) * hd];
                                let vv = &v[(kt as usize * nkv + kvh) * hd..(kt as usize * nkv + kvh + 1) * hd];
                                let dot: f32 = qv.iter().zip(kv).map(|(&a, &b)| a * b).sum();
                                let w = (dot * scale - mx).exp();
                                denom += w;
                                for d in 0..hd {
                                    out_h[d] += w * vv[d];
                                }
                            }
                        }
                        if denom > 0.0 {
                            let inv_d = 1.0 / denom;
                            for d in 0..hd {
                                out_h[d] *= inv_d;
                            }
                        }
                    }
                }
            }

            let proj = matmul_t(&attn_out, &wo, n, e, qd);
            for i in 0..n * e {
                x[i] += proj[i];
            }

            let fn_w = dequant_gguf_f32(g, &format!("blk.{il}.ffn_norm.weight"))?;
            for t in 0..n {
                rmsnorm_row(&x[t * e..(t + 1) * e], &fn_w, self.cfg.rms_eps, &mut xn[t * e..(t + 1) * e]);
            }

            let wg = dequant_gguf_f32(g, &format!("blk.{il}.ffn_gate.weight"))?;
            let wu = dequant_gguf_f32(g, &format!("blk.{il}.ffn_up.weight"))?;
            let wd = dequant_gguf_f32(g, &format!("blk.{il}.ffn_down.weight"))?;
            let g_out = matmul_t(&xn, &wg, n, n_ff, e);
            let u_out = matmul_t(&xn, &wu, n, n_ff, e);
            for i in 0..n * n_ff {
                let gv = g_out[i];
                mid[i] = (gv / (1.0 + (-gv).exp())) * u_out[i];
            }
            let ffn_out = matmul_t(&mid, &wd, n, e, n_ff);
            for i in 0..n * e {
                x[i] += ffn_out[i];
            }
        }

        let out_norm = dequant_gguf_f32(g, "output_norm.weight")?;
        let out_name = if g.tensors.iter().any(|t| t.name == "output.weight") {
            "output.weight"
        } else {
            "token_embd.weight"
        };
        let mut results = Vec::with_capacity(readouts.len());
        let mut h_norm = vec![0.0f32; e];
        let mut w_row = vec![0.0f32; e];

        for (ri, &rpos) in readouts.iter().enumerate() {
            let rp = rpos as usize;
            rmsnorm_row(&x[rp * e..(rp + 1) * e], &out_norm, self.cfg.rms_eps, &mut h_norm);
            if let Some(cands) = candidate_ids {
                let mut scores = Vec::with_capacity(cands[ri].len());
                for &cid in cands[ri] {
                    dequant_gguf_row_f32(g, out_name, cid as usize, e, &mut w_row)?;
                    let dot: f32 = h_norm.iter().zip(&w_row).map(|(&a, &b)| a * b).sum();
                    scores.push(dot);
                }
                results.push(scores);
            } else {
                let w_out = dequant_gguf_f32(g, out_name)?;
                results.push(matmul_t(&h_norm, &w_out, 1, self.cfg.vocab_size as usize, e));
            }
        }
        Ok(results)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> NemotronDecisionConfig {
        NemotronDecisionConfig {
            n_layer: 2,
            n_embd: 64,
            n_ff: 128,
            n_head: 4,
            n_kv: 2,
            head_dim: 16,
            vocab_size: 32,
            ctx_len: 131_072,
            rms_eps: 1e-5,
            is_causal: false,
            rope_dims: 16,
            rope_base: 5_000_000.0,
            is_yarn: true,
            rope_scaling_factor: 16.0,
            rope_orig_ctx: 16_384,
            yarn_beta_fast: 32.0,
            yarn_beta_slow: 1.0,
            yarn_log_mul: 1.0,
            attn_temp_scale: 0.1,
            state_end_token_id: Some(101),
            readout_token_id: 100,
            labels: vec!["A".into(), "B".into(), "C".into()],
            temp_choice: 1.0,
            temp_score: 1.0,
            temp_noul: 1.0,
        }
    }

    #[test]
    fn yarn_and_llama4_scaling_match_reference() {
        let cfg = test_cfg();
        let (inv, af) = yarn_inv_freqs(&cfg);
        assert_eq!(inv.len(), 8);
        assert!((af - 1.0).abs() < 1e-6);
        assert!((inv[0] - 1.0).abs() < 1e-5);
        assert_eq!(llama4_q_scale(0, 0.1, 16_384), 1.0);
        assert_eq!(llama4_q_scale(16_383, 0.1, 16_384), 1.0);
        let expected = 1.0 + 0.1 * 2.0f32.ln();
        assert!((llama4_q_scale(16_384, 0.1, 16_384) - expected).abs() < 1e-6);
    }

    #[test]
    fn pack_decision_layouts_cover_all_modes() {
        let st = [10u32, 11, 101];
        let s0 = [20u32, 100];
        let s1 = [30u32, 31, 100];

        let (ids, pos, segs, ro) = pack_decision_batch(DecisionAttnLayoutKind::StateSeesOwnQuestion, &st, &[&s0, &s1]);
        assert_eq!(ids, vec![10, 11, 101, 20, 100, 10, 11, 101, 30, 31, 100]);
        assert_eq!(pos, vec![0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 5]);
        assert_eq!(ro, vec![4, 10]);
        assert_eq!(segs[0].k0_start, 0);
        assert_eq!(segs[0].k0_end, 5);
        assert_eq!(segs[1].k0_start, 5);
        assert_eq!(segs[1].k0_end, 11);

        let (ids2, pos2, segs2, ro2) = pack_decision_batch(DecisionAttnLayoutKind::StateSeesNoQuestions, &st, &[&s0, &s1]);
        assert_eq!(ids2, vec![10, 11, 101, 20, 100, 30, 31, 100]);
        assert_eq!(pos2, vec![0, 1, 2, 3, 4, 3, 4, 5]);
        assert_eq!(ro2, vec![4, 7]);
        assert_eq!(segs2[0].k0_end, 3);
        assert_eq!(segs2[2].k0_start, 0);
        assert_eq!(segs2[2].k0_end, 3);
        assert_eq!(segs2[2].k1_start, 5);
        assert_eq!(segs2[2].k1_end, 8);

        let (_, _, segs3, _) = pack_decision_batch(DecisionAttnLayoutKind::StateSeesAllQuestions, &st, &[&s0, &s1]);
        assert_eq!(segs3[0].k0_end, 8);
    }
}
