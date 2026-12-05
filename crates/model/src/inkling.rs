//! Inkling 2 Mini (`inkling2_loop`) config and CPU reference oracle.
//! Math ported 1:1 from `llama.cpp/src/models/inkling2.cpp`,
//! `inkling2-loop.cpp`, and `llama-graph.cpp` (SiTU, MoE routing,
//! relative-position bias + zero-sink attention).

use anyhow::{bail, Context, Result};
use gguf::Gguf;
use quant::{dequant_row, Canonical};

#[derive(Debug, Clone)]
pub struct InklingConfig {
    pub n_phys: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub n_passes: usize,
    pub gate_rank: usize,
    pub n_embd: usize,
    pub n_ff_exp: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_expert: usize,
    pub n_expert_used: usize,
    pub expert_weights_scale: f32,
    pub rms_eps: f32,
    pub qk_clip: f32,
    pub attn_res_block_size: usize,
    pub n_conv: usize,
    pub n_relative: usize,
    pub n_relative_extent: usize,
    pub relative_clip: f32,
    pub log_scale_floor: usize,
    pub log_scale_alpha: f32,
    pub vocab_padded: usize,
    pub vocab_unpadded: usize,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub final_logit_softcap: f32,
    pub n_swa: usize,
    pub is_swa: Vec<bool>,
}

impl InklingConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        let arch = m.get_str("general.architecture").context("missing general.architecture")?;
        if arch != "inkling2_loop" {
            bail!("expected general.architecture = inkling2_loop, got {arch}");
        }
        let u = |k: &str| m.get_u32(&format!("{arch}.{k}")).with_context(|| format!("missing {arch}.{k}"));
        let f = |k: &str| m.get_f32(&format!("{arch}.{k}")).with_context(|| format!("missing {arch}.{k}"));

        let n_phys = u("block_count")? as usize;
        let core_start = u("loop.start")? as usize;
        let core_end = u("loop.end")? as usize;
        let mut n_passes = u("loop.count")? as usize;
        if let Some(lp) = std::env::var("LUNATIC_LOOP_PASSES").ok().and_then(|s| s.parse::<usize>().ok()) {
            n_passes = lp.clamp(1, 6);
        }
        let gate_rank = u("loop.gate_rank")? as usize;
        let n_embd = u("embedding_length")? as usize;
        let n_ff_exp = m
            .get_u32(&format!("{arch}.expert_feed_forward_length"))
            .or_else(|| m.get_u32_array(&format!("{arch}.expert_feed_forward_length")).and_then(|v| v.first().copied()))
            .context("missing expert_feed_forward_length")? as usize;
        let n_head = m
            .get_u32(&format!("{arch}.attention.head_count"))
            .or_else(|| m.get_u32_array(&format!("{arch}.attention.head_count")).and_then(|v| v.first().copied()))
            .context("missing head_count")? as usize;
        let n_head_kv = m
            .get_u32(&format!("{arch}.attention.head_count_kv"))
            .or_else(|| m.get_u32_array(&format!("{arch}.attention.head_count_kv")).and_then(|v| v.first().copied()))
            .context("missing head_count_kv")? as usize;
        let head_dim = u("attention.key_length")? as usize;
        let n_expert = u("expert_count")? as usize;
        let n_expert_used = u("expert_used_count")? as usize;
        let expert_weights_scale = f("expert_weights_scale").unwrap_or(1.0);
        let rms_eps = f("attention.layer_norm_rms_epsilon")?;
        let qk_clip = f("attention.qk_clip")?;
        let attn_res_block_size = u("attn_res.block_size")? as usize;
        let n_conv = u("shortconv.l_cache")? as usize;
        let n_relative = u("attention.relative_length")? as usize;
        let n_relative_extent = u("attention.relative_extent")? as usize;
        let relative_clip = f("attention.relative_clip")?;
        let log_scale_floor = u("attention.log_scale_floor")? as usize;
        let log_scale_alpha = f("attention.log_scale_alpha")?;
        let vocab_padded = u("vocab_size")? as usize;
        let vocab_unpadded = u("vocab_size_unpadded")? as usize;
        let situ_beta = f("activation.situ_beta")?;
        let situ_linear_beta = f("activation.situ_linear_beta")?;
        let final_logit_softcap = f("final_logit_softcapping").unwrap_or(0.0);
        let n_swa = u("attention.sliding_window")? as usize;
        let is_swa = m
            .get_bool_array(&format!("{arch}.attention.sliding_window_pattern"))
            .context("missing sliding_window_pattern")?;
        if is_swa.len() != n_phys {
            bail!("sliding_window_pattern len {} != n_phys {n_phys}", is_swa.len());
        }

        Ok(Self {
            n_phys, core_start, core_end, n_passes, gate_rank,
            n_embd, n_ff_exp, n_head, n_head_kv, head_dim,
            n_expert, n_expert_used, expert_weights_scale,
            rms_eps, qk_clip, attn_res_block_size, n_conv,
            n_relative, n_relative_extent, relative_clip,
            log_scale_floor, log_scale_alpha, vocab_padded, vocab_unpadded,
            situ_beta, situ_linear_beta, final_logit_softcap, n_swa, is_swa,
        })
    }

    pub fn n_slots(&self) -> usize {
        self.n_phys + (self.n_passes - 1) * (self.core_end - self.core_start)
    }

    pub fn layer_phys(&self, slot: usize) -> usize {
        if slot < self.n_phys {
            slot
        } else {
            self.core_start + (slot - self.n_phys) % (self.core_end - self.core_start)
        }
    }

    /// Physical layer index + cache slot index for every logical layer visit in forward order.
    pub fn schedule(&self) -> Vec<(usize, usize, Option<usize>)> {
        // (slot, phys, Some(pass) when pass > 0 else None)
        let mut v = Vec::with_capacity(self.n_slots());
        for il in 0..self.core_start {
            v.push((il, il, None));
        }
        for pass in 0..self.n_passes {
            for ip in self.core_start..self.core_end {
                let slot = if pass == 0 {
                    ip
                } else {
                    self.n_phys + (pass - 1) * (self.core_end - self.core_start) + (ip - self.core_start)
                };
                v.push((slot, ip, if pass > 0 { Some(pass) } else { None }));
            }
        }
        for il in self.core_end..self.n_phys {
            v.push((il, il, None));
        }
        v
    }

    pub fn tau(&self, pos: usize) -> f32 {
        let ratio = ((pos + 1) as f32 / self.log_scale_floor as f32).max(1.0);
        1.0 + self.log_scale_alpha * ratio.ln()
    }
}

// ---- primitive math (tested independently) ----

pub fn rms_norm_unit(x: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let sc = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().map(|v| v * sc).collect()
}

pub fn rms_norm_w(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let sc = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(v, wv)| v * sc * wv).collect()
}

/// Per-head scale + L2 clip: `y = x * scale; y * (t / max(||y||_2, t))`.
pub fn l2_clip(x: &[f32], scale: Option<&[f32]>, threshold: f32) -> Vec<f32> {
    let mut y: Vec<f32> = match scale {
        Some(s) => x.iter().zip(s).map(|(a, b)| a * b).collect(),
        None => x.to_vec(),
    };
    let n = y.iter().map(|v| v * v).sum::<f32>().sqrt();
    let f = threshold / n.max(threshold);
    for v in &mut y {
        *v *= f;
    }
    y
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// SiTU activation: `beta * tanh(g/beta) * sigmoid(g) * lb * tanh(u/lb)`.
pub fn situ(gate: &[f32], up: &[f32], beta: f32, lin_beta: f32) -> Vec<f32> {
    gate.iter()
        .zip(up)
        .map(|(&g, &u)| {
            let act = beta * (g / beta).tanh() * sigmoid(g);
            let lin = if lin_beta > 0.0 { lin_beta * (u / lin_beta).tanh() } else { u };
            act * lin
        })
        .collect()
}

/// Depth attention mix over `[blocks.rev(), cur]` (all unit-RMS-normed) with
/// `n_q` queries `[n_q][n_embd]`. Returns `[n_q][n_embd]`.
pub fn depth_mix(blocks: &[Vec<f32>], cur: &[f32], queries: &[f32], n_q: usize, eps: f32) -> Vec<Vec<f32>> {
    let n = cur.len();
    // match llama.cpp `mix_stack`: [norm(blocks.last()), ..., norm(blocks[0]), norm(cur)]
    let mut states: Vec<Vec<f32>> = Vec::with_capacity(blocks.len() + 1);
    for b in blocks.iter().rev() {
        states.push(rms_norm_unit(b, eps));
    }
    states.push(rms_norm_unit(cur, eps));

    let inv_sqrt = 1.0 / (n as f32).sqrt();
    let mut outs = Vec::with_capacity(n_q);
    for q in 0..n_q {
        let qv = &queries[q * n..(q + 1) * n];
        let mut scores: Vec<f32> = states
            .iter()
            .map(|st| st.iter().zip(qv).map(|(a, b)| a * b).sum::<f32>() * inv_sqrt)
            .collect();
        let mx = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for s in &mut scores {
            *s = (*s - mx).exp();
            sum += *s;
        }
        let mut out = vec![0.0f32; n];
        for (p, st) in scores.iter().zip(&states) {
            let w = *p / sum;
            for (o, &sv) in out.iter_mut().zip(st) {
                *o += w * sv;
            }
        }
        outs.push(out);
    }
    outs
}

/// Causal short conv (K=4) with residual + optional per-head dynamic taps.
/// `state` holds `[ch][3]` (oldest..newest: t-3, t-2, t-1). Updates `state` in place.
pub fn short_conv(
    cur: &[f32],
    weight: &[f32], // [ch][4]
    dyn_taps: Option<(&[f32], usize)>, // ([n_heads * 4], n_heads)
    state: &mut [f32], // [ch * 3]
) -> Vec<f32> {
    let ch = cur.len();
    let scale = 1.0 / (((if dyn_taps.is_some() { 2 } else { 1 }) * 4 + 1) as f32).sqrt();
    let mut out = vec![0.0f32; ch];
    for c in 0..ch {
        let s = &mut state[c * 3..c * 3 + 3];
        let w = &weight[c * 4..c * 4 + 4];
        let x0 = s[0];
        let x1 = s[1];
        let x2 = s[2];
        let x3 = cur[c];
        let mut y = x0 * w[0] + x1 * w[1] + x2 * w[2] + x3 * w[3];
        if let Some((dyn_w, n_heads)) = dyn_taps {
            let h = c / (ch / n_heads);
            let d = &dyn_w[h * 4..h * 4 + 4];
            y += x3 * d[0] + x2 * d[1] + x1 * d[2] + x0 * d[3];
        }
        out[c] = (x3 + y) * scale;
        s[0] = x1;
        s[1] = x2;
        s[2] = x3;
    }
    out
}

/// Top-k MoE router (sigmoid + selection bias, unbiased weights normalized with eps=1e-20 and scaled).
pub fn moe_route(
    logits: &[f32],
    exp_bias: Option<&[f32]>,
    k: usize,
    scale: f32,
) -> (Vec<usize>, Vec<f32>) {
    let probs: Vec<f32> = logits.iter().map(|&x| sigmoid(x)).collect();
    let mut scored: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, p + exp_bias.map(|b| b[i]).unwrap_or(0.0)))
        .collect();
    scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let ids: Vec<usize> = scored.iter().take(k).map(|(i, _)| *i).collect();
    let mut w: Vec<f32> = ids.iter().map(|&i| probs[i]).collect();
    let sum = w.iter().sum::<f32>() + 1e-20f32;
    for v in &mut w {
        *v = (*v / sum) * scale;
    }
    (ids, w)
}

// ---- on-the-fly GGUF helpers (zero full-model f32 copy) ----

fn tensor_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?)
        .with_context(|| format!("unmapped type for {name}"))?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn matvec_gguf(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let k = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    debug_assert_eq!(x.len(), k);
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let row_bytes = (k / be) * bb;
    let raw = g.tensor_bytes(name)?;
    let mut row_buf = vec![0.0f32; k];
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], &mut row_buf);
        out[r] = row_buf.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    Ok(out)
}

fn matvec_expert_gguf(g: &Gguf, name: &str, expert: usize, x: &[f32]) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let k = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    debug_assert_eq!(x.len(), k);
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let row_bytes = (k / be) * bb;
    let exp_bytes = rows * row_bytes;
    let raw = &g.tensor_bytes(name)?[expert * exp_bytes..(expert + 1) * exp_bytes];
    let mut row_buf = vec![0.0f32; k];
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        dequant_row(canon, &raw[r * row_bytes..(r + 1) * row_bytes], &mut row_buf);
        out[r] = row_buf.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    Ok(out)
}

fn embed_row_gguf(g: &Gguf, tok: u32) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("missing token_embd")?;
    let k = t.dims[0] as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let row_bytes = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let raw = g.tensor_bytes("token_embd.weight")?;
    let mut out = vec![0.0f32; k];
    dequant_row(canon, &raw[tok as usize * row_bytes..(tok as usize + 1) * row_bytes], &mut out);
    Ok(out)
}

// ---- stateful CPU reference ----

#[derive(Clone)]
pub struct InklingSlotState {
    pub k_cache: Vec<Vec<f32>>, // [pos][n_head_kv * head_dim]
    pub v_cache: Vec<Vec<f32>>,
    pub k_conv: Vec<f32>,    // [n_head_kv * head_dim * 3]
    pub v_conv: Vec<f32>,    // [n_head_kv * head_dim * 3]
    pub attn_conv: Vec<f32>, // [n_embd * 3]
    pub ffn_conv: Vec<f32>,  // [n_embd * 3]
}

pub struct InklingCpuState {
    pub slots: Vec<InklingSlotState>,
}

impl InklingCpuState {
    pub fn new(cfg: &InklingConfig) -> Self {
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        let slot = InklingSlotState {
            k_cache: Vec::new(),
            v_cache: Vec::new(),
            k_conv: vec![0.0; kv_dim * (cfg.n_conv - 1)],
            v_conv: vec![0.0; kv_dim * (cfg.n_conv - 1)],
            attn_conv: vec![0.0; cfg.n_embd * (cfg.n_conv - 1)],
            ffn_conv: vec![0.0; cfg.n_embd * (cfg.n_conv - 1)],
        };
        Self { slots: vec![slot; cfg.n_slots()] }
    }
}

fn loop_control_cpu(
    g: &Gguf,
    ip: usize,
    ctrl: &str,
    cur: &[f32],
    msg: &[f32],
    eps: f32,
) -> Result<Vec<f32>> {
    let mut gate_in = rms_norm_unit(cur, eps);
    gate_in.extend_from_slice(&rms_norm_unit(msg, eps));
    let h = matvec_gguf(g, &format!("blk.{ip}.loop_{ctrl}_ctrl_down.weight"), &gate_in)?;
    let gain: Vec<f32> = matvec_gguf(g, &format!("blk.{ip}.loop_{ctrl}_ctrl_gain.weight"), &h)?
        .into_iter()
        .map(f32::tanh)
        .collect();
    let forget: Vec<f32> = matvec_gguf(g, &format!("blk.{ip}.loop_{ctrl}_ctrl_forget.weight"), &h)?
        .into_iter()
        .map(f32::tanh)
        .collect();
    Ok((0..cur.len())
        .map(|i| (cur[i] - forget[i] * cur[i]) + gain[i] * msg[i])
        .collect())
}

#[allow(clippy::too_many_arguments)]
fn forward_layer_cpu(
    g: &Gguf,
    cfg: &InklingConfig,
    state: &mut InklingSlotState,
    ip: usize,
    cur: Vec<f32>,
    blocks: &mut Vec<Vec<f32>>,
    messages: Option<&[Vec<f32>]>,
    pos: usize,
) -> Result<Vec<f32>> {
    let e = cfg.n_embd;
    let nh = cfg.n_head;
    let nkv = cfg.n_head_kv;
    let hd = cfg.head_dim;
    let is_swa = cfg.is_swa[ip];
    let eps = cfg.rms_eps;
    let inp_sa = cur.clone();

    // 1. attention inputs: depth mix + optional loop control + RMSNorm
    let mut inputs: [Vec<f32>; 3] = if ip > 0 {
        let rq = tensor_f32(g, &format!("blk.{ip}.attn_res_query.weight"))?;
        let n_q = if is_swa { 1 } else { 3 };
        let mixed = depth_mix(blocks, &cur, &rq, n_q, 1e-6);
        if is_swa {
            [mixed[0].clone(), mixed[0].clone(), mixed[0].clone()]
        } else {
            [mixed[0].clone(), mixed[1].clone(), mixed[2].clone()]
        }
    } else {
        [cur.clone(), cur.clone(), cur]
    };

    if let Some(msgs) = messages {
        let names = ["q", "k", "v"];
        for j in 0..3 {
            inputs[j] = loop_control_cpu(g, ip, names[j], &inputs[j], &msgs[j], 1e-6)?;
        }
    }

    if is_swa && messages.is_some() {
        let w = tensor_f32(g, &format!("blk.{ip}.attn_norm.weight"))?;
        for inp in &mut inputs {
            *inp = rms_norm_w(inp, &w, eps);
        }
    } else if is_swa {
        let w = tensor_f32(g, &format!("blk.{ip}.attn_norm.weight"))?;
        inputs[0] = rms_norm_w(&inputs[0], &w, eps);
        inputs[1] = inputs[0].clone();
        inputs[2] = inputs[0].clone();
    } else {
        let wq = tensor_f32(g, &format!("blk.{ip}.attn_q_inp_norm.weight"))?;
        let wk = tensor_f32(g, &format!("blk.{ip}.attn_k_inp_norm.weight"))?;
        let wv = tensor_f32(g, &format!("blk.{ip}.attn_v_inp_norm.weight"))?;
        inputs[0] = rms_norm_w(&inputs[0], &wq, eps);
        inputs[1] = rms_norm_w(&inputs[1], &wk, eps);
        inputs[2] = rms_norm_w(&inputs[2], &wv, eps);
    }

    // 2. Q, K, V, R projections + K/V short conv + clip/norm + tau
    let q_raw = matvec_gguf(g, &format!("blk.{ip}.attn_q.weight"), &inputs[0])?;
    let k_raw = matvec_gguf(g, &format!("blk.{ip}.attn_k.weight"), &inputs[1])?;
    let v_raw = matvec_gguf(g, &format!("blk.{ip}.attn_v.weight"), &inputs[2])?;
    let r_raw = matvec_gguf(g, &format!("blk.{ip}.attn_rel.weight"), &inputs[0])?;

    let k_cw = tensor_f32(g, &format!("blk.{ip}.attn_k_conv.weight"))?;
    let v_cw = tensor_f32(g, &format!("blk.{ip}.attn_v_conv.weight"))?;
    let k_dyn = if !is_swa { Some(matvec_gguf(g, &format!("blk.{ip}.attn_k_conv_proj.weight"), &inputs[1])?) } else { None };
    let v_dyn = if !is_swa { Some(matvec_gguf(g, &format!("blk.{ip}.attn_v_conv_proj.weight"), &inputs[2])?) } else { None };
    let k_conv = short_conv(&k_raw, &k_cw, k_dyn.as_deref().map(|d| (d, nkv)), &mut state.k_conv);
    let v_conv = short_conv(&v_raw, &v_cw, v_dyn.as_deref().map(|d| (d, nkv)), &mut state.v_conv);

    let q_clip_w = tensor_f32(g, &format!("blk.{ip}.attn_q_clip.weight"))?;
    let r_clip_w = tensor_f32(g, &format!("blk.{ip}.attn_rel_clip.weight"))?;
    let tau = if !is_swa { cfg.tau(pos) } else { 1.0 };

    let mut q_heads = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let mut qh = l2_clip(&q_raw[h * hd..(h + 1) * hd], Some(&q_clip_w[h * hd..(h + 1) * hd]), cfg.qk_clip);
        if tau != 1.0 { for v in &mut qh { *v *= tau; } }
        q_heads[h * hd..(h + 1) * hd].copy_from_slice(&qh);
    }
    let mut k_heads = vec![0.0f32; nkv * hd];
    let mut v_heads = vec![0.0f32; nkv * hd];
    for h in 0..nkv {
        let kh = l2_clip(&k_conv[h * hd..(h + 1) * hd], None, cfg.qk_clip);
        let vh = rms_norm_unit(&v_conv[h * hd..(h + 1) * hd], eps);
        k_heads[h * hd..(h + 1) * hd].copy_from_slice(&kh);
        v_heads[h * hd..(h + 1) * hd].copy_from_slice(&vh);
    }
    let n_rel = cfg.n_relative;
    let mut r_heads = vec![0.0f32; nh * n_rel];
    for h in 0..nh {
        let mut rh = l2_clip(&r_raw[h * n_rel..(h + 1) * n_rel], Some(&r_clip_w[h * n_rel..(h + 1) * n_rel]), cfg.relative_clip);
        if tau != 1.0 { for v in &mut rh { *v *= tau; } }
        r_heads[h * n_rel..(h + 1) * n_rel].copy_from_slice(&rh);
    }

    // 3. KV append (mirror f16 rounding to match GPU KV cache) + relative-bias zero-sink attention
    let k_f16: Vec<f32> = k_heads.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();
    let v_f16: Vec<f32> = v_heads.iter().map(|&x| half::f16::from_f32(x).to_f32()).collect();
    state.k_cache.push(k_f16);
    state.v_cache.push(v_f16);

    let sinks = matvec_gguf(g, &format!("blk.{ip}.attn_sink_proj.weight"), &inputs[0])?;
    let rel_bias = tensor_f32(g, &format!("blk.{ip}.attn_rel_bias.weight"))?;
    let extent = if is_swa { cfg.n_swa } else { cfg.n_relative_extent };
    let start_pos = if is_swa { (pos + 1).saturating_sub(cfg.n_swa) } else { 0 };
    let kq_scale = 1.0 / (hd as f32).sqrt();
    let gqa = nh / nkv;

    let mut attn_out = vec![0.0f32; nh * hd];
    for h in 0..nh {
        let kvh = h / gqa;
        let qh = &q_heads[h * hd..(h + 1) * hd];
        let rh = &r_heads[h * n_rel..(h + 1) * n_rel];
        let mut logits = Vec::with_capacity(pos + 1 - start_pos);
        let mut mx = 0.0f32; // zero sink logit!
        for kp in start_pos..=pos {
            let kh = &state.k_cache[kp][kvh * hd..(kvh + 1) * hd];
            let qk: f32 = qh.iter().zip(kh).map(|(a, b)| a * b).sum::<f32>() * kq_scale;
            let dist = pos - kp;
            let rb: f32 = if dist < extent {
                let row = &rel_bias[dist * n_rel..(dist + 1) * n_rel];
                row.iter().zip(rh).map(|(a, b)| a * b).sum()
            } else {
                0.0
            };
            let s = qk + rb - sinks[h];
            mx = mx.max(s);
            logits.push(s);
        }
        let mut denom = (0.0f32 - mx).exp(); // zero sink contribution
        for s in &mut logits {
            *s = (*s - mx).exp();
            denom += *s;
        }
        let oh = &mut attn_out[h * hd..(h + 1) * hd];
        for (idx, &w) in logits.iter().enumerate() {
            let p = w / denom;
            let vh = &state.v_cache[start_pos + idx][kvh * hd..(kvh + 1) * hd];
            for (o, &vv) in oh.iter_mut().zip(vh) {
                *o += p * vv;
            }
        }
    }

    // 4. output gate + wo + attn_post_conv + block-residual stream
    let gate = matvec_gguf(g, &format!("blk.{ip}.attn_gate.weight"), &inputs[0])?;
    for (o, &gv) in attn_out.iter_mut().zip(&gate) {
        *o *= sigmoid(gv);
    }
    let wo_out = matvec_gguf(g, &format!("blk.{ip}.attn_output.weight"), &attn_out)?;
    let post_cw = tensor_f32(g, &format!("blk.{ip}.attn_post_conv.weight"))?;
    let mut cur = short_conv(&wo_out, &post_cw, None, &mut state.attn_conv);
    if ip % cfg.attn_res_block_size == 0 {
        blocks.push(inp_sa);
    } else {
        for (c, &a) in cur.iter_mut().zip(&inp_sa) {
            *c += a;
        }
    }

    // 5. MoE FFN
    let ffn_inp = cur.clone();
    let ffn_rq = tensor_f32(g, &format!("blk.{ip}.ffn_res_query.weight"))?;
    let mut cur = depth_mix(blocks, &cur, &ffn_rq, 1, 1e-6).pop().unwrap();
    if let Some(msgs) = messages {
        cur = loop_control_cpu(g, ip, "ffn", &cur, &msgs[3], 1e-6)?;
    }
    let ffn_nw = tensor_f32(g, &format!("blk.{ip}.ffn_norm.weight"))?;
    let ffn_x = rms_norm_w(&cur, &ffn_nw, eps);

    let router_logits = matvec_gguf(g, &format!("blk.{ip}.ffn_gate_inp.weight"), &ffn_x)?;
    let exp_b = tensor_f32(g, &format!("blk.{ip}.exp_probs_b.bias")).ok();
    let (ids, weights) = moe_route(&router_logits, exp_b.as_deref(), cfg.n_expert_used, cfg.expert_weights_scale);

    let gu_scales = tensor_f32(g, &format!("blk.{ip}.ffn_gate_up_exps.scale")).ok();
    let dn_scales = tensor_f32(g, &format!("blk.{ip}.ffn_down_exps.scale")).ok();

    let mut moe_out = vec![0.0f32; e];
    for (&eid, &rw) in ids.iter().zip(&weights) {
        let mut gu = matvec_expert_gguf(g, &format!("blk.{ip}.ffn_gate_up_exps.weight"), eid, &ffn_x)?;
        if let Some(ref sc) = gu_scales {
            let s = sc[eid];
            for v in &mut gu { *v *= s; }
        }
        let n_ff = cfg.n_ff_exp;
        let mid = situ(&gu[..n_ff], &gu[n_ff..2 * n_ff], cfg.situ_beta, cfg.situ_linear_beta);
        let mut dn = matvec_expert_gguf(g, &format!("blk.{ip}.ffn_down_exps.weight"), eid, &mid)?;
        if let Some(ref sc) = dn_scales {
            let s = sc[eid];
            for v in &mut dn { *v *= s; }
        }
        for (o, &v) in moe_out.iter_mut().zip(&dn) {
            *o += rw * v;
        }
    }

    let ffn_cw = tensor_f32(g, &format!("blk.{ip}.ffn_post_conv.weight"))?;
    let mut cur = short_conv(&moe_out, &ffn_cw, None, &mut state.ffn_conv);
    for (c, &a) in cur.iter_mut().zip(&ffn_inp) {
        *c += a;
    }
    Ok(cur)
}

/// Full single-token CPU reference forward pass for `inkling2_loop`.
/// Returns `logits[0..vocab_unpadded]`.
pub fn forward_token_cpu(
    g: &Gguf,
    cfg: &InklingConfig,
    state: &mut InklingCpuState,
    tok: u32,
    pos: usize,
) -> Result<Vec<f32>> {
    Ok(forward_token_cpu_with_taps(g, cfg, state, tok, pos)?.1)
}

/// Same as `forward_token_cpu`, also capturing the 4 DSpark target feature taps at
/// logical layer visits `[5, 23, 41, 48]` (`48` = `cur` immediately before `build_output`,
/// matching `llama.cpp/src/models/inkling2-loop.cpp` + `inkling2.cpp:445`).
pub fn forward_token_cpu_with_taps(
    g: &Gguf,
    cfg: &InklingConfig,
    state: &mut InklingCpuState,
    tok: u32,
    pos: usize,
) -> Result<([Vec<f32>; 4], Vec<f32>)> {
    const TAP_VISITS: [usize; 4] = [5, 23, 41, 48];
    let mut taps: [Vec<f32>; 4] = Default::default();
    let mut record_tap = |visit: usize, cur: &[f32]| {
        if let Some(ti) = TAP_VISITS.iter().position(|&v| v == visit) {
            taps[ti] = cur.to_vec();
        }
    };

    let raw_emb = embed_row_gguf(g, tok)?;
    let emb_nw = tensor_f32(g, "token_embd_norm.weight")?;
    let mut cur = rms_norm_w(&raw_emb, &emb_nw, cfg.rms_eps);
    let mut blocks: Vec<Vec<f32>> = Vec::new();
    let mut visit = 0usize;

    for il in 0..cfg.core_start {
        record_tap(visit, &cur);
        visit += 1;
        cur = forward_layer_cpu(g, cfg, &mut state.slots[il], il, cur, &mut blocks, None, pos)?;
    }

    let prelude = cur.clone();
    let prelude_blocks = blocks.clone();
    for pass in 0..cfg.n_passes {
        let mut bank: Vec<Vec<f32>> = Vec::new();
        let mut bank_out: Vec<f32> = Vec::new();
        if pass > 0 {
            bank = blocks[prelude_blocks.len() + 1..].to_vec();
            bank_out = cur;
            cur = prelude.clone();
            blocks = prelude_blocks.clone();
        }
        for ip in cfg.core_start..cfg.core_end {
            let slot = if pass == 0 {
                ip
            } else {
                cfg.n_phys + (pass - 1) * (cfg.core_end - cfg.core_start) + (ip - cfg.core_start)
            };
            record_tap(visit, &cur);
            visit += 1;
            let msgs = if pass > 0 {
                let mq = tensor_f32(g, &format!("blk.{ip}.loop_msg_query.weight"))?;
                Some(depth_mix(&bank, &bank_out, &mq, 4, 1e-6))
            } else {
                None
            };
            cur = forward_layer_cpu(g, cfg, &mut state.slots[slot], ip, cur, &mut blocks, msgs.as_deref(), pos)?;
        }
    }

    for il in cfg.core_end..cfg.n_phys {
        record_tap(visit, &cur);
        visit += 1;
        cur = forward_layer_cpu(g, cfg, &mut state.slots[il], il, cur, &mut blocks, None, pos)?;
    }
    record_tap(visit, &cur); // visit == 48 (pre-output cur)

    let out_rq = tensor_f32(g, "output_res_query.weight")?;
    let cur = depth_mix(&blocks, &cur, &out_rq, 1, 1e-6).pop().unwrap();
    let out_nw = tensor_f32(g, "output_norm.weight")?;
    let cur = rms_norm_w(&cur, &out_nw, cfg.rms_eps);
    let mut logits = matvec_gguf(g, "output.weight", &cur)?;
    logits.truncate(cfg.vocab_unpadded);
    if cfg.final_logit_softcap > 0.0 {
        let cap = cfg.final_logit_softcap;
        for v in &mut logits {
            *v = cap * (*v / cap).tanh();
        }
    }
    Ok((taps, logits))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primitives_behave_as_specified() {
        // l2_clip: vector below threshold unchanged (after scale); above threshold clamped to norm == threshold
        let c1 = l2_clip(&[3.0, 4.0], None, 10.0);
        assert!((c1[0] - 3.0).abs() < 1e-6 && (c1[1] - 4.0).abs() < 1e-6);
        let c2 = l2_clip(&[3.0, 4.0], Some(&[2.0, 2.0]), 5.0); // scaled = [6,8], norm=10 -> clamped to [3,4]
        assert!((c2[0] - 3.0).abs() < 1e-5 && (c2[1] - 4.0).abs() < 1e-5);

        // situ at 0 is 0; positive inputs positive
        let s = situ(&[0.0, 2.0], &[1.0, 3.0], 4.0, 25.0);
        assert_eq!(s[0], 0.0);
        assert!(s[1] > 0.0);

        // short_conv shifts state [t-3, t-2, t-1] and applies residual + scale
        let mut st = vec![0.0f32; 3];
        let w = [0.0, 0.0, 0.0, 1.0]; // only current lag weight = 1
        let y0 = short_conv(&[2.0], &w, None, &mut st);
        assert!((y0[0] - 4.0 / 5.0f32.sqrt()).abs() < 1e-6);
        assert_eq!(st, vec![0.0, 0.0, 2.0]);

        // moe_route selects by biased score but weights by unbiased probs
        let (ids, w) = moe_route(&[0.0, 1.0, -1.0], Some(&[10.0, 0.0, 0.0]), 2, 8.0);
        assert_eq!(ids, vec![0, 1]);
        assert!((w.iter().sum::<f32>() - 8.0).abs() < 1e-5);
        assert!(w[1] > w[0]); // expert 1 had higher unbiased prob
    }
}
