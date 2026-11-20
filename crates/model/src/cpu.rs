//! CPU forward reference — the parity oracle for every GPU kernel.
//! Math ported 1:1 from llama.cpp: qwen35.cpp (block graph),
//! delta-net-base.cpp (deltarule, conv state), ggml-cpu ops
//! (rms_norm, l2_norm, softplus, silu). Decode only: one token per step.
use crate::Config;
use anyhow::{Context, Result};
use gguf::Gguf;
use quant::{dequant_row, Canonical};

/// Dequantize one GGUF tensor to f32, on-disk bytes in, row-major [rows][k].
pub fn dequant_full(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g
        .tensors
        .iter()
        .find(|t| t.name == name)
        .with_context(|| format!("tensor {name} not in gguf"))?;
    let (ne0, rows) = match t.dims.len() {
        1 => (t.dims[0], 1),
        _ => (t.dims[0], t.dims[1]),
    };
    let bytes = g.tensor_bytes(name)?;
    let canon = Canonical::from_ggml(t.ty.context("tensor has no known ggml type")?)
        .with_context(|| format!("no canonical format for {name}"))?;
    let mut out = vec![0f32; (ne0 * rows) as usize];
    dequant_row(canon, bytes, &mut out);
    Ok(out)
}

pub fn rms_norm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let sum: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (sum / n as f32 + eps).sqrt();
    x.iter().zip(w).map(|(v, wv)| v * scale * wv).collect()
}

pub fn l2_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let sum: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / sum.sqrt().max(eps);
    x.iter().map(|v| v * scale).collect()
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
pub fn softplus(x: f32) -> f32 {
    // ggml_compute_softplus_f32
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// y[rows] = W @ x, W row-major [rows][k].
pub fn matvec(w: &[f32], k: usize, x: &[f32]) -> Vec<f32> {
    w.chunks_exact(k).map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum()).collect()
}

/// One GDN (gated delta net) block's recurrent state.
#[derive(Clone)]
pub struct GdnState {
    /// (d_conv - 1) rows x conv_dim, oldest first — ggml's sliding window.
    pub conv: Vec<f32>,
    /// n_v_heads x [d_state x d_state], ggml's TRANSPOSED layout:
    /// s[j*S + i] = S[i][j]. Kept bit-identical for GPU parity.
    pub ssm: Vec<f32>,
}

impl GdnState {
    pub fn zeros(cfg: &Config) -> Self {
        GdnState {
            conv: vec![0.0; ((cfg.conv_kernel - 1) * cfg.conv_dim()) as usize],
            ssm: vec![0.0; (cfg.dt_rank * cfg.d_state * cfg.d_state) as usize],
        }
    }
}

/// The gated delta net update, ported line-by-line from
/// ggml_compute_forward_gated_delta_net_one_chunk (scalar-g path, one token).
/// `state` is one v-head's [S x S] transposed buffer; returns the attention
/// output for that head and updates the state in place.
pub fn deltarule(
    q: &[f32],   // [S], this v-head's q slice (k-head iv % n_k_heads)
    k: &[f32],   // [S]
    v: &[f32],   // [S]
    g: f32,      // scalar decay for this v-head
    beta: f32,   // scalar
    state: &mut [f32], // [S x S], transposed
) -> Vec<f32> {
    let s = q.len();
    let scale = 1.0 / (s as f32).sqrt();
    // state *= exp(g)
    let decay = g.exp();
    for t in state.iter_mut() {
        *t *= decay;
    }
    // delta[j] = (v[j] - dot(state row j, k)) * beta
    let mut delta = vec![0f32; s];
    for j in 0..s {
        let row = &state[j * s..j * s + s];
        let d = (v[j] - row.iter().zip(k).map(|(a, b)| a * b).sum::<f32>()) * beta;
        delta[j] = d;
    }
    // state row j += k * delta[j]
    for j in 0..s {
        let d = delta[j];
        let row = &mut state[j * s..j * s + s];
        for (t, kv) in row.iter_mut().zip(k) {
            *t += kv * d;
        }
    }
    // out[j] = dot(state row j, q) * scale
    (0..s)
        .map(|j| {
            let row = &state[j * s..j * s + s];
            row.iter().zip(q).map(|(a, b)| a * b).sum::<f32>() * scale
        })
        .collect()
}

/// Dequantized weights of one GDN block, looked up by short suffix.
pub struct GdnWeights {
    pub attn_norm: Vec<f32>,
    pub qkv: Vec<f32>,    // [conv_dim][n_embd]
    pub gate: Vec<f32>,   // [d_inner][n_embd]
    pub conv1d: Vec<f32>, // [conv_kernel][conv_dim]
    pub dt_bias: Vec<f32>,
    pub a: Vec<f32>,      // [dt_rank]
    pub alpha: Vec<f32>,  // [dt_rank][n_embd]
    pub beta: Vec<f32>,   // [dt_rank][n_embd]
    pub ssm_norm: Vec<f32>,
    pub ssm_out: Vec<f32>, // [n_embd][d_inner]
    // NOTE: gguf stores ssm_conv1d as [conv_dim rows][conv_kernel] (ne1 =
    // channels), so the loaded buffer is channel-major: tap k of channel c
    // sits at conv1d[c*conv_kernel + k].
}

impl GdnWeights {
    pub fn load(g: &Gguf, cfg: &Config, il: u32) -> Result<Self> {
        let _ = cfg;
        Ok(GdnWeights {
            attn_norm: dequant_full(g, &format!("blk.{il}.attn_norm.weight"))?,
            qkv: dequant_full(g, &format!("blk.{il}.attn_qkv.weight"))?,
            gate: dequant_full(g, &format!("blk.{il}.attn_gate.weight"))?,
            conv1d: dequant_full(g, &format!("blk.{il}.ssm_conv1d.weight"))?,
            dt_bias: dequant_full(g, &format!("blk.{il}.ssm_dt.bias"))?,
            a: dequant_full(g, &format!("blk.{il}.ssm_a"))?,
            alpha: dequant_full(g, &format!("blk.{il}.ssm_alpha.weight"))?,
            beta: dequant_full(g, &format!("blk.{il}.ssm_beta.weight"))?,
            ssm_norm: dequant_full(g, &format!("blk.{il}.ssm_norm.weight"))?,
            ssm_out: dequant_full(g, &format!("blk.{il}.ssm_out.weight"))?,
        })
    }
}

/// Forward one token through a GDN block. Returns the block output
/// (pre-residual). Mutates `st` (conv + ssm state).
#[allow(clippy::too_many_arguments)]
pub fn gdn_forward(cfg: &Config, w: &GdnWeights, st: &mut GdnState, x: &[f32]) -> Result<Vec<f32>> {
    let e = cfg.n_embd as usize;
    let kd = cfg.key_dim() as usize;   // 2048
    let vd = cfg.value_dim() as usize; // 6144
    let dc = cfg.conv_kernel as usize;
    let cd = cfg.conv_dim() as usize;   // 10240
    let sk = cfg.d_state as usize;     // 128
    let hk = cfg.n_group as usize;     // 16
    let hv = cfg.dt_rank as usize;     // 48

    let xn = rms_norm(x, &w.attn_norm, cfg.rms_eps);

    let qkv = matvec(&w.qkv, e, &xn); // [cd]
    let z = matvec(&w.gate, e, &xn);  // [vd]

    // beta/alpha/gate, each [hv]
    let beta_raw = matvec(&w.beta, e, &xn);
    let alpha_raw = matvec(&w.alpha, e, &xn);
    let beta_v: Vec<f32> = beta_raw.iter().map(|v| sigmoid(*v)).collect();
    let g: Vec<f32> = (0..hv)
        .map(|h| softplus(alpha_raw[h] + w.dt_bias[h]) * w.a[h])
        .collect();

    // conv: slide the window with the new token, then depthwise conv over dc
    if st.conv.len() != (dc * (dc / cd)).max(cd * (dc - 1)) {
        // (d_conv-1) * conv_dim
    }
    let window_len = dc; // full conv window = state rows + new token
    let mut conv_input = vec![0f32; cd * window_len];
    conv_input[..cd * (window_len - 1)].copy_from_slice(&st.conv);
    for c in 0..cd {
        conv_input[cd * (window_len - 1) + c] = qkv[c];
    }
    // new state = last (window_len-1) rows
    st.conv.copy_from_slice(&conv_input[cd..cd * window_len]);

    let mut conv_out = vec![0f32; cd];
    for c in 0..cd {
        let mut acc = 0f32;
        for k in 0..window_len {
            acc += w.conv1d[c * dc + k] * conv_input[k * cd + c];
        }
        conv_out[c] = silu(acc);
    }

    // q/k: per-k-head L2 norm; v as-is
    let mut q_n = vec![0f32; kd];
    let mut k_n = vec![0f32; kd];
    for h in 0..hk {
        let qs = &conv_out[h * sk..h * sk + sk];
        let ks = &conv_out[kd + h * sk..kd + h * sk + sk];
        q_n[h * sk..h * sk + sk].copy_from_slice(&l2_norm(qs, cfg.rms_eps));
        k_n[h * sk..h * sk + sk].copy_from_slice(&l2_norm(ks, cfg.rms_eps));
    }
    let v = &conv_out[2 * kd..2 * kd + vd];

    // deltarule per v-head; q/k head = v-head % n_k_heads (ggml: iv1 % neq1)
    let mut attn = vec![0f32; vd];
    for h in 0..hv {
        let qh = &q_n[(h % hk) * sk..(h % hk) * sk + sk];
        let kh = &k_n[(h % hk) * sk..(h % hk) * sk + sk];
        let vh = &v[h * sk..h * sk + sk];
        let state = &mut st.ssm[h * sk * sk..(h + 1) * sk * sk];
        let out = deltarule(qh, kh, vh, g[h], beta_v[h], state);
        attn[h * sk..h * sk + sk].copy_from_slice(&out);
    }

    // gated norm: per-v-head rms_norm(attn_h, ssm_norm) * silu(z_h)
    let mut gated = vec![0f32; vd];
    for h in 0..hv {
        let oh = rms_norm(&attn[h * sk..h * sk + sk], &w.ssm_norm, cfg.rms_eps);
        let zh = &z[h * sk..h * sk + sk];
        for i in 0..sk {
            gated[h * sk + i] = oh[i] * silu(zh[i]);
        }
    }

    Ok(matvec(&w.ssm_out, vd, &gated))
}
