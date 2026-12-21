//! Meta Muse Glimmer 1.0 / 1.5 (`muse-glimmer`) model config and CPU F32 reference oracle.
//!
//! Architecture (`llama.cpp/src/models/muse-glimmer.cpp`):
//! - 52 dense Transformer layers (`n_embd = 6656`, `n_ff = 19968`, SwiGLU)
//! - Unweighted RMSNorm on token embeddings (`eps = rms_eps`)
//! - GQA-16 attention (`32Q / 2KV × head_dim 128`), per-head Q/K RMSNorm (`qk_scale_factor` folded into `attn_q_norm`)
//! - Hybrid SWA-2048 (39 local layers with normal interleaved RoPE, `theta = 500000`) + Full-Attention NoPE (13 global layers)
//! - Gated attention output: `attn_out = sdpa * sigmoid(attn_gate @ attn_inp)` before `attn_output`
//! - Pre-norm (`rms_eps = 1e-5`) and post-norm (`post_norm_eps = 1e-8`) on both attention and FFN residual branches
//! - Final `output_norm` -> `output.weight` -> `* logit_scale` -> `softcap * tanh(x / softcap)` (`softcap = 20.0`).

use anyhow::{bail, Context, Result};
use gguf::Gguf;
use quant::{dequant_row, Canonical};

#[derive(Debug, Clone)]
pub struct GlimmerConfig {
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub rope_base: f32,
    pub n_swa: u32,
    pub is_swa: Vec<bool>,
    pub use_rope: Vec<bool>,
    pub logit_scale: f32,
    pub final_logit_softcapping: f32,
    pub vocab_size: u32,
    pub max_ctx: u32,
}

impl GlimmerConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        let arch = m.get_str("general.architecture").unwrap_or("");
        if arch != "muse-glimmer" {
            bail!("GlimmerConfig: expected architecture 'muse-glimmer', got '{arch}'");
        }
        let n_layer = m.get_u32("muse-glimmer.block_count").context("muse-glimmer.block_count")?;
        let n_embd = m.get_u32("muse-glimmer.embedding_length").context("muse-glimmer.embedding_length")?;
        let n_ff = m.get_u32("muse-glimmer.feed_forward_length").context("muse-glimmer.feed_forward_length")?;
        let n_head = m.get_u32("muse-glimmer.attention.head_count").context("muse-glimmer.attention.head_count")?;
        let n_kv = m.get_u32("muse-glimmer.attention.head_count_kv").context("muse-glimmer.attention.head_count_kv")?;
        let head_dim = m.get_u32("muse-glimmer.attention.key_length").unwrap_or(128);
        let rms_eps = m.get_f32("muse-glimmer.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let post_norm_eps = 1e-8f32;
        let rope_base = m
            .get_f32("muse-glimmer.rope.freq_base_swa")
            .or_else(|| m.get_f32("muse-glimmer.rope.freq_base"))
            .unwrap_or(500_000.0);
        let n_swa = m.get_u32("muse-glimmer.attention.sliding_window").unwrap_or(2048);

        let is_swa = if let Some(arr) = m.get_bool_array("muse-glimmer.attention.sliding_window_pattern") {
            arr
        } else {
            let period = m.get_u32("muse-glimmer.attention.sliding_window_pattern").unwrap_or(4).max(1) as usize;
            (0..n_layer as usize).map(|i| (i + 1) % period != 0).collect()
        };
        let use_rope = is_swa.clone();

        let logit_scale = m.get_f32("muse-glimmer.logit_scale").unwrap_or(1.0);
        let final_logit_softcapping = m.get_f32("muse-glimmer.final_logit_softcapping").unwrap_or(0.0);
        let vocab_size = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .context("token_embd.weight dims")? as u32;
        let max_ctx = m.get_u32("muse-glimmer.context_length").unwrap_or(1_048_576);

        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_kv,
            head_dim,
            rms_eps,
            post_norm_eps,
            rope_base,
            n_swa,
            is_swa,
            use_rope,
            logit_scale,
            final_logit_softcapping,
            vocab_size,
            max_ctx,
        })
    }

    pub fn n_swa_layers(&self) -> usize {
        self.is_swa.iter().filter(|&&b| b).count()
    }

    pub fn n_global_layers(&self) -> usize {
        self.n_layer as usize - self.n_swa_layers()
    }
}

fn rms_norm_in_place(x: &mut [f32], w: Option<&[f32]>, eps: f32) {
    let ss: f64 = x.iter().map(|&v| (v as f64) * (v as f64)).sum();
    let sc = (ss / x.len() as f64 + eps as f64).sqrt().recip() as f32;
    if let Some(w) = w {
        for (v, &wi) in x.iter_mut().zip(w.iter()) {
            *v = *v * sc * wi;
        }
    } else {
        for v in x.iter_mut() {
            *v *= sc;
        }
    }
}

fn dequant_vec(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn matvec_gguf(g: &Gguf, name: &str, x: &[f32]) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let k = t.dims[0] as usize;
    let rows = t.dims[1] as usize;
    anyhow::ensure!(x.len() == k, "{name}: x.len()={} != k={k}", x.len());
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let row_bytes = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let bytes = g.tensor_bytes(name)?;
    let sc = crate::flint::read_weight_scale_scalar(g, name)? as f64;
    let mut row_buf = vec![0.0f32; k];
    let mut out = vec![0.0f32; rows];
    for r in 0..rows {
        dequant_row(canon, &bytes[r * row_bytes..(r + 1) * row_bytes], &mut row_buf);
        let mut s = 0.0f64;
        for i in 0..k {
            s += (row_buf[i] as f64) * (x[i] as f64);
        }
        out[r] = (s * sc) as f32;
    }
    Ok(out)
}

fn apply_rope_normal(vec: &mut [f32], n_heads: usize, hd: usize, pos: usize, rope_base: f32) {
    let half = hd / 2;
    for h in 0..n_heads {
        let base = h * hd;
        for i in 0..half {
            let freq = (rope_base as f64).powf(-(2.0 * i as f64) / hd as f64);
            let ang = pos as f64 * freq;
            let (sn, cs) = ang.sin_cos();
            let x0 = vec[base + 2 * i] as f64;
            let x1 = vec[base + 2 * i + 1] as f64;
            vec[base + 2 * i] = (x0 * cs - x1 * sn) as f32;
            vec[base + 2 * i + 1] = (x0 * sn + x1 * cs) as f32;
        }
    }
}

/// Exact F32 CPU reference oracle for verifying GPU parity on short sequences.
pub struct GlimmerCpu {
    pub cfg: GlimmerConfig,
    k_cache: Vec<Vec<Vec<f32>>>, // [layer][pos][n_kv * hd]
    v_cache: Vec<Vec<Vec<f32>>>,
}

impl GlimmerCpu {
    pub fn new(cfg: GlimmerConfig) -> Self {
        let nl = cfg.n_layer as usize;
        Self {
            cfg,
            k_cache: vec![Vec::new(); nl],
            v_cache: vec![Vec::new(); nl],
        }
    }

    pub fn step(&mut self, g: &Gguf, tok: u32) -> Result<Vec<f32>> {
        let h = self.cfg.n_embd as usize;
        let nh = self.cfg.n_head as usize;
        let nkv = self.cfg.n_kv as usize;
        let hd = self.cfg.head_dim as usize;
        let gqa = nh / nkv;
        let pos = self.k_cache[0].len();

        let mut x = vec![0.0f32; h];
        crate::flint::dequant_gguf_row(g, "token_embd.weight", tok as usize, &mut x)?;
        rms_norm_in_place(&mut x, None, self.cfg.rms_eps);

        let scale = 1.0f32 / (hd as f32).sqrt();
        for l in 0..self.cfg.n_layer as usize {
            let attn_norm = dequant_vec(g, &format!("blk.{l}.attn_norm.weight"))?;
            let mut attn_inp = x.clone();
            rms_norm_in_place(&mut attn_inp, Some(&attn_norm), self.cfg.rms_eps);

            let mut q = matvec_gguf(g, &format!("blk.{l}.attn_q.weight"), &attn_inp)?;
            let mut k = matvec_gguf(g, &format!("blk.{l}.attn_k.weight"), &attn_inp)?;
            let v = matvec_gguf(g, &format!("blk.{l}.attn_v.weight"), &attn_inp)?;

            let qn = dequant_vec(g, &format!("blk.{l}.attn_q_norm.weight"))?;
            let kn = dequant_vec(g, &format!("blk.{l}.attn_k_norm.weight"))?;
            for ih in 0..nh {
                rms_norm_in_place(&mut q[ih * hd..(ih + 1) * hd], Some(&qn), self.cfg.rms_eps);
            }
            for ik in 0..nkv {
                rms_norm_in_place(&mut k[ik * hd..(ik + 1) * hd], Some(&kn), self.cfg.rms_eps);
            }

            if self.cfg.use_rope[l] {
                apply_rope_normal(&mut q, nh, hd, pos, self.cfg.rope_base);
                apply_rope_normal(&mut k, nkv, hd, pos, self.cfg.rope_base);
            }

            self.k_cache[l].push(k);
            self.v_cache[l].push(v);

            let t_start = if self.cfg.is_swa[l] && pos + 1 > self.cfg.n_swa as usize {
                pos + 1 - self.cfg.n_swa as usize
            } else {
                0
            };

            let mut attn_out = vec![0.0f32; nh * hd];
            for ih in 0..nh {
                let ik = ih / gqa;
                let mut scores = Vec::with_capacity(pos + 1 - t_start);
                let mut m = f32::NEG_INFINITY;
                for t in t_start..=pos {
                    let mut dot = 0.0f64;
                    let kt = &self.k_cache[l][t][ik * hd..(ik + 1) * hd];
                    for d in 0..hd {
                        dot += (q[ih * hd + d] as f64) * (kt[d] as f64);
                    }
                    let s = (dot as f32) * scale;
                    if s > m {
                        m = s;
                    }
                    scores.push(s);
                }
                let mut sum = 0.0f64;
                for s in &mut scores {
                    let e = (*s - m).exp();
                    *s = e;
                    sum += e as f64;
                }
                let inv = (1.0 / sum) as f32;
                for (idx, t) in (t_start..=pos).enumerate() {
                    let w = scores[idx] * inv;
                    let vt = &self.v_cache[l][t][ik * hd..(ik + 1) * hd];
                    for d in 0..hd {
                        attn_out[ih * hd + d] += w * vt[d];
                    }
                }
            }

            let gate = matvec_gguf(g, &format!("blk.{l}.attn_gate.weight"), &attn_inp)?;
            for i in 0..attn_out.len() {
                let sig = 1.0f32 / (1.0f32 + (-gate[i]).exp());
                attn_out[i] *= sig;
            }

            let mut o = matvec_gguf(g, &format!("blk.{l}.attn_output.weight"), &attn_out)?;
            let post_attn = dequant_vec(g, &format!("blk.{l}.post_attention_norm.weight"))?;
            rms_norm_in_place(&mut o, Some(&post_attn), self.cfg.post_norm_eps);
            for i in 0..h {
                x[i] += o[i];
            }

            let ffn_norm = dequant_vec(g, &format!("blk.{l}.ffn_norm.weight"))?;
            let mut ffn_in = x.clone();
            rms_norm_in_place(&mut ffn_in, Some(&ffn_norm), self.cfg.rms_eps);
            let fg = matvec_gguf(g, &format!("blk.{l}.ffn_gate.weight"), &ffn_in)?;
            let fu = matvec_gguf(g, &format!("blk.{l}.ffn_up.weight"), &ffn_in)?;
            let mut fmid = vec![0.0f32; fg.len()];
            for i in 0..fg.len() {
                let silu = fg[i] / (1.0f32 + (-fg[i]).exp());
                fmid[i] = silu * fu[i];
            }
            let mut ffn_out = matvec_gguf(g, &format!("blk.{l}.ffn_down.weight"), &fmid)?;
            let post_ffn = dequant_vec(g, &format!("blk.{l}.post_ffw_norm.weight"))?;
            rms_norm_in_place(&mut ffn_out, Some(&post_ffn), self.cfg.post_norm_eps);
            for i in 0..h {
                x[i] += ffn_out[i];
            }
        }

        let out_norm = dequant_vec(g, "output_norm.weight")?;
        rms_norm_in_place(&mut x, Some(&out_norm), self.cfg.rms_eps);
        let mut logits = matvec_gguf(g, "output.weight", &x)?;
        let sc = self.cfg.logit_scale;
        let cap = self.cfg.final_logit_softcapping;
        for v in &mut logits {
            *v *= sc;
            if cap > 0.0 {
                *v = (*v / cap).tanh() * cap;
            }
        }
        Ok(logits)
    }
}
