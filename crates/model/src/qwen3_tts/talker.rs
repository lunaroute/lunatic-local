//! CPU FP32 Talker LM (28L Qwen3-style decoder with explicit Q/KV widths,
//! per-head QK-RMSNorm, split-half RoPE, and SwiGLU MLP).
//!
//! For single-sequence X-vector synthesis, all 3 MRoPE position axes receive identical
//! positions, so interleaved MRoPE reduces identically to standard split-half RoPE.

use super::config::TalkerConfig;
use super::weights::{load_f32_1d, load_f32_2d, LinearF32};
use crate::safetensors::Safetensors;
use anyhow::{ensure, Result};

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

pub(crate) fn rmsnorm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let mean_sq: f32 = x.iter().map(|&v| v * v).sum::<f32>() / (n as f32);
    let inv = 1.0 / (mean_sq + eps).sqrt();
    for i in 0..n {
        x[i] = x[i] * inv * weight[i];
    }
}

/// Apply split-half RoPE in-place to a single head vector of length `head_dim`.
pub(crate) fn apply_rope_split_half(vec: &mut [f32], pos: usize, theta: f32) {
    let hd = vec.len();
    let half = hd / 2;
    let pos_f = pos as f64;
    let theta_f = theta as f64;
    let hd_f = hd as f64;
    for i in 0..half {
        let freq = 1.0 / theta_f.powf((2 * i) as f64 / hd_f);
        let ang = pos_f * freq;
        let c = ang.cos() as f32;
        let s = ang.sin() as f32;
        let x0 = vec[i];
        let x1 = vec[i + half];
        vec[i] = x0 * c - x1 * s;
        vec[i + half] = x1 * c + x0 * s;
    }
}

#[derive(Clone)]
pub struct QwenLayerF32 {
    pub input_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub q_proj: LinearF32,
    pub k_proj: LinearF32,
    pub v_proj: LinearF32,
    pub o_proj: LinearF32,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub gate_proj: LinearF32,
    pub up_proj: LinearF32,
    pub down_proj: LinearF32,
    pub hidden: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_theta: f32,
}

impl QwenLayerF32 {
    #[allow(clippy::too_many_arguments)]
    pub fn load(
        st: &Safetensors,
        prefix: &str,
        hidden: usize,
        intermediate: usize,
        n_heads: usize,
        n_kv_heads: usize,
        head_dim: usize,
        eps: f32,
        rope_theta: f32,
    ) -> Result<Self> {
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv_heads * head_dim;
        Ok(Self {
            input_norm: load_f32_1d(st, &format!("{prefix}.input_layernorm.weight"), hidden)?,
            post_norm: load_f32_1d(
                st,
                &format!("{prefix}.post_attention_layernorm.weight"),
                hidden,
            )?,
            q_proj: LinearF32::load(st, &format!("{prefix}.self_attn.q_proj"), hidden, q_dim, false)?,
            k_proj: LinearF32::load(st, &format!("{prefix}.self_attn.k_proj"), hidden, kv_dim, false)?,
            v_proj: LinearF32::load(st, &format!("{prefix}.self_attn.v_proj"), hidden, kv_dim, false)?,
            o_proj: LinearF32::load(st, &format!("{prefix}.self_attn.o_proj"), q_dim, hidden, false)?,
            q_norm: load_f32_1d(st, &format!("{prefix}.self_attn.q_norm.weight"), head_dim)?,
            k_norm: load_f32_1d(st, &format!("{prefix}.self_attn.k_norm.weight"), head_dim)?,
            gate_proj: LinearF32::load(st, &format!("{prefix}.mlp.gate_proj"), hidden, intermediate, false)?,
            up_proj: LinearF32::load(st, &format!("{prefix}.mlp.up_proj"), hidden, intermediate, false)?,
            down_proj: LinearF32::load(st, &format!("{prefix}.mlp.down_proj"), intermediate, hidden, false)?,
            hidden,
            n_heads,
            n_kv_heads,
            head_dim,
            eps,
            rope_theta,
        })
    }

    /// Forward one token `x` (`[hidden]`) at logical position `pos`, appending K/V into `cache`.
    pub fn forward_token(&self, x: &mut [f32], pos: usize, cache: &mut LayerKvCache) {
        let h = self.hidden;
        let q_dim = self.n_heads * self.head_dim;
        let kv_dim = self.n_kv_heads * self.head_dim;
        let hd = self.head_dim;
        let groups = self.n_heads / self.n_kv_heads;
        let scale = 1.0 / (hd as f32).sqrt();

        // Pre-attention RMSNorm
        let mut nx = x.to_vec();
        rmsnorm_inplace(&mut nx, &self.input_norm, self.eps);

        // Q/K/V projections
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        self.q_proj.forward_vec(&nx, &mut q);
        self.k_proj.forward_vec(&nx, &mut k);
        self.v_proj.forward_vec(&nx, &mut v);

        // Per-head QK-RMSNorm + split-half RoPE
        for hi in 0..self.n_heads {
            let qh = &mut q[hi * hd..(hi + 1) * hd];
            rmsnorm_inplace(qh, &self.q_norm, self.eps);
            apply_rope_split_half(qh, pos, self.rope_theta);
        }
        for hi in 0..self.n_kv_heads {
            let kh = &mut k[hi * hd..(hi + 1) * hd];
            rmsnorm_inplace(kh, &self.k_norm, self.eps);
            apply_rope_split_half(kh, pos, self.rope_theta);
        }

        // Append K/V to cache
        cache.k.extend_from_slice(&k);
        cache.v.extend_from_slice(&v);
        let seq_len = cache.len();

        // Causal GQA attention over [0..seq_len]
        let mut attn_out = vec![0.0f32; q_dim];
        let mut scores = vec![0.0f32; seq_len];
        for hi in 0..self.n_heads {
            let kvh = hi / groups;
            let qh = &q[hi * hd..(hi + 1) * hd];
            let mut mx = f32::NEG_INFINITY;
            for t in 0..seq_len {
                let kt = &cache.k[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
                let mut dot = 0.0f32;
                for d in 0..hd {
                    dot += qh[d] * kt[d];
                }
                let s = dot * scale;
                scores[t] = s;
                if s > mx {
                    mx = s;
                }
            }
            let mut sum = 0.0f32;
            for s in &mut scores {
                *s = (*s - mx).exp();
                sum += *s;
            }
            let inv = 1.0 / sum;
            let oh = &mut attn_out[hi * hd..(hi + 1) * hd];
            for t in 0..seq_len {
                let w = scores[t] * inv;
                let vt = &cache.v[t * kv_dim + kvh * hd..t * kv_dim + (kvh + 1) * hd];
                for d in 0..hd {
                    oh[d] += w * vt[d];
                }
            }
        }

        let mut o = vec![0.0f32; h];
        self.o_proj.forward_vec(&attn_out, &mut o);
        for d in 0..h {
            x[d] += o[d];
        }

        // Pre-MLP RMSNorm + SwiGLU MLP
        nx.copy_from_slice(x);
        rmsnorm_inplace(&mut nx, &self.post_norm, self.eps);
        let inter = self.gate_proj.out_dim;
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        self.gate_proj.forward_vec(&nx, &mut gate);
        self.up_proj.forward_vec(&nx, &mut up);
        for i in 0..inter {
            gate[i] = silu(gate[i]) * up[i];
        }
        let mut down = vec![0.0f32; h];
        self.down_proj.forward_vec(&gate, &mut down);
        for d in 0..h {
            x[d] += down[d];
        }
    }
}

#[derive(Clone, Default)]
pub struct LayerKvCache {
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub kv_dim: usize,
}

impl LayerKvCache {
    pub fn new(kv_dim: usize) -> Self {
        Self { k: Vec::new(), v: Vec::new(), kv_dim }
    }

    pub fn clear(&mut self) {
        self.k.clear();
        self.v.clear();
    }

    pub fn len(&self) -> usize {
        if self.kv_dim == 0 {
            0
        } else {
            self.k.len() / self.kv_dim
        }
    }

    pub fn is_empty(&self) -> bool {
        self.k.is_empty()
    }
}

#[derive(Clone)]
pub struct TalkerModel {
    pub cfg: TalkerConfig,
    pub text_embedding: Vec<f32>,
    pub codec_embedding: Vec<f32>,
    pub text_fc1: LinearF32,
    pub text_fc2: LinearF32,
    pub layers: Vec<QwenLayerF32>,
    pub norm: Vec<f32>,
    pub codec_head: LinearF32,
}

impl TalkerModel {
    pub fn load(st: &Safetensors, cfg: &TalkerConfig) -> Result<Self> {
        let h = cfg.hidden_size;
        let th = cfg.text_hidden_size;
        let text_embedding = load_f32_2d(st, "talker.model.text_embedding.weight", cfg.text_vocab_size, th)?;
        let codec_embedding = load_f32_2d(st, "talker.model.codec_embedding.weight", cfg.vocab_size, h)?;
        let text_fc1 = LinearF32::load(st, "talker.text_projection.linear_fc1", th, th, true)?;
        let text_fc2 = LinearF32::load(st, "talker.text_projection.linear_fc2", th, h, true)?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(QwenLayerF32::load(
                st,
                &format!("talker.model.layers.{i}"),
                h,
                cfg.intermediate_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.head_dim,
                cfg.rms_norm_eps,
                cfg.rope_theta,
            )?);
        }
        let norm = load_f32_1d(st, "talker.model.norm.weight", h)?;
        let codec_head = LinearF32::load(st, "talker.codec_head", h, cfg.vocab_size, false)?;
        Ok(Self {
            cfg: cfg.clone(),
            text_embedding,
            codec_embedding,
            text_fc1,
            text_fc2,
            layers,
            norm,
            codec_head,
        })
    }

    pub fn make_cache(&self) -> Vec<LayerKvCache> {
        let kv_dim = self.cfg.kv_dim();
        (0..self.layers.len()).map(|_| LayerKvCache::new(kv_dim)).collect()
    }

    /// Run one or more embedding rows `[seq_len, hidden]` through the Talker and return
    /// `(last_logits [vocab], last_hidden [hidden])`.
    pub fn forward_embeds(
        &self,
        embeds: &[f32],
        seq_len: usize,
        cache: &mut [LayerKvCache],
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let h = self.cfg.hidden_size;
        ensure!(embeds.len() == seq_len * h && seq_len >= 1, "invalid Talker embeds shape");
        ensure!(cache.len() == self.layers.len(), "Talker cache layer count mismatch");
        let start_pos = cache[0].len();
        let mut last_hidden = vec![0.0f32; h];
        for t in 0..seq_len {
            let pos = start_pos + t;
            let mut x = embeds[t * h..(t + 1) * h].to_vec();
            for (layer, lcache) in self.layers.iter().zip(cache.iter_mut()) {
                layer.forward_token(&mut x, pos, lcache);
            }
            rmsnorm_inplace(&mut x, &self.norm, self.cfg.rms_norm_eps);
            if t + 1 == seq_len {
                last_hidden = x;
            }
        }
        let mut logits = vec![0.0f32; self.cfg.vocab_size];
        self.codec_head.forward_vec(&last_hidden, &mut logits);
        Ok((logits, last_hidden))
    }

    pub fn codec_embed_row(&self, code: u32) -> &[f32] {
        let h = self.cfg.hidden_size;
        &self.codec_embedding[(code as usize) * h..(code as usize + 1) * h]
    }
}
