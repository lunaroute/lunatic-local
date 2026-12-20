//! RecursiveSI Flint (`flint`) model config and CPU F32 reference oracle.
//!
//! Architecture (`llama.cpp/src/models/flint.cpp`):
//! - 49 pre-norm Transformer layers: 2 leading dense FFN layers + 47 MoE layers
//! - GQA-8 attention (32Q / 4KV × head_dim 128), per-head Q/K RMSNorm, learned `attn_sinks[32]`
//! - Hybrid SWA-513 (35 layers with NeoX RoPE) + Full-Attention NoPE (14 layers, zero RoPE)
//! - MoE: 256 routed experts (6 active, sigmoid + sum-norm) + 1 always-active shared expert (1024)
//! - Official NVFP4 checkpoint carries explicit F32 per-tensor / per-expert `[256]` `.scale` tensors.

use anyhow::{bail, Context, Result};
use gguf::Gguf;
use quant::{dequant_row, Canonical};

#[derive(Debug, Clone)]
pub struct FlintConfig {
    pub n_layer: u32,
    pub n_layer_dense_lead: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub n_ff_exp: u32,
    pub n_ff_shexp: u32,
    pub expert_gating_func: u32, // 1 = softmax, 2 = sigmoid
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
    pub rms_eps: f32,
    pub rope_base: f32,
    pub n_swa: u32,
    pub is_swa: Vec<bool>,
    pub use_rope: Vec<bool>,
    pub vocab_size: u32,
    pub max_ctx: u32,
}

impl FlintConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        let arch = m.get_str("general.architecture").unwrap_or("");
        if arch != "flint" {
            bail!("FlintConfig: expected architecture 'flint', got '{arch}'");
        }
        let n_layer = m.get_u32("flint.block_count").context("flint.block_count")?;
        let n_layer_dense_lead = m.get_u32("flint.leading_dense_block_count").unwrap_or(2);
        let n_embd = m.get_u32("flint.embedding_length").context("flint.embedding_length")?;
        let n_ff = m.get_u32("flint.feed_forward_length").context("flint.feed_forward_length")?;
        let n_head = m.get_u32("flint.attention.head_count").context("flint.attention.head_count")?;
        let n_kv = m.get_u32("flint.attention.head_count_kv").context("flint.attention.head_count_kv")?;
        let head_dim = m.get_u32("flint.attention.key_length").unwrap_or(128);
        let n_expert = m.get_u32("flint.expert_count").context("flint.expert_count")?;
        let n_expert_used = m.get_u32("flint.expert_used_count").context("flint.expert_used_count")?;
        let n_ff_exp = m.get_u32("flint.expert_feed_forward_length").context("flint.expert_feed_forward_length")?;
        let n_ff_shexp = m.get_u32("flint.expert_shared_feed_forward_length").context("flint.expert_shared_feed_forward_length")?;
        let expert_gating_func = m.get_u32("flint.expert_gating_func").unwrap_or(2);
        let expert_weights_norm = m.get_bool("flint.expert_weights_norm").unwrap_or(true);
        let expert_weights_scale = m.get_f32("flint.expert_weights_scale").unwrap_or(1.0);
        let rms_eps = m.get_f32("flint.attention.layer_norm_rms_epsilon").unwrap_or(1e-6);
        let rope_base = m.get_f32("flint.rope.freq_base").unwrap_or(10000.0);
        let n_swa = m.get_u32("flint.attention.sliding_window").unwrap_or(513);
        let is_swa = m
            .get_bool_array("flint.attention.sliding_window_pattern")
            .unwrap_or_else(|| vec![false; n_layer as usize]);
        let use_rope = m
            .get_bool_array("flint.attention.rope_pattern")
            .unwrap_or_else(|| is_swa.clone());
        let vocab_size = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .context("token_embd.weight dims")? as u32;
        let max_ctx = m.get_u32("flint.context_length").unwrap_or(262_144);

        Ok(Self {
            n_layer,
            n_layer_dense_lead,
            n_embd,
            n_ff,
            n_head,
            n_kv,
            head_dim,
            n_expert,
            n_expert_used,
            n_ff_exp,
            n_ff_shexp,
            expert_gating_func,
            expert_weights_norm,
            expert_weights_scale,
            rms_eps,
            rope_base,
            n_swa,
            is_swa,
            use_rope,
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

/// Read an optional scalar F32 `.scale` tensor for a GGUF weight (defaults to `1.0` if absent).
pub fn read_weight_scale_scalar(g: &Gguf, weight_name: &str) -> Result<f32> {
    let Some(prefix) = weight_name.strip_suffix(".weight") else {
        return Ok(1.0);
    };
    let sname = format!("{prefix}.scale");
    if let Some(t) = g.tensors.iter().find(|t| t.name == sname) {
        let bytes = g.tensor_bytes(&t.name)?;
        if bytes.len() >= 4 {
            return Ok(f32::from_le_bytes(bytes[0..4].try_into().unwrap()));
        }
    }
    Ok(1.0)
}

/// Read an optional per-expert `[n_expert]` F32 `.scale` tensor (defaults to all `1.0`s if absent).
pub fn read_expert_scales(g: &Gguf, weight_name: &str, n_expert: usize) -> Result<Vec<f32>> {
    let Some(prefix) = weight_name.strip_suffix(".weight") else {
        return Ok(vec![1.0f32; n_expert]);
    };
    let sname = format!("{prefix}.scale");
    if let Some(t) = g.tensors.iter().find(|t| t.name == sname) {
        let bytes = g.tensor_bytes(&t.name)?;
        let n = (bytes.len() / 4).min(n_expert);
        let mut out = vec![1.0f32; n_expert];
        for i in 0..n {
            out[i] = f32::from_le_bytes(bytes[i * 4..(i + 1) * 4].try_into().unwrap());
        }
        return Ok(out);
    }
    Ok(vec![1.0f32; n_expert])
}

/// Dequantize a single row of a GGUF tensor into `out` (helper for CPU oracle & host embedding).
pub fn dequant_gguf_row(g: &Gguf, name: &str, row: usize, out: &mut [f32]) -> Result<()> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let cols = t.dims[0] as usize;
    let row_bytes = (cols / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let bytes = g.tensor_bytes(name)?;
    dequant_row(canon, &bytes[row * row_bytes..(row + 1) * row_bytes], out);
    let sc = read_weight_scale_scalar(g, name)?;
    if sc != 1.0 {
        for v in out.iter_mut() {
            *v *= sc;
        }
    }
    Ok(())
}
