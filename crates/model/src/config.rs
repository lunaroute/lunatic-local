use anyhow::{bail, Context, Result};
use gguf::{Gguf, Value};

/// Reject GGUF layouts that the Metal / Vulkan engines recognise but cannot run, with the fix.
///
/// `inkling2` is the Inkling-2 layout from before the `inkling2_loop` conversion. Unsloth keeps
/// those files under `Old_Support/` in unsloth/Inkling-2-Mini-GGUF; only the CUDA engine loads
/// them. Without this check they fall through to the qwen35 engine and fail with
/// "this engine speaks qwen35 only", and `serve` first spends a pass over the weights building
/// a `.qsc` sidecar.
pub fn ensure_loadable_arch(arch: &str) -> Result<()> {
    if arch == "inkling2" {
        bail!(
            "this Inkling GGUF predates the `inkling2_loop` format; download the current file from \
             unsloth/Inkling-2-Mini-GGUF (the root files, not Old_Support/)"
        );
    }
    Ok(())
}

/// Hyperparameters of one qwen35 model, straight from GGUF metadata.
/// Field names follow llama.cpp's hparams where there is a 1:1 mapping.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub hunyuan: bool,
    pub n_embd: u32,
    pub block_count: u32, // trunk + MTP layers
    pub nextn_layers: u32,
    pub n_ff: u32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
    pub rope_dims: u32,
    pub rope_base: f32,
    pub rope_sections: [i32; 4],
    pub d_inner: u32,
    pub d_state: u32,
    pub conv_kernel: u32,
    pub n_group: u32,
    pub dt_rank: u32,
    pub full_attn_interval: u32,
    pub ctx_len: u32,
}

impl Config {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g
            .meta
            .get_str("general.architecture")
            .context("missing general.architecture")?;
        if arch == "hunyuan-dense" {
            #[cfg(feature = "vulkan")]
            return Self::hy_mt3(g);
            #[cfg(not(feature = "vulkan"))]
            bail!("unsupported architecture {arch:?}: Hy-MT3 needs the Vulkan or Metal GPU backend");
        }
        ensure_loadable_arch(arch)?;
        if arch != "qwen35" {
            bail!("unsupported architecture {arch:?}: this engine speaks qwen35 only");
        }
        let m = &g.meta;
        let req = |k: &str| -> Result<u32> {
            m.get_u32(&format!("qwen35.{k}"))
                .with_context(|| format!("missing qwen35.{k}"))
        };
        let head_dim = req("attention.key_length")?;
        let value_len = req("attention.value_length")?;
        if head_dim != value_len {
            bail!("q head dim {head_dim} != v head dim {value_len}: unsupported");
        }
        let sections_arr = m.get("qwen35.rope.dimension_sections");
        let mut rope_sections = [0i32; 4];
        if let Some(Value::Arr(items)) = sections_arr {
            for (i, v) in items.iter().take(4).enumerate() {
                rope_sections[i] = match v {
                    Value::I32(x) => *x,
                    Value::U32(x) => *x as i32,
                    Value::I64(x) => *x as i32,
                    Value::U64(x) => *x as i32,
                    _ => bail!("qwen35.rope.dimension_sections has a non-integer entry"),
                };
            }
        }
        let block_count = req("block_count")?;
        let nextn_layers = m.get_u32("qwen35.nextn_predict_layers").unwrap_or(0);
        let cfg = Config {
            hunyuan: false,
            n_embd: req("embedding_length")?,
            block_count,
            nextn_layers,
            n_ff: req("feed_forward_length")?,
            head_count: req("attention.head_count")?,
            head_count_kv: req("attention.head_count_kv")?,
            head_dim,
            rms_eps: match m.get("qwen35.attention.layer_norm_rms_epsilon") {
                Some(Value::F32(v)) => *v,
                Some(Value::F64(v)) => *v as f32,
                _ => bail!("missing qwen35.attention.layer_norm_rms_epsilon"),
            },
            rope_dims: req("rope.dimension_count")?,
            rope_base: match m.get("qwen35.rope.freq_base") {
                Some(Value::F32(v)) => *v,
                Some(Value::F64(v)) => *v as f32,
                _ => 1_000_000.0,
            },
            rope_sections,
            d_inner: req("ssm.inner_size")?,
            d_state: req("ssm.state_size")?,
            conv_kernel: req("ssm.conv_kernel")?,
            n_group: req("ssm.group_count")?,
            dt_rank: req("ssm.time_step_rank")?,
            full_attn_interval: m.get_u32("qwen35.full_attention_interval").unwrap_or(4),
            ctx_len: m.get_u32("qwen35.context_length").unwrap_or(8192),
        };
        if cfg.block_count < cfg.nextn_layers {
            bail!("block_count {block_count} < nextn layers {nextn_layers}");
        }
        if cfg.d_inner != cfg.dt_rank * cfg.d_state {
            bail!(
                "ssm.inner_size {} != dt_rank {} * state {} (the v-head split qwen35 assumes)",
                cfg.d_inner, cfg.dt_rank, cfg.d_state
            );
        }
        Ok(cfg)
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn hy_mt3(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        // Only the 1.8B layout is supported. The GGUF base already includes NTK scaling.
        for (key, value) in [
            ("block_count", 32), ("embedding_length", 2048), ("feed_forward_length", 6144),
            ("attention.head_count", 16), ("attention.head_count_kv", 4),
            ("attention.key_length", 128), ("attention.value_length", 128),
        ] {
            if m.get_u32(&format!("hunyuan-dense.{key}")) != Some(value) {
                bail!("unsupported Hunyuan layout: Hy-MT3-1.8B requires {key}={value}");
            }
        }
        if !g.tensors.iter().any(|t| t.name == "token_embd.weight" && t.dims == [2048, 120818]) {
            bail!("expected Hy-MT3-1.8B token embeddings");
        }
        Ok(Self {
            hunyuan: true, n_embd: 2048, block_count: 32, nextn_layers: 0, n_ff: 6144,
            head_count: 16, head_count_kv: 4, head_dim: 128, full_attn_interval: 1,
            rms_eps: m.get_f32("hunyuan-dense.attention.layer_norm_rms_epsilon").context("missing RMS epsilon")?,
            rope_dims: 128, rope_base: m.get_f32("hunyuan-dense.rope.freq_base").context("missing RoPE base")?,
            rope_sections: [0; 4], ctx_len: m.get_u32("hunyuan-dense.context_length").context("missing context length")?,
            d_inner: 0, d_state: 0, conv_kernel: 0, n_group: 0, dt_rank: 0,
        })
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn ffn_norm(&self, il: u32) -> String {
        let norm = if self.hunyuan { "ffn_norm" } else { "post_attention_norm" };
        format!("blk.{il}.{norm}.weight")
    }

    /// Trunk blocks, excluding MTP layers.
    pub fn n_layer(&self) -> u32 {
        self.block_count - self.nextn_layers
    }

    /// llama.cpp's rule: recurrent (GDN) iff trunk block and (i+1) % interval != 0.
    pub fn block_kind(&self, i: u32) -> BlockKind {
        if i >= self.n_layer() {
            BlockKind::Mtp
        } else if (i + 1) % self.full_attn_interval != 0 {
            BlockKind::Gdn
        } else {
            BlockKind::Attn
        }
    }

    // GDN dims (qwen35.cpp: head_k_dim = state, n_k_heads = group, n_v_heads = dt_rank)
    pub fn key_dim(&self) -> u32 {
        self.d_state * self.n_group
    }
    pub fn value_dim(&self) -> u32 {
        self.d_inner
    }
    pub fn conv_dim(&self) -> u32 {
        self.d_inner + 2 * self.n_group * self.d_state
    }
}

use crate::BlockKind;
