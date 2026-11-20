use anyhow::{bail, Context, Result};
use gguf::{Gguf, Meta, Value};

/// Hyperparameters of one qwen35 model, straight from GGUF metadata.
/// Field names follow llama.cpp's hparams where there is a 1:1 mapping.
#[derive(Debug, Clone, PartialEq)]
pub struct Config {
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
