//! Muse Glimmer 1.5 30B, official INT4 export on Intel Xe3.
use anyhow::{Context, Result, ensure};
use gguf::{Gguf, GgufType};

const H: u32 = 6656;
const FF: u32 = 19968;
const Q: u32 = 4096;
const KV: u32 = 256;
const VOCAB: u32 = 202048;
const WINDOW: u32 = 2048;

pub struct GlimmerConfig {
    local: Vec<bool>,
    max_ctx: u32,
}

impl GlimmerConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        ensure!(
            m.get_str("general.architecture") == Some("muse-glimmer"),
            "expected muse-glimmer"
        );
        let key = |k: &str| format!("muse-glimmer.{k}");
        for (k, v) in [
            ("block_count", 52),
            ("embedding_length", H),
            ("feed_forward_length", FF),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 128),
            ("attention.value_length", 128),
            ("attention.sliding_window", WINDOW),
            ("rope.dimension_count", 128),
            ("vocab_size", VOCAB),
        ] {
            ensure!(m.get_u32(&key(k)) == Some(v), "unsupported Glimmer {k}");
        }
        for (k, v) in [
            ("rope.freq_base_swa", 500000.),
            ("attention.layer_norm_rms_epsilon", 1e-5),
            ("logit_scale", 0.19611613),
            ("final_logit_softcapping", 20.),
        ] {
            ensure!(m.get_f32(&key(k)) == Some(v), "unsupported Glimmer {k}");
        }
        let local = m
            .get_bool_array(&key("attention.sliding_window_pattern"))
            .context("missing window pattern")?;
        ensure!(
            local.len() == 52 && local.iter().filter(|&&b| b).count() == 39,
            "unsupported window pattern"
        );
        let max_ctx = m
            .get_u32(&key("context_length"))
            .context("missing context length")?;
        ensure!(
            max_ctx <= 1_048_576 && g.vocab.tokens.len() == VOCAB as usize,
            "invalid context or vocabulary"
        );
        let check = |name: &str, dims: &[u32]| -> Result<()> {
            let t = g
                .tensors
                .iter()
                .find(|t| t.name == name)
                .with_context(|| format!("missing {name}"))?;
            let ty = if dims.len() == 1 {
                GgufType::F32
            } else {
                GgufType::Q4K
            };
            ensure!(
                t.ty == Some(ty)
                    && t.dims
                        .iter()
                        .copied()
                        .eq(dims.iter().copied().map(u64::from)),
                "invalid {name}: expected {ty:?} {dims:?}"
            );
            Ok(())
        };
        check("token_embd.weight", &[H, VOCAB])?;
        check("output.weight", &[H, VOCAB])?;
        check("output_norm.weight", &[H])?;
        for i in 0..local.len() {
            for (name, k, n) in [
                ("attn_q", H, Q),
                ("attn_k", H, KV),
                ("attn_v", H, KV),
                ("attn_gate", H, Q),
                ("attn_output", Q, H),
                ("ffn_gate", H, FF),
                ("ffn_up", H, FF),
                ("ffn_down", FF, H),
            ] {
                check(&format!("blk.{i}.{name}.weight"), &[k, n])?;
            }
            for name in [
                "attn_norm",
                "ffn_norm",
                "post_attention_norm",
                "post_ffw_norm",
                "attn_q_norm",
                "attn_k_norm",
            ] {
                check(
                    &format!("blk.{i}.{name}.weight"),
                    &[if matches!(name, "attn_q_norm" | "attn_k_norm") {
                        128
                    } else {
                        H
                    }],
                )?;
            }
        }
        Ok(Self { local, max_ctx })
    }
    pub fn kv_bytes(&self, ctx: u32) -> Result<u64> {
        ensure!(
            ctx > 0 && ctx <= self.max_ctx,
            "invalid Glimmer context length {ctx}"
        );
        Ok(self
            .local
            .iter()
            .map(|&local| u64::from(if local { ctx.min(WINDOW) } else { ctx }) * u64::from(KV) * 4)
            .sum())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "requires GLIMMER pointing at official INT4 Q4_K GGUF"]
    fn glimmer_layout() -> anyhow::Result<()> {
        let mut g = gguf::Gguf::open(std::path::Path::new(&std::env::var("GLIMMER")?))?;
        let cfg = GlimmerConfig::from_gguf(&g)?;
        assert_eq!(cfg.kv_bytes(8192)?, 182 * 1024 * 1024);
        assert_eq!(cfg.kv_bytes(1024)?, 52 * 1024 * 1024);
        assert!(cfg.kv_bytes(0).is_err());
        assert!(cfg.kv_bytes(1_048_577).is_err());
        g.tensors[0].dims[0] += 1;
        assert!(GlimmerConfig::from_gguf(&g).is_err());
        Ok(())
    }
}
