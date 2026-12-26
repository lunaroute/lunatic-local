//! Caramel-2 `config.json` and request planning (prefix/cap/cache lengths).

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct StackConfig {
    #[serde(default)]
    pub vocab_size: Option<usize>,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    /// `encoder` / `flow` omit it and share the backbone's KV head count.
    #[serde(default)]
    pub num_kv_heads: Option<usize>,
    pub head_dim: usize,
    /// `encoder` / `flow` omit it and share the backbone's epsilon.
    #[serde(default)]
    pub rms_eps: Option<f32>,
    #[serde(default)]
    pub rope_theta: f32,
    #[serde(default)]
    pub max_pos: usize,
    #[serde(default)]
    pub rope_orig_max_pos: usize,
    #[serde(default)]
    pub rope_short_factor: Vec<f32>,
    #[serde(default)]
    pub rope_long_factor: Vec<f32>,
    #[serde(default)]
    pub residual_layers: usize,
    #[serde(default)]
    pub residual_no_rope: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct CaramelConfig {
    pub sample_rate: u32,
    pub patch_size: usize,
    pub feat_dim: usize,
    pub max_length: usize,
    pub fsq_dim: usize,
    pub fsq_scale: f32,
    pub backbone: StackConfig,
    pub encoder: StackConfig,
    pub flow: StackConfig,
    pub vocoder_rates: [usize; 6],
}

impl CaramelConfig {
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let path = dir.join("config.json");
        let txt = std::fs::read_to_string(&path).with_context(|| format!("read {}", path.display()))?;
        let cfg: CaramelConfig = serde_json::from_str(&txt).with_context(|| format!("parse {}", path.display()))?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// The kernels assume the published geometry; anything else is refused rather than mis-run.
    fn validate(&self) -> Result<()> {
        anyhow::ensure!(self.backbone.residual_no_rope, "backbone.residual_no_rope must be true for this engine");
        anyhow::ensure!(self.backbone.hidden_size == 2048 && self.backbone.intermediate_size == 3072 && self.backbone.residual_layers == 4, "unsupported backbone sizes");
        anyhow::ensure!(self.backbone.num_layers == 14 && self.encoder.num_layers == 12 && self.flow.num_layers == 12, "unsupported layer counts ({}/{}/{})", self.backbone.num_layers, self.encoder.num_layers, self.flow.num_layers);
        anyhow::ensure!(self.vocoder_rates == [8, 6, 5, 2, 2, 2], "unsupported vocoder_rates {:?}", self.vocoder_rates);
        if self.backbone.max_pos > 0 && self.backbone.rope_orig_max_pos > 0 {
            anyhow::ensure!(self.backbone.max_pos == self.backbone.rope_orig_max_pos, "unsupported RoPE scaling: max_pos {} != rope_orig_max_pos {}", self.backbone.max_pos, self.backbone.rope_orig_max_pos);
        }
        anyhow::ensure!(self.fsq_dim == 512 && self.fsq_scale == 9.0, "unsupported FSQ ({} / {})", self.fsq_dim, self.fsq_scale);
        if self.sample_rate != 48_000 {
            bail!("unsupported sample_rate {} (expected 48000)", self.sample_rate);
        }
        if self.patch_size != 4 || self.feat_dim != 64 {
            bail!("unsupported patch_size {} / feat_dim {} (expected 4 / 64)", self.patch_size, self.feat_dim);
        }
        if self.max_length == 0 || !self.max_length.is_power_of_two() {
            bail!("max_length {} must be a positive power of two", self.max_length);
        }
        let backbone_kv = self.backbone.num_kv_heads.context("backbone.num_kv_heads is missing")?;
        self.backbone.rms_eps.context("backbone.rms_eps is missing")?;
        for (name, s, hidden, inter) in [("backbone", &self.backbone, 2048usize, 3072usize), ("encoder", &self.encoder, 1024, 4096), ("flow", &self.flow, 1024, 4096)] {
        anyhow::ensure!(s.hidden_size == hidden && s.intermediate_size == inter, "{name}: unsupported hidden/intermediate sizes");
            let kv = s.num_kv_heads.unwrap_or(backbone_kv);
            if s.num_heads != 16 || kv != 2 || s.head_dim != 128 {
                bail!("{name}: unsupported geometry num_heads {} num_kv_heads {kv} head_dim {} (expected 16 / 2 / 128)",
                      s.num_heads, s.head_dim);
            }
        }
        if self.backbone.residual_no_rope && self.backbone.rope_short_factor.len() != 64 {
            bail!("backbone.rope_short_factor must have 64 entries, has {}", self.backbone.rope_short_factor.len());
        }
        Ok(())
    }
}

impl CaramelConfig {
    /// RMSNorm epsilon for a stack (`encoder` and `flow` inherit the backbone's).
    pub fn eps(&self, s: &StackConfig) -> f32 {
        s.rms_eps.unwrap_or_else(|| self.backbone.rms_eps.unwrap_or(1e-5))
    }
}

/// Lengths for one request, mirroring `caramel.py`'s `_prepare_prefix`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Plan {
    /// Voice prefix frames plus text tokens.
    pub prefix_len: usize,
    /// Maximum patches the request may generate.
    pub cap: usize,
    /// KV cache length (power of two, at most `max_length`).
    pub cache_len: usize,
}

/// `requested_cap == 0` selects the model's automatic cap `min(4096, 6*(text_len-1)+10)`.
pub fn plan(text_len: usize, ref_len: usize, requested_cap: usize, max_length: usize) -> Result<Plan> {
    let prefix_len = ref_len.checked_add(text_len).context("prefix length overflow")?;
    let auto_cap = 6 * text_len.saturating_sub(1) + 10;
    let cap = if requested_cap > 0 { requested_cap.min(4096) } else { auto_cap.min(4096) };
    if prefix_len.saturating_add(4) > max_length {
        bail!("prompt is {prefix_len} tokens; Caramel-2's max_length is {max_length} (text plus voice prefix must leave room for at least one patch)");
    }
    let mut cache_len = 512usize;
    while cache_len < prefix_len.saturating_add(cap).saturating_add(4) {
        cache_len = cache_len.checked_mul(2).context("cache length overflow")?;
    }
    cache_len = cache_len.min(max_length);
    let cap = cap.min(cache_len - prefix_len - 1).max(1);
    Ok(Plan { prefix_len, cap, cache_len })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_caps_cache_at_max_length() {
        let p = plan(8100 - 61, 61, 0, 8192).unwrap();
        assert_eq!(p.cache_len, 8192);
        assert_eq!(p.cap, 8192 - 8100 - 1);
    }
}
