//! Strict per-tensor checkpoint manifest validator and weight loader for Qwen3-TTS-12Hz.
//!
//! Validates raw safetensors headers directly (so unknown/MLX-packed dtypes like `U32`
//! quantized `.scales`/`.biases` fail with a clear diagnostic instead of being silently
//! skipped by `Safetensors::open_dir`), supports both standard HuggingFace PyTorch conv
//! layout `[out, in, k]` and MLX `[out, k, in]` layout per tensor, and canonicalizes:
//! - Linear weights: `[out, in]` (F32 in CPU oracle)
//! - Conv1d weights: `[out, in, k]`
//! - ConvTranspose1d weights: `[in, out, k]`
//! - RVQ codebooks: materialized as `embedding_sum / cluster_usage.clamp_min(1e-5)`
//! - SnakeBeta: precomputed `exp_alpha = exp(alpha)` and `inv_beta = 1 / (exp(beta) + 1e-9)`

use super::config::{Qwen3TtsConfig, TtsModelType};
use crate::safetensors::{Dtype, Safetensors};
use anyhow::{bail, ensure, Context, Result};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

/// Pre-check raw safetensors JSON headers in `dir` to reject unsupported/MLX-packed
/// quantized checkpoints (e.g. `U32` `.scales`/`.biases`) with an explicit error.
fn validate_safetensors_headers(dir: &Path, label: &str) -> Result<Vec<PathBuf>> {
    let idx_path = dir.join("model.safetensors.index.json");
    let files: Vec<PathBuf> = if idx_path.is_file() {
        let raw = std::fs::read_to_string(&idx_path)
            .with_context(|| format!("read {}", idx_path.display()))?;
        let val: serde_json::Value =
            serde_json::from_str(&raw).context("parse model.safetensors.index.json")?;
        let wmap = val
            .get("weight_map")
            .and_then(|v| v.as_object())
            .context("index.json missing weight_map")?;
        let mut uniq: Vec<String> = wmap
            .values()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect();
        uniq.sort();
        uniq.dedup();
        ensure!(!uniq.is_empty(), "empty weight_map in {}", idx_path.display());
        uniq.into_iter().map(|f| dir.join(f)).collect()
    } else if dir.join("model-00001-of-00001.safetensors").is_file() {
        vec![dir.join("model-00001-of-00001.safetensors")]
    } else if dir.join("model.safetensors").is_file() {
        vec![dir.join("model.safetensors")]
    } else {
        bail!("no model*.safetensors found in {} ({label})", dir.display());
    };

    for path in &files {
        let mut f = File::open(path).with_context(|| format!("open {}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf)
            .with_context(|| format!("read header length in {}", path.display()))?;
        let hlen = u64::from_le_bytes(len_buf) as usize;
        ensure!(hlen > 0 && hlen <= 64 * 1024 * 1024, "invalid safetensors header length {hlen} in {}", path.display());
        let mut hdr = vec![0u8; hlen];
        f.read_exact(&mut hdr)
            .with_context(|| format!("read header bytes in {}", path.display()))?;
        let obj: serde_json::Value =
            serde_json::from_slice(&hdr).with_context(|| format!("parse header JSON in {}", path.display()))?;
        let map = obj.as_object().context("safetensors header must be JSON object")?;
        for (k, v) in map {
            if k == "__metadata__" {
                continue;
            }
            if k.ends_with(".scales") || k.ends_with(".biases") {
                bail!(
                    "unsupported MLX pre-quantized Qwen3-TTS checkpoint ({k} in {}); \
                     use standard Hugging Face BF16/F16/F32 safetensors",
                    path.display()
                );
            }
            let dtype = v.get("dtype").and_then(|d| d.as_str()).unwrap_or("");
            if !matches!(dtype, "BF16" | "F16" | "F32") {
                bail!(
                    "unsupported tensor dtype '{dtype}' for '{k}' in {} \
                     (expected BF16, F16, or F32)",
                    path.display()
                );
            }
        }
    }
    Ok(files)
}

pub(crate) fn open_validated_roots(dir: &Path) -> Result<(Safetensors, Safetensors)> {
    validate_safetensors_headers(dir, "root")?;
    let tok_dir = dir.join("speech_tokenizer");
    ensure!(tok_dir.is_dir(), "missing speech_tokenizer directory in {}", dir.display());
    validate_safetensors_headers(&tok_dir, "speech_tokenizer")?;
    let root_st = Safetensors::open_dir(dir)?;
    let tok_st = Safetensors::open_dir(&tok_dir)?;
    Ok((root_st, tok_st))
}

fn require_tensor(st: &Safetensors, name: &str) -> Result<(Vec<usize>, Dtype)> {
    let view = st
        .view(name)
        .with_context(|| format!("missing required Qwen3-TTS tensor '{name}'"))?;
    ensure!(
        matches!(view.dtype, Dtype::Bf16 | Dtype::F16 | Dtype::F32),
        "unsupported dtype {:?} for '{name}'",
        view.dtype
    );
    Ok((view.shape.clone(), view.dtype))
}

pub(crate) fn load_f32_exact(st: &Safetensors, name: &str, expected: &[usize]) -> Result<Vec<f32>> {
    let (shape, _) = require_tensor(st, name)?;
    ensure!(
        shape == expected,
        "tensor '{name}' shape mismatch: got {shape:?}, expected {expected:?}"
    );
    st.read_f32(name)
}

pub(crate) fn load_f32_1d(st: &Safetensors, name: &str, len: usize) -> Result<Vec<f32>> {
    load_f32_exact(st, name, &[len])
}

pub(crate) fn load_f32_2d(st: &Safetensors, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>> {
    load_f32_exact(st, name, &[rows, cols])
}

/// Load a Conv1d weight and canonicalize into PyTorch layout `[out_c, in_c, k]`.
/// Accepts either `[out_c, in_c, k]` (HF PyTorch) or `[out_c, k, in_c]` (MLX).
pub(crate) fn load_conv1d_oik(
    st: &Safetensors,
    name: &str,
    out_c: usize,
    in_c: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let (shape, _) = require_tensor(st, name)?;
    let data = st.read_f32(name)?;
    if shape == [out_c, in_c, k] {
        Ok(data)
    } else if shape == [out_c, k, in_c] {
        // Transpose [out, k, in] -> [out, in, k]
        let mut out = vec![0.0f32; out_c * in_c * k];
        for o in 0..out_c {
            for ki in 0..k {
                for ic in 0..in_c {
                    out[(o * in_c + ic) * k + ki] = data[(o * k + ki) * in_c + ic];
                }
            }
        }
        Ok(out)
    } else {
        bail!(
            "conv1d tensor '{name}' shape mismatch: got {shape:?}, expected [{out_c}, {in_c}, {k}] (PyTorch) or [{out_c}, {k}, {in_c}] (MLX)"
        )
    }
}

/// Load a ConvTranspose1d weight and canonicalize into PyTorch layout `[in_c, out_c, k]`.
/// Accepts either `[in_c, out_c, k]` (HF PyTorch) or `[out_c, k, in_c]` (MLX).
pub(crate) fn load_conv_t1d_iok(
    st: &Safetensors,
    name: &str,
    in_c: usize,
    out_c: usize,
    k: usize,
) -> Result<Vec<f32>> {
    let (shape, _) = require_tensor(st, name)?;
    let data = st.read_f32(name)?;
    if shape == [in_c, out_c, k] {
        Ok(data)
    } else if shape == [out_c, k, in_c] {
        // Transpose [out, k, in] -> [in, out, k]
        let mut out = vec![0.0f32; in_c * out_c * k];
        for o in 0..out_c {
            for ki in 0..k {
                for ic in 0..in_c {
                    out[(ic * out_c + o) * k + ki] = data[(o * k + ki) * in_c + ic];
                }
            }
        }
        Ok(out)
    } else {
        bail!(
            "conv_transpose1d tensor '{name}' shape mismatch: got {shape:?}, expected [{in_c}, {out_c}, {k}] (PyTorch) or [{out_c}, {k}, {in_c}] (MLX)"
        )
    }
}

/// Validate a 1D optional bias tensor (if absent, returns zeros).
pub(crate) fn load_optional_bias(st: &Safetensors, name: &str, len: usize) -> Result<Vec<f32>> {
    if st.contains(name) {
        load_f32_1d(st, name, len)
    } else {
        Ok(vec![0.0f32; len])
    }
}

/// Materialize an RVQ codebook `[bins, dim]` from `embedding_sum` / `cluster_usage.clamp_min(1e-5)`.
pub(crate) fn load_rvq_codebook(
    st: &Safetensors,
    base: &str,
    bins: usize,
    dim: usize,
) -> Result<Vec<f32>> {
    let sum_key = format!("{base}._codebook.embedding_sum");
    let use_key = format!("{base}._codebook.cluster_usage");
    let emb_sum = load_f32_2d(st, &sum_key, bins, dim)?;
    let usage = load_f32_1d(st, &use_key, bins)?;
    let mut out = vec![0.0f32; bins * dim];
    for b in 0..bins {
        let denom = usage[b].max(1e-5);
        let inv = 1.0 / denom;
        let src = &emb_sum[b * dim..(b + 1) * dim];
        let dst = &mut out[b * dim..(b + 1) * dim];
        for d in 0..dim {
            dst[d] = src[d] * inv;
        }
    }
    Ok(out)
}

#[derive(Clone)]
pub struct SnakeBetaParams {
    pub exp_alpha: Vec<f32>,
    pub inv_beta: Vec<f32>,
}

impl SnakeBetaParams {
    pub fn from_raw(alpha: Vec<f32>, beta: Vec<f32>) -> Self {
        let exp_alpha = alpha.into_iter().map(|a| a.exp()).collect();
        let inv_beta = beta.into_iter().map(|b| 1.0 / (b.exp() + 1e-9)).collect();
        Self { exp_alpha, inv_beta }
    }

    pub fn load(st: &Safetensors, prefix: &str, channels: usize) -> Result<Self> {
        let alpha = load_f32_1d(st, &format!("{prefix}.alpha"), channels)?;
        let beta = load_f32_1d(st, &format!("{prefix}.beta"), channels)?;
        Ok(Self::from_raw(alpha, beta))
    }
}

/// Canonical FP32 linear layer weights (`weight`: `[out_dim, in_dim]`, optional `bias`: `[out_dim]`).
#[derive(Clone)]
pub struct LinearF32 {
    pub weight: Vec<f32>,
    pub bias: Option<Vec<f32>>,
    pub in_dim: usize,
    pub out_dim: usize,
}

impl LinearF32 {
    pub fn load(st: &Safetensors, prefix: &str, in_dim: usize, out_dim: usize, has_bias: bool) -> Result<Self> {
        let weight = load_f32_2d(st, &format!("{prefix}.weight"), out_dim, in_dim)?;
        let bias = if has_bias {
            Some(load_f32_1d(st, &format!("{prefix}.bias"), out_dim)?)
        } else {
            None
        };
        Ok(Self { weight, bias, in_dim, out_dim })
    }

    #[inline]
    pub fn forward_vec(&self, x: &[f32], out: &mut [f32]) {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(out.len(), self.out_dim);
        for o in 0..self.out_dim {
            let row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
            let mut acc = self.bias.as_ref().map_or(0.0f32, |b| b[o]);
            for i in 0..self.in_dim {
                acc += row[i] * x[i];
            }
            out[o] = acc;
        }
    }

    pub fn forward_seq(&self, x: &[f32], seq_len: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; seq_len * self.out_dim];
        for t in 0..seq_len {
            self.forward_vec(
                &x[t * self.in_dim..(t + 1) * self.in_dim],
                &mut out[t * self.out_dim..(t + 1) * self.out_dim],
            );
        }
        out
    }
}

/// Canonical FP32 Conv1d weights (`weight`: `[out_c, in_c, k]`, `bias`: `[out_c]`).
#[derive(Clone)]
pub struct Conv1dF32 {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub in_c: usize,
    pub out_c: usize,
    pub k: usize,
    pub dilation: usize,
    pub groups: usize,
}

impl Conv1dF32 {
    pub fn load(
        st: &Safetensors,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        k: usize,
        dilation: usize,
        groups: usize,
    ) -> Result<Self> {
        let weight = load_conv1d_oik(st, &format!("{prefix}.weight"), out_c, in_c / groups, k)?;
        let bias = load_optional_bias(st, &format!("{prefix}.bias"), out_c)?;
        Ok(Self { weight, bias, in_c, out_c, k, dilation, groups })
    }
}

/// Canonical FP32 ConvTranspose1d weights (`weight`: `[in_c, out_c, k]`, `bias`: `[out_c]`).
#[derive(Clone)]
pub struct ConvT1dF32 {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub in_c: usize,
    pub out_c: usize,
    pub k: usize,
    pub stride: usize,
}

impl ConvT1dF32 {
    pub fn load(
        st: &Safetensors,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        k: usize,
        stride: usize,
    ) -> Result<Self> {
        let weight = load_conv_t1d_iok(st, &format!("{prefix}.weight"), in_c, out_c, k)?;
        let bias = load_optional_bias(st, &format!("{prefix}.bias"), out_c)?;
        Ok(Self { weight, bias, in_c, out_c, k, stride })
    }
}

/// Quick pre-flight check verifying `dir` contains a valid Qwen3-TTS checkpoint manifest.
pub fn validate_checkpoint_layout(dir: &Path, cfg: &Qwen3TtsConfig) -> Result<()> {
    let (root_st, tok_st) = open_validated_roots(dir)?;
    if cfg.model_type == TtsModelType::Base {
        ensure!(
            cfg.speaker_encoder.is_some()
                && root_st.contains("speaker_encoder.blocks.0.conv.weight"),
            "Base model missing speaker_encoder weights in {}",
            dir.display()
        );
    }
    ensure!(
        root_st.contains("talker.codec_head.weight")
            && tok_st.contains("decoder.decoder.0.conv.weight"),
        "checkpoint missing required talker or vocoder decoder weights in {}",
        dir.display()
    );
    Ok(())
}
