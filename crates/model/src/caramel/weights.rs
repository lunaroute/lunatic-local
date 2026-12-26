//! Zero-copy access to the Caramel-2 safetensors (BF16 model, F32 vocoder, voice prefixes).

use crate::safetensors::{Dtype, Safetensors};
use anyhow::{Context, Result};
use std::path::{Path, PathBuf};

/// A tensor borrowed from the mmap'd safetensors file.
pub struct TensorRef<'a> {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

impl<'a> TensorRef<'a> {
    pub fn len(&self) -> usize {
        self.shape.iter().product()
    }

    /// F32 values: borrowed when the tensor is 4-byte aligned, else copied.
    pub fn as_f32(&self) -> Result<std::borrow::Cow<'a, [f32]>> {
        if self.dtype != Dtype::F32 {
            anyhow::bail!("expected F32 tensor, got {:?}", self.dtype);
        }
        Ok(match bytemuck::try_cast_slice(self.bytes) {
            Ok(s) => std::borrow::Cow::Borrowed(s),
            Err(_) => std::borrow::Cow::Owned(self.bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()),
        })
    }

    pub fn as_bf16(&self) -> Result<&'a [u8]> {
        if self.dtype != Dtype::Bf16 {
            anyhow::bail!("expected BF16 tensor, got {:?}", self.dtype);
        }
        Ok(self.bytes)
    }
}

pub struct CaramelWeights {
    pub cfg: super::config::CaramelConfig,
    dir: PathBuf,
    model: Safetensors,
    vocoder: Safetensors,
    voices: Safetensors,
}

impl CaramelWeights {
    pub fn open(dir: &Path) -> Result<Self> {
        let cfg = super::config::CaramelConfig::from_dir(dir)?;
        let model = Safetensors::open_file(&dir.join("model.safetensors"))?;
        let vocoder = Safetensors::open_file(&dir.join("vocoder.safetensors"))?;
        let voices = Safetensors::open_file(&dir.join("voices.safetensors"))?;
        Ok(Self { cfg, dir: dir.to_path_buf(), model, vocoder, voices })
    }

    /// Look up a model tensor; `estimator.*` is the checkpoint's `feat_decoder.estimator.*`.
    pub fn tensor(&self, name: &str) -> Result<TensorRef<'_>> {
        let key = if name.starts_with("estimator.") { format!("feat_decoder.{name}") } else { name.to_string() };
        let (v, bytes) = self.model.raw(&key)?;
        Ok(TensorRef { dtype: v.dtype, shape: v.shape.clone(), bytes })
    }

    pub fn vocoder_tensor(&self, name: &str) -> Result<TensorRef<'_>> {
        let (v, bytes) = self.vocoder.raw(name)?;
        Ok(TensorRef { dtype: v.dtype, shape: v.shape.clone(), bytes })
    }

    pub fn voice_tensor(&self, voice: usize, part: &str) -> Result<TensorRef<'_>> {
        let name = format!("{}.{part}", super::CARAMEL_VOICES[voice]);
        let (v, bytes) = self.voices.raw(&name)?;
        Ok(TensorRef { dtype: v.dtype, shape: v.shape.clone(), bytes })
    }

    /// Voice prefix length in tokens (`bk` is `[layers, 1, 2, ref_len, 128]`).
    pub fn voice_len(&self, voice: usize) -> Result<usize> {
        Ok(self.voice_tensor(voice, "bk")?.shape[3])
    }

    /// `(path, offset, len)` of a model tensor inside its safetensors file, for GPU mmap import.
    pub fn file_range(&self, name: &str) -> Result<(PathBuf, u64, u64)> {
        let key = if name.starts_with("estimator.") { format!("feat_decoder.{name}") } else { name.to_string() };
        self.model.tensor_file_range(&key).with_context(|| format!("missing tensor {name}"))
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }
}
