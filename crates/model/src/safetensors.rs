//! Zero-copy mmap safetensors reader for HuggingFace checkpoints (`CohereAsrV2`, etc.).

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bf16,
    F16,
    F32,
    I64,
    U8,
    I8,
    I32,
    U32,
    Bool,
}

impl Dtype {
    pub fn from_header(s: &str) -> Option<Self> {
        match s {
            "BF16" => Some(Self::Bf16),
            "F16" => Some(Self::F16),
            "F32" => Some(Self::F32),
            "I64" => Some(Self::I64),
            "U8" => Some(Self::U8),
            "I8" => Some(Self::I8),
            "I32" => Some(Self::I32),
            "U32" => Some(Self::U32),
            "BOOL" => Some(Self::Bool),
            _ => None,
        }
    }

    pub fn size_bytes(self) -> usize {
        match self {
            Self::Bf16 | Self::F16 => 2,
            Self::F32 | Self::I32 | Self::U32 => 4,
            Self::I64 => 8,
            Self::U8 | Self::I8 | Self::Bool => 1,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorView {
    pub file: usize,
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub start: usize,
    pub end: usize,
}

pub struct Safetensors {
    maps: Vec<Mmap>,
    #[cfg(feature = "vulkan")]
    pub(crate) source_stamp: Option<Vec<u8>>,
    index: HashMap<String, TensorView>,
}

impl Safetensors {
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let idx_path = dir.join("model.safetensors.index.json");
        let files: Vec<PathBuf> = if idx_path.is_file() {
            let txt = std::fs::read_to_string(&idx_path)
                .with_context(|| format!("read {}", idx_path.display()))?;
            let root: serde_json::Value =
                serde_json::from_str(&txt).context("parse model.safetensors.index.json")?;
            let wmap = root
                .get("weight_map")
                .and_then(|v| v.as_object())
                .context("index.json missing weight_map")?;
            let mut uniq: Vec<String> =
                wmap.values().filter_map(|v| v.as_str().map(str::to_string)).collect();
            uniq.sort();
            uniq.dedup();
            if uniq.is_empty() {
                bail!("empty weight_map in {}", idx_path.display());
            }
            uniq.into_iter().map(|f| dir.join(f)).collect()
        } else if dir.join("model.safetensors").is_file() {
            vec![dir.join("model.safetensors")]
        } else if dir.join("model-00001-of-00001.safetensors").is_file() {
            vec![dir.join("model-00001-of-00001.safetensors")]
        } else {
            bail!("no model*.safetensors found in {}", dir.display());
        };
        Self::open_files(&files)
    }

    pub fn open_files(files: &[PathBuf]) -> Result<Self> {
        #[cfg(feature = "vulkan")]
        let mut source_stamp = Some(Vec::new());
        let mut maps = Vec::with_capacity(files.len());
        let mut index = HashMap::new();
        for (fi, path) in files.iter().enumerate() {
            let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
            #[cfg(feature = "vulkan")]
            if let Some(stamp) = &mut source_stamp {
                if crate::asr_cache::stamp_file(stamp, path, &f).is_err() {
                    source_stamp = None;
                }
            }
            let mmap = unsafe { Mmap::map(&f) }
                .with_context(|| format!("mmap {}", path.display()))?;
            if mmap.len() < 8 {
                bail!("truncated safetensors header in {}", path.display());
            }
            let hlen = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
            let data_off = 8usize
                .checked_add(hlen)
                .filter(|&e| e <= mmap.len())
                .with_context(|| format!("invalid header length in {}", path.display()))?;
            let hdr: serde_json::Value = serde_json::from_slice(&mmap[8..data_off])
                .with_context(|| format!("parse header JSON in {}", path.display()))?;
            let obj = hdr.as_object().context("safetensors header is not an object")?;
            for (name, val) in obj {
                if name == "__metadata__" {
                    continue;
                }
                let dtype_s = val
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .with_context(|| format!("missing dtype for {name}"))?;
                let Some(dtype) = Dtype::from_header(dtype_s) else {
                    continue;
                };
                let shape: Vec<usize> = val
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .with_context(|| format!("missing shape for {name}"))?
                    .iter()
                    .map(|d| d.as_u64().map(|x| x as usize).context("bad shape dim"))
                    .collect::<Result<_>>()?;
                let offs = val
                    .get("data_offsets")
                    .and_then(|v| v.as_array())
                    .filter(|a| a.len() == 2)
                    .with_context(|| format!("missing data_offsets for {name}"))?;
                let rel_start = offs[0].as_u64().context("bad start offset")? as usize;
                let rel_end = offs[1].as_u64().context("bad end offset")? as usize;
                let start = data_off.checked_add(rel_start).context("offset overflow")?;
                let end = data_off.checked_add(rel_end).context("offset overflow")?;
                if start > end || end > mmap.len() {
                    bail!("out-of-bounds tensor {name} in {}", path.display());
                }
                let expected = shape.iter().try_fold(dtype.size_bytes(), |acc, &d| acc.checked_mul(d))
                    .context("shape overflow")?;
                if end - start != expected {
                    bail!("size mismatch for {name}: file has {}, shape needs {expected}", end - start);
                }
                index.insert(name.clone(), TensorView { file: fi, dtype, shape, start, end });
            }
            maps.push(mmap);
        }
        Ok(Self {
            maps, index,
            #[cfg(feature = "vulkan")]
            source_stamp,
        })
    }

    pub fn view(&self, name: &str) -> Result<&TensorView> {
        self.index.get(name).with_context(|| format!("missing tensor {name}"))
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn raw(&self, name: &str) -> Result<(&TensorView, &[u8])> {
        let v = self.view(name)?;
        Ok((v, &self.maps[v.file][v.start..v.end]))
    }

    /// Borrow native, aligned F32 weights directly from the mapping. Unaligned
    /// tensors and other dtypes still use the portable conversion path.
    pub fn f32_weights(&self, name: &str) -> Result<std::borrow::Cow<'_, [f32]>> {
        let (v, bytes) = self.raw(name)?;
        if cfg!(target_endian = "little") && v.dtype == Dtype::F32 {
            if let Ok(slice) = bytemuck::try_cast_slice(bytes) {
                return Ok(std::borrow::Cow::Borrowed(slice));
            }
        }
        Ok(std::borrow::Cow::Owned(self.read_f32(name)?))
    }

    /// Assemble fused QKV and gate/up weights directly in the destination.
    pub fn concat_f32(&self, names: &[String]) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.concat_f32_into(names, &mut out)?;
        Ok(out)
    }

    /// Reuse the same conversion buffer across successive encoder matrices.
    pub(crate) fn concat_f32_into(&self, names: &[String], out: &mut Vec<f32>) -> Result<()> {
        let len = names.iter().try_fold(0usize, |n, name| -> Result<_> {
            let v = self.view(name)?;
            n.checked_add((v.end - v.start) / v.dtype.size_bytes()).context("concat size overflow")
        })?;
        out.clear();
        out.reserve(len);
        for name in names {
            self.append_f32(name, out)?;
        }
        Ok(())
    }

    /// Read any BF16 / F16 / F32 tensor into a contiguous `Vec<f32>`.
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>> {
        let mut out = Vec::new();
        self.append_f32(name, &mut out)?;
        Ok(out)
    }

    fn append_f32(&self, name: &str, out: &mut Vec<f32>) -> Result<()> {
        let (v, bytes) = self.raw(name)?;
        match v.dtype {
            Dtype::F32 => out.extend(bytes.chunks_exact(4).map(|ch| f32::from_le_bytes(ch.try_into().unwrap()))),
            Dtype::Bf16 => out.extend(bytes.chunks_exact(2).map(|ch| bf16::from_le_bytes(ch.try_into().unwrap()).to_f32())),
            Dtype::F16 => out.extend(bytes.chunks_exact(2).map(|ch| f16::from_le_bytes(ch.try_into().unwrap()).to_f32())),
            other => bail!("tensor {name} has unsupported float dtype {other:?}"),
        }
        Ok(())
    }

    /// Read any BF16 / F16 / F32 tensor into a contiguous `Vec<u16>` (IEEE F16 bits).
    pub fn read_f16_bits(&self, name: &str) -> Result<Vec<u16>> {
        let (v, bytes) = self.raw(name)?;
        let n: usize = v.shape.iter().product();
        let mut out = Vec::with_capacity(n);
        match v.dtype {
            Dtype::F16 => {
                for ch in bytes.chunks_exact(2) {
                    out.push(u16::from_le_bytes(ch.try_into().unwrap()));
                }
            }
            Dtype::Bf16 => {
                for ch in bytes.chunks_exact(2) {
                    let x = bf16::from_le_bytes(ch.try_into().unwrap()).to_f32();
                    out.push(f16::from_f32(x).to_bits());
                }
            }
            Dtype::F32 => {
                for ch in bytes.chunks_exact(4) {
                    let x = f32::from_le_bytes(ch.try_into().unwrap());
                    out.push(f16::from_f32(x).to_bits());
                }
            }
            other => bail!("tensor {name} has unsupported float dtype {other:?}"),
        }
        Ok(out)
    }
}
