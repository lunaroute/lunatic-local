//! Strict bounds-checked zero-copy mmap safetensors reader & test writer for
//! HuggingFace and Mistral consolidated checkpoints (`CohereAsrV2`, `NemoChonk`, etc.).

use anyhow::{bail, Context, Result};
use half::{bf16, f16};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    Bf16,
    F32,
    F8E4M3,
    U8,
    I8,
    F8E5M2,
    F8E8M0,
    F16,
    I16,
    U16,
    I32,
    U32,
    I64,
    U64,
    F64,
    Bool,
}

const DTYPES: [(Dtype, &str, usize); 16] = [
    (Dtype::Bf16, "BF16", 16),
    (Dtype::F32, "F32", 32),
    (Dtype::F8E4M3, "F8_E4M3", 8),
    (Dtype::U8, "U8", 8),
    (Dtype::I8, "I8", 8),
    (Dtype::F8E5M2, "F8_E5M2", 8),
    (Dtype::F8E8M0, "F8_E8M0", 8),
    (Dtype::F16, "F16", 16),
    (Dtype::I16, "I16", 16),
    (Dtype::U16, "U16", 16),
    (Dtype::I32, "I32", 32),
    (Dtype::U32, "U32", 32),
    (Dtype::I64, "I64", 64),
    (Dtype::U64, "U64", 64),
    (Dtype::F64, "F64", 64),
    (Dtype::Bool, "BOOL", 8),
];

impl Dtype {
    pub fn from_header(s: &str) -> Option<Self> {
        DTYPES.iter().find(|(_, n, _)| *n == s).map(|(d, _, _)| *d)
    }

    pub fn size_bytes(self) -> usize {
        DTYPES.iter().find(|(d, _, _)| *d == self).map(|(_, _, b)| *b / 8).unwrap_or(0)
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
    paths: Vec<PathBuf>,
    maps: Vec<Mmap>,
    pub(crate) source_stamp: Option<Vec<u8>>,
    index: HashMap<String, TensorView>,
}

impl Safetensors {
    /// Open a model directory: resolves `model.safetensors.index.json` /
    /// `consolidated.safetensors.index.json` if present, else single-file
    /// `{model,consolidated}[-00001-of-00001].safetensors`.
    pub fn open_dir(dir: &Path) -> Result<Self> {
        let model_idx = dir.join("model.safetensors.index.json");
        let cons_idx = dir.join("consolidated.safetensors.index.json");
        let idx_path = if model_idx.is_file() {
            Some(model_idx)
        } else if cons_idx.is_file() {
            Some(cons_idx)
        } else {
            None
        };
        let files: Vec<PathBuf> = if let Some(idx_path) = idx_path {
            let txt = std::fs::read_to_string(&idx_path)
                .with_context(|| format!("read {}", idx_path.display()))?;
            let root: serde_json::Value =
                serde_json::from_str(&txt).context("parse safetensors index.json")?;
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
        } else if dir.join("model-00001-of-00001.safetensors").is_file() {
            vec![dir.join("model-00001-of-00001.safetensors")]
        } else if dir.join("model.safetensors").is_file() {
            vec![dir.join("model.safetensors")]
        } else if dir.join("consolidated-00001-of-00001.safetensors").is_file() {
            vec![dir.join("consolidated-00001-of-00001.safetensors")]
        } else if dir.join("consolidated.safetensors").is_file() {
            vec![dir.join("consolidated.safetensors")]
        } else {
            bail!("no {{model,consolidated}}*.safetensors found in {}", dir.display());
        };
        Self::open_files(&files)
    }

    pub fn open_file(path: &Path) -> Result<Self> {
        Self::open_files(&[path.to_path_buf()])
    }

    pub fn open_files(files: &[PathBuf]) -> Result<Self> {
        let mut source_stamp = Some(Vec::new());
        let mut maps = Vec::with_capacity(files.len());
        let mut index = HashMap::new();
        for (fi, path) in files.iter().enumerate() {
            let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
            if let Some(stamp) = &mut source_stamp {
                if crate::asr_cache::stamp_file(stamp, path, &f).is_err() {
                    source_stamp = None;
                }
            }
            let mmap = unsafe { Mmap::map(&f) }
                .with_context(|| format!("mmap {}", path.display()))?;
            if mmap.len() < 8 {
                bail!("{}: truncated safetensors (< 8 bytes)", path.display());
            }
            let hdr_len_u64 = u64::from_le_bytes(mmap[0..8].try_into().unwrap());
            let hdr_len = usize::try_from(hdr_len_u64).context("header length overflow")?;
            let data_off = 8usize
                .checked_add(hdr_len)
                .filter(|&e| e <= mmap.len())
                .with_context(|| {
                    format!(
                        "{}: header length {hdr_len} exceeds file size {}",
                        path.display(),
                        mmap.len()
                    )
                })?;
            let hdr: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&mmap[8..data_off])
                    .with_context(|| format!("{}: invalid JSON header", path.display()))?;
            for (name, val) in hdr {
                if name == "__metadata__" {
                    continue;
                }
                let obj = val
                    .as_object()
                    .with_context(|| format!("{name}: entry not object"))?;
                let dtype_s = obj
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .with_context(|| format!("{name}: missing dtype"))?;
                let dtype = Dtype::from_header(dtype_s)
                    .with_context(|| format!("{name}: unsupported dtype {dtype_s}"))?;
                let shape_arr = obj
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .with_context(|| format!("{name}: missing shape"))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                let mut elems = 1usize;
                for dim in shape_arr {
                    let d = dim
                        .as_u64()
                        .with_context(|| format!("{name}: invalid dim"))? as usize;
                    elems = elems
                        .checked_mul(d)
                        .with_context(|| format!("{name}: shape product overflow"))?;
                    shape.push(d);
                }
                let want_bytes = elems
                    .checked_mul(dtype.size_bytes())
                    .with_context(|| format!("{name}: byte size overflow"))?;
                let offs = obj
                    .get("data_offsets")
                    .and_then(|v| v.as_array())
                    .filter(|a| a.len() == 2)
                    .with_context(|| format!("{name}: invalid data_offsets"))?;
                let rel_start = offs[0]
                    .as_u64()
                    .with_context(|| format!("{name}: bad start"))? as usize;
                let rel_end = offs[1]
                    .as_u64()
                    .with_context(|| format!("{name}: bad end"))? as usize;
                if rel_end < rel_start || rel_end - rel_start != want_bytes {
                    bail!("{name}: data_offsets [{rel_start}, {rel_end}) != expected {want_bytes} bytes");
                }
                let start = data_off
                    .checked_add(rel_start)
                    .with_context(|| format!("{name}: offset overflow"))?;
                let end = data_off
                    .checked_add(rel_end)
                    .filter(|&e| e <= mmap.len())
                    .with_context(|| format!("{name}: data_offsets exceed file EOF ({})", mmap.len()))?;
                if index
                    .insert(name.clone(), TensorView { file: fi, dtype, shape, start, end })
                    .is_some()
                {
                    bail!("duplicate tensor {name} across safetensors shards");
                }
            }
            maps.push(mmap);
        }
        Ok(Self {
            paths: files.to_vec(),
            maps,
            source_stamp,
            index,
        })
    }

    /// Returns `(shard_path, file_byte_offset, byte_len)` for a tensor so callers can advise
    /// OS page-cache prefetch (`POSIX_FADV_WILLNEED`) strictly on the tensor's own file range.
    pub fn tensor_file_range(&self, name: &str) -> Option<(PathBuf, u64, u64)> {
        let e = self.index.get(name)?;
        Some((self.paths[e.file].clone(), e.start as u64, (e.end - e.start) as u64))
    }

    /// Release interior OS page-cache pages of already-uploaded tensors whose names do not contain
    /// any of `keep_substrings`, keeping host-paged tables (e.g. 41 GiB `ple_embedding`) resident on 64 GB hosts.
    pub fn advise_dontneed_except(&self, keep_substrings: &[&str]) {
        for (name, e) in &self.index {
            if keep_substrings.iter().any(|k| name.contains(k)) {
                continue;
            }
            let lo = (e.start + 4095) & !4095;
            let hi = e.end & !4095;
            if hi > lo {
                let _ = unsafe {
                    self.maps[e.file].unchecked_advise_range(memmap2::UncheckedAdvice::DontNeed, lo, hi - lo)
                };
            }
        }
    }

    pub fn view(&self, name: &str) -> Result<&TensorView> {
        self.index.get(name).with_context(|| format!("missing tensor {name}"))
    }

    pub fn info(&self, name: &str) -> Option<&TensorView> {
        self.index.get(name)
    }

    pub fn contains(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn raw(&self, name: &str) -> Result<(&TensorView, &[u8])> {
        let v = self.view(name)?;
        Ok((v, &self.maps[v.file][v.start..v.end]))
    }

    pub fn get(&self, name: &str, want_dtype: Dtype, want_shape: &[usize]) -> Result<&[u8]> {
        let e = self.index.get(name).with_context(|| format!("missing tensor {name}"))?;
        if e.dtype != want_dtype {
            bail!("tensor {name}: expected dtype {want_dtype:?}, got {:?}", e.dtype);
        }
        if e.shape != want_shape {
            bail!("tensor {name}: expected shape {want_shape:?}, got {:?}", e.shape);
        }
        Ok(&self.maps[e.file][e.start..e.end])
    }

    pub fn get_any_dtype(&self, name: &str, want_shape: &[usize]) -> Result<(Dtype, &[u8])> {
        let e = self.index.get(name).with_context(|| format!("missing tensor {name}"))?;
        if e.shape != want_shape {
            bail!("tensor {name}: expected shape {want_shape:?}, got {:?}", e.shape);
        }
        Ok((e.dtype, &self.maps[e.file][e.start..e.end]))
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

/// Write `(name, dtype_str, shape, bytes)` tensors to a safetensors file (for synthetic tests).
pub fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], &[u8])]) -> Result<()> {
    let mut header = serde_json::Map::new();
    let mut off = 0usize;
    for (name, dtype, shape, bytes) in tensors {
        header.insert(
            (*name).to_string(),
            serde_json::json!({ "dtype": dtype, "shape": shape, "data_offsets": [off, off + bytes.len()] }),
        );
        off += bytes.len();
    }
    let mut h = serde_json::Value::Object(header).to_string().into_bytes();
    while !h.len().is_multiple_of(8) {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + off);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for (_, _, _, bytes) in tensors {
        out.extend_from_slice(bytes);
    }
    std::fs::write(path, out).with_context(|| format!("write {}", path.display()))
}
