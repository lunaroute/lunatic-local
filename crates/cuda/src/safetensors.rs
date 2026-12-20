//! Strict bounds-checked zero-copy safetensors mmap reader & test writer.

use anyhow::{bail, Context, Result};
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
            let txt = std::fs::read_to_string(&idx_path).with_context(|| format!("read {}", idx_path.display()))?;
            let root: serde_json::Value = serde_json::from_str(&txt).context("parse safetensors index.json")?;
            let wmap = root
                .get("weight_map")
                .and_then(|v| v.as_object())
                .context("index.json missing weight_map")?;
            let mut uniq: Vec<String> = wmap.values().filter_map(|v| v.as_str().map(str::to_string)).collect();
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

    fn open_files(paths: &[PathBuf]) -> Result<Self> {
        let mut maps = Vec::with_capacity(paths.len());
        let mut index = HashMap::new();

        for (fi, path) in paths.iter().enumerate() {
            let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
            let map = unsafe { Mmap::map(&f) }.with_context(|| format!("mmap {}", path.display()))?;
            if map.len() < 8 {
                bail!("{}: truncated safetensors (< 8 bytes)", path.display());
            }
            let hdr_len_u64 = u64::from_le_bytes(map[..8].try_into().unwrap());
            let hdr_len = usize::try_from(hdr_len_u64).context("header length overflow")?;
            let data_base = 8usize
                .checked_add(hdr_len)
                .filter(|&b| b <= map.len())
                .with_context(|| format!("{}: header length {hdr_len} exceeds file size {}", path.display(), map.len()))?;

            let hdr_obj: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&map[8..data_base]).with_context(|| format!("{}: invalid JSON header", path.display()))?;

            for (name, val) in hdr_obj {
                if name == "__metadata__" {
                    continue;
                }
                let obj = val.as_object().with_context(|| format!("{name}: entry not object"))?;
                let dt_str = obj.get("dtype").and_then(|v| v.as_str()).with_context(|| format!("{name}: missing dtype"))?;
                let dtype = Dtype::from_header(dt_str).with_context(|| format!("{name}: unsupported dtype {dt_str:?}"))?;
                let shape_arr = obj.get("shape").and_then(|v| v.as_array()).with_context(|| format!("{name}: missing shape"))?;
                let mut shape = Vec::with_capacity(shape_arr.len());
                let mut elems = 1usize;
                for dim in shape_arr {
                    let d = dim.as_u64().with_context(|| format!("{name}: invalid dim"))? as usize;
                    elems = elems.checked_mul(d).with_context(|| format!("{name}: shape product overflow"))?;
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
                let rel_start = offs[0].as_u64().with_context(|| format!("{name}: bad start"))? as usize;
                let rel_end = offs[1].as_u64().with_context(|| format!("{name}: bad end"))? as usize;
                if rel_end < rel_start || rel_end - rel_start != want_bytes {
                    bail!("{name}: data_offsets [{rel_start}, {rel_end}) != expected {want_bytes} bytes");
                }
                let start = data_base
                    .checked_add(rel_start)
                    .with_context(|| format!("{name}: offset overflow"))?;
                let end = data_base
                    .checked_add(rel_end)
                    .filter(|&e| e <= map.len())
                    .with_context(|| format!("{name}: data_offsets exceed file EOF ({})", map.len()))?;

                if index.insert(name.clone(), TensorView { file: fi, dtype, shape, start, end }).is_some() {
                    bail!("duplicate tensor {name} across safetensors shards");
                }
            }
            maps.push(map);
        }
        Ok(Self {
            paths: paths.to_vec(),
            maps,
            index,
        })
    }

    /// Returns `(shard_path, file_byte_offset, byte_len)` for a tensor so callers can advise
    /// OS page-cache prefetch (`POSIX_FADV_WILLNEED`) strictly on the tensor's own file range.
    pub fn tensor_file_range(&self, name: &str) -> Option<(PathBuf, u64, u64)> {
        let e = self.index.get(name)?;
        Some((self.paths[e.file].clone(), e.start as u64, (e.end - e.start) as u64))
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    pub fn info(&self, name: &str) -> Option<&TensorView> {
        self.index.get(name)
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
