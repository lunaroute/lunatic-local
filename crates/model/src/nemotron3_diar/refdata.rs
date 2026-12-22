//! Reader for reference arrays exported by `tools/diar_reference/export_raw.py`:
//! `index.json` maps name -> {dtype: "f32"|"i32", shape, file}; each file is the array in C order,
//! little-endian, no header.

use anyhow::{anyhow, bail, Context, Result};
use serde_json::Value;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

struct Entry {
    dtype: String,
    shape: Vec<usize>,
    file: String,
}

pub struct RefDir {
    dir: PathBuf,
    index: BTreeMap<String, Entry>,
}

impl RefDir {
    pub fn open(dir: &Path) -> Result<Self> {
        let p = dir.join("index.json");
        let txt = std::fs::read_to_string(&p).with_context(|| format!("read {}", p.display()))?;
        let root: Value = serde_json::from_str(&txt).with_context(|| format!("parse {}", p.display()))?;
        let map = root.as_object().ok_or_else(|| anyhow!("{}: not a JSON object", p.display()))?;
        let mut index = BTreeMap::new();
        for (name, e) in map {
            let dtype = e.get("dtype").and_then(Value::as_str).ok_or_else(|| anyhow!("{name}: missing dtype"))?;
            if dtype != "f32" && dtype != "i32" {
                bail!("{name}: unsupported dtype `{dtype}`");
            }
            let shape = e
                .get("shape")
                .and_then(Value::as_array)
                .ok_or_else(|| anyhow!("{name}: missing shape"))?
                .iter()
                .map(|d| d.as_u64().map(|d| d as usize).ok_or_else(|| anyhow!("{name}: bad shape entry")))
                .collect::<Result<Vec<_>>>()?;
            let file = e.get("file").and_then(Value::as_str).ok_or_else(|| anyhow!("{name}: missing file"))?;
            index.insert(name.clone(), Entry { dtype: dtype.into(), shape, file: file.into() });
        }
        Ok(Self { dir: dir.to_path_buf(), index })
    }

    pub fn has(&self, name: &str) -> bool {
        self.index.contains_key(name)
    }

    fn raw(&self, name: &str, dtype: &str) -> Result<(Vec<u8>, Vec<usize>)> {
        let e = self.index.get(name).ok_or_else(|| anyhow!("reference array `{name}` not in index.json"))?;
        if e.dtype != dtype {
            bail!("reference array `{name}` is {}, not {dtype}", e.dtype);
        }
        let p = self.dir.join(&e.file);
        let bytes = std::fs::read(&p).with_context(|| format!("read {}", p.display()))?;
        let want = e.shape.iter().product::<usize>() * 4;
        if bytes.len() != want {
            bail!("{}: {} bytes, expected {want} for shape {:?}", p.display(), bytes.len(), e.shape);
        }
        Ok((bytes, e.shape.clone()))
    }

    pub fn f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>)> {
        let (b, shape) = self.raw(name, "f32")?;
        Ok((b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(), shape))
    }

    pub fn i32(&self, name: &str) -> Result<(Vec<i32>, Vec<usize>)> {
        let (b, shape) = self.raw(name, "i32")?;
        Ok((b.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(), shape))
    }

    /// A single-element i32 array (shape `[]`) as i64.
    pub fn scalar(&self, name: &str) -> Result<i64> {
        let (v, shape) = self.i32(name)?;
        if v.len() != 1 {
            bail!("reference array `{name}` has shape {shape:?}, not a scalar");
        }
        Ok(v[0] as i64)
    }

    /// Number of recorded steps: the exported `num_steps` scalar, else the count of distinct
    /// `step<NNNNN>_` name prefixes.
    pub fn n_steps(&self) -> usize {
        if let Ok(n) = self.scalar("num_steps") {
            return n.max(0) as usize;
        }
        let prefixes: std::collections::BTreeSet<&str> = self
            .index
            .keys()
            .filter_map(|k| {
                let b = k.as_bytes();
                (k.starts_with("step") && b.len() > 9 && b[4..9].iter().all(u8::is_ascii_digit) && b[9] == b'_')
                    .then(|| &k[..9])
            })
            .collect();
        prefixes.len()
    }
}
