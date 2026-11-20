//! GGUF container: mmap, metadata, tensor index, vocab.

mod meta;
mod types;
mod vocab;

pub use meta::{Meta, Value};
pub use types::GgufType;
pub use vocab::Vocab;

use anyhow::{anyhow, bail, Result};
use std::path::{Path, PathBuf};

pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty_raw: u32,
    /// `None` when the file uses a ggml type this build cannot decode.
    pub ty: Option<GgufType>,
    pub offset: u64,
    pub nbytes: u64,
}

pub struct Gguf {
    pub meta: Meta,
    pub tensors: Vec<TensorInfo>,
    pub vocab: Vocab,
    pub path: PathBuf,
    mmap: memmap2::Mmap,
    data_start: u64,
}

pub(crate) struct Reader<'a> {
    data: &'a [u8],
    pub(crate) pos: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self { Reader { data, pos: 0 } }

    pub(crate) fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.pos + n > self.data.len() {
            bail!("truncated GGUF at offset {}", self.pos);
        }
        let s = &self.data[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }

    pub(crate) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.bytes(2)?.try_into().unwrap()))
    }

    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.bytes(4)?.try_into().unwrap()))
    }

    pub(crate) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    pub(crate) fn string(&mut self) -> Result<String> {
        let n = self.u64()? as usize;
        let raw = self.bytes(n)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .map_err(|e| anyhow!("cannot open {}: {e}", path.display()))?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let mut r = Reader::new(&mmap);

        let magic = r.u32()?;
        if magic != 0x4655_4747 { bail!("not a GGUF file (magic {magic:#x})"); }
        let version = r.u32()?;
        if version != 3 { bail!("unsupported GGUF version {version} (this build reads 3)"); }

        let n_tensors = r.u64()?;
        let n_kv = r.u64()?;

        let mut map = std::collections::HashMap::with_capacity(n_kv as usize);
        for _ in 0..n_kv {
            let k = r.string()?;
            let v = meta::read_value(&mut r)?;
            map.insert(k, v);
        }
        let meta = Meta { map };

        let mut tensors = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = r.string()?;
            let nd = r.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd { dims.push(r.u64()?); }
            let ty_raw = r.u32()?;
            let offset = r.u64()?;
            let ty = GgufType::from_u32(ty_raw);
            let nbytes = ty.map(|t| t.nbytes(&dims)).unwrap_or(0);
            tensors.push(TensorInfo { name, dims, ty_raw, ty, offset, nbytes });
        }

        let align = meta.get_u64("general.alignment").unwrap_or(32).max(1);
        let data_start = (r.pos as u64).div_ceil(align) * align;
        let vocab = Vocab::from_meta(&meta)?;

        Ok(Gguf { meta, tensors, vocab, path: path.to_path_buf(), mmap, data_start })
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.tensors.iter().find(|t| t.name == name)
            .ok_or_else(|| anyhow!("no tensor named {name}"))?;
        if t.ty.is_none() {
            bail!("tensor {name} has unsupported type id {}", t.ty_raw);
        }
        let start = (self.data_start + t.offset) as usize;
        let end = start + t.nbytes as usize;
        if end > self.mmap.len() { bail!("tensor {name} runs past end of file"); }
        Ok(&self.mmap[start..end])
    }
}
