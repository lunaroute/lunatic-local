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
    pub shard: usize,
}

pub struct Gguf {
    pub meta: Meta,
    pub tensors: Vec<TensorInfo>,
    pub vocab: Vocab,
    pub path: PathBuf,
    mmap: std::sync::Arc<memmap2::Mmap>,
    data_start: u64,
    extra_shards: Vec<(memmap2::Mmap, u64)>,
    shard_files: Vec<std::fs::File>,
}

/// Detect `<prefix>-00001-of-<NNNNN>.gguf` split GGUF paths and return all sibling shard paths `2..=N`.
pub fn sibling_split_shards(path: &Path) -> Vec<PathBuf> {
    let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
        return Vec::new();
    };
    let Some(stem) = fname.strip_suffix(".gguf") else {
        return Vec::new();
    };
    let Some((prefix, total_str)) = stem.rsplit_once("-00001-of-") else {
        return Vec::new();
    };
    if total_str.len() != 5 || !total_str.bytes().all(|b| b.is_ascii_digit()) {
        return Vec::new();
    }
    let Ok(total) = total_str.parse::<u32>() else {
        return Vec::new();
    };
    if total < 2 || total > 64 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for idx in 2..=total {
        let cand = path.with_file_name(format!("{prefix}-{idx:05}-of-{total:05}.gguf"));
        if cand.exists() {
            out.push(cand);
        }
    }
    out
}

#[cfg(unix)]
fn madvise_ple_random(mmap: &memmap2::Mmap, data_start: u64, tensors: &[TensorInfo]) {
    if let Some(ple) = tensors.iter().find(|t| t.name == "per_layer_token_embd.weight") {
        let byte_off = (data_start + ple.offset) as usize;
        let byte_end = byte_off.saturating_add(ple.nbytes as usize).min(mmap.len());
        if byte_off < byte_end {
            let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let page = if ps > 0 { ps as usize } else { 4096 };
            let aligned_start = byte_off & !(page - 1);
            let aligned_len = byte_end - aligned_start;
            unsafe {
                let _ = libc::madvise(
                    mmap.as_ptr().add(aligned_start) as *mut libc::c_void,
                    aligned_len,
                    libc::MADV_RANDOM,
                );
            }
        }
    }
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
            tensors.push(TensorInfo { name, dims, ty_raw, ty, offset, nbytes, shard: 0 });
        }

        let align = meta.get_u64("general.alignment").unwrap_or(32).max(1);
        let data_start = (r.pos as u64).div_ceil(align) * align;
        let vocab = Vocab::from_meta(&meta)?;

        // Disable wasteful OS sequential readahead on scattered 256-byte n-gram/PLE embedding rows (`MADV_RANDOM`).
        #[cfg(unix)]
        madvise_ple_random(&mmap, data_start, &tensors);

        // Merge any multi-shard split trunk GGUF siblings (`-00002-of-0000N.gguf .. -0000N-of-0000N.gguf`),
        // skipping `per_layer_token_embd.*` from secondary shards so `.qsc` sidecars stay compact while
        // `PleTable` reads `per_layer_token_embd.*` directly via `pread` from whichever shard holds it.
        let mut extra_shards = Vec::new();
        let mut shard_files = vec![file];
        for sib_path in sibling_split_shards(path) {
            let mut sf = std::fs::File::open(&sib_path)
                .map_err(|e| anyhow!("cannot open shard {}: {e}", sib_path.display()))?;
            let (_, s_tensors, s_data_start) = Self::read_header(&mut sf)?;
            let has_non_ple = s_tensors.iter().any(|t| !t.name.starts_with("per_layer_token_embd."));
            if !has_non_ple {
                continue;
            }
            let smmap = unsafe { memmap2::Mmap::map(&sf)? };
            shard_files.push(sf);
            #[cfg(unix)]
            madvise_ple_random(&smmap, s_data_start, &s_tensors);
            let shard_idx = extra_shards.len() + 1;
            extra_shards.push((smmap, s_data_start));
            for mut t in s_tensors {
                if t.name.starts_with("per_layer_token_embd.") {
                    continue;
                }
                t.shard = shard_idx;
                tensors.push(t);
            }
        }

        Ok(Gguf { meta, tensors, vocab, path: path.to_path_buf(), mmap: mmap.into(), data_start, extra_shards, shard_files })
    }

    pub fn open_header_only(path: &Path) -> Result<(Meta, Vec<TensorInfo>, u64)> {
        let mut file = std::fs::File::open(path)
            .map_err(|e| anyhow!("cannot open {}: {e}", path.display()))?;
        Self::read_header(&mut file)
    }

    /// Descriptors for the actual mappings, in tensor shard order. Use positional reads.
    pub fn shard_files(&self) -> &[std::fs::File] {
        &self.shard_files
    }

    fn read_header(file: &mut std::fs::File) -> Result<(Meta, Vec<TensorInfo>, u64)> {
        use std::io::Read;
        // Header for shard-2 PLE files is a few KiB; grow geometrically if larger.
        let mut cap = 64 * 1024usize;
        let file_len = file.metadata()?.len() as usize;
        loop {
            let to_read = cap.min(file_len);
            let mut buf = vec![0u8; to_read];
            use std::io::Seek;
            file.seek(std::io::SeekFrom::Start(0))?;
            file.read_exact(&mut buf)?;
            let mut r = Reader::new(&buf);
            let parsed = (|| -> Result<(Meta, Vec<TensorInfo>, u64)> {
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
                    tensors.push(TensorInfo { name, dims, ty_raw, ty, offset, nbytes, shard: 0 });
                }
                let align = meta.get_u64("general.alignment").unwrap_or(32).max(1);
                let data_start = (r.pos as u64).div_ceil(align) * align;
                Ok((meta, tensors, data_start))
            })();
            match parsed {
                Ok(v) => return Ok(v),
                Err(e) if to_read < file_len && e.to_string().contains("truncated GGUF") => {
                    cap = (cap * 4).min(file_len);
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// Drop tokenizer arrays parsed into GGUF metadata and `Vocab` once `Tokenizer` has built
    /// its own tables. Qwen35Metal keeps `Gguf` for runtime metadata only and never reads them.
    pub fn strip_tokenizer_metadata(&mut self) {
        for key in [
            "tokenizer.ggml.tokens",
            "tokenizer.ggml.merges",
            "tokenizer.ggml.scores",
            "tokenizer.ggml.token_type",
        ] {
            self.meta.map.remove(key);
        }
        self.vocab.tokens = Vec::new();
        self.vocab.merges = Vec::new();
        self.vocab.scores = Vec::new();
    }

    pub fn advise_dontneed(&self) {
        unsafe {
            libc::madvise(
                self.mmap.as_ptr() as *mut libc::c_void,
                self.mmap.len(),
                libc::MADV_DONTNEED,
            );
            for (smmap, _) in &self.extra_shards {
                libc::madvise(
                    smmap.as_ptr() as *mut libc::c_void,
                    smmap.len(),
                    libc::MADV_DONTNEED,
                );
            }
        }
    }

    /// Ask the OS to start reading a tensor's pages in the background. Best effort.
    pub fn advise_willneed(&self, name: &str) {
        let Ok(bytes) = self.tensor_bytes(name) else { return };
        let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) }.max(4096) as usize;
        let skew = bytes.as_ptr() as usize % page;
        unsafe {
            libc::madvise(bytes.as_ptr().sub(skew) as *mut libc::c_void, bytes.len() + skew, libc::MADV_WILLNEED);
        }
    }

    /// Retain the original mapping for zero-copy GPU imports of unsharded weights.
    pub fn primary_mapping(&self) -> (std::sync::Arc<memmap2::Mmap>, u64) {
        (self.mmap.clone(), self.data_start)
    }

    /// All shard paths in shard-index order (`0 = primary`, `1.. = extra_shards`).
    pub fn all_shard_paths(&self) -> Vec<PathBuf> {
        let mut out = vec![self.path.clone()];
        for sib in sibling_split_shards(&self.path) {
            if let Ok((_, s_tensors, _)) = Self::open_header_only(&sib) {
                if s_tensors.iter().any(|t| !t.name.starts_with("per_layer_token_embd.")) {
                    out.push(sib);
                }
            }
        }
        out
    }

    /// Return `(shard_index, absolute_file_byte_offset, byte_len)` for direct `F_NOCACHE` `pread` streaming.
    pub fn tensor_file_location(&self, name: &str) -> Result<(usize, u64, u64)> {
        let t = self
            .tensors
            .iter()
            .find(|t| t.name == name)
            .ok_or_else(|| anyhow!("no tensor named {name}"))?;
        let ds = if t.shard == 0 {
            self.data_start
        } else {
            self.extra_shards
                .get(t.shard - 1)
                .ok_or_else(|| anyhow!("invalid shard {} for {name}", t.shard))?
                .1
        };
        Ok((t.shard, ds + t.offset, t.nbytes))
    }

    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let t = self.tensors.iter().find(|t| t.name == name)
            .ok_or_else(|| anyhow!("no tensor named {name}"))?;
        if t.ty.is_none() {
            bail!("tensor {name} has unsupported type id {}", t.ty_raw);
        }
        let (mm, ds) = if t.shard == 0 {
            (self.mmap.as_ref(), self.data_start)
        } else {
            let (smm, sds) = &self.extra_shards[t.shard - 1];
            (smm, *sds)
        };
        let start = (ds + t.offset) as usize;
        let end = start + t.nbytes as usize;
        if end > mm.len() { bail!("tensor {name} runs past end of file"); }
        Ok(&mm[start..end])
    }
}
