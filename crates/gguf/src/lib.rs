//! GGUF container: mmap, metadata, tensor index, vocab.

mod meta;
#[doc(hidden)]
pub mod test_writer;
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
    pos: usize,
}

#[derive(Debug)]
struct TruncatedGguf(usize);

impl std::fmt::Display for TruncatedGguf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "truncated GGUF at offset {}", self.0)
    }
}

impl std::error::Error for TruncatedGguf {}

impl<'a> Reader<'a> {
    pub(crate) fn new(data: &'a [u8]) -> Self { Reader { data, pos: 0 } }

    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    fn check_count(&self, count: u64, min_size: usize) -> Result<()> {
        if count > (self.remaining() / min_size) as u64 {
            return Err(TruncatedGguf(self.pos).into());
        }
        Ok(())
    }

    pub(crate) fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.remaining() {
            return Err(TruncatedGguf(self.pos).into());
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
        let n = usize::try_from(self.u64()?)?;
        let raw = self.bytes(n)?;
        Ok(String::from_utf8_lossy(raw).into_owned())
    }
}

fn parse_header(r: &mut Reader) -> Result<(Meta, Vec<TensorInfo>, u64)> {
    let magic = r.u32()?;
    if magic != 0x4655_4747 {
        bail!("not a GGUF file (magic {magic:#x})");
    }
    let version = r.u32()?;
    if version != 3 {
        bail!("unsupported GGUF version {version} (this build reads 3)");
    }

    // An empty tensor name, a dimension count, a type tag and an offset.
    const MIN_TENSOR_SIZE: usize = 24;
    // An empty metadata key, a type tag and a one-byte value.
    const MIN_KV_SIZE: usize = 13;
    let n_tensors = r.u64()?;
    let n_kv = r.u64()?;
    r.check_count(n_tensors, MIN_TENSOR_SIZE)?;
    r.check_count(n_kv, MIN_KV_SIZE)?;
    let mut map = std::collections::HashMap::with_capacity(n_kv.min(1 << 20) as usize);
    for _ in 0..n_kv {
        let key = r.string()?;
        map.insert(key, meta::read_value(r)?);
    }
    let meta = Meta { map };

    r.check_count(n_tensors, MIN_TENSOR_SIZE)?;
    let mut tensors = Vec::with_capacity(n_tensors.min(1 << 20) as usize);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()?;
        // Reserve twelve bytes for the type tag and offset following the dimensions.
        if u64::from(nd) > (r.remaining().saturating_sub(12) / 8) as u64 {
            return Err(TruncatedGguf(r.pos).into());
        }
        let mut dims = Vec::with_capacity(nd.min(4) as usize);
        for _ in 0..nd {
            dims.push(r.u64()?);
        }
        let ty_raw = r.u32()?;
        let offset = r.u64()?;
        let ty = GgufType::from_u32(ty_raw);
        let nbytes = match ty {
            Some(ty) => ty.nbytes_checked(&dims)?,
            None => {
                types::element_count(&dims)?;
                0
            }
        };
        tensors.push(TensorInfo {
            name,
            dims,
            ty_raw,
            ty,
            offset,
            nbytes,
            shard: 0,
        });
    }

    let align = meta.get_u64("general.alignment").unwrap_or(32).max(1);
    let data_start = (r.pos as u64)
        .div_ceil(align)
        .checked_mul(align)
        .ok_or_else(|| anyhow!("GGUF data alignment overflows"))?;
    for tensor in &tensors {
        tensor_end(tensor, data_start)?;
    }
    Ok((meta, tensors, data_start))
}

fn tensor_end(tensor: &TensorInfo, data_start: u64) -> Result<u64> {
    data_start
        .checked_add(tensor.offset)
        .and_then(|start| start.checked_add(tensor.nbytes))
        .ok_or_else(|| anyhow!("tensor {} byte range overflows", tensor.name))
}

fn validate_tensor_bounds(tensors: &[TensorInfo], data_start: u64, file_len: u64) -> Result<()> {
    for tensor in tensors {
        if tensor_end(tensor, data_start)? > file_len {
            bail!("tensor {} runs past end of file", tensor.name);
        }
    }
    Ok(())
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .map_err(|e| anyhow!("cannot open {}: {e}", path.display()))?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };
        let (meta, mut tensors, data_start) = parse_header(&mut Reader::new(&mmap))?;
        for tensor in &tensors {
            tensor_end(tensor, data_start)?;
        }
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
            let sf = std::fs::File::open(&sib_path)
                .map_err(|e| anyhow!("cannot open shard {}: {e}", sib_path.display()))?;
            let (_, s_tensors, s_data_start) = Self::read_header(&sf)?;
            validate_tensor_bounds(&s_tensors, s_data_start, sf.metadata()?.len())?;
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

    /// Read metadata and descriptors from a single file without requiring tensor payloads.
    pub fn open_header_only(path: &Path) -> Result<(Meta, Vec<TensorInfo>, u64)> {
        let file = std::fs::File::open(path)
            .map_err(|e| anyhow!("cannot open {}: {e}", path.display()))?;
        Self::read_header(&file)
    }

    /// Descriptors for the actual mappings, in tensor shard order. Use positional reads.
    pub fn shard_files(&self) -> &[std::fs::File] {
        &self.shard_files
    }

    fn read_header(file: &std::fs::File) -> Result<(Meta, Vec<TensorInfo>, u64)> {
        let file_len = file.metadata()?.len();
        if file_len == 0 {
            return Err(TruncatedGguf(0).into());
        }
        // Most headers fit in the first mapping. Grow for larger headers (e.g. vocabularies)
        // without allocating a buffer for tensor data.
        let mut len = file_len.min(64 * 1024);
        loop {
            let prefix = unsafe {
                memmap2::MmapOptions::new().len(usize::try_from(len)?).map(file)?
            };
            match parse_header(&mut Reader::new(&prefix)) {
                Err(e) if len < file_len && e.is::<TruncatedGguf>() => {
                    len = len.saturating_mul(4).min(file_len);
                }
                result => return result,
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
        let start = tensor_end(t, ds)? - t.nbytes;
        Ok((t.shard, start, t.nbytes))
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
            let (smm, sds) = self.extra_shards
                .get(t.shard - 1)
                .ok_or_else(|| anyhow!("invalid shard {} for {name}", t.shard))?;
            (smm, *sds)
        };
        let end = usize::try_from(tensor_end(t, ds)?)?;
        let start = end - usize::try_from(t.nbytes)?;
        if end > mm.len() { bail!("tensor {name} runs past end of file"); }
        Ok(&mm[start..end])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_writer::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Result<Self> {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            loop {
                let id = NEXT.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("gguf-test-{}-{id}", std::process::id()));
                match std::fs::create_dir(&path) {
                    Ok(()) => return Ok(Self(path)),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(e) => return Err(e.into()),
                }
            }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn fixture() -> Result<(TestDir, PathBuf)> {
        let dir = TestDir::new()?;
        let path = dir.0.join("test.gguf");
        let mut kvs = Vec::new();
        put_kv_str(&mut kvs, "general.architecture", "synthetic");
        put_kv_str_arr(&mut kvs, "tokenizer.ggml.tokens", &["a", "bc"]);
        put_kv_bool_arr(&mut kvs, "flags", &[true, false]);
        write_gguf(
            &path,
            &kvs,
            3,
            &[
                TensorDef {
                    name: "a".into(),
                    dims: vec![2, 1],
                    ty: 0,
                    bytes: vec![1u8; 8],
                },
                TensorDef {
                    name: "b".into(),
                    dims: vec![32],
                    ty: 8,
                    bytes: vec![2u8; 34],
                },
            ],
        )?;
        Ok((dir, path))
    }

    fn preamble(n_tensors: u64, n_kv: u64) -> Vec<u8> {
        let mut bytes = b"GGUF".to_vec();
        put_u32(&mut bytes, 3);
        put_u64(&mut bytes, n_tensors);
        put_u64(&mut bytes, n_kv);
        bytes
    }

    #[test]
    fn rejects_truncation_at_every_header_byte() -> Result<()> {
        let (_dir, path) = fixture()?;
        let bytes = std::fs::read(path)?;
        let mut reader = Reader::new(&bytes);
        parse_header(&mut reader)?;
        for end in 0..reader.pos {
            assert!(
                parse_header(&mut Reader::new(&bytes[..end])).is_err(),
                "accepted header prefix of {end} bytes"
            );
        }
        Ok(())
    }

    #[test]
    fn reader_rejects_overflow_at_nonzero_position() -> Result<()> {
        let mut reader = Reader::new(&[0, 1]);
        assert_eq!(reader.bytes(1)?, &[0]);
        assert!(reader.bytes(usize::MAX).is_err());
        assert_eq!(reader.bytes(1)?, &[1]);
        Ok(())
    }

    #[test]
    fn rejects_excessive_header_counts_and_string_lengths() {
        for (n_tensors, n_kv) in [(u64::MAX, 0), (0, u64::MAX)] {
            assert!(parse_header(&mut Reader::new(&preamble(n_tensors, n_kv))).is_err());
        }

        let mut tensor = preamble(1, 0);
        put_str(&mut tensor, "weight");
        put_u32(&mut tensor, u32::MAX);
        put_u32(&mut tensor, 0);
        put_u64(&mut tensor, 0);
        assert!(parse_header(&mut Reader::new(&tensor)).is_err());

        let mut metadata = preamble(0, 1);
        put_str(&mut metadata, "array");
        put_u32(&mut metadata, 9);
        put_u32(&mut metadata, 7);
        put_u64(&mut metadata, u64::MAX);
        assert!(parse_header(&mut Reader::new(&metadata)).is_err());

        let mut string = preamble(0, 1);
        put_u64(&mut string, u64::MAX);
        string.extend_from_slice(&[0; 5]);
        assert!(parse_header(&mut Reader::new(&string)).is_err());
    }

    #[test]
    fn rejects_tensor_dimension_size_and_range_overflow() -> Result<()> {
        assert!(GgufType::Q4_0.nbytes_checked(&[u64::MAX, 2]).is_err());
        assert!(GgufType::F32.nbytes_checked(&[u64::MAX]).is_err());
        assert_eq!(GgufType::Q4_0.nbytes_checked(&[33])?, 36);
        assert_eq!(GgufType::F32.nbytes(&[u64::MAX]), u64::MAX);

        for (dims, ty, offset) in [
            ([u64::MAX, 2], 2, 0),
            ([u64::MAX, 2], u32::MAX, 0),
            ([u64::MAX, 1], 0, 0),
            ([1, 1], 0, u64::MAX),
            ([1, 1], 0, u64::MAX - 64),
        ] {
            let mut bytes = preamble(1, 0);
            put_str(&mut bytes, "w");
            put_u32(&mut bytes, dims.len() as u32);
            for dim in dims {
                put_u64(&mut bytes, dim);
            }
            put_u32(&mut bytes, ty);
            put_u64(&mut bytes, offset);
            assert!(parse_header(&mut Reader::new(&bytes)).is_err());
        }
        Ok(())
    }

    #[test]
    fn full_and_header_only_open_agree() -> Result<()> {
        let (_dir, path) = fixture()?;
        let full = Gguf::open(&path)?;
        let (meta, tensors, data_start) = Gguf::open_header_only(&path)?;
        assert_eq!(full.data_start, data_start);
        assert_eq!(full.meta.map.len(), meta.map.len());
        for (key, value) in meta.entries() {
            assert_eq!(format!("{value:?}"), format!("{:?}", full.meta.map[key]));
        }

        assert_eq!(tensors.len(), 2);
        assert_eq!(full.tensors.len(), tensors.len());
        for (full, header) in full.tensors.iter().zip(&tensors) {
            assert_eq!(full.name, header.name);
            assert_eq!(full.dims, header.dims);
            assert_eq!(full.ty_raw, header.ty_raw);
            assert_eq!(full.ty, header.ty);
            assert_eq!(full.offset, header.offset);
            assert_eq!(full.nbytes, header.nbytes);
            assert_eq!(full.shard, header.shard);
        }
        assert_eq!(full.tensor_bytes("a")?, &[1; 8]);
        assert_eq!(full.tensor_bytes("b")?, &[2; 34]);
        Ok(())
    }

    #[test]
    fn header_only_open_grows_for_large_metadata() -> Result<()> {
        let dir = TestDir::new()?;
        let path = dir.0.join("large.gguf");
        let token = "a".repeat(70 * 1024);
        let mut kvs = Vec::new();
        put_kv_str_arr(&mut kvs, "tokenizer.ggml.tokens", &[&token]);
        write_gguf(&path, &kvs, 1, &[] as &[TensorDef])?;
        let (meta, _, data_start) = Gguf::open_header_only(&path)?;
        assert_eq!(
            meta.get_str_array("tokenizer.ggml.tokens"),
            Some(vec![token])
        );
        assert!(data_start > 64 * 1024);
        Ok(())
    }

    #[test]
    fn checks_payload_bounds_in_each_shard() -> Result<()> {
        let (dir, fixture) = fixture()?;
        let primary = dir.0.join("split-00001-of-00002.gguf");
        let secondary = dir.0.join("split-00002-of-00002.gguf");
        std::fs::rename(fixture, &primary)?;
        write_gguf(
            &secondary,
            &[],
            0,
            &[TensorDef {
                name: "c".into(),
                dims: vec![1],
                ty: 0,
                bytes: vec![3u8; 4],
            }],
        )?;
        {
            let full = Gguf::open(&primary)?;
            assert_eq!(full.tensor_file_location("c")?.0, 1);
            assert_eq!(full.tensor_bytes("c")?, &[3; 4]);
        }
        let (_, _, data_start) = Gguf::open_header_only(&secondary)?;
        std::fs::OpenOptions::new()
            .write(true)
            .open(&secondary)?
            .set_len(data_start + 3)?;
        assert!(Gguf::open_header_only(&secondary).is_ok());
        assert!(Gguf::open(&secondary)?.tensor_bytes("c").is_err());
        assert!(Gguf::open(&primary).is_err());
        Ok(())
    }

    #[test]
    fn single_byte_header_mutations_do_not_panic() -> Result<()> {
        let (_dir, path) = fixture()?;
        let mut bytes = std::fs::read(path)?;
        let header_end = {
            let mut reader = Reader::new(&bytes);
            parse_header(&mut reader)?;
            reader.pos
        };
        for index in 0..header_end {
            let original = bytes[index];
            for replacement in 0..=u8::MAX {
                if replacement != original {
                    bytes[index] = replacement;
                    let _ = parse_header(&mut Reader::new(&bytes));
                }
            }
            bytes[index] = original;
        }
        // Exercise Gguf::open_header_only, Gguf::open, and tensor_bytes on mutated copies too.
        let (mut_dir, _) = fixture()?;
        let mut_path = mut_dir.0.join("mutated.gguf");
        for index in [0, 4, 8, 16, header_end.saturating_sub(1)] {
            let original = bytes[index];
            bytes[index] = original ^ 0xff;
            std::fs::write(&mut_path, &bytes)?;
            let _ = Gguf::open_header_only(&mut_path);
            if let Ok(g) = Gguf::open(&mut_path) {
                for t in &g.tensors {
                    let _ = g.tensor_bytes(&t.name);
                }
            }
            bytes[index] = original;
        }
        Ok(())
    }

    #[test]
    fn rejects_excessive_metadata_array_count() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&0x4655_4747u32.to_le_bytes());
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes()); // n_tensors
        bytes.extend_from_slice(&1u64.to_le_bytes()); // n_kv
        bytes.extend_from_slice(&1u64.to_le_bytes()); // key len
        bytes.push(b'a');
        bytes.extend_from_slice(&9u32.to_le_bytes()); // array
        bytes.extend_from_slice(&0u32.to_le_bytes()); // u8 elem
        bytes.extend_from_slice(&16_777_216u64.to_le_bytes()); // > MAX_ARRAY_ELEMS
        let err = match parse_header(&mut Reader::new(&bytes)) {
            Ok(_) => panic!("expected excessive array count error"),
            Err(e) => e.to_string(),
        };
        assert!(err.contains("exceeds limit"), "{err}");
    }
}
