//! Sequential, mmap-backed ASR weight cache. Shapes and buffer sizes always
//! come from the loader, never from the sidecar. Bump MAGIC when packing changes.
use crate::safetensors::Safetensors;
use memmap2::Mmap;
use std::{
    fs::File,
    io::{self, Write},
    ops::Range,
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

const MAGIC: &[u8] = b"LASR\x01";
// Metal bindings use aligned offsets within one page-aligned mmap.
const METAL_ALIGN: usize = 256;

pub(crate) fn stamp_file(out: &mut Vec<u8>, path: &Path, file: &File) -> io::Result<()> {
    let meta = file.metadata()?;
    // Relative and absolute invocations should share the same cache.
    let name = path.file_name().unwrap_or_default().as_encoded_bytes();
    out.extend((name.len() as u64).to_le_bytes());
    out.extend(name);
    out.extend(meta.len().to_le_bytes());
    out.extend(
        meta.modified()?
            .duration_since(std::time::UNIX_EPOCH)
            .map_err(io::Error::other)?
            .as_nanos()
            .to_le_bytes(),
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        out.extend(meta.ino().to_le_bytes());
        out.extend(meta.ctime().to_le_bytes());
        out.extend(meta.ctime_nsec().to_le_bytes());
    }
    Ok(())
}

#[derive(Default)]
pub struct Cache {
    path: PathBuf,
    reader: Option<Mmap>,
    offset: usize,
    writer: Option<NamedTempFile>,
    align_mask: usize,
    damaged: bool,
}

struct Record {
    checksum: Range<usize>,
    codes: Range<usize>,
    params: Range<usize>,
}

impl Record {
    fn new(start: usize, key: usize, a: usize, b: usize, mask: usize) -> Option<Self> {
        let align = |n: usize| n.checked_add(mask).map(|n| n & !mask);
        let checksum = start.checked_add(key)?;
        let header_end = checksum.checked_add(4)?;
        let codes = align(header_end)?;
        let codes_end = codes.checked_add(a)?;
        let params = if b == 0 { codes_end } else { align(codes_end)? };
        Some(Self {
            checksum: checksum..header_end,
            codes: codes..codes_end,
            params: params..params.checked_add(b)?,
        })
    }

    fn checksum(codes: &[u8], params: &[u8]) -> [u8; 4] {
        let mut hash = crc32fast::Hasher::new();
        hash.update(codes);
        hash.update(params);
        hash.finalize().to_le_bytes()
    }
}

impl Cache {
    pub fn open(dir: &Path, st: &Safetensors, variant: &str) -> Self {
        Self::open_impl(dir, st, variant, 0)
    }

    #[cfg(feature = "vulkan")]
    pub(crate) fn open_gpu(dir: &Path, st: &Safetensors, variant: &str) -> Self {
        if cfg!(target_os = "macos") {
            Self::open_impl(dir, st, &format!("{variant}-metal"), METAL_ALIGN - 1)
        } else {
            Self::open(dir, st, variant)
        }
    }

    fn open_impl(dir: &Path, st: &Safetensors, variant: &str, align_mask: usize) -> Self {
        if std::env::var_os("LUNATIC_ASR_CACHE").as_deref() == Some(std::ffi::OsStr::new("0")) {
            return Self::default();
        }
        let Some(stamp) = &st.source_stamp else {
            return Self::default();
        };
        let mut header = if align_mask == 0 { MAGIC } else { b"LASR\x02" }.to_vec();
        header.extend(variant.as_bytes());
        header.extend(stamp);
        for name in ["config.json", "model.safetensors.index.json"] {
            let path = dir.join(name);
            match File::open(&path) {
                Ok(f) => {
                    if stamp_file(&mut header, &path, &f).is_err() {
                        return Self::default();
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => header.push(0),
                Err(_) => return Self::default(),
            }
        }
        let cache_path = if let Some(dir_override) = std::env::var_os("LUNATIC_ASR_CACHE_DIR")
            .filter(|v| !v.is_empty())
        {
            let root = PathBuf::from(dir_override);
            let _ = std::fs::create_dir_all(&root);
            let h = crc32fast::hash(&header);
            root.join(format!("lunatic-{variant}-{h:08x}.asrc"))
        } else {
            dir.join(format!(".lunatic-{variant}.asrc"))
        };
        Self::start(cache_path, &header, align_mask)
    }

    fn start(path: PathBuf, header: &[u8], align_mask: usize) -> Self {
        // Writers only publish by atomic rename; concurrent readers retain
        // the original inode for the lifetime of their mapping.
        let reader = File::open(&path)
            .ok()
            .and_then(|f| unsafe { Mmap::map(&f).ok() })
            .filter(|m| m.starts_with(header));
        let writer = if reader.is_none() {
            Self::create(&path, header)
        } else {
            None
        };
        Self {
            path,
            reader,
            writer,
            offset: header.len(),
            align_mask,
            damaged: false,
        }
    }

    fn create(path: &Path, prefix: &[u8]) -> Option<NamedTempFile> {
        let mut tmp = NamedTempFile::new_in(path.parent()?).ok()?;
        tmp.write_all(prefix).ok()?;
        Some(tmp)
    }

    // A record is the exact expected key, checksum, then codes and parameters.
    // On damage retain only the prefix already checked by this loader.
    pub fn get(&mut self, key: &[u8], a: usize, b: usize) -> Option<(&[u8], &[u8])> {
        self.get_mapped(key, a, b).map(|(_, a, b)| (a, b))
    }

    fn get_mapped(&mut self, key: &[u8], a: usize, b: usize) -> Option<(&Mmap, &[u8], &[u8])> {
        if self.damaged {
            return None;
        }
        let map = self.reader.as_ref()?;
        let r = Record::new(self.offset, key.len(), a, b, self.align_mask)?;
        if r.params.end > map.len()
            || &map[self.offset..r.checksum.start] != key
            || Record::checksum(&map[r.codes.clone()], &map[r.params.clone()]) != map[r.checksum]
        {
            self.writer = Self::create(&self.path, &map[..self.offset]);
            // Previously validated records may already back Metal buffers.
            self.damaged = true;
            return None;
        }
        self.offset = r.params.end;
        Some((map, &map[r.codes], &map[r.params]))
    }

    /// Imported buffers borrow the mapping returned by `finish_mapped`.
    #[cfg(feature = "vulkan")]
    pub(crate) fn get_gpu(
        &mut self,
        key: &[u8],
        a: usize,
        b: usize,
        gpu: &vk::Gpu,
        keep: &mut Vec<vk::Buf>,
        dummy: usize,
    ) -> Option<anyhow::Result<(usize, usize)>> {
        let use_mmap = cfg!(target_os = "macos") && self.align_mask != 0;
        let (map, codes, params) = self.get_mapped(key, a, b)?;
        let mut upload = |bytes: &[u8]| -> anyhow::Result<usize> {
            let imported = if use_mmap {
                let offset = bytes.as_ptr() as usize - map.as_ptr() as usize;
                gpu.import_from_mmap(map, offset as u64, bytes.len() as u64).ok()
            } else {
                None
            };
            let buf = if let Some(buf) = imported {
                buf
            } else {
                let buf = gpu.alloc(((bytes.len() as u64).max(16)).next_multiple_of(16))?;
                gpu.write_buf(&buf, bytes)?;
                buf
            };
            let i = keep.len();
            keep.push(buf);
            Ok(i)
        };
        Some((|| {
            let ci = upload(codes)?;
            let pi = if params.is_empty() { dummy } else { upload(params)? };
            Ok((ci, pi))
        })())
    }

    pub fn put(&mut self, key: &[u8], a: &[u8], b: &[u8]) {
        let Some(file) = &mut self.writer else { return };
        let Some(r) = Record::new(self.offset, key.len(), a.len(), b.len(), self.align_mask) else {
            self.writer = None;
            return;
        };
        const PAD: [u8; METAL_ALIGN - 1] = [0; METAL_ALIGN - 1];
        for bytes in [
            key,
            &Record::checksum(a, b),
            &PAD[..r.codes.start - r.checksum.end],
            a,
            &PAD[..r.params.start - r.codes.end],
            b,
        ] {
            if bytes.is_empty() {
                continue;
            }
            if file.write_all(bytes).is_err() {
                self.writer = None;
                return;
            }
        }
        self.offset = r.params.end;
    }

    pub fn finish(self) {
        drop(self.finish_mapped());
    }

    pub(crate) fn finish_mapped(self) -> Option<Mmap> {
        if let Some(file) = self.writer {
            if file.persist(&self.path).is_ok() {
                eprintln!("ASR cache built: {}", self.path.display());
            }
        } else if self.reader.is_some() && !self.damaged {
            eprintln!("ASR cache hit: {}", self.path.display());
        }
        self.reader
    }
}

#[test]
fn asr_cache_tracks_shard_replacement() -> anyhow::Result<()> {
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("model.safetensors");
    let stamp = || -> io::Result<_> {
        let mut data = Vec::new();
        stamp_file(&mut data, &path, &File::open(&path)?)?;
        Ok(data)
    };
    std::fs::write(&path, b"first")?;
    let original = stamp()?;
    assert_eq!(original, stamp()?);
    let mut next = NamedTempFile::new_in(dir.path())?;
    next.write_all(b"replacement")?;
    next.persist(&path)?;
    assert_ne!(original, stamp()?);
    Ok(())
}

#[test]
fn asr_cache_rebuilds_stale_and_corrupt_records_atomically() -> anyhow::Result<()> {
    let tmp = tempfile::tempdir()?;
    for align_mask in [0, METAL_ALIGN - 1] {
        asr_cache_rebuild_case(tmp.path().join(format!("weights-{align_mask}")), align_mask)?;
    }
    Ok(())
}

#[cfg(test)]
fn asr_cache_rebuild_case(path: PathBuf, align_mask: usize) -> anyhow::Result<()> {
    let open = || Cache::start(path.clone(), b"source1", align_mask);
    let mut cache = open();
    cache.put(b"a", b"123", b"45");
    cache.put(b"no-params", b"678", b"");
    cache.put(b"b", b"678", b"90");
    assert!(!path.exists());
    cache.finish();
    let mut bytes = std::fs::read(&path)?;
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&path, bytes)?;
    let mut cache = open();
    let (map, codes, params) = cache.get_mapped(b"a", 3, 2).unwrap();
    assert_eq!(codes, b"123");
    assert_eq!(params, b"45");
    let code_off = codes.as_ptr() as usize - map.as_ptr() as usize;
    assert_eq!(code_off & align_mask, 0);
    assert_eq!((params.as_ptr() as usize - map.as_ptr() as usize) & align_mask, 0);
    assert_eq!(cache.get(b"no-params", 3, 0).unwrap(), (&b"678"[..], &[][..]));
    assert!(cache.get(b"b", 3, 2).is_none());
    cache.put(b"b", b"678", b"90");
    let old = cache.finish_mapped().unwrap();
    assert_eq!(&old[code_off..code_off + 3], b"123");
    let mut cache = open();
    assert!(cache.get(b"a", 3, 2).is_some());
    assert_eq!(cache.get(b"no-params", 3, 0).unwrap().0, b"678");
    assert_eq!(cache.get(b"b", 3, 2).unwrap().1, b"90");
    assert!(Cache::start(path.clone(), b"source2", align_mask)
        .get(b"a", 3, 2)
        .is_none());
    assert!(open().get(b"x", 3, 2).is_none());
    drop(cache);
    File::options().write(true).open(&path)?.set_len(10)?;
    assert!(open().get(b"a", 3, 2).is_none());
    Ok(())
}
