//! Sequential, mmap-backed ASR weight cache. Shapes and buffer sizes always
//! come from the loader, never from the sidecar. Bump MAGIC when packing changes.
use crate::safetensors::Safetensors;
use memmap2::Mmap;
use std::{
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

const MAGIC: &[u8] = b"LASR\x01";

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
}

impl Cache {
    pub fn open(dir: &Path, st: &Safetensors, variant: &str) -> Self {
        if std::env::var_os("LUNATIC_ASR_CACHE").as_deref() == Some(std::ffi::OsStr::new("0")) {
            return Self::default();
        }
        let Some(stamp) = &st.source_stamp else {
            return Self::default();
        };
        let mut header = MAGIC.to_vec();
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
        Self::start(cache_path, &header)
    }

    fn start(path: PathBuf, header: &[u8]) -> Self {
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
        let map = self.reader.as_ref()?;
        let start = self.offset;
        let data = start.checked_add(key.len())?.checked_add(4)?;
        let end = data.checked_add(a)?.checked_add(b)?;
        if end > map.len()
            || &map[start..data - 4] != key
            || crc32fast::hash(&map[data..end]).to_le_bytes() != map[data - 4..data]
        {
            self.writer = Self::create(&self.path, &map[..start]);
            self.reader = None;
            return None;
        }
        self.offset = end;
        Some(self.reader.as_ref()?[data..end].split_at(a))
    }

    pub fn put(&mut self, key: &[u8], a: &[u8], b: &[u8]) {
        let Some(file) = &mut self.writer else { return };
        let mut hash = crc32fast::Hasher::new();
        hash.update(a);
        hash.update(b);
        for bytes in [key, &hash.finalize().to_le_bytes(), a, b] {
            if file.write_all(bytes).is_err() {
                self.writer = None;
                return;
            }
        }
    }

    pub fn finish(self) {
        if let Some(file) = self.writer {
            if file.persist(&self.path).is_ok() {
                eprintln!("ASR cache built: {}", self.path.display());
            }
        } else if self.reader.is_some() {
            eprintln!("ASR cache hit: {}", self.path.display());
        }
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
    let path = tmp.path().join("weights");
    let open = || Cache::start(path.clone(), b"source1");
    let mut cache = open();
    cache.put(b"a", b"123", b"45");
    cache.put(b"b", b"678", b"90");
    assert!(!path.exists());
    cache.finish();
    let mut bytes = std::fs::read(&path)?;
    *bytes.last_mut().unwrap() ^= 1;
    std::fs::write(&path, bytes)?;
    let mut cache = open();
    assert_eq!(cache.get(b"a", 3, 2).unwrap().0, b"123");
    assert!(cache.get(b"b", 3, 2).is_none());
    cache.put(b"b", b"678", b"90");
    cache.finish();
    let mut cache = open();
    assert!(cache.get(b"a", 3, 2).is_some());
    assert_eq!(cache.get(b"b", 3, 2).unwrap().1, b"90");
    assert!(Cache::start(path.clone(), b"source2")
        .get(b"a", 3, 2)
        .is_none());
    assert!(open().get(b"x", 3, 2).is_none());
    drop(cache);
    File::options().write(true).open(&path)?.set_len(10)?;
    assert!(open().get(b"a", 3, 2).is_none());
    Ok(())
}
