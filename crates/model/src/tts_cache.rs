//! Sequential, mmap-backed TTS weight cache (`.ttsc`).
//!
//! Mirrors `asr_cache.rs`: shapes and buffer sizes always come from the loader,
//! never from the sidecar. Stamps both the root model checkpoint and the
//! `speech_tokenizer/` checkpoint (including optional shard indexes, configs,
//! format version, and quantization/layout variant). Never stores speaker
//! embeddings or reference audio.
use crate::asr_cache::stamp_file;
use crate::safetensors::Safetensors;
use memmap2::Mmap;
use std::{
    fs::File,
    io::{self, Write},
    path::{Path, PathBuf},
};
use tempfile::NamedTempFile;

const MAGIC: &[u8] = b"LTTS\x01";

#[derive(Default)]
pub struct TtsCache {
    path: PathBuf,
    reader: Option<Mmap>,
    offset: usize,
    writer: Option<NamedTempFile>,
}

impl TtsCache {
    /// Open or create a `.ttsc` cache covering both root `dir` and `dir/speech_tokenizer`.
    /// Controlled by `LUNATIC_TTS_CACHE=0` (disable) and `LUNATIC_TTS_CACHE_DIR` (override dir).
    pub fn open(
        dir: &Path,
        root_st: &Safetensors,
        tok_st: &Safetensors,
        variant: &str,
    ) -> Self {
        if std::env::var_os("LUNATIC_TTS_CACHE").as_deref() == Some(std::ffi::OsStr::new("0")) {
            return Self::default();
        }
        let Some(root_stamp) = &root_st.source_stamp else {
            return Self::default();
        };
        let Some(tok_stamp) = &tok_st.source_stamp else {
            return Self::default();
        };
        let Some(header) = Self::build_header(dir, root_stamp, tok_stamp, variant) else {
            return Self::default();
        };
        let cache_path = if let Some(dir_override) =
            std::env::var_os("LUNATIC_TTS_CACHE_DIR").filter(|v| !v.is_empty())
        {
            let root = PathBuf::from(dir_override);
            let _ = std::fs::create_dir_all(&root);
            let h = crc32fast::hash(&header);
            root.join(format!("lunatic-tts-{variant}-{h:08x}.ttsc"))
        } else {
            dir.join(format!(".lunatic-tts-{variant}.ttsc"))
        };
        Self::start(cache_path, &header)
    }

    fn build_header(
        dir: &Path,
        root_stamp: &[u8],
        tok_stamp: &[u8],
        variant: &str,
    ) -> Option<Vec<u8>> {
        let mut header = MAGIC.to_vec();
        header.extend((variant.len() as u32).to_le_bytes());
        header.extend(variant.as_bytes());
        header.extend((root_stamp.len() as u64).to_le_bytes());
        header.extend(root_stamp);
        header.extend((tok_stamp.len() as u64).to_le_bytes());
        header.extend(tok_stamp);
        for rel in [
            "config.json",
            "model.safetensors.index.json",
            "speech_tokenizer/config.json",
            "speech_tokenizer/model.safetensors.index.json",
        ] {
            let path = dir.join(rel);
            match File::open(&path) {
                Ok(f) => {
                    header.push(1);
                    if stamp_file(&mut header, &path, &f).is_err() {
                        return None;
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::NotFound => header.push(0),
                Err(_) => return None,
            }
        }
        Some(header)
    }

    fn start(path: PathBuf, header: &[u8]) -> Self {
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

    /// Fetch record `(codes, params)` if key and CRC32 match; otherwise switch to writer mode
    /// preserving the already-verified prefix.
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
        let Some(file) = &mut self.writer else {
            return;
        };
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
                eprintln!("TTS cache built: {}", self.path.display());
            }
        } else if self.reader.is_some() {
            eprintln!("TTS cache hit: {}", self.path.display());
        }
    }

    /// Returns true if the cache is currently hitting an existing mmap.
    pub fn is_hit(&self) -> bool {
        self.reader.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tts_cache_rebuilds_stale_corrupt_and_truncated_records() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("weights.ttsc");
        let h1 = TtsCache::build_header(tmp.path(), b"root1", b"tok1", "q8_0-v1").unwrap();
        let h2 = TtsCache::build_header(tmp.path(), b"root1", b"tok2", "q8_0-v1").unwrap();
        assert_ne!(h1, h2);

        let mut c = TtsCache::start(path.clone(), &h1);
        assert!(!c.is_hit());
        c.put(b"k1", b"abcd", b"ef");
        c.put(b"k2", b"1234", b"56");
        assert!(!path.exists());
        c.finish();

        // Warm hit
        let mut c = TtsCache::start(path.clone(), &h1);
        assert!(c.is_hit());
        assert_eq!(c.get(b"k1", 4, 2).unwrap(), (&b"abcd"[..], &b"ef"[..]));
        assert_eq!(c.get(b"k2", 4, 2).unwrap(), (&b"1234"[..], &b"56"[..]));
        c.finish();

        // Corrupt last byte -> k1 preserved, k2 rebuilt
        let mut bytes = std::fs::read(&path)?;
        *bytes.last_mut().unwrap() ^= 0xFF;
        std::fs::write(&path, bytes)?;
        let mut c = TtsCache::start(path.clone(), &h1);
        assert_eq!(c.get(b"k1", 4, 2).unwrap().0, b"abcd");
        assert!(c.get(b"k2", 4, 2).is_none());
        c.put(b"k2", b"1234", b"56");
        c.finish();

        // Verify rebuilt
        let mut c = TtsCache::start(path.clone(), &h1);
        assert_eq!(c.get(b"k1", 4, 2).unwrap().1, b"ef");
        assert_eq!(c.get(b"k2", 4, 2).unwrap().0, b"1234");
        drop(c);

        // Changing speech_tokenizer stamp invalidates cache
        let mut c = TtsCache::start(path.clone(), &h2);
        assert!(!c.is_hit());
        assert!(c.get(b"k1", 4, 2).is_none());
        drop(c);

        // Truncated file
        File::options().write(true).open(&path)?.set_len(8)?;
        assert!(!TtsCache::start(path, &h1).is_hit());
        Ok(())
    }

    #[test]
    fn tts_cache_tracks_config_changes_in_both_roots() -> anyhow::Result<()> {
        let tmp = tempfile::tempdir()?;
        std::fs::create_dir_all(tmp.path().join("speech_tokenizer"))?;
        std::fs::write(tmp.path().join("config.json"), r#"{"v":1}"#)?;
        std::fs::write(tmp.path().join("speech_tokenizer/config.json"), r#"{"v":1}"#)?;
        let h_init = TtsCache::build_header(tmp.path(), b"r", b"t", "f16").unwrap();

        let mut tf = NamedTempFile::new_in(tmp.path().join("speech_tokenizer"))?;
        tf.write_all(r#"{"v":2}"#.as_bytes())?;
        tf.persist(tmp.path().join("speech_tokenizer/config.json"))?;
        let h_after = TtsCache::build_header(tmp.path(), b"r", b"t", "f16").unwrap();
        assert_ne!(h_init, h_after);
        Ok(())
    }
}
