//! `serve --kv-snapshot` file container for the CUDA Qwen4 engines: a validated header followed by
//! engine-defined sections. Pure host code; the engines do the device copies and only use this module
//! to read and write the file. See `docs/superpowers/specs/2026-12-27-cuda-kv-snapshot-design.md`.

use anyhow::{Context, Result, bail, ensure};
use std::path::{Path, PathBuf};

/// Anchors saved per snapshot (one per kind, newest first), matching the Metal/Vulkan file.
pub const MAX_ANCHORS: usize = 3;

const MAGIC: u32 = 0x3152_4B43; // "QKC1"
const VERSION: u32 = 1;
pub const HEADER_BYTES: usize = 64;
const ENV: &str = "LUNATIC_KV_SNAPSHOT";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    Gguf = 0,
    Hf = 1,
    Qwen35 = 2,
    GlimmerQ4k = 3,
    Glimmer = 4,
    Flint = 5,
    Dory2 = 6,
    Inkling = 7,
    NemotronH = 8,
    Hunyuan = 9,
    Glm5 = 10,
}

/// Everything a snapshot must agree on with the running engine; a mismatch is a cold start.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub engine: Engine,
    /// `(model file-name hash, file size, mtime secs)` from [`ident`].
    pub ident: [u64; 3],
    pub ctx_cap: usize,
    pub kv_q8: bool,
    pub n_layers: usize,
    pub kv_tok_bytes: usize,
    pub mtp: bool,
}

impl Header {
    /// Fixed 8-word layout: magic|version, engine|flags, ident[3], ctx, layers, kv bytes.
    pub fn encode(&self) -> [u8; HEADER_BYTES] {
        let flags = self.engine as u64 | ((self.kv_q8 as u64) << 8) | ((self.mtp as u64) << 9);
        let words = [
            MAGIC as u64 | ((VERSION as u64) << 32),
            flags,
            self.ident[0],
            self.ident[1],
            self.ident[2],
            self.ctx_cap as u64,
            self.n_layers as u64,
            self.kv_tok_bytes as u64,
        ];
        let mut out = [0u8; HEADER_BYTES];
        for (w, word) in words.iter().enumerate() {
            out[w * 8..w * 8 + 8].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let word = |i: usize| u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
        ensure!(bytes.len() >= HEADER_BYTES, "truncated snapshot header");
        let w0 = word(0);
        ensure!(w0 as u32 == MAGIC, "not a kv snapshot");
        let version = (w0 >> 32) as u32;
        ensure!(
            version == VERSION,
            "unsupported kv snapshot version {version}"
        );
        let flags = word(1);
        let engine = match flags & 0xff {
            0 => Engine::Gguf,
            1 => Engine::Hf,
            2 => Engine::Qwen35,
            3 => Engine::GlimmerQ4k,
            4 => Engine::Glimmer,
            5 => Engine::Flint,
            6 => Engine::Dory2,
            7 => Engine::Inkling,
            8 => Engine::NemotronH,
            9 => Engine::Hunyuan,
            10 => Engine::Glm5,
            e => bail!("unknown kv snapshot engine {e}"),
        };
        Ok(Self {
            engine,
            ident: [word(2), word(3), word(4)],
            ctx_cap: word(5) as usize,
            kv_q8: flags & (1 << 8) != 0,
            n_layers: word(6) as usize,
            kv_tok_bytes: word(7) as usize,
            mtp: flags & (1 << 9) != 0,
        })
    }

    /// Names the first field that differs, so the startup warning says why the file was ignored.
    pub fn check(&self, written: &Header) -> Result<()> {
        for (name, differs) in [
            ("engine", self.engine != written.engine),
            ("model", self.ident != written.ident),
            ("context", self.ctx_cap != written.ctx_cap),
            ("kv quant", self.kv_q8 != written.kv_q8),
            ("layer count", self.n_layers != written.n_layers),
            ("kv geometry", self.kv_tok_bytes != written.kv_tok_bytes),
            ("mtp", self.mtp != written.mtp),
        ] {
            if differs {
                bail!("written for a different {name}");
            }
        }
        Ok(())
    }
}

/// `(model file-name hash, size, mtime secs)`: rejects a snapshot written for a different model file.
pub fn ident(model_path: &Path) -> [u64; 3] {
    let md = std::fs::metadata(model_path).ok();
    let name = model_path
        .file_name()
        .map_or(&b""[..], |n| n.as_encoded_bytes());
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    [
        prefix_cache::fnv1a64(name),
        md.as_ref().map_or(0, |m| m.len()),
        mtime,
    ]
}

/// `--kv-snapshot <path>` as the CLI leaves it in the environment; empty and the disable sentinels mean off.
pub fn disabled(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "" | "off" | "false" | "none" | "0"
    )
}

/// The configured snapshot path for `model_path`, or `None` when disabled.
pub fn env_path(model_path: &Path) -> Option<(PathBuf, [u64; 3])> {
    let raw = std::env::var(ENV).ok()?;
    if disabled(&raw) {
        return None;
    }
    Some((PathBuf::from(raw.trim()), ident(model_path)))
}

/// Bounds-checked cursor over the body (after the header).
pub struct Reader<'a> {
    header: Header,
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Result<Self> {
        let header = Header::parse(bytes)?;
        Ok(Self {
            header,
            bytes,
            pos: HEADER_BYTES,
        })
    }

    pub fn header(&self) -> &Header {
        &self.header
    }

    pub fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into().unwrap()))
    }

    pub fn usize(&mut self) -> Result<usize> {
        Ok(self.u64()? as usize)
    }

    pub fn bool(&mut self) -> Result<bool> {
        Ok(self.u64()? == 1)
    }

    pub fn tokens(&mut self, n: usize) -> Result<Vec<u32>> {
        Ok(self
            .bytes(n * 4)?
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect())
    }

    pub fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .context("snapshot length overflow")?;
        let s = self
            .bytes
            .get(self.pos..end)
            .with_context(|| format!("truncated snapshot: need {n} bytes at {}", self.pos))?;
        self.pos = end;
        Ok(s)
    }

    pub fn finish(&self) -> Result<()> {
        ensure!(
            self.pos == self.bytes.len(),
            "{} trailing bytes",
            self.bytes.len() - self.pos
        );
        Ok(())
    }
}

/// Body writer; `finish` prepends the header.
pub struct Writer {
    header: Header,
    body: Vec<u8>,
}

impl Writer {
    pub fn new(header: &Header) -> Self {
        Self {
            header: header.clone(),
            body: Vec::new(),
        }
    }

    pub fn u64(&mut self, v: u64) {
        self.body.extend_from_slice(&v.to_le_bytes());
    }

    pub fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }

    pub fn bool(&mut self, v: bool) {
        self.u64(v as u64);
    }

    pub fn tokens(&mut self, toks: &[u32]) {
        for t in toks {
            self.body.extend_from_slice(&t.to_le_bytes());
        }
    }

    pub fn bytes(&mut self, b: &[u8]) {
        self.body.extend_from_slice(b);
    }

    pub fn finish(self) -> Vec<u8> {
        let mut out = self.header.encode().to_vec();
        out.extend_from_slice(&self.body);
        out
    }
}

/// Write `path.tmp` in full, then rename it onto `path` so a crash never leaves a half file in place.
pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
    std::fs::rename(&tmp, path)
        .with_context(|| format!("rename {} onto {}", tmp.display(), path.display()))
}

/// Read a snapshot for `expect`; `Ok(None)` when no file exists (an ordinary cold start).
pub fn load(path: &Path, expect: &Header) -> Result<Option<Vec<u8>>> {
    if !path.exists() {
        return Ok(None);
    }
    let bytes = std::fs::read(path).with_context(|| format!("read {}", path.display()))?;
    expect.check(Reader::new(&bytes)?.header())?;
    Ok(Some(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn header() -> Header {
        Header {
            engine: Engine::Gguf,
            ident: [7, 8, 9],
            ctx_cap: 8192,
            kv_q8: true,
            n_layers: 40,
            kv_tok_bytes: 256,
            mtp: true,
        }
    }

    #[test]
    fn header_round_trip_and_field_mismatch_is_named() {
        let h = header();
        let bytes = h.encode();
        assert_eq!(bytes.len(), HEADER_BYTES);
        let parsed = Header::parse(&bytes).unwrap();
        assert_eq!(parsed, h);
        h.check(&parsed).unwrap();

        let mut other = h.clone();
        other.ctx_cap = 4096;
        assert!(h.check(&other).unwrap_err().to_string().contains("context"));
        let mut other = h.clone();
        other.engine = Engine::Hf;
        assert!(h.check(&other).unwrap_err().to_string().contains("engine"));
        let mut other = h.clone();
        other.ident[0] = 1;
        assert!(h.check(&other).unwrap_err().to_string().contains("model"));
        let mut other = h.clone();
        other.kv_q8 = false;
        assert!(
            h.check(&other)
                .unwrap_err()
                .to_string()
                .contains("kv quant")
        );
        let mut other = h.clone();
        other.mtp = false;
        assert!(h.check(&other).unwrap_err().to_string().contains("mtp"));

        let mut bad = bytes;
        bad[0] ^= 0xff;
        assert!(
            Header::parse(&bad)
                .unwrap_err()
                .to_string()
                .contains("not a kv snapshot")
        );
        let mut bad = bytes;
        bad[4] = 2;
        assert!(
            Header::parse(&bad)
                .unwrap_err()
                .to_string()
                .contains("version")
        );
    }

    #[test]
    fn reader_rejects_truncation_and_trailing_bytes() {
        let mut w = Writer::new(&header());
        w.tokens(&[1, 2, 3]);
        w.bool(true);
        let good = w.finish();
        let mut r = Reader::new(&good).unwrap();
        assert_eq!(r.tokens(3).unwrap(), vec![1, 2, 3]);
        assert!(r.bool().unwrap());
        r.finish().unwrap();

        let mut r = Reader::new(&good[..good.len() - 1]).unwrap();
        assert_eq!(r.tokens(3).unwrap(), vec![1, 2, 3]);
        assert!(r.bool().unwrap_err().to_string().contains("truncated"));
        let mut r = Reader::new(&good[..HEADER_BYTES + 5]).unwrap();
        assert!(r.tokens(3).is_err());

        let mut trailing = good.clone();
        trailing.push(0);
        let mut r = Reader::new(&trailing).unwrap();
        r.tokens(3).unwrap();
        r.bool().unwrap();
        assert!(r.finish().unwrap_err().to_string().contains("trailing"));
    }

    #[test]
    fn env_path_honors_disabled_sentinels() {
        let model = Path::new("/models/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf");
        for v in ["", "off", "false", "none", "0", "OFF"] {
            unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", v) };
            assert!(env_path(model).is_none(), "{v:?}");
        }
        unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", "/dev/shm/q4.kv") };
        let (path, got) = env_path(model).unwrap();
        assert_eq!(path, PathBuf::from("/dev/shm/q4.kv"));
        assert_eq!(got, ident(model));
        assert_eq!(
            got[0],
            prefix_cache::fnv1a64(b"Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf")
        );
        unsafe { std::env::remove_var("LUNATIC_KV_SNAPSHOT") };
        assert!(env_path(model).is_none());
    }

    #[test]
    fn write_atomic_leaves_no_tmp_and_overwrites() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("snap.kv");
        write_atomic(&path, &[1, 2, 3]).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), vec![1, 2, 3]);
        write_atomic(&path, &[9]).unwrap();
        assert_eq!(std::fs::read(&path).unwrap(), vec![9]);
        assert!(!path.with_extension("tmp").exists());

        let h = header();
        assert!(
            load(&path, &h).is_err(),
            "a non-snapshot file must be rejected"
        );
        assert_eq!(load(&dir.path().join("missing.kv"), &h).unwrap(), None);
        let mut w = Writer::new(&h);
        w.bytes(&[7; 4]);
        let file = dir.path().join("ok.kv");
        write_atomic(&file, &w.finish()).unwrap();
        assert!(load(&file, &h).unwrap().is_some());
        let mut other = h.clone();
        other.ctx_cap = 1;
        assert!(load(&file, &other).is_err());
    }
}
