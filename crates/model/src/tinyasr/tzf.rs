//! TZF1..TZF7 binary format parser for `TelegramMessenger/TinyASR` language packs.
//! Supports fast header-only language discovery (reads only the leading ~2 KiB even for `.tzf.gz`)
//! as well as full tensor loading (f32, int8, int4 group-quantized) and piece vocabulary.

use super::kernels::{Linear, Packed, Quant, Weight};
use anyhow::{bail, Context, Result};
use flate2::read::GzDecoder;
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

/// Read only the language codes from a `.tzf` or `.tzf.gz` header without reading/decompressing
/// any tensor weights. Returns `Ok(langs)` where `langs` is non-empty for valid TZF files.
pub fn read_tzf_langs(path: &Path) -> Result<Vec<String>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let is_gz = path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.ends_with(".gz"));
    if is_gz {
        let mut r = BufReader::new(GzDecoder::new(BufReader::new(f)));
        parse_header_langs(&mut r).with_context(|| format!("parse TZF header {}", path.display()))
    } else {
        let mut r = BufReader::new(f);
        parse_header_langs(&mut r).with_context(|| format!("parse TZF header {}", path.display()))
    }
}

fn read_u16_le<R: Read>(r: &mut R) -> Result<usize> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b)?;
    Ok(u16::from_le_bytes(b) as usize)
}

fn read_u32_le<R: Read>(r: &mut R) -> Result<usize> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b) as usize)
}

fn read_i32_le<R: Read>(r: &mut R) -> Result<i32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(i32::from_le_bytes(b))
}

fn read_str<R: Read>(r: &mut R) -> Result<String> {
    let n = read_u16_le(r)?;
    if n > 65536 {
        bail!("TZF string too long: {n}");
    }
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    String::from_utf8(buf).map_err(|_| anyhow::anyhow!("TZF: invalid UTF-8 string"))
}

fn parse_header_langs<R: Read>(r: &mut R) -> Result<Vec<String>> {
    let mut magic = [0u8; 4];
    r.read_exact(&mut magic)?;
    let has_text = match &magic {
        b"TZF1" | b"TZF2" => false,
        b"TZF3" | b"TZF4" | b"TZF5" | b"TZF6" | b"TZF7" => true,
        _ => bail!("not a tinyasr model file (expected TZF1..TZF7 magic)"),
    };
    let n_cfg = read_u32_le(r)?;
    if n_cfg > 4096 {
        bail!("TZF: unreasonable cfg count {n_cfg}");
    }
    let mut cfg = BTreeMap::new();
    for _ in 0..n_cfg {
        let k = read_str(r)?;
        let v = read_i32_le(r)?;
        cfg.insert(k, v);
    }
    let mut text = BTreeMap::new();
    if has_text {
        let n_txt = read_u32_le(r)?;
        if n_txt > 4096 {
            bail!("TZF: unreasonable text count {n_txt}");
        }
        for _ in 0..n_txt {
            let k = read_str(r)?;
            let v = read_str(r)?;
            text.insert(k, v);
        }
    }
    let n_langs = cfg
        .get("n_langs")
        .copied()
        .and_then(|v| usize::try_from(v).ok())
        .unwrap_or(1)
        .max(1);
    let mut langs = Vec::with_capacity(n_langs);
    for i in 0..n_langs {
        if let Some(code) = text.get(&format!("lang.{i}")) {
            langs.push(code.clone());
        }
    }
    if langs.is_empty() {
        // Legacy TZF1/TZF2 fallback.
        langs.push("en".to_string());
    }
    Ok(langs)
}

/// Decompress a `.gz` file or read a plain file into memory.
pub fn read_maybe_gz(path: &Path) -> Result<Vec<u8>> {
    let f = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let is_gz = path
        .file_name()
        .and_then(|s| s.to_str())
        .is_some_and(|s| s.ends_with(".gz"));
    if is_gz {
        let mut dec = GzDecoder::new(BufReader::new(f));
        let mut out = Vec::new();
        dec.read_to_end(&mut out)
            .with_context(|| format!("decompress {}", path.display()))?;
        Ok(out)
    } else {
        let mut out = Vec::new();
        BufReader::new(f)
            .read_to_end(&mut out)
            .with_context(|| format!("read {}", path.display()))?;
        Ok(out)
    }
}

enum Source<'a> {
    Bytes(&'a [u8]),
    File(File),
}

impl<'a> Source<'a> {
    fn read_slice(&mut self, off: u64, len: usize) -> Result<Cow<'a, [u8]>> {
        match self {
            Source::Bytes(b) => {
                let s = off as usize;
                let e = s.checked_add(len).ok_or_else(|| anyhow::anyhow!("TZF: truncated"))?;
                Ok(Cow::Borrowed(b.get(s..e).ok_or_else(|| anyhow::anyhow!("TZF: truncated"))?))
            }
            Source::File(f) => {
                f.seek(SeekFrom::Start(off))?;
                let mut buf = vec![0u8; len];
                f.read_exact(&mut buf)?;
                Ok(Cow::Owned(buf))
            }
        }
    }
}

enum TensorMeta {
    F32 {
        off: u64,
        len: usize,
    },
    Int {
        bits: u8,
        group: usize,
        row: usize,
        raw_off: u64,
        raw_len: usize,
        scale_off: u64,
        scale_len: usize,
        st: u8,
    },
}

pub enum Data<'a> {
    F32(Vec<f32>),
    Int(Ints<'a>),
}

pub struct Ints<'a> {
    pub bits: u8,
    pub group: usize,
    pub row: usize,
    pub scale: Vec<f32>,
    pub raw: Cow<'a, [u8]>,
}

impl Ints<'_> {
    #[inline]
    pub fn code(&self, r: usize, c: usize) -> i8 {
        let i = r * self.row + c;
        if self.bits == 8 {
            self.raw[i] as i8
        } else {
            let b = self.raw[i / 2];
            (if i % 2 == 0 { b & 15 } else { b >> 4 }) as i8 - 8
        }
    }

    #[inline]
    pub fn scale(&self, r: usize, c: usize) -> f32 {
        self.scale[(r * self.row + c) / self.group]
    }

    #[inline]
    pub fn value(&self, r: usize, c: usize) -> f32 {
        self.code(r, c) as f32 * self.scale(r, c)
    }
}

impl Data<'_> {
    pub fn f32(self, dims: &[usize]) -> Vec<f32> {
        match self {
            Data::F32(v) => v,
            Data::Int(q) => {
                let n = dims[0];
                let k: usize = dims[1..].iter().product();
                let mut out = Vec::with_capacity(n * k);
                for r in 0..n {
                    for c in 0..k {
                        out.push(q.value(r, c));
                    }
                }
                out
            }
        }
    }
}

enum Cursor<'a> {
    Bytes(&'a [u8], usize),
    File(BufReader<File>, u64, u64),
}

impl<'a> Cursor<'a> {
    fn pos(&self) -> u64 {
        match self {
            Cursor::Bytes(_, p) => *p as u64,
            Cursor::File(_, p, _) => *p,
        }
    }
    fn read_exact(&mut self, dst: &mut [u8]) -> Result<()> {
        match self {
            Cursor::Bytes(b, p) => {
                let end = p.checked_add(dst.len()).ok_or_else(|| anyhow::anyhow!("TZF: truncated"))?;
                dst.copy_from_slice(b.get(*p..end).ok_or_else(|| anyhow::anyhow!("TZF: truncated"))?);
                *p = end;
                Ok(())
            }
            Cursor::File(r, p, len) => {
                let end = p.checked_add(dst.len() as u64).ok_or_else(|| anyhow::anyhow!("TZF: truncated"))?;
                if end > *len {
                    bail!("TZF: truncated");
                }
                r.read_exact(dst)?;
                *p = end;
                Ok(())
            }
        }
    }
    fn skip(&mut self, n: usize) -> Result<u64> {
        let start = self.pos();
        match self {
            Cursor::Bytes(b, p) => {
                let end = p.checked_add(n).ok_or_else(|| anyhow::anyhow!("TZF: truncated"))?;
                if end > b.len() {
                    bail!("TZF: truncated");
                }
                *p = end;
            }
            Cursor::File(r, p, len) => {
                let end = p.checked_add(n as u64).ok_or_else(|| anyhow::anyhow!("TZF: truncated"))?;
                if end > *len {
                    bail!("TZF: truncated");
                }
                r.seek_relative(n as i64)?;
                *p = end;
            }
        }
        Ok(start)
    }
    fn align4(&mut self) -> Result<()> {
        let pad = ((4 - (self.pos() % 4)) % 4) as usize;
        if pad != 0 {
            self.skip(pad)?;
        }
        Ok(())
    }
    fn u8(&mut self) -> Result<u8> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }
    fn u16(&mut self) -> Result<usize> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b) as usize)
    }
    fn u32(&mut self) -> Result<usize> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b) as usize)
    }
    fn i32(&mut self) -> Result<i32> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(i32::from_le_bytes(b))
    }
    fn str(&mut self) -> Result<String> {
        let n = self.u16()?;
        let mut buf = vec![0u8; n];
        self.read_exact(&mut buf)?;
        String::from_utf8(buf).map_err(|_| anyhow::anyhow!("TZF: bad UTF-8"))
    }
    fn into_source(self) -> Source<'a> {
        match self {
            Cursor::Bytes(b, _) => Source::Bytes(b),
            Cursor::File(r, _, _) => Source::File(r.into_inner()),
        }
    }
}

pub struct Tensors<'a> {
    pub cfg: BTreeMap<String, i32>,
    pub text: BTreeMap<String, String>,
    t: BTreeMap<String, (Vec<usize>, TensorMeta)>,
    src: Source<'a>,
    pub pieces: Vec<String>,
}

impl<'a> Tensors<'a> {
    pub fn parse(b: &'a [u8]) -> Result<Self> {
        Self::parse_cursor(Cursor::Bytes(b, 0))
    }

    pub fn parse_file(file: File) -> Result<Tensors<'static>> {
        let len = file.metadata()?.len();
        Tensors::parse_cursor(Cursor::File(BufReader::with_capacity(64 * 1024, file), 0, len))
    }

    fn parse_cursor(mut r: Cursor<'a>) -> Result<Self> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        let (v2, v3) = match &magic {
            b"TZF1" => (false, false),
            b"TZF2" => (true, false),
            b"TZF3" | b"TZF4" | b"TZF5" | b"TZF6" | b"TZF7" => (true, true),
            _ => bail!("not a tinyasr model file (expected TZF1..TZF7)"),
        };
        let mut cfg = BTreeMap::new();
        for _ in 0..r.u32()? {
            let k = r.str()?;
            let v = r.i32()?;
            cfg.insert(k, v);
        }
        let mut text = BTreeMap::new();
        if v3 {
            for _ in 0..r.u32()? {
                let k = r.str()?;
                let v = r.str()?;
                text.insert(k, v);
            }
        }
        let mut t = BTreeMap::new();
        for _ in 0..r.u32()? {
            let k = r.str()?;
            let integer = v2 && r.u8()? == 1;
            let nd = r.u8()? as usize;
            let dims = (0..nd).map(|_| r.u32()).collect::<Result<Vec<_>>>()?;
            let n = dims
                .iter()
                .try_fold(1usize, |a, &d| a.checked_mul(d))
                .ok_or_else(|| anyhow::anyhow!("TZF: tensor overflow"))?;
            if !integer {
                r.align4()?;
                let len = n.checked_mul(4).ok_or_else(|| anyhow::anyhow!("TZF: tensor overflow"))?;
                let off = r.skip(len)?;
                t.insert(k, (dims, TensorMeta::F32 { off, len }));
                continue;
            }
            let (bits, group, st) = (r.u8()?, r.u32()?, r.u8()?);
            if dims.is_empty() || n == 0 || group == 0 {
                bail!("TZF: corrupted integer tensor header for '{k}'");
            }
            r.align4()?;
            let rows = dims[0];
            let row = (n / rows)
                .div_ceil(group)
                .checked_mul(group)
                .ok_or_else(|| anyhow::anyhow!("TZF: tensor overflow"))?;
            let total = rows
                .checked_mul(row)
                .ok_or_else(|| anyhow::anyhow!("TZF: tensor overflow"))?;
            let raw_len = match bits {
                8 => total,
                4 => total.div_ceil(2),
                _ => bail!("TZF: unsupported integer width {bits}"),
            };
            let raw_off = r.skip(raw_len)?;
            r.align4()?;
            let ns = total / group;
            let scale_len = ns
                .checked_mul(if st == 1 { 2 } else { 4 })
                .ok_or_else(|| anyhow::anyhow!("TZF: scale overflow"))?;
            let scale_off = r.skip(scale_len)?;
            t.insert(
                k,
                (
                    dims,
                    TensorMeta::Int {
                        bits,
                        group,
                        row,
                        raw_off,
                        raw_len,
                        scale_off,
                        scale_len,
                        st,
                    },
                ),
            );
        }
        let pieces = (0..r.u32()?).map(|_| r.str()).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            cfg,
            text,
            t,
            src: r.into_source(),
            pieces,
        })
    }

    pub fn c(&self, k: &str, lo: usize, hi: usize) -> Result<usize> {
        let v = *self
            .cfg
            .get(k)
            .ok_or_else(|| anyhow::anyhow!("TZF: missing config key '{k}'"))?;
        usize::try_from(v)
            .ok()
            .filter(|v| (lo..=hi).contains(v))
            .ok_or_else(|| anyhow::anyhow!("TZF: config '{k}'={v} out of range {lo}..={hi}"))
    }

    pub fn has(&self, k: &str) -> bool {
        self.t.contains_key(k)
    }

    pub fn take(&mut self, k: &str) -> Result<(Vec<usize>, Data<'a>)> {
        let (dims, meta) = self
            .t
            .remove(k)
            .ok_or_else(|| anyhow::anyhow!("TZF: missing tensor '{k}'"))?;
        let data = match meta {
            TensorMeta::F32 { off, len } => {
                let raw = self.src.read_slice(off, len)?;
                let v = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                Data::F32(v)
            }
            TensorMeta::Int {
                bits,
                group,
                row,
                raw_off,
                raw_len,
                scale_off,
                scale_len,
                st,
            } => {
                let raw = self.src.read_slice(raw_off, raw_len)?;
                let sraw = self.src.read_slice(scale_off, scale_len)?;
                let scale = if st == 1 {
                    sraw.chunks_exact(2)
                        .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                        .collect()
                } else {
                    sraw.chunks_exact(4)
                        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                        .collect()
                };
                Data::Int(Ints {
                    bits,
                    group,
                    row,
                    scale,
                    raw,
                })
            }
        };
        Ok((dims, data))
    }

    pub fn get(&mut self, k: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (d, v) = self.take(k)?;
        let f = v.f32(&d);
        Ok((d, f))
    }

    pub fn vec(&mut self, k: &str, n: usize) -> Result<Vec<f32>> {
        let v = self.get(k)?.1;
        if v.len() == n {
            Ok(v)
        } else {
            bail!("TZF: tensor '{k}' has {} elements, expected {n}", v.len())
        }
    }

    pub fn vec_in(&mut self, k: &str, lo: usize, hi: usize) -> Result<Vec<f32>> {
        let v = self.get(k)?.1;
        if (lo..=hi).contains(&v.len()) {
            Ok(v)
        } else {
            bail!("TZF: tensor '{k}' has {} elements, expected {lo}..={hi}", v.len())
        }
    }

    pub fn scalar(&mut self, k: &str) -> Result<f32> {
        Ok(self.vec(k, 1)?[0])
    }

    pub fn linear(&mut self, k: &str, bias: bool, n: Option<usize>, kk: usize) -> Result<Linear> {
        let b = if bias { Some(format!("{k}.bias")) } else { None };
        self.linear_named(&format!("{k}.weight"), b.as_deref(), n, kk)
    }

    pub fn linear_named(
        &mut self,
        name: &str,
        bias: Option<&str>,
        n: Option<usize>,
        kk: usize,
    ) -> Result<Linear> {
        let (d, data) = self.take(name)?;
        let rows = *d.first().ok_or_else(|| anyhow::anyhow!("TZF: empty shape for '{name}'"))?;
        let cols: usize = d[1..].iter().product();
        if rows == 0 || n.is_some_and(|n| n != rows) || cols != kk || kk == 0 {
            bail!("TZF: unexpected shape {d:?} for '{name}' (expected {n:?} x {kk})");
        }
        let b = match bias {
            Some(bk) => Some(self.vec(bk, rows)?),
            None => None,
        };
        let w = match data {
            Data::Int(q) if q.row >= kk && q.row % q.group == 0 => Weight::Int(Quant::from_ints(
                rows,
                kk,
                q.bits,
                q.group,
                q.row,
                &q.raw,
                &q.scale,
            )),
            data => Weight::F32(Packed::from_rows(&data.f32(&d), rows, kk)),
        };
        Ok(Linear { w, b })
    }

    /// 3x3 conv (`cout x cin x 3 x 3`) reordered into tap-major columns `(a*3 + b)*cin + ci`.
    pub fn conv_linear(&mut self, k: &str, cout: usize, cin: usize) -> Result<Linear> {
        let kk = 9 * cin;
        let (d, data) = self.take(&format!("{k}.weight"))?;
        if d.first() != Some(&cout) || d[1..].iter().product::<usize>() != kk {
            bail!("TZF: unexpected conv shape {d:?} for '{k}.weight'");
        }
        let b = Some(self.vec(&format!("{k}.bias"), cout)?);
        let perm = |p: usize| (p % cin) * 9 + p / cin;
        let v = data.f32(&d);
        let pv: Vec<f32> = (0..cout * kk)
            .map(|i| v[(i / kk) * kk + perm(i % kk)])
            .collect();
        Ok(Linear {
            w: Weight::F32(Packed::from_rows(&pv, cout, kk)),
            b,
        })
    }
}
