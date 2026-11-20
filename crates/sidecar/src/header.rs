//! Sidecar header and per-tensor layout descriptors.

use anyhow::{bail, Result};
use quant::Canonical;

pub const MAGIC: [u8; 8] = *b"QWENSIDE";
pub const VERSION: u32 = 1;

pub const STREAM_CODES: u8 = 0;
pub const STREAM_PARAMS: u8 = 1;

/// How one block of a canonical format splits between the two streams.
/// Pure byte moves: values never change, only their address.
pub fn segments(c: Canonical) -> &'static [(u8, u16, u16)] {
    use Canonical::*;
    match c {
        F32 => &[(STREAM_CODES, 0, 4)],
        F16 => &[(STREAM_CODES, 0, 2)],
        Q8 => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 32)],
        Q2K => &[(STREAM_PARAMS, 0, 16), (STREAM_CODES, 16, 64), (STREAM_PARAMS, 80, 4)],
        Q3K => &[(STREAM_CODES, 0, 96), (STREAM_PARAMS, 96, 14)],
        Q4K => &[(STREAM_PARAMS, 0, 16), (STREAM_CODES, 16, 128)],
        Q5K => &[(STREAM_PARAMS, 0, 16), (STREAM_CODES, 16, 160)],
        Q6K => &[(STREAM_CODES, 0, 192), (STREAM_PARAMS, 192, 18)],
        Iq2Xxs => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 64)],
        Iq2Xs => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 64), (STREAM_PARAMS, 66, 8)],
        Iq2S => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 64), (STREAM_PARAMS, 66, 16)],
        Iq3Xxs => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 96)],
        Iq3S => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 64), (STREAM_PARAMS, 66, 44)],
        Iq4Nl => &[(STREAM_PARAMS, 0, 2), (STREAM_CODES, 2, 16)],
        Iq4Xs => &[(STREAM_PARAMS, 0, 8), (STREAM_CODES, 8, 128)],
    }
}

fn stream_bytes(c: Canonical, stream: u8) -> u64 {
    segments(c)
        .iter()
        .filter(|(s, _, _)| *s == stream)
        .map(|(_, _, len)| *len as u64)
        .sum()
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub name: String,
    pub canonical: Canonical,
    pub dims: Vec<u64>,
    pub rows: u64,
    pub n_blocks: u64,
    pub starts_group: bool,
    pub codes_off: u64,
    pub codes_len: u64,
    pub params_off: u64,
    pub params_len: u64,
}

impl Entry {
    pub fn new(name: String, canonical: Canonical, dims: Vec<u64>) -> Entry {
        let n_blocks: u64 = dims.iter().product::<u64>() / canonical.block_elems();
        let rows = *dims.last().unwrap_or(&1);
        Entry {
            name,
            canonical,
            dims,
            rows,
            n_blocks,
            starts_group: false,
            codes_off: 0,
            codes_len: n_blocks * stream_bytes(canonical, STREAM_CODES),
            params_off: 0,
            params_len: n_blocks * stream_bytes(canonical, STREAM_PARAMS),
        }
    }
}

#[derive(Debug, Clone)]
pub struct SidecarHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub align: u64,
    pub data_start: u64,
    pub src_size: u64,
    pub src_mtime_ns: u128,
    pub src_inode: u64,
    pub src_sha256: [u8; 32],
    pub hparams_fp: [u8; 32],
    pub tensors: Vec<Entry>,
}

impl SidecarHeader {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(64 + self.tensors.len() * 64);
        b.extend_from_slice(&self.magic);
        b.extend_from_slice(&self.version.to_le_bytes());
        b.extend_from_slice(&self.align.to_le_bytes());
        b.extend_from_slice(&self.data_start.to_le_bytes());
        b.extend_from_slice(&self.src_size.to_le_bytes());
        b.extend_from_slice(&self.src_mtime_ns.to_le_bytes());
        b.extend_from_slice(&self.src_inode.to_le_bytes());
        b.extend_from_slice(&self.src_sha256);
        b.extend_from_slice(&self.hparams_fp);
        b.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        for e in &self.tensors {
            b.extend_from_slice(&(e.name.len() as u32).to_le_bytes());
            b.extend_from_slice(e.name.as_bytes());
            b.extend_from_slice(&(e.canonical as u32).to_le_bytes());
            b.extend_from_slice(&(e.dims.len() as u32).to_le_bytes());
            for d in &e.dims {
                b.extend_from_slice(&d.to_le_bytes());
            }
            b.extend_from_slice(&e.rows.to_le_bytes());
            b.extend_from_slice(&e.n_blocks.to_le_bytes());
            b.push(e.starts_group as u8);
            b.extend_from_slice(&e.codes_off.to_le_bytes());
            b.extend_from_slice(&e.codes_len.to_le_bytes());
            b.extend_from_slice(&e.params_off.to_le_bytes());
            b.extend_from_slice(&e.params_len.to_le_bytes());
        }
        b
    }

    pub fn from_bytes(b: &[u8]) -> Result<SidecarHeader> {
        let mut r = Cur { b, p: 0 };
        let magic: [u8; 8] = r.take(8)?.try_into().unwrap();
        if magic != MAGIC {
            bail!("not a sidecar (magic mismatch)");
        }
        let version = r.u32()?;
        if version != VERSION {
            bail!("sidecar format version {version}, this build reads {VERSION}");
        }
        let align = r.u64()?;
        let data_start = r.u64()?;
        let src_size = r.u64()?;
        let src_mtime_ns = u128::from_le_bytes(r.take(16)?.try_into().unwrap());
        let src_inode = r.u64()?;
        let src_sha256: [u8; 32] = r.take(32)?.try_into().unwrap();
        let hparams_fp: [u8; 32] = r.take(32)?.try_into().unwrap();
        let n = r.u64()? as usize;
        let mut tensors = Vec::with_capacity(n);
        for _ in 0..n {
            let nl = r.u32()? as usize;
            let name = String::from_utf8_lossy(r.take(nl)?).into_owned();
            let canon_id = r.u32()?;
            let canonical = canonical_from_u32(canon_id)
                .ok_or_else(|| anyhow::anyhow!("unknown canonical id {canon_id} in sidecar"))?;
            let nd = r.u32()? as usize;
            let mut dims = Vec::with_capacity(nd);
            for _ in 0..nd {
                dims.push(r.u64()?);
            }
            let rows = r.u64()?;
            let n_blocks = r.u64()?;
            let starts_group = r.take(1)?[0] != 0;
            let codes_off = r.u64()?;
            let codes_len = r.u64()?;
            let params_off = r.u64()?;
            let params_len = r.u64()?;
            tensors.push(Entry {
                name, canonical, dims, rows, n_blocks, starts_group,
                codes_off, codes_len, params_off, params_len,
            });
        }
        Ok(SidecarHeader {
            magic, version, align, data_start, src_size, src_mtime_ns,
            src_inode, src_sha256, hparams_fp, tensors,
        })
    }
}

const CANONICALS: [Canonical; 15] = {
    use Canonical::*;
    [F32, F16, Q8, Q2K, Q3K, Q4K, Q5K, Q6K, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq4Nl, Iq4Xs]
};

fn canonical_from_u32(v: u32) -> Option<Canonical> {
    CANONICALS.get(v as usize).copied()
}

pub fn canonical_to_u32(c: Canonical) -> u32 {
    CANONICALS.iter().position(|x| *x == c).unwrap() as u32
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.p + n > self.b.len() {
            bail!("sidecar header truncated at byte {}", self.p);
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}
