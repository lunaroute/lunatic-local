//! Sidecar header and per-tensor / per-expert-bundle layout descriptors.

use anyhow::{bail, Result};
use quant::Canonical;

pub const MAGIC: [u8; 8] = *b"QWENSIDE";
pub const VERSION: u32 = 1;
pub const VERSION_V2: u32 = 2;
pub const BUNDLE_ALIGN: u64 = 16_384;
pub const SUB_ALIGN: u32 = 256;

pub use quant::{segments, STREAM_CODES, STREAM_PARAMS};

pub(crate) fn stream_bytes(c: Canonical, stream: u8) -> u64 {
    segments(c)
        .iter()
        .filter(|(s, _, _)| *s == stream)
        .map(|(_, _, len)| *len as u64)
        .sum()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum BundleProjKind {
    /// Separate `ffn_gate_exps` (`sub[0]`, `sub[3]`), `ffn_up_exps` (`sub[1]`, `sub[4]`), `ffn_down_exps` (`sub[2]`, `sub[5]`).
    SplitGateUpDown = 0,
    /// Pre-fused `ffn_gate_up_exps` (`sub[0]`, `sub[3]`, `2 * inter` rows) + `ffn_down_exps` (`sub[2]`, `sub[5]`).
    FusedGateUpDown = 1,
    /// Two-projection MoE (`ffn_up_exps` in `sub[0]`/`sub[3]`, `ffn_down_exps` in `sub[2]`/`sub[5]`, e.g. Nemotron-H ReLU^2).
    TwoProjUpDown = 2,
}

impl BundleProjKind {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::SplitGateUpDown),
            1 => Ok(Self::FusedGateUpDown),
            2 => Ok(Self::TwoProjUpDown),
            other => bail!("unknown ExpertBundleGroup projection kind {other}"),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertBundleGroup {
    pub layer_idx: u32,
    pub n_experts: u32,
    pub hidden: u32,
    pub inter: u32,
    pub kind: BundleProjKind,
    pub w13_canon: Canonical,
    pub up_canon: Canonical,
    pub dn_canon: Canonical,
    pub params_pinned: bool,
    /// When `true`, `.moe.qsc` holds ONLY the ~1.5–2.5 GiB pinned trunk, and routed experts stream
    /// directly from `<model>.gguf` via `pinned_params_offs` (`(shard << 56) | gguf_byte_off`) and
    /// `pinned_params_lens` (`raw_bytes_per_expert`) — saving ~18–20 GiB of disk & 85s of first-boot build!
    pub direct_gguf: bool,
    pub file_off: u64,
    pub bundle_stride: u64,
    /// 256-byte aligned sub-offsets inside each `bundle_stride` slab:
    /// `[w13_codes, up_codes, down_codes, w13_params, up_params, down_params]`.
    pub sub_offs: [u32; 6],
    pub sub_lens: [u32; 6],
    /// File offsets & byte lengths of full-layer `[n_experts * rows]` scale streams when `params_pinned == true`:
    /// `[w13_params, up_params, down_params]`.
    pub pinned_params_offs: [u64; 3],
    pub pinned_params_lens: [u64; 3],
    /// Maps `logical_eid (0..n_experts)` -> `physical_disk_slot (0..n_experts)`.
    pub disk_order: Vec<u16>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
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
        // 1D: dims[0]; 2D: dims[1]; 3D [K, M, E]: M * E total rows
        let rows = if dims.len() >= 2 {
            dims[1..].iter().product()
        } else {
            dims.first().copied().unwrap_or(1)
        };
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
    /// Forensic digest of the source shards. Builders now leave it zero (`sidecar::build` and
    /// the in-memory image) to skip a second serial pass over the source; freshness is decided by
    /// `src_size`, `src_mtime_ns`, `src_inode` and `hparams_fp`, so a sidecar written by an
    /// older build with a nonzero digest is just as reusable.
    pub src_sha256: [u8; 32],
    pub hparams_fp: [u8; 32],
    pub tensors: Vec<Entry>,
    pub bundles: Vec<ExpertBundleGroup>,
}

impl SidecarHeader {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(64 + self.tensors.len() * 64 + self.bundles.len() * 256);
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
            b.extend_from_slice(&(canonical_to_u32(e.canonical)).to_le_bytes());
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
        if self.version >= VERSION_V2 {
            b.extend_from_slice(&(self.bundles.len() as u32).to_le_bytes());
            for g in &self.bundles {
                b.extend_from_slice(&g.layer_idx.to_le_bytes());
                b.extend_from_slice(&g.n_experts.to_le_bytes());
                b.extend_from_slice(&g.hidden.to_le_bytes());
                b.extend_from_slice(&g.inter.to_le_bytes());
                b.push(g.kind as u8);
                let flags_b = (g.params_pinned as u8) | ((g.direct_gguf as u8) << 1);
                b.push(flags_b);
                b.extend_from_slice(&canonical_to_u32(g.w13_canon).to_le_bytes());
                b.extend_from_slice(&canonical_to_u32(g.up_canon).to_le_bytes());
                b.extend_from_slice(&canonical_to_u32(g.dn_canon).to_le_bytes());
                b.extend_from_slice(&g.file_off.to_le_bytes());
                b.extend_from_slice(&g.bundle_stride.to_le_bytes());
                for &so in &g.sub_offs {
                    b.extend_from_slice(&so.to_le_bytes());
                }
                for &sl in &g.sub_lens {
                    b.extend_from_slice(&sl.to_le_bytes());
                }
                for &po in &g.pinned_params_offs {
                    b.extend_from_slice(&po.to_le_bytes());
                }
                for &pl in &g.pinned_params_lens {
                    b.extend_from_slice(&pl.to_le_bytes());
                }
                b.extend_from_slice(&(g.disk_order.len() as u32).to_le_bytes());
                for &slot in &g.disk_order {
                    b.extend_from_slice(&slot.to_le_bytes());
                }
            }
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
        if version != VERSION && version != VERSION_V2 {
            bail!("sidecar format version {version}, this build reads {VERSION}..={VERSION_V2}");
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
                name,
                canonical,
                dims,
                rows,
                n_blocks,
                starts_group,
                codes_off,
                codes_len,
                params_off,
                params_len,
            });
        }
        let mut bundles = Vec::new();
        if version >= VERSION_V2 {
            let nb = r.u32()? as usize;
            bundles.reserve(nb);
            for _ in 0..nb {
                let layer_idx = r.u32()?;
                let n_experts = r.u32()?;
                let hidden = r.u32()?;
                let inter = r.u32()?;
                let kind = BundleProjKind::from_u8(r.take(1)?[0])?;
                let flags_b = r.take(1)?[0];
                let params_pinned = (flags_b & 1) != 0;
                let direct_gguf = (flags_b & 2) != 0;
                let w13_id = r.u32()?;
                let up_id = r.u32()?;
                let dn_id = r.u32()?;
                let w13_canon = canonical_from_u32(w13_id)
                    .ok_or_else(|| anyhow::anyhow!("unknown bundle w13 canonical {w13_id}"))?;
                let up_canon = canonical_from_u32(up_id)
                    .ok_or_else(|| anyhow::anyhow!("unknown bundle up canonical {up_id}"))?;
                let dn_canon = canonical_from_u32(dn_id)
                    .ok_or_else(|| anyhow::anyhow!("unknown bundle down canonical {dn_id}"))?;
                let file_off = r.u64()?;
                let bundle_stride = r.u64()?;
                let mut sub_offs = [0u32; 6];
                for so in &mut sub_offs {
                    *so = r.u32()?;
                }
                let mut sub_lens = [0u32; 6];
                for sl in &mut sub_lens {
                    *sl = r.u32()?;
                }
                let mut pinned_params_offs = [0u64; 3];
                for po in &mut pinned_params_offs {
                    *po = r.u64()?;
                }
                let mut pinned_params_lens = [0u64; 3];
                for pl in &mut pinned_params_lens {
                    *pl = r.u64()?;
                }
                let order_len = r.u32()? as usize;
                let mut disk_order = Vec::with_capacity(order_len);
                for _ in 0..order_len {
                    disk_order.push(r.u16()?);
                }
                bundles.push(ExpertBundleGroup {
                    layer_idx,
                    n_experts,
                    hidden,
                    inter,
                    kind,
                    w13_canon,
                    up_canon,
                    dn_canon,
                    params_pinned,
                    direct_gguf,
                    file_off,
                    bundle_stride,
                    sub_offs,
                    sub_lens,
                    pinned_params_offs,
                    pinned_params_lens,
                    disk_order,
                });
            }
        }
        Ok(SidecarHeader {
            magic,
            version,
            align,
            data_start,
            src_size,
            src_mtime_ns,
            src_inode,
            src_sha256,
            hparams_fp,
            tensors,
            bundles,
        })
    }
}

const CANONICALS: [Canonical; 24] = {
    use Canonical::*;
    [
        F32, F16, Q8, Q2K, Q3K, Q4K, Q5K, Q6K, Iq2Xxs, Iq2Xs, Iq2S, Iq3Xxs, Iq3S, Iq4Nl, Iq4Xs,
        Bf16, Q5_0, Nvfp4, Q4_0, Q4_1, Q5_1, Iq1S, Iq1M, Mxfp4,
    ]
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
    fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().unwrap()))
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
}
