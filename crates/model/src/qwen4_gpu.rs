//! Full Vulkan GPU decode & MTP speculative engine for Qwen4 (`qwen4exp`, e.g. Qwen4-35B-A3B).
//!
//! Architecture:
//! - 40 trunk layers (30 Gated DeltaNet + 10 Qwen Sparse Attention + Layer-1 PLE) + 1 MTP layer (`blk.40`),
//!   uploaded once from the faithful `.qsc` sidecar with per-tensor `MADV_DONTNEED` so host page cache
//!   stays flat on 30 GiB UMA laptops.
//! - 20.5B Engram (`per_layer_token_embd.weight`) stays on SSD behind a bounded `pread` cache (`PleTable`,
//!   64 MiB host RAM default, zero mmap bloat).
//! - Pre-recorded static Vulkan command buffers for M=1 plain decode, M=4 batched verify (with static-grid
//!   256-expert MoE deduplication across IQ4_XS/Q4_K/Q5_K), MTP single-step draft, MTP KV catch-up, and
//!   single-submission state commit for exact GDN/conv/PLE rollback.

use crate::burst_draft::{BurstProposal, ShadowBurstDrafter, SpecGovernor};
use crate::inkling_gpu::SpecStats;
use crate::qwen4::{default_ple_path, PleTable, Qwen4Config};
use crate::qwen4_dflash2_gpu::{discover_qwen4_dflash2, Df2DraftTree, Qwen4DFlash2Gpu};
use crate::qwen4_prefill::{pf_ncap_for, safe_idx_ring_chunk, Qwen4Prefill, PF_CHUNK, PF_MAX_SEGS};
use crate::qwen4_spec::{self, CostTable, DraftPolicy, LookupAcceptance, LookupAgreement, Phase, StepCosts, VerifyBudget};
use crate::sample::{
    sample as sample_logits, sample_logits_sparse_tiles, sample_penalized, sort_survived_tiles, target_distribution,
    target_distribution_sparse_tiles, verify_draft_tree_relaxed, PresencePenalty, RelaxThinkCfg, Rng, SampleCfg,
    RELAX_THINK_GREEDY_CFG,
};
use anyhow::{anyhow, bail, ensure, Context, Result};
use gguf::Gguf;
use kernels::inkling::*;
use kernels::qwen4::*;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::io::Write;
use std::path::{Path, PathBuf};
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

#[path = "qwen4_state_steps.rs"]
mod state_steps;
#[cfg(target_os = "macos")]
#[path = "qwen4_lanes.rs"]
pub mod lanes;
use state_steps::{
    gdn_replay_conv_qk_step, gdn_replay_conv_step, gdn_replay_delta_step, gdn_replay_qk_step, gdn_state_steps,
    idx_commit_step, ple_conv_step, qsa_state_steps, StateBufs, StateShape,
};

/// A verify graph ending in the full logits, whole and, where PLE rows may come from disk, split after layer 0.
struct LogitsGraph {
    whole: RecordedCmd,
    split: Option<(RecordedCmd, RecordedCmd)>,
}

/// Static or indirect step: (pipe_idx, push_bytes, gx, gy, barrier_before, indirect_buf_and_byte_off)
pub(crate) struct Q4Step(usize, Vec<u8>, u32, u32, bool, Option<(usize, u64)>);

#[inline]
fn q4_step(pi: usize, push: Vec<u8>, gx: u32, gy: u32, bar: bool) -> Q4Step {
    Q4Step(pi, push, gx, gy, bar, None)
}

#[inline]
fn q4_step_indirect(pi: usize, push: Vec<u8>, gx_hint: u32, gy_hint: u32, bar: bool, ind: Option<(usize, u64)>) -> Q4Step {
    Q4Step(pi, push, gx_hint, gy_hint, bar, ind)
}

fn push_pipe(pipes: &mut Vec<Pipe>, p: Pipe) -> usize {
    pipes.push(p);
    pipes.len() - 1
}

fn alloc_f32(keep: &mut Vec<Buf>, gpu: &Gpu, n: usize) -> Result<usize> {
    let b = gpu.alloc((n.max(1) * 4) as u64)?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn alloc_bytes(keep: &mut Vec<Buf>, gpu: &Gpu, bytes: u64) -> Result<usize> {
    let b = gpu.alloc(bytes.max(4))?;
    keep.push(b);
    Ok(keep.len() - 1)
}

fn upload_f32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let b = gpu.alloc((data.len().max(1) * 4) as u64)?;
    if !data.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(data))?;
    }
    keep.push(b);
    Ok(keep.len() - 1)
}

// ---------------------------------------------------------------------------------------------
// KV snapshot file (`serve --kv-snapshot`): one conversation bank plus up to
// `KV_SNAPSHOT_MAX_ANCHORS` recurrent anchors (including per-anchor DFlash-2 KV ring when loaded),
// dumped at shutdown and reloaded at startup.

const KV_SNAPSHOT_MAGIC: u32 = 0x3152_4B51; // "QKR1"
const KV_SNAPSHOT_VERSION: u32 = 2;
const KV_SNAPSHOT_MAX_ANCHORS: usize = 3;

/// PLE f32 hot-row cache request for medium-headroom mmap hosts. `PleTable` rounds slots down to a
/// power of two, so 64 MiB requests 32 MiB of f32 rows on Qwen4's 128-wide PLE (M4 measurement:
/// peak footprint 14,202.5 → 13,964.5 MB, 32K prefill 1259.7 → 1258.9 tok/s, short decode flat vs
/// 512). Tight-RAM hosts still clamp to their 160 MiB pread cache; >=96 GiB hosts still boost to 2 GiB.
const QWEN4_PLE_CACHE_MIB: usize = 64;

/// `(model file name hash, size, mtime)`: rejects a snapshot written for a different model file.
fn kv_snapshot_ident(path: &Path) -> [u64; 3] {
    let md = std::fs::metadata(path).ok();
    let name = path.file_name().map_or(&b""[..], |n| n.as_encoded_bytes());
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    [prefix_cache::fnv1a64(name), md.as_ref().map_or(0, |m| m.len()), mtime]
}

fn put_u64(w: &mut Vec<u8>, v: u64) {
    w.extend_from_slice(&v.to_le_bytes());
}

/// Run `items` (GPU copies into `stage`), then append the first `bytes` of the staging buffer to `out`.
fn snapshot_read_out<W: std::io::Write>(
    gpu: &Gpu,
    stage: &Buf,
    buf: &mut [u8],
    items: &[Item<'_>],
    bytes: u64,
    out: &mut W,
) -> Result<()> {
    gpu.run_items(items, 1)?;
    gpu.read_buf_at(stage, 0, &mut buf[..bytes as usize])?;
    out.write_all(&buf[..bytes as usize])?;
    Ok(())
}

struct SnapCursor<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> SnapCursor<'a> {
    fn bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let s = self.b.get(self.pos..self.pos.saturating_add(n)).context("truncated snapshot")?;
        self.pos += n;
        Ok(s)
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.bytes(8)?.try_into()?))
    }

    fn tokens(&mut self, n: usize) -> Result<Vec<u32>> {
        Ok(self.bytes(n * 4)?.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect())
    }
}

struct SnapshotAnchor {
    kind: prefix_cache::AnchorKind,
    tokens: Vec<u32>,
    has_mtp: bool,
    df2_from: usize,
    tick: u64,
    tail_base: u64,
    /// `[gdn state | gdn conv | ple conv | raw index tail | mtp hidden if has_mtp]`.
    bufs: Vec<Vec<u8>>,
    df2_kv: Vec<u8>,
}

struct KvSnapshot {
    len: usize,
    mtp_kv_len: usize,
    last_prompt_len: usize,
    tick: u64,
    tokens: Vec<u32>,
    /// Per QSA layer (MTP last): `[len KV rows | len/4 index-pool blocks]`.
    layers: Vec<Vec<u8>>,
    anchors: Vec<SnapshotAnchor>,
}

fn parse_kv_snapshot(q4: &Qwen4Gpu, bytes: &[u8], ident: [u64; 3]) -> Result<KvSnapshot> {
    use prefix_cache::AnchorKind;
    let header = q4.kv_snapshot_header(ident);
    let mut c = SnapCursor { b: bytes, pos: 0 };
    ensure!(c.bytes(header.len())? == header.as_slice(), "written for a different model, context or KV geometry");
    macro_rules! field {
        () => {
            c.u64()? as usize
        };
    }
    let cap = field!();
    let len = field!();
    let mtp_kv_len = field!();
    let last_prompt_len = field!();
    let tick = c.u64()?;
    ensure!(
        len >= prefix_cache::MIN_ANCHOR_LEN
            && len <= q4.ctx_rows()
            && cap >= len
            && cap % 4 == 0
            && mtp_kv_len <= len
            && last_prompt_len <= len,
        "bank holds {len} tokens in {cap} rows (ctx {})",
        q4.ctx_rows()
    );
    let tokens = c.tokens(len)?;
    let idx_bytes = q4.cfg.idx_head_dim as usize * 2;
    let layer_bytes = len * q4.kv_token_bytes as usize + (len / 4) * idx_bytes;
    let layers = (0..q4.n_qsa_total).map(|_| Ok(c.bytes(layer_bytes)?.to_vec())).collect::<Result<_>>()?;
    let n_anchors = field!();
    ensure!(n_anchors <= KV_SNAPSHOT_MAX_ANCHORS, "{n_anchors} anchors");
    let mut anchors = Vec::with_capacity(n_anchors);
    let df2_snap_bytes = q4.dflash2.as_ref().map_or(0usize, |d| d.kv_snapshot_bytes() as usize);
    for _ in 0..n_anchors {
        let kind = match c.u64()? {
            0 => AnchorKind::GenEnd,
            1 => AnchorKind::Periodic,
            2 => AnchorKind::Structural,
            3 => AnchorKind::PromptEnd,
            4 => AnchorKind::PinnedBase,
            k => bail!("anchor kind {k}"),
        };
        let has_mtp = c.u64()? == 1;
        let df2_from = field!();
        let tick = c.u64()?;
        let tail_base = c.u64()?;
        let tok_len = field!();
        let tokens = c.tokens(tok_len)?;
        let sizes = [
            q4.gdn_state_bytes,
            q4.gdn_conv_bytes,
            q4.ple_conv_bytes,
            q4.n_qsa_total * 4 * idx_bytes,
            if has_mtp { q4.cfg.hc_dim() as usize * 4 } else { 0 },
        ];
        let bufs = sizes.iter().map(|&n| Ok(c.bytes(n)?.to_vec())).collect::<Result<_>>()?;
        let df2_kv = if df2_snap_bytes > 0 { c.bytes(df2_snap_bytes)?.to_vec() } else { Vec::new() };
        ensure!(tok_len >= prefix_cache::MIN_ANCHOR_LEN && tok_len <= len, "anchor holds {tok_len} of {len} tokens");
        ensure!(df2_from <= tok_len, "anchor df2_from {df2_from} > {tok_len}");
        anchors.push(SnapshotAnchor { kind, tokens, has_mtp, df2_from, tick, tail_base, bufs, df2_kv });
    }
    ensure!(c.pos == bytes.len(), "{} trailing bytes", bytes.len() - c.pos);
    Ok(KvSnapshot { len, mtp_kv_len, last_prompt_len, tick, tokens, layers, anchors })
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn upload_f32_as_f16(
    gpu: &Gpu,
    g: &Gguf,
    keep: &mut Vec<Buf>,
    i_dummy: usize,
    name: &str,
) -> Result<DenseW> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let k = t.dims[0] as u32;
    let rows = t.dims.get(1).copied().unwrap_or(1) as u32;
    let vals = dequant_gguf_f32(g, name)?;
    let mut f16v: Vec<u16> = Vec::with_capacity(vals.len());
    for v in vals {
        f16v.push(half::f16::from_f32(v).to_bits());
    }
    let bytes: &[u8] = bytemuck::cast_slice(&f16v);
    let len = (bytes.len() as u64).next_multiple_of(4).max(4);
    let cb = gpu.alloc(len)?;
    gpu.write_buf(&cb, bytes)?;
    keep.push(cb);
    Ok(DenseW { ci: keep.len() - 1, pi: i_dummy, canon: Canonical::F16, k, rows, wht128: false, ws: None })
}

/// Quantize the first `max_rows` rows of `output.weight` into canonical `Q4_K` (codes 128 B/blk,
/// params 16 B/blk) in parallel across CPU threads for fast lossless MTP draft proposals.
fn upload_mtp_lm_head_q4k(
    gpu: &Gpu,
    g: &Gguf,
    keep: &mut Vec<Buf>,
    max_rows: u32,
) -> Result<DenseW> {
    let t = g.tensors.iter().find(|t| t.name == "output.weight").context("missing output.weight")?;
    let k = t.dims[0] as usize;
    let total_rows = t.dims[1] as usize;
    let rows = (max_rows as usize).min(total_rows);
    let canon = Canonical::from_ggml(t.ty.context("unknown output.weight type")?).context("unmapped output.weight type")?;
    let src_row_bytes = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let src_all = g.tensor_bytes("output.weight")?;
    let n_blk = k / 256;
    let c_row_bytes = n_blk * 128;
    let p_row_bytes = n_blk * 16;

    let mut codes = vec![0u8; rows * c_row_bytes];
    let mut params = vec![0u8; rows * p_row_bytes];

    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(16);
    let chunk_rows = rows.div_ceil(n_threads);
    std::thread::scope(|s| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        for tid in 0..n_threads {
            let r0 = tid * chunk_rows;
            if r0 >= rows {
                break;
            }
            let r_cnt = chunk_rows.min(rows - r0);
            let (c_chunk, c_tail) = c_rest.split_at_mut(r_cnt * c_row_bytes);
            let (p_chunk, p_tail) = p_rest.split_at_mut(r_cnt * p_row_bytes);
            c_rest = c_tail;
            p_rest = p_tail;
            s.spawn(move || {
                let mut fbuf = vec![0.0f32; k];
                let mut sc_f = [0.0f32; 8];
                let mut mn_f = [0.0f32; 8];
                let mut sc_u = [0u8; 8];
                let mut mn_u = [0u8; 8];
                let mut qbuf = [0u8; 256];
                for rl in 0..r_cnt {
                    let row = r0 + rl;
                    dequant_row(canon, &src_all[row * src_row_bytes..(row + 1) * src_row_bytes], &mut fbuf);
                    let cd_row = &mut c_chunk[rl * c_row_bytes..(rl + 1) * c_row_bytes];
                    let pr_row = &mut p_chunk[rl * p_row_bytes..(rl + 1) * p_row_bytes];
                    for b in 0..n_blk {
                        let xb = &fbuf[b * 256..(b + 1) * 256];
                        let mut max_sc = 0.0f32;
                        let mut max_mn = 0.0f32;
                        for j in 0..8 {
                            let mut lo = 0.0f32;
                            let mut hi = 0.0f32;
                            for &v in &xb[j * 32..(j + 1) * 32] {
                                lo = lo.min(v);
                                hi = hi.max(v);
                            }
                            let mn = -lo;
                            let sc = (hi - lo) * (1.0 / 15.0);
                            sc_f[j] = sc;
                            mn_f[j] = mn;
                            max_sc = max_sc.max(sc);
                            max_mn = max_mn.max(mn);
                        }
                        let d_h = half::f16::from_f32(max_sc * (1.0 / 63.0));
                        let dm_h = half::f16::from_f32(max_mn * (1.0 / 63.0));
                        let d_eff = d_h.to_f32();
                        let dm_eff = dm_h.to_f32();
                        let inv_d = if d_eff > 0.0 { 1.0 / d_eff } else { 0.0 };
                        let inv_dm = if dm_eff > 0.0 { 1.0 / dm_eff } else { 0.0 };
                        for j in 0..8 {
                            sc_u[j] = (sc_f[j] * inv_d).round().clamp(0.0, 63.0) as u8;
                            mn_u[j] = (mn_f[j] * inv_dm).round().clamp(0.0, 63.0) as u8;
                            let ds = d_eff * sc_u[j] as f32;
                            let dm = dm_eff * mn_u[j] as f32;
                            let inv_ds = if ds > 0.0 { 1.0 / ds } else { 0.0 };
                            for l in 0..32 {
                                qbuf[j * 32 + l] = ((xb[j * 32 + l] + dm) * inv_ds).round().clamp(0.0, 15.0) as u8;
                            }
                        }
                        let pr = &mut pr_row[b * 16..(b + 1) * 16];
                        pr[0..2].copy_from_slice(&d_h.to_le_bytes());
                        pr[2..4].copy_from_slice(&dm_h.to_le_bytes());
                        for j in 0..4 {
                            pr[4 + j] = sc_u[j] | ((sc_u[j + 4] >> 4) << 6);
                            pr[8 + j] = mn_u[j] | ((mn_u[j + 4] >> 4) << 6);
                            pr[12 + j] = (sc_u[j + 4] & 0x0F) | ((mn_u[j + 4] & 0x0F) << 4);
                        }
                        let cd = &mut cd_row[b * 128..(b + 1) * 128];
                        for pair in 0..4 {
                            let lo_b = (2 * pair) * 32;
                            let hi_b = (2 * pair + 1) * 32;
                            for l in 0..32 {
                                cd[pair * 32 + l] = qbuf[lo_b + l] | (qbuf[hi_b + l] << 4);
                            }
                        }
                    }
                }
            });
        }
    });

    let cb = gpu.alloc(codes.len() as u64)?;
    gpu.write_buf(&cb, &codes)?;
    keep.push(cb);
    let ci = keep.len() - 1;
    let pb = gpu.alloc(params.len() as u64)?;
    gpu.write_buf(&pb, &params)?;
    keep.push(pb);
    let pi = keep.len() - 1;
    Ok(DenseW { ci, pi, canon: Canonical::Q4K, k: k as u32, rows: rows as u32, wht128: false, ws: None })
}

fn upload_sidecar_tensor(
    gpu: &Gpu,
    sc: &Sidecar,
    keep: &mut Vec<Buf>,
    i_dummy: usize,
    name: &str,
) -> Result<(usize, usize, Canonical, Vec<u64>)> {
    let e = sc.tensor(name).with_context(|| format!("no tensor {name} in sidecar"))?;
    let cb = kernels::upload_sidecar_stream(gpu, sc, e.codes_off, sc.codes(e))?;
    keep.push(cb);
    let ci = keep.len() - 1;

    let pi = if e.params_len > 0 {
        let pb = kernels::upload_sidecar_stream(gpu, sc, e.params_off, sc.params(e))?;
        keep.push(pb);
        keep.len() - 1
    } else {
        i_dummy
    };

    // Release sidecar mmap pages immediately after GPU upload to keep peak RAM flat on 30 GiB UMA.
    sc.advise_dontneed(e);

    Ok((ci, pi, e.canonical, e.dims.clone()))
}

#[derive(Clone, Copy)]
struct QuantCtx {
    i_dummy: usize,
    i_tab: usize,
    i_zero_ids: usize,
    i_ones_rw: usize,
    i_ones_ws: usize,
    /// Pre-built `[1, 0, m, 0, 1, ..., m-1]` dedup descriptors for `m in 1..=8` so `DenseW::pipe_m`
    /// streams dense weights ONCE (`gy = 1`) across all `m` tokens instead of `m` separate times!
    i_dense_dedup: [usize; 9],
    /// Exact verify (`QWEN4_EXACT_VERIFY=1`, read when the engine is built; default on Apple8): batched kernels keep M=1's shape.
    exact: bool,
    /// Tokens the M5+ tiles take: 8, or 16 where one pass serves several conversations.
    nax_rows: u32,
}

fn misc_fmt(c: Canonical) -> Result<u32> {
    canonical_misc_fmt(c).ok_or_else(|| anyhow::anyhow!("unsupported Qwen4 expert quant {c:?}"))
}

pub(crate) struct DenseW {
    pub ci: usize,
    pub pi: usize,
    pub canon: Canonical,
    pub k: u32,
    pub rows: u32,
    /// When `true`, rows were rotated along K by block-128 normalized WHT (`H_128 / sqrt(128)`)
    /// at load time and quantized to `Q4_0`; callers must supply WHT-128 rotated activations.
    pub wht128: bool,
    /// NVFP4 companion `.scale` buffer (`keep` index); `None` = 1.0 or non-NVFP4.
    pub ws: Option<usize>,
}

impl DenseW {
    fn upload(gpu: &Gpu, g: &Gguf, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims.get(1).copied().unwrap_or(1) as u32;
        let ws = if canon == Canonical::Nvfp4 {
            match crate::qwen35::nvfp4_weight_scale(g, name)? {
                Some(scale) if scale != 1.0 => Some(upload_f32(keep, gpu, &[scale])?),
                _ => None,
            }
        } else {
            None
        };
        Ok(Self { ci, pi, canon, k, rows, wht128: false, ws })
    }

    /// Upload a `Q8_0` dense matrix rotated by block-128 WHT and quantized to `Q4_0` in RAM
    /// (zero mutation of on-disk `.qsc`), returning `(DenseW, saved_bytes)`. Falls back cleanly to
    /// normal `upload` if the tensor is not `Q8_0` or incompatible with WHT-128.
    fn upload_wht128_q4_0(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        name: &str,
    ) -> Result<(Self, usize)> {
        if let Some(e) = sc.tensor(name) {
            if e.canonical == Canonical::Q8
                && e.dims.len() >= 2
                && e.dims[0] >= 128
                && e.dims[0] % 128 == 0
                && e.dims[1] >= 32
            {
                let k = e.dims[0] as usize;
                let rows = e.dims[1] as usize;
                let (c4, p4) = crate::qwen4_wht::rotate_q8_to_wht128_q4_0(sc.codes(e), sc.params(e), rows, k);
                let orig_bytes = sc.codes(e).len() + sc.params(e).len();
                let new_bytes = c4.len() + p4.len();
                let cbuf = gpu.alloc(c4.len().max(4) as u64)?;
                gpu.write_buf(&cbuf, &c4)?;
                keep.push(cbuf);
                let ci = keep.len() - 1;
                let pbuf = gpu.alloc(p4.len().max(4) as u64)?;
                gpu.write_buf(&pbuf, &p4)?;
                keep.push(pbuf);
                let pi = keep.len() - 1;
                sc.advise_dontneed(e);
                return Ok((
                    Self { ci, pi, canon: Canonical::Q4_0, k: k as u32, rows: rows as u32, wht128: true, ws: None },
                    orig_bytes.saturating_sub(new_bytes),
                ));
            }
        }
        Ok((Self::upload(gpu, g, sc, keep, i_dummy, name)?, 0))
    }

    /// Merge two equal-width sibling `Q8_0` projections and rotate+quantize to WHT-128 `Q4_0`.
    fn try_upload_merged_pair_wht128_q4_0(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        name_a: &str,
        name_b: &str,
    ) -> Result<(Option<Self>, usize)> {
        if std::env::var("QWEN4_FUSE_SHEXP").ok().as_deref() == Some("0") {
            return Ok((None, 0));
        }
        let (Some(ea), Some(eb)) = (sc.tensor(name_a), sc.tensor(name_b)) else {
            return Ok((None, 0));
        };
        if ea.canonical != Canonical::Q8
            || eb.canonical != Canonical::Q8
            || ea.dims.len() < 2
            || eb.dims.len() < 2
            || ea.dims[0] != eb.dims[0]
            || ea.dims[1] != eb.dims[1]
            || ea.dims[0] < 128
            || ea.dims[0] % 128 != 0
            || ea.dims[1] + eb.dims[1] < 32
        {
            return Ok((Self::try_upload_merged_pair(gpu, g, sc, keep, i_dummy, name_a, name_b)?, 0));
        }
        let k = ea.dims[0] as usize;
        let rows = (ea.dims[1] + eb.dims[1]) as usize;
        let c8 = [sc.codes(ea), sc.codes(eb)].concat();
        let p8 = [sc.params(ea), sc.params(eb)].concat();
        let orig_bytes = c8.len() + p8.len();
        let (c4, p4) = crate::qwen4_wht::rotate_q8_to_wht128_q4_0(&c8, &p8, rows, k);
        let new_bytes = c4.len() + p4.len();
        let cbuf = gpu.alloc(c4.len().max(4) as u64)?;
        gpu.write_buf(&cbuf, &c4)?;
        keep.push(cbuf);
        let ci = keep.len() - 1;
        let pbuf = gpu.alloc(p4.len().max(4) as u64)?;
        gpu.write_buf(&pbuf, &p4)?;
        keep.push(pbuf);
        let pi = keep.len() - 1;
        sc.advise_dontneed(ea);
        sc.advise_dontneed(eb);
        Ok((
            Some(Self { ci, pi, canon: Canonical::Q4_0, k: k as u32, rows: rows as u32, wht128: true, ws: None }),
            orig_bytes.saturating_sub(new_bytes),
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_fused_or_split_pair_wht128_q4_0(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        fused_name: &str,
        a_name: &str,
        b_name: &str,
    ) -> Result<(Self, usize)> {
        if sc.tensor(fused_name).is_some() {
            return Self::upload_wht128_q4_0(gpu, g, sc, keep, i_dummy, fused_name);
        }
        if let (Some(ea), Some(eb)) = (sc.tensor(a_name), sc.tensor(b_name)) {
            if ea.canonical == Canonical::Q8
                && eb.canonical == Canonical::Q8
                && ea.dims.len() == 2
                && eb.dims.len() == 2
                && ea.dims[0] == eb.dims[0]
                && ea.dims[0] >= 128
                && ea.dims[0] % 128 == 0
                && ea.dims[1] + eb.dims[1] >= 32
            {
                let k = ea.dims[0] as usize;
                let rows = (ea.dims[1] + eb.dims[1]) as usize;
                let c8 = [sc.codes(ea), sc.codes(eb)].concat();
                let p8 = [sc.params(ea), sc.params(eb)].concat();
                let orig_bytes = c8.len() + p8.len();
                let (c4, p4) = crate::qwen4_wht::rotate_q8_to_wht128_q4_0(&c8, &p8, rows, k);
                let new_bytes = c4.len() + p4.len();
                let cbuf = gpu.alloc(c4.len().max(4) as u64)?;
                gpu.write_buf(&cbuf, &c4)?;
                keep.push(cbuf);
                let ci = keep.len() - 1;
                let pbuf = gpu.alloc(p4.len().max(4) as u64)?;
                gpu.write_buf(&pbuf, &p4)?;
                keep.push(pbuf);
                let pi = keep.len() - 1;
                sc.advise_dontneed(ea);
                sc.advise_dontneed(eb);
                return Ok((
                    Self { ci, pi, canon: Canonical::Q4_0, k: k as u32, rows: rows as u32, wht128: true, ws: None },
                    orig_bytes.saturating_sub(new_bytes),
                ));
            }
        }
        Ok((Self::upload_fused_or_split_pair(gpu, g, sc, keep, i_dummy, fused_name, a_name, b_name)?, 0))
    }

    /// Merge two equal-width sibling projections (`[rows_a, k]` + `[rows_b, k]` -> `[rows_a + rows_b, k]`)
    /// when formats match: zero-copy `.qsc` subview if contiguous, or concatenated upload on >= 28 GiB GPUs
    /// (or when `QWEN4_FUSE_SHEXP=1`), eliminating 41 dispatches/step and doubling GPU core occupancy!
    fn try_upload_merged_pair(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        name_a: &str,
        name_b: &str,
    ) -> Result<Option<Self>> {
        if std::env::var("QWEN4_FUSE_SHEXP").ok().as_deref() == Some("0") {
            return Ok(None);
        }
        let (Some(ea), Some(eb)) = (sc.tensor(name_a), sc.tensor(name_b)) else {
            return Ok(None);
        };
        if ea.canonical != eb.canonical || ea.dims.len() < 2 || eb.dims.len() < 2 || ea.dims[0] != eb.dims[0] {
            return Ok(None);
        }
        let mut ws = None;
        if ea.canonical == Canonical::Nvfp4 {
            let sa = crate::qwen35::nvfp4_weight_scale(g, name_a)?;
            let sb = crate::qwen35::nvfp4_weight_scale(g, name_b)?;
            if sa != sb {
                return Ok(None);
            }
            if let Some(scale) = sa.filter(|&v| v != 1.0) {
                ws = Some(upload_f32(keep, gpu, &[scale])?);
            }
        }
        let k = ea.dims[0] as u32;
        let rows = (ea.dims[1] + eb.dims[1]) as u32;
        let is_contig = eb.codes_off == ea.codes_off + ea.codes_len
            && ((ea.params_len == 0 && eb.params_len == 0) || eb.params_off == ea.params_off + ea.params_len);
        let force_fuse = std::env::var("QWEN4_FUSE_SHEXP").ok().as_deref() == Some("1");
        let allow_concat = force_fuse
            || (ea.codes_len + eb.codes_len) <= (256 << 10)
            || gpu.device_local_heap_bytes() >= (24u64 << 30);

        if is_contig {
            let ca = sc.codes(ea);
            let cb = sc.codes(eb);
            let merged_codes_len = ca.len() + cb.len();
            let raw = sc.raw_bytes();
            let coff = ea.codes_off as usize;
            let cbuf = kernels::upload_sidecar_stream(gpu, sc, ea.codes_off, &raw[coff..coff + merged_codes_len])?;
            keep.push(cbuf);
            let ci = keep.len() - 1;
            let pi = if ea.params_len + eb.params_len > 0 {
                let poff = ea.params_off as usize;
                let plen = (ea.params_len + eb.params_len) as usize;
                let pbuf = kernels::upload_sidecar_stream(gpu, sc, ea.params_off, &raw[poff..poff + plen])?;
                keep.push(pbuf);
                keep.len() - 1
            } else {
                i_dummy
            };
            sc.advise_dontneed(ea);
            sc.advise_dontneed(eb);
            return Ok(Some(Self { ci, pi, canon: ea.canonical, k, rows, wht128: false, ws }));
        }

        if !allow_concat {
            return Ok(None);
        }
        Self::upload_concat_rows(gpu, sc, keep, i_dummy, ea, eb, ws).map(Some)
    }

    /// Concatenate the rows of two same-format, equal-width sidecar tensors into one GPU matrix.
    fn upload_concat_rows(
        gpu: &Gpu,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        ea: &sidecar::Entry,
        eb: &sidecar::Entry,
        ws: Option<usize>,
    ) -> Result<Self> {
        let k = ea.dims[0] as u32;
        let rows = (ea.dims[1] + eb.dims[1]) as u32;
        let ca = sc.codes(ea);
        let cb = sc.codes(eb);
        let mut codes = Vec::with_capacity(ca.len() + cb.len());
        codes.extend_from_slice(ca);
        codes.extend_from_slice(cb);
        let cbuf = gpu.alloc(codes.len().max(4) as u64)?;
        if !codes.is_empty() {
            gpu.write_buf(&cbuf, &codes)?;
        }
        keep.push(cbuf);
        let ci = keep.len() - 1;

        let pi = if ea.params_len + eb.params_len > 0 {
            let pa = sc.params(ea);
            let pb = sc.params(eb);
            let mut params = Vec::with_capacity(pa.len() + pb.len());
            params.extend_from_slice(pa);
            params.extend_from_slice(pb);
            let pbuf = gpu.alloc(params.len().max(4) as u64)?;
            gpu.write_buf(&pbuf, &params)?;
            keep.push(pbuf);
            keep.len() - 1
        } else {
            i_dummy
        };
        sc.advise_dontneed(ea);
        sc.advise_dontneed(eb);
        Ok(Self { ci, pi, canon: ea.canonical, k, rows, wht128: false, ws })
    }

    /// Upload a fused `[a; b]` matrix from either a pre-fused tensor (`fused_name`) or the split GGUF pair
    /// (`a_name`, `b_name`) that Qwen3.8-Flash-Next checkpoints ship (`hc_*_down` + `hc_*_inject`,
    /// `attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`).
    ///
    /// Same-format pairs are joined losslessly. A `Q8_0` `a` with a float `b` (F32 `hc_*_inject`) keeps `a`
    /// as is and quantizes `b` to `Q8_0`, the format fused checkpoints already use for those rows. Any other
    /// mix becomes BF16, like the CUDA loader.
    #[allow(clippy::too_many_arguments)]
    fn upload_fused_or_split_pair(
        gpu: &Gpu,
        g: &Gguf,
        sc: &Sidecar,
        keep: &mut Vec<Buf>,
        i_dummy: usize,
        fused_name: &str,
        a_name: &str,
        b_name: &str,
    ) -> Result<Self> {
        if sc.tensor(fused_name).is_some() {
            return Self::upload(gpu, g, sc, keep, i_dummy, fused_name);
        }
        let ea = sc.tensor(a_name).with_context(|| format!("missing {fused_name} and split {a_name}"))?;
        let eb = sc.tensor(b_name).with_context(|| format!("missing {fused_name} and split {b_name}"))?;
        if ea.dims.len() != 2 || eb.dims.len() != 2 || ea.dims[0] != eb.dims[0] {
            bail!("cannot join split tensors {a_name} {:?} and {b_name} {:?}", ea.dims, eb.dims);
        }
        if ea.canonical == eb.canonical {
            if ea.canonical == Canonical::Nvfp4 {
                let sa = crate::qwen35::nvfp4_weight_scale(g, a_name)?;
                let sb = crate::qwen35::nvfp4_weight_scale(g, b_name)?;
                if sa == sb {
                    let ws = match sa.filter(|&v| v != 1.0) {
                        Some(v) => Some(upload_f32(keep, gpu, &[v])?),
                        None => None,
                    };
                    return Self::upload_concat_rows(gpu, sc, keep, i_dummy, ea, eb, ws);
                }
            } else {
                return Self::upload_concat_rows(gpu, sc, keep, i_dummy, ea, eb, None);
            }
        }

        let k = ea.dims[0] as usize;
        let rows_b = eb.dims[1] as usize;
        let rows = (ea.dims[1] + eb.dims[1]) as u32;
        let mut vals_b = dequant_gguf_f32(g, b_name)?;
        if let Some(sb) = crate::qwen35::nvfp4_weight_scale(g, b_name)?.filter(|&v| v != 1.0) {
            for v in &mut vals_b { *v *= sb; }
        }
        let b_is_float = matches!(eb.canonical, Canonical::F32 | Canonical::F16 | Canonical::Bf16);
        let (codes, params, canon) = if ea.canonical == Canonical::Q8 && b_is_float {
            let (codes_b, params_b) = crate::cohere_asr::quantize_q8_0_rows(&vals_b, rows_b, k);
            let params_b: &[u8] = bytemuck::cast_slice(&params_b);
            ([sc.codes(ea), &codes_b].concat(), [sc.params(ea), params_b].concat(), Canonical::Q8)
        } else {
            let mut vals_a = dequant_gguf_f32(g, a_name)?;
            if let Some(sa) = crate::qwen35::nvfp4_weight_scale(g, a_name)?.filter(|&v| v != 1.0) {
                for v in &mut vals_a { *v *= sa; }
            }
            let bits: Vec<u16> = vals_a.iter().chain(&vals_b).map(|&v| half::bf16::from_f32(v).to_bits()).collect();
            (bytemuck::cast_slice(&bits).to_vec(), Vec::new(), Canonical::Bf16)
        };
        let mut upload = |bytes: &[u8]| -> Result<usize> {
            let b = gpu.alloc(bytes.len() as u64)?;
            gpu.write_buf(&b, bytes)?;
            keep.push(b);
            Ok(keep.len() - 1)
        };
        let ci = upload(&codes)?;
        let pi = if params.is_empty() { i_dummy } else { upload(&params)? };
        sc.advise_dontneed(ea);
        sc.advise_dontneed(eb);
        Ok(Self { ci, pi, canon, k: k as u32, rows, wht128: false, ws: None })
    }

    /// `qwen4_mm` tile rows for an `M = 4 | 8` verify pass, or `None` to run the format's GEMV.
    /// `default_mm`: whether the tensor uses the tile without Neural Accelerators.
    ///
    /// Apple10+ (measured on a 20-core M5 Pro in Q8, K and IQ formats): a tile walks K in one threadgroup, so on
    /// few rows its latency loses to one GEMV row per simdgroup. The 32-row tile (`simdgroup_matrix`) wins from
    /// 1024 rows, and the 64-row tile, whose 16-row sub-tiles `matmul2d` accepts, once 8192 rows fill the GPU.
    /// The other formats take only the latter: a tile rounds weights and activations to half (0.3% of the output
    /// RMS, against 0.001% for the GEMV that M=1 also runs), which is worth it where it halves the time.
    fn verify_tile_rows(&self, gpu: &Gpu, m: u32, qctx: QuantCtx, default_mm: bool) -> Option<u32> {
        if !cfg!(target_os = "macos") || qctx.exact || !(4..=8).contains(&m) || self.k < 256 {
            return None;
        }
        if !gpu.has_nax() {
            return default_mm.then_some(32);
        }
        // Four tokens fill only half of an 8-token tile, so the GEMV wins on long rows until the K and IQ formats'
        // costlier block decode outweighs the tile's staging.
        let gemv_m4 = self.k >= 1024 && (self.canon == Canonical::Q8 || self.rows < 8192);
        if self.rows < if default_mm { 1024 } else { 8192 } || (m == 4 && gemv_m4) {
            return None;
        }
        Some(kernels::qwen4::mm8_tile_rows(gpu, self.rows))
    }

    /// The M5+ register tile for 2 to 16 tokens (`pipe_dense_verify_nax`): (activation buffer, weight rows, simdgroups
    /// along K). Q8_0 reads the quantized activations, BF16 and F16 the float ones; without that input, or in another
    /// format, the choice falls to the kernels below.
    ///
    /// Shapes measured on a 20-core M5 Pro at 8 tokens. Long rows want many simdgroups along K, and few rows want
    /// small tiles to reach every core: 260 x 8192 took 12.7 us with 16 x 16, 10.0 with 16 x 32 and 30 as a GEMV.
    /// From 8192 rows every shape runs at the memory's speed.
    fn nax_verify_tile(&self, gpu: &Gpu, m: u32, x_f32: usize, q8: usize, sa: usize, qctx: QuantCtx) -> Option<(usize, u32, u32)> {
        let x = match self.canon {
            Canonical::Q8 | Canonical::Q4_0 if sa != qctx.i_dummy => q8,
            Canonical::Bf16 | Canonical::F16 => x_f32,
            _ => return None,
        };
        let fits = (2..=qctx.nax_rows).contains(&m) && self.rows >= 32 && self.k % 32 == 0 && x != qctx.i_dummy;
        if !fits || qctx.exact || !kernels::qwen4::verify_nax_ok(gpu) {
            return None;
        }
        let (cols, splits) = match (self.rows, self.k) {
            (_, 8192..) => (16, 32),
            (..=512, _) => (16, 16),
            (_, ..=512) => (32, 4),
            _ => (32, 8),
        };
        Some((x, cols, splits))
    }

    #[allow(clippy::too_many_arguments)]
    fn pipe_m(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        m: u32,
        x_f32: usize,
        q8: usize,
        sa: usize,
        out: usize,
        qctx: QuantCtx,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        if let Some((x, cols, splits)) = self.nax_verify_tile(gpu, m, x_f32, q8, sa, qctx) {
            let p = kernels::qwen4::pipe_dense_verify_nax(
                gpu, self.canon, m, cols, splits, &keep[self.ci], &keep[self.pi], &keep[x], &keep[sa], &keep[out],
            )?;
            let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: 0 };
            return Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(cols), 1));
        }
        match self.canon {
            Canonical::Q8 => {
                // Apple10+: `verify_tile_rows` picks a faster kernel below 8192 rows and at M=4.
                let use_mma = cfg!(target_os = "macos")
                    && !qctx.exact
                    && self.rows >= if gpu.has_nax() { 8192 } else { 1024 }
                    && self.k >= 1024
                    && (5..=8).contains(&m);
                if use_mma {
                    let p = pipe_q8_m_mma(gpu, m, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                    let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: 0 };
                    return Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(64), 1));
                }
                if let Some(bm_mm) = self
                    .verify_tile_rows(gpu, m, qctx, self.rows >= 1024)
                    .filter(|_| self.k % 64 == 0 && q8 != qctx.i_dummy && sa != qctx.i_dummy)
                {
                    let p = kernels::qwen4::pipe_q4_mm_q8(
                        gpu,
                        Q4_MM_Q8,
                        0,
                        bm_mm,
                        8,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[out],
                        &keep[qctx.i_tab],
                        &keep[sa],
                    )?;
                    let pc = PcQ4Mm { m: self.rows, n: m, k: self.k, split_k: 1, hc: 1 };
                    return Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(bm_mm), 1));
                }
                // Keep `one_row = true` on Vulkan across all `m` (preserving exact M=1 vs M>=2
                // reduction-tree parity on `Q8_0` K=8192 Hyper-Connections and 8x occupancy on small rows);
                // on macOS Metal for `m >= 2` (`!qctx.exact`), `one_row = false` enables `gemv_q8.metal`
                // activation SLM caching across 8..16 rows/WG.
                let one_row = (!cfg!(target_os = "macos") || m == 1 || qctx.exact)
                    && self.rows <= 512
                    && self.k >= 2048;
                let two_rows = cfg!(target_os = "macos")
                    && !one_row
                    && !qctx.exact
                    && m >= 2
                    && self.rows >= if gpu.has_nax() { 512 } else { 256 };
                let p = pipe_q8_m_opt_rows(gpu, m, one_row, two_rows, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: 0 };
                let gx = if one_row {
                    self.rows
                } else if two_rows {
                    self.rows.div_ceil(16)
                } else {
                    self.rows.div_ceil(8)
                };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
            }
            Canonical::Q2K | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                let default_mm =
                    self.rows >= 256 && matches!(self.canon, Canonical::Q4K | Canonical::Q5K | Canonical::Q6K);
                if let Some(bm_mm) = self
                    .verify_tile_rows(gpu, m, qctx, default_mm)
                    .filter(|_| self.k % 256 == 0 && (q8 != qctx.i_dummy || x_f32 != qctx.i_dummy))
                {
                    let bn_mm = 8u32;
                    let p = if q8 != qctx.i_dummy && sa != qctx.i_dummy {
                        kernels::qwen4::pipe_q4_mm_q8(
                            gpu,
                            canonical_mm_fmt(self.canon),
                            0,
                            bm_mm,
                            bn_mm,
                            &keep[self.ci],
                            &keep[self.pi],
                            &keep[q8],
                            &keep[out],
                            &keep[qctx.i_tab],
                            &keep[sa],
                        )?
                    } else {
                        pipe_q4_mm(
                            gpu,
                            canonical_mm_fmt(self.canon),
                            false,
                            0,
                            bm_mm,
                            bn_mm,
                            &keep[self.ci],
                            &keep[self.pi],
                            &keep[x_f32],
                            &keep[out],
                            &keep[qctx.i_tab],
                            &keep[qctx.i_dummy],
                        )?
                    };
                    let pc = PcQ4Mm {
                        m: self.rows,
                        n: m,
                        k: self.k,
                        split_k: 1,
                        hc: 1,
                    };
                    return Ok((
                        push_pipe(pipes, p),
                        bytemuck::bytes_of(&pc).to_vec(),
                        self.rows.div_ceil(bm_mm),
                        1,
                    ));
                }
                let nb1_q6k = self.canon == Canonical::Q6K && self.k == 256;
                let xe = nb1_q6k && cfg!(target_os = "linux") && gpu.coopmat.f16_m == 8;
                let rdna_nb1 = nb1_q6k
                    && cfg!(target_os = "linux")
                    && gpu.coop_mat_i8_rdna3
                    && gpu.subgroup.1 <= 32
                    && gpu.subgroup.2 >= 32;
                let metal_nb1 = nb1_q6k && cfg!(target_os = "macos");
                let metal_two = cfg!(target_os = "macos")
                    && !nb1_q6k
                    && m >= 1
                    && !qctx.exact
                    && matches!(self.canon, Canonical::Q4K | Canonical::Q5K | Canonical::Q6K)
                    && self.rows >= 512;
                let spec5_m1 = if m == 1 && (self.k / 256) <= 16 {
                    self.k / 256
                } else {
                    0
                };
                let kq_contig_binds = [
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[out],
                    &keep[out],
                    &keep[out],
                    &keep[out],
                    &keep[out],
                    &keep[out],
                    &keep[out],
                    &keep[out],
                ];
                let p = if xe {
                    gpu.new_pipe(
                        kernels::KQ_SPV,
                        &[&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out]],
                        8,
                        256,
                        &[(0, 7), (1, 192), (2, 18), (3, m), (4, 1), (5, 0), (6, 1)],
                    )?
                } else if rdna_nb1 {
                    // Pack 4 independent K=256 Q6_K rows per 32 lanes (`SINGLE_BLOCK=true`, 32 rows/WG).
                    // Use Wave32 for M <= 4 and RADV's native Wave64 for M > 4 to avoid VGPR pressure.
                    if m <= 4 {
                        gpu.new_pipe_sg(
                            kernels::KQ_SPV,
                            &kq_contig_binds,
                            8,
                            256,
                            &[(0, 7), (1, 192), (2, 18), (3, m), (4, 1), (5, 0), (6, 1)],
                            32,
                        )?
                    } else {
                        gpu.new_pipe(
                            kernels::KQ_SPV,
                            &kq_contig_binds,
                            8,
                            256,
                            &[(0, 7), (1, 192), (2, 18), (3, m), (4, 1), (5, 0), (6, 1)],
                        )?
                    }
                } else if metal_nb1 {
                    pipe_kq_contig_m_spec(gpu, self.canon, m, 1, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?
                } else if metal_two {
                    kernels::inkling::pipe_kq_contig_m_spec_rows(gpu, self.canon, m, spec5_m1, true, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?
                } else if m == 1 {
                    kernels::inkling::pipe_kq_single(gpu, self.canon, self.k,
                        [&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out]])?
                } else {
                    pipe_kq_contig_m(gpu, self.canon, m, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?
                };
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                let gx = self.rows.div_ceil(if xe || rdna_nb1 { 32 } else if metal_nb1 || metal_two { 16 } else { 8 });
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
            }
            Canonical::Bf16 | Canonical::F16 if x_f32 != qctx.i_dummy => {
                // Always read the float activations: callers quantize only for tensors that need it, so for BF16/F16
                // `q8` may never have been written (Qwen4's BF16 PLE key/value projections).
                let d = &keep[qctx.i_dummy];
                // For M >= 4 on Apple Silicon, `one_row = false` on `rows >= 128` (`w_router` 256x2048,
                // `output_hc_down` 256x8192, `indexer.k_proj` 128x2048) caches activations in 8 KiB `sh_x`
                // across 8 rows/WG (8x less activation DRAM traffic and zero 256-thread barrier per row!).
                let one_row = if cfg!(target_os = "macos") && m >= 4 && !qctx.exact {
                    self.rows < 128 && self.k >= 1024
                } else {
                    self.rows <= 264 && self.k >= 1024
                };
                let is_f16 = u32::from(self.canon == Canonical::F16);
                let p = pipe_q4_op(gpu, Q4_OP_GEMV_BF16, m, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let push = q4_op_push(Q4_OP_GEMV_BF16, self.rows, self.k, one_row as u32, is_f16, 0, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            Canonical::Q4_0
            | Canonical::Q4_1
            | Canonical::Q5_0
            | Canonical::Q5_1
            | Canonical::Iq4Nl
            | Canonical::Iq4Xs
            | Canonical::Iq3S
            | Canonical::Iq3Xxs
            | Canonical::Iq2S
            | Canonical::Iq2Xs
            | Canonical::Iq2Xxs
            | Canonical::Iq1S
            | Canonical::Iq1M
            | Canonical::Mxfp4
            | Canonical::Bf16
            | Canonical::F16 => {
                let k_align = if matches!(self.canon, Canonical::Bf16 | Canonical::F16) {
                    64u32
                } else {
                    (self.canon.block_elems() as u32).max(64)
                };
                if let Some(bm_mm) = self
                    .verify_tile_rows(gpu, m, qctx, false)
                    .filter(|_| self.k % k_align == 0 && (q8 != qctx.i_dummy || x_f32 != qctx.i_dummy))
                {
                    let p = if q8 != qctx.i_dummy && sa != qctx.i_dummy {
                        kernels::qwen4::pipe_q4_mm_q8(
                            gpu,
                            canonical_mm_fmt(self.canon),
                            0,
                            bm_mm,
                            8,
                            &keep[self.ci],
                            &keep[self.pi],
                            &keep[q8],
                            &keep[out],
                            &keep[qctx.i_tab],
                            &keep[sa],
                        )?
                    } else {
                        pipe_q4_mm(
                            gpu,
                            canonical_mm_fmt(self.canon),
                            false,
                            0,
                            bm_mm,
                            8,
                            &keep[self.ci],
                            &keep[self.pi],
                            &keep[x_f32],
                            &keep[out],
                            &keep[qctx.i_tab],
                            &keep[qctx.i_dummy],
                        )?
                    };
                    let pc = PcQ4Mm { m: self.rows, n: m, k: self.k, split_k: 1, hc: 1 };
                    return Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(bm_mm), 1));
                }
                let fmt = misc_fmt(self.canon)?;
                let nb = if matches!(self.canon, Canonical::Bf16 | Canonical::F16) {
                    self.k / 32
                } else {
                    self.k / self.canon.block_elems() as u32
                };
                if (m as usize) <= 8 {
                    let two_rows = cfg!(target_os = "macos")
                        && m >= 1
                        && !qctx.exact
                        && self.rows >= 128
                        && matches!(
                            self.canon,
                            Canonical::Iq4Xs
                                | Canonical::Iq4Nl
                                | Canonical::Iq3S
                                | Canonical::Iq3Xxs
                                | Canonical::Q2K
                                | Canonical::Q3K
                                | Canonical::Q4_0
                                | Canonical::Q4_1
                                | Canonical::Q5_0
                                | Canonical::Iq2S
                                | Canonical::Iq2Xs
                                | Canonical::Iq2Xxs
                                | Canonical::Iq1S
                                | Canonical::Iq1M
                        );
                    let p = kernels::inkling::pipe_id_misc_m_tab_rows(
                        gpu,
                        fmt,
                        m,
                        two_rows,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[sa],
                        &keep[qctx.i_dense_dedup[m as usize]],
                        &keep[qctx.i_ones_rw],
                        &keep[out],
                        &keep[qctx.i_tab],
                    )?;
                    let pc = PcIdMisc {
                        n_rows: self.rows,
                        n_blocks: nb,
                        act_stride_u32: self.k / 4,
                        sa_stride: self.k / 32,
                        apply_rw: 1,
                    };
                    Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(if two_rows { 16 } else { 8 }), 1))
                } else {
                    let p = pipe_id_misc_m_tab(
                        gpu,
                        fmt,
                        1,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[sa],
                        &keep[qctx.i_zero_ids],
                        &keep[qctx.i_ones_rw],
                        &keep[out],
                        &keep[qctx.i_tab],
                    )?;
                    let pc = PcIdMisc {
                        n_rows: self.rows,
                        n_blocks: nb,
                        act_stride_u32: self.k / 4,
                        sa_stride: self.k / 32,
                        apply_rw: 1,
                    };
                    Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), m))
                }
            }
            Canonical::Nvfp4 => {
                let extra = !cfg!(target_os = "macos") && (m == 2 || m == 4);
                let ws_buf = &keep[self.ws.unwrap_or(qctx.i_ones_ws)];
                let p = if extra {
                    kernels::inkling::pipe_nvfp4_id_dense_rows(
                        gpu,
                        m,
                        self.k <= 2048,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[sa],
                        &keep[qctx.i_zero_ids],
                        ws_buf,
                        &keep[qctx.i_ones_rw],
                        &keep[out],
                    )?
                } else {
                    kernels::inkling::pipe_nvfp4_id_m(
                        gpu,
                        1,
                        &keep[self.ci],
                        &keep[self.pi],
                        &keep[q8],
                        &keep[sa],
                        &keep[qctx.i_zero_ids],
                        ws_buf,
                        &keep[qctx.i_ones_rw],
                        &keep[out],
                    )?
                };
                let pc = kernels::inkling::PcNvfp4Id {
                    n_rows: self.rows,
                    n_blocks64: self.k / 64,
                    act_stride_u32: self.k / 4,
                    sa_stride: self.k / 32,
                    apply_rw: 1,
                };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), if extra { 1 } else { m }))
            }
            Canonical::F32 => {
                let d = &keep[qctx.i_dummy];
                let p = pipe_ink_op_m(gpu, OP_GEMV_F32, m, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let one_row = self.rows <= 128;
                let push = ink_op_push(OP_GEMV_F32, self.rows, self.k, 0, one_row as u32, self.k, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
        }
    }
}

pub(crate) struct ExpsW {
    pub ci: usize,
    pub pi: usize,
    pub stage_ci: [usize; 2],
    pub stage_pi: [usize; 2],
    pub canon: Canonical,
    pub k: u32,
    pub rows: u32,
    pub exp_c_bytes: u32,
    pub exp_p_bytes: u32,
    pub pinned_params: bool,
    /// Per-expert `[n_expert]` NVFP4 companion `.scale` buffer (`keep` index); `None` = all-1.0 or non-NVFP4.
    pub ws: Option<usize>,
}

impl ExpsW {
    fn upload_nvfp4_scales(gpu: &Gpu, g: &Gguf, keep: &mut Vec<Buf>, name: &str, n_exp: usize) -> Result<Option<usize>> {
        match crate::qwen35::nvfp4_expert_scales(g, name, n_exp)? {
            Some(scales) => Ok(Some(upload_f32(keep, gpu, &scales)?)),
            None => Ok(None),
        }
    }

    fn upload(gpu: &Gpu, g: &Gguf, sc: &Sidecar, keep: &mut Vec<Buf>, i_dummy: usize, name: &str, n_exp: usize) -> Result<Self> {
        let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
        let k = dims[0] as u32;
        let rows = dims[1] as u32;
        let ws = if canon == Canonical::Nvfp4 {
            Self::upload_nvfp4_scales(gpu, g, keep, name, n_exp)?
        } else {
            None
        };
        Ok(Self {
            ci,
            pi,
            stage_ci: [ci, ci],
            stage_pi: [pi, pi],
            canon,
            k,
            rows,
            exp_c_bytes: 0,
            exp_p_bytes: 0,
            pinned_params: false,
            ws,
        })
    }

    fn stub(i_dummy: usize, canon: Canonical) -> Self {
        Self {
            ci: i_dummy,
            pi: i_dummy,
            stage_ci: [i_dummy, i_dummy],
            stage_pi: [i_dummy, i_dummy],
            canon,
            k: 256,
            rows: 1,
            exp_c_bytes: 0,
            exp_p_bytes: 0,
            pinned_params: false,
            ws: None,
        }
    }

    fn from_stream(b: crate::moe_stream::StreamProjBinding, ws: Option<usize>) -> Result<Self> {
        anyhow::ensure!(
            b.pinned_params || ws.is_none(),
            "NVMe MoE streaming with per-expert NVFP4 .scale tensors requires pinned expert params"
        );
        Ok(Self {
            ci: b.pool_ci,
            pi: b.pool_pi,
            stage_ci: b.stage_ci,
            stage_pi: b.stage_pi,
            canon: b.canon,
            k: b.k,
            rows: b.rows,
            exp_c_bytes: b.exp_c_bytes,
            exp_p_bytes: b.exp_p_bytes,
            pinned_params: b.pinned_params,
            ws,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn pipe_m(
        &self,
        gpu: &Gpu,
        keep: &[Buf],
        pipes: &mut Vec<Pipe>,
        m: u32,
        q8: usize,
        sa: usize,
        ids_or_dedup: usize,
        rw: usize,
        out: usize,
        apply_rw: u32,
        k_exp: u32,
        qctx: QuantCtx,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        if self.canon == Canonical::Nvfp4 {
            let ws_buf = &keep[self.ws.unwrap_or(qctx.i_ones_ws)];
            let p = if self.exp_c_bytes == 0 {
                kernels::inkling::pipe_nvfp4_id_m(
                    gpu,
                    m,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[ids_or_dedup],
                    ws_buf,
                    &keep[rw],
                    &keep[out],
                )?
            } else {
                kernels::inkling::pipe_nvfp4_id_m_strided(
                    gpu,
                    m,
                    false,
                    false,
                    self.exp_c_bytes,
                    self.exp_p_bytes,
                    self.pinned_params,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[ids_or_dedup],
                    ws_buf,
                    &keep[rw],
                    &keep[out],
                )?
            };
            let pc = kernels::inkling::PcNvfp4Id {
                n_rows: self.rows,
                n_blocks64: self.k / 64,
                act_stride_u32: if apply_rw != 0 || m > 1 { self.k / 4 } else { 0 },
                sa_stride: if apply_rw != 0 || m > 1 { self.k / 32 } else { 0 },
                apply_rw,
            };
            return Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), m * k_exp));
        }
        let fmt = misc_fmt(self.canon)?;
        let nb = if matches!(self.canon, Canonical::Bf16 | Canonical::F16) {
            self.k / 32
        } else {
            self.k / self.canon.block_elems() as u32
        };
        let supports_4rows = matches!(
            self.canon,
            Canonical::Iq4Xs
                | Canonical::Iq4Nl
                | Canonical::Iq3S
                | Canonical::Iq3Xxs
                | Canonical::Q2K
                | Canonical::Q3K
                | Canonical::Q4K
                | Canonical::Q5K
                | Canonical::Q6K
                | Canonical::Q8
                | Canonical::Q4_0
                | Canonical::Q4_1
                | Canonical::Q5_0
                | Canonical::Iq2S
                | Canonical::Iq2Xs
                | Canonical::Iq2Xxs
                | Canonical::Iq1S
                | Canonical::Iq1M
        );
        let supports_8rows = supports_4rows
            && !matches!(self.canon, Canonical::Q8 | Canonical::Q4_0 | Canonical::Q4_1 | Canonical::Q5_0 | Canonical::Iq4Nl);
        let rows_per_sg: u32 = if cfg!(target_os = "macos") && m >= 1 && !qctx.exact && self.rows >= 128 && supports_4rows {
            if m == 1 {
                2
            } else if self.rows >= 2048 && self.k <= 512 && supports_8rows {
                8
            } else if self.rows >= 512 {
                4
            } else {
                2
            }
        } else {
            1
        };
        // On Metal at M=1, fix the generic-branch block count at compile time so
        // `gemv_id_misc` sizes its half2 activation / scale SLM to K instead of
        // the K=4096 maximum (halves SLM at K=2048, enabling more WGs/core).
        let fixed_blocks = if cfg!(target_os = "macos")
            && m == 1
            && matches!(
                self.canon,
                Canonical::Iq4Xs
                    | Canonical::Q2K
                    | Canonical::Q3K
                    | Canonical::Q4K
                    | Canonical::Q5K
                    | Canonical::Q6K
                    | Canonical::Q5_1
                    | Canonical::Iq3S
                    | Canonical::Iq3Xxs
                    | Canonical::Iq2S
                    | Canonical::Iq2Xs
                    | Canonical::Iq2Xxs
                    | Canonical::Iq1S
                    | Canonical::Iq1M
            )
        {
            nb
        } else {
            0
        };
        let p = if self.exp_c_bytes == 0 {
            kernels::inkling::pipe_id_misc_m_tab_r_blocks(
                gpu,
                fmt,
                m,
                rows_per_sg,
                fixed_blocks,
                &keep[self.ci],
                &keep[self.pi],
                &keep[q8],
                &keep[sa],
                &keep[ids_or_dedup],
                &keep[rw],
                &keep[out],
                &keep[qctx.i_tab],
            )?
        } else {
            kernels::inkling::pipe_id_misc_m_tab_strided_blocks(
                gpu,
                fmt,
                m,
                rows_per_sg >= 2,
                fixed_blocks,
                self.exp_c_bytes,
                self.exp_p_bytes,
                self.pinned_params,
                &keep[self.ci],
                &keep[self.pi],
                &keep[q8],
                &keep[sa],
                &keep[ids_or_dedup],
                &keep[rw],
                &keep[out],
                &keep[qctx.i_tab],
            )?
        };
        let pc = PcIdMisc {
            n_rows: self.rows,
            n_blocks: nb,
            act_stride_u32: if apply_rw != 0 || m > 1 { self.k / 4 } else { 0 },
            sa_stride: if apply_rw != 0 || m > 1 { self.k / 32 } else { 0 },
            // Metal maps a gate/up slot to its token row with `slot / top_k` (high byte, 0 = 8).
            apply_rw: if cfg!(target_os = "macos") && k_exp != 8 { apply_rw | (k_exp << 24) } else { apply_rw },
        };
        let eff_rps = if self.exp_c_bytes != 0 { rows_per_sg.min(2) } else { rows_per_sg };
        Ok((
            push_pipe(pipes, p),
            bytemuck::bytes_of(&pc).to_vec(),
            self.rows.div_ceil(eff_rps * 8),
            m * k_exp,
        ))
    }
}

pub(crate) struct PleWeights {
    pub w_key: DenseW,
    pub w_val: DenseW,
    pub i_norms_cat: usize, // [w_norm_key | w_norm_query | w_norm_conv]
    pub i_conv_w: usize,    // F32 [hc_dim, 4]
}

pub(crate) enum MixerW {
    Gdn {
        gdn_idx: u32,
        w_qkvz: DenseW,
        w_ba: DenseW,
        i_conv_w: usize,
        i_ssm_dt: usize,
        i_ssm_a: usize,
        i_ssm_norm: usize,
        w_out: DenseW,
    },
    Qsa {
        qsa_idx: u32,
        w_q: DenseW,
        w_k: DenseW,
        w_v: DenseW,
        i_qk_norms: usize, // [q_norm(256) | k_norm(256)]
        w_idx_q: DenseW,
        w_idx_k: DenseW,
        i_idx_norms: usize, // [idx_q_norm(128) | idx_k_norm(128)]
        w_out: DenseW,
    },
}

pub(crate) struct BlockW {
    pub ple: Option<PleWeights>,
    pub i_hc_attn_norm: usize,
    pub w_hc_attn_down: DenseW,
    pub w_hc_attn_up: DenseW,
    pub mixer: MixerW,
    pub i_hc_ffn_norm: usize,
    pub w_hc_ffn_down: DenseW,
    pub w_hc_ffn_up: DenseW,
    pub w_router: DenseW,
    pub w_gate_exps: ExpsW,
    pub w_up_exps: ExpsW,
    pub w_down_exps: ExpsW,
    pub i_shexp_gate_w: usize,
    pub w_sh_gate_up: Option<DenseW>,
    pub w_sh_gate: DenseW,
    pub w_sh_up: DenseW,
    pub w_sh_down: DenseW,
}

pub(crate) struct MtpW {
    pub i_enorm_hnorm: usize, // [enorm(n_embd) | hnorm(hc*n_embd)]
    pub w_eh_proj: DenseW,
    pub block: BlockW,
    pub i_hc_head_norm: usize,
    pub w_hc_head_down: DenseW,
    pub w_hc_head_up: DenseW,
}

struct AttentionBank {
    kv: Buf,
    pool: Buf,
    /// Token rows this bank's storage holds (multiple of 4, <= ctx): its layer stride, not its validity.
    cap: usize,
    /// Rows to keep on eviction. Compact auto banks can start smaller than a growth step.
    empty_cap: usize,
    tokens: Vec<u32>,
    mtp_kv_len: usize,
    last_prompt_len: usize,
    last_used_tick: u64,
    /// Shortlist epoch in which `tokens[..shortlist_observed_len]` were observed by DFlash-2.
    #[cfg(target_os = "macos")]
    shortlist_epoch: u64,
    #[cfg(target_os = "macos")]
    shortlist_observed_len: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AnchorBank {
    /// `--slots 1`: shares the single live `i_kv_cache` / `i_idx_pool` (`validated against gpu_kv_tokens`).
    Unbanked,
    /// Mid-prefill periodic anchor whose recurrent state was snapshotted before the prompt-end KV bank sync.
    PendingLive,
    /// Backed by `attn_banks[idx]` (`tokens` is a valid prefix of `attn_banks[idx].tokens`).
    Bank(usize),
    /// Live-only one-off anchor (the `/v1/decisions` shared state prefix and its kin): validated
    /// against `gpu_kv_tokens` like `Unbanked`, never admitted to `attn_banks`, cleared on live
    /// reset, never session-owned, and the first eviction victim of any persistent save.
    Ephemeral,
}

/// `PrefixSlot::worth`: what a token of prefill that an anchor saves counts for when choosing which one to evict.
/// A spare just before the prompt end only ever takes a free slot, and goes first.
const SPARE: usize = 0;
/// A chunk end: some later prompt may leave this one after it.
const GUESS: usize = 1;
/// A place where a prompt or reply ended, a client's breakpoint, or where two prompts did part.
const KNOWN: usize = 4;

struct PrefixSlot {
    bank: AnchorBank,
    tokens: Vec<u32>,
    has_mtp: bool,
    /// First position of the drafter's context window this anchor holds: `[df2_from, tokens.len())` of its ring rows
    /// are real, and none are when it equals the length. Prefill feeds the drafter only the last window of a prompt.
    /// Earlier rows are zeros or older rows of the same text. The drafter reads its whole window all the same: that can
    /// cost accepted drafts but never changes the text, as every draft is verified.
    df2_from: usize,
    kind: prefix_cache::AnchorKind,
    /// `SPARE`, `GUESS` or `KNOWN`.
    worth: usize,
    last_used_tick: u64,
    i_gdn: usize,
    i_gconv: usize,
    i_pconv: usize,
    i_mtp_h: usize,
    i_res_end: usize,
    i_idx_tail: usize,
    i_df2_kv: Option<usize>,
    tail_base_slot: u32,
    has_res_end: bool,
    exact_pred: Option<u32>,
    exact_logits: Option<Vec<f32>>,
    /// A paused generation resumes from this anchor (`park_turn_end`): neither it nor its bank
    /// is evicted while the request that parked it still holds its lease.
    park: prefix_cache::ParkPin,
}

/// `QWEN4_EXACT_VERIFY=1`: batched (M>1) kernels compute every row exactly as M=1 decode does, so MTP's verify
/// gives plain greedy decoding's tokens bit for bit, provided `LUNATIC_MTL_MATH=safe` is set too (fast math reorders
/// sums differently at each width). Costs some batched speed on Apple9+ (M3/M4) and later,
/// but is faster on Apple8 (M2), where the batched hardware-matrix/two-row verify shapes are slower.
/// Default: on for Apple8; `QWEN4_EXACT_VERIFY=0` forces it off, `=1` forces it on.
fn exact_verify(gpu: &Gpu) -> bool {
    match std::env::var("QWEN4_EXACT_VERIFY").as_deref() {
        Ok("1") | Ok("true") => true,
        Ok("0") | Ok("false") => false,
        _ => gpu.apple_family() == 8,
    }
}

/// History banks grow in these steps. Explicit banks also start here unless full banks are requested.
const BANK_STEP: usize = 4096;
/// Rows of headroom a growing bank gets beyond what it needs now, so a conversation grows every few turns, not each.
const BANK_HEADROOM: usize = 8192;

fn full_banks() -> bool {
    matches!(std::env::var("QWEN4_FULL_BANKS").ok().as_deref(), Some("1") | Some("true"))
}

fn initial_bank_capacity(ctx: usize) -> usize {
    if full_banks() { ctx } else { BANK_STEP.min(ctx) & !3 }
}

/// Conservative KV cache GPU byte budget for `PleTable` RAM-headroom sizing.
/// Budgets full `ctx_aligned` capacity for the live cache plus every extra history bank even when
/// macOS banks grow lazily: on 48 GiB UMA under `--ctx 262144 --slots 3`, letting `PleTable` switch
/// to demand-paged `mmap` creates OS page-cache pressure against wired GPU weights and growing KV
/// banks, whereas `F_NOCACHE` `pread` avoids page-cache contention.
fn ple_est_kv_total_bytes(ctx_aligned: usize, est_kv_tok_bytes: u64, slots: usize) -> u64 {
    let extra_banks = if slots > 1 { slots as u64 } else { 1 };
    (ctx_aligned as u64)
        .saturating_mul(est_kv_tok_bytes)
        .saturating_mul(1u64.saturating_add(extra_banks))
}

fn grown_bank_capacity(need: usize, ctx: usize) -> usize {
    ((need + BANK_HEADROOM).div_ceil(BANK_STEP) * BANK_STEP).min(ctx).max(need)
}

/// (kv, pool) bytes for a bank of `cap` rows, scaled from the live caches' full-context sizes.
fn bank_storage_bytes(full_kv: u64, full_pool: u64, ctx: usize, cap: usize) -> (u64, u64) {
    if cap >= ctx {
        return (full_kv, full_pool);
    }
    (full_kv / ctx as u64 * cap as u64, full_pool / (ctx as u64 / 4) * (cap as u64 / 4))
}

/// Storage a bank keeps while it has nothing to hold: a bank is never without buffers.
const MIN_BANK_ROWS: usize = 4;

/// (kv, pool) storage for a bank. If it fails, `gpu.allocated` is as before (dropping a `Buf` does not uncount it).
fn alloc_bank(gpu: &Gpu, kv_b: u64, pool_b: u64) -> Result<(Buf, Buf)> {
    let before = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
    let bufs = gpu.alloc(kv_b).and_then(|kv| Ok((kv, gpu.alloc(pool_b)?)));
    if bufs.is_err() {
        let counted = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) - before;
        gpu.allocated.fetch_sub(counted, std::sync::atomic::Ordering::Relaxed);
    }
    bufs
}

/// Breakpoints with fewer prompt tokens than this after them get no anchor of their own.
const MIN_BREAKPOINT_TAIL: usize = 256;

/// Prompts with this many tokens to prefill also save their state `SPARE_TAIL` tokens before the end. A prompt that
/// differs only in its last words then resumes there, for one more pass (~70 ms on an M5 Pro, about 1% of the prefill).
const SPARE_MIN_PREFILL: usize = 8192;
const SPARE_TAIL: usize = 32;

/// Save an anchor where a prompt parts from a cached one if the next to part there prefills this much less.
const MIN_SPLIT_GAIN: usize = 1024;

/// Anchors to aim for per history bank on a Mac with room: the latest prompt end and turn end, the last chunk end
/// before them, and the system prompt.
const ANCHORS_PER_BANK: usize = 4;

/// Macs above 24 GB get `ANCHORS_PER_BANK`, extra banks beside `--slots`, and a cap on how far banks may grow. Smaller
/// ones stream experts into the same memory, and other GPUs report it differently.
fn roomy_mac(gpu: &Gpu) -> bool {
    cfg!(target_os = "macos") && gpu.total_heap_bytes() > 24 << 30
}

/// Most of the GPU working set the prompt cache may fill, counting everything else already allocated.
fn cache_cap(heap: u64) -> u64 {
    heap - heap / 50
}

/// Bonus recurrent anchors may use up to this much memory (beyond one per bank), still under the 90% heap soft cap.
const BONUS_ANCHOR_CAP_BYTES: u64 = 6 << 30;

/// Recurrent anchors kept per prompt-history bank (`QWEN4_ANCHORS_PER_SLOT`, default 16): enough for eight busy
/// agents to keep fork points across a whole multi-turn history.
fn anchors_per_slot() -> usize {
    std::env::var("QWEN4_ANCHORS_PER_SLOT").ok().and_then(|s| s.parse().ok()).unwrap_or(16).clamp(1, 64)
}

/// Periodic prefill anchors at every chunk end by default (`QWEN4_ANCHOR_STRIDE` overrides): prefill already splits
/// there, so an anchor costs one recurrent-state copy and never changes the floating-point path. A second agent
/// sharing a long system prefix then resumes within one chunk of where the prefixes part.
fn anchor_stride(chunk_cap: usize) -> usize {
    std::env::var("QWEN4_ANCHOR_STRIDE").ok().and_then(|s| s.parse().ok()).unwrap_or(chunk_cap).clamp(16, 8192)
}

/// Auto-discover an external sibling `mtp-*.gguf` (or `LUNATIC_QWEN4_MTP` / `../MTP/mtp-*.gguf`)
/// holding `blk.{n_layer}.nextn.eh_proj.weight` (used by `ggml-org`, `unsloth`, and `OpenUncensored`).
pub fn find_external_mtp_gguf(model_path: &Path, n_layer: usize) -> Option<std::path::PathBuf> {
    let target = format!("blk.{n_layer}.nextn.eh_proj.weight");
    let has_mtp_blk = |p: &Path| -> bool {
        p.is_file()
            && Gguf::open_header_only(p)
                .map(|(_, ts, _)| ts.iter().any(|t| t.name == target))
                .unwrap_or(false)
    };
    if let Ok(ov) = std::env::var("LUNATIC_QWEN4_MTP") {
        if !ov.is_empty() {
            let p = std::path::PathBuf::from(ov);
            if has_mtp_blk(&p) {
                return Some(p);
            }
        }
    }
    let dir = model_path.parent()?;
    let mut dirs = vec![dir.to_path_buf(), dir.join("MTP")];
    if let Some(parent) = dir.parent() {
        dirs.push(parent.join("MTP"));
    }
    for d in dirs {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        let mut cands: Vec<std::path::PathBuf> = rd
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p != model_path
                    && p.extension().and_then(|s| s.to_str()) == Some("gguf")
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .map(|n| n.to_ascii_lowercase().contains("mtp"))
                        .unwrap_or(false)
            })
            .collect();
        cands.sort();
        for c in cands {
            if has_mtp_blk(&c) {
                return Some(c);
            }
        }
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PrefillTailHead {
    None,
    Argmax,
    Ranked(u32),
    FullLogits,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VerifyLogits {
    /// Greedy argmax only (no full `i_logits` readback).
    Argmax,
    /// Ranked exact top-`k` logits (`1..=64`, `-inf` elsewhere) + exact argmax for sampling.
    Ranked(u32),
    /// Full exact logits for all vocab tokens (used by `eval_logits`, `qwen4_divergence`, tests).
    Full,
}

#[inline]
fn ranked_verify_mode_for_sample(sc: &SampleCfg, _m: usize) -> VerifyLogits {
    // True 5+3 split ranking (w0 5-bit + w1 3-bit residual) beats single-pass full 8-bit (`most=0`)
    // on M5 Pro across M=1..24 (`1.46x-1.64x` at realistic survival, `1.05x-1.30x` at 50% survival)
    // while enabling compact sparse-tile CPU sampling.
    let cap = kernels::qwen4_lm_head::LM_HEAD_RANKED_MAX_K;
    if sc.top_k > 0 && sc.top_k <= cap {
        VerifyLogits::Ranked(sc.top_k)
    } else {
        VerifyLogits::Full
    }
}

pub use kernels::qwen4::Qwen4KvFmt;

/// Minimum prompt length cached in a batched slot's per-slot prefix snapshot (`--slots > 1`).
const Q4_BATCH_PREFIX_MIN: usize = 16;

struct Q4BatchSlotSnap {
    i_gdn: usize,
    i_gconv: usize,
    i_pconv: usize,
    i_idx_tail: usize,
    tail_base: u32,
    tokens: Vec<u32>,
}

pub struct Qwen4Gpu {
    pub cfg: Qwen4Config,
    pub ctx: u32,
    pub batch_m: usize,
    pub has_mtp: bool,
    pub kv_fmt: Qwen4KvFmt,
    pub gdn_f16: bool,
    pub replay_ssm: bool,
    pub last_prefix_hit: usize,
    pub dflash2: Option<Qwen4DFlash2Gpu>,
    /// Exact multi-child tree rejection sampling for `T > 0` (`true` by default; `LUNATIC_SPEC_REJECT=0` /
    /// `--spec-reject off` disables it for exact seeded-reply identity with plain sampling).
    spec_reject: bool,
    think_open_id: Option<u32>,
    think_close_id: Option<u32>,
    /// Opt-in `<think>`-only entropy-adaptive relaxed verification (`LUNATIC_Q4_RELAX_THINK`, default `None`).
    relax_think: Option<RelaxThinkCfg>,
    /// Measured at load on Metal when a DFlash-2 drafter is present.
    step_costs: Option<CostTable>,
    verify_budget: VerifyBudget,
    lookup_acceptance: LookupAcceptance,
    spec_gov: SpecGovernor,
    steps_m1: Vec<Q4Step>,
    steps_batch: Option<Vec<Q4Step>>,
    cmd_m1: RecordedCmd,
    cmd_m1_short: Option<RecordedCmd>,
    cmd_out_head: RecordedCmd,
    cmd_out_head_m8: Option<RecordedCmd>,
    cmd_out_logits_m1: RecordedCmd,
    cmd_out_ranked_m1: Option<RecordedCmd>,
    cmd_lm_full_m1: Option<RecordedCmd>,
    cmd_lm_full_batch: Vec<Option<RecordedCmd>>,
    /// By `(rows, short QSA)`: the verify graph whose head computes every logit, for T > 0.
    cmd_verify_logits: std::collections::HashMap<(usize, bool), LogitsGraph>,
    cmd_batch: Option<RecordedCmd>,
    cmd_batch_short: Option<RecordedCmd>,
    cmd_m2: Option<RecordedCmd>,
    cmd_m2_short: Option<RecordedCmd>,
    cmd_m4: Option<RecordedCmd>,
    cmd_m4_short: Option<RecordedCmd>,
    cmd_m8: Option<RecordedCmd>,
    cmd_m8_short: Option<RecordedCmd>,
    /// Opt-in exact-width verify graphs for 5..=7 rows on Apple9 (M4), avoiding padded M=8 work.
    cmd_verify_exact: Vec<Option<RecordedCmd>>,
    cmd_verify_exact_short: Vec<Option<RecordedCmd>>,
    cmd_verify_l0_split: Vec<Option<(RecordedCmd, RecordedCmd)>>,
    cmd_verify_l0_split_short: Vec<Option<(RecordedCmd, RecordedCmd)>>,
    cmd_replay_ssm: Option<RecordedCmd>,
    cmd_replay_ssm_8: Option<RecordedCmd>,
    cmd_mtp_step: Option<RecordedCmd>,
    cmd_mtp_kv_only: Option<RecordedCmd>,
    /// Single-submit fused `[copy h0 -> kv_catchup(a) -> copy h1 -> mtp_draft(b)]` for `n_draft=1` accepted rounds.
    cmd_mtp_acc_and_draft: Option<RecordedCmd>,
    /// Single-submit fused `[copy h0 -> mtp_draft(b)]` for `n_draft=1` rejected rounds.
    cmd_mtp_rej_and_draft: Option<RecordedCmd>,
    /// Pre-recorded GPU-to-GPU 32 KiB copies from `i_res_hc[slot]` -> `i_mtp_h_in` (avoids slow WC read_buf!).
    cmd_copy_res_to_mtp: Vec<RecordedCmd>,
    /// Pre-recorded GPU-to-GPU 32 KiB copy from `i_mtp_hc_out` -> `i_mtp_h_in` for chained drafting.
    cmd_copy_mtp_chain: Option<RecordedCmd>,
    prefill: Option<Qwen4Prefill>,
    pipes: Vec<Pipe>,
    // Drain outstanding writes before releasing their destinations (field drop order).
    moe_streamer: Option<crate::moe_stream::ModelMoeStreamer>,
    keep: Vec<Buf>,
    n_state_slots: usize,
    live_slot: usize,
    /// Concurrent decode slots (`--slots N`, N > 1): 0 = single-sequence engine with history banks.
    /// When > 0, user slot `s` (0..n_conc_slots) owns KV/index region and state slot `s + 1`;
    /// region/state slot 0 is the single-sequence scratch (per-slot prefill and the c=1 path).
    n_conc_slots: usize,
    /// Per-slot row strides (KV, index pool, raw ring) for the multislot frame (`frame[13..16]`).
    /// Zero when `n_conc_slots == 0`.
    ms_strides: [u32; 3],
    /// Per-slot prompt history (conc mode only) for PLE n-gram lookups.
    slot_hist: Vec<Vec<u32>>,
    /// Per-slot frozen post-prefill recurrent/idx-tail snapshots (`--slots > 1`; empty when `LUNATIC_NO_BATCH_PREFIX=1`).
    slot_prefix_snaps: Vec<Q4BatchSlotSnap>,
    /// Cached prefix tokens reused per slot by the most recent `prefill_ragged_slots` call.
    last_batch_prefix_hits: Vec<usize>,
    n_qsa_total: usize,
    // key buffer indices in `keep`
    i_res_hc: usize,
    /// `QWEN4_DEBUG_LAYER_DUMP=1` only: the residual after every block, M=1 rows then M=2 rows.
    dbg_layers: Option<usize>,
    i_ple_emb: usize,
    i_frame: usize,
    i_gdn_state: usize,
    gdn_state_bytes: usize,
    i_gdn_conv: usize,
    gdn_conv_bytes: usize,
    i_ple_conv: usize,
    ple_conv_bytes: usize,
    wb_backup: Option<(usize, usize, usize)>,
    i_idx_raw: usize,
    i_logits: usize,
    i_argmax: usize,
    /// Dynamic ranked-LM-head control buffer `[most, flags, survived, total]` when split `Q8_0` LM head is active.
    i_lm_cfg: Option<usize>,
    /// Compact surviving-tile list `[count, tile_0, ...]` (`u32::MAX` sentinel when full dense logits written).
    i_lm_tiles: Option<usize>,
    /// Indirect dispatch table for grouped MoE (`[gx_gu, tiles_gu, 1, 0, gx_dn, tiles_dn, 1, 0, ...]`).
    #[allow(dead_code)]
    i_moe_indirect: usize,
    // MTP buffers
    i_mtp_tok_emb: usize,
    i_mtp_tok_emb_a: usize,
    i_mtp_h_in: usize,
    i_mtp_frame: usize,
    i_mtp_frame_a: usize,
    i_mtp_argmax: usize,
    // GPU-resident recurrent checkpoints + decoupled multi-slot attention banks for O(1) ~0.6 ms
    // multi-agent history reuse, turn/periodic branching, exact-prompt retries, and MTP/DFlash2 speculation!
    i_kv_cache: usize,
    i_idx_pool: usize,
    kv_token_bytes: u64,
    attn_banks: Vec<AttentionBank>,
    prefix_slots: Vec<PrefixSlot>,
    cache_tick: u64,
    live_bank_idx: Option<usize>,
    live_restored_len: usize,
    /// Monotonic epoch bumped on every `df2.restart_shortlist` so warm banks from prior epochs
    /// (or partial checkpoints saved before `observe_tokens`) re-observe their cached prefix.
    #[cfg(target_os = "macos")]
    shortlist_epoch: u64,
    /// Number of prompt tokens passed to `df2.observe_tokens` on the last lane admission (for tests).
    #[cfg(target_os = "macos")]
    last_shortlist_observed_len: usize,
    restored_exact_pred: Option<u32>,
    restored_exact_has_res: bool,
    restored_exact_logits: Option<Vec<f32>>,
    gpu_kv_tokens: Vec<u32>,
    gpu_mtp_kv_tokens: Vec<u32>,
    gpu_df2_kv_tokens: Vec<u32>,
    /// `PrefixSlot::df2_from` of the live ring.
    df2_from: usize,
    bank_cap_bytes: Option<u64>,
    /// Where the prompt being served parts from a cached one, if the next prefill should save an anchor there.
    split_at: Option<usize>,
    prompt_hints: prefix_cache::PromptHints,
    last_prefix_report: prefix_cache::PrefixReport,
    // Host-side embedding + SSD PLE table
    emb_bytes: crate::moe_stream::HostEmbTable,
    emb_canon: Canonical,
    emb_row_bytes: usize,
    emb_scale: f32,
    ple_table: Option<PleTable>,
    _ext_mtp_sc: Option<Sidecar>,
    tok_hist: Vec<u32>,
    mtp_kv_len: u32,
    mrope_delta: i32,
    scratch_res_in: Vec<f32>,
    scratch_ple_in: Vec<f32>,
    cancel_flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    stream_bridges: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    stream_shexp_only: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    stream_hit_shexp: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    stream_miss_gate_up: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    #[cfg(target_os = "macos")]
    decode_ahead: Option<crate::qwen4_decode_ahead::Q4DecodeAheadGpu>,
    #[cfg(target_os = "macos")]
    stop_tokens: Vec<u32>,
    #[cfg(target_os = "macos")]
    da_single_vc_cache: std::collections::HashMap<(u32, u32, bool), RecordedCmd>,
    #[cfg(target_os = "macos")]
    da_single_dp_cmd: Option<RecordedCmd>,
    #[cfg(target_os = "macos")]
    da_lanes_vc_cache: std::collections::HashMap<(u32, u32, u32, bool), RecordedCmd>,
    #[cfg(target_os = "macos")]
    da_lanes_dp_cache: std::collections::HashMap<u32, RecordedCmd>,
    stream_miss_down_and_next: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    stream_miss_and_next: std::collections::HashMap<usize, Vec<RecordedCmd>>,
    la_horizons: Vec<usize>,
    i_exp_ids: usize,
    i_exp_rw: usize,
    i_dedup: usize,
    i_la_ids: usize,
    i_la_rw: usize,
    pub ple_io_secs: f64,
    pub elide_barriers: bool,
    /// `LUNATIC_KV_SNAPSHOT` (`serve --kv-snapshot`): dump the newest conversation bank here at shutdown and
    /// reload it at startup. Holds `(path, [name hash, size, mtime])` to reject snapshots of another model file.
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
    /// Set by `new_with_lanes`.
    #[cfg(target_os = "macos")]
    lanes: Option<Box<lanes::Lanes>>,
}

fn check_metal_slots(slots: usize, used: u64, heap: u64, per_slot: u64) -> Result<()> {
    if heap == 0 || per_slot == 0 {
        return Ok(());
    }
    // Same 5% headroom as the CLI budget warning. Don't silently shrink --ctx or --slots.
    let available = (heap - heap.div_ceil(20)).saturating_sub(used);
    let fit = available / per_slot;
    if slots as u64 > fit {
        bail!("Qwen4: --slots {slots} exceeds the working set ({fit} fit); reduce --slots or --ctx");
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn metal_slot_budget_reserves_working_set_headroom() {
    // 95% of 1000 bytes less 550 bytes already allocated leaves four slots.
    assert!(check_metal_slots(4, 550, 1000, 100).is_ok());
    assert!(check_metal_slots(5, 550, 1000, 100).is_err());
    assert!(check_metal_slots(2, 1100, 1000, 100).is_err());
    assert!(check_metal_slots(usize::MAX, 0, 1000, 100).is_err());
}

/// `LUNATIC_TEST_MODEL=<qwen4 gguf> cargo test --release -p model --lib kv_snapshot -- --ignored --nocapture --test-threads=1`
/// (`--test-threads=1`: the test sets `LUNATIC_KV_SNAPSHOT`). Logits cannot be the oracle here: the Vulkan
/// kernels are not run-to-run deterministic, so a restored bank must instead be byte-identical to the live one.
#[cfg(test)]
#[test]
#[ignore = "requires LUNATIC_TEST_MODEL=<qwen4 gguf> on GPU"]
fn kv_snapshot_round_trip_is_byte_exact() -> Result<()> {
    let model_path = std::env::var("LUNATIC_TEST_MODEL")?;
    let snap = std::env::temp_dir().join(format!("qwen4-kv-snapshot-unit-{}.kv", std::process::id()));
    // SAFETY: single-threaded test run, see the ignore reason.
    unsafe { std::env::set_var("LUNATIC_KV_SNAPSHOT", &snap) };
    let path = Path::new(&model_path);
    let g = Gguf::open(path)?;
    let sc = Sidecar::open(&path.with_extension("qsc"))?;
    let gpu = Gpu::new()?;
    let cfg = Qwen4Config::from_gguf(&g)?;
    let mut q4 = Qwen4Gpu::new_with_slots(&g, &cfg, &sc, &gpu, 8192, 8, None, true, None, 1)?;
    q4.enable_auto_history_banks(&gpu, 2)?;
    let prompt: Vec<u32> = (0..3000u32).map(|i| i % 18_000 + 100).collect();
    let _ = q4.prefill_fast(&gpu, &prompt, true)?; // chat-style prefill: primes MTP KV alongside the trunk
    q4.save_prefix_ckpt(&gpu, true)?;

    // Host copies of bank 0's `[0..len)` KV + index pool and of its prompt-end anchor's recurrent state.
    let grab = |q4: &Qwen4Gpu| -> Result<(Vec<Vec<u8>>, Vec<Vec<u8>>)> {
        let (bi, len) = (0usize, q4.attn_banks[0].tokens.len());
        let cap = q4.attn_banks[bi].cap as u64;
        let idx_bytes = (q4.cfg.idx_head_dim as u64) * 2;
        let (kv_b, pool_b) = (len as u64 * q4.kv_token_bytes, (len / 4) as u64 * idx_bytes);
        let mut bank = Vec::with_capacity(q4.n_qsa_total);
        for l in 0..q4.n_qsa_total as u64 {
            let mut v = vec![0u8; (kv_b + pool_b) as usize];
            gpu.read_buf_at(&q4.attn_banks[bi].kv, l * cap * q4.kv_token_bytes, &mut v[..kv_b as usize])?;
            gpu.read_buf_at(&q4.attn_banks[bi].pool, l * (cap / 4) * idx_bytes, &mut v[kv_b as usize..])?;
            bank.push(v);
        }
        let ps = q4
            .prefix_slots
            .iter()
            .find(|ps| ps.bank == AnchorBank::Bank(bi) && ps.tokens.len() == len)
            .context("no anchor on bank 0")?;
        let idx_tail_bytes = (q4.n_qsa_total * 4 * q4.cfg.idx_head_dim as usize * 2) as u64;
        let df2_bytes = q4.dflash2.as_ref().map_or(0u64, |d| d.kv_snapshot_bytes());
        let sizes = [
            (ps.i_gdn, q4.gdn_state_bytes as u64),
            (ps.i_gconv, q4.gdn_conv_bytes as u64),
            (ps.i_pconv, q4.ple_conv_bytes as u64),
            (ps.i_idx_tail, idx_tail_bytes),
            (ps.i_mtp_h, if ps.has_mtp { q4.cfg.hc_dim() as u64 * 4 } else { 0 }),
            (ps.i_df2_kv.unwrap_or(ps.i_gdn), if ps.i_df2_kv.is_some() { df2_bytes } else { 0 }),
        ];
        let mut anchor = Vec::new();
        for (i, n) in sizes {
            let mut v = vec![0u8; n as usize];
            if n > 0 {
                gpu.read_buf_at(&q4.keep[i], 0, &mut v)?;
            }
            anchor.push(v);
        }
        ensure!(
            len == prompt.len() && (anchor[4].len() > 0 || (anchor[5].len() > 0 && ps.df2_from < len)),
            "prompt-end anchor lacks MTP/DFlash-2 state"
        );
        Ok((bank, anchor))
    };
    let (live_bank, live_anchor) = grab(&q4)?;
    assert!(q4.save_kv_snapshot(&gpu)?);
    q4.reset_state(&gpu)?;
    assert!(q4.attn_banks[0].tokens.is_empty());
    assert!(q4.restore_kv_snapshot(&gpu)?);
    let (restored_bank, restored_anchor) = grab(&q4)?;
    assert_eq!(live_bank, restored_bank, "restored KV / index pool differs from the live bank");
    assert_eq!(live_anchor, restored_anchor, "restored recurrent anchor differs from the live one");

    // A snapshot of another model file (or a corrupt one) is refused and leaves the cache cold.
    let mut bytes = std::fs::read(&snap)?;
    bytes[8] ^= 0xff;
    std::fs::write(&snap, &bytes)?;
    q4.reset_state(&gpu)?;
    assert!(!q4.restore_kv_snapshot(&gpu)?);
    assert!(q4.attn_banks[0].tokens.is_empty() && q4.prefix_slots.iter().all(|ps| ps.tokens.is_empty()));
    std::fs::remove_file(&snap).ok();
    Ok(())
}

fn clear_ephemeral_slots(slots: &mut [PrefixSlot]) {
    for ps in slots {
        if ps.bank == AnchorBank::Ephemeral {
            ps.tokens.clear();
            ps.bank = AnchorBank::Unbanked;
            ps.has_res_end = false;
            ps.exact_pred = None;
            ps.exact_logits = None;
        }
    }
}

fn evict_oldest_exact_logits_slot(slots: &mut [PrefixSlot]) {
    let n_with_logits = slots.iter().filter(|a| a.exact_logits.is_some()).count();
    if n_with_logits >= 16 {
        if let Some((old_i, _)) = slots
            .iter()
            .enumerate()
            .filter(|(_, a)| a.exact_logits.is_some())
            .min_by_key(|(_, a)| a.last_used_tick)
        {
            if !slots[old_i].has_res_end {
                slots[old_i].exact_pred = None;
            }
            slots[old_i].exact_logits = None;
        }
    }
}

#[cfg(test)]
#[test]
fn prefix_slot_res_end_survives_logits_eviction_and_clears_on_ephemeral_reset() {
    let mk_slot = |bank: AnchorBank, tick: u64, has_res_end: bool| PrefixSlot {
        bank,
        tokens: vec![1, 2, 3],
        has_mtp: false,
        df2_from: 0,
        kind: prefix_cache::AnchorKind::PromptEnd,
        worth: KNOWN,
        last_used_tick: tick,
        i_gdn: 0,
        i_gconv: 0,
        i_pconv: 0,
        i_mtp_h: 0,
        i_res_end: 0,
        i_idx_tail: 0,
        i_df2_kv: None,
        tail_base_slot: 0,
        has_res_end,
        exact_pred: Some(42),
        exact_logits: Some(vec![0.5; 4]),
        park: prefix_cache::ParkPin::default(),
    };

    // Slot 0 is oldest and has GPU `i_res_end` (`has_res_end == true`): evicting CPU `exact_logits`
    // must keep `exact_pred` so exact prompt retries can still rematerialize logits from `i_res_end`.
    let mut slots: Vec<PrefixSlot> = (0..16)
        .map(|i| mk_slot(AnchorBank::Bank(0), 10 + i as u64, i == 0))
        .collect();
    evict_oldest_exact_logits_slot(&mut slots);
    assert!(slots[0].exact_logits.is_none());
    assert_eq!(slots[0].exact_pred, Some(42));
    assert!(slots[0].has_res_end);

    // Slot 1 becomes the oldest with `exact_logits.is_some()` and `has_res_end == false`:
    // evicting its CPU logits leaves no way to rematerialize, so `exact_pred` must clear too.
    slots.push(mk_slot(AnchorBank::Bank(0), 99, true));
    evict_oldest_exact_logits_slot(&mut slots);
    assert!(slots[1].exact_logits.is_none());
    assert_eq!(slots[1].exact_pred, None);

    // Clearing ephemeral anchors must also reset `has_res_end`.
    let mut eph = vec![
        mk_slot(AnchorBank::Ephemeral, 1, true),
        mk_slot(AnchorBank::Bank(0), 2, true),
    ];
    clear_ephemeral_slots(&mut eph);
    assert!(!eph[0].has_res_end);
    assert!(eph[0].tokens.is_empty());
    assert_eq!(eph[0].exact_pred, None);
    assert!(eph[1].has_res_end);
    assert_eq!(eph[1].exact_pred, Some(42));
}

/// KV cache storage format for Qwen4 QSA layers:
/// 1. `QWEN4_KV_FMT=f16|q8|nvfp4` (explicit override; `nvfp4` requires macOS Metal + `hd == 256`).
/// 2. Legacy `QWEN4_KV_Q8=0|1` (`0 -> F16`, `1 -> Q8`).
/// 3. Auto: `Nvfp4` on macOS Metal when `ctx_aligned > 8192 && hd == 256 && !exact`,
///    otherwise `Q8` when `ctx_aligned > 8192`, `F16` when `<= 8192`.
fn qwen4_kv_fmt_from(ctx_aligned: u32, hd: usize, exact: bool, env_fmt: Option<&str>, env_q8: Option<&str>) -> Qwen4KvFmt {
    if let Some(raw) = env_fmt {
        match raw.trim().to_ascii_lowercase().as_str() {
            "f16" | "fp16" => return Qwen4KvFmt::F16,
            "q8" | "q8_0" => return Qwen4KvFmt::Q8,
            "nvfp4" => {
                if cfg!(target_os = "macos") && hd == 256 {
                    return Qwen4KvFmt::Nvfp4;
                }
                eprintln!("qwen4: QWEN4_KV_FMT=nvfp4 requires macOS Metal with head_dim=256; falling back to q8_0");
                return Qwen4KvFmt::Q8;
            }
            "" => {}
            other => eprintln!("qwen4: unknown QWEN4_KV_FMT={other:?} (expected f16|q8|nvfp4); using default"),
        }
    }
    match env_q8 {
        Some("1") | Some("true") => Qwen4KvFmt::Q8,
        Some("0") | Some("false") => Qwen4KvFmt::F16,
        _ if ctx_aligned > 8192 => {
            if cfg!(target_os = "macos") && hd == 256 && !exact {
                Qwen4KvFmt::Nvfp4
            } else {
                Qwen4KvFmt::Q8
            }
        }
        _ => Qwen4KvFmt::F16,
    }
}

fn kv_context_rows(ctx: u32) -> u32 {
    ctx.next_multiple_of(8).max(64)
}

fn concurrent_slots(slots: usize) -> usize {
    if slots > 1 { slots.min(8) } else { 0 }
}

/// KV to reserve before choosing resident weight placement. Concurrent slots use
/// a full scratch region as well. Reserve for that fallback even if lanes may fit.
/// Count the optional MTP layer only when requested. Excludes index and history buffers.
pub fn kv_reservation_bytes(gpu: &Gpu, cfg: &Qwen4Config, ctx: u32, slots: usize, mtp: bool) -> u64 {
    let rows = kv_context_rows(ctx);
    let hd = cfg.head_dim as usize;
    let fmt = qwen4_kv_fmt(rows, hd, exact_verify(gpu));
    let layers = u64::from(cfg.n_qsa_layers()) + u64::from(mtp);
    let regions = concurrent_slots(slots) + 1;
    layers.saturating_mul(u64::from(cfg.head_count_kv) * 2)
        .saturating_mul(u64::from(rows))
        .saturating_mul(fmt.head_bytes(hd) as u64)
        .saturating_mul(regions as u64)
}

fn qwen4_kv_fmt(ctx_aligned: u32, hd: usize, exact: bool) -> Qwen4KvFmt {
    qwen4_kv_fmt_from(
        ctx_aligned,
        hd,
        exact,
        std::env::var("QWEN4_KV_FMT").ok().as_deref(),
        std::env::var("QWEN4_KV_Q8").ok().as_deref(),
    )
}

#[test]
fn qwen4_kv_fmt_selection_rules() {
    assert_eq!([0, 1, 2, 8, 64].map(concurrent_slots), [0, 0, 2, 8, 8]);
    assert_eq!([1, 8192, 8193].map(kv_context_rows), [64, 8192, 8200]);
    // Explicit QWEN4_KV_FMT takes precedence over legacy QWEN4_KV_Q8.
    assert_eq!(qwen4_kv_fmt_from(4096, 256, false, Some("f16"), Some("1")), Qwen4KvFmt::F16);
    assert_eq!(qwen4_kv_fmt_from(4096, 256, false, Some("q8"), Some("0")), Qwen4KvFmt::Q8);
    assert_eq!(qwen4_kv_fmt_from(4096, 256, false, Some("q8_0"), Some("0")), Qwen4KvFmt::Q8);
    #[cfg(target_os = "macos")]
    {
        assert_eq!(qwen4_kv_fmt_from(4096, 256, false, Some("nvfp4"), Some("0")), Qwen4KvFmt::Nvfp4);
        assert_eq!(qwen4_kv_fmt_from(16384, 256, false, None, None), Qwen4KvFmt::Nvfp4);
        // Exact verify or non-256 head_dim falls back to Q8 past 8K.
        assert_eq!(qwen4_kv_fmt_from(16384, 256, true, None, None), Qwen4KvFmt::Q8);
        assert_eq!(qwen4_kv_fmt_from(16384, 128, false, None, None), Qwen4KvFmt::Q8);
        assert_eq!(qwen4_kv_fmt_from(16384, 128, false, Some("nvfp4"), None), Qwen4KvFmt::Q8);
    }
    // Legacy QWEN4_KV_Q8 honored when QWEN4_KV_FMT unset.
    assert_eq!(qwen4_kv_fmt_from(16384, 256, false, None, Some("1")), Qwen4KvFmt::Q8);
    assert_eq!(qwen4_kv_fmt_from(16384, 256, false, None, Some("0")), Qwen4KvFmt::F16);
    // <= 8192 defaults to F16.
    assert_eq!(qwen4_kv_fmt_from(8192, 256, false, None, None), Qwen4KvFmt::F16);
    // Head sizes.
    assert_eq!(Qwen4KvFmt::F16.head_bytes(256), 512);
    assert_eq!(Qwen4KvFmt::Q8.head_bytes(256), 272);
    assert_eq!(Qwen4KvFmt::Nvfp4.head_bytes(256), 144);
}

#[test]
fn ple_est_kv_total_bytes_budgets_all_banks_conservatively() {
    // Qwen4-35B-A3B NVFP4 at 262K ctx: 10 QSA layers * 2 (K+V) * 2 KV heads * 144 B = 5,760 B/tok.
    let tok_b = 10u64 * 2 * 2 * 144;
    assert_eq!(ple_est_kv_total_bytes(262_144, tok_b, 3), 262_144 * tok_b * 4);
    assert_eq!(ple_est_kv_total_bytes(262_144, tok_b, 1), 262_144 * tok_b * 2);
    assert_eq!(ple_est_kv_total_bytes(262_144, tok_b, 0), 262_144 * tok_b * 2);
    assert_eq!(ple_est_kv_total_bytes(4096, tok_b, 3), 4096 * tok_b * 4);
    assert_eq!(ple_est_kv_total_bytes(262_144, tok_b, usize::MAX), u64::MAX);
}

#[cfg(target_os = "macos")]
fn classify_pass_step(step: &Q4Step, pipes: &[Pipe], is_qsa: bool, before_mixer_cut: bool) -> &'static str {
    let Q4Step(pi, push, gx, _gy, _bar, ind) = step;
    if let Some((_, ioff)) = ind {
        return match *ioff {
            0 => "mm_moe_gu",
            16 => "mm_moe_dn",
            32 => "mm_moe_chained",
            _ => "mm_moe_other",
        };
    }
    if push.len() == 20 || (push.len() == 12 && pipes[*pi].n_bufs < 8) {
        if push.len() == 20 && pipes[*pi].n_bufs == 8 {
            let apply_rw = u32::from_le_bytes(push[16..20].try_into().unwrap());
            return if apply_rw & 0xFF == 0 { "exps_gate_up" } else { "exps_down" };
        }
        let m_rows = u32::from_le_bytes(push[0..4].try_into().unwrap());
        let k_raw = u32::from_le_bytes(push[4..8].try_into().unwrap());
        let k = if push.len() == 12 { k_raw * 32 } else { k_raw };
        if m_rows >= 100_000 {
            return "mm_lm_head";
        }
        if (k == 8192 && m_rows <= 512) || (m_rows == 8192 && k == 256) {
            return "mm_dense_hc";
        }
        if k == 256 && m_rows == 2048 {
            return "mm_dense_ple";
        }
        if m_rows == 256 && k == 2048 {
            return "mm_dense_router";
        }
        if m_rows == 2048 && k == 512 {
            return "mm_dense_shexp";
        }
        if is_qsa {
            if m_rows == 512 && k == 2048 {
                return "mm_dense_qsa_idxq";
            }
            if m_rows == 128 && k == 2048 {
                return "mm_dense_qsa_idxk";
            }
            if m_rows == 16384 || (m_rows == 2048 && k == 8192) || (m_rows == 1024 && k == 2048 && before_mixer_cut) {
                return "mm_dense_qsa";
            }
            if m_rows == 1024 && k == 2048 {
                return "mm_dense_shexp";
            }
        } else {
            if m_rows == 12288 || m_rows == 64 || (m_rows == 2048 && k == 4096) {
                return "mm_dense_gdn";
            }
            if m_rows == 1024 && k == 2048 {
                return "mm_dense_shexp";
            }
        }
        return "mm_dense_other";
    }
    if push.len() == 28 {
        return "ple_ops";
    }
    if push.len() == 12 {
        return "mm_moe_other";
    }
    if push.len() == 8 {
        return if *gx > 10000 { "kq_lm_head" } else { "kq_dense" };
    }
    if push.len() == 32 {
        let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
        return match op {
            Q4_OP_PACK_TAP_F16 => "pack_tap",
            kernels::qwen4::Q4_OP_WHT128_Q8 => "wht128",
            kernels::qwen4::Q4_OP_HC_UP_MIX_VERIFY => "hc_up_mix",
            Q4_OP_HC_NORM_Q | Q4_OP_HC_LO_SILU_Q | Q4_OP_HC_GATE_MIX_Q | Q4_OP_HC_COMBINE | Q4_OP_HC_COMBINE_NORM_Q | Q4_OP_HC_UP_GATE_MIX_Q => "hc_ops",
            Q4_OP_PLE_GATE_NORM | Q4_OP_PLE_CONV_ADD => "ple_ops",
            Q4_OP_ROUTER_TOP8 | Q4_OP_ROUTER_DEDUP | kernels::qwen4::Q4_OP_ROUTE_VERIFY => "router_ops",
            Q4_OP_SWIGLU_Q | Q4_OP_MOE_SHEXP_COMBINE | Q4_OP_MOE_COMBINE_NORM_Q => "moe_ops",
            _ => "misc_ops",
        };
    }
    "other"
}

impl Qwen4Gpu {
    pub fn new(
        g: &Gguf,
        cfg: &Qwen4Config,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        batch_m: usize,
        ple_path_override: Option<&Path>,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::new_with_draft(g, cfg, sc, gpu, ctx, batch_m, ple_path_override, load_mtp, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_draft(
        g: &Gguf,
        cfg: &Qwen4Config,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        batch_m: usize,
        ple_path_override: Option<&Path>,
        load_mtp: bool,
        draft_path_override: Option<&Path>,
    ) -> Result<Self> {
        let slots = std::env::var("LUNATIC_SLOTS")
            .ok()
            .map(|s| s.parse::<usize>())
            .transpose()
            .context("invalid --slots")?
            .unwrap_or(1);
        Self::new_with_slots(
            g,
            cfg,
            sc,
            gpu,
            ctx,
            batch_m,
            ple_path_override,
            load_mtp,
            draft_path_override,
            slots,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_slots(
        g: &Gguf,
        cfg: &Qwen4Config,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        batch_m: usize,
        ple_path_override: Option<&Path>,
        load_mtp: bool,
        draft_path_override: Option<&Path>,
        slots: usize,
    ) -> Result<Self> {
        Self::new_planned(g, cfg, sc, gpu, ctx, batch_m, ple_path_override, load_mtp, draft_path_override, slots,
            #[cfg(target_os = "linux")] None)
    }

    pub fn new_planned(
        g: &Gguf, cfg: &Qwen4Config, sc: &Sidecar, gpu: &Gpu, ctx: u32, batch_m: usize,
        ple_path_override: Option<&Path>, load_mtp: bool, draft_path_override: Option<&Path>, slots: usize,
        #[cfg(target_os = "linux")] plan: Option<&crate::moe_stream::linux::LoadPlan>,
    ) -> Result<Self> {
        Self::build(g, cfg, sc, gpu, ctx, batch_m, ple_path_override, load_mtp, draft_path_override, slots,
            #[cfg(target_os = "macos")] 0,
            #[cfg(target_os = "linux")] plan)
    }

    /// `new_with_slots`, and ready to decode up to `lanes` conversations at once where the GPU and the model allow it
    /// (`max_lanes`; see `qwen4_lanes.rs`). A lane also needs a history bank. One conversation alone runs as without.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_lanes(
        g: &Gguf, cfg: &Qwen4Config, sc: &Sidecar, gpu: &Gpu, ctx: u32, batch_m: usize,
        ple_path_override: Option<&Path>, load_mtp: bool, draft_path_override: Option<&Path>, slots: usize, lanes: usize,
    ) -> Result<Self> {
        Self::build(g, cfg, sc, gpu, ctx, batch_m, ple_path_override, load_mtp, draft_path_override, slots, lanes)
    }

    #[allow(clippy::too_many_arguments)]
    fn build(
        g: &Gguf, cfg: &Qwen4Config, sc: &Sidecar, gpu: &Gpu, ctx: u32, batch_m: usize,
        ple_path_override: Option<&Path>, load_mtp: bool, draft_path_override: Option<&Path>, slots: usize,
        #[cfg(target_os = "macos")] lanes: usize,
        #[cfg(target_os = "linux")] plan: Option<&crate::moe_stream::linux::LoadPlan>,
    ) -> Result<Self> {
        let e = cfg.n_embd as usize;
        let hc = cfg.hc_mult as usize;
        let hc_dim = cfg.hc_dim() as usize;
        let hc_lr = cfg.hc_low_rank as usize;
        let n_layer = cfg.n_layer() as usize;
        let n_gdn = cfg.n_gdn_layers() as usize;
        let n_qsa_trunk = cfg.n_qsa_layers() as usize;
        let think_open_id = g.vocab.tokens.iter().position(|t| t == "<think>").map(|i| i as u32);
        let think_close_id = g.vocab.tokens.iter().position(|t| t == "</think>").map(|i| i as u32);
        let relax_think = RelaxThinkCfg::from_env(think_open_id, think_close_id);
        if let Some(rc) = relax_think {
            eprintln!(
                "qwen4: LUNATIC_Q4_RELAX_THINK active (alpha={:.3}, pmax_tau={:.3}, think_open={}, think_close={})",
                rc.alpha, rc.pmax_tau, rc.think_open, rc.think_close
            );
        }

        // Discover or open standalone block-8 DFlash 2 drafter (`dflash-Qwen4-35B-A3B-*.gguf`) first!
        // When DFlash 2 is loaded, skip loading 1-token MTP so we save ~1 GiB of UMA!
        let discover = || if draft_path_override.is_some() || load_mtp {
            discover_qwen4_dflash2(&g.path, draft_path_override)
        } else { None };
        let is_moe_streaming = !sc.bundles().is_empty();
        let target_pf_ncap = pf_ncap_for(gpu, sc.raw_bytes().len() as u64, is_moe_streaming);
        #[cfg(target_os = "linux")]
        let df2_path = plan.map_or_else(discover, |p| p.draft_path.clone());
        #[cfg(not(target_os = "linux"))]
        let df2_path = discover();
        #[cfg(target_os = "macos")]
        let df2_min_commit = lanes::PASS_ROWS;
        #[cfg(not(target_os = "macos"))]
        let df2_min_commit = 16usize;
        let dflash2 = if let Some(ref dp) = df2_path {
            match Qwen4DFlash2Gpu::open(dp, g, sc, gpu, target_pf_ncap.max(batch_m).max(df2_min_commit)) {
                Ok(df) => Some(df),
                Err(err) => {
                    #[cfg(target_os = "linux")]
                    if plan.is_some_and(|p| p.draft_required) { return Err(err); }
                    eprintln!("qwen4: warning: failed to load DFlash2 drafter {}: {err:#}", dp.display());
                    None
                }
            }
        } else {
            None
        };

        let load_mtp_eff = load_mtp && dflash2.is_none();
        #[cfg(target_os = "linux")]
        let load_mtp_eff = load_mtp_eff && plan.is_none_or(|p| p.draft && p.draft_path.is_none());
        let inline_mtp = load_mtp_eff && cfg.nextn_layers > 0 && sc.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_some();
        let ext_mtp = if load_mtp_eff && !inline_mtp {
            if let Some(mp) = find_external_mtp_gguf(&g.path, n_layer) {
                let mg = Gguf::open(&mp)?;
                let msc = crate::weight_image::open(&mg, gpu, 16384, sc.working_set())?;
                eprintln!("qwen4: loaded external MTP head {}", mp.display());
                Some((mg, msc))
            } else {
                None
            }
        } else {
            None
        };
        let want_mtp = inline_mtp || ext_mtp.is_some();
        let n_qsa_total = n_qsa_trunk + if want_mtp { 1 } else { 0 };
        let df2_bs = dflash2.as_ref().map(|d| d.cfg.block_size).unwrap_or(0);
        let gdn_f16_early = !matches!(std::env::var("QWEN4_GDN_F32").ok().as_deref(), Some("1" | "true"));
        let no_replay_early = matches!(std::env::var("QWEN4_NO_REPLAY_SSM").ok().as_deref(), Some("1" | "true"));
        let allow_m16 = cfg!(target_os = "macos")
            && dflash2.is_some()
            && df2_bs >= 8
            && cfg.hc_mult == 4
            && cfg.n_embd == 2048
            && cfg.n_expert == 256
            && cfg.n_expert_used == 8
            && gdn_f16_early
            && !no_replay_early
            && !is_moe_streaming
            && !exact_verify(gpu)
            && std::env::var("LUNATIC_Q6KP").ok().as_deref() != Some("1")
            && kernels::qwen4::verify_nax_ok(gpu)
            && !matches!(std::env::var("LUNATIC_QWEN4_M16").ok().as_deref(), Some("0" | "false"));
        let m_cap = batch_m.max(1).max(df2_bs).max(if allow_m16 { 16 } else { 0 });
        let ctx_aligned = kv_context_rows(ctx);
        if slots == 0 {
            bail!("Qwen4: --slots must be positive");
        }
        let eps = cfg.rms_eps;
        let inv_hc = 1.0f32 / hc as f32;
        // Widest MoE shapes the router and batched expert kernels handle (Qwen3.8-Flash-Next: 512 experts, top-10, n_ff 640).
        let (max_exp, max_k, ff_align) = if cfg!(target_os = "macos") { (512, 16, 32) } else { (256, 8, 256) };
        if cfg.n_expert > max_exp || cfg.n_expert_used > max_k || cfg.n_ff_exp % ff_align != 0 {
            bail!(
                "unsupported qwen4exp MoE shape on this backend: {} experts, top-{}, expert FFN {} (limits: {max_exp} experts, top-{max_k}, FFN a multiple of {ff_align})",
                cfg.n_expert,
                cfg.n_expert_used,
                cfg.n_ff_exp
            );
        }
        let k_exp = cfg.n_expert_used as usize;
        let n_exp = cfg.n_expert as usize;
        let n_ff = cfg.n_ff_exp as usize;
        let n_ff_sh = cfg.n_ff_shexp as usize;
        let hd = cfg.head_dim as usize;
        let nh = cfg.head_count as usize;
        let nkv = cfg.head_count_kv as usize;
        let idx_h = cfg.idx_n_head as usize;
        let idx_hd = cfg.idx_head_dim as usize;
        let top_blk = (cfg.idx_top_k / cfg.idx_kpool) as usize;
        let conv_dim = cfg.conv_dim() as usize;
        let val_dim = cfg.value_dim() as usize;
        let qkvz_dim = conv_dim + val_dim;
        let nv = cfg.dt_rank as usize;
        let nk = cfg.n_group as usize;
        let d_state = cfg.d_state as usize;
        let exact = exact_verify(gpu);
        let kv_fmt = qwen4_kv_fmt(ctx_aligned, hd, exact);
        let vocab = cfg.vocab_size as usize;

        // Open lazy SSD PLE table if model uses PLE
        let ple_table = if cfg.ple_layer.is_some() {
            let env_ple = std::env::var("LUNATIC_PLE_PATH")
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .map(std::path::PathBuf::from);
            let p = if let Some(ov) = ple_path_override {
                ov.to_path_buf()
            } else if let Some(ep) = env_ple {
                ep
            } else if g.tensors.iter().any(|t| t.name == "per_layer_token_embd.weight") {
                g.path.clone()
            } else {
                default_ple_path(&g.path).ok_or_else(|| {
                    anyhow!(
                        "Qwen4 PLE table not found next to {} (place standalone engram/*.gguf_file or ngram/*.gguf_file in ./, ./engram/, or ./ngram/, or pass --ple <path>)",
                        g.path.display()
                    )
                })?
            };
            let gpu_trunk_bytes: u64 = sc
                .tensors()
                .iter()
                .filter(|e| !e.name.starts_with("per_layer_token_embd"))
                .map(|e| e.codes_len + e.params_len)
                .sum();
            let est_kv_head_bytes = kv_fmt.head_bytes(hd);
            let est_kv_tok_bytes = (n_qsa_total as u64)
                .saturating_mul((2 * nkv * est_kv_head_bytes) as u64);
            let est_kv_total_bytes = ple_est_kv_total_bytes(ctx_aligned as usize, est_kv_tok_bytes, slots);
            #[cfg(target_os = "linux")]
            let est_moe_pool_bytes = if is_moe_streaming {
                plan.and_then(|lp| lp.pool.as_ref())
                    .map_or_else(
                        || crate::moe_stream::split_gguf_moe_bytes(g).1 / 4,
                        |pp| pp.pool_bytes.saturating_add(2 * pp.stage_bytes),
                    )
            } else {
                0
            };
            #[cfg(not(target_os = "linux"))]
            let est_moe_pool_bytes = if is_moe_streaming {
                crate::moe_stream::split_gguf_moe_bytes(g).1 / 4
            } else {
                0
            };
            let pt = PleTable::open_for_trunk(
                &p,
                QWEN4_PLE_CACHE_MIB,
                gpu_trunk_bytes
                    .saturating_add(est_kv_total_bytes)
                    .saturating_add(est_moe_pool_bytes),
            )?;
            let req_rows = cfg
                .ple_head_offsets
                .iter()
                .zip(cfg.ple_head_vocab_sizes.iter())
                .map(|(&o, &s)| (o as u64) + (s as u64))
                .max()
                .unwrap_or(0);
            if pt.num_rows() < req_rows {
                bail!(
                    "Qwen4 PLE table {} has {} rows, but model requires at least {} rows",
                    p.display(),
                    pt.num_rows(),
                    req_rows
                );
            }
            if p != g.path {
                eprintln!(
                    "qwen4: loaded PLE table {} ({}, {})",
                    p.display(),
                    pt.canon_name(),
                    if pt.is_mmap() { "zero-copy mmap" } else { "pread" }
                );
            }
            Some(pt)
        } else {
            None
        };

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();
        let i_dummy = alloc_f32(&mut keep, gpu, 4)?;
        let i_tab = {
            let tab = kernels::tables_u32();
            let b = gpu.alloc((tab.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&tab))?;
            keep.push(b);
            keep.len() - 1
        };
        let i_zero_ids = upload_f32(&mut keep, gpu, &[0.0f32; 16])?;
        let i_ones_rw = upload_f32(&mut keep, gpu, &[1.0f32; 64])?;
        let mut i_dense_dedup = [i_zero_ids; 9];
        for dm in 2..=8usize {
            let mut desc = vec![0u32; 3 + dm];
            desc[0] = 1; // 1 unique dense matrix (`eid = 0`)
            desc[1] = 0; // eid = 0
            desc[2] = dm as u32;
            for s in 0..dm {
                desc[3 + s] = s as u32;
            }
            let b = gpu.alloc((desc.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&desc))?;
            keep.push(b);
            i_dense_dedup[dm] = keep.len() - 1;
        }
        let i_ones_ws = upload_f32(&mut keep, gpu, &vec![1.0f32; n_exp.max(1)])?;
        let qctx = QuantCtx { i_dummy, i_tab, i_zero_ids, i_ones_rw, i_ones_ws, i_dense_dedup, exact: exact_verify(gpu), nax_rows: m_cap.min(16) as u32 };

        // ---- Upload weights ----
        let wht_group_a = crate::qwen4_wht::wht_dense_enabled();
        let wht_t0 = std::time::Instant::now();
        let mut wht_matrices = 0usize;
        let mut wht_saved_bytes = 0usize;
        let load_block = |bg: &Gguf, bsc: &Sidecar, is_recr: bool, il: usize, allow_wht: bool, gdn_idx: &mut u32, qsa_idx: &mut u32, keep: &mut Vec<Buf>, wht_matrices: &mut usize, wht_saved_bytes: &mut usize| -> Result<BlockW> {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let upload_pair = |keep: &mut Vec<Buf>, fused: &str, a: &str, b: &str| {
                DenseW::upload_fused_or_split_pair(gpu, bg, bsc, keep, i_dummy, &pfx(fused), &pfx(a), &pfx(b))
            };
            let use_wht_e = allow_wht && wht_group_a && e >= 128 && e % 128 == 0;
            let use_wht_gdn_out = allow_wht && wht_group_a && d_state >= 128 && d_state % 128 == 0;
            let use_wht_qsa_out = allow_wht && wht_group_a && hd >= 128 && hd % 128 == 0;
            let use_wht_sh_down = allow_wht && wht_group_a && n_ff_sh >= 128 && n_ff_sh % 128 == 0;
            let mut record_wht = |w: DenseW, saved: usize| -> DenseW {
                if w.wht128 {
                    *wht_matrices += 1;
                    *wht_saved_bytes += saved;
                }
                w
            };
            let ple = if cfg.ple_layer == Some(il as u32) {
                let w_key = DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("ple_key.weight"))?;
                let w_val = DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("ple_value.weight"))?;
                let mut norms_cat = dequant_gguf_f32(bg, &pfx("ple_norm_key.weight"))?;
                norms_cat.extend(dequant_gguf_f32(bg, &pfx("ple_norm_query.weight"))?);
                norms_cat.extend(dequant_gguf_f32(bg, &pfx("ple_norm_conv.weight"))?);
                let i_norms_cat = upload_f32(keep, gpu, &norms_cat)?;
                let conv_w = dequant_gguf_f32(bg, &pfx("ple_conv1d.weight"))?;
                let i_conv_w = upload_f32(keep, gpu, &conv_w)?;
                Some(PleWeights { w_key, w_val, i_norms_cat, i_conv_w })
            } else {
                None
            };

            let i_hc_attn_norm = upload_f32(keep, gpu, &dequant_gguf_f32(bg, &pfx("hc_attn_norm.weight"))?)?;
            let w_hc_attn_down = upload_pair(keep, "hc_attn_down_inject.weight", "hc_attn_down.weight", "hc_attn_inject.weight")?;
            let w_hc_attn_up = DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("hc_attn_up.weight"))?;

            let mixer = if is_recr {
                let gi = *gdn_idx;
                *gdn_idx += 1;
                let w_qkvz = if use_wht_e {
                    let (w, saved) = DenseW::upload_fused_or_split_pair_wht128_q4_0(
                        gpu, bg, bsc, keep, i_dummy,
                        &pfx("attn_qkv_gate.weight"), &pfx("attn_qkv.weight"), &pfx("attn_gate.weight"),
                    )?;
                    record_wht(w, saved)
                } else {
                    upload_pair(keep, "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight")?
                };
                let w_ba = upload_pair(keep, "ssm_beta_alpha.weight", "ssm_beta.weight", "ssm_alpha.weight")?;
                let i_conv_w = upload_f32(keep, gpu, &dequant_gguf_f32(bg, &pfx("ssm_conv1d.weight"))?)?;
                let i_ssm_dt = upload_f32(keep, gpu, &dequant_gguf_f32(bg, &pfx("ssm_dt.bias"))?)?;
                let i_ssm_a = upload_f32(keep, gpu, &dequant_gguf_f32(bg, &pfx("ssm_a"))?)?;
                let i_ssm_norm = upload_f32(keep, gpu, &dequant_gguf_f32(bg, &pfx("ssm_norm.weight"))?)?;
                let w_out = if use_wht_gdn_out {
                    let (w, saved) = DenseW::upload_wht128_q4_0(gpu, bg, bsc, keep, i_dummy, &pfx("ssm_out.weight"))?;
                    record_wht(w, saved)
                } else {
                    DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("ssm_out.weight"))?
                };
                MixerW::Gdn { gdn_idx: gi, w_qkvz, w_ba, i_conv_w, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out }
            } else {
                let qi = *qsa_idx;
                *qsa_idx += 1;
                let w_q = if use_wht_e {
                    let (w, saved) = DenseW::upload_wht128_q4_0(gpu, bg, bsc, keep, i_dummy, &pfx("attn_q.weight"))?;
                    record_wht(w, saved)
                } else {
                    DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("attn_q.weight"))?
                };
                let w_k = if use_wht_e {
                    let (w, saved) = DenseW::upload_wht128_q4_0(gpu, bg, bsc, keep, i_dummy, &pfx("attn_k.weight"))?;
                    record_wht(w, saved)
                } else {
                    DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("attn_k.weight"))?
                };
                let w_v = if use_wht_e {
                    let (w, saved) = DenseW::upload_wht128_q4_0(gpu, bg, bsc, keep, i_dummy, &pfx("attn_v.weight"))?;
                    record_wht(w, saved)
                } else {
                    DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("attn_v.weight"))?
                };
                let mut qkn = dequant_gguf_f32(bg, &pfx("attn_q_norm.weight"))?;
                qkn.extend(dequant_gguf_f32(bg, &pfx("attn_k_norm.weight"))?);
                let i_qk_norms = upload_f32(keep, gpu, &qkn)?;
                let w_idx_q = DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("indexer.q_proj.weight"))?;
                let w_idx_k = DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("indexer.k_proj.weight"))?;
                let mut inorms = dequant_gguf_f32(bg, &pfx("indexer.q_norm.weight"))?;
                inorms.extend(dequant_gguf_f32(bg, &pfx("indexer.k_norm.weight"))?);
                let i_idx_norms = upload_f32(keep, gpu, &inorms)?;
                let w_out = if use_wht_qsa_out {
                    let (w, saved) = DenseW::upload_wht128_q4_0(gpu, bg, bsc, keep, i_dummy, &pfx("attn_output.weight"))?;
                    record_wht(w, saved)
                } else {
                    DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("attn_output.weight"))?
                };
                MixerW::Qsa { qsa_idx: qi, w_q, w_k, w_v, i_qk_norms, w_idx_q, w_idx_k, i_idx_norms, w_out }
            };

            let i_hc_ffn_norm = upload_f32(keep, gpu, &dequant_gguf_f32(bg, &pfx("hc_ffn_norm.weight"))?)?;
            let w_hc_ffn_down = upload_pair(keep, "hc_ffn_down_inject.weight", "hc_ffn_down.weight", "hc_ffn_inject.weight")?;
            let w_hc_ffn_up = DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("hc_ffn_up.weight"))?;

            let w_router = upload_f32_as_f16(gpu, bg, keep, i_dummy, &pfx("ffn_gate_inp.weight"))?;
            let (w_gate_exps, w_up_exps, w_down_exps) = if !bsc.bundles().is_empty()
                && bsc.tensor(&pfx("ffn_down_exps.weight")).is_none()
            {
                // Validate the actual expert formats before binding the streaming buffers.
                let bundle = bsc.bundle_for_layer(il as u32)
                    .with_context(|| format!("missing expert bundle for layer {il}"))?;
                (
                    ExpsW::stub(i_dummy, bundle.w13_canon),
                    ExpsW::stub(i_dummy, bundle.up_canon),
                    ExpsW::stub(i_dummy, bundle.dn_canon),
                )
            } else {
                (
                    ExpsW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("ffn_gate_exps.weight"), n_exp)?,
                    ExpsW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("ffn_up_exps.weight"), n_exp)?,
                    ExpsW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("ffn_down_exps.weight"), n_exp)?,
                )
            };
            // `qwen4_moe_mm` / `gemv_id_misc` address expert rows in 256-element groups. A row whose
            // length is not a multiple of 256 (Qwen3.8-Flash-Next `ffn_down_exps`, K = 640) is only
            // addressed correctly for the 32-element-block formats below. The other 32-block formats
            // (IQ4_XS, IQ1_S, IQ1_M, NVFP4) are repacked per 256-element group by the sidecar and would
            // silently read the wrong rows, so refuse them at load instead.
            if cfg!(target_os = "macos")
                && n_ff % 256 != 0
                && !matches!(
                    w_down_exps.canon,
                    Canonical::Q8
                        | Canonical::Q4_0
                        | Canonical::Q4_1
                        | Canonical::Q5_0
                        | Canonical::Q5_1
                        | Canonical::Iq4Nl
                        | Canonical::Mxfp4
                        | Canonical::Bf16
                        | Canonical::F16
                        | Canonical::F32
                )
            {
                bail!(
                    "unsupported qwen4exp MoE quant {:?} on this backend: ffn_down_exps rows of {} are not a multiple of 256 (use Q8_0, Q4_0/Q4_1, Q5_0/Q5_1, IQ4_NL, MXFP4, BF16, F16 or F32 for the routed experts)",
                    w_down_exps.canon,
                    n_ff
                );
            }

            let i_shexp_gate_w = upload_f32(keep, gpu, &dequant_gguf_f32(bg, &pfx("ffn_gate_inp_shexp.weight"))?)?;
            let w_sh_gate_up = if use_wht_e {
                let (w_opt, saved) = DenseW::try_upload_merged_pair_wht128_q4_0(
                    gpu,
                    bg,
                    bsc,
                    keep,
                    i_dummy,
                    &pfx("ffn_gate_shexp.weight"),
                    &pfx("ffn_up_shexp.weight"),
                )?;
                w_opt.map(|w| record_wht(w, saved))
            } else {
                DenseW::try_upload_merged_pair(
                    gpu,
                    bg,
                    bsc,
                    keep,
                    i_dummy,
                    &pfx("ffn_gate_shexp.weight"),
                    &pfx("ffn_up_shexp.weight"),
                )?
            };
            let (w_sh_gate, w_sh_up) = if let Some(ref gu) = w_sh_gate_up {
                // Keep lightweight metadata stubs (pointing to `i_dummy`) when `w_sh_gate_up` is active so zero duplicate buffers are wired!
                let stub = DenseW { ci: i_dummy, pi: i_dummy, canon: gu.canon, k: gu.k, rows: gu.rows / 2, wht128: gu.wht128, ws: None };
                (
                    DenseW { ci: stub.ci, pi: stub.pi, canon: stub.canon, k: stub.k, rows: stub.rows, wht128: stub.wht128, ws: None },
                    stub,
                )
            } else if use_wht_e {
                let (wg, sg) = DenseW::upload_wht128_q4_0(gpu, bg, bsc, keep, i_dummy, &pfx("ffn_gate_shexp.weight"))?;
                let (wu, su) = DenseW::upload_wht128_q4_0(gpu, bg, bsc, keep, i_dummy, &pfx("ffn_up_shexp.weight"))?;
                (record_wht(wg, sg), record_wht(wu, su))
            } else {
                (
                    DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("ffn_gate_shexp.weight"))?,
                    DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("ffn_up_shexp.weight"))?,
                )
            };
            let w_sh_down = if use_wht_sh_down {
                let (w, saved) = DenseW::upload_wht128_q4_0(gpu, bg, bsc, keep, i_dummy, &pfx("ffn_down_shexp.weight"))?;
                record_wht(w, saved)
            } else {
                DenseW::upload(gpu, bg, bsc, keep, i_dummy, &pfx("ffn_down_shexp.weight"))?
            };

            Ok(BlockW {
                ple,
                i_hc_attn_norm,
                w_hc_attn_down,
                w_hc_attn_up,
                mixer,
                i_hc_ffn_norm,
                w_hc_ffn_down,
                w_hc_ffn_up,
                w_router,
                w_gate_exps,
                w_up_exps,
                w_down_exps,
                i_shexp_gate_w,
                w_sh_gate_up,
                w_sh_gate,
                w_sh_up,
                w_sh_down,
            })
        };

        let mut gdn_idx = 0u32;
        let mut qsa_idx = 0u32;
        let mut blocks = Vec::with_capacity(n_layer);
        for il in 0..n_layer {
            blocks.push(load_block(g, sc, cfg.is_recr[il], il, true, &mut gdn_idx, &mut qsa_idx, &mut keep, &mut wht_matrices, &mut wht_saved_bytes)?);
        }
        if wht_matrices > 0 {
            let mem_note = if sc.in_memory() {
                " (--sidecar memory retains original Q8_0 pages; use --sidecar file to reclaim RAM)"
            } else {
                ""
            };
            eprintln!(
                "[qwen4] WHT-128 Q4_0 Group A active: {} matrices rotated in {:.0} ms (-{:.1} MB/step weight traffic){}",
                wht_matrices,
                wht_t0.elapsed().as_secs_f64() * 1e3,
                wht_saved_bytes as f64 / (1024.0 * 1024.0),
                mem_note,
            );
        }

        let i_out_hc_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, "output_hc_norm.weight")?)?;
        let w_out_hc_down = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, "output_hc_down.weight")?;
        let w_out_hc_up = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, "output_hc_up.weight")?;
        let mut split_lm_weights: Option<(usize, usize, usize)> = None;
        let (w_output, q6kp_lo2_u32) = if sc.tensor("output.weight.q6kp").is_some()
            && vocab >= 16_384
            && e % 256 == 0
            && std::env::var("LUNATIC_NO_Q6KP").ok().as_deref() != Some("1")
        {
            let w = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, "output.weight.q6kp")?;
            let lo2_off_u32 = (vocab * (e / 256) * 32) as u32;
            (w, Some(lo2_off_u32))
        } else {
            let ent = sc.tensor("output.weight").context("missing output.weight in sidecar")?;
            let max_q6kp_m = 8usize;
            let fits_uma_ws = !cfg!(target_os = "macos")
                || (sc.raw_bytes().len() as u64).saturating_add(ent.codes_len) <= gpu.device_local_heap_bytes()
                || std::env::var("LUNATIC_Q6KP").ok().as_deref() == Some("1");
            // On Apple Silicon UMA, keep zero-copy `.qsc` mmap `gemv_kq` as default (saves 406 MiB wired RAM on
            // 16 GiB Macs and avoids high-entropy multi-token rescore variance); `LUNATIC_Q6KP=1` opts into Q6KP!
            let enable_q6kp_platform = if cfg!(target_os = "macos") {
                std::env::var("LUNATIC_Q6KP").ok().as_deref() == Some("1")
            } else {
                fits_uma_ws
            };
            let use_q6kp = enable_q6kp_platform
                && m_cap <= max_q6kp_m
                && ent.canonical == Canonical::Q6K
                && vocab >= 16_384
                && e % 256 == 0
                && std::env::var("LUNATIC_NO_Q6KP").ok().as_deref() != Some("1");
            let split_lm_fits_ws = if slots <= 1 {
                true
            } else {
                let heap = gpu.device_local_heap_bytes();
                if heap == 0 {
                    true
                } else {
                    let kv_head_u32_est = kv_fmt.head_u32(hd) as u64;
                    let bank_est = (n_qsa_total as u64)
                        * ((ctx_aligned as u64) * 2 * (nkv as u64) * kv_head_u32_est * 4
                            + ((ctx_aligned / 4) as u64) * (idx_hd as u64) * 2);
                    let anchor_est = 64u64 << 20;
                    let post_scratch_est = 2150u64 << 20;
                    let split_extra = kernels::qwen4_lm_head::w0_bytes(vocab as u32, e as u32)
                        + kernels::qwen4_lm_head::w1_bytes(vocab as u32, e as u32)
                        + kernels::qwen4_lm_head::norms_bytes(vocab as u32)
                        + kernels::qwen4_lm_head::tile_am_bytes(32, vocab as u32);
                    let used_now = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
                    let budget = heap - heap.div_ceil(20);
                    let fits = used_now
                        .saturating_add(bank_est)
                        .saturating_add(post_scratch_est)
                        .saturating_add((slots as u64) * (bank_est + anchor_est))
                        .saturating_add(split_extra)
                        <= budget;
                    if !fits {
                        eprintln!(
                            "qwen4: deferring ranked LM head (+{:.0} MiB w0+w1 exceeds remaining working-set headroom for --slots {slots} --ctx {ctx})",
                            split_extra as f64 / (1u64 << 20) as f64
                        );
                    }
                    fits
                }
            };
            let use_split_q8_lm = cfg!(target_os = "macos")
                && !use_q6kp
                && !qctx.exact
                && split_lm_fits_ws
                && ent.canonical == Canonical::Q8
                && vocab >= 4096
                && e % 32 == 0
                && kernels::qwen4_lm_head::split_lm_head_supported(gpu)
                && std::env::var("LUNATIC_NO_RANKED_LM").ok().as_deref() != Some("1");
            if use_q6kp {
                let (planar, lo2_off_u32) = repack_q6k_to_q6kp_cpu(sc.codes(ent), vocab, e);
                let cb = gpu.alloc(planar.len() as u64)?;
                gpu.write_buf(&cb, &planar)?;
                keep.push(cb);
                let ci = keep.len() - 1;
                let pb = kernels::upload_sidecar_stream(gpu, sc, ent.params_off, sc.params(ent))?;
                keep.push(pb);
                let pi = keep.len() - 1;
                sc.advise_dontneed(ent);
                (DenseW { ci, pi, canon: Canonical::Q6K, k: e as u32, rows: vocab as u32, wht128: false, ws: None }, Some(lo2_off_u32))
            } else {
                let w = DenseW::upload(gpu, g, sc, &mut keep, i_dummy, "output.weight")?;
                if use_split_q8_lm {
                    // Build 5-bit leading plane `w0` (303 MiB) + 3-bit residual plane `w1` (182 MiB) + `norms` (1 MiB)
                    // for true 5+3 split ranking; zero-copy `w.ci`/`w.pi` handles single-pass full-vocab calls (`most=0`).
                    let (w0, w1, norms) = kernels::qwen4_lm_head::repack_split_q8_gpu(
                        gpu,
                        &keep[w.ci],
                        &keep[w.pi],
                        vocab as u32,
                        e as u32,
                    )?;
                    let i_w0 = keep.len();
                    keep.push(w0);
                    let i_w1 = keep.len();
                    keep.push(w1);
                    let i_norms = keep.len();
                    keep.push(norms);
                    split_lm_weights = Some((i_w0, i_w1, i_norms));
                }
                (w, None)
            }
        };
        let moe_streamer = if is_moe_streaming {
            let kv_head_u32_est = kv_fmt.head_u32(hd) as u64;
            let conc_est = concurrent_slots(slots);
            let regions_est = (conc_est + 1) as u64;
            let kv_bytes_exact = (ctx_aligned as u64)
                .saturating_mul(n_qsa_total as u64)
                .saturating_mul(2 * (nkv as u64) * kv_head_u32_est * 4)
                .saturating_mul(regions_est);
            let idx_pool_exact = (n_qsa_total as u64)
                .saturating_mul((ctx_aligned / 4) as u64)
                .saturating_mul((idx_hd * 2) as u64)
                .saturating_mul(regions_est);
            let idx_raw_exact = (n_qsa_total as u64)
                .saturating_mul(4096)
                .saturating_mul((idx_hd * 2) as u64)
                .saturating_mul(regions_est);
            let extra_state_exact = if conc_est > 0 {
                let per_slot = (n_gdn * nv * d_state * d_state * 2
                    + n_gdn * conv_dim * (cfg.conv_kernel as usize - 1) * 4
                    + hc_dim * cfg.ple_conv_hist().max(1) as usize * 4) as u64;
                per_slot.saturating_mul((2 * conc_est) as u64)
            } else {
                0
            };
            let kv_res = kv_bytes_exact
                .saturating_add(idx_pool_exact)
                .saturating_add(idx_raw_exact)
                .saturating_add(extra_state_exact)
                .saturating_add(256u64 << 20);
            let ms = crate::moe_stream::ModelMoeStreamer::new(
                gpu,
                g,
                sc,
                &mut keep,
                i_dummy,
                n_layer,
                k_exp,
                m_cap,
                kv_res,
                #[cfg(target_os = "linux")] plan,
            )?;
            for (il, blk) in blocks.iter_mut().enumerate() {
                let lb = ms.layer_bindings(il);
                let ws_g = ExpsW::upload_nvfp4_scales(gpu, g, &mut keep, &format!("blk.{il}.ffn_gate_exps.weight"), n_exp)?;
                let ws_u = ExpsW::upload_nvfp4_scales(gpu, g, &mut keep, &format!("blk.{il}.ffn_up_exps.weight"), n_exp)?;
                let ws_d = ExpsW::upload_nvfp4_scales(gpu, g, &mut keep, &format!("blk.{il}.ffn_down_exps.weight"), n_exp)?;
                blk.w_gate_exps = ExpsW::from_stream(lb.w13, ws_g)?;
                blk.w_up_exps = ExpsW::from_stream(
                    lb.up.context("Qwen4 expects SplitGateUpDown bundle")?,
                    ws_u,
                )?;
                blk.w_down_exps = ExpsW::from_stream(lb.down, ws_d)?;
            }
            Some(ms)
        } else {
            None
        };
        let mut la_routers: Vec<Option<(DenseW, usize)>> = (0..n_layer).map(|_| None).collect();
        let mut la_horizons: Vec<usize> = vec![0; n_layer];
        if is_moe_streaming && !matches!(std::env::var("QWEN4_MOE_LOOKAHEAD").ok().as_deref(), Some("0" | "false")) {
            let unity = vec![1.0f32; e];
            let mut routers_f32: Vec<Vec<f32>> = Vec::with_capacity(n_layer);
            for il in 0..n_layer {
                routers_f32.push(dequant_gguf_f32(g, &format!("blk.{il}.ffn_gate_inp.weight"))?);
            }
            for il in 0..n_layer {
                let h_la = (n_layer - 1 - il).min(crate::moe_stream::DEEP_LA_HORIZON);
                if h_la == 0 {
                    continue;
                }
                let fut: Vec<(&[f32], &[f32])> = (1..=h_la)
                    .map(|k| (routers_f32[il + k].as_slice(), unity.as_slice()))
                    .collect();
                let (codes, params) =
                    crate::moe_stream::quantize_gamma_lookahead_q8(&fut, &unity, e);
                let cb = gpu.alloc(codes.len() as u64)?;
                gpu.write_buf(&cb, &codes)?;
                keep.push(cb);
                let ci = keep.len() - 1;
                let pb = gpu.alloc(params.len() as u64)?;
                gpu.write_buf(&pb, &params)?;
                keep.push(pb);
                let pi = keep.len() - 1;
                la_routers[il] = Some((
                    DenseW {
                        ci,
                        pi,
                        canon: Canonical::Q8,
                        k: e as u32,
                        rows: (h_la * n_exp) as u32,
                        wht128: false,
                        ws: None,
                    },
                    h_la,
                ));
                la_horizons[il] = h_la;
            }
        }
        let (i_res_mask, res_words_per_layer, cache_bias) = match moe_streamer.as_ref() {
            Some(ms) => (ms.res_mask_buf_idx(), ms.res_words_per_layer(), ms.cache_bias()),
            None => (i_dummy, 0u32, 0.0f32),
        };
        // Draft-only Q4_K LM head for MTP proposals (target w_output stays untouched Q6_K -> 100% lossless!).
        // On Apple Silicon UMA, 49,152 rows (matching DFlash2's 49K shortlist) halves draft LM-head traffic
        // (113 MB -> 56.6 MB, -0.60 ms/draft on M4) while covering >99.4% of token frequency mass.
        let default_mtp_vocab = 49_152u32;
        let mtp_vocab: u32 = std::env::var("QWEN4_MTP_VOCAB")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(default_mtp_vocab)
            .min(vocab as u32);
        let w_mtp_output = if want_mtp && mtp_vocab > 0 {
            Some(upload_mtp_lm_head_q4k(gpu, g, &mut keep, mtp_vocab)?)
        } else {
            None
        };

        let (mtp_w, ext_mtp_sc) = if want_mtp {
            let (mg, msc): (&Gguf, &Sidecar) = if let Some((ref eg, ref esc)) = ext_mtp {
                (eg, esc)
            } else {
                (g, sc)
            };
            let il = n_layer;
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let mut eh_norms = dequant_gguf_f32(mg, &pfx("nextn.enorm.weight"))?;
            eh_norms.extend(dequant_gguf_f32(mg, &pfx("nextn.hnorm.weight"))?);
            let i_enorm_hnorm = upload_f32(&mut keep, gpu, &eh_norms)?;
            let w_eh_proj = DenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &pfx("nextn.eh_proj.weight"))?;
            let mtp_recr = cfg.is_recr.get(il).copied().unwrap_or(false);
            let block = load_block(mg, msc, mtp_recr, il, false, &mut gdn_idx, &mut qsa_idx, &mut keep, &mut wht_matrices, &mut wht_saved_bytes)?;
            let i_hc_head_norm = upload_f32(&mut keep, gpu, &dequant_gguf_f32(mg, &pfx("nextn.hc_head_norm.weight"))?)?;
            let w_hc_head_down = DenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &pfx("nextn.hc_head_down.weight"))?;
            let w_hc_head_up = DenseW::upload(gpu, mg, msc, &mut keep, i_dummy, &pfx("nextn.hc_head_up.weight"))?;
            if let Some((ref eg, ref esc)) = ext_mtp {
                eg.advise_dontneed();
                esc.advise_dontneed_all();
            }
            (
                Some(MtpW { i_enorm_hnorm, w_eh_proj, block, i_hc_head_norm, w_hc_head_down, w_hc_head_up }),
                ext_mtp.map(|(_, esc)| esc),
            )
        } else {
            (None, None)
        };

        // On macOS keep token_embd page-mapped instead of copying ~286 MB into anonymous host RAM. The mmap
        // path is already used for streaming models; on this M4 model it cuts peak RSS by ~253 MiB with identical outputs.
        let te = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("missing token_embd")?;
        let emb_canon = Canonical::from_ggml(te.ty.context("unknown emb type")?).context("unmapped emb type")?;
        let emb_row_bytes = (e / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
        let emb_bytes = crate::moe_stream::HostEmbTable::load(
            g, "token_embd.weight", is_moe_streaming || cfg!(target_os = "macos"),
        )?;
        let emb_scale = crate::qwen35::nvfp4_weight_scale(g, "token_embd.weight")?.unwrap_or(1.0);
        g.advise_dontneed();
        sc.advise_dontneed_all();

        // ---- Allocate activations, states, and KV/indexer caches ----
        // On Metal & Vulkan (`ReplaySSM` + FP16 GDN state w/ FP32 math):
        // - `gdn_f16` halves every GDN state matrix (60 MiB -> 30 MiB on 35B, saving 120 MiB across live + 3 prefix slots).
        // - `replay_ssm` keeps a SINGLE live state slot (`n_slots_state = 1` instead of `m_cap + 1 = 9`, saving another 262 MiB!),
        //   runs batched verify in zero-write read-only mode (`0x2000_0000`), and commits `1..=n_kept` accepted tokens in place
        //   via a <0.3 ms 30-layer state-only replay!
        let gdn_f16 = !matches!(std::env::var("QWEN4_GDN_F32").ok().as_deref(), Some("1" | "true"));
        let replay_ssm = m_cap > 1
            && !matches!(std::env::var("QWEN4_NO_REPLAY_SSM").ok().as_deref(), Some("1" | "true"));
        // On macOS M5+, prefer `lanes` for `--slots 2..=4` when it fits (supports sampled + DFlash-2);
        // otherwise fall back to `n_conc_slots` (`--slots 2..=8` greedy concurrent decode, M1-M5+).
        #[cfg(target_os = "macos")]
        let lanes = {
            let ok = lanes > 1
                && lanes <= lanes::MAX_LANES
                && replay_ssm
                && gdn_f16
                && (8..=lanes::PASS_ROWS).contains(&m_cap)
                && !is_moe_streaming
                && mtp_w.is_none()
                && q6kp_lo2_u32.is_none()
                && lanes::fits(gpu, cfg, &blocks, [&w_out_hc_down, &w_out_hc_up, &w_output], qctx);
            if ok { lanes.min(lanes::MAX_LANES) } else { 0 }
        };
        #[cfg(not(target_os = "macos"))]
        let lanes = 0usize;
        // Concurrent decode slots (`--slots N`, N > 1, Vulkan & macOS Metal when `lanes == 0`):
        // `N` user slots (capped at 8) plus the single-sequence scratch at region/state slot 0.
        // History banks are off in this mode.
        let n_conc_slots = if lanes == 0 { concurrent_slots(slots) } else { 0 };
        let conc_regions = if n_conc_slots > 0 { n_conc_slots + 1 } else { 1 };
        let base_state_slots = if replay_ssm || m_cap <= 1 { 1 } else { m_cap + 1 };
        let n_slots_state = base_state_slots.max(conc_regions);
        let gdn_state_elems = n_gdn * nv * d_state * d_state;
        let gdn_state_bytes = gdn_state_elems * if gdn_f16 { 2 } else { 4 };
        let gdn_snap_stride = (gdn_state_elems as u32) | if gdn_f16 { 0x8000_0000 } else { 0 };
        let i_gdn_state = alloc_bytes(&mut keep, gpu, (n_slots_state * gdn_state_bytes) as u64)?;

        let gdn_conv_elems = n_gdn * conv_dim * (cfg.conv_kernel as usize - 1);
        let gdn_conv_bytes = gdn_conv_elems * 4;
        let i_gdn_conv = alloc_bytes(&mut keep, gpu, (n_slots_state * gdn_conv_bytes) as u64)?;

        let ple_hist = cfg.ple_conv_hist() as usize;
        let ple_conv_elems = hc_dim * ple_hist.max(1);
        let ple_conv_bytes = ple_conv_elems * 4;
        let i_ple_conv = alloc_bytes(&mut keep, gpu, (n_slots_state * ple_conv_bytes) as u64)?;

        let max_pool = (ctx_aligned / 4) as usize;
        let kv_head_u32 = kv_fmt.head_u32(hd);
        let i_kv_cache = alloc_bytes(
            &mut keep,
            gpu,
            conc_regions as u64 * (n_qsa_total * ctx_aligned as usize * 2 * nkv * kv_head_u32 * 4) as u64,
        )?;
        // Fixed 4096-slot ring buffer for raw indexer keys (~11 MiB fixed even at 131K–1M ctx!)
        let i_idx_raw = alloc_bytes(&mut keep, gpu, conc_regions as u64 * (n_qsa_total * 4096 * idx_hd * 2) as u64)?;
        let i_idx_pool = alloc_bytes(&mut keep, gpu, conc_regions as u64 * (n_qsa_total * max_pool * idx_hd * 2) as u64)?;
        // Rows of the pass's scratch: more where one pass serves several conversations.
        #[cfg(target_os = "macos")]
        let (row_cap, qctx) = if lanes > 0 {
            (lanes::PASS_ROWS, QuantCtx { nax_rows: lanes::PASS_ROWS as u32, ..qctx })
        } else {
            (m_cap, qctx)
        };
        #[cfg(not(target_os = "macos"))]
        let row_cap = m_cap;
        // One bit for each row of the pass that is in use.
        #[cfg(target_os = "macos")]
        let i_rows_used = if lanes > 0 { alloc_f32(&mut keep, gpu, 4)? } else { i_dummy };
        #[cfg(not(target_os = "macos"))]
        let i_rows_used = i_dummy;
        let i_idx_scores = alloc_f32(&mut keep, gpu, row_cap * max_pool)?;
        let i_idx_sel = alloc_f32(&mut keep, gpu, row_cap * top_blk)?;
        let qsa_dec_sk = if use_qsa_wave32(gpu) { 32usize } else { 8 };
        let i_qsa_part_o = alloc_f32(&mut keep, gpu, row_cap * qsa_dec_sk * nh * hd)?;
        let i_qsa_part_ml = alloc_f32(&mut keep, gpu, row_cap * qsa_dec_sk * nh * 2)?;

        // 32 words: the M=1/single-slot frame uses [0..16]; tree/lanes use up to [0..24]; multislot decode
        // (frame[6] bit 0x04000000, Linux Vulkan only) adds frame[13..16] = per-slot KV / index-pool / raw-ring
        // row strides and per-row frames: [16 + m] logical position, [24 + m] sequence slot (see Qwen4Gpu spec).
        let i_frame = upload_f32(&mut keep, gpu, &[0.0f32; 32])?;
        let i_res_hc = alloc_f32(&mut keep, gpu, row_cap * hc_dim)?;
        let dbg_layers = if std::env::var("QWEN4_DEBUG_LAYER_DUMP").as_deref() == Ok("1") {
            Some(alloc_f32(&mut keep, gpu, 32 * n_layer * hc_dim)?)
        } else {
            None
        };
        let ple_dim = cfg.ple_emb_dim().max(32) as usize;
        let i_ple_emb = alloc_f32(&mut keep, gpu, row_cap * ple_dim)?;
        let i_ple_q8 = alloc_bytes(&mut keep, gpu, (row_cap * ple_dim) as u64)?;
        let i_ple_sa = alloc_f32(&mut keep, gpu, (row_cap * ple_dim).div_ceil(32))?;
        let i_ple_key = alloc_f32(&mut keep, gpu, row_cap * hc_dim)?;
        let i_ple_val = alloc_f32(&mut keep, gpu, row_cap * e)?;
        let i_ple_gated = alloc_f32(&mut keep, gpu, row_cap * hc_dim)?;
        let i_ple_normed = alloc_f32(&mut keep, gpu, row_cap * hc_dim)?;

        let i_xn = alloc_f32(&mut keep, gpu, row_cap * hc_dim)?;
        let i_xn_q8 = alloc_bytes(&mut keep, gpu, (row_cap * hc_dim) as u64)?;
        let i_xn_sa = alloc_f32(&mut keep, gpu, row_cap * hc_dim / 32)?;
        let i_lo_inj = alloc_f32(&mut keep, gpu, row_cap * (hc_lr + hc))?;
        let i_inject_w = alloc_f32(&mut keep, gpu, row_cap * hc)?;
        let i_lo_f32 = alloc_f32(&mut keep, gpu, row_cap * hc_lr)?;
        let i_lo_q8 = alloc_bytes(&mut keep, gpu, (row_cap * hc_lr) as u64)?;
        let i_lo_sa = alloc_f32(&mut keep, gpu, row_cap * hc_lr / 32)?;
        let i_hc_gate = alloc_f32(&mut keep, gpu, row_cap * hc_dim)?;
        let i_cur = alloc_f32(&mut keep, gpu, row_cap * e)?;
        let i_cur_q8 = alloc_bytes(&mut keep, gpu, (row_cap * e) as u64)?;
        let i_cur_sa = alloc_f32(&mut keep, gpu, row_cap * e / 32)?;
        let any_cur_wht = blocks.iter().any(|b| {
            let mix_wht = match &b.mixer {
                MixerW::Gdn { w_qkvz, .. } => w_qkvz.wht128,
                MixerW::Qsa { w_q, w_k, w_v, .. } => w_q.wht128 || w_k.wht128 || w_v.wht128,
            };
            let sh_wht = b.w_sh_gate_up.as_ref().map_or(b.w_sh_gate.wht128 || b.w_sh_up.wht128, |w| w.wht128);
            mix_wht || sh_wht
        });
        let (i_cur_wht_q8, i_cur_wht_sa) = if any_cur_wht {
            (
                alloc_bytes(&mut keep, gpu, (row_cap * e) as u64)?,
                alloc_f32(&mut keep, gpu, row_cap * e / 32)?,
            )
        } else {
            (i_dummy, i_dummy)
        };
        // Tensor-core grouped-MoE verify scratch (M = 2/4/8): F16 FFN input, sorted slot list, tile table.
        let i_cur_f16 = alloc_bytes(&mut keep, gpu, (row_cap * e * 2) as u64)?;
        let i_sslots = alloc_f32(&mut keep, gpu, row_cap * k_exp)?;
        let i_ttab = alloc_f32(&mut keep, gpu, 1 + 3 * row_cap * k_exp)?;

        // GDN / QSA mixer scratch (`ReplaySSM` gives each trunk GDN layer its own qkvz/ba slot (~11.3 MiB total at M=8)
        // so `commit_state` replays accepted tokens in <0.3 ms without storing 9× recurrent state snapshots!)
        let n_gdn_total = gdn_idx as usize;
        let mut i_qkvz_layers = Vec::with_capacity(n_gdn_total.max(1));
        let mut i_ba_layers = Vec::with_capacity(n_gdn_total.max(1));
        if replay_ssm {
            for _ in 0..n_gdn_total.max(1) {
                i_qkvz_layers.push(alloc_f32(&mut keep, gpu, row_cap * qkvz_dim)?);
                i_ba_layers.push(alloc_f32(&mut keep, gpu, row_cap * 2 * nv)?);
            }
        } else {
            let iq = alloc_f32(&mut keep, gpu, row_cap * qkvz_dim)?;
            let ib = alloc_f32(&mut keep, gpu, row_cap * 2 * nv)?;
            for _ in 0..n_gdn_total.max(1) {
                i_qkvz_layers.push(iq);
                i_ba_layers.push(ib);
            }
        }
        let i_qkv_silu = alloc_f32(&mut keep, gpu, row_cap * conv_dim)?;
        let i_gb = alloc_f32(&mut keep, gpu, row_cap * 2 * nv)?;
        let i_delta_out = alloc_f32(&mut keep, gpu, row_cap * val_dim)?;
        let i_attn_q8 = alloc_bytes(&mut keep, gpu, (row_cap * (nh * hd).max(val_dim)) as u64)?;
        let i_attn_sa = alloc_f32(&mut keep, gpu, row_cap * (nh * hd).max(val_dim) / 32)?;
        let i_attn_out = alloc_f32(&mut keep, gpu, row_cap * e)?;

        let i_q_gate = alloc_f32(&mut keep, gpu, row_cap * nh * 2 * hd)?;
        let i_k_in = alloc_f32(&mut keep, gpu, row_cap * nkv * hd)?;
        let i_v_in = alloc_f32(&mut keep, gpu, row_cap * nkv * hd)?;
        let i_q_buf = alloc_f32(&mut keep, gpu, row_cap * nh * hd)?;
        let i_gate_buf = alloc_f32(&mut keep, gpu, row_cap * nh * hd)?;
        let i_idx_q = alloc_f32(&mut keep, gpu, row_cap * idx_h * idx_hd)?;
        let i_idx_k = alloc_f32(&mut keep, gpu, row_cap * idx_hd)?;

        // MoE + shared expert scratch
        let i_router = alloc_f32(&mut keep, gpu, row_cap * n_exp)?;
        let i_exp_ids = alloc_f32(&mut keep, gpu, row_cap * k_exp)?;
        let i_exp_rw = alloc_f32(&mut keep, gpu, row_cap * k_exp)?;
        let la_h_max = crate::moe_stream::DEEP_LA_HORIZON;
        let i_la_router = alloc_f32(&mut keep, gpu, if is_moe_streaming { la_h_max * n_exp } else { 4 })?;
        let i_la_ids = alloc_f32(&mut keep, gpu, if is_moe_streaming { la_h_max * 32 } else { 4 })?;
        let i_la_rw = alloc_f32(&mut keep, gpu, if is_moe_streaming { la_h_max * 32 } else { 4 })?;
        let i_dedup = alloc_f32(&mut keep, gpu, 1 + m_cap * k_exp * (2 + m_cap))?;
        // Indirect dispatch arguments `[gx_gu, uniq, 1, 0, gx_dn, uniq, 1, 0]` written by `Q4_OP_ROUTER_TOP8`
        // so `w_gate_exps`, `w_up_exps`, and `w_down_exps` launch ZERO empty threadgroups at `M = 2, 4, 8`!
        let max_moe_tiles = (row_cap * k_exp).min(n_exp);
        let d_tiles_max = (e / 64).max(1);
        let i_moe_indirect = alloc_f32(&mut keep, gpu, 16 + max_moe_tiles * (1 + d_tiles_max))?;
        let i_exp_gate = alloc_f32(&mut keep, gpu, row_cap * k_exp * n_ff)?;
        let i_exp_up = alloc_f32(&mut keep, gpu, row_cap * k_exp * n_ff)?;
        let i_exp_q8 = alloc_bytes(&mut keep, gpu, (row_cap * k_exp * n_ff) as u64)?;
        let i_exp_sa = alloc_f32(&mut keep, gpu, row_cap * k_exp * n_ff / 32)?;
        let i_exp_down = alloc_f32(&mut keep, gpu, row_cap * k_exp * e)?;

        let i_sh_gate = alloc_f32(&mut keep, gpu, row_cap * 2 * n_ff_sh)?;
        let i_sh_up = alloc_f32(&mut keep, gpu, row_cap * n_ff_sh)?;
        let i_sh_q8 = alloc_bytes(&mut keep, gpu, (row_cap * n_ff_sh) as u64)?;
        let i_sh_sa = alloc_f32(&mut keep, gpu, row_cap * n_ff_sh / 32)?;
        let i_sh_down = alloc_f32(&mut keep, gpu, row_cap * e)?;

        let i_logits = keep.len();
        keep.push(gpu.alloc_readback(((row_cap * vocab).max(1) * 4) as u64)?);
        let i_am_vals = alloc_f32(&mut keep, gpu, row_cap * 64)?;
        let i_am_idxs = alloc_f32(&mut keep, gpu, row_cap * 64)?;
        let i_argmax = alloc_f32(&mut keep, gpu, row_cap)?;
        // Bit-plane split ranked Q8_0 LM head scratch (Apple10 M5+ only; ~2 MB total for 32 rows).
        let split_lm = if let Some((i_w0, i_w1, i_norms)) = split_lm_weights {
            let i_ranked = alloc_bytes(&mut keep, gpu, kernels::qwen4_lm_head::ranked_rows_bytes(row_cap as u32))?;
            let i_sum_a = alloc_bytes(&mut keep, gpu, kernels::qwen4_lm_head::sum_a_bytes(row_cap as u32, e as u32))?;
            let i_tile_am = alloc_bytes(&mut keep, gpu, kernels::qwen4_lm_head::tile_am_bytes(row_cap as u32, vocab as u32))?;
            let i_cfg = alloc_bytes(&mut keep, gpu, kernels::qwen4_lm_head::LM_HEAD_CFG_STATS_BYTES)?;
            let i_tiles = keep.len();
            keep.push(gpu.alloc_readback(kernels::qwen4_lm_head::survived_tiles_bytes(vocab as u32))?);
            gpu.write_buf(&keep[i_cfg], bytemuck::cast_slice(&[1u32, 0, 0, 0]))?;
            gpu.write_buf(&keep[i_tiles], bytemuck::cast_slice(&[kernels::qwen4_lm_head::LM_HEAD_TILES_FULL_SENTINEL]))?;
            Some((i_w0, i_w1, i_norms, i_ranked, i_sum_a, i_tile_am, i_cfg, i_tiles))
        } else {
            None
        };
        let i_lm_cfg = split_lm.map(|s| s.6);
        let i_lm_tiles = split_lm.map(|s| s.7);
        // Tiny Q6KP scratch buffers: give `i_q6kp_up` its own `DEVICE_LOCAL` buffer instead of aliasing
        // `i_logits` (`HOST_CACHED` GTT on AMD RADV), so screened greedy `Q6KP_OP_SCREEN`/`RESCORE` never
        // write/read intermediate u8 bounds across non-`DEVICE_LOCAL` host-cached memory!
        let i_q6kp_xm = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { m_cap * (e / 16) * 4 } else { 4 })?;
        let i_q6kp_up = if cfg!(target_os = "macos") {
            alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { (m_cap * vocab).max(4) } else { 4 })?
        } else {
            alloc_bytes(&mut keep, gpu, if q6kp_lo2_u32.is_some() { (m_cap * vocab).max(4) as u64 } else { 16 })?
        };
        let q6kp_met_words = if m_cap > 4 { 4200 } else { 2100 };
        let i_q6kp_met = alloc_f32(&mut keep, gpu, if q6kp_lo2_u32.is_some() { q6kp_met_words } else { 4 })?;

        // MTP scratch buffers (shared scratch for block, own inputs/frame/argmax + _a M=2 slot for batched sync+draft!)
        let mtp_m_cap = if m_cap >= 2 && mtp_w.is_some() { 2usize } else { 1usize };
        let i_mtp_tok_emb = alloc_f32(&mut keep, gpu, e)?;
        let i_mtp_tok_emb_a = alloc_f32(&mut keep, gpu, mtp_m_cap * e)?;
        let i_mtp_h_in = alloc_f32(&mut keep, gpu, hc_dim)?;
        let i_mtp_eh_q8 = alloc_bytes(&mut keep, gpu, (mtp_m_cap * hc * 2 * e) as u64)?;
        let i_mtp_eh_sa = alloc_f32(&mut keep, gpu, mtp_m_cap * hc * 2 * e / 32)?;
        let i_mtp_hc_out = alloc_f32(&mut keep, gpu, mtp_m_cap * hc_dim)?;
        let i_mtp_frame = upload_f32(&mut keep, gpu, &[0.0f32; 8])?;
        let i_mtp_frame_a = upload_f32(&mut keep, gpu, &[0.0f32; 8])?;
        let i_mtp_argmax = alloc_f32(&mut keep, gpu, 4)?;

        let allow_moe_indirect =
            std::env::var("LUNATIC_NO_MOE_INDIRECT").ok().as_deref() != Some("1");
        let allow_hc_fuse =
            std::env::var("LUNATIC_NO_HC_FUSE").ok().as_deref() != Some("1");

        // The verify tiles of M5+ (`qwen4_verify_nax.metal`), at every verify width.
        let nax_verify = |m: u32| (2..=qctx.nax_rows).contains(&m) && !qctx.exact && kernels::qwen4::verify_nax_ok(gpu);

        let shape = StateShape {
            hc_dim: hc_dim as u32,
            ple_conv_elems: ple_conv_elems as u32,
            conv_dim: conv_dim as u32,
            conv_hist: cfg.conv_kernel - 1,
            qkvz_dim: qkvz_dim as u32,
            gdn_conv_elems: gdn_conv_elems as u32,
            nk: nk as u32,
            nv: nv as u32,
            d_state: d_state as u32,
            gdn_snap_stride,
            replay_f16: replay_ssm && gdn_f16,
            nh: nh as u32,
            nkv: nkv as u32,
            hd: hd as u32,
            idx_h: idx_h as u32,
            idx_hd: idx_hd as u32,
            top_blk: top_blk as u32,
            qsa_dec_sk: qsa_dec_sk as u32,
            kv_fmt,
            n_rot: cfg.rope_dims,
            rope_base: cfg.rope_base,
            eps,
            exact: qctx.exact,
            multislot: n_conc_slots > 0,
        };
        // The live conversation's state and the pass's row buffers from row 0.
        let live_state = |res_hc: usize, frame: usize| StateBufs {
            frame: &keep[frame],
            gdn_state: &keep[i_gdn_state],
            gdn_conv: &keep[i_gdn_conv],
            ple_conv: &keep[i_ple_conv],
            kv: &keep[i_kv_cache],
            idx_raw: &keep[i_idx_raw],
            idx_pool: &keep[i_idx_pool],
            kv_rows: ctx_aligned,
            res_hc: &keep[res_hc],
            ple_normed: &keep[i_ple_normed],
            ple_gated: &keep[i_ple_gated],
            qkvz: i_qkvz_layers.iter().map(|&i| &keep[i]).collect(),
            ba: i_ba_layers.iter().map(|&i| &keep[i]).collect(),
            qkv_silu: &keep[i_qkv_silu],
            gb: &keep[i_gb],
            delta_out: &keep[i_delta_out],
            attn_q8: &keep[i_attn_q8],
            attn_sa: &keep[i_attn_sa],
            q_gate: &keep[i_q_gate],
            k_in: &keep[i_k_in],
            v_in: &keep[i_v_in],
            q_buf: &keep[i_q_buf],
            gate_buf: &keep[i_gate_buf],
            idx_q: &keep[i_idx_q],
            idx_k: &keep[i_idx_k],
            idx_scores: &keep[i_idx_scores],
            idx_sel: &keep[i_idx_sel],
            part_o: &keep[i_qsa_part_o],
            part_ml: &keep[i_qsa_part_ml],
            dummy: &keep[i_dummy],
        };

        // ---- Helper: append one HC pre-mix sequence ----
        #[allow(clippy::too_many_arguments)]
        let append_hc_mix = |steps: &mut Vec<Q4Step>,
                             pipes: &mut Vec<Pipe>,
                             m: u32,
                             src_res: usize,
                             w_norm: usize,
                             w_down: &DenseW,
                             w_up: &DenseW,
                             has_inject: bool,
                             norm_done: bool,
                             first_bar: bool|
         -> Result<()> {
            let d = &keep[i_dummy];
            let mut next_bar = first_bar;
            if !norm_done {
                let p_n = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_HC_NORM_Q, m, &keep[src_res], &keep[w_norm], &keep[i_xn], &keep[i_xn_q8], &keep[i_xn_sa], d)?,
                );
                steps.push(q4_step(p_n, q4_op_push(Q4_OP_HC_NORM_Q, e as u32, hc as u32, 0, 0, 0, eps, 0.0), hc as u32, m, next_bar));
                next_bar = true;
            }

            let (pd, pushd, gd, gdy) = w_down.pipe_m(gpu, &keep, pipes, m, i_xn, i_xn_q8, i_xn_sa, i_lo_inj, qctx)?;
            steps.push(q4_step(pd, pushd, gd, gdy, next_bar));

            let stride = w_down.rows;
            if allow_hc_fuse
                && nax_verify(m)
                && w_up.canon == Canonical::Q8
                && hc == 4
                && hc_lr == 256
                && w_up.k == 256
                && w_up.rows == (hc * e) as u32
                && e % 32 == 0
            {
                let p = push_pipe(
                    pipes,
                    kernels::qwen4::pipe_q4_hc_mix_verify_nax(
                        gpu, m, &keep[w_up.ci], &keep[w_up.pi], &keep[i_lo_inj], &keep[i_inject_w], &keep[i_xn],
                        &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa],
                    )?,
                );
                let push = q4_op_push(
                    kernels::qwen4::Q4_OP_HC_UP_MIX_VERIFY,
                    e as u32,
                    w_up.k,
                    stride,
                    if has_inject { hc as u32 } else { 0 },
                    0,
                    inv_hc,
                    0.0,
                );
                steps.push(q4_step(p, push, (e / 32) as u32, 1, true));
                return Ok(());
            }

            let p_lo = push_pipe(
                pipes,
                pipe_q4_op(gpu, Q4_OP_HC_LO_SILU_Q, m, &keep[i_lo_inj], &keep[i_inject_w], &keep[i_lo_f32], &keep[i_lo_q8], &keep[i_lo_sa], d)?,
            );
            steps.push(q4_step(
                p_lo,
                q4_op_push(Q4_OP_HC_LO_SILU_Q, hc_lr as u32, stride, if has_inject { hc as u32 } else { 0 }, 1, 0, inv_hc, 0.0),
                1,
                m,
                true,
            ));

            if allow_hc_fuse
                && !qctx.exact
                && matches!(w_up.canon, Canonical::Bf16 | Canonical::F16)
                && hc == 4
                && hc_lr == 256
                && w_up.k == 256
                && w_up.rows == (hc * e) as u32
                && e % 32 == 0
                && (1..=8).contains(&m)
            {
                let is_f16 = u32::from(w_up.canon == Canonical::F16);
                let p_ugm = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_HC_UP_GATE_MIX_Q, m, &keep[w_up.ci], &keep[i_lo_f32], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_xn])?,
                );
                steps.push(q4_step(
                    p_ugm,
                    q4_op_push(Q4_OP_HC_UP_GATE_MIX_Q, e as u32, is_f16, 0, 0, 0, inv_hc, 0.0),
                    (e / 32) as u32,
                    1,
                    true,
                ));
            } else {
                let (pu, pushu, gu, guy) = w_up.pipe_m(gpu, &keep, pipes, m, i_lo_f32, i_lo_q8, i_lo_sa, i_hc_gate, qctx)?;
                steps.push(q4_step(pu, pushu, gu, guy, true));

                let p_gm = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_HC_GATE_MIX_Q, m, &keep[i_xn], &keep[i_hc_gate], &keep[i_cur], &keep[i_cur_q8], &keep[i_cur_sa], d)?,
                );
                steps.push(q4_step(
                    p_gm,
                    q4_op_push(Q4_OP_HC_GATE_MIX_Q, e as u32, hc as u32, 0, 0, 0, inv_hc, 0.0),
                    (e as u32).div_ceil(256),
                    m,
                    true,
                ));
            }
            Ok(())
        };

        #[derive(Clone, Copy)]
        struct Q4MoeSplit {
            split_at: usize,
            routed_start: usize,
            down_start: usize,
            combine_start: usize,
        }

        // ---- Helper: append one block (GDN or QSA + MoE + ShExp + optional DFlash2 tap capture) ----
        // M4's non-NAX verify tiles support arbitrary N, so 5..7-row rounds need not pay for a
        // padded M=8 graph. Opt-in until measured; M5+ NAX already has its own width-tiled path.
        let exact_width_graphs = cfg!(target_os = "macos")
            && gpu.apple_family() == 9
            && !qctx.exact
            && m_cap >= 8
            && !is_moe_streaming
            && std::env::var("LUNATIC_QWEN4_EXACT_WIDTH").ok().as_deref() == Some("1");
        // Set while recording the opt-in exact-width (5..=7 row) graphs so width-sensitive ops can use the
        // padded M=8 kernel specialization wherever its float codegen differs from BATCH_M=5..7.
        let exact_width_build = std::cell::Cell::new(false);
        #[allow(clippy::too_many_arguments)]
        let append_block = |steps: &mut Vec<Q4Step>,
                            pipes: &mut Vec<Pipe>,
                            m: u32,
                            il_opt: Option<usize>,
                            blk: &BlockW,
                            res_buf: usize,
                            frame_buf: usize,
                            kv_only: bool,
                            skip_pre_kv: bool,
                            short_qsa: bool,
                            attn_norm_done: bool,
                            next_hc_norm: Option<usize>,
                            first_bar: bool,
                            mut cuts: Option<&mut Vec<usize>>|
         -> Result<Option<Q4MoeSplit>> {
            // `cuts`: record a pass over several conversations, and in place of the steps that touch one conversation's
            // state (`state_steps`) only note where they go.
            let d = &keep[i_dummy];
            let state = live_state(res_buf, frame_buf);
            let mut next_bar = first_bar;

            // Optional Layer-1 PLE
            if !skip_pre_kv {
                if let Some(ref ple) = blk.ple {
                    let ple_needs_q8 = !matches!(ple.w_key.canon, Canonical::Bf16 | Canonical::F16 | Canonical::F32)
                        || !matches!(ple.w_val.canon, Canonical::Bf16 | Canonical::F16 | Canonical::F32);
                    if ple_needs_q8 {
                        let n_elems = m * cfg.ple_emb_dim();
                        let p_q = push_pipe(
                            pipes,
                            kernels::elementwise::Elem::new(gpu, &keep[i_ple_emb], d, d, &keep[i_ple_sa], &keep[i_ple_q8])?.pipe,
                        );
                        steps.push(q4_step(
                            p_q,
                            kernels::elementwise::push(kernels::elementwise::QUANT, n_elems, 0.0, 0.0, 0, 0, 0),
                            (n_elems / 32).div_ceil(256),
                            1,
                            next_bar,
                        ));
                        next_bar = true;
                    }
                    let (ple_q8, ple_sa) = if ple_needs_q8 { (i_ple_q8, i_ple_sa) } else { (i_dummy, i_dummy) };
                    let (pk, pushk, gk, gky) = ple.w_key.pipe_m(gpu, &keep, pipes, m, i_ple_emb, ple_q8, ple_sa, i_ple_key, qctx)?;
                    let (pv, pushv, gv, gvy) = ple.w_val.pipe_m(gpu, &keep, pipes, m, i_ple_emb, ple_q8, ple_sa, i_ple_val, qctx)?;
                    steps.push(q4_step(pk, pushk, gk, gky, next_bar));
                    steps.push(q4_step(pv, pushv, gv, gvy, false)); // parallel with ple_key

                    let p_pg = push_pipe(
                        pipes,
                        pipe_q4_op(gpu, Q4_OP_PLE_GATE_NORM, m, &keep[i_ple_key], &keep[res_buf], &keep[i_ple_val], &keep[ple.i_norms_cat], &keep[i_ple_gated], &keep[i_ple_normed])?,
                    );
                    steps.push(q4_step(p_pg, q4_op_push(Q4_OP_PLE_GATE_NORM, e as u32, hc as u32, 0, 0, 0, eps, 0.0), hc as u32, m, true));

                    let conv_m = if exact_width_build.get() && (5..=7).contains(&m) { 8 } else { m };
                    match cuts.as_deref_mut() {
                        Some(c) => c.push(steps.len()),
                        None => ple_conv_step(steps, pipes, gpu, &shape, conv_m, &state, &keep[ple.i_conv_w], true)?,
                    }
                    next_bar = true;
                }

                // HC Pre-Mix (Attn)
                append_hc_mix(steps, pipes, m, res_buf, blk.i_hc_attn_norm, &blk.w_hc_attn_down, &blk.w_hc_attn_up, !kv_only, attn_norm_done && blk.ple.is_none(), next_bar)?;
                next_bar = true;
            }

            // Optional DFlash 2 tap capture (`attn_hc` mixed output `i_cur` at `l in [20, 24, 28, 32, 36]` -> F16 `taps_buf`)!
            let mut packed_tap = false;
            if let (Some(il), Some(df2)) = (il_opt, &dflash2) {
                if let Some(ti) = df2.cfg.target_layers.iter().position(|&tl| tl == il) {
                    let n_taps = df2.cfg.target_layers.len() as u32;
                    let p_tap = push_pipe(
                        pipes,
                        pipe_q4_op(gpu, Q4_OP_PACK_TAP_F16, m, &keep[i_cur], df2.taps_buf(), d, d, d, d)?,
                    );
                    steps.push(q4_step(
                        p_tap,
                        q4_op_push(
                            Q4_OP_PACK_TAP_F16,
                            e as u32,
                            n_taps * e as u32,
                            ti as u32 * e as u32,
                            0,
                            0,
                            0.0,
                            0.0,
                        ),
                        ((e / 2) as u32).div_ceil(256),
                        m,
                        true,
                    ));
                    packed_tap = true;
                }
            }

            // Token mixer
            let emit_cur_wht = |steps: &mut Vec<Q4Step>, pipes: &mut Vec<Pipe>, bar: bool| -> Result<()> {
                let p_wht = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, kernels::qwen4::Q4_OP_WHT128_Q8, m, &keep[i_cur], &keep[i_cur_wht_q8], &keep[i_cur_wht_sa], d, d, d)?,
                );
                steps.push(q4_step(
                    p_wht,
                    q4_op_push(kernels::qwen4::Q4_OP_WHT128_Q8, e as u32, 0, 0, 0, 0, 0.0, 0.0),
                    ((e / 128) as u32).div_ceil(8),
                    m,
                    bar,
                ));
                Ok(())
            };
            match &blk.mixer {
                MixerW::Gdn { gdn_idx, w_qkvz, w_ba, i_conv_w, i_ssm_dt, i_ssm_a, i_ssm_norm, w_out } => {
                    let i_qkvz = i_qkvz_layers[*gdn_idx as usize];
                    let i_ba = i_ba_layers[*gdn_idx as usize];
                    if w_qkvz.wht128 {
                        let (pb, pushb, gb, gby) = w_ba.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_ba, qctx)?;
                        steps.push(q4_step(pb, pushb, gb, gby, !packed_tap)); // parallel with PACK_TAP_F16
                        emit_cur_wht(steps, pipes, false)?; // parallel with w_ba & PACK_TAP_F16
                        let (pq, pushq, gq, gqy) = w_qkvz.pipe_m(gpu, &keep, pipes, m, i_dummy, i_cur_wht_q8, i_cur_wht_sa, i_qkvz, qctx)?;
                        steps.push(q4_step(pq, pushq, gq, gqy, true));
                    } else {
                        let (pq, pushq, gq, gqy) = w_qkvz.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_qkvz, qctx)?;
                        let (pb, pushb, gb, gby) = w_ba.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_ba, qctx)?;
                        steps.push(q4_step(pq, pushq, gq, gqy, !packed_tap)); // parallel with PACK_TAP_F16 (both read-only on i_cur)
                        steps.push(q4_step(pb, pushb, gb, gby, false)); // parallel with qkvz
                    }

                    let taps = [*i_conv_w, *i_ssm_dt, *i_ssm_a, *i_ssm_norm].map(|i| &keep[i]);
                    match cuts.as_deref_mut() {
                        Some(c) => c.push(steps.len()),
                        None => gdn_state_steps(steps, pipes, gpu, &shape, m, &state, *gdn_idx, taps, false, w_out.wht128)?,
                    }

                    let (po, pusho, go, goy) = w_out.pipe_m(gpu, &keep, pipes, m, i_dummy, i_attn_q8, i_attn_sa, i_attn_out, qctx)?;
                    steps.push(q4_step(po, pusho, go, goy, true));
                }
                MixerW::Qsa { qsa_idx, w_q, w_k, w_v, i_qk_norms, w_idx_q, w_idx_k, i_idx_norms, w_out } => {
                    let cur_for = |w: &DenseW| if w.wht128 { (i_dummy, i_cur_wht_q8, i_cur_wht_sa) } else { (i_cur, i_cur_q8, i_cur_sa) };
                    if kv_only {
                        let need_wht = w_k.wht128 || w_v.wht128;
                        let (pik, pushik, gik, giky) = w_idx_k.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_idx_k, qctx)?;
                        if need_wht {
                            steps.push(q4_step(pik, pushik, gik, giky, next_bar));
                            emit_cur_wht(steps, pipes, false)?;
                            let (kx, kq, ks) = cur_for(w_k);
                            let (vx, vq, vs) = cur_for(w_v);
                            let (pk, pushk, gk, gky) = w_k.pipe_m(gpu, &keep, pipes, m, kx, kq, ks, i_k_in, qctx)?;
                            let (pv, pushv, gv, gvy) = w_v.pipe_m(gpu, &keep, pipes, m, vx, vq, vs, i_v_in, qctx)?;
                            steps.push(q4_step(pk, pushk, gk, gky, true));
                            steps.push(q4_step(pv, pushv, gv, gvy, false));
                        } else {
                            let (pk, pushk, gk, gky) = w_k.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_k_in, qctx)?;
                            let (pv, pushv, gv, gvy) = w_v.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_v_in, qctx)?;
                            steps.push(q4_step(pk, pushk, gk, gky, next_bar));
                            steps.push(q4_step(pv, pushv, gv, gvy, false));
                            steps.push(q4_step(pik, pushik, gik, giky, false));
                        }
                        let p_prep = push_pipe(
                            pipes,
                            pipe_q4_qsa_kv(gpu, QSA_OP_PREP, m, kv_fmt, &keep[i_q_gate], &keep[i_k_in], &keep[i_v_in], &keep[*i_qk_norms], &keep[i_q_buf], &keep[i_gate_buf], &keep[i_kv_cache], &keep[frame_buf])?,
                        );
                        // Pure KV-only prep (`n_head = 0` skips all 32 Q workgroups!)
                        let pc_prep = PcQ4Qsa { op: QSA_OP_PREP, layer: *qsa_idx, ctx: ctx_aligned, n_head: 0, n_kv: nkv as u32, hd: hd as u32, n_rot: cfg.rope_dims, top_blk: top_blk as u32, f0: eps, f1: cfg.rope_base };
                        let p_ip = push_pipe(
                            pipes,
                            pipe_q4_qsa(gpu, QSA_OP_IDX_PREP, m, &keep[i_idx_q], &keep[i_idx_k], &keep[*i_idx_norms], &keep[i_idx_raw], &keep[i_idx_pool], d, d, &keep[frame_buf])?,
                        );
                        let pc_ip = PcQ4Qsa { op: QSA_OP_IDX_PREP, layer: *qsa_idx, ctx: ctx_aligned, n_head: 0, n_kv: 1, hd: idx_hd as u32, n_rot: cfg.rope_dims, top_blk: top_blk as u32, f0: eps, f1: cfg.rope_base };
                        steps.push(q4_step(p_prep, bytemuck::bytes_of(&pc_prep).to_vec(), nkv as u32, m, true));
                        steps.push(q4_step(p_ip, bytemuck::bytes_of(&pc_ip).to_vec(), 1, 1, false));
                        return Ok(None);
                    }

                    let need_idx_q = !short_qsa && max_pool > top_blk;
                    let need_wht = w_q.wht128 || (!skip_pre_kv && (w_k.wht128 || w_v.wht128));
                    if need_wht {
                        let mut first_bar = next_bar;
                        if need_idx_q {
                            let (piq, pushiq, giq, giqy) = w_idx_q.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_idx_q, qctx)?;
                            steps.push(q4_step(piq, pushiq, giq, giqy, first_bar));
                            first_bar = false;
                        }
                        if !skip_pre_kv {
                            let (pik, pushik, gik, giky) = w_idx_k.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_idx_k, qctx)?;
                            steps.push(q4_step(pik, pushik, gik, giky, first_bar));
                            first_bar = false;
                        }
                        emit_cur_wht(steps, pipes, first_bar)?;
                        let (qx, qq, qs) = cur_for(w_q);
                        let (pq, pushq, gq, gqy) = w_q.pipe_m(gpu, &keep, pipes, m, qx, qq, qs, i_q_gate, qctx)?;
                        steps.push(q4_step(pq, pushq, gq, gqy, true));
                        if !skip_pre_kv {
                            let (kx, kq, ks) = cur_for(w_k);
                            let (vx, vq, vs) = cur_for(w_v);
                            let (pk, pushk, gk, gky) = w_k.pipe_m(gpu, &keep, pipes, m, kx, kq, ks, i_k_in, qctx)?;
                            let (pv, pushv, gv, gvy) = w_v.pipe_m(gpu, &keep, pipes, m, vx, vq, vs, i_v_in, qctx)?;
                            steps.push(q4_step(pk, pushk, gk, gky, false));
                            steps.push(q4_step(pv, pushv, gv, gvy, false));
                        }
                    } else {
                        let (pq, pushq, gq, gqy) = w_q.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_q_gate, qctx)?;
                        if skip_pre_kv {
                            steps.push(q4_step(pq, pushq, gq, gqy, next_bar));
                            if need_idx_q {
                                let (piq, pushiq, giq, giqy) = w_idx_q.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_idx_q, qctx)?;
                                steps.push(q4_step(piq, pushiq, giq, giqy, false));
                            }
                        } else {
                            let (pk, pushk, gk, gky) = w_k.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_k_in, qctx)?;
                            let (pv, pushv, gv, gvy) = w_v.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_v_in, qctx)?;
                            let (pik, pushik, gik, giky) = w_idx_k.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_idx_k, qctx)?;
                            // All QSA input projections read cur/cur_q8 into disjoint outputs -> parallel!
                            steps.push(q4_step(pq, pushq, gq, gqy, next_bar));
                            steps.push(q4_step(pk, pushk, gk, gky, false));
                            steps.push(q4_step(pv, pushv, gv, gvy, false));
                            if need_idx_q {
                                let (piq, pushiq, giq, giqy) = w_idx_q.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_idx_q, qctx)?;
                                steps.push(q4_step(piq, pushiq, giq, giqy, false));
                            }
                            steps.push(q4_step(pik, pushik, gik, giky, false));
                        }
                    }

                    match cuts.as_deref_mut() {
                        Some(c) => c.push(steps.len()),
                        None => qsa_state_steps(
                            steps, pipes, gpu, &shape, m, &state, *qsa_idx, &keep[*i_qk_norms], &keep[*i_idx_norms], need_idx_q, skip_pre_kv, w_out.wht128,
                        )?,
                    }

                    let (po, pusho, go, goy) = w_out.pipe_m(gpu, &keep, pipes, m, i_dummy, i_attn_q8, i_attn_sa, i_attn_out, qctx)?;
                    steps.push(q4_step(po, pusho, go, goy, true));
                }
            }

            // Fused HC Combine (Attn -> res_hc) + FFN HC_NORM_Q -> xn, xn_q8, xn_sa (saves 40 dispatches/step!)
            let b = [res_buf, i_attn_out, i_inject_w, blk.i_hc_ffn_norm, i_xn, i_xn_q8, i_xn_sa].map(|i| &keep[i]);
            let nax_cn = nax_verify(m) && e == 2048 && hc == 4;
            let p_cn = if nax_cn {
                kernels::qwen4::pipe_q4_combine_norm_verify(gpu, &b)?
            } else {
                pipe_q4_op7(gpu, Q4_OP_HC_COMBINE_NORM_Q, m, b[0], b[1], b[2], b[3], b[4], b[5], b[6])?
            };
            let p_cn = push_pipe(pipes, p_cn);
            steps.push(q4_step(
                p_cn,
                q4_op_push(Q4_OP_HC_COMBINE_NORM_Q, e as u32, hc as u32, 0, 0, 0, eps, 0.0),
                hc as u32,
                m,
                true,
            ));

            // HC Pre-Mix (FFN) — norm already computed by fused Q4_OP_HC_COMBINE_NORM_Q above!
            append_hc_mix(steps, pipes, m, res_buf, blk.i_hc_ffn_norm, &blk.w_hc_ffn_down, &blk.w_hc_ffn_up, true, true, true)?;

            let stream_split = is_moe_streaming && il_opt.is_some();
            let stream_m1 = stream_split && m == 1;
            // The M5+ expert tiles pass Q8_0 between them, where `qwen4_moe_mm`'s pass BF16, so a layer takes both or none.
            let nax_moe = nax_verify(m)
                && blk.w_gate_exps.canon == blk.w_up_exps.canon
                && [&blk.w_gate_exps, &blk.w_down_exps]
                    .iter()
                    .all(|w| kernels::qwen4::moe_verify_nax_supported(gpu, canonical_moe_fmt(w.canon), w.rows, w.k));
            // Two tokens fill a quarter of a `qwen4_moe_mm` tile, but only the M5+ tiles need no filling.
            let use_mm_moe = ((4..=8).contains(&m) || nax_moe)
                && e >= 512
                && !stream_split
                && !qctx.exact
                && cfg!(target_os = "macos")
                && !matches!(std::env::var("LUNATIC_QWEN4_MM_MOE").ok().as_deref(), Some("0" | "false"));
            let la_r = il_opt
                .filter(|_| stream_m1)
                .and_then(|il| la_routers[il].as_ref().map(|(w, h)| (w, *h)));

            // Tensor-core verify MoE reads F16 activations; pack `i_cur` alongside the router.
            if use_mm_moe && !nax_moe {
                let p_conv = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_PACK_TAP_F16, m, &keep[i_cur], &keep[i_cur_f16], d, d, d, d)?,
                );
                steps.push(q4_step(
                    p_conv,
                    q4_op_push(Q4_OP_PACK_TAP_F16, e as u32, e as u32, 0, 0, 0, 0.0, 0.0),
                    ((e / 2) as u32).div_ceil(256),
                    m,
                    true,
                ));
            }

            // Router (+ optional 4-layer Deep Lookahead Router in stream_m1 mode)
            let (prt, pushrt, grt, grty) = blk.w_router.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_router, qctx)?;
            steps.push(q4_step(prt, pushrt, grt, grty, true));
            if let Some((w_la, _)) = la_r {
                let (plr, pulr, gxlr, gylr) = w_la.pipe_m(gpu, &keep, pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_la_router, qctx)?;
                steps.push(q4_step(plr, pulr, gxlr, gylr, false));
            }
            let sh_in_wht = blk.w_sh_gate_up.as_ref().map_or(blk.w_sh_gate.wht128 || blk.w_sh_up.wht128, |w| w.wht128);
            let mut fused_shexp = 0u32;
            if !stream_split {
                if sh_in_wht {
                    emit_cur_wht(steps, pipes, false)?; // parallel with w_router!
                }
                let sh_bar = sh_in_wht;
                fused_shexp = if let Some(ref w_gu) = blk.w_sh_gate_up {
                    let (sx, sq, ss) = if w_gu.wht128 { (i_dummy, i_cur_wht_q8, i_cur_wht_sa) } else { (i_cur, i_cur_q8, i_cur_sa) };
                    let (psgu, pushsgu, gsgu, gsguy) = w_gu.pipe_m(gpu, &keep, pipes, m, sx, sq, ss, i_sh_gate, qctx)?;
                    steps.push(q4_step(psgu, pushsgu, gsgu, gsguy, sh_bar));
                    1u32
                } else {
                    let (gx, gq, gs) = if blk.w_sh_gate.wht128 { (i_dummy, i_cur_wht_q8, i_cur_wht_sa) } else { (i_cur, i_cur_q8, i_cur_sa) };
                    let (ux, uq, us) = if blk.w_sh_up.wht128 { (i_dummy, i_cur_wht_q8, i_cur_wht_sa) } else { (i_cur, i_cur_q8, i_cur_sa) };
                    let (psg, pushsg, gsg, gsgy) = blk.w_sh_gate.pipe_m(gpu, &keep, pipes, m, gx, gq, gs, i_sh_gate, qctx)?;
                    let (psu, pushsu, gsu, gsuy) = blk.w_sh_up.pipe_m(gpu, &keep, pipes, m, ux, uq, us, i_sh_up, qctx)?;
                    steps.push(q4_step(psg, pushsg, gsg, gsgy, sh_bar));
                    steps.push(q4_step(psu, pushsu, gsu, gsuy, false));
                    0u32
                };
            }

            // Build routed MoE pipes early so we know exact `geg_x`/`ged_x` for indirect dispatch emission in `Q4_OP_ROUTER_TOP8`!
            let id_buf = if m > 1 { i_dedup } else { i_exp_ids };
            let old_pipes = if !use_mm_moe {
                let peg = blk.w_gate_exps.pipe_m(gpu, &keep, pipes, m, i_cur_q8, i_cur_sa, id_buf, i_exp_rw, i_exp_gate, 0, k_exp as u32, qctx)?;
                let peu = blk.w_up_exps.pipe_m(gpu, &keep, pipes, m, i_cur_q8, i_cur_sa, id_buf, i_exp_rw, i_exp_up, 0, k_exp as u32, qctx)?;
                let ped = blk.w_down_exps.pipe_m(gpu, &keep, pipes, m, i_exp_q8, i_exp_sa, id_buf, i_exp_rw, i_exp_down, 1, k_exp as u32, qctx)?;
                Some((peg, peu, ped))
            } else {
                None
            };
            let (peg, pusheg, geg_x, geg_y) = old_pipes.as_ref().map_or((0, Vec::new(), 0, 0), |(p, _, _)| p.clone());
            let (peu, pusheu, geu_x, geu_y) = old_pipes.as_ref().map_or((0, Vec::new(), 0, 0), |(_, p, _)| p.clone());
            let (ped, pushed, ged_x, ged_y) = old_pipes.as_ref().map_or((0, Vec::new(), 0, 0), |(_, _, p)| p.clone());

            // Router Top-8 Softmax (+ fused static-grid dedup + indirect dispatch grid emission for m > 1!)
            let fuse_dedup = m > 1 && !use_mm_moe;
            let use_moe_ind = allow_moe_indirect
                && !use_mm_moe
                && !stream_split
                && fuse_dedup
                && geg_x == geu_x
                && geg_x > 0
                && geg_x <= 0xFFF
                && ged_x > 0
                && ged_x <= 0xFFF;
            let eff_bias = if is_moe_streaming && il_opt.is_some() { cache_bias } else { 0.0 };
            let mask_off = il_opt.map_or(0u32, |l| (l as u32) * res_words_per_layer);
            let mask_buf = if eff_bias > 0.0 { &keep[i_res_mask] } else { d };
            let ind_buf = if use_moe_ind { &keep[i_moe_indirect] } else { d };
            let router_a2 = if use_moe_ind {
                1u32 | (geg_x << 8) | (ged_x << 20)
            } else {
                u32::from(fuse_dedup)
            };
            // On M5+ one kernel both picks the experts and orders them, below. It takes no bias (streaming only, which
            // `use_mm_moe` excludes) and leaves `i_exp_ids` and `i_dedup` unwritten: only the paths it replaces read them.
            let route_fused = use_mm_moe && eff_bias == 0.0 && nax_verify(m) && n_exp == 256 && k_exp == 8;
            if !route_fused {
                let p_top = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_ROUTER_TOP8, m, &keep[i_router], mask_buf, ind_buf, &keep[i_exp_ids], &keep[i_exp_rw], &keep[i_dedup])?,
                );
                steps.push(q4_step(
                    p_top,
                    q4_op_push(Q4_OP_ROUTER_TOP8, n_exp as u32, k_exp as u32, router_a2, mask_off, 4, cfg.expert_weights_scale, eff_bias),
                    1,
                    if fuse_dedup { 1 } else { m },
                    true,
                ));
            }
            if let Some((_, h_la)) = la_r {
                let p_ltop = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_ROUTER_TOP8, 1, &keep[i_la_router], d, d, &keep[i_la_ids], &keep[i_la_rw], d)?,
                );
                steps.push(q4_step(
                    p_ltop,
                    q4_op_push(Q4_OP_ROUTER_TOP8, n_exp as u32, k_exp as u32, 0, 0, 0, cfg.expert_weights_scale, 0.0),
                    1,
                    h_la as u32,
                    false,
                ));
            }

            if !stream_split {
                let p_sh_sw = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_sh_gate], &keep[i_sh_up], d, &keep[i_sh_q8], &keep[i_sh_sa], d)?,
                );
                steps.push(q4_step(
                    p_sh_sw,
                    q4_op_push(Q4_OP_SWIGLU_Q, n_ff_sh as u32, (n_ff_sh / 32) as u32, fused_shexp, 0, u32::from(blk.w_sh_down.wht128), 0.0, 0.0),
                    ((n_ff_sh / 32) as u32).div_ceil(8),
                    m,
                    route_fused,
                ));
            }

            let split_at = steps.len();
            if stream_split {
                if sh_in_wht {
                    emit_cur_wht(steps, pipes, true)?;
                }
                let f_sh = if let Some(ref w_gu) = blk.w_sh_gate_up {
                    let (sx, sq, ss) = if w_gu.wht128 { (i_dummy, i_cur_wht_q8, i_cur_wht_sa) } else { (i_cur, i_cur_q8, i_cur_sa) };
                    let (psgu, pushsgu, gsgu, gsguy) = w_gu.pipe_m(gpu, &keep, pipes, m, sx, sq, ss, i_sh_gate, qctx)?;
                    steps.push(q4_step(psgu, pushsgu, gsgu, gsguy, true));
                    1u32
                } else {
                    let (gx, gq, gs) = if blk.w_sh_gate.wht128 { (i_dummy, i_cur_wht_q8, i_cur_wht_sa) } else { (i_cur, i_cur_q8, i_cur_sa) };
                    let (ux, uq, us) = if blk.w_sh_up.wht128 { (i_dummy, i_cur_wht_q8, i_cur_wht_sa) } else { (i_cur, i_cur_q8, i_cur_sa) };
                    let (psg, pushsg, gsg, gsgy) = blk.w_sh_gate.pipe_m(gpu, &keep, pipes, m, gx, gq, gs, i_sh_gate, qctx)?;
                    let (psu, pushsu, gsu, gsuy) = blk.w_sh_up.pipe_m(gpu, &keep, pipes, m, ux, uq, us, i_sh_up, qctx)?;
                    steps.push(q4_step(psg, pushsg, gsg, gsgy, true));
                    steps.push(q4_step(psu, pushsu, gsu, gsuy, false));
                    0u32
                };
                let p_sh_sw = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_sh_gate], &keep[i_sh_up], d, &keep[i_sh_q8], &keep[i_sh_sa], d)?,
                );
                steps.push(q4_step(
                    p_sh_sw,
                    q4_op_push(Q4_OP_SWIGLU_Q, n_ff_sh as u32, (n_ff_sh / 32) as u32, f_sh, 0, u32::from(blk.w_sh_down.wht128), 0.0, 0.0),
                    ((n_ff_sh / 32) as u32).div_ceil(8),
                    m,
                    true,
                ));
                let (psd, pushsd, gsd, gsdy) = blk.w_sh_down.pipe_m(gpu, &keep, pipes, m, i_dummy, i_sh_q8, i_sh_sa, i_sh_down, qctx)?;
                steps.push(q4_step(psd, pushsd, gsd, gsdy, true));
            }

            let routed_start = steps.len();
            let mut down_start = routed_start;
            if use_mm_moe {
                // Tensor-core grouped MoE verify (`M = 2/4/8`): sort token-major slots into expert tiles, then
                // `qwen4_moe_mm` gate (F16 out) -> up+SiLU (BF16) -> down*rw (F32 back to token-major slots).
                let total_slots = (m * k_exp as u32).max(1);
                let bn: u32 = std::env::var("LUNATIC_QWEN4_MM_BN").ok().and_then(|v| v.parse().ok()).filter(|b| matches!(b, 8 | 16 | 32 | 64)).unwrap_or(8);
                let bm: u32 = if bn == 8 { 64 } else { 128 };
                // The fused 32- and 64-token tiles read activations gathered into sorted order, which only prefill does.
                let can_fuse_gu = bn < 32
                    && blk.w_gate_exps.canon == blk.w_up_exps.canon
                    && blk.w_gate_exps.canon != Canonical::Nvfp4
                    && !matches!(std::env::var("LUNATIC_NO_FUSED_MOE_GU").ok().as_deref(), Some("1" | "true"));
                let gx_gu = (n_ff as u32).div_ceil(if can_fuse_gu { bm / 2 } else { bm });
                let bm_dn = if bn == 8 && blk.w_down_exps.canon != Canonical::Nvfp4 { bm * 2 } else { bm };
                let gx_gu = if nax_moe { (n_ff as u32).div_ceil(kernels::qwen4::VERIFY_NAX_GATE_UP_ROWS) } else { gx_gu };
                let gx_dn = (e as u32).div_ceil(if nax_moe { kernels::qwen4::VERIFY_NAX_DOWN_ROWS } else { bm_dn });
                let use_mm_ind = allow_moe_indirect && gx_gu <= 0xFFFF && gx_dn <= 0xFFFF;
                let ind_arg = if use_mm_ind { gx_gu | (gx_dn << 16) } else { 0 };
                let ind_target = if use_mm_ind { &keep[i_moe_indirect] } else { d };
                let use_moe_chained = nax_moe
                    && route_fused
                    && use_mm_ind
                    && n_ff % 256 == 0
                    && e % 128 == 0
                    && (e / 128) <= 64
                    && blk.w_gate_exps.canon == blk.w_up_exps.canon
                    && std::env::var("LUNATIC_MOE_CHAINED").ok().as_deref() == Some("1");
                if route_fused {
                    let b = [i_router, i_exp_rw, i_sslots, i_ttab].map(|i| &keep[i]);
                    let (p, a0) = if cuts.is_some() {
                        (
                            kernels::qwen4::pipe_q4_route_verify_rows(gpu, m, b[0], b[1], b[2], b[3], ind_target, &keep[i_rows_used])?,
                            0u32,
                        )
                    } else {
                        (
                            kernels::qwen4::pipe_q4_route_verify_rows(gpu, m, b[0], b[1], b[2], b[3], ind_target, &keep[i_frame])?,
                            7u32,
                        )
                    };
                    let p = push_pipe(pipes, p);
                    let a1 = if use_moe_chained { (e / 128) as u32 } else { 0 };
                    let push = q4_op_push(kernels::qwen4::Q4_OP_ROUTE_VERIFY, a0, a1, 0, 0, ind_arg, cfg.expert_weights_scale, 0.0);
                    steps.push(q4_step(p, push, 1, 1, false)); // parallel with the shared expert's SwiGLU
                } else {
                    let p_msort = push_pipe(
                        pipes,
                        pipe_q4_pf_op(gpu, PF_OP_MOE_SORT_TILES, &keep[i_exp_ids], &keep[i_sslots], &keep[i_dedup], &keep[i_ttab], ind_target, d)?,
                    );
                    // Col-GEMV verify tiles (`qwen4_moe_mm` BN=8) are bit-identical per token only when every
                    // expert tile has at most `MAX_COL = 2` tokens: larger tiles take the SIMD-group matrix path
                    // whose rounding depends on the tile's token count (padding rows move tokens across that
                    // threshold). Split sort tiles to 2 only when opt-in exact-width graphs are active so the
                    // default M=8 verify path keeps full BN=8 tiles.
                    let sort_bn = if exact_width_graphs && bn == 8 && !nax_moe { 2 } else { bn };
                    steps.push(q4_step(
                        p_msort,
                        q4_op_push(PF_OP_MOE_SORT_TILES, total_slots, n_exp as u32, sort_bn, 0, ind_arg, 0.0, 0.0),
                        1,
                        1,
                        true,
                    ));
                }
                let max_tiles = total_slots;
                let ind_gu = use_mm_ind.then_some((i_moe_indirect, 0u64));
                let ind_dn = use_mm_ind.then_some((i_moe_indirect, 16u64));
                if use_moe_chained {
                    let d_tiles = (e / 128) as u32;
                    let p_ch = push_pipe(
                        pipes,
                        kernels::qwen4::pipe_q4_moe_chained_verify_nax(
                            gpu,
                            canonical_moe_fmt(blk.w_gate_exps.canon),
                            canonical_moe_fmt(blk.w_down_exps.canon),
                            m,
                            1,
                            &keep[blk.w_gate_exps.ci],
                            &keep[blk.w_gate_exps.pi],
                            &keep[blk.w_up_exps.ci],
                            &keep[blk.w_up_exps.pi],
                            &keep[blk.w_down_exps.ci],
                            &keep[blk.w_down_exps.pi],
                            &keep[i_cur_q8],
                            &keep[i_cur_sa],
                            &keep[i_sslots],
                            &keep[i_ttab],
                            &keep[i_exp_rw],
                            &keep[i_exp_q8],
                            &keep[i_exp_sa],
                            &keep[i_exp_down],
                            &keep[i_moe_indirect],
                        )?,
                    );
                    let pc_ch = kernels::qwen4::PcQ4MoeChained {
                        n_ff: n_ff as u32,
                        e: e as u32,
                        k_exp: k_exp as u32,
                        polls: 256,
                    };
                    let ind_ch = Some((i_moe_indirect, 32u64));
                    steps.push(q4_step_indirect(p_ch, bytemuck::bytes_of(&pc_ch).to_vec(), (gx_gu + d_tiles) * max_tiles, 1, true, ind_ch));
                    let (psd, pushsd, gsd, gsdy) = blk.w_sh_down.pipe_m(gpu, &keep, pipes, m, i_dummy, i_sh_q8, i_sh_sa, i_sh_down, qctx)?;
                    steps.push(q4_step(psd, pushsd, gsd, gsdy, false));
                } else {
                    if can_fuse_gu || nax_moe {
                        let p_gumm = if nax_moe {
                            kernels::qwen4::pipe_q4_moe_verify_nax(
                                gpu, true, canonical_moe_fmt(blk.w_gate_exps.canon), m, 2,
                                &keep[blk.w_gate_exps.ci], &keep[blk.w_gate_exps.pi], &keep[i_cur_q8], &keep[i_cur_sa],
                                &keep[i_sslots], &keep[i_ttab], &keep[blk.w_up_exps.ci], &keep[blk.w_up_exps.pi],
                                &keep[i_exp_q8], &keep[i_exp_sa],
                            )?
                        } else {
                            kernels::qwen4::pipe_q4_moe_gate_up_strided(
                                gpu, canonical_moe_fmt(blk.w_gate_exps.canon), bn, 0, 0, false,
                                &keep[blk.w_gate_exps.ci], &keep[blk.w_gate_exps.pi],
                                &keep[blk.w_up_exps.ci], &keep[blk.w_up_exps.pi],
                                &keep[i_cur_f16], &keep[i_sslots], &keep[i_ttab],
                                &keep[i_exp_up], &keep[i_tab],
                            )?
                        };
                        let p_gumm = push_pipe(pipes, p_gumm);
                        let pc_gu = PcQ4MoeMm { m: n_ff as u32, k: e as u32, k_exp: k_exp as u32 };
                        steps.push(q4_step_indirect(p_gumm, bytemuck::bytes_of(&pc_gu).to_vec(), gx_gu, max_tiles, true, ind_gu));
                        let (psd, pushsd, gsd, gsdy) = blk.w_sh_down.pipe_m(gpu, &keep, pipes, m, i_dummy, i_sh_q8, i_sh_sa, i_sh_down, qctx)?;
                        steps.push(q4_step(psd, pushsd, gsd, gsdy, false));
                    } else {
                        let p_gmm = push_pipe(
                            pipes,
                            pipe_q4_moe_mm_ws(
                                gpu, 0, canonical_moe_fmt(blk.w_gate_exps.canon), bn, true,
                                &keep[blk.w_gate_exps.ci], &keep[blk.w_gate_exps.pi],
                                &keep[i_cur_f16], &keep[i_sslots], &keep[i_ttab],
                                d, &keep[i_exp_gate], if blk.w_gate_exps.canon == Canonical::Nvfp4 { &keep[blk.w_gate_exps.ws.unwrap_or(i_ones_ws)] } else { &keep[i_tab] },
                            )?,
                        );
                        let pc_g = PcQ4MoeMm { m: n_ff as u32, k: e as u32, k_exp: k_exp as u32 };
                        steps.push(q4_step_indirect(p_gmm, bytemuck::bytes_of(&pc_g).to_vec(), gx_gu, max_tiles, true, ind_gu));
                        // Shared-expert down overlaps the routed up/down matrix tiles.
                        let (psd, pushsd, gsd, gsdy) = blk.w_sh_down.pipe_m(gpu, &keep, pipes, m, i_dummy, i_sh_q8, i_sh_sa, i_sh_down, qctx)?;
                        steps.push(q4_step(psd, pushsd, gsd, gsdy, false));
                        let p_umm = push_pipe(
                            pipes,
                            pipe_q4_moe_mm_ws(
                                gpu, 1, canonical_moe_fmt(blk.w_up_exps.canon), bn, true,
                                &keep[blk.w_up_exps.ci], &keep[blk.w_up_exps.pi],
                                &keep[i_cur_f16], &keep[i_sslots], &keep[i_ttab],
                                &keep[i_exp_gate], &keep[i_exp_up], if blk.w_up_exps.canon == Canonical::Nvfp4 { &keep[blk.w_up_exps.ws.unwrap_or(i_ones_ws)] } else { &keep[i_tab] },
                            )?,
                        );
                        let pc_u = PcQ4MoeMm { m: n_ff as u32, k: e as u32, k_exp: k_exp as u32 };
                        steps.push(q4_step_indirect(p_umm, bytemuck::bytes_of(&pc_u).to_vec(), gx_gu, max_tiles, true, ind_gu));
                    }
                    down_start = steps.len();
                    let p_dmm = if nax_moe {
                        let dn_splits = match std::env::var("LUNATIC_MOE_DN_SPLITS").ok().as_deref() {
                            Some("1") => 1,
                            _ => 2,
                        };
                        kernels::qwen4::pipe_q4_moe_verify_nax(
                            gpu, false, canonical_moe_fmt(blk.w_down_exps.canon), m, dn_splits,
                            &keep[blk.w_down_exps.ci], &keep[blk.w_down_exps.pi], &keep[i_exp_q8], &keep[i_exp_sa],
                            &keep[i_sslots], &keep[i_ttab], &keep[i_exp_rw], d,
                            &keep[i_exp_down], d,
                        )?
                    } else {
                        pipe_q4_moe_mm_ws(
                            gpu, 3, canonical_moe_fmt(blk.w_down_exps.canon), bn, false,
                            &keep[blk.w_down_exps.ci], &keep[blk.w_down_exps.pi],
                            &keep[i_exp_up], &keep[i_sslots], &keep[i_ttab],
                            &keep[i_exp_rw], &keep[i_exp_down], if blk.w_down_exps.canon == Canonical::Nvfp4 { &keep[blk.w_down_exps.ws.unwrap_or(i_ones_ws)] } else { &keep[i_tab] },
                        )?
                    };
                    let p_dmm = push_pipe(pipes, p_dmm);
                    let pc_d = PcQ4MoeMm { m: e as u32, k: n_ff as u32, k_exp: k_exp as u32 };
                    steps.push(q4_step_indirect(p_dmm, bytemuck::bytes_of(&pc_d).to_vec(), gx_dn, max_tiles, true, ind_dn));
                }
                let combine_start = steps.len();
                let _ = (combine_start, routed_start, down_start);
            } else {
                let ind_gu = use_moe_ind.then_some((i_moe_indirect, 0u64));
                let ind_dn = use_moe_ind.then_some((i_moe_indirect, 16u64));
                steps.push(q4_step_indirect(peg, pusheg, geg_x, geg_y, !stream_split, ind_gu));
                steps.push(q4_step_indirect(peu, pusheu, geu_x, geu_y, false, ind_gu)); // parallel with gate_exps
                if !stream_split {
                    let (psd, pushsd, gsd, gsdy) = blk.w_sh_down.pipe_m(gpu, &keep, pipes, m, i_dummy, i_sh_q8, i_sh_sa, i_sh_down, qctx)?;
                    steps.push(q4_step(psd, pushsd, gsd, gsdy, false)); // parallel with gate_exps/up_exps!
                }

                let p_esw = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_SWIGLU_Q, m, &keep[i_exp_gate], &keep[i_exp_up], d, &keep[i_exp_q8], &keep[i_exp_sa], d)?,
                );
                steps.push(q4_step(
                    p_esw,
                    q4_op_push(Q4_OP_SWIGLU_Q, n_ff as u32, (n_ff / 32) as u32, 0, 0, 0, 0.0, 0.0),
                    ((n_ff / 32) as u32).div_ceil(8),
                    m * k_exp as u32,
                    true,
                ));

                down_start = steps.len();
                steps.push(q4_step_indirect(ped, pushed, ged_x, ged_y, true, ind_dn));
            }
            let combine_start = steps.len();

            if let Some(i_next_norm) = next_hc_norm {
                let b = [
                    i_exp_down, i_sh_down, i_cur, blk.i_shexp_gate_w, i_inject_w, res_buf, i_next_norm, i_xn, i_xn_q8, i_xn_sa,
                ]
                .map(|i| &keep[i]);
                let nax = nax_verify(m) && e == 2048 && hc == 4;
                let p_mcn = if nax {
                    kernels::qwen4::pipe_q4_combine_norm_verify(gpu, &b)?
                } else {
                    pipe_q4_op10(gpu, Q4_OP_MOE_COMBINE_NORM_Q, m, b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7], b[8], b[9])?
                };
                let p_mcn = push_pipe(pipes, p_mcn);
                steps.push(q4_step(
                    p_mcn,
                    q4_op_push(Q4_OP_MOE_COMBINE_NORM_Q, e as u32, k_exp as u32, hc as u32, 0, 0, eps, 0.0),
                    hc as u32,
                    m,
                    true,
                ));
            } else {
                let p_msc = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_MOE_SHEXP_COMBINE, m, &keep[i_exp_down], &keep[i_sh_down], &keep[i_cur], &keep[blk.i_shexp_gate_w], &keep[i_inject_w], &keep[res_buf])?,
                );
                steps.push(q4_step(p_msc, q4_op_push(Q4_OP_MOE_SHEXP_COMBINE, e as u32, k_exp as u32, hc as u32, 0, 0, 0.0, 0.0), 1, m, true));
            }
            Ok(Some(Q4MoeSplit { split_at, routed_start, down_start, combine_start }))
        };

        // Helper to emit bit-plane split Q8_0 LM head dispatches (`most_override`: `None` => dynamic `i_lm_cfg`,
        // `Some(0)` => full exact `w0 + w1`, `Some(k)` => static ranked top-`k`).
        let append_split_lm = |steps: &mut Vec<Q4Step>,
                               pipes: &mut Vec<Pipe>,
                               m: u32,
                               dst_argmax: Option<usize>,
                               write_logits: bool,
                               most_override: Option<u32>,
                               first_bar: bool|
         -> Result<()> {
            let (i_w0, i_w1, i_norms, i_ranked, i_sum_a, i_tile_am, i_cfg, i_tiles) =
                split_lm.expect("append_split_lm requires split_lm");
            let nb = (e / 32) as u32;
            let nt = kernels::qwen4_lm_head::n_tiles(vocab as u32);
            let splits = 4u32;
            let dynamic_cfg = most_override.is_none();
            let static_most = most_override.unwrap_or(0);
            let need_prep = dynamic_cfg || static_most > 0;
            if need_prep {
                let p_prep = push_pipe(
                    pipes,
                    kernels::qwen4_lm_head::pipe_rank_rows_compact(
                        gpu,
                        &keep[i_cur_q8],
                        &keep[i_cur_sa],
                        &keep[i_ranked],
                        &keep[i_sum_a],
                        &keep[i_cfg],
                        &keep[i_tiles],
                    )?,
                );
                let pc_prep = kernels::qwen4_lm_head::PcLmPrep { m, n_blocks: nb, pad0: 0, pad1: 0 };
                steps.push(q4_step(p_prep, bytemuck::bytes_of(&pc_prep).to_vec(), m, 1, first_bar));
            }
            let p_lm = push_pipe(
                pipes,
                kernels::qwen4_lm_head::pipe_lm_head_split_nax_compact(
                    gpu,
                    m,
                    splits,
                    write_logits,
                    dynamic_cfg,
                    &keep[i_w0],
                    &keep[i_w1],
                    &keep[w_output.ci],
                    &keep[w_output.pi],
                    &keep[i_norms],
                    &keep[i_cur_q8],
                    &keep[i_cur_sa],
                    &keep[i_sum_a],
                    &keep[i_ranked],
                    &keep[i_logits],
                    &keep[i_tile_am],
                    &keep[i_cfg],
                    &keep[i_tiles],
                )?,
            );
            let pc_lm = kernels::qwen4_lm_head::PcLmSplit {
                n_rows: vocab as u32,
                n_blocks: nb,
                most: static_most,
                flags: 0,
            };
            steps.push(q4_step(p_lm, bytemuck::bytes_of(&pc_lm).to_vec(), nt, 1, need_prep || first_bar));
            if let Some(am_idx) = dst_argmax {
                let d = &keep[i_dummy];
                let p_am2 = push_pipe(
                    pipes,
                    pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_tile_am], d, d, &keep[i_tile_am], &keep[am_idx], d)?,
                );
                steps.push(q4_step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, nt, m * nt, 0, 0, 0, 0.0, 0.0), 1, m, true));
            }
            Ok(())
        };

        // Screen small greedy batches; sampled verification needs every score anyway (`full_logits`).
        let append_lm_argmax = |steps: &mut Vec<Q4Step>, pipes: &mut Vec<Pipe>, m: u32, dst_argmax: usize, full_logits: bool| -> Result<()> {
            if split_lm.is_some() {
                // `m == 1` always uses dynamic `i_lm_cfg` + `write_logits = true` (0.99 MB writes = ~4 us)
                // so greedy (`most=1`), sampled (`most=top_k`), and `step_logits` (`most=0`) all run in ONE pass!
                // For `m >= 2`: `!full_logits` uses static greedy (`most=1`, zero logit writes);
                // `full_logits` uses dynamic `i_lm_cfg` (`0` => full exact, `1..=64` => top-K ranked).
                let use_dyn = full_logits || m == 1;
                let most_override = if use_dyn { None } else { Some(1u32) };
                append_split_lm(steps, pipes, m, Some(dst_argmax), use_dyn, most_override, true)?;
                return Ok(());
            }
            if let Some(lo2_u32) = q6kp_lo2_u32 {
                let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
                let pcb = bytemuck::bytes_of(&pc).to_vec();
                let (c, p, q8, sa, xm, up, met, am) = (
                    &keep[w_output.ci], &keep[w_output.pi], &keep[i_cur_q8], &keep[i_cur_sa],
                    &keep[i_q6kp_xm], &keep[i_q6kp_up], &keep[i_q6kp_met], &keep[dst_argmax],
                );
                if m >= 4 || full_logits {
                    let lg = &keep[i_logits];
                    let pxm = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, m, c, p, q8, sa, xm, up, met, lg)?);
                    let pfl = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_FULL_LOGITS, m, c, p, q8, sa, xm, up, met, lg)?);
                    steps.push(q4_step(pxm, pcb.clone(), m, 1, true));
                    steps.push(q4_step(pfl, pcb, (vocab as u32).div_ceil(4), 1, true));
                    let d = &keep[i_dummy];
                    let p_am1 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, lg, &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?);
                    let p_am2 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], am, d)?);
                    steps.push(q4_step(p_am1, ink_op_push(OP_SOFTCAP_ARGMAX, vocab as u32, 0, vocab as u32, 0, 0, 0.0, 0.0), 64, m, true));
                    steps.push(q4_step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), 1, m, true));
                } else {
                    let pxm  = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, m, c, p, q8, sa, xm, up, met, am)?);
                    let pscr = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_SCREEN, m, c, p, q8, sa, xm, up, met, am)?);
                    let psed = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_SEED, m, c, p, q8, sa, xm, up, met, am)?);
                    let pres = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_RESCORE, m, c, p, q8, sa, xm, up, met, am)?);
                    let pfin = push_pipe(pipes, pipe_q6kp_op(gpu, Q6KP_OP_FINALIZE, m, c, p, q8, sa, xm, up, met, am)?);
                    steps.push(q4_step(pxm,  pcb.clone(), m,   1, true));
                    steps.push(q4_step(pscr, pcb.clone(), 128, 1, true));
                    steps.push(q4_step(psed, pcb.clone(), m,   1, true));
                    steps.push(q4_step(pres, pcb.clone(), 64,  m, true));
                    steps.push(q4_step(pfin, pcb,         m,   1, true));
                }
            } else if cfg!(target_os = "macos")
                && !full_logits
                && w_output.canon == Canonical::Q8
                && (m == 8 || (nax_verify(m) && m > 8))
                && !qctx.exact
                && vocab >= 1024
                && e >= 1024
                && (m as usize) * vocab.div_ceil(if nax_verify(m) { 32 } else { 64 }) * 2 <= row_cap * vocab
            {
                let nax = nax_verify(m);
                let n_tgs = (vocab as u32).div_ceil(if nax { 32 } else { 64 });
                let (c, p, q8, sa, out) = (&keep[w_output.ci], &keep[w_output.pi], &keep[i_cur_q8], &keep[i_cur_sa], &keep[i_logits]);
                let plm = if nax {
                    kernels::qwen4::pipe_dense_verify_nax(gpu, Canonical::Q8, m, 32, 8, c, p, q8, sa, out)?
                } else {
                    pipe_q8_m_mma(gpu, m, c, p, q8, sa, out)?
                };
                let plm = push_pipe(pipes, plm);
                let pc_lm = PcQ8 { n_rows: vocab as u32, n_blocks: (e / 32) as u32, mode: 2 };
                steps.push(q4_step(plm, bytemuck::bytes_of(&pc_lm).to_vec(), n_tgs, 1, true));
                let d = &keep[i_dummy];
                let p_am2 = push_pipe(
                    pipes,
                    pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_logits], d, d, &keep[i_logits], &keep[dst_argmax], d)?,
                );
                steps.push(q4_step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, n_tgs, m * n_tgs, 0, 0, 0, 0.0, 0.0), 1, m, true));
            } else if cfg!(target_os = "macos")
                && !full_logits
                && !matches!(w_output.canon, Canonical::Q8 | Canonical::F32 | Canonical::Nvfp4)
                && (4..=8).contains(&m)
                && !qctx.exact
                && vocab >= 2048
                && e >= 256
                && e % (w_output.canon.block_elems() as usize).max(64) == 0
                && (m as usize) * vocab.div_ceil(if gpu.has_nax() { 64 } else { 32 }) * 2 <= m_cap * vocab
            {
                let bm_lm = if gpu.has_nax() { 64u32 } else { 32u32 };
                let n_tgs = (vocab as u32).div_ceil(bm_lm);
                let plm = push_pipe(
                    pipes,
                    kernels::qwen4::pipe_q4_mm_q8(
                        gpu,
                        canonical_mm_fmt(w_output.canon),
                        3,
                        bm_lm,
                        8,
                        &keep[w_output.ci],
                        &keep[w_output.pi],
                        &keep[i_cur_q8],
                        &keep[i_logits],
                        &keep[qctx.i_tab],
                        &keep[i_cur_sa],
                    )?,
                );
                let pc_lm = PcQ4Mm { m: vocab as u32, n: m, k: e as u32, split_k: 1, hc: 1 };
                steps.push(q4_step(plm, bytemuck::bytes_of(&pc_lm).to_vec(), n_tgs, 1, true));
                let d = &keep[i_dummy];
                let p_am2 = push_pipe(
                    pipes,
                    pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_logits], d, d, &keep[i_logits], &keep[dst_argmax], d)?,
                );
                steps.push(q4_step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, n_tgs, m * n_tgs, 0, 0, 0, 0.0, 0.0), 1, m, true));
            } else {
                let (plm, pushlm, glm, glmy) = w_output.pipe_m(gpu, &keep, pipes, m, i_cur, i_cur_q8, i_cur_sa, i_logits, qctx)?;
                steps.push(q4_step(plm, pushlm, glm, glmy, true));
                let d = &keep[i_dummy];
                let p_am1 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_logits], &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?);
                let p_am2 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], &keep[dst_argmax], d)?);
                steps.push(q4_step(p_am1, ink_op_push(OP_SOFTCAP_ARGMAX, vocab as u32, 0, vocab as u32, 0, 0, 0.0, 0.0), 64, m, true));
                steps.push(q4_step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), 1, m, true));
            }
            Ok(())
        };

        let build_out_head = |m: u32, first_bar: bool, pipes: &mut Vec<Pipe>| -> Result<Vec<Q4Step>> {
            let mut oh_steps = Vec::new();
            append_hc_mix(&mut oh_steps, pipes, m, i_res_hc, i_out_hc_norm, &w_out_hc_down, &w_out_hc_up, false, false, first_bar)?;
            if split_lm.is_some() {
                // `cmd_out_head` / `cmd_out_head_m8` are greedy-argmax-only; pin static `most = 1` with zero logit writes
                // so stale `i_lm_cfg` from prior `step_logits` / sampled passes never forces full Pass-2 reads here.
                append_split_lm(&mut oh_steps, pipes, m, Some(i_argmax), false, Some(1u32), true)?;
            } else {
                append_lm_argmax(&mut oh_steps, pipes, m, i_argmax, false)?;
            }
            Ok(oh_steps)
        };

        let record_steps = |steps: &[Q4Step], pipes: &[Pipe]| -> Result<RecordedCmd> {
            let items: Vec<Item> = steps
                .iter()
                .map(|Q4Step(pi, push, gx, gy, bar, ind)| {
                    if let Some((ibuf, ioff)) = ind {
                        Item::DispatchIndirect(&pipes[*pi], push, &keep[*ibuf], *ioff, *bar)
                    } else {
                        Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar)
                    }
                })
                .collect();
            gpu.record_items(&items)
        };

        let record_bridges = |steps: &[Q4Step], splits: &[Q4MoeSplit], pipes: &[Pipe]| -> Result<Vec<RecordedCmd>> {
            let mut cmds = Vec::with_capacity(splits.len() + 1);
            let mut prev = 0usize;
            for sp in splits {
                cmds.push(record_steps(&steps[prev..sp.split_at], pipes)?);
                prev = sp.split_at;
            }
            cmds.push(record_steps(&steps[prev..], pipes)?);
            Ok(cmds)
        };

        let dump = dbg_layers.is_some();
        let mut cmd_verify_logits = std::collections::HashMap::new();
        let mut stream_bridges: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut stream_shexp_only: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut stream_hit_shexp: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut stream_miss_gate_up: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut stream_miss_down_and_next: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut stream_miss_and_next: std::collections::HashMap<usize, Vec<RecordedCmd>> =
            std::collections::HashMap::new();
        let mut insert_split_cmds = |m_key: usize, steps: &[Q4Step], splits: &[Q4MoeSplit], pipes: &[Pipe]| -> Result<()> {
            stream_bridges.insert(m_key, record_bridges(steps, splits, pipes)?);
            let mut sh_vec = Vec::with_capacity(splits.len());
            let mut hit_vec = Vec::with_capacity(splits.len());
            let mut gu_vec = Vec::with_capacity(splits.len());
            let mut dn_next_vec = Vec::with_capacity(splits.len());
            let mut miss_vec = Vec::with_capacity(splits.len());
            for (idx, sp) in splits.iter().enumerate() {
                let next_sp = splits.get(idx + 1).map_or(steps.len(), |n| n.split_at);
                sh_vec.push(record_steps(&steps[sp.split_at..sp.routed_start], pipes)?);
                hit_vec.push(record_steps(&steps[sp.split_at..sp.combine_start], pipes)?);
                gu_vec.push(record_steps(&steps[sp.routed_start..sp.down_start], pipes)?);
                dn_next_vec.push(record_steps(&steps[sp.down_start..next_sp], pipes)?);
                miss_vec.push(record_steps(&steps[sp.routed_start..next_sp], pipes)?);
            }
            stream_shexp_only.insert(m_key, sh_vec);
            stream_hit_shexp.insert(m_key, hit_vec);
            stream_miss_gate_up.insert(m_key, gu_vec);
            stream_miss_down_and_next.insert(m_key, dn_next_vec);
            stream_miss_and_next.insert(m_key, miss_vec);
            Ok(())
        };
        let can_l0_split = !dump
            && !is_moe_streaming
            && blocks.len() > 1
            && blocks[0].ple.is_none();
        let mut cmd_verify_l0_split: Vec<Option<(RecordedCmd, RecordedCmd)>> =
            (0..=m_cap.max(8)).map(|_| None).collect();
        let mut cmd_verify_l0_split_short: Vec<Option<(RecordedCmd, RecordedCmd)>> =
            (0..=m_cap.max(8)).map(|_| None).collect();

        let mut build_trunk_mode = |m: u32, short_qsa: bool, record_stream: bool, pipes: &mut Vec<Pipe>| -> Result<Vec<Q4Step>> {
            let mut steps = Vec::new();
            let mut splits = Vec::with_capacity(blocks.len());
            let mut prev_fused_norm = false;
            let mut l0_end = 0usize;
            for (il, blk) in blocks.iter().enumerate() {
                let next_norm = if allow_hc_fuse && !dump {
                    if let Some(nb) = blocks.get(il + 1) {
                        if nb.ple.is_none() { Some(nb.i_hc_attn_norm) } else { None }
                    } else {
                        Some(i_out_hc_norm)
                    }
                } else {
                    None
                };
                if let Some(sp) = append_block(&mut steps, pipes, m, Some(il), blk, i_res_hc, i_frame, false, false, short_qsa, prev_fused_norm, next_norm, il > 0, None)? {
                    splits.push(sp);
                }
                if il == 0 {
                    l0_end = steps.len();
                }
                prev_fused_norm = next_norm.is_some();
            }
            append_hc_mix(&mut steps, pipes, m, i_res_hc, i_out_hc_norm, &w_out_hc_down, &w_out_hc_up, false, prev_fused_norm, true)?;
            let split_l0 = can_l0_split && m >= 2 && l0_end > 0;
            let logits_graph = !dump
                && if q6kp_lo2_u32.is_some() {
                    record_stream && m == 2
                } else {
                    cfg!(target_os = "macos") && !is_moe_streaming && m >= 2
                };
            if logits_graph {
                // Record both endings against the same trunk, including its final HC mix.
                let head = steps.len();
                append_lm_argmax(&mut steps, pipes, m, i_argmax, true)?;
                if is_moe_streaming {
                    insert_split_cmds(200, &steps, &splits, pipes)?;
                }
                let split = if cfg!(target_os = "macos") && split_l0 {
                    Some((record_steps(&steps[..l0_end], pipes)?, record_steps(&steps[l0_end..], pipes)?))
                } else {
                    None
                };
                let whole = record_steps(if is_moe_streaming { &steps[..1] } else { &steps }, pipes)?;
                cmd_verify_logits.insert((m as usize, short_qsa), LogitsGraph { whole, split });
                steps.truncate(head);
            }
            append_lm_argmax(&mut steps, pipes, m, i_argmax, false)?;
            if record_stream && is_moe_streaming {
                insert_split_cmds(m as usize, &steps, &splits, pipes)?;
            }
            if can_l0_split && m >= 2 && (m as usize) < cmd_verify_l0_split.len() && l0_end > 0 && l0_end < steps.len() {
                let pair = (
                    record_steps(&steps[..l0_end], pipes)?,
                    record_steps(&steps[l0_end..], pipes)?,
                );
                if short_qsa {
                    cmd_verify_l0_split_short[m as usize] = Some(pair);
                } else {
                    cmd_verify_l0_split[m as usize] = Some(pair);
                }
            }
            Ok(steps)
        };

        let steps_m1 = build_trunk_mode(1, false, true, &mut pipes)?;
        let steps_batch = if m_cap > 1 { Some(build_trunk_mode(m_cap as u32, false, true, &mut pipes)?) } else { None };
        let want_short_qsa = !dump && !is_moe_streaming && max_pool > top_blk;

        // Debug: the same trunk, with the residual copied out after every block (M=1 at 0, M=2 after it).
        let record_dump = |m: u32, pipes: &mut Vec<Pipe>| -> Result<RecordedCmd> {
            let i_dbg = dbg_layers.context("layer dump not allocated")?;
            let row = (hc_dim * 4) as u64;
            let slot_start: u64 = match m {
                1 => 0,
                2 => 1,
                5 => 3,
                6 => 8,
                7 => 14,
                8 => 21,
                other => bail!("no debug layer-dump slot allocation for m={other}"),
            };
            let base = slot_start * n_layer as u64 * row;
            let mut steps = Vec::new();
            let mut ends = Vec::new();
            for (il, blk) in blocks.iter().enumerate() {
                append_block(&mut steps, pipes, m, Some(il), blk, i_res_hc, i_frame, false, false, false, false, None, il > 0, None)?;
                ends.push(steps.len());
            }
            steps.extend(build_out_head(m, true, pipes)?);
            let mut items = Vec::with_capacity(steps.len() + ends.len());
            let mut e = 0;
            for (k, Q4Step(pi, push, gx, gy, bar, ind)) in steps.iter().enumerate() {
                if let Some((ibuf, ioff)) = ind {
                    items.push(Item::DispatchIndirect(&pipes[*pi], push, &keep[*ibuf], *ioff, *bar));
                } else {
                    items.push(Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar));
                }
                if e < ends.len() && ends[e] == k + 1 {
                    items.push(Item::Copy(&keep[i_res_hc], 0, &keep[i_dbg], base + e as u64 * m as u64 * row, m as u64 * row));
                    e += 1;
                }
            }
            gpu.record_items(&items)
        };
        let cmd_m1 = if dump {
            record_dump(1, &mut pipes)?
        } else if is_moe_streaming {
            record_steps(&steps_m1[..1], &pipes)?
        } else {
            record_steps(&steps_m1, &pipes)?
        };
        let cmd_m1_short = if want_short_qsa {
            Some(record_steps(&build_trunk_mode(1, true, false, &mut pipes)?, &mut pipes)?)
        } else {
            None
        };
        let cmd_batch = if let Some(ref sb) = steps_batch {
            Some(if dump && matches!(m_cap, 2 | 5..=8) {
                record_dump(m_cap as u32, &mut pipes)?
            } else {
                record_steps(sb, &pipes)?
            })
        } else {
            None
        };
        let cmd_batch_short = if want_short_qsa && m_cap > 1 {
            Some(record_steps(&build_trunk_mode(m_cap as u32, true, false, &mut pipes)?, &mut pipes)?)
        } else {
            None
        };
        let cmd_m2 = if m_cap > 2 {
            Some(if dump { record_dump(2, &mut pipes)? } else { record_steps(&build_trunk_mode(2, false, true, &mut pipes)?, &pipes)? })
        } else {
            None
        };
        let cmd_m2_short = if want_short_qsa && m_cap > 2 {
            Some(record_steps(&build_trunk_mode(2, true, false, &mut pipes)?, &mut pipes)?)
        } else {
            None
        };
        let cmd_m4 = if m_cap > 4 {
            let s4 = build_trunk_mode(4, false, true, &mut pipes)?;
            Some(record_steps(&s4, &pipes)?)
        } else {
            None
        };
        let cmd_m4_short = if want_short_qsa && m_cap > 4 {
            Some(record_steps(&build_trunk_mode(4, true, false, &mut pipes)?, &mut pipes)?)
        } else {
            None
        };
        let cmd_m8 = if m_cap >= 8 && m_cap != 8 {
            let s8 = build_trunk_mode(8, false, true, &mut pipes)?;
            Some(record_steps(&s8, &pipes)?)
        } else {
            None
        };
        let cmd_m8_short = if want_short_qsa && m_cap >= 8 && m_cap != 8 {
            Some(record_steps(&build_trunk_mode(8, true, false, &mut pipes)?, &mut pipes)?)
        } else {
            None
        };
        let mut cmd_verify_exact: Vec<Option<RecordedCmd>> = (0..=m_cap.max(8)).map(|_| None).collect();
        let mut cmd_verify_exact_short: Vec<Option<RecordedCmd>> = (0..=m_cap.max(8)).map(|_| None).collect();
        if exact_width_graphs {
            for m in 5..=7usize {
                exact_width_build.set(true);
                let full = if dump {
                    record_dump(m as u32, &mut pipes)
                } else {
                    build_trunk_mode(m as u32, false, true, &mut pipes)
                        .and_then(|s| record_steps(&s, &pipes))
                };
                exact_width_build.set(false);
                cmd_verify_exact[m] = Some(full?);
                if want_short_qsa {
                    exact_width_build.set(true);
                    let short = build_trunk_mode(m as u32, true, false, &mut pipes)
                        .and_then(|s| record_steps(&s, &pipes));
                    exact_width_build.set(false);
                    cmd_verify_exact_short[m] = Some(short?);
                }
            }
        }

        // Standalone M=1 output head (`output_hc_mix + lm_head + exact argmax`)
        let cmd_out_head = {
            let oh = build_out_head(1, false, &mut pipes)?;
            record_steps(&oh, &pipes)?
        };
        let cmd_out_head_m8 = if m_cap >= 8 && !qctx.exact {
            let oh8 = build_out_head(8, false, &mut pipes)?;
            Some(record_steps(&oh8, &pipes)?)
        } else {
            None
        };
        // Standalone M=1 full-logits output head (`output_hc_mix + full lm_head`, NO argmax!)
        let cmd_out_logits_m1 = {
            let mut oh_steps = Vec::new();
            append_hc_mix(&mut oh_steps, &mut pipes, 1, i_res_hc, i_out_hc_norm, &w_out_hc_down, &w_out_hc_up, false, false, false)?;
            if split_lm.is_some() {
                append_split_lm(&mut oh_steps, &mut pipes, 1, None, true, Some(0), true)?;
            } else if let Some(lo2_u32) = q6kp_lo2_u32 {
                let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
                let pcb = bytemuck::bytes_of(&pc).to_vec();
                let (c, p, q8, sa, xm, up, met, lg) = (
                    &keep[w_output.ci], &keep[w_output.pi], &keep[i_cur_q8], &keep[i_cur_sa],
                    &keep[i_q6kp_xm], &keep[i_q6kp_up], &keep[i_q6kp_met], &keep[i_logits],
                );
                let pxm = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, 1, c, p, q8, sa, xm, up, met, lg)?);
                let pfl = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_FULL_LOGITS, 1, c, p, q8, sa, xm, up, met, lg)?);
                oh_steps.push(q4_step(pxm, pcb.clone(), 1, 1, true));
                oh_steps.push(q4_step(pfl, pcb, (vocab as u32).div_ceil(4), 1, true));
            } else {
                let (plm, pushlm, glm, glmy) = w_output.pipe_m(gpu, &keep, &mut pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_logits, qctx)?;
                oh_steps.push(q4_step(plm, pushlm, glm, glmy, true));
            }
            record_steps(&oh_steps, &pipes)?
        };
        // Standalone M=1 dynamic-ranked output head (`output_hc_mix + dynamic split lm_head + argmax`)
        // for sampled prefill tails when `top_k` fits ranked top-K (`1..=LM_HEAD_RANKED_MAX_K`).
        let cmd_out_ranked_m1 = if split_lm.is_some() {
            let mut oh_steps = Vec::new();
            append_hc_mix(&mut oh_steps, &mut pipes, 1, i_res_hc, i_out_hc_norm, &w_out_hc_down, &w_out_hc_up, false, false, false)?;
            append_split_lm(&mut oh_steps, &mut pipes, 1, Some(i_argmax), true, None, true)?;
            Some(record_steps(&oh_steps, &pipes)?)
        } else {
            None
        };
        // Q6KP scalar steps, split ranked Q8_0 LM head, M=2 dumps and Metal Q8 argmax-only batches need a separate full projection.
        let mut cmd_lm_full_batch: Vec<Option<RecordedCmd>> = (0..=m_cap.max(8)).map(|_| None).collect();
        let cmd_lm_full_m1 = if split_lm.is_some() {
            let mut full_m1 = Vec::new();
            append_split_lm(&mut full_m1, &mut pipes, 1, None, true, Some(0), false)?;
            for &fm in &[2usize, 4, 8, 16] {
                if fm <= m_cap && (fm == m_cap || fm == 2 || fm == 4 || fm == 8) {
                    let mut fl_steps = Vec::new();
                    append_split_lm(&mut fl_steps, &mut pipes, fm as u32, None, true, Some(0), false)?;
                    cmd_lm_full_batch[fm] = Some(record_steps(&fl_steps, &pipes)?);
                }
            }
            Some(record_steps(&full_m1, &pipes)?)
        } else if let Some(lo2_u32) = q6kp_lo2_u32 {
            let pc = PcQ6kp { n_rows: vocab as u32, k: e as u32, lo2_off_u32: lo2_u32, pad: 0 };
            let pcb = bytemuck::bytes_of(&pc).to_vec();
            let (c, p, q8, sa, xm, up, met, lg) = (
                &keep[w_output.ci], &keep[w_output.pi], &keep[i_cur_q8], &keep[i_cur_sa],
                &keep[i_q6kp_xm], &keep[i_q6kp_up], &keep[i_q6kp_met], &keep[i_logits],
            );
            let mut record_full = |m| -> Result<RecordedCmd> {
                let pxm = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_XMETA, m, c, p, q8, sa, xm, up, met, lg)?);
                let pfl = push_pipe(&mut pipes, pipe_q6kp_op(gpu, Q6KP_OP_FULL_LOGITS, m, c, p, q8, sa, xm, up, met, lg)?);
                let steps = [
                    q4_step(pxm, pcb.clone(), m, 1, false),
                    q4_step(pfl, pcb.clone(), (vocab as u32).div_ceil(4), 1, true),
                ];
                record_steps(&steps, &pipes)
            };
            if dump && m_cap >= 2 {
                cmd_lm_full_batch[2] = Some(record_full(2)?);
            }
            Some(record_full(1)?)
        } else {
            let need_batch_full = cfg!(target_os = "macos")
                && !qctx.exact
                && vocab >= 64
                && (w_output.canon == Canonical::Q8
                    || (!matches!(w_output.canon, Canonical::F32 | Canonical::Nvfp4)
                        && vocab >= 2048
                        && e >= 256
                        && e % (w_output.canon.block_elems() as usize).max(64) == 0));
            if need_batch_full {
                let bm_lm = if w_output.canon == Canonical::Q8 || gpu.has_nax() { 64usize } else { 32usize };
                for &fm in &[4usize, 8, 16] {
                    let use_fm_mma = w_output.canon != Canonical::Q8 || fm >= 8;
                    if use_fm_mma && fm <= m_cap && (fm == m_cap || fm == 4 || fm == 8) && fm * vocab.div_ceil(bm_lm) * 2 <= row_cap * vocab {
                        let (plm, pushlm, glm, glmy) = w_output.pipe_m(gpu, &keep, &mut pipes, fm as u32, i_cur, i_cur_q8, i_cur_sa, i_logits, qctx)?;
                        let fl_steps = [q4_step(plm, pushlm, glm, glmy, false)];
                        cmd_lm_full_batch[fm] = Some(record_steps(&fl_steps, &pipes)?);
                    }
                }
            }
            None
        };

        #[cfg(target_os = "macos")]
        let lanes = if lanes > 0 {
            let mut passes = Vec::new();
            for m in lanes::PASS_WIDTHS {
                let (mut steps, mut cuts, mut norm_done) = (Vec::new(), Vec::new(), false);
                let (mut saw_ple, mut pre_ple) = (false, None);
                let mut step_tags: Vec<&'static str> = Vec::new();
                let mut layer_ends: Vec<(usize, usize)> = Vec::with_capacity(blocks.len());
                for (il, blk) in blocks.iter().enumerate() {
                    if !saw_ple && blk.ple.is_some() {
                        saw_ple = true;
                        if il > 0 {
                            pre_ple = Some((cuts.len(), steps.len() as u32));
                        }
                    }
                    let next_norm = match blocks.get(il + 1) {
                        _ if !allow_hc_fuse => None,
                        Some(nb) => nb.ple.is_none().then_some(nb.i_hc_attn_norm),
                        None => Some(i_out_hc_norm),
                    };
                    let s0 = steps.len();
                    let is_qsa = matches!(blk.mixer, MixerW::Qsa { .. });
                    append_block(
                        &mut steps, &mut pipes, m, Some(il), blk, i_res_hc, i_frame, false, false, false, norm_done, next_norm, true, Some(&mut cuts),
                    )?;
                    let mixer_cut_step = *cuts.last().unwrap_or(&s0);
                    for (si, st) in steps[s0..].iter().enumerate() {
                        let abs_si = s0 + si;
                        let tag = classify_pass_step(st, &pipes, is_qsa, abs_si < mixer_cut_step);
                        step_tags.push(tag);
                    }
                    layer_ends.push((cuts.len(), steps.len()));
                    norm_done = next_norm.is_some();
                }
                let s_oh = steps.len();
                append_hc_mix(&mut steps, &mut pipes, m, i_res_hc, i_out_hc_norm, &w_out_hc_down, &w_out_hc_up, false, norm_done, true)?;
                for st in &steps[s_oh..] {
                    step_tags.push(classify_pass_step(st, &pipes, false, false));
                }
                let s_lm = steps.len();
                if split_lm.is_some() {
                    // Dynamic `i_lm_cfg` lets `pass_for_lanes` choose exact `most` per round (`1` greedy,
                    // `max(top_k)` up to `LM_HEAD_RANKED_MAX_K` (64) for `total <= 16` or `4` for `total > 16`,
                    // `0` full exact for wider/unbounded `top_k` or `lanes_verify`).
                    append_split_lm(&mut steps, &mut pipes, m, Some(i_argmax), true, None, true)?;
                } else {
                    append_lm_argmax(&mut steps, &mut pipes, m, i_argmax, true)?;
                }
                for _ in s_lm..steps.len() {
                    step_tags.push("ranked_lm_head");
                }
                debug_assert_eq!(step_tags.len(), steps.len());
                passes.push(lanes::Pass { cmd: record_steps(&steps, &pipes)?, cuts, pre_ple, step_tags, layer_ends });
            }
            let rows = lanes::RowBufs {
                res_hc: i_res_hc,
                ple_normed: i_ple_normed,
                ple_gated: i_ple_gated,
                qkvz: i_qkvz_layers.clone(),
                ba: i_ba_layers.clone(),
                qkv_silu: i_qkv_silu,
                gb: i_gb,
                delta_out: i_delta_out,
                attn_q8: i_attn_q8,
                attn_sa: i_attn_sa,
                q_gate: i_q_gate,
                k_in: i_k_in,
                v_in: i_v_in,
                q_buf: i_q_buf,
                gate_buf: i_gate_buf,
                idx_q: i_idx_q,
                idx_k: i_idx_k,
                idx_scores: i_idx_scores,
                idx_sel: i_idx_sel,
                part_o: i_qsa_part_o,
                part_ml: i_qsa_part_ml,
                dummy: i_dummy,
                used: i_rows_used,
            };
            Some(Box::new(lanes::Lanes::new(shape.clone(), rows, &blocks, passes, lanes)))
        } else {
            None
        };

        let df2_pf_taps = dflash2.as_ref().map(|df| (df.taps_buf(), df.cfg.target_layers.as_slice()));
        let prefill = if gpu.coopmat.supported && (gpu.coopmat.f16_m == 8 || gpu.coopmat.f16_m == 16) {
            match Qwen4Prefill::new(
                cfg,
                gpu,
                &keep,
                &blocks,
                mtp_w.as_ref(),
                ctx_aligned,
                kv_fmt,
                i_dummy,
                i_res_hc,
                i_mtp_h_in,
                i_gdn_state,
                gdn_state_elems,
                i_gdn_conv,
                gdn_conv_elems,
                i_ple_conv,
                ple_conv_elems,
                i_kv_cache,
                i_idx_raw,
                i_idx_pool,
                gdn_f16,
                target_pf_ncap,
                df2_pf_taps,
            ) {
                Ok(pf) => Some(pf),
                Err(e) => {
                    eprintln!("qwen4: batched prefill fallback to M=1 decode ({e})");
                    None
                }
            }
        } else {
            None
        };

        // Pre-record `ReplaySSM` state-only commit graph in 2 parallel waves (1 GPU barrier when
        // `SPEC_0 == 10` fuses conv + QK-norm, or 3 waves / 2 barriers otherwise), aliasing per-GDN-layer
        // scratch inside `prefill.big2_buf()` (0 extra VRAM!).
        // When `m_cap > 8`, also record an `m_rep = 8` specialization (`cmd_replay_ssm_8`) so common DFlash-2
        // commits (`n_kept <= 8`) avoid the heavier `BATCH_M = 16` GDN delta-rule register footprint!
        let build_replay_cmd = |m_rep: u32, m_delta: u32, pipes: &mut Vec<Pipe>| -> Result<RecordedCmd> {
            let mut rsteps = Vec::new();
            let n_qsa_trunk = blocks.iter().filter(|b| matches!(b.mixer, MixerW::Qsa { .. })).count() as u32;
            let kv_slot_stride_u32 = (2 * nkv * kv_head_u32) as u32;
            let tap_u32_stride = dflash2
                .as_ref()
                .map_or(0u32, |df| ((df.cfg.target_layers.len() * e) / 2) as u32);
            let gdn_silu_row_bytes = ((conv_dim * m_rep as usize * 4) as u64).next_multiple_of(256);
            let gdn_gb_row_bytes = ((2 * nv * m_rep as usize * 4) as u64).next_multiple_of(256);
            let total_rep_bytes = (n_gdn as u64) * (gdn_silu_row_bytes + gdn_gb_row_bytes);
            let parallel_rep_backing = prefill.as_ref().map(|pf| pf.big2_buf()).filter(|b| b.size >= total_rep_bytes);
            let d = &keep[i_dummy];
            let taps_or_d = dflash2.as_ref().map_or(d, |df| df.taps_buf());
            if n_qsa_trunk > 0 || tap_u32_stride > 0 {
                let p_tc = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_TREE_COMPACT_KV, m_rep, &keep[i_kv_cache], taps_or_d, d, d, d, &keep[i_frame])?,
                );
                rsteps.push(q4_step(
                    p_tc,
                    q4_op_push(
                        Q4_OP_TREE_COMPACT_KV,
                        n_qsa_trunk,
                        ctx_aligned,
                        kv_slot_stride_u32,
                        tap_u32_stride,
                        0,
                        0.0,
                        0.0,
                    ),
                    n_qsa_trunk + u32::from(tap_u32_stride > 0),
                    1,
                    false,
                ));
            }
            let state = live_state(i_res_hc, i_frame);
            if let Some(backing) = parallel_rep_backing {
                let gb_base = (n_gdn as u64) * gdn_silu_row_bytes;
                let mut rep_silu_views = Vec::with_capacity(n_gdn);
                let mut rep_gb_views = Vec::with_capacity(n_gdn);
                for gi in 0..n_gdn {
                    rep_silu_views.push(gpu.subview(backing, gi as u64 * gdn_silu_row_bytes, gdn_silu_row_bytes)?);
                    rep_gb_views.push(gpu.subview(backing, gb_base + gi as u64 * gdn_gb_row_bytes, gdn_gb_row_bytes)?);
                }
                let fuse_rep_conv_qk = shape.fuse_conv_qk(gpu, m_rep);
                for blk in &blocks {
                    if let Some(ref ple) = blk.ple {
                        ple_conv_step(&mut rsteps, pipes, gpu, &shape, m_rep, &state, &keep[ple.i_conv_w], false)?;
                    }
                    match &blk.mixer {
                        MixerW::Qsa { qsa_idx, i_idx_norms, .. } => {
                            idx_commit_step(&mut rsteps, pipes, gpu, &shape, m_rep, &state, *qsa_idx, &keep[*i_idx_norms], false)?;
                        }
                        MixerW::Gdn { gdn_idx, i_conv_w, i_ssm_dt, i_ssm_a, .. } => {
                            let gi = *gdn_idx as usize;
                            if fuse_rep_conv_qk {
                                gdn_replay_conv_qk_step(
                                    &mut rsteps,
                                    pipes,
                                    gpu,
                                    &shape,
                                    m_rep,
                                    &state,
                                    *gdn_idx,
                                    &keep[*i_conv_w],
                                    &keep[*i_ssm_dt],
                                    &keep[*i_ssm_a],
                                    &rep_silu_views[gi],
                                    &rep_gb_views[gi],
                                    false,
                                )?;
                            } else {
                                gdn_replay_conv_step(&mut rsteps, pipes, gpu, &shape, m_rep, &state, *gdn_idx, &keep[*i_conv_w], &rep_silu_views[gi], false)?;
                            }
                        }
                    }
                }
                if !fuse_rep_conv_qk {
                    let mut first_w1 = true;
                    for blk in &blocks {
                        if let MixerW::Gdn { gdn_idx, i_ssm_dt, i_ssm_a, .. } = &blk.mixer {
                            let gi = *gdn_idx as usize;
                            gdn_replay_qk_step(&mut rsteps, pipes, gpu, &shape, m_rep, m_delta, &state, *gdn_idx, &keep[*i_ssm_dt], &keep[*i_ssm_a], &rep_silu_views[gi], &rep_gb_views[gi], first_w1)?;
                            first_w1 = false;
                        }
                    }
                }
                let mut first_w2 = true;
                for blk in &blocks {
                    if let MixerW::Gdn { gdn_idx, .. } = &blk.mixer {
                        let gi = *gdn_idx as usize;
                        gdn_replay_delta_step(&mut rsteps, pipes, gpu, &shape, m_delta, &state, *gdn_idx, &rep_silu_views[gi], &rep_gb_views[gi], first_w2)?;
                        first_w2 = false;
                    }
                }
                record_steps(&rsteps, pipes)
            } else {
                for blk in &blocks {
                    let bar = !rsteps.is_empty();
                    if let Some(ref ple) = blk.ple {
                        ple_conv_step(&mut rsteps, pipes, gpu, &shape, m_rep, &state, &keep[ple.i_conv_w], bar)?;
                    }
                    match &blk.mixer {
                        MixerW::Qsa { qsa_idx, i_idx_norms, .. } => {
                            let bar = !rsteps.is_empty();
                            idx_commit_step(&mut rsteps, pipes, gpu, &shape, m_rep, &state, *qsa_idx, &keep[*i_idx_norms], bar)?;
                        }
                        MixerW::Gdn { gdn_idx, i_conv_w, i_ssm_dt, i_ssm_a, i_ssm_norm, .. } => {
                            let taps = [*i_conv_w, *i_ssm_dt, *i_ssm_a, *i_ssm_norm].map(|i| &keep[i]);
                            gdn_state_steps(&mut rsteps, pipes, gpu, &shape, m_rep, &state, *gdn_idx, taps, true, false)?;
                        }
                    }
                }
                record_steps(&rsteps, pipes)
            }
        };
        let cmd_replay_ssm = if replay_ssm { Some(build_replay_cmd(m_cap as u32, m_cap as u32, &mut pipes)?) } else { None };
        let cmd_replay_ssm_8 = if replay_ssm && m_cap > 8 { Some(build_replay_cmd(m_cap as u32, 8, &mut pipes)?) } else { None };

        // ---- Build MTP schedules (full step + KV-only catch-up + single-submit fused sync+draft) ----
        let (cmd_mtp_step, cmd_mtp_kv_only, cmd_mtp_acc_and_draft, cmd_mtp_rej_and_draft, cmd_copy_res_to_mtp, cmd_copy_mtp_chain) = if let Some(ref mw) = mtp_w {
            let d_head = w_mtp_output.as_ref().unwrap_or(&w_output);
            let d_vocab = d_head.rows;
            let build_mtp_steps = |kv_only: bool, tok_buf: usize, fr_buf: usize, first_bar: bool, pipes: &mut Vec<Pipe>| -> Result<Vec<Q4Step>> {
                let mut steps = Vec::new();
                let d = &keep[i_dummy];
                let p_mp = push_pipe(
                    pipes,
                    pipe_q4_op(gpu, Q4_OP_MTP_PREP_Q, 1, &keep[tok_buf], &keep[i_mtp_h_in], &keep[mw.i_enorm_hnorm], &keep[i_mtp_eh_q8], &keep[i_mtp_eh_sa], d)?,
                );
                steps.push(q4_step(p_mp, q4_op_push(Q4_OP_MTP_PREP_Q, e as u32, hc as u32, 0, 0, 0, eps, 0.0), hc as u32, 1, first_bar));

                // eh_proj batched over hc=4 streams -> i_mtp_hc_out [4, n_embd]!
                let (peh, pusheh, geh, gehy) = mw.w_eh_proj.pipe_m(gpu, &keep, pipes, hc as u32, i_dummy, i_mtp_eh_q8, i_mtp_eh_sa, i_mtp_hc_out, qctx)?;
                steps.push(q4_step(peh, pusheh, geh, gehy, true));

                let fuse_mtp_head = !kv_only && allow_hc_fuse;
                append_block(
                    &mut steps,
                    pipes,
                    1,
                    None,
                    &mw.block,
                    i_mtp_hc_out,
                    fr_buf,
                    kv_only,
                    false,
                    false,
                    false,
                    if fuse_mtp_head { Some(mw.i_hc_head_norm) } else { None },
                    true,
                    None,
                )?;

                if !kv_only {
                    append_hc_mix(&mut steps, pipes, 1, i_mtp_hc_out, mw.i_hc_head_norm, &mw.w_hc_head_down, &mw.w_hc_head_up, false, fuse_mtp_head, true)?;
                    if let Some(ref mh) = w_mtp_output {
                        let (plm, pushlm, glm, glmy) = mh.pipe_m(gpu, &keep, pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_logits, qctx)?;
                        steps.push(q4_step(plm, pushlm, glm, glmy, true));
                        let p_am1 = push_pipe(
                            pipes,
                            pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_logits], &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?,
                        );
                        let p_am2 = push_pipe(
                            pipes,
                            pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], &keep[i_mtp_argmax], d)?,
                        );
                        steps.push(q4_step(p_am1, ink_op_push(OP_SOFTCAP_ARGMAX, d_vocab, 0, d_vocab, 0, 0, 0.0, 0.0), 64, 1, true));
                        steps.push(q4_step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), 1, 1, true));
                    } else {
                        append_lm_argmax(&mut steps, pipes, 1, i_mtp_argmax, false)?;
                    }
                }
                Ok(steps)
            };
            let steps_draft = build_mtp_steps(false, i_mtp_tok_emb, i_mtp_frame, false, &mut pipes)?;
            let steps_kv = build_mtp_steps(true, i_mtp_tok_emb, i_mtp_frame, false, &mut pipes)?;
            let steps_kv_a = build_mtp_steps(true, i_mtp_tok_emb_a, i_mtp_frame_a, true, &mut pipes)?;
            let steps_draft_b = build_mtp_steps(false, i_mtp_tok_emb, i_mtp_frame, true, &mut pipes)?;

            let hc_bytes = (hc_dim * 4) as u64;
            let mut copy_res = Vec::with_capacity(m_cap);
            for slot in 0..m_cap {
                copy_res.push(gpu.record_items(&[Item::Copy(
                    &keep[i_res_hc],
                    slot as u64 * hc_bytes,
                    &keep[i_mtp_h_in],
                    0,
                    hc_bytes,
                )])?);
            }
            let copy_chain = gpu.record_items(&[Item::Copy(
                &keep[i_mtp_hc_out],
                0,
                &keep[i_mtp_h_in],
                0,
                hc_bytes,
            )])?;

            // Fused single-submit rejected round: [Copy res_hc[0]->mtp_h_in, draft(tok_b, frame_b)]
            let cmd_rej = {
                let mut items = Vec::with_capacity(1 + steps_draft_b.len());
                items.push(Item::Copy(&keep[i_res_hc], 0, &keep[i_mtp_h_in], 0, hc_bytes));
                for Q4Step(pi, push, gx, gy, bar, ind) in &steps_draft_b {
                    if let Some((ibuf, ioff)) = ind {
                        items.push(Item::DispatchIndirect(&pipes[*pi], push, &keep[*ibuf], *ioff, *bar));
                    } else {
                        items.push(Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar));
                    }
                }
                gpu.record_items(&items)?
            };
            // Batched M=2 single-submit accepted round (`n_draft = 1`):
            // Streams `eh_proj` (`M = 2*hc`), `hc_attn`, and `w_k/w_v/w_idx_k` ONCE across `[d0, bonus]`,
            // compacts `bonus` (slot 1 -> slot 0), and runs `w_q -> QSA -> MoE -> draft_head` on `bonus` ONLY!
            let use_batched_mtp_acc = matches!(mw.block.mixer, MixerW::Qsa { .. })
                && mw.block.ple.is_none()
                && std::env::var("LUNATIC_NO_BATCH_MTP_ACC").ok().as_deref() != Some("1");
            let cmd_acc = if m_cap >= 2 {
                if use_batched_mtp_acc {
                    let mut pre2 = Vec::new();
                    let d = &keep[i_dummy];
                    let p_mp2 = push_pipe(
                        &mut pipes,
                        pipe_q4_op(gpu, Q4_OP_MTP_PREP_Q, 2, &keep[i_mtp_tok_emb_a], &keep[i_res_hc], &keep[mw.i_enorm_hnorm], &keep[i_mtp_eh_q8], &keep[i_mtp_eh_sa], d)?,
                    );
                    pre2.push(q4_step(p_mp2, q4_op_push(Q4_OP_MTP_PREP_Q, e as u32, hc as u32, 0, 0, 0, eps, 0.0), hc as u32, 2, true));
                    let (peh2, pusheh2, geh2, gehy2) = mw.w_eh_proj.pipe_m(gpu, &keep, &mut pipes, (2 * hc) as u32, i_dummy, i_mtp_eh_q8, i_mtp_eh_sa, i_mtp_hc_out, qctx)?;
                    pre2.push(q4_step(peh2, pusheh2, geh2, gehy2, true));
                    // Compute `hc_attn` (`has_inject = true`!) + `K, V, idx_k` + KV cache write across both `[d0, bonus]` in ONE M=2 pass!
                    append_hc_mix(&mut pre2, &mut pipes, 2, i_mtp_hc_out, mw.block.i_hc_attn_norm, &mw.block.w_hc_attn_down, &mw.block.w_hc_attn_up, true, false, true)?;
                    append_block(&mut pre2, &mut pipes, 2, None, &mw.block, i_mtp_hc_out, i_mtp_frame_a, true, true, false, false, None, true, None)?;

                    let mut post1 = Vec::new();
                    let fuse_post_head = allow_hc_fuse;
                    append_block(&mut post1, &mut pipes, 1, None, &mw.block, i_mtp_hc_out, i_mtp_frame, false, true, false, false, if fuse_post_head { Some(mw.i_hc_head_norm) } else { None }, true, None)?;
                    append_hc_mix(&mut post1, &mut pipes, 1, i_mtp_hc_out, mw.i_hc_head_norm, &mw.w_hc_head_down, &mw.w_hc_head_up, false, fuse_post_head, true)?;
                    if let Some(ref mh) = w_mtp_output {
                        let (plm, pushlm, glm, glmy) = mh.pipe_m(gpu, &keep, &mut pipes, 1, i_cur, i_cur_q8, i_cur_sa, i_logits, qctx)?;
                        post1.push(q4_step(plm, pushlm, glm, glmy, true));
                        let p_am1 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_logits], &keep[i_am_vals], d, &keep[i_am_idxs], d, d)?);
                        let p_am2 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_vals], d, d, &keep[i_am_idxs], &keep[i_mtp_argmax], d)?);
                        post1.push(q4_step(p_am1, ink_op_push(OP_SOFTCAP_ARGMAX, d_vocab, 0, d_vocab, 0, 0, 0.0, 0.0), 64, 1, true));
                        post1.push(q4_step(p_am2, ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0), 1, 1, true));
                    } else {
                        append_lm_argmax(&mut post1, &mut pipes, 1, i_mtp_argmax, false)?;
                    }

                    let e_f32_bytes = (e * 4) as u64;
                    let e_q8_bytes = e as u64;
                    let e_sa_bytes = ((e / 32) * 4) as u64;
                    let inj_bytes = (hc * 4) as u64;
                    let mut items = Vec::with_capacity(6 + pre2.len() + post1.len());
                    items.push(Item::Copy(&keep[i_res_hc], hc_bytes, &keep[i_mtp_h_in], 0, hc_bytes));
                    for Q4Step(pi, push, gx, gy, bar, ind) in &pre2 {
                        if let Some((ibuf, ioff)) = ind {
                            items.push(Item::DispatchIndirect(&pipes[*pi], push, &keep[*ibuf], *ioff, *bar));
                        } else {
                            items.push(Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar));
                        }
                    }
                    // Compact slot 1 (`bonus`) -> slot 0 so `post1` runs `M = 1` on `bonus` only!
                    items.push(Item::Copy(&keep[i_mtp_hc_out], hc_bytes, &keep[i_mtp_hc_out], 0, hc_bytes));
                    items.push(Item::Copy(&keep[i_inject_w], inj_bytes, &keep[i_inject_w], 0, inj_bytes));
                    items.push(Item::Copy(&keep[i_cur], e_f32_bytes, &keep[i_cur], 0, e_f32_bytes));
                    items.push(Item::Copy(&keep[i_cur_q8], e_q8_bytes, &keep[i_cur_q8], 0, e_q8_bytes));
                    items.push(Item::Copy(&keep[i_cur_sa], e_sa_bytes, &keep[i_cur_sa], 0, e_sa_bytes));
                    for Q4Step(pi, push, gx, gy, bar, ind) in &post1 {
                        if let Some((ibuf, ioff)) = ind {
                            items.push(Item::DispatchIndirect(&pipes[*pi], push, &keep[*ibuf], *ioff, *bar));
                        } else {
                            items.push(Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar));
                        }
                    }
                    Some(gpu.record_items(&items)?)
                } else {
                    let e_f32_bytes = (e * 4) as u64;
                    let mut items = Vec::with_capacity(3 + steps_kv_a.len() + steps_draft_b.len());
                    items.push(Item::Copy(&keep[i_res_hc], 0, &keep[i_mtp_h_in], 0, hc_bytes));
                    for Q4Step(pi, push, gx, gy, bar, ind) in &steps_kv_a {
                        if let Some((ibuf, ioff)) = ind {
                            items.push(Item::DispatchIndirect(&pipes[*pi], push, &keep[*ibuf], *ioff, *bar));
                        } else {
                            items.push(Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar));
                        }
                    }
                    items.push(Item::Copy(&keep[i_res_hc], hc_bytes, &keep[i_mtp_h_in], 0, hc_bytes));
                    items.push(Item::Copy(&keep[i_mtp_tok_emb_a], e_f32_bytes, &keep[i_mtp_tok_emb], 0, e_f32_bytes));
                    for Q4Step(pi, push, gx, gy, bar, ind) in &steps_draft_b {
                        if let Some((ibuf, ioff)) = ind {
                            items.push(Item::DispatchIndirect(&pipes[*pi], push, &keep[*ibuf], *ioff, *bar));
                        } else {
                            items.push(Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar));
                        }
                    }
                    Some(gpu.record_items(&items)?)
                }
            } else {
                None
            };

            (
                Some(record_steps(&steps_draft, &pipes)?),
                Some(record_steps(&steps_kv, &pipes)?),
                cmd_acc,
                Some(cmd_rej),
                copy_res,
                Some(copy_chain),
            )
        } else {
            (None, None, None, None, Vec::new(), None)
        };

        // Size independent histories only after weights, live state and prefill scratch are resident.
        let idx_tail_bytes = (n_qsa_total * 4 * idx_hd * 2) as u64;
        let df2_snap_bytes = dflash2.as_ref().map(|d| d.kv_snapshot_bytes());
        let anchor_bytes = idx_tail_bytes
            + (gdn_state_bytes + gdn_conv_bytes + ple_conv_bytes + hc_dim * 4) as u64
            + df2_snap_bytes.unwrap_or(0);
        let bank_bytes = keep[i_kv_cache].size + keep[i_idx_pool].size;
        let mut attn_banks = Vec::new();
        let n_prefix_slots = if slots > 1 && n_conc_slots == 0 {
            let per_slot = bank_bytes + anchor_bytes;
            let used = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
            let heap = gpu.device_local_heap_bytes();
            check_metal_slots(slots, used, heap, per_slot)?;
            attn_banks.reserve_exact(slots);
            let rows = (ctx as usize).next_multiple_of(4).max(64);
            let cap0 = initial_bank_capacity(rows);
            let (kv0, pool0) = bank_storage_bytes(keep[i_kv_cache].size, keep[i_idx_pool].size, rows, cap0);
            for _ in 0..slots {
                attn_banks.push(AttentionBank {
                    kv: gpu.alloc(kv0)?,
                    pool: gpu.alloc(pool0)?,
                    cap: cap0,
                    empty_cap: cap0.min(BANK_STEP),
                    tokens: Vec::new(),
                    mtp_kv_len: 0,
                    last_prompt_len: 0,
                    last_used_tick: 0,
                    #[cfg(target_os = "macos")]
                    shortlist_epoch: 0,
                    #[cfg(target_os = "macos")]
                    shortlist_observed_len: 0,
                });
            }
            // Allocate lightweight extra recurrent anchors (`~123 MiB` each in FP16 GDN, `0 B` extra KV!)
            // so conversations can branch from earlier turns or periodic 8K boundaries without re-prefilling!
            let used_after_base = used.saturating_add(slots as u64 * per_slot);
            let soft_cap = heap.saturating_sub(heap / 10); // keep >=10% UMA headroom after bonus anchors
            let bonus_room = soft_cap.saturating_sub(used_after_base).min(BONUS_ANCHOR_CAP_BYTES);
            #[cfg(target_os = "linux")]
            let bonus_room = if plan.is_some() { 0 } else { bonus_room };
            let bonus_anchors = if anchor_bytes > 0 {
                ((bonus_room / anchor_bytes) as usize).min((anchors_per_slot() - 1) * slots)
            } else {
                0
            };
            let total_anchors = slots + bonus_anchors;
            let init_mib = (kv0 + pool0) as f64 / (1u64 << 20) as f64;
            eprintln!(
                "Qwen4: {slots} prompt history banks (kv={}, up to {:.2} GiB/bank, starting at {init_mib:.1} MiB / {cap0} rows) + {total_anchors} recurrent branch anchors ({:.1} MiB/anchor)",
                kv_fmt.label(),
                bank_bytes as f64 / (1u64 << 30) as f64,
                anchor_bytes as f64 / (1u64 << 20) as f64,
            );
            total_anchors
        } else if ctx_aligned <= 65536 {
            4
        } else {
            3
        };
        let mut prefix_slots = Vec::with_capacity(n_prefix_slots);
        for _ in 0..n_prefix_slots {
            let i_gdn = alloc_bytes(&mut keep, gpu, gdn_state_bytes as u64)?;
            let i_gconv = alloc_bytes(&mut keep, gpu, gdn_conv_bytes as u64)?;
            let i_pconv = alloc_bytes(&mut keep, gpu, ple_conv_bytes as u64)?;
            let i_mtp_h = alloc_bytes(&mut keep, gpu, (hc_dim * 4) as u64)?;
            let i_res_end = alloc_bytes(&mut keep, gpu, (hc_dim * 4) as u64)?;
            let i_idx_tail = alloc_bytes(&mut keep, gpu, idx_tail_bytes)?;
            let i_df2_kv = if let Some(nb) = df2_snap_bytes {
                Some(alloc_bytes(&mut keep, gpu, nb)?)
            } else {
                None
            };
            prefix_slots.push(PrefixSlot {
                bank: AnchorBank::Unbanked,
                tokens: Vec::new(),
                has_mtp: false,
                df2_from: 0,
                kind: prefix_cache::AnchorKind::GenEnd,
                worth: KNOWN,
                last_used_tick: 0,
                i_gdn,
                i_gconv,
                i_pconv,
                i_mtp_h,
                i_res_end,
                i_idx_tail,
                i_df2_kv,
                tail_base_slot: 0,
                has_res_end: false,
                exact_pred: None,
                exact_logits: None,
                park: prefix_cache::ParkPin::default(),
            });
        }

        let no_batch_prefix = matches!(
            std::env::var("LUNATIC_NO_BATCH_PREFIX").ok().as_deref(),
            Some("1" | "true")
        );
        let mut slot_prefix_snaps = Vec::new();
        if n_conc_slots > 0 && !no_batch_prefix {
            slot_prefix_snaps.reserve(n_conc_slots);
            for _ in 0..n_conc_slots {
                let i_gdn = alloc_bytes(&mut keep, gpu, gdn_state_bytes as u64)?;
                let i_gconv = alloc_bytes(&mut keep, gpu, gdn_conv_bytes as u64)?;
                let i_pconv = alloc_bytes(&mut keep, gpu, ple_conv_bytes as u64)?;
                let i_idx_tail = alloc_bytes(&mut keep, gpu, idx_tail_bytes)?;
                slot_prefix_snaps.push(Q4BatchSlotSnap {
                    i_gdn,
                    i_gconv,
                    i_pconv,
                    i_idx_tail,
                    tail_base: 0,
                    tokens: Vec::new(),
                });
            }
        }

        let wb_backup = if prefill.is_some() && cmd_out_head_m8.is_some() {
            let wb_bytes = (gdn_state_bytes + gdn_conv_bytes + ple_conv_bytes) as u64;
            let used_now = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
            let heap = gpu.device_local_heap_bytes();
            if used_now.saturating_add(wb_bytes) <= heap.saturating_sub(heap / 12) {
                let wg = alloc_bytes(&mut keep, gpu, gdn_state_bytes as u64)?;
                let wc = alloc_bytes(&mut keep, gpu, gdn_conv_bytes as u64)?;
                let wp = alloc_bytes(&mut keep, gpu, ple_conv_bytes as u64)?;
                Some((wg, wc, wp))
            } else {
                None
            }
        } else {
            None
        };

        // Boost Metal `MTLResidencySet` hotness of active trunk weights (`keep`) so expert windows stay prioritized!
        let hot_touches: Vec<(&Buf, u32)> = keep.iter().map(|b| (b, 4u32)).collect();
        gpu.note_buf_hotness(&hot_touches, 0);
        gpu.ensure_imports_resident("Qwen4")?;

        #[cfg(target_os = "macos")]
        let decode_ahead = if replay_ssm
            && moe_streamer.is_none()
            && crate::qwen4_decode_ahead::decode_ahead_enabled()
        {
            crate::qwen4_decode_ahead::Q4DecodeAheadGpu::try_new(
                gpu,
                g,
                emb_canon,
                emb_row_bytes,
                emb_scale,
                e,
                vocab,
                row_cap,
                &keep[i_logits],
                i_lm_tiles.map(|i| &keep[i]),
                &keep[i_argmax],
                &keep[i_frame],
                &keep[i_dummy],
                dflash2.as_ref().map(|d| (d.commit_frame_buf(), d.propose_frame_buf(), d.anchor_buf())),
            )?
        } else {
            None
        };

        let mut this = Self {
            cfg: cfg.clone(),
            ctx: ctx_aligned,
            batch_m: m_cap,
            has_mtp: mtp_w.is_some(),
            kv_fmt,
            gdn_f16,
            replay_ssm,
            last_prefix_hit: 0,
            dflash2,
            spec_reject: default_spec_reject(),
            think_open_id,
            think_close_id,
            relax_think,
            step_costs: None,
            verify_budget: VerifyBudget::new(),
            lookup_acceptance: LookupAcceptance::new(),
            spec_gov: SpecGovernor::new(),
            pipes,
            keep,
            steps_m1,
            steps_batch,
            cmd_m1,
            cmd_m1_short,
            cmd_out_head,
            cmd_out_head_m8,
            cmd_out_logits_m1,
            cmd_out_ranked_m1,
            cmd_lm_full_m1,
            cmd_lm_full_batch,
            cmd_verify_logits,
            cmd_batch,
            cmd_batch_short,
            cmd_m2,
            cmd_m2_short,
            cmd_m4,
            cmd_m4_short,
            cmd_m8,
            cmd_m8_short,
            cmd_verify_exact,
            cmd_verify_exact_short,
            cmd_verify_l0_split,
            cmd_verify_l0_split_short,
            cmd_replay_ssm,
            cmd_replay_ssm_8,
            cmd_mtp_step,
            cmd_mtp_kv_only,
            cmd_mtp_acc_and_draft,
            cmd_mtp_rej_and_draft,
            cmd_copy_res_to_mtp,
            cmd_copy_mtp_chain,
            prefill,
            n_state_slots: n_slots_state,
            live_slot: 0,
            n_conc_slots,
            ms_strides: if n_conc_slots > 0 {
                [
                    (n_qsa_total * ctx_aligned as usize) as u32,
                    (n_qsa_total * (ctx_aligned as usize / 4)) as u32,
                    (n_qsa_total * 4096) as u32,
                ]
            } else {
                [0; 3]
            },
            slot_hist: vec![Vec::new(); n_conc_slots],
            slot_prefix_snaps,
            last_batch_prefix_hits: Vec::new(),
            n_qsa_total,
            i_res_hc,
            dbg_layers,
            i_ple_emb,
            i_frame,
            i_gdn_state,
            gdn_state_bytes,
            i_gdn_conv,
            gdn_conv_bytes,
            i_ple_conv,
            ple_conv_bytes,
            wb_backup,
            i_idx_raw,
            i_logits,
            i_argmax,
            i_lm_cfg,
            i_lm_tiles,
            i_moe_indirect,
            i_mtp_tok_emb,
            i_mtp_tok_emb_a,
            i_mtp_h_in,
            i_mtp_frame,
            i_mtp_frame_a,
            i_mtp_argmax,
            i_kv_cache,
            i_idx_pool,
            kv_token_bytes: (2 * nkv * kv_head_u32 * 4) as u64,
            attn_banks,
            prefix_slots,
            cache_tick: 0,
            live_bank_idx: None,
            live_restored_len: 0,
            #[cfg(target_os = "macos")]
            shortlist_epoch: 1,
            #[cfg(target_os = "macos")]
            last_shortlist_observed_len: 0,
            restored_exact_pred: None,
            restored_exact_has_res: false,
            restored_exact_logits: None,
            gpu_kv_tokens: Vec::new(),
            gpu_mtp_kv_tokens: Vec::new(),
            gpu_df2_kv_tokens: Vec::new(),
            df2_from: 0,
            bank_cap_bytes: None,
            split_at: None,
            prompt_hints: prefix_cache::PromptHints::default(),
            last_prefix_report: prefix_cache::PrefixReport::default(),
            emb_bytes,
            emb_canon,
            emb_row_bytes,
            emb_scale,
            ple_table,
            _ext_mtp_sc: ext_mtp_sc,
            tok_hist: Vec::new(),
            mtp_kv_len: 0,
            mrope_delta: 0,
            scratch_res_in: Vec::with_capacity(m_cap * hc_dim),
            scratch_ple_in: Vec::with_capacity(m_cap * ple_dim),
            cancel_flag: None,
            moe_streamer,
            stream_bridges,
            stream_shexp_only,
            stream_hit_shexp,
            stream_miss_gate_up,
            #[cfg(target_os = "macos")]
            decode_ahead,
            #[cfg(target_os = "macos")]
            stop_tokens: Vec::new(),
            #[cfg(target_os = "macos")]
            da_single_vc_cache: std::collections::HashMap::new(),
            #[cfg(target_os = "macos")]
            da_single_dp_cmd: None,
            #[cfg(target_os = "macos")]
            da_lanes_vc_cache: std::collections::HashMap::new(),
            #[cfg(target_os = "macos")]
            da_lanes_dp_cache: std::collections::HashMap::new(),
            stream_miss_down_and_next,
            stream_miss_and_next,
            la_horizons,
            i_exp_ids,
            i_exp_rw,
            i_dedup,
            i_la_ids,
            i_la_rw,
            ple_io_secs: 0.0,
            elide_barriers: true,
            kv_snapshot: std::env::var("LUNATIC_KV_SNAPSHOT")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| (PathBuf::from(s), kv_snapshot_ident(&g.path))),
            #[cfg(target_os = "macos")]
            lanes,
        };
        this.reset_state(gpu)?;
        if cfg!(target_os = "macos")
            && this.moe_streamer.is_none()
            && ctx_aligned >= 1024
            && !matches!(
                std::env::var("LUNATIC_NO_WARMUP").ok().as_deref(),
                Some("1" | "true")
            )
        {
            let nv_mod = ((this.emb_bytes.as_bytes().len() / this.emb_row_bytes.max(1)).max(1)) as u32;
            let warm_toks: [u32; 16] = [9707, 11, 1879, 13, 576, 264, 2296, 315, 9625, 374, 10864, 30, 279, 264, 1350, 314]
                .map(|t| t % nv_mod);
            if this.prefill.is_some() {
                let _ = this.prefill_fast(gpu, &warm_toks, this.has_mtp && this.dflash2.is_none());
            } else {
                let _ = this.step(gpu, 0, 0);
            }
            if this.batch_m >= 2 {
                let v_len = this.batch_m.min(16);
                let _ = this.step_verify_slice(gpu, &warm_toks[..v_len], 16, None);
            }
            let _ = this.step(gpu, 0, 16);
            if let Some(ref mut df2) = this.dflash2 {
                let z_emb = vec![0.0f32; cfg.n_embd as usize];
                let _ = df2.propose_block(gpu, 0, &z_emb, 16, &mut Vec::with_capacity(8));
            }
            if this.dflash2.is_some() && this.batch_m >= 8 {
                let files = [Some(g.path.as_path()), df2_path.as_deref()];
                this.step_costs = this.saved_or_timed_costs(gpu, files, &warm_toks);
                if let (Some(t), true) = (this.step_costs, std::env::var_os("LUNATIC_LOG_SPEC").is_some()) {
                    eprintln!("qwen4: step costs in ms, T=0 then T>0 (plain, draft, verify 2, 4, 8, 16): {t}");
                }
            }
            // Warm long-context (>2048) PSOs if short-context graphs ran at pos=16 above
            if this.cmd_m1_short.is_some() && ctx_aligned >= 2064 {
                let _ = this.step(gpu, 0, 2052);
                if this.batch_m >= 8 {
                    let _ = this.step_verify_slice(gpu, &warm_toks[..8], 2052, None);
                }
                if this.batch_m >= 16 {
                    let _ = this.step_verify_slice(gpu, &warm_toks[..16], 2052, None);
                }
            }
            this.reset_state(gpu)?;
        }
        Ok(this)
    }

    /// Step costs from `LUNATIC_SPEC_COSTS` or the cache file, else timed now and saved, so that later loads draft the
    /// same way. The costs steer speed only; no value can change what is accepted.
    fn saved_or_timed_costs(&mut self, gpu: &Gpu, files: [Option<&Path>; 2], toks: &[u32; 16]) -> Option<CostTable> {
        let setting = std::env::var("LUNATIC_SPEC_COSTS").unwrap_or_default();
        let refresh = setting == "refresh";
        if !setting.is_empty() && !refresh {
            match CostTable::parse(&setting) {
                Some(t) => return Some(t),
                None => eprintln!("qwen4: LUNATIC_SPEC_COSTS is neither `refresh` nor 5, 6, 10 or 12 step times in ms; ignoring it"),
            }
        }
        // Toy checkpoints in tests are not worth remembering.
        let real = files[0].and_then(|f| f.metadata().ok()).is_some_and(|m| m.len() >= 1 << 30);
        let file = std::env::var_os("HOME")
            .filter(|h| real && !h.is_empty())
            .map(|h| Path::new(&h).join("Library/Caches/lunatic-local/qwen4-step-costs.txt"));
        let rest = format!(
            "{} nax={} m={} kv={} split={} df2={} ctx={}",
            gpu.device_name(),
            gpu.has_nax(),
            self.batch_m,
            self.kv_fmt.label(),
            self.i_lm_tiles.is_some() as u8,
            self.dflash2.as_ref().is_some_and(|d| d.uses_single_nax()) as u8,
            self.ctx
        );
        let key = qwen4_spec::cost_key(&files, &rest);
        if let Some(t) = file.as_ref().filter(|_| !refresh).and_then(|f| CostTable::load(f, &key)) {
            return Some(t);
        }
        // Rounded as in the file, so that this load decides exactly as later ones will.
        let table = CostTable::parse(&self.time_step_costs(gpu, toks).ok().flatten()?.to_string())?;
        if let Some(Err(e)) = file.map(|f| table.save(&f, &key)) {
            eprintln!("qwen4: could not save the step times: {e}");
        }
        Some(table)
    }

    /// Median wall time of each kind of decode step at a short position. Costs rise with context, but nearly in
    /// proportion, which leaves every decision alone.
    fn time_step_costs(&mut self, gpu: &Gpu, toks: &[u32; 16]) -> Result<Option<CostTable>> {
        const POS: u32 = 16;
        let sampler = SampleCfg { temp: 1.0, ..SampleCfg::default() };
        let (mut rng, mut logits, mut tiles_buf, mut tables) = (Rng::new(1), Vec::new(), Vec::new(), Vec::new());
        let anchor = vec![0.0f32; self.cfg.n_embd as usize];
        let (mut block, mut probs) = (Vec::new(), Vec::new());
        let has_m16 = self.batch_m >= 16;
        for sampled in [false, true] {
            // In the order they follow each other in a round. A draft carries the previous step's commit: only taps
            // after a plain step, also the state after a verify.
            let mut run_kind = |kind: usize| -> Result<f32> {
                let t0 = std::time::Instant::now();
                match kind {
                    0 => {
                        if sampled {
                            let mode = ranked_verify_mode_for_sample(&sampler, 1);
                            self.step_after_taps_mode(gpu, toks[0], POS, None, mode)?;
                            let sparse_n = self.read_sorted_lm_tiles(gpu, &mut tiles_buf)?;
                            let lo = if self.i_lm_cfg.is_some() {
                                self.logits_row(gpu, 0, &mut logits)?
                            } else {
                                self.step_logits_row(gpu, &mut logits)?
                            };
                            if let Some(n) = sparse_n {
                                sample_logits_sparse_tiles(lo, &tiles_buf[..n], kernels::qwen4_lm_head::LM_HEAD_TILE_COLS as usize, self.cfg.vocab_size as usize, &sampler, &mut rng);
                            } else {
                                sample_logits(lo, &sampler, &mut rng);
                            }
                        } else {
                            self.step(gpu, toks[0], POS)?;
                        }
                    }
                    1 | 4 => {
                        let rows = kind;
                        let state = self.prepare_state_commit_only(gpu, rows > 1, rows, POS, None)?;
                        let replay = if state {
                            if rows <= 8 {
                                self.cmd_replay_ssm_8.as_ref().or(self.cmd_replay_ssm.as_ref())
                            } else {
                                self.cmd_replay_ssm.as_ref()
                            }
                        } else {
                            None
                        };
                        let df2 = self.dflash2.as_mut().context("no drafter")?;
                        df2.propose_block_probs_with_commit(
                            gpu, toks[0], &anchor, POS, Some((replay, rows, POS)), &mut block, &mut probs,
                        )?;
                    }
                    _ => {
                        let m = [2, 4, 0, 8, 16][kind - 2];
                        let mode = if sampled {
                            ranked_verify_mode_for_sample(&sampler, m)
                        } else {
                            VerifyLogits::Argmax
                        };
                        self.step_verify_impl(gpu, &toks[..m], POS, None, mode)?;
                        let sparse_n = if sampled { self.read_sorted_lm_tiles(gpu, &mut tiles_buf)? } else { None };
                        // Sampling stops at the first rejected draft; take ~4 rows as typical for M=8/16, m/2 for M=2/4.
                        let n_samp = if sampled { (m / 2).min(4) } else { 0 };
                        for row in 0..n_samp {
                            let lo = self.logits_row(gpu, row, &mut logits)?;
                            if let Some(n) = sparse_n {
                                sample_logits_sparse_tiles(lo, &tiles_buf[..n], kernels::qwen4_lm_head::LM_HEAD_TILE_COLS as usize, self.cfg.vocab_size as usize, &sampler, &mut rng);
                            } else {
                                sample_logits(lo, &sampler, &mut rng);
                            }
                        }
                    }
                }
                Ok(t0.elapsed().as_secs_f32() * 1e3)
            };
            if has_m16 {
                let [plain, draft, v2, v4, draft_after_v4, v8, v16] = qwen4_spec::median_times::<7>(&mut run_kind)?;
                let commit = (draft_after_v4 - draft).max(0.0);
                tables.push(StepCosts::from_values([plain, draft, v2 + commit, v4 + commit, v8 + commit, v16 + commit]));
            } else {
                let [plain, draft, v2, v4, draft_after_v4, v8] = qwen4_spec::median_times::<6>(&mut run_kind)?;
                let commit = (draft_after_v4 - draft).max(0.0);
                tables.push(StepCosts::from_values_5([plain, draft, v2 + commit, v4 + commit, v8 + commit]));
            }
        }
        Ok(tables[0].zip(tables[1]).map(|(greedy, sampled)| CostTable { greedy, sampled }))
    }

    pub fn num_steps(&self) -> usize {
        self.steps_m1.len()
    }

    pub fn moe_stream_stats(&self) -> Option<crate::moe_stream::MoeStreamStats> {
        self.moe_streamer.as_ref().map(|s| s.stats())
    }

    pub fn flush_moe_profile(&mut self) -> Result<bool> {
        match self.moe_streamer.as_mut() {
            Some(s) => s.flush_profile(),
            None => Ok(false),
        }
    }

    fn submit_trunk_m(&mut self, gpu: &Gpu, m: usize, bridge_key: usize, resident_cmd: &RecordedCmd) -> Result<f64> {
        let Some(ref mut streamer) = self.moe_streamer else {
            return gpu.submit_recorded(resident_cmd);
        };
        let bridges = self
            .stream_bridges
            .get(&bridge_key)
            .with_context(|| format!("missing MoE streaming bridge graph for key {bridge_key}"))?;
        let n_layer = self.cfg.n_layer() as usize;
        let k_exp = self.cfg.n_expert_used as usize;
        let sh_only_m = self.stream_shexp_only.get(&bridge_key).context("missing stream_shexp_only")?;
        let hit_sh_m = self.stream_hit_shexp.get(&bridge_key).context("missing stream_hit_shexp")?;
        let miss_gu_m = self.stream_miss_gate_up.get(&bridge_key).context("missing stream_miss_gate_up")?;
        let miss_dn_next_m = self
            .stream_miss_down_and_next
            .get(&bridge_key)
            .context("missing stream_miss_down_and_next")?;
        let miss_next_m = self.stream_miss_and_next.get(&bridge_key).context("missing stream_miss_and_next")?;
        // SAFETY: every command uses this graph's storage, which outlives the scoped guard.
        let submit = |cmd: &RecordedCmd| unsafe { gpu.submit_recorded_async(cmd) }
            .map(|tk| crate::moe_stream::StreamWork::new(gpu, tk));
        let mut secs = submit(&bridges[0])?.wait()?;
        for il in 0..n_layer {
            let plan = if m == 1 {
                streamer.prepare_decode_m1_pipelined(
                    gpu,
                    &self.keep,
                    il,
                    self.i_exp_ids,
                    self.i_exp_rw,
                    k_exp,
                )?
            } else {
                streamer.prepare_verify_dedup_pipelined(
                    gpu,
                    &self.keep,
                    il,
                    self.i_dedup,
                    self.i_exp_ids,
                    self.i_exp_rw,
                    m,
                    k_exp,
                )?
            };
            let dst_ids_buf = if m == 1 { self.i_exp_ids } else { self.i_dedup };
            match plan {
                crate::moe_stream::DecodeM1Plan::AllHit { pin_gen: _ } => {
                    let la_snap = if m == 1 && bridge_key == 1 {
                        streamer.snapshot_lookahead(
                            gpu,
                            &self.keep,
                            il,
                            self.la_horizons[il],
                            self.i_la_ids,
                            self.i_la_rw,
                            k_exp,
                        )?
                    } else {
                        None
                    };
                    let next_gpu = submit(&bridges[il + 1])?;
                    if let Some(ref snap) = la_snap {
                        streamer.enqueue_lookahead_snapshot(&self.keep, snap)?;
                    }
                    secs += next_gpu.wait()?;
                }
                crate::moe_stream::DecodeM1Plan::SplitHitMiss {
                    class_idx,
                    has_any_hit,
                    miss_ids,
                    pending_slots,
                    pin_gen,
                } => {
                    let hit_cmd = if has_any_hit { &hit_sh_m[il] } else { &sh_only_m[il] };
                    let hits = submit(hit_cmd)?;
                    if m == 1 && bridge_key == 1 {
                        streamer.enqueue_deep_lookahead(
                            gpu,
                            &self.keep,
                            il,
                            self.la_horizons[il],
                            self.i_la_ids,
                            self.i_la_rw,
                            k_exp,
                            pin_gen,
                        )?;
                    }
                    secs += hits.wait()?;
                    let all_ready = streamer.wait_slots_gate_up_ready(class_idx, &pending_slots)?;
                    gpu.write_buf_at(&self.keep[dst_ids_buf], 0, bytemuck::cast_slice(&miss_ids))?;

                    if all_ready {
                        secs += submit(&miss_next_m[il])?.wait()?;
                    } else {
                        secs += submit(&miss_gu_m[il])?.wait()?;
                        streamer.wait_slots_all_ready(class_idx, &pending_slots)?;
                        secs += submit(&miss_dn_next_m[il])?.wait()?;
                    }
                }
            }
        }
        Ok(secs)
    }

    /// Enable up to `target_banks` compact grow-on-demand prompt history banks (initially up to 512 rows
    /// unless full banks are requested) in HTTP serving so rotating across multiple distinct prompts (`A -> B -> C -> A`)
    /// preserves every prompt's KV + recurrent + DFlash2 cache in VRAM. Banks made for `--slots` count towards the
    /// target; only a Mac with room adds to them.
    pub fn enable_auto_history_banks(&mut self, gpu: &Gpu, target_banks: usize) -> Result<()> {
        if self.n_conc_slots > 0 {
            return Ok(());
        }
        let have = self.attn_banks.len();
        let roomy = roomy_mac(gpu);
        if (have > 0 && !roomy)
            || target_banks <= 1
            || matches!(
                std::env::var("LUNATIC_SINGLE_BANK").ok().as_deref(),
                Some("1") | Some("true")
            )
        {
            return Ok(());
        }
        let used = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
        let heap = gpu.device_local_heap_bytes();
        let soft_cap = heap.saturating_sub(heap / 20);
        let rows = self.ctx_rows();
        let cap0 = (if full_banks() { rows } else { 512usize.min(rows) & !3 }).max(4);
        let (kv0, pool0) = bank_storage_bytes(
            self.keep[self.i_kv_cache].size,
            self.keep[self.i_idx_pool].size,
            rows,
            cap0,
        );
        let bank0 = kv0 + pool0;
        let fits = |n: usize| used.saturating_add((n - have) as u64 * bank0) <= soft_cap;
        let n_banks = [target_banks, 6, 5, 4, 2]
            .into_iter()
            .find(|&n| n > have.max(1) && n <= target_banks && fits(n))
            .unwrap_or(have);
        if n_banks == 0 {
            return Ok(());
        }
        self.attn_banks.reserve_exact(n_banks - have);
        for _ in have..n_banks {
            self.attn_banks.push(AttentionBank {
                kv: gpu.alloc(kv0)?,
                pool: gpu.alloc(pool0)?,
                cap: cap0,
                empty_cap: cap0.min(BANK_STEP),
                tokens: Vec::new(),
                mtp_kv_len: 0,
                last_prompt_len: 0,
                last_used_tick: 0,
                #[cfg(target_os = "macos")]
                shortlist_epoch: 0,
                #[cfg(target_os = "macos")]
                shortlist_observed_len: 0,
            });
        }
        let want_slots = if roomy {
            n_banks * ANCHORS_PER_BANK.min(anchors_per_slot())
        } else {
            (n_banks * 2).max(n_banks + 2)
        };
        let cap = self.bank_cap_bytes.unwrap_or(cache_cap(heap));
        let anchor_soft_cap = if roomy {
            // A quarter of what is left at most, about four anchors for a bank of 40K tokens. Banks grow into the rest,
            // and one that cannot grow saves nothing.
            let used = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
            used + cap.saturating_sub(used) / 4
        } else {
            cap
        };
        if self.prefix_slots.len() < want_slots {
            let hc_bytes = (self.cfg.hc_dim() as u64) * 4;
            let idx_tail_bytes = (self.n_qsa_total as u64) * 4 * (self.cfg.idx_head_dim as u64) * 2;
            let df2_snap_bytes = self.dflash2.as_ref().map(|d| d.kv_snapshot_bytes());
            let anchor_b = (self.gdn_state_bytes + self.gdn_conv_bytes + self.ple_conv_bytes) as u64
                + 2 * hc_bytes
                + idx_tail_bytes
                + df2_snap_bytes.unwrap_or(0);
            while self.prefix_slots.len() < want_slots {
                let u_now = gpu.allocated.load(std::sync::atomic::Ordering::Relaxed);
                if u_now.saturating_add(anchor_b) > anchor_soft_cap {
                    break;
                }
                self.push_empty_prefix_slot(gpu)?;
            }
        }
        Ok(())
    }

    pub fn ple_stats(&self) -> (u64, u64) {
        self.ple_table.as_ref().map(|p| (p.hits, p.misses)).unwrap_or((0, 0))
    }

    pub fn reset_state(&mut self, gpu: &Gpu) -> Result<()> {
        #[cfg(target_os = "macos")]
        {
            let _ = self.drain_pending_lanes_draft(gpu);
            self.drop_lanes(); // their banks are emptied below
        }
        self.verify_budget = VerifyBudget::new();
        self.lookup_acceptance = LookupAcceptance::new();
        self.reset_live(gpu)?;
        for b in &mut self.attn_banks {
            b.tokens.clear();
            b.mtp_kv_len = 0;
            b.last_prompt_len = 0;
            b.last_used_tick = 0;
            #[cfg(target_os = "macos")]
            {
                b.shortlist_epoch = 0;
                b.shortlist_observed_len = 0;
            }
        }
        for ps in &mut self.prefix_slots {
            ps.bank = AnchorBank::Unbanked;
            ps.tokens.clear();
            ps.has_mtp = false;
            ps.df2_from = 0;
            ps.kind = prefix_cache::AnchorKind::GenEnd;
            ps.park = Default::default();
            ps.last_used_tick = 0;
            ps.has_res_end = false;
            ps.exact_pred = None;
            ps.exact_logits = None;
        }
        self.cache_tick = 0;
        for snap in &mut self.slot_prefix_snaps {
            snap.tokens.clear();
            snap.tail_base = 0;
        }
        self.last_batch_prefix_hits.clear();
        Ok(())
    }

    /// Concurrent decode slots (`--slots N`, N > 1); 0 when the single-sequence engine
    /// (history banks) is in use.
    pub fn n_conc_slots(&self) -> usize {
        self.n_conc_slots
    }

    /// Per-slot context window (`--ctx`).
    pub fn ctx_cap(&self) -> u32 {
        self.ctx
    }

    /// Byte size of one KV / index-pool / raw-ring slot region.
    fn region_bytes(&self) -> (u64, u64, u64) {
        let nq = self.n_qsa_total as u64;
        let ctx = self.ctx as u64;
        let idx_hd = self.cfg.idx_head_dim as u64;
        (nq * ctx * self.kv_token_bytes, nq * (ctx / 4) * idx_hd * 2, nq * 4096 * idx_hd * 2)
    }

    /// Zero the recurrent state (GDN state, GDN conv, PLE conv) of one slot region.
    fn reset_region_state(&self, gpu: &Gpu, region: usize) -> Result<()> {
        let r = region as u64;
        gpu.run_items(
            &[
                Item::Fill(&self.keep[self.i_gdn_state], r * self.gdn_state_bytes as u64, self.gdn_state_bytes as u64, 0, false),
                Item::Fill(&self.keep[self.i_gdn_conv], r * self.gdn_conv_bytes as u64, self.gdn_conv_bytes as u64, 0, false),
                Item::Fill(&self.keep[self.i_ple_conv], r * self.ple_conv_bytes as u64, self.ple_conv_bytes as u64, 0, false),
            ],
            1,
        )?;
        Ok(())
    }

    /// Push per-layer KV (`[start_tok..end_tok)`) and completed 4-token index-pool
    /// (`[start_tok/4..end_tok/4)`) copies between disjoint slot regions `from` and `to`.
    fn push_region_range_copy<'a>(
        &'a self,
        items: &mut Vec<Item<'a>>,
        from: usize,
        to: usize,
        start_tok: usize,
        end_tok: usize,
    ) {
        if end_tok <= start_tok {
            return;
        }
        let nq_trunk = self.cfg.n_qsa_layers() as u64;
        let (kv_reg, pool_reg, _) = self.region_bytes();
        let ctx = self.ctx as u64;
        let idx_hd_bytes = self.cfg.idx_head_dim as u64 * 2;
        let kv_layer = ctx * self.kv_token_bytes;
        let pool_layer = (ctx / 4) * idx_hd_bytes;
        let kv_off0 = start_tok as u64 * self.kv_token_bytes;
        let kv_len = (end_tok - start_tok) as u64 * self.kv_token_bytes;
        let blk0 = (start_tok / 4) as u64;
        let blk1 = (end_tok / 4) as u64;
        let (f_kv, t_kv) = (from as u64 * kv_reg, to as u64 * kv_reg);
        let (f_pl, t_pl) = (from as u64 * pool_reg, to as u64 * pool_reg);
        let kv_buf = &self.keep[self.i_kv_cache];
        let pl_buf = &self.keep[self.i_idx_pool];
        for l in 0..nq_trunk {
            items.push(Item::Copy(kv_buf, f_kv + l * kv_layer + kv_off0, kv_buf, t_kv + l * kv_layer + kv_off0, kv_len));
            if blk1 > blk0 {
                let p_off0 = blk0 * idx_hd_bytes;
                let p_len = (blk1 - blk0) * idx_hd_bytes;
                items.push(Item::Copy(pl_buf, f_pl + l * pool_layer + p_off0, pl_buf, t_pl + l * pool_layer + p_off0, p_len));
            }
        }
    }

    /// Return the candidate slot holding the longest strict proper cached prefix of `ids`
    /// (`>= Q4_BATCH_PREFIX_MIN` tokens), or `None` when no candidate matches.
    pub fn batched_slot_hint(&self, ids: &[u32], candidates: &[usize]) -> Option<usize> {
        if self.slot_prefix_snaps.is_empty() || ids.len() <= Q4_BATCH_PREFIX_MIN {
            return None;
        }
        candidates
            .iter()
            .copied()
            .filter_map(|sl| {
                let cached = &self.slot_prefix_snaps.get(sl)?.tokens;
                if cached.len() >= Q4_BATCH_PREFIX_MIN && ids.len() > cached.len() && ids.starts_with(cached) {
                    Some((cached.len(), sl))
                } else {
                    None
                }
            })
            .max_by_key(|&(len, _)| len)
            .map(|(_, sl)| sl)
    }

    /// Cached prefix length reused by the most recent `prefill_ragged_slots` slot (0 on cold prefill).
    pub fn last_batch_prefix_hit(&self) -> usize {
        self.last_batch_prefix_hits.last().copied().unwrap_or(0)
    }

    /// Per-slot cached prefix lengths reused by the most recent `prefill_ragged_slots` call.
    pub fn last_batch_prefix_hits(&self) -> &[usize] {
        &self.last_batch_prefix_hits
    }

    /// Drop the single-sequence bookkeeping: a concurrent-slot pass overwrites region 0 and the
    /// state slots, so the c=1 path must not restore a cached prefix from them.
    fn clear_sequence_bookkeeping(&mut self) {
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.gpu_mtp_kv_tokens.clear();
        self.gpu_df2_kv_tokens.clear();
        self.mtp_kv_len = 0;
        self.mrope_delta = 0;
        self.live_bank_idx = None;
        self.live_restored_len = 0;
        self.clear_restored_exact();
        self.clear_pending_live_anchors();
    }

    /// Zero sequence `slot` (`0..n_conc_slots`) live recurrent state and forget its active prompt
    /// history. Leaves `i_kv_cache` / `i_idx_pool` / `i_idx_raw` in region `slot + 1` and
    /// `slot_prefix_snaps[slot]` intact so the immediately following `prefill_ragged_slots` can
    /// reuse a strict proper prefix hit.
    pub fn reset_seq_slot(&mut self, gpu: &Gpu, slot: usize) -> Result<()> {
        if self.n_conc_slots == 0 {
            return Ok(());
        }
        if slot >= self.n_conc_slots {
            bail!("reset_seq_slot slot={slot} >= n_conc_slots={}", self.n_conc_slots);
        }
        self.reset_region_state(gpu, slot + 1)?;
        self.slot_hist[slot].clear();
        self.clear_sequence_bookkeeping();
        Ok(())
    }

    /// Prefill each `(slot, prompt)` into its own KV/index region and return each slot's first
    /// greedy token. Prompts run one at a time through region 0, reusing `slot_prefix_snaps[slot]`
    /// when `ids` strictly extends the slot's cached prompt, then syncing the new slice to `slot + 1`.
    pub fn prefill_ragged_slots(&mut self, gpu: &Gpu, reqs: &[(usize, &[u32])]) -> Result<Vec<u32>> {
        if self.n_conc_slots == 0 {
            bail!("prefill_ragged_slots requires --slots > 1");
        }
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let nq_trunk = self.cfg.n_qsa_layers() as u64;
        let (_, _, raw_reg) = self.region_bytes();
        let idx_hd_bytes = self.cfg.idx_head_dim as u64 * 2;
        let ring_layer_bytes = 4096 * idx_hd_bytes;
        let tail_layer_bytes = 4 * idx_hd_bytes;

        let mut out = Vec::with_capacity(reqs.len());
        self.last_batch_prefix_hits.clear();
        self.last_batch_prefix_hits.reserve(reqs.len());
        for &(slot, ids) in reqs {
            if slot >= self.n_conc_slots {
                bail!("prefill_ragged_slots slot={slot} >= n_conc_slots={}", self.n_conc_slots);
            }
            if ids.is_empty() {
                bail!("prefill_ragged_slots: empty prompt for slot {slot}");
            }
            let region = slot + 1;
            // Clear the snapshot tag BEFORE mutating GPU buffers so an error/cancel mid-prefill
            // never leaves a stale tag pointing to overwritten KV/state.
            let hit_cached: Option<(Vec<u32>, usize, usize, usize, usize, u64)> =
                self.slot_prefix_snaps.get_mut(slot).and_then(|snap| {
                    let prev = std::mem::take(&mut snap.tokens);
                    if prev.len() >= Q4_BATCH_PREFIX_MIN && ids.len() > prev.len() && ids.starts_with(&prev) {
                        Some((prev, snap.i_gdn, snap.i_gconv, snap.i_pconv, snap.i_idx_tail, snap.tail_base as u64))
                    } else {
                        None
                    }
                });

            let saved_live = self.live_slot;
            self.clear_sequence_bookkeeping();
            let pos0 = if let Some((cached, i_gdn, i_gconv, i_pconv, i_idx_tail, tail_base)) = hit_cached {
                let n = cached.len();
                let mut items = Vec::with_capacity((nq_trunk as usize) * 3 + 3);
                self.push_region_range_copy(&mut items, region, 0, 0, n);
                let raw_buf = &self.keep[self.i_idx_raw];
                let tail_buf = &self.keep[i_idx_tail];
                for l in 0..nq_trunk {
                    items.push(Item::Copy(
                        tail_buf,
                        l * tail_layer_bytes,
                        raw_buf,
                        l * ring_layer_bytes + tail_base * idx_hd_bytes,
                        tail_layer_bytes,
                    ));
                }
                items.push(Item::Copy(
                    &self.keep[i_gdn],
                    0,
                    &self.keep[self.i_gdn_state],
                    (region * self.gdn_state_bytes) as u64,
                    self.gdn_state_bytes as u64,
                ));
                items.push(Item::Copy(
                    &self.keep[i_gconv],
                    0,
                    &self.keep[self.i_gdn_conv],
                    (region * self.gdn_conv_bytes) as u64,
                    self.gdn_conv_bytes as u64,
                ));
                items.push(Item::Copy(
                    &self.keep[i_pconv],
                    0,
                    &self.keep[self.i_ple_conv],
                    (region * self.ple_conv_bytes) as u64,
                    self.ple_conv_bytes as u64,
                ));
                gpu.run_items(&items, 1)?;
                self.tok_hist = cached.clone();
                self.gpu_kv_tokens = cached;
                n
            } else {
                self.reset_region_state(gpu, region)?;
                0
            };

            self.live_slot = region;
            let suffix = &ids[pos0..];
            let res: Result<u32> = if self.prefill.is_some() && suffix.len() >= 8 {
                self.prefill_fast_ex(gpu, suffix, false, true, false, None).map(|(p, _)| p)
            } else {
                let mut pred = 0u32;
                let mut err = None;
                for (i, &tok) in suffix.iter().enumerate() {
                    match self.step(gpu, tok, (pos0 + i) as u32) {
                        Ok((p, _)) => pred = p,
                        Err(e) => {
                            err = Some(e);
                            break;
                        }
                    }
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(pred),
                }
            };
            self.live_slot = saved_live;
            let pred = res?;

            // Sync only the newly prefilled KV/pool slice + aligned 4-row raw indexer tail to `region`,
            // and snapshot post-prefill recurrent/idx-tail state in one submission.
            let end = ids.len();
            let tail_base = ((end & !3) & 4095) as u64;
            let save_snap = end >= Q4_BATCH_PREFIX_MIN && slot < self.slot_prefix_snaps.len();
            let mut items = Vec::with_capacity((nq_trunk as usize) * 4 + 3);
            self.push_region_range_copy(&mut items, 0, region, pos0, end);
            let raw_buf = &self.keep[self.i_idx_raw];
            let dst_raw_reg = region as u64 * raw_reg;
            for l in 0..nq_trunk {
                let src_off = l * ring_layer_bytes + tail_base * idx_hd_bytes;
                items.push(Item::Copy(raw_buf, src_off, raw_buf, dst_raw_reg + src_off, tail_layer_bytes));
            }
            if save_snap {
                let snap = &self.slot_prefix_snaps[slot];
                let tail_buf = &self.keep[snap.i_idx_tail];
                for l in 0..nq_trunk {
                    let src_off = l * ring_layer_bytes + tail_base * idx_hd_bytes;
                    items.push(Item::Copy(raw_buf, src_off, tail_buf, l * tail_layer_bytes, tail_layer_bytes));
                }
                items.push(Item::Copy(
                    &self.keep[self.i_gdn_state],
                    (region * self.gdn_state_bytes) as u64,
                    &self.keep[snap.i_gdn],
                    0,
                    self.gdn_state_bytes as u64,
                ));
                items.push(Item::Copy(
                    &self.keep[self.i_gdn_conv],
                    (region * self.gdn_conv_bytes) as u64,
                    &self.keep[snap.i_gconv],
                    0,
                    self.gdn_conv_bytes as u64,
                ));
                items.push(Item::Copy(
                    &self.keep[self.i_ple_conv],
                    (region * self.ple_conv_bytes) as u64,
                    &self.keep[snap.i_pconv],
                    0,
                    self.ple_conv_bytes as u64,
                ));
            }
            gpu.run_items(&items, 1)?;
            if save_snap {
                let snap = &mut self.slot_prefix_snaps[slot];
                snap.tail_base = tail_base as u32;
                snap.tokens = ids.to_vec();
            }
            self.last_batch_prefix_hits.push(pos0);
            self.slot_hist[slot] = ids.to_vec();
            self.clear_sequence_bookkeeping();
            out.push(pred);
        }
        Ok(out)
    }

    /// Batched greedy decode: feed `toks[m]` at `positions[m]` in `slot_ids[m]` as one `M = B` trunk
    /// pass with a multislot frame (per-row position and sequence slot). Returns the next token per row.
    pub fn step_decode_slots(
        &mut self,
        gpu: &Gpu,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
    ) -> Result<Vec<u32>> {
        const RMODE_MULTISLOT: u32 = 0x0400_0000;
        if self.n_conc_slots == 0 {
            bail!("step_decode_slots requires --slots > 1");
        }
        let b = slot_ids.len();
        if toks.len() != b || positions.len() != b {
            bail!("step_decode_slots: slot/tok/pos length mismatch ({b}/{}/{} )", toks.len(), positions.len());
        }
        if b == 0 || b > self.batch_m.min(8) {
            bail!("step_decode_slots expected 1..={} rows, got {b}", self.batch_m.min(8));
        }
        for m in 0..b {
            if slot_ids[m] >= self.n_conc_slots {
                bail!("step_decode_slots row {m}: slot {} >= n_conc_slots {}", slot_ids[m], self.n_conc_slots);
            }
            if positions[m] >= self.ctx as usize {
                bail!("step_decode_slots row {m}: pos {} exceeds ctx {}", positions[m], self.ctx);
            }
        }
        // Pick the smallest recorded trunk graph that fits the active rows: the M=8 graph costs
        // twice the compute of M=4 for three rows, and a lone trailing slot runs at M=1 speed.
        let m_graph = if b <= 1 {
            1
        } else if b <= 2 && self.cmd_m2.is_some() {
            2
        } else if b <= 4 && self.cmd_m4.is_some() {
            4
        } else if b <= 8 && self.cmd_m8.is_some() {
            8
        } else {
            anyhow::ensure!(self.cmd_batch.is_some(), "step_decode_slots requires a batched graph (batch_m > 1)");
            anyhow::ensure!(self.batch_m <= 8, "step_decode_slots requires cmd_m8 when batch_m > 8 (got {})", self.batch_m);
            self.batch_m
        };
        let e = self.cfg.n_embd as usize;
        let hc = self.cfg.hc_mult as usize;
        let hc_dim = self.cfg.hc_dim() as usize;
        // Stage token embeddings for the active rows (padding rows repeat the last row).
        self.scratch_res_in.resize(m_graph * hc_dim, 0.0);
        let mut emb = [0.0f32; 4096];
        let mut emb_heap = Vec::new();
        let emb_sl: &mut [f32] = if e <= emb.len() { &mut emb[..e] } else { emb_heap.resize(e, 0.0); &mut emb_heap[..] };
        for m in 0..m_graph {
            let tok = toks[m.min(b - 1)];
            let row = &self.emb_bytes.as_bytes()[tok as usize * self.emb_row_bytes..(tok as usize + 1) * self.emb_row_bytes];
            dequant_row(self.emb_canon, row, emb_sl);
            if self.emb_scale != 1.0 { for v in emb_sl.iter_mut() { *v *= self.emb_scale; } }
            for s in 0..hc {
                let dst = (m * hc + s) * e;
                self.scratch_res_in[dst..dst + e].copy_from_slice(emb_sl);
            }
        }
        gpu.write_buf(&self.keep[self.i_res_hc], bytemuck::cast_slice(&self.scratch_res_in))?;
        // PLE rows: each row looks up its own slot's preceding tokens.
        if self.ple_table.is_some() {
            let n_heads = self.cfg.ple_n_heads as usize;
            let mut all_rows = Vec::with_capacity(b * n_heads);
            for m in 0..b {
                let hist = &self.slot_hist[slot_ids[m]];
                let pre = &hist[hist.len().saturating_sub(2)..];
                all_rows.extend_from_slice(&self.cfg.ple_row_indices(toks[m], pre));
            }
            // Pads the graph rows beyond `b` with the last active row.
            self.gather_and_upload_ple(gpu, &all_rows, m_graph, b)?;
        }
        // Multislot frame: `frame[6]` = RMODE_MULTISLOT | active rows; per-row position and region id.
        let mut frame = [0u32; 32];
        frame[2] = self.n_state_slots as u32;
        frame[6] = RMODE_MULTISLOT | b as u32;
        frame[13] = self.ms_strides[0];
        frame[14] = self.ms_strides[1];
        frame[15] = self.ms_strides[2];
        for m in 0..b {
            frame[16 + m] = positions[m] as u32;
            frame[24 + m] = (slot_ids[m] + 1) as u32;
        }
        for m in b..m_graph.min(8).max(b) {
            frame[16 + m] = 0;
            frame[24 + m] = (slot_ids[0] + 1) as u32;
        }
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        let cmd: &RecordedCmd = match m_graph {
            1 => &self.cmd_m1,
            2 if self.cmd_m2.is_some() => self.cmd_m2.as_ref().unwrap(),
            4 if self.cmd_m4.is_some() => self.cmd_m4.as_ref().unwrap(),
            8 if self.cmd_m8.is_some() => self.cmd_m8.as_ref().unwrap(),
            _ => self.cmd_batch.as_ref().unwrap(),
        };
        if self.moe_streamer.is_some() {
            let dummy_ptr = cmd as *const RecordedCmd;
            // SAFETY: `submit_trunk_m` does not read `resident_cmd` when `moe_streamer.is_some()`.
            self.submit_trunk_m(gpu, m_graph, m_graph, unsafe { &*dummy_ptr })?;
        } else {
            gpu.submit_recorded(cmd)?;
        }
        let mut out = vec![0u32; m_graph];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out))?;
        for m in 0..b {
            self.slot_hist[slot_ids[m]].push(toks[m]);
        }
        out.truncate(b);
        Ok(out)
    }

    fn banked(&self) -> bool {
        !self.attn_banks.is_empty()
    }

    fn next_tick(&mut self) -> u64 {
        self.cache_tick = self.cache_tick.wrapping_add(1);
        self.cache_tick
    }

    fn has_restored_exact(&self) -> bool {
        self.restored_exact_pred.is_some()
            && (self.restored_exact_has_res || self.restored_exact_logits.is_some())
            && !self.tok_hist.is_empty()
    }

    fn take_restored_exact(&mut self) -> Option<(u32, bool, Option<Vec<f32>>)> {
        let has_res = std::mem::replace(&mut self.restored_exact_has_res, false);
        let opt_l = self.restored_exact_logits.take();
        match self.restored_exact_pred.take() {
            Some(p) if (has_res || opt_l.is_some()) && !self.tok_hist.is_empty() => Some((p, has_res, opt_l)),
            _ => None,
        }
    }

    fn materialize_restored_logits(&self, gpu: &Gpu, opt_logits: Option<Vec<f32>>) -> Result<Vec<f32>> {
        if let Some(v) = opt_logits {
            return Ok(v);
        }
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        let _ = gpu.submit_recorded(&self.cmd_out_logits_m1)?;
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
        Ok(logits)
    }

    fn clear_restored_exact(&mut self) {
        self.restored_exact_pred = None;
        self.restored_exact_has_res = false;
        self.restored_exact_logits = None;
    }

    fn capture_m1_exact_logits(&self, gpu: &Gpu, already_read: Option<&[f32]>) -> Result<Option<Vec<f32>>> {
        if let Some(lo) = already_read {
            if lo.len() >= self.cfg.vocab_size as usize {
                return Ok(Some(lo[..self.cfg.vocab_size as usize].to_vec()));
            }
        }
        if self.cmd_lm_full_m1.is_none() {
            let mut v = vec![0.0f32; self.cfg.vocab_size as usize];
            gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut v))?;
            return Ok(Some(v));
        }
        Ok(None)
    }

    /// Token rows per layer in the live KV cache and index pool (the kernels' `ctx_aligned`).
    fn ctx_rows(&self) -> usize {
        (self.ctx as usize).next_multiple_of(4).max(64)
    }

    /// Bytes all history banks would take at full context (upstream's allocation).
    pub fn full_bank_bytes(&self) -> u64 {
        self.attn_banks.len() as u64 * (self.keep[self.i_kv_cache].size + self.keep[self.i_idx_pool].size)
    }

    /// Bytes the history banks hold now.
    pub fn history_bank_bytes(&self) -> u64 {
        self.attn_banks.iter().map(|b| b.kv.size + b.pool.size).sum()
    }

    /// Grow bank `bi` so it can hold `need` rows of the running prompt, `keep` of which it holds already and `from` of
    /// which the caller need not copy. Returns how many it still need not copy.
    ///
    /// The live cache holds the whole prompt, so the old storage goes first and the answer is 0: old and new are never
    /// held at once. Until the caller has copied, the bank has no tokens, so its anchors (kept: they are valid again after
    /// the copy) match nothing. Only where MTP rows of the bank are missing from the live cache are its rows copied over
    /// (all QSA layers, completed index-pool blocks) while both exist.
    ///
    /// On an error a bank that had to give up its storage is left empty.
    fn grow_bank(&mut self, gpu: &Gpu, bi: usize, need: usize, keep: usize, from: usize) -> Result<usize> {
        if need <= self.attn_banks[bi].cap {
            return Ok(from);
        }
        let new_cap = grown_bank_capacity(need, self.ctx_rows());
        let (kv_b, pool_b) = self.bank_bytes(new_cap);
        let live_mtp = prefix_cache::longest_common_prefix(&self.gpu_mtp_kv_tokens, &self.tok_hist);
        let from_live = from == 0 || self.attn_banks[bi].mtp_kv_len.min(keep) <= live_mtp;
        self.check_bank_fits(gpu, bi, kv_b + pool_b, from_live)?;
        if !from_live {
            self.empty_other_banks(gpu, bi, kv_b + pool_b)?;
            let (kv, pool) = self.copy_bank(gpu, bi, new_cap, from)?;
            self.replace_bank_storage(gpu, bi, kv, pool, new_cap);
            return Ok(from);
        }
        self.free_bank_storage(gpu, bi)?;
        let b = &mut self.attn_banks[bi];
        b.tokens.clear();
        b.mtp_kv_len = b.mtp_kv_len.min(keep);
        let grown = self.empty_other_banks(gpu, bi, kv_b + pool_b).and_then(|()| alloc_bank(gpu, kv_b, pool_b));
        match grown {
            Ok((kv, pool)) => {
                self.replace_bank_storage(gpu, bi, kv, pool, new_cap);
                Ok(0)
            }
            Err(e) => {
                self.forget_bank(bi);
                Err(e)
            }
        }
    }

    /// (kv, pool) bytes of a bank of `cap` rows.
    fn bank_bytes(&self, cap: usize) -> (u64, u64) {
        bank_storage_bytes(self.keep[self.i_kv_cache].size, self.keep[self.i_idx_pool].size, self.ctx_rows(), cap)
    }

    /// New storage of `new_cap` rows for bank `bi`, with its first `rows` rows copied in.
    fn copy_bank(&self, gpu: &Gpu, bi: usize, new_cap: usize, rows: usize) -> Result<(Buf, Buf)> {
        let old = &self.attn_banks[bi];
        let old_cap = old.cap;
        let (kv_b, pool_b) = self.bank_bytes(new_cap);
        let (kv, pool) = alloc_bank(gpu, kv_b, pool_b)?;
        let rows = rows.min(old.tokens.len()).min(old_cap);
        if rows > 0 {
            let idx_bytes = self.cfg.idx_head_dim as u64 * 2;
            let mut items = Vec::with_capacity(2 * self.n_qsa_total);
            for layer in 0..self.n_qsa_total as u64 {
                items.push(Item::Copy(
                    &old.kv,
                    layer * old_cap as u64 * self.kv_token_bytes,
                    &kv,
                    layer * new_cap as u64 * self.kv_token_bytes,
                    rows as u64 * self.kv_token_bytes,
                ));
                let blocks = (rows / 4) as u64;
                if blocks > 0 {
                    items.push(Item::Copy(
                        &old.pool,
                        layer * (old_cap as u64 / 4) * idx_bytes,
                        &pool,
                        layer * (new_cap as u64 / 4) * idx_bytes,
                        blocks * idx_bytes,
                    ));
                }
            }
            if let Err(e) = gpu.run_items(&items, 1) {
                gpu.allocated.fetch_sub(kv_b + pool_b, std::sync::atomic::Ordering::Relaxed);
                return Err(e);
            }
        }
        Ok((kv, pool))
    }

    /// Bank storage is only ever used by copies that `run_items` waits for, so it can go at once.
    fn replace_bank_storage(&mut self, gpu: &Gpu, bi: usize, kv: Buf, pool: Buf, cap: usize) {
        // Drop any cached lane recordings referencing the old bank storage before releasing `kv`/`pool`.
        #[cfg(target_os = "macos")]
        if let Some(l) = self.lanes.as_mut() {
            l.drop_bank_recordings(bi);
        }
        let b = &mut self.attn_banks[bi];
        gpu.allocated.fetch_sub(b.kv.size + b.pool.size, std::sync::atomic::Ordering::Relaxed);
        b.kv = kv;
        b.pool = pool;
        b.cap = cap;
    }

    /// Leave bank `bi` the least storage a bank can have. The caller sees to its tokens and anchors.
    fn free_bank_storage(&mut self, gpu: &Gpu, bi: usize) -> Result<()> {
        if self.attn_banks[bi].cap > MIN_BANK_ROWS {
            let (kv_b, pool_b) = self.bank_bytes(MIN_BANK_ROWS);
            let (kv, pool) = alloc_bank(gpu, kv_b, pool_b)?;
            self.replace_bank_storage(gpu, bi, kv, pool, MIN_BANK_ROWS);
        }
        Ok(())
    }

    /// Mark bank `bi` empty and drop its anchors.
    fn forget_bank(&mut self, bi: usize) {
        let b = &mut self.attn_banks[bi];
        b.tokens.clear();
        (b.mtp_kv_len, b.last_prompt_len, b.last_used_tick) = (0, 0, 0);
        #[cfg(target_os = "macos")]
        {
            b.shortlist_epoch = 0;
            b.shortlist_observed_len = 0;
        }
        for a in self.prefix_slots.iter_mut().filter(|a| a.bank == AnchorBank::Bank(bi)) {
            a.tokens.clear();
            a.bank = AnchorBank::Unbanked;
            a.park = Default::default();
            a.has_res_end = false;
            a.exact_pred = None;
            a.exact_logits = None;
        }
    }

    /// `gpu.allocated` that growing banks may not pass, if there is a limit.
    fn bank_cap(&self, gpu: &Gpu) -> Option<u64> {
        self.bank_cap_bytes.or_else(|| roomy_mac(gpu).then(|| cache_cap(gpu.device_local_heap_bytes())))
    }

    /// Whether emptying bank `i` helps bank `bi` grow.
    fn can_empty_bank(&self, i: usize, bi: usize) -> bool {
        i != bi && self.attn_banks[i].cap > self.attn_banks[i].empty_cap && !self.pinned_bank(i)
    }

    /// Capacity available from other banks after returning each to its own eviction floor.
    fn reclaimable_bank_bytes(&self, bi: usize) -> u64 {
        self.attn_banks.iter().enumerate()
            .filter(|&(i, _)| self.can_empty_bank(i, bi))
            .map(|(_, b)| {
                let (kv, pool) = self.bank_bytes(b.empty_cap);
                b.kv.size + b.pool.size - (kv + pool)
            })
            .sum()
    }

    /// Fails if `bytes` of new storage for bank `bi` would pass the cap even with every other bank emptied and its old
    /// storage gone. Called before anything is given up, so then all banks stay as they are and the prompt is not saved.
    fn check_bank_fits(&self, gpu: &Gpu, bi: usize, bytes: u64, old_goes_first: bool) -> Result<()> {
        let Some(cap) = self.bank_cap(gpu) else { return Ok(()) };
        let b = &self.attn_banks[bi];
        let freed = b.kv.size + b.pool.size + self.reclaimable_bank_bytes(bi);
        let stub = if old_goes_first {
            let (kv_b, pool_b) = self.bank_bytes(MIN_BANK_ROWS);
            kv_b + pool_b
        } else {
            0
        };
        if gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) + bytes + stub > cap + freed {
            bail!("{} MiB more would pass the GPU memory cap", bytes >> 20);
        }
        Ok(())
    }

    /// Keep under the cap while bank `bi` gets `bytes` of new storage: empty the least recently used other banks until it
    /// fits, or there are none left. What remains then is the old storage of `bi`, if that is still there.
    fn empty_other_banks(&mut self, gpu: &Gpu, bi: usize, bytes: u64) -> Result<()> {
        let Some(cap) = self.bank_cap(gpu) else { return Ok(()) };
        while gpu.allocated.load(std::sync::atomic::Ordering::Relaxed) + bytes > cap {
            let victim = (0..self.attn_banks.len())
                .filter(|&i| self.can_empty_bank(i, bi))
                .min_by_key(|&i| (Some(i) == self.live_bank_idx, self.attn_banks[i].last_used_tick));
            let Some(i) = victim else { break };
            let small = self.attn_banks[i].empty_cap;
            let (kv_b, pool_b) = self.bank_bytes(small);
            let (kv, pool) = alloc_bank(gpu, kv_b, pool_b)?;
            self.replace_bank_storage(gpu, i, kv, pool, small);
            self.forget_bank(i);
        }
        Ok(())
    }

    /// Cap on `gpu.allocated` for the prompt cache, in place of the one derived from the working set.
    pub fn set_bank_cap_bytes(&mut self, cap: Option<u64>) {
        self.bank_cap_bytes = cap;
    }

    fn copy_attention_range<'a>(
        &'a self,
        bank: &'a AttentionBank,
        start_tok: usize,
        end_tok: usize,
        save: bool,
        items: &mut Vec<Item<'a>>,
    ) {
        if end_tok <= start_tok {
            return;
        }
        // Layer-major buffers: copy only `[start_tok..end_tok]` KV rows and `[start_tok/4..end_tok/4]`
        // completed 4-token index-pool blocks (incomplete `< 4` tail lives in `i_idx_tail` -> `i_idx_raw`!).
        debug_assert!(end_tok <= bank.cap, "bank holds {} rows, copy needs {end_tok}", bank.cap);
        let idx_bytes = self.cfg.idx_head_dim as u64 * 2;
        let live_stride = self.ctx_rows() as u64 * self.kv_token_bytes;
        let bank_stride = bank.cap as u64 * self.kv_token_bytes;
        let kv_off0 = start_tok as u64 * self.kv_token_bytes;
        let kv_bytes = (end_tok - start_tok) as u64 * self.kv_token_bytes;
        if kv_bytes > 0 {
            for layer in 0..self.n_qsa_total as u64 {
                let (live_off, bank_off) = (layer * live_stride + kv_off0, layer * bank_stride + kv_off0);
                items.push(if save {
                    Item::Copy(&self.keep[self.i_kv_cache], live_off, &bank.kv, bank_off, kv_bytes)
                } else {
                    Item::Copy(&bank.kv, bank_off, &self.keep[self.i_kv_cache], live_off, kv_bytes)
                });
            }
        }
        let pool_b0 = (start_tok / 4) as u64;
        let pool_b1 = (end_tok / 4) as u64;
        if pool_b1 > pool_b0 {
            let live_pool_stride = (self.ctx_rows() as u64 / 4) * idx_bytes;
            let bank_pool_stride = (bank.cap as u64 / 4) * idx_bytes;
            let pool_off0 = pool_b0 * idx_bytes;
            let pool_bytes = (pool_b1 - pool_b0) * idx_bytes;
            for layer in 0..self.n_qsa_total as u64 {
                let (live_off, bank_off) = (layer * live_pool_stride + pool_off0, layer * bank_pool_stride + pool_off0);
                items.push(if save {
                    Item::Copy(&self.keep[self.i_idx_pool], live_off, &bank.pool, bank_off, pool_bytes)
                } else {
                    Item::Copy(&bank.pool, bank_off, &self.keep[self.i_idx_pool], live_off, pool_bytes)
                });
            }
        }
    }

    fn reset_live(&mut self, gpu: &Gpu) -> Result<()> {
        if let Some(ref mut ple) = self.ple_table {
            ple.finish_prefetch();
        }
        // Zero all recurrent state slots (live + speculative ring if active) and MTP prev_h seed.
        gpu.write_buf(&self.keep[self.i_gdn_state], &vec![0u8; self.n_state_slots * self.gdn_state_bytes])?;
        gpu.write_buf(&self.keep[self.i_gdn_conv], &vec![0u8; self.n_state_slots * self.gdn_conv_bytes])?;
        gpu.write_buf(&self.keep[self.i_ple_conv], &vec![0u8; self.n_state_slots * self.ple_conv_bytes])?;
        if self.has_mtp {
            gpu.write_buf(&self.keep[self.i_mtp_h_in], &vec![0u8; self.cfg.hc_dim() as usize * 4])?;
        }
        self.live_slot = 0;
        self.tok_hist.clear();
        self.gpu_kv_tokens.clear();
        self.gpu_mtp_kv_tokens.clear();
        self.mtp_kv_len = 0;
        self.mrope_delta = 0;
        self.ple_io_secs = 0.0;
        self.last_prefix_hit = 0;
        self.live_bank_idx = None;
        self.live_restored_len = 0;
        self.clear_restored_exact();
        self.clear_pending_live_anchors();
        self.clear_ephemeral_anchors();
        self.gpu_df2_kv_tokens.clear();
        self.df2_from = 0;
        if let Some(ref df2) = self.dflash2 {
            df2.reset_state(gpu)?;
        }

        Ok(())
    }

    /// Drop mid-prefill anchors whose attention KV was never bound to a bank (`PendingLive`).
    /// They are unusable by `best_prefix_with_report` (the lookup arm rejects them), and the only
    /// producer that can make them restorable is `save_prefix_ckpt_exact`'s binding loop, so any
    /// that survive an abort/sweep are strandable slot occupants.
    fn clear_pending_live_anchors(&mut self) {
        for ps in &mut self.prefix_slots {
            if ps.bank == AnchorBank::PendingLive {
                ps.tokens.clear();
                ps.bank = AnchorBank::Unbanked;
                ps.has_res_end = false;
                ps.exact_pred = None;
                ps.exact_logits = None;
            }
        }
    }

    /// Drop ephemeral (live-only, one-off) anchors when the live arena they were validated
    /// against is reset, so a decision state never outlives its request.
    fn clear_ephemeral_anchors(&mut self) {
        clear_ephemeral_slots(&mut self.prefix_slots);
    }

    fn record_df2_kv_written(&mut self, pos0: usize, toks: &[u32]) {
        self.record_df2_kv_written_from(pos0, toks, 0);
    }

    /// `toks` went through the target at `pos0`, but the drafter was fed only those from index `skipped` on.
    fn record_df2_kv_written_from(&mut self, pos0: usize, toks: &[u32], skipped: usize) {
        self.truncate_df2_kv(pos0);
        if self.gpu_df2_kv_tokens.len() == pos0 {
            self.gpu_df2_kv_tokens.extend_from_slice(toks);
            if skipped > 0 {
                self.df2_from = pos0 + skipped;
            }
        }
    }

    /// Rows past `len` go, and so do the older ones whose ring slots they took.
    fn truncate_df2_kv(&mut self, len: usize) {
        let end = self.gpu_df2_kv_tokens.len();
        if end > len {
            let win = self.dflash2.as_ref().map_or(0, |d| d.cfg.sliding_window);
            self.df2_from = self.df2_from.max(end.saturating_sub(win)).min(len);
            self.gpu_df2_kv_tokens.truncate(len);
        }
    }

    /// `PrefixSlot::df2_from` for an anchor saved now, at `len`.
    fn df2_from_at(&self, len: usize) -> usize {
        let live = self.dflash2.is_some()
            && self.gpu_df2_kv_tokens.len() >= len
            && self.gpu_df2_kv_tokens[..len] == self.tok_hist[..len];
        if live { self.df2_from.min(len) } else { len }
    }

    fn record_kv_written(&mut self, pos0: usize, toks: &[u32], with_mtp: bool) {
        if self.gpu_kv_tokens.len() > pos0 {
            self.gpu_kv_tokens.truncate(pos0);
        }
        if self.gpu_kv_tokens.len() == pos0 {
            self.gpu_kv_tokens.extend_from_slice(toks);
        }
        if with_mtp {
            if self.gpu_mtp_kv_tokens.len() > pos0 {
                self.gpu_mtp_kv_tokens.truncate(pos0);
            }
            if self.gpu_mtp_kv_tokens.len() == pos0 {
                self.gpu_mtp_kv_tokens.extend_from_slice(toks);
            }
        } else if self.gpu_mtp_kv_tokens.len() > pos0 {
            // Keep any prefix of `gpu_mtp_kv_tokens[pos0..]` that already matches `toks`
            // (MTP draft writes `pos0` before trunk verify records `[pos0..pos0+k]`).
            let keep = pos0 + prefix_cache::longest_common_prefix(&self.gpu_mtp_kv_tokens[pos0..], toks);
            self.gpu_mtp_kv_tokens.truncate(keep);
        }
    }

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.prompt_hints = hints;
    }

    pub fn last_prefix_report(&self) -> &prefix_cache::PrefixReport {
        &self.last_prefix_report
    }

    fn choose_anchor_slot(
        &mut self,
        target_bank: AnchorBank,
        len: usize,
        kind: prefix_cache::AnchorKind,
        worth: usize,
        bank_plan: Option<(usize, usize)>,
    ) -> Option<usize> {
        use prefix_cache::AnchorKind;
        if let Some(i) = self.prefix_slots.iter().position(|s| {
            s.bank == target_bank && s.tokens.len() == len && s.tokens[..] == self.tok_hist[..len]
        }) {
            return (!self.prefix_slots[i].park.held()).then_some(i);
        }
        let max_pinned = if self.prefix_slots.len() >= 6 {
            2
        } else if self.prefix_slots.len() >= 2 {
            1
        } else {
            0
        };
        if kind == AnchorKind::PinnedBase {
            if max_pinned == 0 {
                return None;
            }
            let pinned_cnt = self
                .prefix_slots
                .iter()
                .filter(|s| !s.tokens.is_empty() && s.kind == AnchorKind::PinnedBase)
                .count();
            if pinned_cnt >= max_pinned {
                if let Some(i) = self
                    .prefix_slots
                    .iter()
                    .position(|s| !s.park.held() && !s.tokens.is_empty() && s.bank == AnchorBank::Ephemeral)
                {
                    return Some(i);
                }
                return self
                    .prefix_slots
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| !s.park.held() && !s.tokens.is_empty() && s.kind == AnchorKind::PinnedBase)
                    .min_by_key(|(_, s)| s.last_used_tick)
                    .map(|(i, _)| i);
            }
        }
        if let Some(i) = self.prefix_slots.iter().position(|s| s.tokens.is_empty()) {
            return Some(i);
        }
        if let Some((bi, sync_from)) = bank_plan {
            if sync_from < len {
                if let Some(i) = self.prefix_slots.iter().position(|s| {
                    !s.park.held() && !s.tokens.is_empty() && s.bank == AnchorBank::Bank(bi) && s.tokens.len() > sync_from
                }) {
                    return Some(i);
                }
            }
        }
        // 3c. Prefer a `PendingLive` slot that this save's binding loop is guaranteed to clear
        //     (its tokens are not a prefix of `tok_hist[..len]`): reusing it costs no live anchor.
        if bank_plan.is_some() {
            if let Some(i) = self.prefix_slots.iter().position(|s| {
                if s.bank != AnchorBank::PendingLive || s.tokens.is_empty() {
                    return false;
                }
                let al = s.tokens.len();
                !(al <= len && al <= self.tok_hist.len() && self.tok_hist[..al] == s.tokens[..])
            }) {
                return Some(i);
            }
        }

        // 3d. Reclaim an ephemeral (one-off) slot before evicting any persistent anchor: its KV
        //     never entered `attn_banks`, so reclaiming it costs no conversation history.
        if let Some(i) = self
            .prefix_slots
            .iter()
            .position(|s| !s.park.held() && !s.tokens.is_empty() && s.bank == AnchorBank::Ephemeral)
        {
            return Some(i);
        }

        // 4. Evict the anchor whose loss costs the fewest tokens of prefill, from the lowest rank there is:
        //    0  chunk ends and spares, except each history's last chunk end, and known places that save little;
        //    1  that last chunk end, known places that save much, and each bank's latest turn end, however short the
        //       reply was, as its chat probably goes on there;
        //    2  each bank's latest prompt end, least recently used first, and only for a prompt end or system prompt.
        //    A turn end never replaces a known place worth more, and a spare replaces nothing.
        let new_cost = worth * (len - self.covered_len(target_bank, &self.tok_hist[..len]));
        // When turn-end `GenEnd` binds a deferred `PendingLive` `PromptEnd` for this same turn, that
        // pending `PromptEnd` already supersedes the target bank's previous `PromptEnd` so `GenEnd`
        // reclaims the stale `PromptEnd` instead of evicting the bank's near-end `SPARE` anchor.
        let has_pending_pe = kind == AnchorKind::GenEnd
            && bank_plan.is_some()
            && self.prefix_slots.iter().any(|a| {
                a.bank == AnchorBank::PendingLive
                    && a.kind == AnchorKind::PromptEnd
                    && !a.tokens.is_empty()
                    && a.tokens.len() <= len
                    && a.tokens.len() <= self.tok_hist.len()
                    && self.tok_hist[..a.tokens.len()] == a.tokens[..]
            });
        let superseded = bank_plan
            .filter(|_| kind == AnchorKind::PromptEnd || has_pending_pe)
            .map(|(bi, _)| AnchorBank::Bank(bi));
        (0..self.prefix_slots.len())
            .filter_map(|i| {
                let s = &self.prefix_slots[i];
                // Never pick an in-flight turn's deferred `PendingLive` `PromptEnd` as an eviction victim:
                // `save_prefix_ckpt_exact_inner` refuses to overwrite it anyway, and ranking it at
                // rank 0 lets it undercut a superseded bank `PromptEnd` and silently drop `GenEnd`.
                if s.bank == AnchorBank::PendingLive && s.kind == AnchorKind::PromptEnd {
                    return None;
                }
                let cost = self.anchor_cost(i);
                let known = s.worth == KNOWN;
                let superseded_pe = Some(s.bank) == superseded && self.is_bank_tip(i, AnchorKind::PromptEnd);
                let rank = if !superseded_pe && self.is_bank_tip(i, AnchorKind::PromptEnd) {
                    2
                } else if superseded_pe && has_pending_pe {
                    0
                } else if known && cost >= KNOWN * MIN_SPLIT_GAIN
                    || s.kind == AnchorKind::GenEnd && self.is_bank_tip(i, AnchorKind::GenEnd)
                    // A chunk end saved now is the last one of the running prompt.
                    || s.worth == GUESS && self.is_last_chunk_end(i) && !(worth == GUESS && s.bank == target_bank)
                {
                    1
                } else {
                    0
                };
                // Keep a live bank's (or in-flight prompt's) near-end spare ahead of stale rank-0 middle chunk ends
                // so a new chat over the same long document resumes near the end even after a follow-up turn.
                let spare_keep = rank == 0
                    && s.worth == SPARE
                    && matches!(s.bank, AnchorBank::Bank(_) | AnchorBank::PendingLive);
                let allowed = match kind {
                    AnchorKind::PinnedBase => true,
                    _ if s.kind == AnchorKind::PinnedBase => false,
                    AnchorKind::PromptEnd => true,
                    _ if rank == 2 => false,
                    _ if worth == SPARE => rank == 0,
                    AnchorKind::Periodic => rank == 0,
                    AnchorKind::GenEnd => {
                        (!known && !spare_keep)
                            || cost <= new_cost
                            || (superseded_pe && has_pending_pe)
                    }
                    _ => true,
                };
                let cost = if rank == 2 { 0 } else { cost };
                (allowed && !s.park.held()).then_some((rank, spare_keep, cost, s.last_used_tick, i))
            })
            .min()
            .map(|(.., i)| i)
    }

    /// Is anchor `i` its bank's deepest one of `kind`? A bank without a prompt end has its deepest anchor for one.
    fn is_bank_tip(&self, i: usize, kind: prefix_cache::AnchorKind) -> bool {
        let s = &self.prefix_slots[i];
        let rank = |a: &PrefixSlot| (a.kind == kind, a.tokens.len());
        matches!(s.bank, AnchorBank::Bank(_)) && !self.prefix_slots.iter().any(|o| o.bank == s.bank && rank(o) > rank(s))
    }

    fn is_last_chunk_end(&self, i: usize) -> bool {
        let s = &self.prefix_slots[i];
        !self.prefix_slots.iter().any(|o| o.bank == s.bank && o.worth == GUESS && o.tokens.len() > s.tokens.len())
    }

    /// Tokens a request that would resume at anchor `i` has to prefill again once it is gone, times the anchor's worth.
    fn anchor_cost(&self, i: usize) -> usize {
        let s = &self.prefix_slots[i];
        let live = self.gpu_kv_tokens.len() >= s.tokens.len() && self.gpu_kv_tokens[..s.tokens.len()] == s.tokens[..];
        if s.bank == AnchorBank::Unbanked && !live {
            return 0; // its attention KV is overwritten
        }
        s.worth * (s.tokens.len() - self.covered_len(s.bank, &s.tokens))
    }

    /// Length of the longest other anchor on a prefix of `tokens`, spares aside.
    fn covered_len(&self, bank: AnchorBank, tokens: &[u32]) -> usize {
        self.prefix_slots
            .iter()
            .filter(|o| o.worth != SPARE && !o.tokens.is_empty() && o.tokens.len() < tokens.len())
            .filter(|o| {
                // One bank holds one history; other banks and the live arena can share a prefix with it.
                (matches!(bank, AnchorBank::Bank(_)) && o.bank == bank) || tokens[..o.tokens.len()] == o.tokens[..]
            })
            .map(|o| o.tokens.len())
            .max()
            .unwrap_or(0)
    }

    /// Lightweight mid-prefill recurrent anchor (~0.3 ms GPU->GPU copy, zero KV bank copy):
    /// bound to the prompt's `AttentionBank` once `save_prefix_ckpt` syncs at prompt end!
    fn save_mid_prefill_anchor(
        &mut self,
        gpu: &Gpu,
        with_mtp: bool,
        kind: prefix_cache::AnchorKind,
        worth: usize,
    ) -> Result<()> {
        let len = self.tok_hist.len();
        if len < prefix_cache::MIN_ANCHOR_LEN || self.prefix_slots.len() < 2 {
            return Ok(());
        }
        if self.gpu_kv_tokens.len() < len || self.gpu_kv_tokens[..len] != self.tok_hist[..len] {
            return Ok(());
        }
        let mtp_ok = with_mtp
            && self.has_mtp
            && self.gpu_mtp_kv_tokens.len() >= len
            && self.gpu_mtp_kv_tokens[..len] == self.tok_hist[..len];
        let df2_from = self.df2_from_at(len);

        let target_bank = if self.banked() {
            AnchorBank::PendingLive
        } else {
            AnchorBank::Unbanked
        };
        let Some(slot_idx) = self.choose_anchor_slot(target_bank, len, kind, worth, None) else {
            return Ok(());
        };
        let existing_same = self.prefix_slots[slot_idx].bank == target_bank
            && self.prefix_slots[slot_idx].tokens.len() == len
            && self.prefix_slots[slot_idx].tokens[..] == self.tok_hist[..len];
        if existing_same && (self.prefix_slots[slot_idx].has_mtp || !mtp_ok) && self.prefix_slots[slot_idx].df2_from <= df2_from {
            let tick = self.next_tick();
            let ps = &mut self.prefix_slots[slot_idx];
            ps.kind = ps.kind.max(kind);
            ps.worth = ps.worth.max(worth);
            ps.last_used_tick = tick;
            return Ok(());
        }
        if !existing_same {
            self.prefix_slots[slot_idx].park = Default::default();
        }
        self.prefix_slots[slot_idx].tokens.clear();
        self.prefix_slots[slot_idx].has_res_end = false;
        self.prefix_slots[slot_idx].exact_pred = None;
        self.prefix_slots[slot_idx].exact_logits = None;

        let hc_bytes = (self.cfg.hc_dim() as u64) * 4;
        let idx_hd_bytes = (self.cfg.idx_head_dim as u64) * 2;
        let tail_base = ((len & !3) & 4095) as u64;
        let ring_layer_bytes = 4096 * idx_hd_bytes;
        let tail_layer_bytes = 4 * idx_hd_bytes;
        {
            let ps = &self.prefix_slots[slot_idx];
            let mut items = Vec::with_capacity(6 + self.n_qsa_total);
            items.push(Item::Copy(
                &self.keep[self.i_gdn_state],
                (self.live_slot * self.gdn_state_bytes) as u64,
                &self.keep[ps.i_gdn],
                0,
                self.gdn_state_bytes as u64,
            ));
            items.push(Item::Copy(
                &self.keep[self.i_gdn_conv],
                (self.live_slot * self.gdn_conv_bytes) as u64,
                &self.keep[ps.i_gconv],
                0,
                self.gdn_conv_bytes as u64,
            ));
            items.push(Item::Copy(
                &self.keep[self.i_ple_conv],
                (self.live_slot * self.ple_conv_bytes) as u64,
                &self.keep[ps.i_pconv],
                0,
                self.ple_conv_bytes as u64,
            ));
            if mtp_ok {
                items.push(Item::Copy(&self.keep[self.i_mtp_h_in], 0, &self.keep[ps.i_mtp_h], 0, hc_bytes));
            }
            if df2_from < len {
                if let (Some(df2), Some(i_dkv)) = (&self.dflash2, ps.i_df2_kv) {
                    df2.append_save_kv_items(&self.keep[i_dkv], &mut items);
                }
            }
            for l in 0..self.n_qsa_total as u64 {
                items.push(Item::Copy(
                    &self.keep[self.i_idx_raw],
                    l * ring_layer_bytes + tail_base * idx_hd_bytes,
                    &self.keep[ps.i_idx_tail],
                    l * tail_layer_bytes,
                    tail_layer_bytes,
                ));
            }
            gpu.run_items(&items, 1)?;
        }
        let tick = self.next_tick();
        let ps = &mut self.prefix_slots[slot_idx];
        ps.bank = target_bank;
        ps.tokens.extend_from_slice(&self.tok_hist[..len]);
        ps.has_mtp = mtp_ok;
        ps.df2_from = df2_from;
        ps.kind = kind;
        ps.worth = worth;
        ps.last_used_tick = tick;
        ps.tail_base_slot = tail_base as u32;
        Ok(())
    }

    /// Snapshot recurrent state, the raw index tail and, for independent histories, append-only attention deltas.
    pub fn save_prefix_ckpt(&mut self, gpu: &Gpu, with_mtp: bool) -> Result<()> {
        self.save_prefix_ckpt_exact(gpu, with_mtp, None, None, prefix_cache::AnchorKind::PromptEnd)
    }

    /// Push the recurrent/index-tail (plus optional MTP-head and DF2) live-arena snapshot copies
    /// into `items`, writing into `prefix_slots[slot_idx]`. Shared by the persistent and ephemeral
    /// anchor writers so both snapshot the identical state.
    fn push_anchor_snapshot_items<'a>(
        &'a self,
        items: &mut Vec<Item<'a>>,
        slot_idx: usize,
        tail_base: u64,
        copy_recurrent: bool,
        copy_mtp_head: bool,
        copy_res_end: bool,
        copy_df2: bool,
    ) {
        let hc_bytes = (self.cfg.hc_dim() as u64) * 4;
        let idx_hd_bytes = (self.cfg.idx_head_dim as u64) * 2;
        let ring_layer_bytes = 4096 * idx_hd_bytes;
        let tail_layer_bytes = 4 * idx_hd_bytes;
        let ps = &self.prefix_slots[slot_idx];
        if copy_recurrent {
            items.push(Item::Copy(
                &self.keep[self.i_gdn_state],
                (self.live_slot * self.gdn_state_bytes) as u64,
                &self.keep[ps.i_gdn],
                0,
                self.gdn_state_bytes as u64,
            ));
            items.push(Item::Copy(
                &self.keep[self.i_gdn_conv],
                (self.live_slot * self.gdn_conv_bytes) as u64,
                &self.keep[ps.i_gconv],
                0,
                self.gdn_conv_bytes as u64,
            ));
            items.push(Item::Copy(
                &self.keep[self.i_ple_conv],
                (self.live_slot * self.ple_conv_bytes) as u64,
                &self.keep[ps.i_pconv],
                0,
                self.ple_conv_bytes as u64,
            ));
            for l in 0..self.n_qsa_total as u64 {
                items.push(Item::Copy(
                    &self.keep[self.i_idx_raw],
                    l * ring_layer_bytes + tail_base * idx_hd_bytes,
                    &self.keep[ps.i_idx_tail],
                    l * tail_layer_bytes,
                    tail_layer_bytes,
                ));
            }
        }
        if copy_mtp_head {
            items.push(Item::Copy(&self.keep[self.i_mtp_h_in], 0, &self.keep[ps.i_mtp_h], 0, hc_bytes));
        }
        if copy_res_end {
            items.push(Item::Copy(&self.keep[self.i_res_hc], 0, &self.keep[ps.i_res_end], 0, hc_bytes));
        }
        if copy_df2 {
            if let (Some(df2), Some(i_dkv)) = (&self.dflash2, ps.i_df2_kv) {
                df2.append_save_kv_items(&self.keep[i_dkv], items);
            }
        }
    }

    /// Save the one-off shared `/v1/decisions` state prefix as an ephemeral anchor: the snapshot
    /// lives only in `prefix_slots`, no `attn_banks` entry is chosen, copied, or evicted, so
    /// priming a decision state can never displace a chat session's warm conversation bank.
    fn save_prefix_ckpt_ephemeral(&mut self, gpu: &Gpu, with_mtp: bool) -> Result<()> {
        let len = self.tok_hist.len();
        if len < prefix_cache::MIN_ANCHOR_LEN || self.prefix_slots.is_empty() {
            return Ok(());
        }
        if self.gpu_kv_tokens.len() < len || self.gpu_kv_tokens[..len] != self.tok_hist[..len] {
            return Ok(());
        }
        let mtp_ok = with_mtp
            && self.has_mtp
            && self.mtp_kv_len as usize == len
            && self.gpu_mtp_kv_tokens.len() >= len
            && self.gpu_mtp_kv_tokens[..len] == self.tok_hist[..len];
        let df2_from = self.df2_from_at(len);

        // Only an already-ephemeral slot holding this exact prefix, an empty slot, or another
        // ephemeral slot may be used: a one-off state never evicts a persistent anchor.
        let exact_eph = self.prefix_slots.iter().position(|s| {
            s.bank == AnchorBank::Ephemeral
                && s.tokens.len() == len
                && s.tokens[..] == self.tok_hist[..len]
        });
        let slot_idx = exact_eph
            .or_else(|| self.prefix_slots.iter().position(|s| s.tokens.is_empty()))
            .or_else(|| {
                self.prefix_slots
                    .iter()
                    .position(|s| s.bank == AnchorBank::Ephemeral)
            });
        let Some(slot_idx) = slot_idx else {
            return Ok(());
        };

        let kind = prefix_cache::AnchorKind::PromptEnd;
        let prev_same = exact_eph == Some(slot_idx);
        let prev_has_mtp = prev_same && self.prefix_slots[slot_idx].has_mtp;
        let prev_df2_from = if prev_same { self.prefix_slots[slot_idx].df2_from } else { len };
        let prev_kind = if prev_same { self.prefix_slots[slot_idx].kind } else { kind };
        let final_has_mtp = prev_has_mtp || mtp_ok;
        if !prev_same {
            self.prefix_slots[slot_idx].tokens.clear();
            self.prefix_slots[slot_idx].has_res_end = false;
            self.prefix_slots[slot_idx].exact_pred = None;
            self.prefix_slots[slot_idx].exact_logits = None;
        }

        let tail_base = ((len & !3) & 4095) as u64;
        {
            let mut items = Vec::with_capacity(14 + 3 * self.n_qsa_total);
            self.push_anchor_snapshot_items(
                &mut items,
                slot_idx,
                tail_base,
                !prev_same,
                mtp_ok && !prev_has_mtp,
                false,
                df2_from < prev_df2_from,
            );
            if !items.is_empty() {
                gpu.run_items(&items, 1)?;
            }
        }

        let tick = self.next_tick();
        let ps = &mut self.prefix_slots[slot_idx];
        ps.bank = AnchorBank::Ephemeral;
        if !prev_same {
            ps.tokens.extend_from_slice(&self.tok_hist[..len]);
        }
        ps.has_mtp = final_has_mtp;
        ps.df2_from = df2_from.min(prev_df2_from);
        ps.kind = prev_kind.max(kind);
        ps.worth = KNOWN;
        ps.last_used_tick = tick;
        ps.tail_base_slot = tail_base as u32;
        Ok(())
    }

    /// Lightweight `PromptEnd` recurrent snapshot (`AnchorBank::PendingLive`, ~0.3 ms, zero KV bank copy).
    /// Bound to the conversation's `AttentionBank` once turn-end `GenEnd` (or `sync_pending_prompt_bank`)
    /// syncs the bank once, eliminating synchronous multi-GB KV copies from the pre-token-0 critical path.
    fn save_pending_prompt_anchor(
        &mut self,
        gpu: &Gpu,
        with_mtp: bool,
        exact_pred: Option<u32>,
        exact_logits: &mut Option<Vec<f32>>,
    ) -> Result<bool> {
        let len = self.tok_hist.len();
        if !self.banked() || len < prefix_cache::MIN_ANCHOR_LEN || self.prefix_slots.len() < 2 {
            return Ok(false);
        }
        if self.gpu_kv_tokens.len() < len || self.gpu_kv_tokens[..len] != self.tok_hist[..len] {
            return Ok(false);
        }
        let mtp_ok = with_mtp
            && self.has_mtp
            && self.mtp_kv_len as usize == len
            && self.gpu_mtp_kv_tokens.len() >= len
            && self.gpu_mtp_kv_tokens[..len] == self.tok_hist[..len];
        let df2_from = self.df2_from_at(len);

        let target_bank = AnchorBank::PendingLive;
        let kind = prefix_cache::AnchorKind::PromptEnd;
        let planned_bank = self.plan_ckpt_bank(len).map(|(bi, sf, _)| (bi, sf));
        let Some(slot_idx) = self.choose_anchor_slot(target_bank, len, kind, KNOWN, planned_bank) else {
            return Ok(false);
        };

        let prev_same = self.prefix_slots[slot_idx].bank == target_bank
            && self.prefix_slots[slot_idx].tokens.len() == len
            && self.prefix_slots[slot_idx].tokens[..] == self.tok_hist[..len];
        let prev_has_mtp = prev_same && self.prefix_slots[slot_idx].has_mtp;
        let prev_df2_from = if prev_same { self.prefix_slots[slot_idx].df2_from } else { len };
        let final_has_mtp = prev_has_mtp || mtp_ok;

        if !prev_same {
            self.prefix_slots[slot_idx].park = Default::default();
            self.prefix_slots[slot_idx].tokens.clear();
            self.prefix_slots[slot_idx].has_res_end = false;
            self.prefix_slots[slot_idx].exact_pred = None;
            self.prefix_slots[slot_idx].exact_logits = None;
        }

        let tail_base = ((len & !3) & 4095) as u64;
        {
            let mut items = Vec::with_capacity(14 + self.n_qsa_total);
            self.push_anchor_snapshot_items(
                &mut items,
                slot_idx,
                tail_base,
                !prev_same,
                mtp_ok && !prev_has_mtp,
                exact_pred.is_some(),
                df2_from < prev_df2_from,
            );
            if !items.is_empty() {
                gpu.run_items(&items, 1)?;
            }
        }

        let taken_logits = exact_logits.take();
        if taken_logits.is_some() {
            evict_oldest_exact_logits_slot(&mut self.prefix_slots);
        }

        let tick = self.next_tick();
        let ps = &mut self.prefix_slots[slot_idx];
        ps.bank = target_bank;
        if !prev_same {
            ps.tokens.extend_from_slice(&self.tok_hist[..len]);
        }
        ps.has_mtp = final_has_mtp;
        ps.df2_from = df2_from.min(prev_df2_from);
        ps.kind = kind;
        ps.worth = KNOWN;
        ps.last_used_tick = tick;
        ps.tail_base_slot = tail_base as u32;
        if exact_pred.is_some() {
            ps.has_res_end = true;
            ps.exact_pred = exact_pred;
        }
        if taken_logits.is_some() {
            ps.exact_logits = taken_logits;
        }
        Ok(true)
    }

    /// Select `(target_bank, sync_from)` for `attn_banks` (`(a)` pure extension, `(b)` same-turn
    /// re-serialization at `last_prompt_len`, `(c)` free/LRU bank).
    fn plan_ckpt_bank(&self, len: usize) -> Option<(usize, usize, char)> {
        if !self.banked() {
            return None;
        }
        let pure_ext = self
            .attn_banks
            .iter()
            .enumerate()
            .filter(|(bi, b)| {
                !b.tokens.is_empty()
                    && b.tokens.len() <= len
                    && self.tok_hist[..b.tokens.len()] == b.tokens[..]
                    && !self.lane_owns(*bi)
            })
            .max_by_key(|(_, b)| (b.tokens.len(), b.last_used_tick))
            .map(|(bi, b)| (bi, b.tokens.len(), 'a'));
        if pure_ext.is_some() {
            return pure_ext;
        }
        if let Some(bi) = self.live_bank_idx.filter(|&bi| !self.pinned_bank(bi)).filter(|&bi| {
            let r = self.live_restored_len;
            let b = &self.attn_banks[bi];
            r >= prefix_cache::MIN_ANCHOR_LEN
                && r <= len
                && r == b.last_prompt_len
                && b.tokens.len() >= r
                && self.tok_hist[..r] == b.tokens[..r]
        }) {
            return Some((bi, self.live_restored_len, 'b'));
        }
        let bi = self
            .attn_banks
            .iter()
            .enumerate()
            .filter(|(i, _)| !self.pinned_bank(*i))
            .min_by_key(|(i, b)| (!b.tokens.is_empty(), Some(*i) == self.live_bank_idx, b.last_used_tick))
            .map(|(i, _)| i)?;
        Some((bi, 0, 'c'))
    }

    /// If a deferred `PendingLive` `PromptEnd` anchor was not yet bound to a history bank (e.g. when
    /// `GenEnd` was skipped or ran out of slots), sync the bank up to `prompt_end_len` and bind it now.
    fn sync_pending_prompt_bank(&mut self, gpu: &Gpu, with_mtp: bool) {
        let pending_pl = self
            .prefix_slots
            .iter()
            .filter(|a| {
                a.bank == AnchorBank::PendingLive
                    && a.kind == prefix_cache::AnchorKind::PromptEnd
                    && !a.tokens.is_empty()
                    && a.tokens.len() <= self.tok_hist.len()
                    && self.tok_hist[..a.tokens.len()] == a.tokens[..]
            })
            .map(|a| a.tokens.len())
            .max();
        let Some(pl) = pending_pl else {
            return;
        };
        if !self.banked() || self.gpu_kv_tokens.len() < pl || self.gpu_kv_tokens[..pl] != self.tok_hist[..pl] {
            self.clear_pending_live_anchors();
            return;
        }
        let Some((bi, sync_from, _)) = self.plan_ckpt_bank(pl) else {
            self.clear_pending_live_anchors();
            return;
        };
        let mtp_ok = with_mtp
            && self.has_mtp
            && self.gpu_mtp_kv_tokens.len() >= pl
            && self.gpu_mtp_kv_tokens[..pl] == self.tok_hist[..pl];
        let from = if mtp_ok && self.attn_banks[bi].mtp_kv_len < sync_from { 0 } else { sync_from };
        let copy_from = match self.grow_bank(gpu, bi, pl, sync_from, from) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("Qwen4: history bank {bi} could not grow to {pl} tokens ({e}); prompt not saved");
                self.clear_pending_live_anchors();
                return;
            }
        };
        if sync_from < self.attn_banks[bi].tokens.len() {
            self.attn_banks[bi].tokens.truncate(sync_from);
            self.attn_banks[bi].mtp_kv_len = self.attn_banks[bi].mtp_kv_len.min(sync_from);
            #[cfg(target_os = "macos")]
            {
                self.attn_banks[bi].shortlist_observed_len =
                    self.attn_banks[bi].shortlist_observed_len.min(sync_from);
            }
        }
        for a in &mut self.prefix_slots {
            if a.bank == AnchorBank::Bank(bi) && a.tokens.len() > sync_from {
                a.tokens.clear();
                a.park = Default::default();
                a.has_res_end = false;
                a.exact_pred = None;
                a.exact_logits = None;
            }
        }
        let mut items = Vec::with_capacity(2 * self.n_qsa_total);
        self.copy_attention_range(&self.attn_banks[bi], copy_from, pl, true, &mut items);
        if !items.is_empty() {
            if let Err(e) = gpu.run_items(&items, 1) {
                drop(items);
                if self.attn_banks[bi].tokens.is_empty() {
                    self.forget_bank(bi);
                    let _ = self.free_bank_storage(gpu, bi);
                    eprintln!("Qwen4: history bank {bi} could not be written ({e}); prompt not saved");
                }
                self.clear_pending_live_anchors();
                return;
            }
        }
        let tick = self.next_tick();
        let bank = &mut self.attn_banks[bi];
        if bank.tokens.len() > sync_from {
            bank.tokens.truncate(sync_from);
        }
        if bank.tokens.len() == sync_from {
            bank.tokens.extend_from_slice(&self.tok_hist[sync_from..pl]);
        } else {
            bank.tokens.clear();
            bank.tokens.extend_from_slice(&self.tok_hist[..pl]);
            #[cfg(target_os = "macos")]
            {
                bank.shortlist_epoch = 0;
                bank.shortlist_observed_len = 0;
            }
        }
        if mtp_ok {
            bank.mtp_kv_len = bank.mtp_kv_len.max(pl);
        } else {
            bank.mtp_kv_len = bank.mtp_kv_len.min(sync_from);
        }
        bank.last_prompt_len = pl;
        bank.last_used_tick = tick;
        self.live_bank_idx = Some(bi);
        self.live_restored_len = pl;
        for a in &mut self.prefix_slots {
            if a.bank == AnchorBank::PendingLive {
                let al = a.tokens.len();
                if al > 0 && al <= pl && self.tok_hist[..al] == a.tokens[..] {
                    a.bank = AnchorBank::Bank(bi);
                } else {
                    a.tokens.clear();
                    a.bank = AnchorBank::Unbanked;
                }
            }
        }
    }

    fn save_prefix_ckpt_exact(
        &mut self,
        gpu: &Gpu,
        with_mtp: bool,
        exact_pred: Option<u32>,
        exact_logits: Option<Vec<f32>>,
        kind: prefix_cache::AnchorKind,
    ) -> Result<()> {
        let _ = self.save_prefix_ckpt_exact_inner(gpu, with_mtp, exact_pred, exact_logits, kind, None)?;
        Ok(())
    }

    /// Like `save_prefix_ckpt_exact`, optionally fusing a lane's initial live->lane state copy
    /// (`copy_to_lane = Some(lane)`) into the same GPU command submission. Returns `true` if the
    /// fused lane copy was executed inside this submission.
    fn save_prefix_ckpt_exact_inner(
        &mut self,
        gpu: &Gpu,
        with_mtp: bool,
        exact_pred: Option<u32>,
        exact_logits: Option<Vec<f32>>,
        kind: prefix_cache::AnchorKind,
        copy_to_lane: Option<usize>,
    ) -> Result<bool> {
        let len = self.tok_hist.len();
        if len < prefix_cache::MIN_ANCHOR_LEN || self.prefix_slots.is_empty() {
            return Ok(false);
        }
        if self.gpu_kv_tokens.len() < len || self.gpu_kv_tokens[..len] != self.tok_hist[..len] {
            return Ok(false);
        }
        let mtp_ok = with_mtp
            && self.has_mtp
            && self.mtp_kv_len as usize == len
            && self.gpu_mtp_kv_tokens.len() >= len
            && self.gpu_mtp_kv_tokens[..len] == self.tok_hist[..len];
        let df2_from = self.df2_from_at(len);

        let (bank_plan, _) = if self.banked() {
            let Some((bi, sf, br)) = self.plan_ckpt_bank(len) else {
                return Ok(false);
            };
            (Some((bi, sf)), br)
        } else {
            (None, 'u')
        };

        // Reserve before growing: a rejected save must not replace the backing buffers.
        let target_bank = match bank_plan {
            Some((bi, _)) => AnchorBank::Bank(bi),
            None => AnchorBank::Unbanked,
        };
        let Some(slot_idx) = self.choose_anchor_slot(target_bank, len, kind, KNOWN, bank_plan) else {
            // Low-priority GenEnd skipped when all slots hold higher-priority PromptEnd/PinnedBase anchors.
            return Ok(false);
        };
        // Never allow turn-end GenEnd to overwrite its own turn's deferred PendingLive PromptEnd anchor:
        // defer to `sync_pending_prompt_bank` instead so PromptEnd stays intact.
        if kind == prefix_cache::AnchorKind::GenEnd
            && self.prefix_slots[slot_idx].bank == AnchorBank::PendingLive
            && self.prefix_slots[slot_idx].kind == prefix_cache::AnchorKind::PromptEnd
            && self.prefix_slots[slot_idx].tokens.len() < len
            && self.tok_hist[..self.prefix_slots[slot_idx].tokens.len()] == self.prefix_slots[slot_idx].tokens[..]
        {
            return Ok(false);
        }

        // Grow before invalidating anything: a prompt that cannot fit leaves the cache intact.
        // If MTP KV wasn't previously populated for `[0..sync_from]` on this bank, sync full `[0..len]` when `mtp_ok`.
        let mut copy_from = 0;
        if let Some((bi, sync_from)) = bank_plan {
            let from = if mtp_ok && self.attn_banks[bi].mtp_kv_len < sync_from { 0 } else { sync_from };
            copy_from = match self.grow_bank(gpu, bi, len, sync_from, from) {
                Ok(from) => from,
                Err(e) => {
                    eprintln!("Qwen4: history bank {bi} could not grow to {len} tokens ({e}); prompt not saved");
                    return Ok(false);
                }
            };
        }

        // Pre-invalidate any bank prefix/anchors that are about to be overwritten so a failed GPU copy
        // can never leave a stale key pointing at partially overwritten buffers.
        if let Some((bi, sync_from)) = bank_plan {
            if sync_from < self.attn_banks[bi].tokens.len() {
                self.attn_banks[bi].tokens.truncate(sync_from);
                self.attn_banks[bi].mtp_kv_len = self.attn_banks[bi].mtp_kv_len.min(sync_from);
                #[cfg(target_os = "macos")]
                {
                    self.attn_banks[bi].shortlist_observed_len =
                        self.attn_banks[bi].shortlist_observed_len.min(sync_from);
                }
            }
            for a in &mut self.prefix_slots {
                if a.bank == AnchorBank::Bank(bi) && a.tokens.len() > sync_from {
                    a.tokens.clear();
                    a.park = Default::default();
                    a.has_res_end = false;
                    a.exact_pred = None;
                    a.exact_logits = None;
                }
            }
        }

        let prev_same = self.prefix_slots[slot_idx].bank == target_bank
            && self.prefix_slots[slot_idx].tokens.len() == len
            && self.prefix_slots[slot_idx].tokens[..] == self.tok_hist[..len];
        let prev_has_mtp = prev_same && self.prefix_slots[slot_idx].has_mtp;
        let prev_df2_from = if prev_same { self.prefix_slots[slot_idx].df2_from } else { len };
        let prev_kind = if prev_same {
            self.prefix_slots[slot_idx].kind
        } else {
            kind
        };
        let final_has_mtp = prev_has_mtp || mtp_ok;

        if !prev_same {
            self.prefix_slots[slot_idx].park = Default::default();
            self.prefix_slots[slot_idx].tokens.clear();
            self.prefix_slots[slot_idx].has_res_end = false;
            self.prefix_slots[slot_idx].exact_pred = None;
            self.prefix_slots[slot_idx].exact_logits = None;
        }

        let tail_base = ((len & !3) & 4095) as u64;
        #[cfg(target_os = "macos")]
        let fused_lane = copy_to_lane.filter(|_| bank_plan.is_some() && self.lanes.is_some());
        #[cfg(not(target_os = "macos"))]
        let fused_lane: Option<usize> = {
            let _ = copy_to_lane;
            None
        };
        {
            let mut items = Vec::with_capacity(20 + 3 * self.n_qsa_total);
            if let Some((bi, _)) = bank_plan {
                self.copy_attention_range(&self.attn_banks[bi], copy_from, len, true, &mut items);
            }
            self.push_anchor_snapshot_items(
                &mut items,
                slot_idx,
                tail_base,
                !prev_same,
                mtp_ok && !prev_has_mtp,
                exact_pred.is_some(),
                df2_from < prev_df2_from,
            );
            #[cfg(target_os = "macos")]
            if let Some(lane) = fused_lane {
                self.append_lane_from_live_items(lane, &mut items);
            }
            if !items.is_empty() {
                if let Err(e) = gpu.run_items(&items, 1) {
                    drop(items);
                    // A bank left without tokens holds nothing: drop its anchors, and the memory it may have failed for.
                    if let Some((bi, _)) = bank_plan.filter(|&(bi, _)| self.attn_banks[bi].tokens.is_empty()) {
                        self.forget_bank(bi);
                        self.free_bank_storage(gpu, bi)?;
                        eprintln!("Qwen4: history bank {bi} could not be written ({e}); prompt not saved");
                    }
                    return Err(e);
                }
            }
        }

        let tick = self.next_tick();
        if let Some((bi, sync_from)) = bank_plan {
            let bank = &mut self.attn_banks[bi];
            if bank.tokens.len() > sync_from {
                bank.tokens.truncate(sync_from);
            }
            if bank.tokens.len() == sync_from {
                bank.tokens.extend_from_slice(&self.tok_hist[sync_from..len]);
            } else {
                bank.tokens.clear();
                bank.tokens.extend_from_slice(&self.tok_hist[..len]);
                #[cfg(target_os = "macos")]
                {
                    bank.shortlist_epoch = 0;
                    bank.shortlist_observed_len = 0;
                }
            }
            if final_has_mtp {
                bank.mtp_kv_len = bank.mtp_kv_len.max(len);
            } else {
                bank.mtp_kv_len = bank.mtp_kv_len.min(sync_from);
            }
            bank.last_used_tick = tick;
            self.live_bank_idx = Some(bi);
            self.live_restored_len = len;

            // Bind any mid-prefill periodic/structural/deferred-PromptEnd anchors from this request directly to `Bank(bi)`!
            let mut bound_prompt_len: Option<usize> = None;
            for a in &mut self.prefix_slots {
                if a.bank == AnchorBank::PendingLive {
                    let al = a.tokens.len();
                    if al > 0 && al <= len && self.tok_hist[..al] == a.tokens[..] {
                        a.bank = AnchorBank::Bank(bi);
                        if a.kind == prefix_cache::AnchorKind::PromptEnd {
                            bound_prompt_len = Some(bound_prompt_len.map_or(al, |prev| prev.max(al)));
                        }
                    } else {
                        a.tokens.clear();
                        a.bank = AnchorBank::Unbanked;
                    }
                }
            }
            if exact_pred.is_some() {
                self.attn_banks[bi].last_prompt_len = len;
            } else if let Some(pl) = bound_prompt_len {
                self.attn_banks[bi].last_prompt_len = pl;
            } else if sync_from == 0 {
                self.attn_banks[bi].last_prompt_len = len;
            }
        }

        // Bound CPU `exact_logits` retention to <= 16 anchors (~15.5 MiB max for 248K vocab).
        if exact_logits.is_some() {
            evict_oldest_exact_logits_slot(&mut self.prefix_slots);
        }

        let ps = &mut self.prefix_slots[slot_idx];
        ps.bank = target_bank;
        if !prev_same {
            ps.tokens.extend_from_slice(&self.tok_hist[..len]);
        }
        ps.has_mtp = final_has_mtp;
        ps.df2_from = df2_from.min(prev_df2_from);
        ps.kind = prev_kind.max(kind);
        ps.worth = KNOWN;
        ps.last_used_tick = tick;
        ps.tail_base_slot = tail_base as u32;
        if exact_pred.is_some() {
            ps.has_res_end = true;
            ps.exact_pred = exact_pred;
        }
        if exact_logits.is_some() {
            ps.exact_logits = exact_logits;
        }
        Ok(fused_lane.is_some())
    }

    /// Tokens of `prompt` a restore would reuse right now (CPU only; what `restore_prefix_or_reset` would pick).
    /// The server ranks queued requests by `prompt.len() - reusable_prefix_len_with_mtp(prompt, use_mtp)`.
    pub fn reusable_prefix_len(&self, prompt: &[u32]) -> usize {
        let need_mtp = self.dflash2.is_none() && self.has_mtp && self.batch_m >= 2;
        self.reusable_prefix_len_with_mtp(prompt, need_mtp)
    }

    pub fn reusable_prefix_len_with_mtp(&self, prompt: &[u32], need_mtp: bool) -> usize {
        // Length-only: skip the full-bank LCP attribution pass (`build_simple_report`) that
        // the scheduling probe discards.
        self.best_prefix_with_report(prompt, need_mtp, false, false)
            .0
            .map(|(_, l, _)| l)
            .unwrap_or(0)
    }

    /// Restore the longest valid cached prefix of `prompt` (`<= prompt.len()`, allowing `l == prompt.len()`
    /// on exact prompt retries when prompt-end logits are cached), or cold-reset if no prefix matches.
    pub fn restore_prefix_or_reset(&mut self, gpu: &Gpu, prompt: &[u32], need_mtp: bool) -> Result<usize> {
        self.restore_prefix_or_reset_ex(gpu, prompt, need_mtp, false)
    }

    fn restore_prefix_or_reset_ex(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        need_mtp: bool,
        allow_exact_state_only: bool,
    ) -> Result<usize> {
        self.clear_restored_exact();
        let (best, report) = self.best_prefix_with_report(prompt, need_mtp, allow_exact_state_only, true);
        let resumed = best.map_or(0, |(_, l, _)| l);
        self.split_at = Some(report.best_lcp_tokens).filter(|&at| at >= resumed + MIN_SPLIT_GAIN && at < prompt.len());
        self.last_prefix_report = report;
        self.restore_best(gpu, prompt, best)
    }

    /// `allow_exact_state_only` (upstream): where set, an exact-length anchor is usable without
    /// cached logits because the caller wants the state, not `PromptEnd` logits.
    fn best_prefix_with_report(
        &self,
        prompt: &[u32],
        need_mtp: bool,
        allow_exact_state_only: bool,
        build_report: bool,
    ) -> (Option<(usize, usize, bool)>, prefix_cache::PrefixReport) {
        // Oldest row the drafter reads once `prompt` is prefilled; the prefill rewrites those past the anchor.
        let df2_win_start = self.dflash2.as_ref().map(|d| prompt.len().saturating_sub(d.cfg.sliding_window));
        let need_aux = need_mtp || df2_win_start.is_some();
        let mut best_aux: Option<(usize, usize, bool)> = None; // (slot_idx, len, mtp_kv_ok)
        let mut best_trunk: Option<(usize, usize, bool)> = None;
        let mut had_kv_evicted = false;

        for (si, ps) in self.prefix_slots.iter().enumerate() {
            let l = ps.tokens.len();
            if l == 0 || l > prompt.len() {
                continue;
            }
            if l == prompt.len()
                && !allow_exact_state_only
                && (ps.exact_pred.is_none() || (!ps.has_res_end && ps.exact_logits.is_none()))
            {
                continue;
            }
            if prompt[..l] != ps.tokens[..l] {
                continue;
            }
            let (trunk_kv_ok, mtp_kv_ok) = match ps.bank {
                AnchorBank::Bank(bi) => {
                    let b = &self.attn_banks[bi];
                    let tok_ok = b.tokens.len() >= l && b.tokens[..l] == ps.tokens[..l];
                    (tok_ok, tok_ok && ps.has_mtp && b.mtp_kv_len >= l)
                }
                AnchorBank::Unbanked | AnchorBank::Ephemeral => {
                    let tok_ok = self.gpu_kv_tokens.len() >= l && self.gpu_kv_tokens[..l] == ps.tokens[..l];
                    let m_ok = tok_ok
                        && ps.has_mtp
                        && self.gpu_mtp_kv_tokens.len() >= l
                        && self.gpu_mtp_kv_tokens[..l] == ps.tokens[..l];
                    (tok_ok, m_ok)
                }
                // Mid-prefill anchor whose KV never synced to a bank: unusable here, but nothing
                // was evicted, so it must not be attributed as `KvEvicted`.
                AnchorBank::PendingLive => continue,
            };
            if !trunk_kv_ok {
                had_kv_evicted = true;
                continue;
            }
            let better = |best: Option<(usize, usize, bool)>| {
                best.is_none_or(|(bsi, bl, _)| (l, ps.last_used_tick) > (bl, self.prefix_slots[bsi].last_used_tick))
            };
            if better(best_trunk) {
                best_trunk = Some((si, l, mtp_kv_ok));
            }
            let df2_ok = df2_win_start.is_none_or(|start| ps.df2_from <= start || l <= start);
            if df2_ok && (mtp_kv_ok || !need_mtp) && better(best_aux) {
                best_aux = Some((si, l, mtp_kv_ok));
            }
        }

        // Graceful degradation: if an anchor without all its drafting state (MTP KV, or the drafter's window) saves
        // >= DEGRADE_AUX_MIN_GAIN tokens over the best one that has it (or none has), resume there and draft with
        // less instead of prefilling again. Drafts are verified, so only drafting speed is at stake.
        let (chosen, degraded_spec) = match (best_aux, best_trunk) {
            (Some(a), Some(t)) if t.1 < a.1.saturating_add(prefix_cache::DEGRADE_AUX_MIN_GAIN) => (Some(a), false),
            (_, t) => (t, need_aux && t.is_some()),
        };

        let restored = chosen.map(|(_, l, _)| l).unwrap_or(0);
        if !build_report {
            return (chosen, prefix_cache::PrefixReport::default());
        }
        let report = prefix_cache::build_simple_report(
            prompt,
            restored,
            self.attn_banks
                .iter()
                .map(|b| b.tokens.as_slice())
                .chain(self.prefix_slots.iter().map(|s| s.tokens.as_slice())),
            false,
            had_kv_evicted && restored == 0,
            degraded_spec,
        );
        (chosen, report)
    }

    fn restore_best(&mut self, gpu: &Gpu, prompt: &[u32], best: Option<(usize, usize, bool)>) -> Result<usize> {
        #[cfg(target_os = "macos")]
        self.flush_lanes(gpu)?; // what follows may overwrite the scratch that pending commits read
        let Some((si, l, restore_mtp)) = best else {
            if self.banked() { self.reset_live(gpu)?; } else { self.reset_state(gpu)?; }
            return Ok(0);
        };

        if let Some(ref mut ple) = self.ple_table {
            ple.finish_prefetch();
        }
        let live_kv_ok = self.gpu_kv_tokens.len() >= l
            && self.gpu_kv_tokens[..l] == prompt[..l]
            && (!restore_mtp || (self.gpu_mtp_kv_tokens.len() >= l && self.gpu_mtp_kv_tokens[..l] == prompt[..l]));
        let hc_bytes = (self.cfg.hc_dim() as u64) * 4;
        let idx_hd_bytes = (self.cfg.idx_head_dim as u64) * 2;
        let ring_layer_bytes = 4096 * idx_hd_bytes;
        let tail_layer_bytes = 4 * idx_hd_bytes;
        let anchor_bank = self.prefix_slots[si].bank;
        {
            let ps = &self.prefix_slots[si];
            let mut items = Vec::with_capacity(14 + 3 * self.n_qsa_total);
            if let AnchorBank::Bank(bi) = anchor_bank {
                if !live_kv_ok {
                    self.copy_attention_range(&self.attn_banks[bi], 0, l, false, &mut items);
                }
            }
            items.push(Item::Copy(&self.keep[ps.i_gdn], 0, &self.keep[self.i_gdn_state], 0, self.gdn_state_bytes as u64));
            items.push(Item::Copy(&self.keep[ps.i_gconv], 0, &self.keep[self.i_gdn_conv], 0, self.gdn_conv_bytes as u64));
            items.push(Item::Copy(&self.keep[ps.i_pconv], 0, &self.keep[self.i_ple_conv], 0, self.ple_conv_bytes as u64));
            if restore_mtp {
                items.push(Item::Copy(&self.keep[ps.i_mtp_h], 0, &self.keep[self.i_mtp_h_in], 0, hc_bytes));
            }
            if l == prompt.len() && ps.has_res_end {
                items.push(Item::Copy(&self.keep[ps.i_res_end], 0, &self.keep[self.i_res_hc], 0, hc_bytes));
            }
            if let (Some(df2), Some(i_dkv)) = (&self.dflash2, ps.i_df2_kv) {
                if ps.df2_from < l {
                    df2.append_restore_kv_items(&self.keep[i_dkv], &mut items);
                } else {
                    df2.reset_state(gpu)?; // no rows saved: zeros rather than another prompt's
                }
            }
            for layer in 0..self.n_qsa_total as u64 {
                items.push(Item::Copy(
                    &self.keep[ps.i_idx_tail],
                    layer * tail_layer_bytes,
                    &self.keep[self.i_idx_raw],
                    layer * ring_layer_bytes + (ps.tail_base_slot as u64) * idx_hd_bytes,
                    tail_layer_bytes,
                ));
            }
            gpu.run_items(&items, 1)?;
        }

        let tick = self.next_tick();
        self.prefix_slots[si].last_used_tick = tick;
        self.prefix_slots[si].worth = KNOWN; // a guess was right
        self.live_slot = 0;
        self.tok_hist.clear();
        self.tok_hist.extend_from_slice(&prompt[..l]);
        match anchor_bank {
            AnchorBank::Bank(bi) => {
                self.attn_banks[bi].last_used_tick = tick;
                self.live_bank_idx = Some(bi);
                self.live_restored_len = l;
                if live_kv_ok {
                    self.gpu_kv_tokens.truncate(l);
                } else {
                    self.gpu_kv_tokens.clear();
                    self.gpu_kv_tokens.extend_from_slice(&prompt[..l]);
                }
            }
            AnchorBank::Unbanked | AnchorBank::PendingLive | AnchorBank::Ephemeral => {
                self.live_bank_idx = None;
                self.live_restored_len = l;
                self.gpu_kv_tokens.truncate(l);
            }
        }
        // Mode-decoupling invariant: NEVER wipe valid live MTP KV when `!restore_mtp`!
        if restore_mtp {
            self.gpu_mtp_kv_tokens.clear();
            self.gpu_mtp_kv_tokens.extend_from_slice(&prompt[..l]);
            self.mtp_kv_len = l as u32;
        } else if live_kv_ok {
            let keep = prefix_cache::longest_common_prefix(&self.gpu_mtp_kv_tokens, &prompt[..l]);
            self.gpu_mtp_kv_tokens.truncate(keep);
            self.mtp_kv_len = keep as u32;
        } else {
            let valid_m = match anchor_bank {
                AnchorBank::Bank(bi) => self.attn_banks[bi].mtp_kv_len.min(l),
                _ => 0,
            };
            self.gpu_mtp_kv_tokens.clear();
            if valid_m > 0 {
                self.gpu_mtp_kv_tokens.extend_from_slice(&prompt[..valid_m]);
            }
            self.mtp_kv_len = valid_m as u32;
        }
        if self.dflash2.is_some() {
            self.gpu_df2_kv_tokens.clear();
            self.gpu_df2_kv_tokens.extend_from_slice(&prompt[..l]);
            self.df2_from = self.prefix_slots[si].df2_from;
        }
        if l == prompt.len() {
            self.restored_exact_pred = self.prefix_slots[si].exact_pred;
            self.restored_exact_has_res = self.prefix_slots[si].has_res_end;
            self.restored_exact_logits = self.prefix_slots[si].exact_logits.clone();
        }
        self.ple_io_secs = 0.0;
        self.mrope_delta = 0;
        self.last_prefix_hit = l;
        Ok(l)
    }

    /// Reload the conversation bank dumped by the previous process ([`Self::save_kv_snapshot`]). A missing
    /// file is an ordinary cold start; a header mismatch or a corrupt file is logged and ignored.
    pub fn restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else { return Ok(false) };
        let t0 = std::time::Instant::now();
        let Ok(bytes) = std::fs::read(&path) else { return Ok(false) };
        let snap = match parse_kv_snapshot(self, &bytes, ident) {
            Ok(s) => s,
            Err(e) => {
                eprintln!("Qwen4: kv snapshot {} ignored: {e:#}", path.display());
                return Ok(false);
            }
        };
        if !self.banked() {
            eprintln!("Qwen4: kv snapshot ignored: no prompt history banks");
            return Ok(false);
        }
        let bi = 0;
        self.grow_bank(gpu, bi, snap.len, 0, 0)?;
        let idx_bytes = self.cfg.idx_head_dim as u64 * 2;
        let kv_layer = snap.len as u64 * self.kv_token_bytes;
        let cap = self.attn_banks[bi].cap as u64;
        for (l, layer) in snap.layers.iter().enumerate() {
            gpu.write_buf_at(&self.attn_banks[bi].kv, l as u64 * cap * self.kv_token_bytes, &layer[..kv_layer as usize])?;
            gpu.write_buf_at(&self.attn_banks[bi].pool, l as u64 * (cap / 4) * idx_bytes, &layer[kv_layer as usize..])?;
        }
        let n_anchors = snap.anchors.len();
        let tick = snap.tick;
        {
            let b = &mut self.attn_banks[bi];
            b.tokens = snap.tokens;
            b.mtp_kv_len = snap.mtp_kv_len;
            b.last_prompt_len = snap.last_prompt_len;
            b.last_used_tick = tick;
            #[cfg(target_os = "macos")]
            {
                b.shortlist_epoch = 0;
                b.shortlist_observed_len = 0;
            }
        }
        for a in snap.anchors {
            let si = self.push_empty_prefix_slot(gpu)?;
            let ps = &self.prefix_slots[si];
            let dsts = [ps.i_gdn, ps.i_gconv, ps.i_pconv, ps.i_idx_tail, ps.i_mtp_h];
            for (buf, dst) in a.bufs.iter().zip(dsts) {
                gpu.write_buf_at(&self.keep[dst], 0, buf)?;
            }
            if !a.df2_kv.is_empty() {
                if let Some(i_df2) = ps.i_df2_kv {
                    gpu.write_buf_at(&self.keep[i_df2], 0, &a.df2_kv)?;
                }
            }
            let ps = &mut self.prefix_slots[si];
            ps.bank = AnchorBank::Bank(bi);
            ps.df2_from = if !a.df2_kv.is_empty() { a.df2_from } else { a.tokens.len() };
            ps.tokens = a.tokens;
            ps.has_mtp = a.has_mtp;
            ps.kind = a.kind;
            ps.worth = KNOWN;
            ps.last_used_tick = a.tick;
            ps.tail_base_slot = a.tail_base as u32;
        }
        self.cache_tick = snap.tick;
        eprintln!(
            "Qwen4: restored kv snapshot {} ({} tokens, {n_anchors} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            snap.len,
            bytes.len() as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Dump the newest conversation bank (`[0..len)` trunk + MTP KV and index pool) with up to
    /// `KV_SNAPSHOT_MAX_ANCHORS` of its anchors to `<path>.tmp`, then atomically rename it onto `<path>`.
    pub fn save_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else { return Ok(false) };
        let t0 = std::time::Instant::now();
        #[cfg(target_os = "macos")]
        self.flush_lanes(gpu)?;
        self.sync_pending_prompt_bank(gpu, self.has_mtp && self.dflash2.is_none());
        let Some(bi) = self
            .attn_banks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.tokens.len() >= prefix_cache::MIN_ANCHOR_LEN)
            .max_by_key(|(_, b)| (b.last_used_tick, b.tokens.len()))
            .map(|(bi, _)| bi)
        else {
            eprintln!("Qwen4: kv snapshot skipped: no conversation bank is populated");
            return Ok(false);
        };
        // One anchor per kind in eviction-priority order, so the newest base, prompt-end and generation-end
        // checkpoints always make the cap before periodic ones.
        let mut anchors: Vec<usize> = Vec::new();
        for kind in [
            prefix_cache::AnchorKind::PinnedBase,
            prefix_cache::AnchorKind::PromptEnd,
            prefix_cache::AnchorKind::Structural,
            prefix_cache::AnchorKind::GenEnd,
            prefix_cache::AnchorKind::Periodic,
        ] {
            if anchors.len() == KV_SNAPSHOT_MAX_ANCHORS {
                break;
            }
            if let Some(si) = self
                .prefix_slots
                .iter()
                .enumerate()
                .filter(|(si, ps)| {
                    ps.bank == AnchorBank::Bank(bi) && ps.kind == kind && !ps.tokens.is_empty() && !anchors.contains(si)
                })
                .max_by_key(|(_, ps)| ps.last_used_tick)
                .map(|(si, _)| si)
            {
                anchors.push(si);
            }
        }

        let idx_bytes = self.cfg.idx_head_dim as u64 * 2;
        let hc_bytes = self.cfg.hc_dim() as u64 * 4;
        let idx_tail_bytes = self.n_qsa_total as u64 * 4 * idx_bytes;
        let df2_snap_bytes = self.dflash2.as_ref().map_or(0u64, |d| d.kv_snapshot_bytes());
        let anchor_bytes = (self.gdn_state_bytes + self.gdn_conv_bytes + self.ple_conv_bytes) as u64
            + idx_tail_bytes
            + hc_bytes
            + df2_snap_bytes;
        let kv_layer = self.attn_banks[bi].tokens.len() as u64 * self.kv_token_bytes;
        let pool_layer = (self.attn_banks[bi].tokens.len() / 4) as u64 * idx_bytes;
        let stage_bytes = (kv_layer + pool_layer).max(anchor_bytes);
        // GPU -> HOST_CACHED staging: CPU reads straight from the write-combined banks are ~100x slower on RADV.
        let stage = gpu.alloc_readback(stage_bytes)?;
        let mut buf = vec![0u8; stage.size as usize];
        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        let mut w = Vec::with_capacity(64);
        out.write_all(&self.kv_snapshot_header(ident))?;
        let b = &self.attn_banks[bi];
        let cap = b.cap as u64;
        let bank_len = b.tokens.len();
        for v in [cap, b.tokens.len() as u64, b.mtp_kv_len as u64, b.last_prompt_len as u64, b.last_used_tick] {
            put_u64(&mut w, v);
        }
        out.write_all(&w)?;
        out.write_all(bytemuck::cast_slice(&b.tokens))?;
        for l in 0..self.n_qsa_total as u64 {
            snapshot_read_out(
                gpu,
                &stage,
                &mut buf,
                &[
                    Item::Copy(&b.kv, l * cap * self.kv_token_bytes, &stage, 0, kv_layer),
                    Item::Copy(&b.pool, l * (cap / 4) * idx_bytes, &stage, kv_layer, pool_layer),
                ],
                kv_layer + pool_layer,
                &mut out,
            )?;
        }
        w.clear();
        put_u64(&mut w, anchors.len() as u64);
        out.write_all(&w)?;
        for &si in &anchors {
            let ps = &self.prefix_slots[si];
            w.clear();
            for v in [
                ps.kind as u64,
                ps.has_mtp as u64,
                ps.df2_from as u64,
                ps.last_used_tick,
                ps.tail_base_slot as u64,
                ps.tokens.len() as u64,
            ] {
                put_u64(&mut w, v);
            }
            out.write_all(&w)?;
            out.write_all(bytemuck::cast_slice(&ps.tokens))?;
            let srcs = [
                (&self.keep[ps.i_gdn], self.gdn_state_bytes as u64),
                (&self.keep[ps.i_gconv], self.gdn_conv_bytes as u64),
                (&self.keep[ps.i_pconv], self.ple_conv_bytes as u64),
                (&self.keep[ps.i_idx_tail], idx_tail_bytes),
                (&self.keep[ps.i_mtp_h], if ps.has_mtp { hc_bytes } else { 0 }),
                (
                    &self.keep[ps.i_df2_kv.unwrap_or(ps.i_gdn)],
                    if ps.i_df2_kv.is_some() { df2_snap_bytes } else { 0 },
                ),
            ];
            let mut items = Vec::new();
            let (mut off, mut total) = (0u64, 0u64);
            for (src, bytes) in srcs {
                if bytes > 0 {
                    items.push(Item::Copy(src, 0, &stage, off, bytes));
                    off += bytes;
                }
                total += bytes;
            }
            snapshot_read_out(gpu, &stage, &mut buf, &items, total, &mut out)?;
        }
        out.flush()?;
        drop(out);
        let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)?;
        drop(stage);
        drop(buf);
        gpu.allocated.fetch_sub(stage_bytes, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "Qwen4: wrote kv snapshot {} ({bank_len} tokens, {} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            anchors.len(),
            size as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// One more GPU-resident recurrent anchor slot (same layout as the startup slots).
    fn push_empty_prefix_slot(&mut self, gpu: &Gpu) -> Result<usize> {
        let hc_bytes = (self.cfg.hc_dim() as u64) * 4;
        let idx_tail_bytes = (self.n_qsa_total as u64) * 4 * (self.cfg.idx_head_dim as u64) * 2;
        let df2_snap_bytes = self.dflash2.as_ref().map(|d| d.kv_snapshot_bytes());
        let i_gdn = alloc_bytes(&mut self.keep, gpu, self.gdn_state_bytes as u64)?;
        let i_gconv = alloc_bytes(&mut self.keep, gpu, self.gdn_conv_bytes as u64)?;
        let i_pconv = alloc_bytes(&mut self.keep, gpu, self.ple_conv_bytes as u64)?;
        let i_mtp_h = alloc_bytes(&mut self.keep, gpu, hc_bytes)?;
        let i_res_end = alloc_bytes(&mut self.keep, gpu, hc_bytes)?;
        let i_idx_tail = alloc_bytes(&mut self.keep, gpu, idx_tail_bytes)?;
        let i_df2_kv = match df2_snap_bytes {
            Some(nb) => Some(alloc_bytes(&mut self.keep, gpu, nb)?),
            None => None,
        };
        self.prefix_slots.push(PrefixSlot {
            bank: AnchorBank::Unbanked,
            tokens: Vec::new(),
            has_mtp: false,
            df2_from: 0,
            kind: prefix_cache::AnchorKind::GenEnd,
            worth: KNOWN,
            last_used_tick: 0,
            i_gdn,
            i_gconv,
            i_pconv,
            i_mtp_h,
            i_res_end,
            i_idx_tail,
            i_df2_kv,
            tail_base_slot: 0,
            has_res_end: false,
            exact_pred: None,
            exact_logits: None,
            park: prefix_cache::ParkPin::default(),
        });
        Ok(self.prefix_slots.len() - 1)
    }

    /// Header every snapshot starts with; a byte-for-byte match is required to restore.
    fn kv_snapshot_header(&self, ident: [u64; 3]) -> Vec<u8> {
        let mut w = Vec::with_capacity(8 * 16);
        put_u64(&mut w, KV_SNAPSHOT_MAGIC as u64 | (KV_SNAPSHOT_VERSION as u64) << 32);
        for v in ident.into_iter().chain([
            self.ctx as u64,
            self.kv_fmt as u64,
            self.gdn_f16 as u64,
            self.n_qsa_total as u64,
            self.kv_token_bytes,
            self.cfg.idx_head_dim as u64,
            self.gdn_state_bytes as u64,
            self.gdn_conv_bytes as u64,
            self.ple_conv_bytes as u64,
            self.cfg.hc_dim() as u64,
            self.has_mtp as u64,
            self.dflash2.as_ref().map_or(0u64, |d| d.kv_snapshot_bytes()),
        ]) {
            put_u64(&mut w, v);
        }
        w
    }

    fn embed_token(&self, tok: u32, out: &mut [f32]) {
        let row = &self.emb_bytes.as_bytes()[tok as usize * self.emb_row_bytes..(tok as usize + 1) * self.emb_row_bytes];
        dequant_row(self.emb_canon, row, out);
        if self.emb_scale != 1.0 { for v in out.iter_mut() { *v *= self.emb_scale; } }
    }

    fn write_inputs_m(&mut self, gpu: &Gpu, tokens: &[u32], pos0: u32) -> Result<()> {
        self.write_inputs_m_flags(gpu, tokens, pos0, 0)
    }

    fn stage_res_and_frame(
        &mut self,
        gpu: &Gpu,
        padded: &[u32],
        pos0: u32,
        rmode: u32,
        tree_opt: Option<&Df2DraftTree>,
    ) -> Result<()> {
        let m = padded.len();
        let e = self.cfg.n_embd as usize;
        let hc = self.cfg.hc_mult as usize;
        let hc_dim = self.cfg.hc_dim() as usize;

        self.scratch_res_in.resize(m * hc_dim, 0.0);
        let mut emb = [0.0f32; 4096];
        let mut emb_heap = Vec::new();
        let emb_sl: &mut [f32] = if e <= emb.len() {
            &mut emb[..e]
        } else {
            emb_heap.resize(e, 0.0);
            &mut emb_heap[..]
        };
        for (mi, &tok) in padded.iter().enumerate() {
            let row = &self.emb_bytes.as_bytes()[tok as usize * self.emb_row_bytes..(tok as usize + 1) * self.emb_row_bytes];
            dequant_row(self.emb_canon, row, emb_sl);
            if self.emb_scale != 1.0 { for v in emb_sl.iter_mut() { *v *= self.emb_scale; } }
            for s in 0..hc {
                let dst = (mi * hc + s) * e;
                self.scratch_res_in[dst..dst + e].copy_from_slice(emb_sl);
            }
        }
        gpu.write_buf(&self.keep[self.i_res_hc], bytemuck::cast_slice(&self.scratch_res_in))?;

        let (mflag, mmode, rpos) = if self.mrope_delta != 0 {
            let rp = (pos0 as i32 - self.mrope_delta).max(0) as u32;
            (0x8000_0000u32, 1u32, rp)
        } else {
            (0u32, 0u32, 0u32)
        };
        let mut frame = [0u32; 24];
        frame[0] = pos0;
        frame[1] = self.live_slot as u32;
        frame[2] = self.n_state_slots as u32;
        frame[3] = mflag;
        frame[4] = mmode;
        frame[5] = rpos;
        frame[6] = rmode;
        let n_live = if (rmode & 0xFF) != 0 { (rmode & 0xFF) as usize } else { m };
        frame[7] = if n_live >= 32 { u32::MAX } else { (1u32 << n_live) - 1 };
        if let Some(tree) = tree_opt {
            tree.write_frame_tree(m, &mut frame);
        }
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        Ok(())
    }

    fn build_ple_rows(&self, tokens: &[u32], n_active: usize, pos0: u32, tree_opt: Option<&Df2DraftTree>) -> Vec<u32> {
        self.ple_rows_after(&self.tok_hist, tokens, n_active, pos0, tree_opt)
    }

    fn ple_rows_after(&self, hist: &[u32], tokens: &[u32], n_active: usize, pos0: u32, tree_opt: Option<&Df2DraftTree>) -> Vec<u32> {
        let base_len = (pos0 as usize).min(hist.len());
        let pre_hist = &hist[base_len.saturating_sub(2)..base_len];
        let mut all_rows = Vec::with_capacity(n_active * self.cfg.ple_n_heads as usize);
        if let Some(tree) = tree_opt.filter(|t| !t.is_linear) {
            for m in 0..n_active {
                let d = tree.depths.get(m).copied().unwrap_or(0) as usize;
                let mut h2 = Vec::with_capacity(2);
                if d == 0 {
                    h2.extend_from_slice(pre_hist);
                } else if d == 1 {
                    if let Some(&last_pre) = pre_hist.last() {
                        h2.push(last_pre);
                    }
                    h2.push(tokens[0]);
                } else {
                    let p1 = tree.parents[m] as usize;
                    let p2 = tree.parents[p1] as usize;
                    h2.push(tokens[p2]);
                    h2.push(tokens[p1]);
                }
                all_rows.extend_from_slice(&self.cfg.ple_row_indices(tokens[m], &h2));
            }
        } else {
            let mut tmp_hist: Vec<u32> = Vec::with_capacity(2 + n_active);
            tmp_hist.extend_from_slice(pre_hist);
            for &tok in &tokens[..n_active] {
                all_rows.extend_from_slice(&self.cfg.ple_row_indices(tok, &tmp_hist));
                tmp_hist.push(tok);
            }
        }
        all_rows
    }

    fn gather_and_upload_ple(&mut self, gpu: &Gpu, all_rows: &[u32], m: usize, n_active: usize) -> Result<()> {
        if let Some(ref mut ple) = self.ple_table {
            let t_ple = std::time::Instant::now();
            let pe_dim = self.cfg.ple_emb_dim() as usize;
            self.scratch_ple_in.resize(m * pe_dim, 0.0);
            ple.gather_into(all_rows, &mut self.scratch_ple_in[..n_active * pe_dim])?;
            for pad_i in n_active..m {
                self.scratch_ple_in
                    .copy_within((n_active - 1) * pe_dim..n_active * pe_dim, pad_i * pe_dim);
            }
            self.ple_io_secs += t_ple.elapsed().as_secs_f64();
            gpu.write_buf(&self.keep[self.i_ple_emb], bytemuck::cast_slice(&self.scratch_ple_in))?;
        }
        Ok(())
    }

    fn write_inputs_m_flags(&mut self, gpu: &Gpu, tokens: &[u32], pos0: u32, rmode: u32) -> Result<()> {
        let m = tokens.len();
        self.stage_res_and_frame(gpu, tokens, pos0, rmode, None)?;
        if self.ple_table.is_some() {
            let n_active = if (rmode & 0x2000_0000) != 0 {
                ((rmode & 0xFF) as usize).clamp(1, m)
            } else {
                m
            };
            let all_rows = self.build_ple_rows(tokens, n_active, pos0, None);
            self.gather_and_upload_ple(gpu, &all_rows, m, n_active)?;
        }
        Ok(())
    }

    /// Single-token trunk forward pass at `pos`. Updates `tok_hist` and `pending_h`.
    pub fn step(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, f64)> {
        self.step_after_taps_mode(gpu, tok, pos, None, VerifyLogits::Argmax)
    }

    /// `step`, first committing the previous step's `(rows, start)` DFlash-2 taps, on Metal in the same submission.
    fn step_after_taps_mode(
        &mut self,
        gpu: &Gpu,
        tok: u32,
        pos: u32,
        taps: Option<(usize, u32)>,
        logits_mode: VerifyLogits,
    ) -> Result<(u32, f64)> {
        if pos >= self.ctx {
            bail!("pos {pos} exceeds ctx {}", self.ctx);
        }
        if let Some(i_cfg) = self.i_lm_cfg {
            let most = match logits_mode {
                VerifyLogits::Full => 0u32,
                VerifyLogits::Ranked(k) => k,
                VerifyLogits::Argmax => 1u32,
            };
            gpu.write_buf(&self.keep[i_cfg], bytemuck::cast_slice(&[most, 0u32, 0u32, 0u32]))?;
        }
        self.write_inputs_m(gpu, &[tok], pos)?;
        let short_limit = (self.cfg.idx_top_k / self.cfg.idx_kpool.max(1)) * 4;
        let is_short = pos < short_limit;
        let commit = match (&self.dflash2, taps) {
            (Some(df2), Some((n, start))) if cfg!(target_os = "macos") && self.moe_streamer.is_none() => {
                df2.prepare_commit_staged_taps(gpu, n, start)?
            }
            _ => None,
        };
        let mut secs = 0.0;
        if let (Some(df2), Some((n, start)), None) = (&self.dflash2, taps, commit) {
            secs += df2.commit_staged_taps(gpu, n, start)?;
        }
        secs += if self.moe_streamer.is_some() {
            let dummy_ptr = &self.cmd_m1 as *const RecordedCmd;
            // SAFETY: `submit_trunk_m` does not read `resident_cmd` when `moe_streamer.is_some()`.
            self.submit_trunk_m(gpu, 1, 1, unsafe { &*dummy_ptr })?
        } else {
            let cmd = self.cmd_m1_short.as_ref().filter(|_| is_short).unwrap_or(&self.cmd_m1);
            match commit {
                #[cfg(target_os = "macos")]
                Some(c) => gpu.submit_recorded_triple(None, Some(c), cmd)?,
                _ => gpu.submit_recorded(cmd)?,
            }
        };
        let mut out_tok = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out_tok))?;
        if self.tok_hist.len() <= pos as usize {
            self.tok_hist.resize(pos as usize + 1, 0);
        }
        self.tok_hist[pos as usize] = tok;
        self.record_kv_written(pos as usize, &[tok], false);
        Ok((out_tok[0], secs))
    }

    /// Debug (`QWEN4_DEBUG_LAYER_DUMP=1`): the residual after each block from the last M=1 step and the last M=2
    /// verify, as `(m1[layer][hc_dim], m2[layer][2][hc_dim])`, for finding where the two paths' numerics part.
    pub fn debug_layer_dump(&self, gpu: &Gpu) -> Result<(Vec<f32>, Vec<f32>)> {
        let i = self.dbg_layers.context("set QWEN4_DEBUG_LAYER_DUMP=1 before loading")?;
        let n = self.cfg.n_layer() as usize * self.cfg.hc_dim() as usize;
        let mut all = vec![0.0f32; 3 * n];
        gpu.read_buf(&self.keep[i], bytemuck::cast_slice_mut(&mut all))?;
        let m2 = all.split_off(n);
        Ok((all, m2))
    }

    /// Debug (`QWEN4_DEBUG_LAYER_DUMP=1`): residual after every block for width `m` in
    /// `{1, 2, 5, 6, 7, 8}`, flat `[layer][row<hc_dim>]`.
    pub fn debug_layer_dump_m(&self, gpu: &Gpu, m: usize) -> Result<Vec<f32>> {
        let i = self.dbg_layers.context("set QWEN4_DEBUG_LAYER_DUMP=1 before loading")?;
        let slot_start: usize = match m {
            1 => 0,
            2 => 1,
            5 => 3,
            6 => 8,
            7 => 14,
            8 => 21,
            other => bail!("no debug layer-dump slot allocation for m={other}"),
        };
        let n_layer = self.cfg.n_layer() as usize;
        let row = self.cfg.hc_dim() as usize;
        let start = slot_start * n_layer * row;
        let len = m * n_layer * row;
        let mut out = vec![0.0f32; len];
        gpu.read_buf_at(&self.keep[i], (start * 4) as u64, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    fn read_full_logits(&self, gpu: &Gpu, dst: &mut [f32]) -> Result<()> {
        if let Some(ref cmd) = self.cmd_lm_full_m1 {
            let _ = gpu.submit_recorded(cmd)?;
        }
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(dst))
    }

    /// One row of the logits left by the last pass with full logits: where the GPU left them on a Mac, else in `copy`.
    fn logits_row<'a>(&'a self, gpu: &Gpu, row: usize, copy: &'a mut Vec<f32>) -> Result<&'a [f32]> {
        let vocab = self.cfg.vocab_size as usize;
        let buf = &self.keep[self.i_logits];
        if cfg!(target_os = "macos") {
            assert!(buf.host_visible && ((row + 1) * vocab * 4) as u64 <= buf.size);
            // SAFETY: in bounds and page-aligned, and no GPU pass that writes it is running: each one is waited for
            // before its caller gets here, and starting the next takes `&mut self`.
            return Ok(unsafe { std::slice::from_raw_parts((buf.ptr as *const f32).add(row * vocab), vocab) });
        }
        copy.resize(vocab, 0.0);
        gpu.read_buf_at(buf, (row * vocab * 4) as u64, bytemuck::cast_slice_mut(copy))?;
        Ok(copy)
    }

    /// Decode and sort the compact surviving-tile list written by `qwen4_lm_head_nax` (`COMPACT_TILES = 1`).
    /// Returns `Ok(None)` when full dense logits were written (or split LM head is inactive); otherwise returns
    /// `Ok(Some(n))` with sorted unique tile indices in `scratch[..n]`.
    pub(super) fn read_sorted_lm_tiles(&self, gpu: &Gpu, scratch: &mut Vec<u32>) -> Result<Option<usize>> {
        let Some(i_tiles) = self.i_lm_tiles else {
            return Ok(None);
        };
        let buf = &self.keep[i_tiles];
        let n_words = (buf.size / 4) as usize;
        if cfg!(target_os = "macos") && buf.host_visible {
            // SAFETY: in bounds and page-aligned; GPU pass writing `i_lm_tiles` has already completed.
            let slice = unsafe { std::slice::from_raw_parts(buf.ptr as *const u32, n_words) };
            let Some(raw) = kernels::qwen4_lm_head::decode_survived_tiles(slice) else {
                return Ok(None);
            };
            scratch.clear();
            scratch.extend_from_slice(raw);
        } else {
            scratch.resize(n_words, 0);
            gpu.read_buf(buf, bytemuck::cast_slice_mut(scratch))?;
            let Some(raw_len) = kernels::qwen4_lm_head::decode_survived_tiles(scratch).map(|s| s.len()) else {
                return Ok(None);
            };
            scratch.copy_within(1..1 + raw_len, 0);
            scratch.truncate(raw_len);
        }
        let uniq = sort_survived_tiles(scratch);
        Ok(Some(uniq))
    }

    /// The full logits of the last single step.
    fn step_logits_row<'a>(&'a self, gpu: &Gpu, copy: &'a mut Vec<f32>) -> Result<&'a [f32]> {
        if let Some(ref cmd) = self.cmd_lm_full_m1 {
            gpu.submit_recorded(cmd)?;
        }
        self.logits_row(gpu, 0, copy)
    }

    /// Single-token forward pass returning `(argmax, full_logits[vocab])` for PPL / sampling.
    pub fn step_logits(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, Vec<f32>, f64)> {
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        if self.i_lm_cfg.is_some() {
            let (arg, secs) = self.step_after_taps_mode(gpu, tok, pos, None, VerifyLogits::Full)?;
            gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
            return Ok((arg, logits, secs));
        }
        let (arg, secs) = self.step(gpu, tok, pos)?;
        self.read_full_logits(gpu, &mut logits)?;
        Ok((arg, logits, secs))
    }

    /// Batched `M`-token forward pass (`tokens.len() == self.batch_m`) at `pos0..pos0+M`.
    /// Does NOT overwrite live GDN/conv/PLE state (slot 0); caller MUST call `commit_state(gpu, n_kept)`.
    pub fn step_batch(&mut self, gpu: &Gpu, tokens: &[u32], pos0: u32) -> Result<(Vec<u32>, f64)> {
        let m = self.batch_m;
        if tokens.len() != m {
            bail!("step_batch expected {m} tokens, got {}", tokens.len());
        }
        if pos0 + m as u32 > self.ctx {
            bail!("pos0+m {} exceeds ctx {}", pos0 + m as u32, self.ctx);
        }
        if self.cmd_batch.is_none() {
            bail!("batch_m == 1: no batched command buffer");
        }
        let rmode = if self.replay_ssm { 0x2000_0000u32 | (m as u32) } else { 0u32 };
        self.write_inputs_m_flags(gpu, tokens, pos0, rmode)?;
        let secs = if self.moe_streamer.is_some() {
            let dummy_ptr = self.cmd_batch.as_ref().unwrap() as *const RecordedCmd;
            self.submit_trunk_m(gpu, m, m, unsafe { &*dummy_ptr })?
        } else {
            gpu.submit_recorded(self.cmd_batch.as_ref().unwrap())?
        };
        let mut out_toks = vec![0u32; m];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out_toks))?;
        Ok((out_toks, secs))
    }

    /// The row counts `step_verify_slice` has recorded graphs for, ascending; other lengths are padded up to one of them.
    pub fn verify_widths(&self) -> Vec<usize> {
        let mut w: Vec<usize> = [(2, &self.cmd_m2), (4, &self.cmd_m4), (8, &self.cmd_m8)]
            .into_iter()
            .filter_map(|(m, cmd)| cmd.is_some().then_some(m))
            .collect();
        if self.batch_m >= 2 && !w.contains(&self.batch_m) {
            w.push(self.batch_m);
        }
        for m in 5..=7 {
            if self.cmd_verify_exact.get(m).is_some_and(|c| c.is_some()) && !w.contains(&m) {
                w.push(m);
            }
        }
        w.sort_unstable();
        w
    }

    /// Whether the wide-burst verify (`step_verify_wide_logits`) is available.
    pub fn has_wide_verify(&self) -> bool {
        self.wb_backup.is_some() && self.prefill.is_some() && self.cmd_out_head_m8.is_some()
    }

    /// The wide-burst verify pass with full logits (`tokens.len() * vocab`), committing every token as a fully accepted
    /// round does. For measuring it against `step_logits`; generation itself never needs these logits.
    pub fn step_verify_wide_logits(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        pos0: u32,
        logits_out: &mut Vec<f32>,
    ) -> Result<Vec<u32>> {
        let p = pos0 as usize;
        if tokens.len() < 8 || crate::qwen4_prefill::safe_idx_ring_chunk(p, tokens.len()) != tokens.len() {
            bail!("wide verify: unsupported length {} at pos {pos0}", tokens.len());
        }
        if p + tokens.len() > self.ctx as usize {
            bail!("wide verify at pos {pos0} exceeds ctx {}", self.ctx);
        }
        if !self.has_wide_verify() {
            bail!("wide verify is unavailable");
        }
        let (preds, _) = self.step_verify_wide_burst(gpu, tokens, pos0, Some(logits_out))?;
        self.commit_wide_burst(gpu, tokens, tokens.len(), pos0)?;
        self.tok_hist.resize(p, 0);
        self.tok_hist.extend_from_slice(tokens);
        self.record_kv_written(p, tokens, false);
        Ok(preds)
    }

    /// Shape-routed multi-width (`M in {2, 4, 8}`) speculative verification pass for `2..=self.batch_m` tokens!
    /// Uses `ReplaySSM` read-only recurrent verification (`0x2000_0000 | n`) on Apple Silicon (or `simdgroup_float8x8`
    /// MMA verify when `QWEN4_MMA_VERIFY=1`). Caller MUST call `commit_state(gpu, n_kept)` afterwards!
    pub fn step_verify_slice(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        pos0: u32,
        logits_out: Option<&mut Vec<f32>>,
    ) -> Result<(Vec<u32>, f64)> {
        self.step_verify_read(gpu, tokens, pos0, None, logits_out)
    }

    /// Shape-routed multi-width (`M in {2, 4, 8}`) best-first tree verification pass (`1..=8` nodes in topological order)!
    /// When `tree.is_linear`, takes the zero-overhead linear path; when branched, activates `Q4_RMODE_TREE` across
    /// GDN, conv1d, PLE, and QSA ancestor masks. Caller MUST commit via `commit_tree_path` / `commit_state_and_df2_taps`.
    pub fn step_verify_tree(
        &mut self,
        gpu: &Gpu,
        tree: &Df2DraftTree,
        pos0: u32,
        logits_out: Option<&mut Vec<f32>>,
    ) -> Result<(Vec<u32>, f64)> {
        self.step_verify_read(gpu, &tree.tokens, pos0, Some(tree), logits_out)
    }

    fn step_verify_read(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        pos0: u32,
        tree: Option<&Df2DraftTree>,
        logits_out: Option<&mut Vec<f32>>,
    ) -> Result<(Vec<u32>, f64)> {
        let mode = if logits_out.is_some() { VerifyLogits::Full } else { VerifyLogits::Argmax };
        let (preds, secs) = self.step_verify_impl(gpu, tokens, pos0, tree, mode)?;
        if let Some(lo) = logits_out {
            lo.resize(tokens.len() * self.cfg.vocab_size as usize, 0.0);
            gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(lo))?;
        }
        Ok((preds, secs))
    }

    /// A verify graph recorded in two parts, layer 0 and the rest, for reading PLE rows from disk meanwhile.
    fn l0_split_cmds(&self, m: usize, short: bool, logits_key: Option<(usize, bool)>) -> Option<&(RecordedCmd, RecordedCmd)> {
        if let Some(k) = logits_key {
            return self.cmd_verify_logits[&k].split.as_ref();
        }
        let short = self.cmd_verify_l0_split_short.get(m).filter(|_| short).and_then(Option::as_ref);
        short.or_else(|| self.cmd_verify_l0_split.get(m)?.as_ref())
    }

    /// With `VerifyLogits::Full` or `VerifyLogits::Ranked(k)`, `i_logits` holds the full or top-`k` exact logits of
    /// every row afterwards (see `logits_row`).
    fn step_verify_impl(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        pos0: u32,
        tree_opt: Option<&Df2DraftTree>,
        logits_mode: VerifyLogits,
    ) -> Result<(Vec<u32>, f64)> {
        let full_logits = !matches!(logits_mode, VerifyLogits::Argmax);
        let n = tokens.len();
        if n == 0 || n > self.batch_m {
            bail!("step_verify_slice invalid len={n} (batch_m={})", self.batch_m);
        }
        if n == 1 {
            if self.i_lm_cfg.is_some() {
                let (arg, secs) = self.step_after_taps_mode(gpu, tokens[0], pos0, None, logits_mode)?;
                return Ok((vec![arg], secs));
            }
            let (arg, mut secs) = self.step(gpu, tokens[0], pos0)?;
            if full_logits {
                if let Some(cmd) = self.cmd_lm_full_m1.as_ref() {
                    secs += gpu.submit_recorded(cmd)?;
                }
            }
            return Ok((vec![arg], secs));
        }

        let exact_width = matches!(logits_mode, VerifyLogits::Argmax)
            && (5..=7).contains(&n)
            && self.cmd_verify_exact.get(n).is_some_and(|c| c.is_some());
        let b_m = if exact_width {
            n
        } else if n <= 2 && (self.batch_m == 2 || self.cmd_m2.is_some()) {
            2usize
        } else if n <= 4 && (self.batch_m == 4 || self.cmd_m4.is_some()) {
            4usize
        } else if n <= 8 && (self.batch_m == 8 || self.cmd_m8.is_some()) {
            8usize
        } else {
            self.batch_m
        };
        if pos0 + b_m as u32 > self.ctx {
            bail!("pos0+b_m {} exceeds ctx {}", pos0 + b_m as u32, self.ctx);
        }
        let mut padded = Vec::with_capacity(b_m);
        padded.extend_from_slice(tokens);
        let pad_tok = *tokens.last().unwrap();
        while padded.len() < b_m {
            padded.push(pad_tok);
        }

        let is_tree = tree_opt.is_some_and(|t| !t.is_linear)
            && self.replay_ssm
            && self.gdn_f16
            && b_m <= 16;
        let rmode = if self.replay_ssm {
            0x2000_0000u32 | (if is_tree { Q4_RMODE_TREE } else { 0 }) | (n as u32)
        } else {
            0u32
        };

        let short_limit = (self.cfg.idx_top_k / self.cfg.idx_kpool.max(1)) * 4;
        let is_short = pos0 + (b_m as u32) <= short_limit;
        let logits_key = [(b_m, is_short), (b_m, false)]
            .into_iter()
            .find(|k| full_logits && self.cmd_verify_logits.contains_key(k));

        if let Some(i_cfg) = self.i_lm_cfg.filter(|_| logits_key.is_some()) {
            let most = match logits_mode {
                VerifyLogits::Full => 0u32,
                VerifyLogits::Ranked(k) => k,
                VerifyLogits::Argmax => 1u32,
            };
            let used = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
            gpu.write_buf(&self.keep[i_cfg], bytemuck::cast_slice(&[most, used, 0u32, 0u32]))?;
        }

        self.stage_res_and_frame(gpu, &padded, pos0, rmode, is_tree.then(|| tree_opt.unwrap()))?;

        // On macOS, `submit_runs_gated` chains Layer 0 -> `waitForEvent` -> Layers 1..39 back-to-back on the
        // Metal queue with zero GPU drain bubble while CPU `PleTable` NVMe `pread`s complete in parallel.
        // Only split when cold PLE `pread` prefetch is actually in flight; opt out via `LUNATIC_NO_ASYNC_PLE=1`.
        let allow_async_ple = cfg!(target_os = "macos")
            && self.ple_table.as_ref().is_some_and(|p| !p.is_mmap())
            && self.moe_streamer.is_none()
            && std::env::var("LUNATIC_NO_ASYNC_PLE").ok().as_deref() != Some("1");
        let has_split = allow_async_ple && self.l0_split_cmds(b_m, is_short, logits_key).is_some();

        let all_ple_rows = if self.ple_table.is_some() {
            let r = self.build_ple_rows(&padded, n, pos0, tree_opt);
            if has_split {
                if let Some(ref mut ple) = self.ple_table {
                    ple.start_prefetch(&r);
                }
            }
            Some(r)
        } else {
            None
        };
        let need_l0_split = has_split
            && self
                .ple_table
                .as_ref()
                .is_some_and(|ple| ple.has_prefetch_in_flight());

        let mut secs = if need_l0_split {
            // Overlap Layer-0 GPU execution (`hc_attn + GDN + 40 routed experts`, which never touches `i_ple_emb`)
            // concurrently with CPU 32-thread `PleTable` NVMe `pread` gather + `i_ple_emb` upload when cold I/O is in flight!
            let all_rows = all_ple_rows.as_ref().unwrap();
            #[cfg(target_os = "macos")]
            {
                let pe_dim = self.cfg.ple_emb_dim() as usize;
                let i_ple_emb = self.i_ple_emb;
                let keep = &self.keep;
                let ple_table = &mut self.ple_table;
                let scratch_ple_in = &mut self.scratch_ple_in;
                let ple_io_secs = &mut self.ple_io_secs;
                let split_pair = if let Some(k) = logits_key {
                    self.cmd_verify_logits[&k].split.as_ref()
                } else {
                    let s = self.cmd_verify_l0_split_short.get(b_m).filter(|_| is_short).and_then(Option::as_ref);
                    s.or_else(|| self.cmd_verify_l0_split.get(b_m).and_then(Option::as_ref))
                }
                .unwrap();
                let (l0_cmd, rest_cmd) = (&split_pair.0, &split_pair.1);
                gpu.submit_runs_gated(&[vk::Run::whole(l0_cmd)], &[vk::Run::whole(rest_cmd)], || -> Result<()> {
                    if let Some(ple) = ple_table.as_mut() {
                        let t_ple = std::time::Instant::now();
                        scratch_ple_in.resize(b_m * pe_dim, 0.0);
                        ple.gather_into(all_rows, &mut scratch_ple_in[..n * pe_dim])?;
                        for pad_i in n..b_m {
                            scratch_ple_in.copy_within((n - 1) * pe_dim..n * pe_dim, pad_i * pe_dim);
                        }
                        *ple_io_secs += t_ple.elapsed().as_secs_f64();
                        gpu.write_buf(&keep[i_ple_emb], bytemuck::cast_slice(scratch_ple_in))?;
                    }
                    Ok(())
                })?
            }
            #[cfg(not(target_os = "macos"))]
            {
                #[allow(unused_unsafe)]
                let tk_l0 = unsafe { gpu.submit_recorded_async(&self.l0_split_cmds(b_m, is_short, logits_key).unwrap().0) }?;
                self.gather_and_upload_ple(gpu, all_rows, b_m, n)?;
                let s_l0 = gpu.wait_cmd(tk_l0)?;
                let s_rest = gpu.submit_recorded(&self.l0_split_cmds(b_m, is_short, logits_key).unwrap().1)?;
                s_l0 + s_rest
            }
        } else {
            if let Some(ref all_rows) = all_ple_rows {
                self.gather_and_upload_ple(gpu, all_rows, b_m, n)?;
            }
            if self.moe_streamer.is_some() {
                let bkey = if logits_key.is_some() { 200 } else { b_m };
                let dummy_ptr = &self.cmd_m1 as *const RecordedCmd;
                self.submit_trunk_m(gpu, b_m, bkey, unsafe { &*dummy_ptr })?
            } else {
                let cmd = if let Some(k) = logits_key {
                    &self.cmd_verify_logits[&k].whole
                } else if let Some(cmd) = self.cmd_verify_exact.get(b_m).and_then(|c| c.as_ref()) {
                    if is_short {
                        self.cmd_verify_exact_short.get(b_m).and_then(|c| c.as_ref()).unwrap_or(cmd)
                    } else {
                        cmd
                    }
                } else if b_m == 2 && self.cmd_m2.is_some() {
                    if is_short {
                        self.cmd_m2_short.as_ref().or(self.cmd_m2.as_ref()).unwrap()
                    } else {
                        self.cmd_m2.as_ref().unwrap()
                    }
                } else if b_m == 4 && self.cmd_m4.is_some() {
                    if is_short {
                        self.cmd_m4_short.as_ref().or(self.cmd_m4.as_ref()).unwrap()
                    } else {
                        self.cmd_m4.as_ref().unwrap()
                    }
                } else if b_m == 8 && self.cmd_m8.is_some() {
                    if is_short {
                        self.cmd_m8_short.as_ref().or(self.cmd_m8.as_ref()).unwrap()
                    } else {
                        self.cmd_m8.as_ref().unwrap()
                    }
                } else if is_short {
                    self.cmd_batch_short.as_ref().or(self.cmd_batch.as_ref()).unwrap()
                } else {
                    self.cmd_batch.as_ref().unwrap()
                };
                gpu.submit_recorded(cmd)?
            }
        };

        let mut all_out = vec![0u32; b_m];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut all_out))?;
        all_out.truncate(n);
        if full_logits && logits_key.is_none() {
            if let Some(Some(fl_cmd)) = self.cmd_lm_full_batch.get(b_m) {
                secs += gpu.submit_recorded(fl_cmd)?;
            }
        }
        Ok((all_out, secs))
    }

    /// Wide (`9..=32` tokens) hardware-matrix prefill burst verification for locked `ShadowBurstDrafter`
    /// copy runs (e.g. one-value JSON edits & code refactors). Snapshots recurrent state to `wb_backup`
    /// before running `Qwen4Prefill` so partial acceptance rolls back losslessly while 100% acceptance
    /// commits all 32 tokens in a single pass with zero rollback!
    fn step_verify_wide_burst(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        pos0: u32,
        mut logits_out: Option<&mut Vec<f32>>,
    ) -> Result<(Vec<u32>, f64)> {
        let b = tokens.len();
        let (i_wbg, i_wbc, i_wbp) = self.wb_backup.context("wb_backup unavailable")?;
        let mut secs = 0.0f64;

        gpu.run_items(
            &[
                Item::Copy(
                    &self.keep[self.i_gdn_state],
                    (self.live_slot * self.gdn_state_bytes) as u64,
                    &self.keep[i_wbg],
                    0,
                    self.gdn_state_bytes as u64,
                ),
                Item::Copy(
                    &self.keep[self.i_gdn_conv],
                    (self.live_slot * self.gdn_conv_bytes) as u64,
                    &self.keep[i_wbc],
                    0,
                    self.gdn_conv_bytes as u64,
                ),
                Item::Copy(
                    &self.keep[self.i_ple_conv],
                    (self.live_slot * self.ple_conv_bytes) as u64,
                    &self.keep[i_wbp],
                    0,
                    self.ple_conv_bytes as u64,
                ),
            ],
            1,
        )?;

        let e = self.cfg.n_embd as usize;
        let hc_dim = self.cfg.hc_dim() as usize;
        let hc = hc_dim / e;
        let pe_dim = self.cfg.ple_emb_dim() as usize;
        let pos = pos0 as usize;

        let mut res_in = vec![0.0f32; b * hc_dim];
        let mut emb_tmp = vec![0.0f32; e];
        for (mi, &tok) in tokens.iter().enumerate() {
            self.embed_token(tok, &mut emb_tmp);
            for s in 0..hc {
                let dst = (mi * hc + s) * e;
                res_in[dst..dst + e].copy_from_slice(&emb_tmp);
            }
        }

        let ple_buf = if let Some(ref mut ple) = self.ple_table {
            let t_ple = std::time::Instant::now();
            let mut buf = vec![0.0f32; b * pe_dim];
            let hist_end = pos.min(self.tok_hist.len());
            let mut tmp_hist: Vec<u32> = self.tok_hist[hist_end.saturating_sub(2)..hist_end].to_vec();
            let mut all_rows = Vec::with_capacity(b * self.cfg.ple_n_heads as usize);
            for &tok in tokens {
                all_rows.extend_from_slice(&self.cfg.ple_row_indices(tok, &tmp_hist));
                tmp_hist.push(tok);
            }
            ple.gather_into(&all_rows, &mut buf)?;
            self.ple_io_secs += t_ple.elapsed().as_secs_f64();
            Some(buf)
        } else {
            None
        };

        {
            let pf = self.prefill.as_mut().unwrap();
            gpu.write_buf(pf.buf(pf.i_pf_res_hc), bytemuck::cast_slice(&res_in))?;
            if let Some(ref pb) = ple_buf {
                gpu.write_buf(pf.buf(pf.i_pf_ple_emb), bytemuck::cast_slice(pb))?;
            }
            let frame = [pos0, self.live_slot as u32, self.n_state_slots as u32, b as u32, 0, 0, 0, 0];
            gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
            secs += pf.run_chunk_stream(gpu, &self.keep, self.moe_streamer.as_mut(), pos, b, false)?;
        }

        let hc_bytes = (hc_dim * 4) as u64;
        let cmd_oh8 = self.cmd_out_head_m8.as_ref().unwrap();
        let mut preds = Vec::with_capacity(b);
        let mut s_off = 0usize;
        while s_off < b {
            let slen = (b - s_off).min(8);
            {
                let pf = self.prefill.as_ref().unwrap();
                gpu.run_items(
                    &[Item::Copy(
                        pf.buf(pf.i_pf_res_hc),
                        s_off as u64 * hc_bytes,
                        &self.keep[self.i_res_hc],
                        0,
                        slen as u64 * hc_bytes,
                    )],
                    1,
                )?;
            }
            secs += gpu.submit_recorded(cmd_oh8)?;
            let mut arg8 = [0u32; 8];
            gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut arg8))?;
            preds.extend_from_slice(&arg8[..slen]);
            if let Some(ref mut lo) = logits_out {
                if let Some(Some(full)) = self.cmd_lm_full_batch.get(8) {
                    secs += gpu.submit_recorded(full)?;
                }
                let vocab = self.cfg.vocab_size as usize;
                lo.resize((s_off + slen) * vocab, 0.0);
                gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut lo[s_off * vocab..]))?;
            }
            s_off += slen;
        }
        Ok((preds, secs))
    }

    fn commit_wide_burst(&mut self, gpu: &Gpu, kept: &[u32], full_b: usize, pos0: u32) -> Result<f64> {
        let n_kept = kept.len();
        if n_kept == full_b {
            return Ok(0.0);
        }
        let (i_wbg, i_wbc, i_wbp) = self.wb_backup.context("wb_backup unavailable")?;
        gpu.run_items(
            &[
                Item::Copy(
                    &self.keep[i_wbg],
                    0,
                    &self.keep[self.i_gdn_state],
                    (self.live_slot * self.gdn_state_bytes) as u64,
                    self.gdn_state_bytes as u64,
                ),
                Item::Copy(
                    &self.keep[i_wbc],
                    0,
                    &self.keep[self.i_gdn_conv],
                    (self.live_slot * self.gdn_conv_bytes) as u64,
                    self.gdn_conv_bytes as u64,
                ),
                Item::Copy(
                    &self.keep[i_wbp],
                    0,
                    &self.keep[self.i_ple_conv],
                    (self.live_slot * self.ple_conv_bytes) as u64,
                    self.ple_conv_bytes as u64,
                ),
            ],
            1,
        )?;
        if n_kept == 1 {
            return Ok(self.step(gpu, kept[0], pos0)?.1);
        }
        if n_kept < 8 {
            let (_, s1) = self.step_verify_slice(gpu, kept, pos0, None)?;
            let s2 = self.commit_state(gpu, n_kept)?;
            return Ok(s1 + s2);
        }
        // Re-advance recurrent state cleanly across `kept[0..n_kept]` via middle-chunk prefill!
        let e = self.cfg.n_embd as usize;
        let hc_dim = self.cfg.hc_dim() as usize;
        let hc = hc_dim / e;
        let pe_dim = self.cfg.ple_emb_dim() as usize;
        let pos = pos0 as usize;
        let mut res_in = vec![0.0f32; n_kept * hc_dim];
        let mut emb_tmp = vec![0.0f32; e];
        for (mi, &tok) in kept.iter().enumerate() {
            self.embed_token(tok, &mut emb_tmp);
            for s in 0..hc {
                let dst = (mi * hc + s) * e;
                res_in[dst..dst + e].copy_from_slice(&emb_tmp);
            }
        }
        let ple_buf = if let Some(ref mut ple) = self.ple_table {
            let mut buf = vec![0.0f32; n_kept * pe_dim];
            let hist_end = pos.min(self.tok_hist.len());
            let mut tmp_hist: Vec<u32> = self.tok_hist[hist_end.saturating_sub(2)..hist_end].to_vec();
            let mut all_rows = Vec::with_capacity(n_kept * self.cfg.ple_n_heads as usize);
            for &tok in kept {
                all_rows.extend_from_slice(&self.cfg.ple_row_indices(tok, &tmp_hist));
                tmp_hist.push(tok);
            }
            ple.gather_into(&all_rows, &mut buf)?;
            Some(buf)
        } else {
            None
        };
        let pf = self.prefill.as_mut().unwrap();
        gpu.write_buf(pf.buf(pf.i_pf_res_hc), bytemuck::cast_slice(&res_in))?;
        if let Some(ref pb) = ple_buf {
            gpu.write_buf(pf.buf(pf.i_pf_ple_emb), bytemuck::cast_slice(pb))?;
        }
        let frame = [pos0, self.live_slot as u32, self.n_state_slots as u32, n_kept as u32, 0, 0, 0, 0];
        gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
        let pf_mode = if pf.can_skip_last_tail() { 1 } else { 0 };
        pf.run_chunk_mode_stream(gpu, Some(&self.keep), self.moe_streamer.as_mut(), pos, n_kept, false, pf_mode)
    }

    /// Commit `n_kept` verified tokens:
    /// - On Apple Silicon `ReplaySSM`: replays ONLY the `n_kept` accepted recurrent GDN/conv/PLE state updates
    ///   in place on `slot 0` (`< 0.3 ms`, zero GEMV / MoE / QSA, saving `262 MiB` of ring snapshots)!
    /// - On multi-slot ring (`!replay_ssm`): O(1) circular slot advance.
    fn replay_cmd(&self, n_kept: usize) -> Option<&RecordedCmd> {
        if n_kept <= 8 && self.cmd_replay_ssm_8.is_some() {
            self.cmd_replay_ssm_8.as_ref()
        } else {
            self.cmd_replay_ssm.as_ref()
        }
    }

    fn prepare_commit_state(&mut self, gpu: &Gpu, n_kept: usize) -> Result<Option<&RecordedCmd>> {
        if n_kept == 0 || n_kept > self.batch_m {
            bail!("invalid commit n_kept={n_kept} (batch_m={})", self.batch_m);
        }
        if let Some(ref mut streamer) = self.moe_streamer {
            streamer.commit_verified_tokens(n_kept);
        }
        if self.replay_ssm {
            let rmode = 0x5000_0000u32 | (n_kept as u32); // 0x4000_0000 replay_commit | 0x1000_0000 state_only
            let mut frame = [0u32; 24];
            frame[1] = self.live_slot as u32;
            frame[2] = self.n_state_slots as u32;
            frame[6] = rmode;
            gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
            return Ok(self.replay_cmd(n_kept));
        }
        self.live_slot = (self.live_slot + n_kept) % self.n_state_slots;
        Ok(None)
    }

    pub fn commit_state(&mut self, gpu: &Gpu, n_kept: usize) -> Result<f64> {
        if let Some(cmd) = self.prepare_commit_state(gpu, n_kept)? {
            return gpu.submit_recorded(cmd);
        }
        Ok(0.0)
    }

    /// Commit `kept_toks` (`1..=batch_m`) from a linear `step_verify_slice` / `step_batch` pass and record `tok_hist`.
    pub fn commit_linear_tokens(&mut self, gpu: &Gpu, kept_toks: &[u32], start_pos: u32) -> Result<f64> {
        let n_kept = kept_toks.len();
        let secs = self.commit_state(gpu, n_kept)?;
        if self.tok_hist.len() < start_pos as usize + n_kept {
            self.tok_hist.resize(start_pos as usize + n_kept, 0);
        }
        self.tok_hist[start_pos as usize..start_pos as usize + n_kept].copy_from_slice(kept_toks);
        self.record_kv_written(start_pos as usize, kept_toks, false);
        Ok(secs)
    }

    /// Commit an accepted path `path_slots[0..n_kept]` (`path_slots[0] == 0`) from a `step_verify_tree` pass,
    /// compacting QSA KV, `idx_raw`/`idx_pool`, and DFlash-2 taps while replaying PLE & GDN state along `path_slots`.
    pub fn commit_tree_path(
        &mut self,
        gpu: &Gpu,
        accepted_toks: &[u32],
        path_slots: &[u8],
        start_pos: u32,
    ) -> Result<f64> {
        let n_kept = path_slots.len();
        if n_kept == 0 || n_kept > self.batch_m.min(16) || accepted_toks.len() != n_kept {
            bail!("invalid tree commit path len={n_kept}");
        }
        let mut pack = 0u64;
        for (i, &sl) in path_slots.iter().enumerate() {
            pack |= ((sl as u64) & 15) << (i * 4);
        }
        let (cs, ds, _) = self.commit_state_and_df2_taps(gpu, true, n_kept, start_pos, Some(pack), false)?;
        if self.tok_hist.len() < start_pos as usize + n_kept {
            self.tok_hist.resize(start_pos as usize + n_kept, 0);
        }
        self.tok_hist[start_pos as usize..start_pos as usize + n_kept].copy_from_slice(accepted_toks);
        self.record_kv_written(start_pos as usize, accepted_toks, false);
        if self.dflash2.is_some() {
            self.record_df2_kv_written(start_pos as usize, accepted_toks);
        }
        Ok(cs + ds)
    }

    /// Commit both `ReplaySSM` recurrent state (`n_kept`) and `DFlash-2` verified tap KV (`n_kept` at `start_pos`).
    /// When `tree_path_pack` is `Some(pack)`, `cmd_replay_ssm` also compacts QSA KV, `idx_raw`/`idx_pool`, and
    /// `DFlash-2` tap rows along the accepted tree slots `pack` (16×4-bit nibbles, low 32 bits in `frame[12]`,
    /// high 32 bits in `frame[15]`) before `DFlash-2` tap encoding runs!
    fn prepare_state_commit_only(
        &mut self,
        gpu: &Gpu,
        do_state: bool,
        n_kept: usize,
        start_pos: u32,
        tree_path_pack: Option<u64>,
    ) -> Result<bool> {
        if !do_state {
            return Ok(false);
        }
        if n_kept == 0 || n_kept > self.batch_m {
            bail!("invalid commit n_kept={n_kept} (batch_m={})", self.batch_m);
        }
        if let Some(ref mut streamer) = self.moe_streamer {
            streamer.commit_verified_tokens(n_kept);
        }
        if self.replay_ssm {
            let is_tree = tree_path_pack.is_some();
            let rmode = 0x5000_0000u32
                | (if is_tree { Q4_RMODE_TREE } else { 0 })
                | (n_kept as u32);
            let (mflag, mmode, rpos) = if is_tree && self.mrope_delta != 0 {
                let rp = (start_pos as i32 - self.mrope_delta).max(0) as u32;
                (0x8000_0000u32, 1u32, rp)
            } else {
                (0u32, 0u32, 0u32)
            };
            let pack = tree_path_pack.unwrap_or(0);
            let mut frame = [0u32; 24];
            frame[0] = start_pos;
            frame[1] = self.live_slot as u32;
            frame[2] = self.n_state_slots as u32;
            frame[3] = mflag;
            frame[4] = mmode;
            frame[5] = rpos;
            frame[6] = rmode;
            frame[12] = pack as u32;
            frame[15] = (pack >> 32) as u32;
            gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
            Ok(true)
        } else {
            self.live_slot = (self.live_slot + n_kept) % self.n_state_slots;
            Ok(false)
        }
    }

    fn commit_state_and_df2_taps(
        &mut self,
        gpu: &Gpu,
        do_state: bool,
        n_kept: usize,
        start_pos: u32,
        tree_path_pack: Option<u64>,
        async_commit: bool,
    ) -> Result<(f64, f64, Option<vk::GpuCmdTicket>)> {
        let want_sc = self.prepare_state_commit_only(gpu, do_state, n_kept, start_pos, tree_path_pack)?;
        let state_cmd = if want_sc {
            self.replay_cmd(n_kept)
        } else {
            None
        };
        let df2_small_cmd = if let Some(ref df2) = self.dflash2 {
            df2.prepare_commit_staged_taps(gpu, n_kept, start_pos)?
        } else {
            None
        };

        match (state_cmd, df2_small_cmd) {
            (Some(sc), Some(dc)) => {
                #[cfg(target_os = "macos")]
                if async_commit {
                    let tk = gpu.submit_recorded_pair_async(sc, dc)?;
                    return Ok((0.0, 0.0, Some(tk)));
                }
                let _ = async_commit;
                let s = gpu.submit_recorded_pair(sc, dc)?;
                Ok((s * 0.5, s * 0.5, None))
            }
            (Some(sc), None) => {
                if self.dflash2.is_some() && n_kept > 0 {
                    let s1 = gpu.submit_recorded(sc)?;
                    let s2 = self.dflash2.as_ref().unwrap().commit_staged_taps(gpu, n_kept, start_pos)?;
                    Ok((s1, s2, None))
                } else {
                    #[cfg(target_os = "macos")]
                    if async_commit {
                        let tk = gpu.submit_recorded_async(sc)?;
                        return Ok((0.0, 0.0, Some(tk)));
                    }
                    let s1 = gpu.submit_recorded(sc)?;
                    Ok((s1, 0.0, None))
                }
            }
            (None, Some(dc)) => {
                #[cfg(target_os = "macos")]
                if async_commit {
                    let tk = gpu.submit_recorded_async(dc)?;
                    return Ok((0.0, 0.0, Some(tk)));
                }
                let s2 = gpu.submit_recorded(dc)?;
                Ok((0.0, s2, None))
            }
            (None, None) => {
                let s2 = if let Some(ref df2) = self.dflash2 {
                    df2.commit_staged_taps(gpu, n_kept, start_pos)?
                } else {
                    0.0
                };
                Ok((0.0, s2, None))
            }
        }
    }

    /// Run one lightweight MTP KV catch-up step reading `h` already staged in `i_mtp_h_in`.
    fn mtp_catchup_staged(&self, gpu: &Gpu, tok: u32, pos: u32) -> Result<f64> {
        let cmd = self.cmd_mtp_kv_only.as_ref().context("MTP not loaded")?;
        let mut emb = vec![0.0f32; self.cfg.n_embd as usize];
        self.embed_token(tok, &mut emb);
        gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb))?;
        let frame = [pos, 0u32, 0u32, 0u32];
        gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&frame))?;
        gpu.submit_recorded(cmd)
    }

    /// Run one full MTP draft step reading `h` already staged in `i_mtp_h_in` (zero WC CPU readback!).
    fn mtp_draft_staged(&self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, f64)> {
        let cmd = self.cmd_mtp_step.as_ref().context("MTP not loaded")?;
        let mut emb = vec![0.0f32; self.cfg.n_embd as usize];
        self.embed_token(tok, &mut emb);
        gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb))?;
        let frame = [pos, 0u32, 0u32, 0u32];
        gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&frame))?;
        let secs = gpu.submit_recorded(cmd)?;
        let mut dtok = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_mtp_argmax], bytemuck::cast_slice_mut(&mut dtok))?;
        Ok((dtok[0], secs))
    }

    /// Issue non-blocking `madvise(MADV_WILLNEED)` for the PLE rows of `tokens` (capped at `max_toks`)
    /// when `PleTable` is memory-mapped. Safe no-op in `pread` mode so background `PreadPool` state is untouched.
    pub fn prefetch_mmap_ple(&mut self, tokens: &[u32], max_toks: usize) {
        let Some(ref mut ple) = self.ple_table else {
            return;
        };
        if !ple.is_mmap() || tokens.is_empty() {
            return;
        }
        let n = tokens.len().min(max_toks);
        let mut tmp_hist: Vec<u32> = Vec::with_capacity(2 + n);
        let mut rows = Vec::with_capacity(n * self.cfg.ple_n_heads as usize);
        for &tok in &tokens[..n] {
            let h_start = tmp_hist.len().saturating_sub(2);
            rows.extend_from_slice(&self.cfg.ple_row_indices(tok, &tmp_hist[h_start..]));
            tmp_hist.push(tok);
        }
        // Pass <=256-row slices so `PleTable::start_prefetch` issues `MADV_WILLNEED` at `step = 1`
        // (100% of pages instead of 25%).
        for ch in rows.chunks(256) {
            ple.start_prefetch(ch);
        }
    }

    /// Batched XMX Cooperative Matrix prefill of `prompt` tokens (chunks up to `PF_CHUNK = 2048`),
    /// returning `(predicted_next_token, gpu_secs)`. Uses dense FA2 while `pos0+n <= 2050` and
    /// XMX Sparse QSA (Lightning Indexer + 3-pass radix top-512 + sparse FA2) for all longer contexts!
    pub fn prefill_fast(&mut self, gpu: &Gpu, prompt: &[u32], with_mtp: bool) -> Result<(u32, f64)> {
        self.prefill_fast_ex(gpu, prompt, with_mtp, true, true, None)
    }

    fn prefill_fast_ex(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        with_mtp: bool,
        run_out_head: bool,
        save_mid_anchors: bool,
        // Runs between chunks; `false` cancels the prefill. It may use the pass's scratch, but not the live state.
        between: Option<&mut dyn FnMut(&mut Self) -> Result<bool>>,
    ) -> Result<(u32, f64)> {
        let tail = if run_out_head { PrefillTailHead::Argmax } else { PrefillTailHead::None };
        let (pred, secs, _) = self.prefill_fast_ex_inner(gpu, prompt, with_mtp, tail, save_mid_anchors, between, None, None)?;
        Ok((pred, secs))
    }

    /// Deferred final-chunk DFlash-2 tap commit: `(pos, skipped, slice_len)`.
    /// Returns `(pred_tok, total_gpu_secs, tail_ran_in_chunk)`.
    #[allow(clippy::too_many_arguments)]
    fn prefill_fast_ex_inner(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        with_mtp: bool,
        tail_head: PrefillTailHead,
        save_mid_anchors: bool,
        // Runs between chunks; `false` cancels the prefill. It may use the pass's scratch, but not the live state.
        mut between: Option<&mut dyn FnMut(&mut Self) -> Result<bool>>,
        mut defer_final_df2: Option<&mut Option<(usize, usize, usize)>>,
        next_ple_tokens: Option<&[u32]>,
    ) -> Result<(u32, f64, bool)> {
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        let e = self.cfg.n_embd as usize;
        let hc = self.cfg.hc_mult as usize;
        let hc_dim = self.cfg.hc_dim() as usize;
        let pe_dim = self.cfg.ple_emb_dim() as usize;

        let mut pos = self.tok_hist.len();
        if pos + prompt.len() > self.ctx as usize {
            bail!("prompt len {} at pos {pos} exceeds ctx {}", prompt.len(), self.ctx);
        }
        if with_mtp && self.has_mtp && pos == 0 {
            gpu.write_buf(&self.keep[self.i_mtp_h_in], &vec![0u8; hc_dim * 4])?;
        }

        let log_pf = std::env::var_os("LUNATIC_LOG_PREFILL").is_some();
        let t_pf_all = std::time::Instant::now();
        let (mut s_emb, mut s_ple, mut s_gpu, mut s_df2, mut s_anc, mut s_m1) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
        let mut n_chunks = 0usize;
        let mut total_gpu_secs = 0.0f64;
        let mut off = 0usize;
        let chunk_cap = self.prefill.as_ref().map(|pf| pf.chunk_cap()).unwrap_or(PF_CHUNK);
        // Upstream's `anchor_stride(chunk_cap)` fixes the periodic cadence; our `PromptHints` plan
        // supplies the structural (`PromptEnd`/`PinnedBase`) anchors and spaces the periodic ones.
        let periodic_stride = anchor_stride(chunk_cap);
        let mut last_periodic_pos = pos;
        let total_end = pos + prompt.len();
        let df2_win_start = self
            .dflash2
            .as_ref()
            .map(|df2| total_end.saturating_sub(df2.cfg.sliding_window))
            .unwrap_or(0);
        // Structural hints only (`max_periodic = 0`): upstream's chunk-end periodic cadence
        // (`anchor_stride(chunk_cap)`) owns the periodic anchors so prefill never splits a chunk
        // at an arbitrary offset (which would change the floating-point path vs a cold run).
        let split_at = self.split_at.take();
        let anchor_targets: Vec<(usize, prefix_cache::AnchorKind, usize)> = if save_mid_anchors {
            let mut t = self.prompt_hints.plan_prefill_anchors(total_end, pos, 1, periodic_stride.min(2048), 0);
            // A split costs one more pass (~50 ms on an M5 Pro); a breakpoint this close to the prompt end saves less.
            t.retain(|&(p, kind)| kind != prefix_cache::AnchorKind::Structural || total_end - p >= MIN_BREAKPOINT_TAIL);
            let mut t: Vec<_> = t.into_iter().map(|(p, kind)| (p, kind, KNOWN)).collect();
            // The spare is worth its pass when the slot pool has room beyond this prompt's chunk ends,
            // prompt end and turn end — either empty slots or evictable rank-0 middle chunk ends.
            let avail = self
                .prefix_slots
                .iter()
                .enumerate()
                .filter(|&(i, s)| {
                    s.tokens.is_empty()
                        || (!s.park.held()
                            && s.kind != prefix_cache::AnchorKind::PinnedBase
                            && !self.is_bank_tip(i, prefix_cache::AnchorKind::PromptEnd)
                            && !(s.kind == prefix_cache::AnchorKind::GenEnd
                                && self.is_bank_tip(i, prefix_cache::AnchorKind::GenEnd))
                            && !(s.worth == KNOWN && self.anchor_cost(i) >= KNOWN * MIN_SPLIT_GAIN)
                            && !(s.worth == GUESS && self.is_last_chunk_end(i)))
                })
                .count();
            let keeps_spare = prompt.len() >= SPARE_MIN_PREFILL
                && self.prefix_slots.len() >= prompt.len() / periodic_stride + 3
                && avail >= 1;
            let spare = keeps_spare.then(|| total_end - SPARE_TAIL);
            for (at, worth) in [(split_at, KNOWN), (spare, SPARE)] {
                let Some(at) = at.filter(|&at| at > pos && at < total_end) else { continue };
                match t.iter_mut().find(|a| a.0 == at) {
                    Some(a) => a.2 = a.2.max(worth),
                    None => t.push((at, prefix_cache::AnchorKind::Structural, worth)),
                }
            }
            t.sort_unstable_by_key(|a| a.0);
            t
        } else {
            Vec::new()
        };
        let mut next_anchor_idx = 0usize;

        let mut precomputed_ple_rows: Option<Vec<u32>> = None;
        if let Some(ref mut ple) = self.ple_table {
            let first_rem = match anchor_targets.first().map(|&(tp, ..)| tp.saturating_sub(pos)) {
                Some(d) if d > 0 && d < prompt.len() => d,
                _ => prompt.len(),
            };
            let first_n = safe_idx_ring_chunk(pos, first_rem.min(chunk_cap));
            if first_n >= 8 {
                let mut tmp_hist: Vec<u32> = self.tok_hist[pos.saturating_sub(2)..pos].to_vec();
                let mut rows0 = Vec::with_capacity(first_n * self.cfg.ple_n_heads as usize);
                for &tok in &prompt[..first_n] {
                    rows0.extend_from_slice(&self.cfg.ple_row_indices(tok, &tmp_hist));
                    tmp_hist.push(tok);
                }
                if ple.is_mmap() {
                    for ch in rows0.chunks(256) {
                        ple.start_prefetch(ch);
                    }
                } else {
                    ple.start_prefetch(&rows0);
                }
                precomputed_ple_rows = Some(rows0);
            }
        }

        let mut tail_ran = false;
        while off < prompt.len() {
            if self.is_cancelled() {
                if let Some(ref mut ple) = self.ple_table {
                    ple.finish_prefetch();
                }
                self.clear_pending_live_anchors();
                bail!("generation cancelled during prefill");
            }
            let rem = prompt.len() - off;
            let next_target = anchor_targets.get(next_anchor_idx).copied();
            let step_to_target = next_target.map(|(tp, ..)| tp.saturating_sub(pos));
            let eff_rem = match step_to_target {
                Some(d) if d > 0 && d < rem => d,
                _ => rem,
            };
            let can_use_pf = self.prefill.is_some() && eff_rem >= 8;
            if !can_use_pf {
                // Fall back to M=1 for tiny tail (< 8 tokens) or short step to a structural anchor
                let tok = prompt[off];
                let t_m1 = std::time::Instant::now();
                let (pred, s) = self.step(gpu, tok, pos as u32)?;
                total_gpu_secs += s;
                if let Some(ref df2) = self.dflash2 {
                    total_gpu_secs += df2.commit_staged_taps(gpu, 1, pos as u32)?;
                    self.record_df2_kv_written(pos, &[tok]);
                }
                if with_mtp && self.has_mtp {
                    total_gpu_secs += self.mtp_catchup_staged(gpu, tok, pos as u32)?;
                    total_gpu_secs += gpu.submit_recorded(&self.cmd_copy_res_to_mtp[0])?;
                    self.record_kv_written(pos, &[tok], true);
                }
                s_m1 += t_m1.elapsed().as_secs_f64();
                pos += 1;
                off += 1;
                if let Some((tp, kind, worth)) = next_target {
                    if pos == tp && off < prompt.len() {
                        if with_mtp && self.has_mtp {
                            self.mtp_kv_len = pos as u32;
                        }
                        let _ = self.save_mid_prefill_anchor(gpu, with_mtp && self.has_mtp, kind, worth);
                        next_anchor_idx += 1;
                    }
                }
                if off == prompt.len() {
                    if with_mtp && self.has_mtp {
                        self.mtp_kv_len = pos as u32;
                    }
                    return Ok((pred, total_gpu_secs, false));
                }
                continue;
            }

            let cur_chunk_cap = self.prefill.as_ref().map(|pf| pf.chunk_cap()).unwrap_or(PF_CHUNK);
            let chunk_n = safe_idx_ring_chunk(pos, eff_rem.min(cur_chunk_cap));
            let slice = &prompt[off..off + chunk_n];
            let is_middle_chunk = off + chunk_n < prompt.len();
            let want_mtp_emb = with_mtp && self.has_mtp;

            // Start async PLE prefetch before `embed_token` for chunks not pre-populated ahead of the loop
            // (e.g., chunks after an initial `< 8` M=1 step, or chunks `c >= 1` when `between.is_some()`).
            if self.ple_table.is_some() && precomputed_ple_rows.is_none() {
                let expected_len = chunk_n * self.cfg.ple_n_heads as usize;
                let mut tmp_hist: Vec<u32> = self.tok_hist[pos.saturating_sub(2)..pos].to_vec();
                let mut r = Vec::with_capacity(expected_len);
                for &tok in slice {
                    r.extend_from_slice(&self.cfg.ple_row_indices(tok, &tmp_hist));
                    tmp_hist.push(tok);
                }
                let ple = self.ple_table.as_mut().unwrap();
                if !ple.has_prefetch_in_flight() {
                    if ple.is_mmap() {
                        for ch in r.chunks(256) {
                            ple.start_prefetch(ch);
                        }
                    } else {
                        ple.start_prefetch(&r);
                    }
                }
                precomputed_ple_rows = Some(r);
            }

            let t_emb = std::time::Instant::now();
            // Zero-copy direct UMA token embedding + replicated `res_hc [chunk_n, hc, e]` write
            // (eliminates up to 80 MiB of per-chunk `Vec<f32>` page-fault zero-fill + `memcpy`).
            {
                let eb = self.emb_bytes.as_bytes();
                let (canon, rb, esc) = (self.emb_canon, self.emb_row_bytes, self.emb_scale);
                let pf = self.prefill.as_ref().unwrap();
                let res_bytes = chunk_n * hc_dim * std::mem::size_of::<f32>();
                gpu.write_buf_with(pf.buf(pf.i_pf_res_hc), 0, res_bytes, |dst_bytes| {
                    let res_out: &mut [f32] = bytemuck::cast_slice_mut(dst_bytes);
                    if chunk_n >= 32 {
                        let n_workers = 4usize.min(chunk_n.div_ceil(16)).max(1);
                        let rows_per = chunk_n.div_ceil(n_workers);
                        std::thread::scope(|sc| {
                            for (tok_ch, out_ch) in slice.chunks(rows_per).zip(res_out.chunks_mut(rows_per * hc_dim)) {
                                sc.spawn(move || {
                                    for (mi, &tok) in tok_ch.iter().enumerate() {
                                        let base = mi * hc_dim;
                                        let row = &eb[tok as usize * rb..(tok as usize + 1) * rb];
                                        dequant_row(canon, row, &mut out_ch[base..base + e]);
                                        if esc != 1.0 { for v in &mut out_ch[base..base + e] { *v *= esc; } }
                                        let (first, rest) = out_ch[base..base + hc_dim].split_at_mut(e);
                                        for s in 0..(hc - 1) {
                                            rest[s * e..(s + 1) * e].copy_from_slice(first);
                                        }
                                    }
                                });
                            }
                        });
                    } else {
                        for (mi, &tok) in slice.iter().enumerate() {
                            let base = mi * hc_dim;
                            let row = &eb[tok as usize * rb..(tok as usize + 1) * rb];
                            dequant_row(canon, row, &mut res_out[base..base + e]);
                        if esc != 1.0 { for v in &mut res_out[base..base + e] { *v *= esc; } }
                            let (first, rest) = res_out[base..base + hc_dim].split_at_mut(e);
                            for s in 0..(hc - 1) {
                                rest[s * e..(s + 1) * e].copy_from_slice(first);
                            }
                        }
                    }
                })?;
                if want_mtp_emb {
                    let tok_bytes = chunk_n * e * std::mem::size_of::<f32>();
                    let src_res = pf.buf(pf.i_pf_res_hc);
                    gpu.write_buf_with(pf.buf(pf.i_pf_tok_emb), 0, tok_bytes, |dst_bytes| {
                        let tok_out: &mut [f32] = bytemuck::cast_slice_mut(dst_bytes);
                        let mut row_tmp = vec![0u8; e * std::mem::size_of::<f32>()];
                        for mi in 0..chunk_n {
                            gpu.read_buf_at(src_res, (mi * hc_dim * std::mem::size_of::<f32>()) as u64, &mut row_tmp)
                                .expect("copy res_hc[0] -> pf_tok_emb");
                            tok_out[mi * e..(mi + 1) * e].copy_from_slice(bytemuck::cast_slice(&row_tmp));
                        }
                    })?;
                }
            }

            let ch_emb = t_emb.elapsed().as_secs_f64();
            s_emb += ch_emb;
            let mut ch_ple = 0.0f64;
            // Prepare PLE row indices and compute next-chunk prefetch rows (if any).
            // When NVMe `pread` prefetch is in flight on macOS resident prefill, overlap `ple.gather_into`
            // directly with asynchronous Layer-0 GPU execution (Layer 0 never reads `i_pf_ple_emb`, as PLE
            // runs on Layer 1) so cold short/medium prefills hide ~1.5-4 ms of SSD latency behind Layer 0!
            let mut ple_cur_rows: Option<Vec<u32>> = None;
            let mut ple_next_rows: Option<Vec<u32>> = None;
            let mut overlap_ple_l0 = false;
            if self.ple_table.is_some() {
                let expected_len = chunk_n * self.cfg.ple_n_heads as usize;
                let all_rows = match precomputed_ple_rows.take() {
                    Some(r) if r.len() == expected_len => r,
                    _ => {
                        let mut tmp_hist: Vec<u32> = self.tok_hist[pos.saturating_sub(2)..pos].to_vec();
                        let mut r = Vec::with_capacity(expected_len);
                        for &tok in slice {
                            r.extend_from_slice(&self.cfg.ple_row_indices(tok, &tmp_hist));
                            tmp_hist.push(tok);
                        }
                        r
                    }
                };
                overlap_ple_l0 = cfg!(target_os = "macos")
                    && self.moe_streamer.is_none()
                    && self.prefill.as_ref().is_some_and(|pf| pf.has_ple_cut())
                    && self.ple_table.as_ref().is_some_and(|p| !p.is_mmap() && p.has_prefetch_in_flight())
                    && std::env::var("LUNATIC_NO_ASYNC_PLE").ok().as_deref() != Some("1");
                if is_middle_chunk && between.is_none() {
                    let next_off = off + chunk_n;
                    let next_pos = pos + chunk_n;
                    let next_rem = prompt.len() - next_off;
                    let mut next_a = next_anchor_idx;
                    while let Some(&(tp, ..)) = anchor_targets.get(next_a) {
                        if tp <= next_pos {
                            next_a += 1;
                        } else {
                            break;
                        }
                    }
                    let next_eff_rem = match anchor_targets.get(next_a).map(|&(tp, ..)| tp.saturating_sub(next_pos)) {
                        Some(d) if d > 0 && d < next_rem => d,
                        _ => next_rem,
                    };
                    let next_n = safe_idx_ring_chunk(next_pos, next_eff_rem.min(chunk_cap));
                    if next_n >= 8 {
                        let next_slice = &prompt[next_off..next_off + next_n];
                        let mut pf_hist: Vec<u32> = if slice.len() >= 2 {
                            slice[slice.len() - 2..].to_vec()
                        } else {
                            let mut h = self.tok_hist[pos.saturating_sub(1)..pos].to_vec();
                            h.extend_from_slice(slice);
                            h[h.len().saturating_sub(2)..].to_vec()
                        };
                        let mut next_rows = Vec::with_capacity(next_n * self.cfg.ple_n_heads as usize);
                        for &ntok in next_slice {
                            next_rows.extend_from_slice(&self.cfg.ple_row_indices(ntok, &pf_hist));
                            pf_hist.push(ntok);
                        }
                        ple_next_rows = Some(next_rows);
                    }
                } else if !is_middle_chunk && between.is_none() {
                    if let Some(next_toks) = next_ple_tokens.filter(|t| !t.is_empty()) {
                        let n = next_toks.len().min(512);
                        let mut pf_hist: Vec<u32> = Vec::with_capacity(2 + n);
                        let mut next_rows = Vec::with_capacity(n * self.cfg.ple_n_heads as usize);
                        for &ntok in &next_toks[..n] {
                            let hs = pf_hist.len().saturating_sub(2);
                            next_rows.extend_from_slice(&self.cfg.ple_row_indices(ntok, &pf_hist[hs..]));
                            pf_hist.push(ntok);
                        }
                        ple_next_rows = Some(next_rows);
                    }
                }
                if !overlap_ple_l0 {
                    let t_ple = std::time::Instant::now();
                    let ple_bytes = chunk_n * pe_dim * std::mem::size_of::<f32>();
                    let pf = self.prefill.as_ref().unwrap();
                    let ple = self.ple_table.as_mut().unwrap();
                    gpu.try_write_buf_with(pf.buf(pf.i_pf_ple_emb), 0, ple_bytes, |dst_bytes| {
                        ple.gather_into(&all_rows, bytemuck::cast_slice_mut(dst_bytes))
                    })?;
                    ch_ple = t_ple.elapsed().as_secs_f64();
                    self.ple_io_secs += ch_ple;
                    s_ple += ch_ple;
                    if let Some(next_rows) = ple_next_rows.take() {
                        if ple.is_mmap() {
                            for ch in next_rows.chunks(256) {
                                ple.start_prefetch(ch);
                            }
                        } else {
                            ple.start_prefetch(&next_rows);
                        }
                        if is_middle_chunk {
                            precomputed_ple_rows = Some(next_rows);
                        }
                    }
                } else {
                    ple_cur_rows = Some(all_rows);
                }
            }

            let t_ch_gpu = std::time::Instant::now();
            let pf_mode;
            let chain_tail = !is_middle_chunk && !matches!(tail_head, PrefillTailHead::None);
            if chain_tail {
                if let (PrefillTailHead::Ranked(k), Some(i_cfg)) = (tail_head, self.i_lm_cfg) {
                    gpu.write_buf(&self.keep[i_cfg], bytemuck::cast_slice(&[k, 0u32, 0u32, 0u32]))?;
                }
            }
            {
                let tail_cmd = if chain_tail {
                    match tail_head {
                        PrefillTailHead::None => None,
                        PrefillTailHead::Argmax => Some(&self.cmd_out_head),
                        PrefillTailHead::Ranked(_) => self.cmd_out_ranked_m1.as_ref(),
                        PrefillTailHead::FullLogits => Some(&self.cmd_out_logits_m1),
                    }
                } else {
                    None
                };
                let pf = self.prefill.as_mut().unwrap();
                let frame = [pos as u32, self.live_slot as u32, self.n_state_slots as u32, chunk_n as u32, 0, 0, 0, 0];
                gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
                // Skip unread final-layer (`blk.39`) Q/FA2/MoE tail on middle chunks, and skip rows `0..n-1`
                // of final-layer FFN on the prompt-ending chunk when MTP is inactive!
                pf_mode = if is_middle_chunk && !want_mtp_emb && pf.can_skip_last_tail() {
                    1
                } else if !is_middle_chunk && !want_mtp_emb && chunk_n > 1 && pf.can_skip_last_ffn() {
                    4
                } else {
                    0
                };
                let ple_bytes = chunk_n * pe_dim * std::mem::size_of::<f32>();
                let ple_ref = &mut self.ple_table;
                let ple_io_ref = &mut self.ple_io_secs;
                let mut prep_ple_fn = |ple_buf: &vk::Buf| -> Result<()> {
                    let t_ple = std::time::Instant::now();
                    let ple = ple_ref.as_mut().unwrap();
                    let cur_rows = ple_cur_rows.as_ref().unwrap();
                    gpu.try_write_buf_with(ple_buf, 0, ple_bytes, |dst_bytes| {
                        ple.gather_into(cur_rows, bytemuck::cast_slice_mut(dst_bytes))
                    })?;
                    let dt = t_ple.elapsed().as_secs_f64();
                    ch_ple = dt;
                    *ple_io_ref += dt;
                    s_ple += dt;
                    if let Some(next_rows) = ple_next_rows.take() {
                        if ple.is_mmap() {
                            for ch in next_rows.chunks(256) {
                                ple.start_prefetch(ch);
                            }
                        } else {
                            ple.start_prefetch(&next_rows);
                        }
                        if is_middle_chunk {
                            precomputed_ple_rows = Some(next_rows);
                        }
                    }
                    Ok(())
                };
                let prep_opt: Option<&mut dyn FnMut(&vk::Buf) -> Result<()>> = if overlap_ple_l0 {
                    Some(&mut prep_ple_fn)
                } else {
                    None
                };
                total_gpu_secs += pf.run_chunk_mode_stream_with_tail_and_ple(
                    gpu,
                    Some(&self.keep),
                    self.moe_streamer.as_mut(),
                    pos,
                    chunk_n,
                    want_mtp_emb,
                    pf_mode,
                    tail_cmd,
                    prep_opt,
                )?;
                if tail_cmd.is_some() {
                    tail_ran = true;
                }
            }
            let ch_gpu = t_ch_gpu.elapsed().as_secs_f64();
            s_gpu += ch_gpu;
            let t_df2 = std::time::Instant::now();
            if let Some(ref df2) = self.dflash2 {
                let skipped = df2_win_start.saturating_sub(pos).min(chunk_n);
                if !is_middle_chunk && defer_final_df2.is_some() {
                    if let Some(slot) = defer_final_df2.as_deref_mut() {
                        *slot = Some((pos, skipped, chunk_n));
                    }
                } else {
                    if skipped < chunk_n {
                        total_gpu_secs +=
                            df2.commit_staged_taps_from(gpu, skipped, chunk_n - skipped, (pos + skipped) as u32)?;
                    }
                    self.record_df2_kv_written_from(pos, slice, skipped);
                }
            }
            let ch_df2 = t_df2.elapsed().as_secs_f64();
            s_df2 += ch_df2;

            self.tok_hist.extend_from_slice(slice);
            self.record_kv_written(pos, slice, with_mtp && self.has_mtp);
            pos += chunk_n;
            off += chunk_n;
            let t_anc = std::time::Instant::now();
            let mut saved_here = false;
            while let Some(&(tp, kind, worth)) = anchor_targets.get(next_anchor_idx) {
                if pos >= tp {
                    if is_middle_chunk && pos == tp {
                        if with_mtp && self.has_mtp {
                            self.mtp_kv_len = pos as u32;
                        }
                        let _ = self.save_mid_prefill_anchor(gpu, with_mtp && self.has_mtp, kind, worth);
                        last_periodic_pos = pos;
                        saved_here = true;
                    }
                    next_anchor_idx += 1;
                } else {
                    break;
                }
            }
            if save_mid_anchors && !saved_here && is_middle_chunk && pos.saturating_sub(last_periodic_pos) >= periodic_stride {
                if with_mtp && self.has_mtp {
                    self.mtp_kv_len = pos as u32;
                }
                let _ = self.save_mid_prefill_anchor(
                    gpu,
                    with_mtp && self.has_mtp,
                    prefix_cache::AnchorKind::Periodic,
                    GUESS,
                );
                last_periodic_pos = pos;
            }
            let ch_anc = t_anc.elapsed().as_secs_f64();
            s_anc += ch_anc;
            n_chunks += 1;
            if log_pf {
                eprintln!(
                    "qwen4: pf chunk #{n_chunks} pos={}..{} n={chunk_n} mode={pf_mode} | gpu={:.1}ms emb={:.1}ms ple={:.1}ms df2={:.1}ms anc={:.1}ms",
                    pos - chunk_n, pos, ch_gpu * 1e3, ch_emb * 1e3, ch_ple * 1e3, ch_df2 * 1e3, ch_anc * 1e3
                );
            }
            if let Some(between) = between.as_deref_mut().filter(|_| is_middle_chunk) {
                if !between(self)? {
                    if let Some(ref mut ple) = self.ple_table {
                        ple.finish_prefetch();
                    }
                    self.clear_pending_live_anchors();
                    bail!("generation cancelled during prefill");
                }
            }
        }

        if log_pf {
            eprintln!(
                "qwen4: pf total n={} chunks={n_chunks} wall={:.1}ms | gpu={:.1}ms emb={:.1}ms ple={:.1}ms df2={:.1}ms anc={:.1}ms m1={:.1}ms",
                prompt.len(),
                t_pf_all.elapsed().as_secs_f64() * 1e3,
                s_gpu * 1e3,
                s_emb * 1e3,
                s_ple * 1e3,
                s_df2 * 1e3,
                s_anc * 1e3,
                s_m1 * 1e3
            );
        }
        if with_mtp && self.has_mtp {
            self.mtp_kv_len = pos as u32;
        }
        match tail_head {
            PrefillTailHead::None => Ok((0, total_gpu_secs, false)),
            PrefillTailHead::Argmax => {
                if !tail_ran {
                    total_gpu_secs += gpu.submit_recorded(&self.cmd_out_head)?;
                }
                let mut pred = [0u32; 1];
                gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut pred))?;
                Ok((pred[0], total_gpu_secs, true))
            }
            PrefillTailHead::Ranked(_) | PrefillTailHead::FullLogits => Ok((0, total_gpu_secs, tail_ran)),
        }
    }

    pub fn profile_prefill(&mut self, gpu: &Gpu, n: usize) -> Result<()> {
        self.profile_prefill_at(gpu, 0, n)
    }

    pub fn set_prefill_chunk_cap(&mut self, cap: Option<usize>) {
        if let Some(ref mut pf) = self.prefill {
            pf.set_chunk_override(cap);
        }
    }

    /// Effective prefill chunk cap (honoring explicit overrides, env vars, and `n_cap`).
    pub fn prefill_chunk_cap(&self) -> usize {
        self.prefill.as_ref().map(|pf| pf.chunk_cap()).unwrap_or(PF_CHUNK)
    }

    /// Explicit prefill chunk override set via `set_prefill_chunk_cap`, if any.
    #[cfg(target_os = "macos")]
    pub fn prefill_chunk_override(&self) -> Option<usize> {
        self.prefill.as_ref().and_then(|pf| pf.chunk_override())
    }

    /// Number of tokens currently in the live prompt buffer (`tok_hist`).
    pub fn live_prompt_len(&self) -> usize {
        self.tok_hist.len()
    }

    /// Number of tokens restored from the prefix cache into the live prompt buffer.
    pub fn live_restored_len(&self) -> usize {
        self.live_restored_len
    }

    /// Number of prompt tokens passed to `df2.observe_tokens` on the most recent lane admission.
    #[cfg(target_os = "macos")]
    #[doc(hidden)]
    pub fn last_shortlist_observed_len(&self) -> usize {
        self.last_shortlist_observed_len
    }

    pub fn set_cancel_flag(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.cancel_flag = flag;
    }

    /// Whether the PLE table currently has an asynchronous background `pread` prefetch in flight.
    #[doc(hidden)]
    pub fn ple_prefetch_in_flight(&self) -> bool {
        self.ple_table.as_ref().is_some_and(|p| p.has_prefetch_in_flight())
    }

    /// Whether bank `bi` may not be emptied, resized or written: a parked generation or a running lane needs it.
    fn pinned_bank(&self, bi: usize) -> bool {
        self.lane_owns(bi) || self.prefix_slots.iter().any(|a| a.park.held() && !a.tokens.is_empty() && a.bank == AnchorBank::Bank(bi))
    }

    /// Whether a running lane decodes in bank `bi`. Its rows up to `tokens.len()` stay as they are and can be read.
    fn lane_owns(&self, _bi: usize) -> bool {
        #[cfg(target_os = "macos")]
        return self.lanes.as_ref().is_some_and(|l| l.owns(_bi));
        #[cfg(not(target_os = "macos"))]
        false
    }

    fn pinned_bank_count(&self) -> usize {
        (0..self.attn_banks.len()).filter(|&bi| self.pinned_bank(bi)).count()
    }

    /// Room to park one more generation and still serve others: the parked ones, the running one and one free
    /// bank all fit (`--slots >= 3`).
    pub fn can_park(&self) -> bool {
        self.banked() && self.pinned_bank_count() + 2 < self.attn_banks.len()
    }

    /// Park the generation that just ended so the same request can resume it later through the prefix cache
    /// (prompt + the tokens it wrote): pin its turn-end anchor, so neither it nor its history bank is evicted
    /// while other requests run. Returns the lease the parked request owns: releasing it (or dropping it with
    /// the request) unpins the anchor and nothing else. An identical park by another queued request shares the
    /// same pin, which then lasts until both leases are gone. `None` means nothing was pinned and the caller
    /// should resume at once.
    pub fn park_turn_end(&mut self) -> Option<prefix_cache::ParkLease> {
        let len = self.tok_hist.len();
        let need_mtp = self.has_mtp && self.dflash2.is_none() && self.batch_m >= 2;
        let i = self.prefix_slots.iter().position(|a| {
            matches!(a.bank, AnchorBank::Bank(_))
                && a.tokens.len() == len
                && a.tokens[..] == self.tok_hist[..len]
                && (!need_mtp || a.has_mtp)
        })?;
        Some(self.prefix_slots[i].park.pin())
    }

    fn is_cancelled(&self) -> bool {
        self.cancel_flag
            .as_ref()
            .is_some_and(|f| f.load(std::sync::atomic::Ordering::Acquire))
            || cancel::is_cancelled()
    }

    pub fn profile_prefill_at(&mut self, gpu: &Gpu, pos0: usize, n: usize) -> Result<()> {
        self.profile_prefill_only(gpu, pos0, n, &[])
    }

    /// Like `profile_prefill_at`, timing only the categories whose names contain one of `only` (empty = all).
    pub fn profile_prefill_only(&mut self, gpu: &Gpu, pos0: usize, n: usize, only: &[&str]) -> Result<()> {
        if let Some(ref mut pf) = self.prefill {
            let frame = [pos0 as u32, self.live_slot as u32, self.n_state_slots as u32, n as u32, 0, 0, 0, 0];
            gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
            pf.profile_categories_at(gpu, pos0, n, only)?;
        }
        Ok(())
    }

    /// Plain autoregressive streaming generation (`M=1` or XMX CoopMat prefill for prompt).
    pub fn generate_stream(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<SpecStats> {
        self.generate_stream_observed(gpu, prompt, max_new, sample, None, sink)
    }

    /// Single-step target decode. The borrowed distribution predicts the token passed
    /// to the sink, before any temperature or sampling filters, including exact hits.
    pub fn generate_stream_observed(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        mut observe: Option<&mut dyn FnMut(u32, &[f32]) -> Result<()>>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<SpecStats> {
        let exact_hit = if prompt.is_empty() {
            self.take_restored_exact()
        } else {
            self.clear_restored_exact();
            None
        };
        if prompt.is_empty() && exact_hit.is_none() {
            bail!("empty prompt");
        }
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let mut stats = SpecStats::default();
        let mut sampler = sample.filter(|(sc, _)| !sc.is_greedy_plain()).map(|(sc, seed)| (sc, Rng::new(seed)));
        let mut presence = PresencePenalty::from_sample(sample, self.cfg.vocab_size as usize);
        let scored = observe.is_some();
        let need_logits = scored || sampler.is_some();
        let mut logits_buf = Vec::new();
        let t0 = std::time::Instant::now();
        let (mut next_tok, mut pos) = if let Some((ep, _, elog)) = exact_hit {
            let nt = pick_target(ep, &mut sampler, &presence, scored, &mut logits_buf, |buf| {
                *buf = self.materialize_restored_logits(gpu, elog)?;
                Ok(())
            })?;
            (nt, self.tok_hist.len() as u32)
        } else {
            let pos0 = self.tok_hist.len() as u32;
            let raw_pred = if self.prefill.is_some() && prompt.len() >= 16 {
                let (pred, _) = self.prefill_fast(gpu, prompt, false)?;
                pred
            } else {
                let mut off = 0usize;
                let mut nt = 0u32;
                let m = self.batch_m;
                let keep_last_m1 = need_logits;
                if m > 1 && self.cmd_batch.is_some() {
                    while off + m <= prompt.len() - usize::from(keep_last_m1) {
                        let slice = &prompt[off..off + m];
                        let p = pos0 + off as u32;
                        let (preds, _) = self.step_batch(gpu, slice, p)?;
                        self.commit_state(gpu, m)?;
                        for &t in slice { self.tok_hist.push(t); }
                        self.record_kv_written(p as usize, slice, false);
                        nt = preds[m - 1];
                        off += m;
                    }
                }
                while off < prompt.len() {
                    let p = pos0 + off as u32;
                    let (pred, _) = self.step(gpu, prompt[off], p)?;
                    nt = pred;
                    off += 1;
                }
                nt
            };
            let end_pos = pos0 + prompt.len() as u32;
            let nt = pick_target(raw_pred, &mut sampler, &presence, scored, &mut logits_buf, |buf| {
                buf.resize(self.cfg.vocab_size as usize, 0.);
                self.read_full_logits(gpu, buf)
            })?;
            let cap_logits = self.capture_m1_exact_logits(gpu, need_logits.then_some(&logits_buf)).unwrap_or(None);
            let _ = self.save_prefix_ckpt_exact(
                gpu,
                false,
                Some(raw_pred),
                cap_logits,
                prefix_cache::AnchorKind::PromptEnd,
            );
            (nt, end_pos)
        };
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let prompt_end_len = pos as usize;
        for i in 0..max_new {
            if let Some(callback) = observe.as_deref_mut() {
                callback(next_tok, &logits_buf)?;
            }
            presence.record(next_tok);
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx {
                break;
            }
            let (arg, secs) = self.step(gpu, next_tok, pos)?;
            stats.verify_secs += secs;
            stats.rounds += 1;
            next_tok = pick_target(arg, &mut sampler, &presence, scored, &mut logits_buf, |buf| {
                self.read_full_logits(gpu, buf)
            })?;
            pos += 1;
        }
        // Save a distinct turn-end bonus anchor (never allowed to evict PromptEnd/PinnedBase!).
        if self.tok_hist.len() > prompt_end_len && (!self.banked() || self.prefix_slots.len() > self.attn_banks.len()) {
            let _ = self.save_prefix_ckpt_exact(gpu, false, None, None, prefix_cache::AnchorKind::GenEnd);
        }
        Ok(stats)
    }

    /// Prime the GPU-resident prefix cache with `prefix` (reused across all questions in a multi-question decision request).
    pub fn prime_prefix(&mut self, gpu: &Gpu, prefix: &[u32]) -> Result<usize> {
        self.prime_prefix_mode(gpu, prefix, false)
    }

    /// One-off shared prefix (`/v1/decisions`, `/v1/systemone`): snapshot it as an ephemeral
    /// live-only anchor so priming a decision state never selects or evicts a conversation bank.
    pub fn prime_prefix_ephemeral(&mut self, gpu: &Gpu, prefix: &[u32]) -> Result<usize> {
        self.prime_prefix_mode(gpu, prefix, true)
    }

    fn prime_prefix_mode(&mut self, gpu: &Gpu, prefix: &[u32], ephemeral: bool) -> Result<usize> {
        if prefix.len() < prefix_cache::MIN_ANCHOR_LEN {
            return Ok(0);
        }
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let want_mtp = self.has_mtp && self.dflash2.is_none();
        let hit = self.restore_prefix_or_reset_ex(gpu, prefix, want_mtp, true)?;
        let suffix = &prefix[hit..];
        let keep_mtp = want_mtp && (self.tok_hist.is_empty() || self.mtp_kv_len as usize == self.tok_hist.len());
        if !suffix.is_empty() {
            let pos0 = self.tok_hist.len() as u32;
            if self.prefill.is_some() && suffix.len() >= 8 {
                // `run_out_head == false`: a prime only needs the state, not logits.
                let _ = self.prefill_fast_ex(gpu, suffix, keep_mtp, false, !ephemeral, None)?;
            } else {
                for (i, &tok) in suffix.iter().enumerate() {
                    let p = pos0 + i as u32;
                    let _ = self.step(gpu, tok, p)?;
                    if let Some(ref df2) = self.dflash2 {
                        df2.commit_staged_taps(gpu, 1, p)?;
                        self.record_df2_kv_written(p as usize, &[tok]);
                    }
                    if keep_mtp {
                        let _ = self.mtp_catchup_staged(gpu, tok, p);
                        let _ = gpu.submit_recorded(&self.cmd_copy_res_to_mtp[0]);
                        self.record_kv_written(p as usize, &[tok], true);
                    }
                }
                if keep_mtp {
                    self.mtp_kv_len = pos0 + suffix.len() as u32;
                }
            }
            if ephemeral {
                let _ = self.save_prefix_ckpt_ephemeral(gpu, keep_mtp);
            } else {
                let _ = self.save_prefix_ckpt(gpu, keep_mtp);
            }
        }
        Ok(hit)
    }

    /// Single-pass evaluation returning `(final_step_logits[..vocab_size], cached_prefix_tokens)`.
    pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        if ids.is_empty() {
            bail!("empty prompt");
        }
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let hit = self.restore_prefix_or_reset(gpu, ids, false)?;
        let suffix = &ids[hit..];
        if suffix.is_empty() {
            if let Some((_, _, elog)) = self.take_restored_exact() {
                let logits = self.materialize_restored_logits(gpu, elog)?;
                return Ok((logits, hit));
            }
        }
        self.clear_restored_exact();
        let pos0 = self.tok_hist.len() as u32;
        if self.prefill.is_some() && suffix.len() >= 8 {
            let _ = self.prefill_fast_ex(gpu, suffix, false, false, false, None)?;
        } else {
            for (i, &tok) in suffix.iter().enumerate() {
                let p = pos0 + i as u32;
                let _ = self.step(gpu, tok, p)?;
                if let Some(ref df2) = self.dflash2 {
                    df2.commit_staged_taps(gpu, 1, p)?;
                    self.record_df2_kv_written(p as usize, &[tok]);
                }
            }
        }
        let _ = gpu.submit_recorded(&self.cmd_out_logits_m1)?;
        // `eval_logits` never syncs a prompt-end anchor, so any mid-prefill `PendingLive` anchors
        // its `prefill_fast` call planted can never be bound; sweep them instead of stranding slots.
        self.clear_pending_live_anchors();
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
        Ok((logits, hit))
    }

    /// Single-sweep segmented evaluation of multiple independent `suffixes` sharing a common `prefix`.
    /// Every suffix attends only to `[0..prefix.len())` plus its own suffix tokens with exact causal masking,
    /// read-only GDN/conv/PLE state reuse, and zero cross-question leakage.
    /// Returns `(per_suffix_logits, total_cached_prefix_tokens)`.
    pub fn eval_logits_batch(
        &mut self,
        gpu: &Gpu,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        if suffixes.iter().any(|s| s.is_empty()) {
            bail!("empty suffix in eval_logits_batch");
        }
        let pos0 = prefix.len();
        if pos0 >= self.ctx as usize || suffixes.iter().any(|s| pos0 + s.len() > self.ctx as usize) {
            bail!("prompt exceeds ctx {}", self.ctx);
        }
        let can_seg = prefix.len() >= 16
            && suffixes.len() > 1
            && self.prefill.is_some();
        if !can_seg {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_cached = 0usize;
            for suf in suffixes {
                let mut full = Vec::with_capacity(prefix.len() + suf.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suf);
                let (logits, hit) = self.eval_logits(gpu, &full)?;
                total_cached += hit;
                out.push(logits);
            }
            return Ok((out, total_cached));
        }

        #[cfg(target_os = "macos")]
        self.flush_lanes(gpu)?; // a prefix that is live already isn't restored, and the sweep writes the drafter's taps
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let ensure_prefix_live = |this: &mut Self| -> Result<()> {
            if this.live_slot != 0
                || this.tok_hist.as_slice() != prefix
                || this.gpu_kv_tokens.as_slice() != prefix
                || this.mrope_delta != 0
            {
                let _ = this.prime_prefix_ephemeral(gpu, prefix)?;
            }
            if this.tok_hist.as_slice() != prefix {
                bail!(
                    "prefix state mismatch after prime_prefix (got {} vs {})",
                    this.tok_hist.len(),
                    prefix.len()
                );
            }
            Ok(())
        };
        ensure_prefix_live(self)?;

        let (chunk_cap, n_cap, seg_table_off, sparse_q_sub, max_union_groups, allow_sparse, top_blk) = {
            let pf = self.prefill.as_ref().unwrap();
            (
                pf.chunk_cap(),
                pf.n_cap(),
                pf.seg_table_off(),
                pf.sparse_q_sub(),
                pf.max_union_groups(),
                pf.allow_sparse(),
                pf.top_blk(),
            )
        };
        // Cap segmented sub-batches at 512 tokens so `qwen4_prefill` keeps the same `hc_sk`/`use_lg`
        // K-reduction schedule as single-question `eval_logits` (`N <= 512`), giving bit-identical parity
        // and 100% batch-size invariance while saturating GPU cores.
        let eff_chunk_cap = chunk_cap.min(n_cap).min(512);
        let ctx_total = self.ctx as usize;
        let max_pool = ctx_total / 4;
        let prefix_pool = pos0 >> 2;
        let use_sparse_at_span = |max_seg_len: usize| -> bool { allow_sparse && (pos0 + max_seg_len) > (top_blk * 4 + 2) };
        let fits_alone = |len: usize| -> bool {
            if len == 0 || pos0 + len > ctx_total {
                return false;
            }
            let sp = use_sparse_at_span(len);
            let n_limit = if sp { eff_chunk_cap.min(sparse_q_sub) } else { eff_chunk_cap };
            let pcount = ((pos0 + len) >> 2) - prefix_pool;
            let grp = len.div_ceil(4);
            len <= n_limit && grp <= max_union_groups && (!sp || prefix_pool + pcount <= max_pool)
        };

        let e = self.cfg.n_embd as usize;
        let hc = self.cfg.hc_mult as usize;
        let hc_dim = self.cfg.hc_dim() as usize;
        let pe_dim = self.cfg.ple_emb_dim() as usize;
        let vocab = self.cfg.vocab_size as usize;

        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut total_cached = 0usize;
        let mut idx = 0usize;

        while idx < suffixes.len() {
            if self.is_cancelled() {
                bail!("decision evaluation cancelled by client");
            }
            if !fits_alone(suffixes[idx].len()) {
                let mut full = Vec::with_capacity(pos0 + suffixes[idx].len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suffixes[idx]);
                let (logits, hit) = self.eval_logits(gpu, &full)?;
                results[idx] = Some(logits);
                total_cached += hit;
                idx += 1;
                continue;
            }

            let mut sub_indices: Vec<usize> = Vec::new();
            let mut sub_n = 0usize;
            let mut sub_max_len = 0usize;
            let mut sub_pools = 0usize;
            let mut sub_groups = 0usize;
            while idx < suffixes.len() && sub_indices.len() < PF_MAX_SEGS {
                let len_j = suffixes[idx].len();
                if len_j == 0 {
                    break;
                }
                let new_n = sub_n + len_j;
                let new_max_len = sub_max_len.max(len_j);
                let pcount_j = ((pos0 + len_j) >> 2) - prefix_pool;
                let grp_j = len_j.div_ceil(4);
                let new_pools = sub_pools + pcount_j;
                let new_groups = sub_groups + grp_j;
                let new_sp = use_sparse_at_span(new_max_len);
                let n_limit = if new_sp { eff_chunk_cap.min(sparse_q_sub) } else { eff_chunk_cap };
                if pos0 + new_n > ctx_total
                    || new_n > n_limit
                    || new_groups > max_union_groups
                    || (new_sp && prefix_pool + new_pools > max_pool)
                {
                    break;
                }
                sub_indices.push(idx);
                sub_n = new_n;
                sub_max_len = new_max_len;
                sub_pools = new_pools;
                sub_groups = new_groups;
                idx += 1;
            }

            ensure_prefix_live(self)?;
            let q_sub = sub_indices.len();
            let max_seg_pcount = ((pos0 + sub_max_len) >> 2) - prefix_pool;
            let max_seg_grp = sub_max_len.div_ceil(4);

            // Pack embeddings, isolated PLE histories (restarted at prefix tail per segment), and frame descriptors.
            let mut res_in = vec![0.0f32; sub_n * hc_dim];
            let mut tok_emb = vec![0.0f32; e];
            let mut frame_buf = vec![0u32; seg_table_off + q_sub * 4];
            frame_buf[0] = pos0 as u32;
            frame_buf[1] = self.live_slot as u32;
            frame_buf[2] = self.n_state_slots as u32;
            frame_buf[3] = (sub_n as u32) | 0x8000_0000 | 0x4000_0000 | 0x2000_0000;
            frame_buf[4] = 2;
            frame_buf[5] = q_sub as u32;
            frame_buf[6] = seg_table_off as u32;
            frame_buf[7] = 0;

            let mut ple_rows = if self.ple_table.is_some() {
                Vec::with_capacity(sub_n * self.cfg.ple_n_heads as usize)
            } else {
                Vec::new()
            };
            let ple_hist_len = self.cfg.ple_ngram_size.saturating_sub(1) as usize;
            let prefix_ple_hist = &prefix[pos0.saturating_sub(ple_hist_len)..pos0];

            let mut cur_off = 0usize;
            let mut cur_pbase = prefix_pool;
            let mut cur_gbase = 0usize;
            let mut seg_ends = Vec::with_capacity(q_sub);

            for (qi, &orig_idx) in sub_indices.iter().enumerate() {
                let suf = suffixes[orig_idx];
                let seg_len = suf.len();
                let seg_pcount = ((pos0 + seg_len) >> 2) - prefix_pool;
                let seg_grp = seg_len.div_ceil(4);

                let stab = seg_table_off + qi * 4;
                frame_buf[stab] = cur_off as u32;
                frame_buf[stab + 1] = seg_len as u32;
                frame_buf[stab + 2] = cur_pbase as u32;
                frame_buf[stab + 3] = cur_gbase as u32;

                let mut tmp_hist: Vec<u32> = if self.ple_table.is_some() {
                    Vec::with_capacity(ple_hist_len + seg_len)
                } else {
                    Vec::new()
                };
                if self.ple_table.is_some() {
                    tmp_hist.extend_from_slice(prefix_ple_hist);
                }

                for (local_j, &tok) in suf.iter().enumerate() {
                    let gtok = cur_off + local_j;
                    self.embed_token(tok, &mut tok_emb);
                    for s in 0..hc {
                        let dst = (gtok * hc + s) * e;
                        res_in[dst..dst + e].copy_from_slice(&tok_emb);
                    }
                    if self.ple_table.is_some() {
                        ple_rows.extend_from_slice(&self.cfg.ple_row_indices(tok, &tmp_hist));
                        tmp_hist.push(tok);
                    }
                    let rp = (pos0 + local_j) as u32;
                    let mb = 8 + gtok * 3;
                    frame_buf[mb] = rp;
                    frame_buf[mb + 1] = rp;
                    frame_buf[mb + 2] = rp;
                }

                seg_ends.push(cur_off + seg_len - 1);
                cur_off += seg_len;
                cur_pbase += seg_pcount;
                cur_gbase += seg_grp;
            }

            let ple_buf = if let Some(ref mut ple) = self.ple_table {
                let t_ple = std::time::Instant::now();
                let mut buf = vec![0.0f32; sub_n * pe_dim];
                ple.gather_into(&ple_rows, &mut buf)?;
                self.ple_io_secs += t_ple.elapsed().as_secs_f64();
                Some(buf)
            } else {
                None
            };

            // Mark live KV beyond `pos0` as scratch before running the segmented sweep.
            self.clear_restored_exact();
            self.gpu_kv_tokens.truncate(pos0);
            self.gpu_mtp_kv_tokens.truncate(pos0);
            self.truncate_df2_kv(pos0);

            {
                let pf = self.prefill.as_mut().unwrap();
                gpu.write_buf(pf.buf(pf.i_pf_res_hc), bytemuck::cast_slice(&res_in))?;
                if let Some(ref pb) = ple_buf {
                    gpu.write_buf(pf.buf(pf.i_pf_ple_emb), bytemuck::cast_slice(pb))?;
                }
                gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame_buf))?;
                let _ = pf.run_chunk_segmented_stream(gpu, &self.keep, self.moe_streamer.as_mut(), pos0, sub_n, q_sub, sub_max_len, max_seg_pcount, max_seg_grp)?;
            }

            let hc_bytes = (hc_dim * 4) as u64;
            for (qi, &orig_idx) in sub_indices.iter().enumerate() {
                let end_tok = seg_ends[qi];
                {
                    let pf = self.prefill.as_ref().unwrap();
                    gpu.run_items(
                        &[Item::Copy(
                            pf.buf(pf.i_pf_res_hc),
                            end_tok as u64 * hc_bytes,
                            &self.keep[self.i_res_hc],
                            0,
                            hc_bytes,
                        )],
                        1,
                    )?;
                }
                let _ = gpu.submit_recorded(&self.cmd_out_logits_m1)?;
                let mut logits = vec![0.0f32; vocab];
                gpu.read_buf(&self.keep[self.i_logits], bytemuck::cast_slice_mut(&mut logits))?;
                results[orig_idx] = Some(logits);
                total_cached += pos0;
            }
        }

        let final_out = results
            .into_iter()
            .enumerate()
            .map(|(i, v)| v.ok_or_else(|| anyhow!("missing logits for segment {i}")))
            .collect::<Result<Vec<_>>>()?;
        Ok((final_out, total_cached))
    }

    /// Multimodal batched XMX prefill with 3D interleaved M-RoPE (`sections=[11,11,10,0]`)
    /// and `ple_image_token_id` PLE lookups for image positions.
    pub fn prefill_fast_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
    ) -> Result<(u32, usize)> {
        let e = self.cfg.n_embd as usize;
        let hc = self.cfg.hc_mult as usize;
        let hc_dim = self.cfg.hc_dim() as usize;
        let pe_dim = self.cfg.ple_emb_dim() as usize;
        let img_ple_tok = self.cfg.ple_image_token_id;

        // Flatten segments into embeddings, PLE token IDs, and 3D M-RoPE positions `(t, y, x)`
        let mut all_embs: Vec<f32> = Vec::new();
        let mut all_ple_toks: Vec<u32> = Vec::new();
        let mut all_mrope: Vec<(u32, u32, u32)> = Vec::new();
        let mut rpos = 0u32;
        let mut emb_tmp = vec![0.0f32; e];
        for seg in segs {
            match seg {
                crate::vision::InputSegment::Text(ids) => {
                    for &tok in *ids {
                        self.embed_token(tok, &mut emb_tmp);
                        all_embs.extend_from_slice(&emb_tmp);
                        all_ple_toks.push(tok);
                        all_mrope.push((rpos, rpos, rpos));
                        rpos += 1;
                    }
                }
                crate::vision::InputSegment::Image(img) => {
                    if img.embds.len() != img.n_tokens * e {
                        bail!("qwen4 image embd dim mismatch: {} vs {}*{e}", img.embds.len(), img.n_tokens);
                    }
                    all_embs.extend_from_slice(&img.embds);
                    let base = rpos;
                    for i in 0..img.n_tokens {
                        let iy = (i / img.nx) as u32;
                        let ix = (i % img.nx) as u32;
                        all_ple_toks.push(img_ple_tok);
                        all_mrope.push((base, base + iy, base + ix));
                    }
                    rpos += img.nx.max(img.ny) as u32;
                }
            }
        }
        let total = all_ple_toks.len();
        if total == 0 {
            bail!("empty multimodal prompt");
        }
        if total > self.ctx as usize {
            bail!("multimodal prompt len {total} exceeds ctx {}", self.ctx);
        }
        if self.prefill.is_none() {
            bail!("Qwen4 multimodal prefill requires XMX CoopMat prefill");
        }
        self.reset_state(gpu)?;
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let chunk_cap = self.prefill.as_ref().unwrap().chunk_cap();

        let mut pos = 0usize;
        while pos < total {
            if self.is_cancelled() {
                bail!("generation cancelled during multimodal prefill");
            }
            let chunk_n = safe_idx_ring_chunk(pos, (total - pos).min(chunk_cap));
            let mut res_in = vec![0.0f32; chunk_n * hc_dim];
            for mi in 0..chunk_n {
                let emb_sl = &all_embs[(pos + mi) * e..(pos + mi + 1) * e];
                for s in 0..hc {
                    let dst = (mi * hc + s) * e;
                    res_in[dst..dst + e].copy_from_slice(emb_sl);
                }
            }
            let ple_buf = if let Some(ref mut ple) = self.ple_table {
                let mut buf = vec![0.0f32; chunk_n * pe_dim];
                let mut tmp_hist: Vec<u32> = self.tok_hist[pos.saturating_sub(2)..pos].to_vec();
                let mut all_rows = Vec::with_capacity(chunk_n * self.cfg.ple_n_heads as usize);
                for &tok in &all_ple_toks[pos..pos + chunk_n] {
                    all_rows.extend_from_slice(&self.cfg.ple_row_indices(tok, &tmp_hist));
                    tmp_hist.push(tok);
                }
                ple.gather_into(&all_rows, &mut buf)?;
                Some(buf)
            } else {
                None
            };

            let mut frame = vec![0u32; 8 + chunk_n * 3];
            frame[0] = pos as u32;
            frame[1] = self.live_slot as u32;
            frame[2] = self.n_state_slots as u32;
            frame[3] = (chunk_n as u32) | 0x8000_0000u32;
            frame[4] = 2u32; // per-token 3D M-RoPE table at frame[8..]
            for mi in 0..chunk_n {
                let (pt, py, px) = all_mrope[pos + mi];
                frame[8 + mi * 3] = pt;
                frame[8 + mi * 3 + 1] = py;
                frame[8 + mi * 3 + 2] = px;
            }
            {
                let pf = self.prefill.as_mut().unwrap();
                gpu.write_buf(pf.buf(pf.i_pf_res_hc), bytemuck::cast_slice(&res_in))?;
                if let Some(ref pb) = ple_buf {
                    gpu.write_buf(pf.buf(pf.i_pf_ple_emb), bytemuck::cast_slice(pb))?;
                }
                gpu.write_buf(pf.buf(pf.i_pf_frame), bytemuck::cast_slice(&frame))?;
                let _ = pf.run_chunk_stream(gpu, &self.keep, self.moe_streamer.as_mut(), pos, chunk_n, false)?;
            }
            self.tok_hist.extend_from_slice(&all_ple_toks[pos..pos + chunk_n]);
            pos += chunk_n;
        }
        self.mrope_delta = total as i32 - rpos as i32;
        let _ = gpu.submit_recorded(&self.cmd_out_head)?;
        let mut pred = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut pred))?;
        Ok((pred[0], total))
    }

    /// Multimodal single-pass logits evaluation for Qwen4-35B-A3B.
    pub fn eval_logits_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
    ) -> Result<(Vec<f32>, usize)> {
        let (_, _) = self.prefill_fast_mm(gpu, segs)?;
        let mut logits = vec![0.0f32; self.cfg.vocab_size as usize];
        self.read_full_logits(gpu, &mut logits)?;
        Ok((logits, 0))
    }

    /// Multimodal streaming generation for Qwen4-35B-A3B (3D M-RoPE prefill + offset-adjusted decode).
    pub fn generate_stream_mm(
        &mut self,
        gpu: &Gpu,
        segs: &[crate::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<usize> {
        let greedy = sample.map(|(sc, _)| sc.is_greedy_plain()).unwrap_or(true);
        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let mut presence = PresencePenalty::from_sample(sample, self.cfg.vocab_size as usize);
        let mut logits_buf = if !greedy { vec![0.0f32; self.cfg.vocab_size as usize] } else { Vec::new() };
        let (mut next_tok, total) = self.prefill_fast_mm(gpu, segs)?;
        if !greedy {
            let (sc, _) = sample.unwrap();
            self.read_full_logits(gpu, &mut logits_buf)?;
            next_tok = sample_penalized(&logits_buf, sc, rng.as_mut().unwrap(), &presence);
        }
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let mut pos = total as u32;
        let mut emitted = 0usize;
        for i in 0..max_new {
            emitted += 1;
            presence.record(next_tok);
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx {
                break;
            }
            let (arg, _) = self.step(gpu, next_tok, pos)?;
            next_tok = if greedy {
                arg
            } else {
                let (sc, _) = sample.unwrap();
                self.read_full_logits(gpu, &mut logits_buf)?;
                sample_penalized(&logits_buf, sc, rng.as_mut().unwrap(), &presence)
            };
            pos += 1;
        }
        Ok(emitted)
    }

    /// Lossless greedy MTP speculative streaming generation (`K = batch_m - 1` draft tokens per round,
    /// `M = batch_m` batched target verification with static-grid 256-expert deduplication,
    /// zero-copy circular state commit, and GPU-resident MTP hidden handoff).
    pub fn generate_stream_mtp(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        max_new: usize,
        n_draft: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<SpecStats> {
        if !self.has_mtp
            || self.batch_m < 2
            || n_draft == 0
            || (!self.tok_hist.is_empty() && self.mtp_kv_len as usize != self.tok_hist.len())
        {
            return self.generate_stream(gpu, prompt, max_new, None, sink);
        }
        let exact_hit = if prompt.is_empty() {
            self.take_restored_exact()
        } else {
            self.clear_restored_exact();
            None
        };
        if prompt.is_empty() && exact_hit.is_none() {
            bail!("empty prompt");
        }
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let m = self.batch_m;
        let k_draft = n_draft.min(m - 1);
        let hc_dim = self.cfg.hc_dim() as usize;
        let mut stats = SpecStats::default();

        // Prefill prompt (or suffix after prefix-cache restore), feeding target hidden states into MTP KV cache!
        let t0 = std::time::Instant::now();
        let pos0 = self.tok_hist.len() as u32;
        let mut pos = pos0;
        let mut next_tok = 0u32;
        if let Some((ep, _, _)) = exact_hit {
            next_tok = ep;
            self.mtp_kv_len = pos;
        } else {
            if self.prefill.is_some() && prompt.len() >= 16 {
                let (pred, _) = self.prefill_fast(gpu, prompt, true)?;
                next_tok = pred;
                pos = pos0 + prompt.len() as u32;
            } else {
                // Only zero i_mtp_h_in on cold start (pos0 == 0); restored prefixes already staged h_{pos0-1}!
                if pos0 == 0 {
                    gpu.write_buf(&self.keep[self.i_mtp_h_in], &vec![0u8; hc_dim * 4])?;
                }
                let mut off = 0usize;
                while off + m <= prompt.len() {
                    if self.is_cancelled() {
                        bail!("generation cancelled by client");
                    }
                    let slice = &prompt[off..off + m];
                    let (preds, _) = self.step_batch(gpu, slice, pos)?;
                    self.commit_state(gpu, m)?;
                    for (mi, &tok) in slice.iter().enumerate() {
                        self.tok_hist.push(tok);
                        if mi > 0 {
                            gpu.submit_recorded(&self.cmd_copy_res_to_mtp[mi - 1])?;
                        }
                        self.mtp_catchup_staged(gpu, tok, pos + mi as u32)?;
                    }
                    self.record_kv_written(pos as usize, slice, true);
                    gpu.submit_recorded(&self.cmd_copy_res_to_mtp[m - 1])?;
                    next_tok = preds[m - 1];
                    pos += m as u32;
                    off += m;
                }
                while off < prompt.len() {
                    let tok = prompt[off];
                    let (pred, _) = self.step(gpu, tok, pos)?;
                    self.mtp_catchup_staged(gpu, tok, pos)?;
                    self.record_kv_written(pos as usize, &[tok], true);
                    gpu.submit_recorded(&self.cmd_copy_res_to_mtp[0])?;
                    next_tok = pred;
                    pos += 1;
                    off += 1;
                }
            }
            self.mtp_kv_len = pos;
            let cap_logits = self.capture_m1_exact_logits(gpu, None).unwrap_or(None);
            let _ = self.save_prefix_ckpt_exact(
                gpu,
                true,
                Some(next_tok),
                cap_logits,
                prefix_cache::AnchorKind::PromptEnd,
            );
        }
        let prompt_end_len = pos as usize;
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        // Emit first token predicted from prompt
        let mut emitted = 0usize;
        if max_new == 0 {
            return Ok(stats);
        }
        if !sink(next_tok) {
            return Ok(stats);
        }
        emitted += 1;

        let mut stopped = false;
        let fused_k1 = k_draft == 1
            && (m == 2 || self.cmd_m2.is_some())
            && self.cmd_mtp_acc_and_draft.is_some()
            && self.cmd_mtp_rej_and_draft.is_some();

        if fused_k1 {
            // Initial draft from prompt-end h (already staged in i_mtp_h_in!) overlapping next_tok PLE prefetch.
            let mut cur_draft = if emitted < max_new && pos + 2 <= self.ctx {
                if let Some(ref mut ple) = self.ple_table {
                    let base_len = (pos as usize).min(self.tok_hist.len());
                    let rows = self.cfg.ple_row_indices(next_tok, &self.tok_hist[base_len.saturating_sub(2)..base_len]);
                    ple.start_prefetch(&rows);
                }
                let (dt, dsecs) = self.mtp_draft_staged(gpu, next_tok, pos)?;
                self.record_kv_written(pos as usize, &[next_tok], true);
                stats.draft_secs += dsecs;
                stats.drafted += 1;
                Some(dt)
            } else {
                None
            };

            let mut emb_ab = vec![0.0f32; 2 * self.cfg.n_embd as usize];
            let mut pending_sync: Option<(bool, u32, u32)> = None;
            while let Some(d0) = cur_draft.take() {
                if emitted >= max_new || pos + 2 > self.ctx {
                    break;
                }
                let batch_toks = [next_tok, d0];
                let (preds, vsecs) = self.step_verify_slice(gpu, &batch_toks, pos, None)?;
                stats.verify_secs += vsecs;
                stats.rounds += 1;

                let acc = preds[0] == d0;
                let n_acc = usize::from(acc);
                stats.accepted += n_acc;
                // Stream d0 BEFORE committing: plain decoding never steps the token a turn ends on (sink stop or the
                // `max_new`-th token), so d0 is committed only if the turn goes on past it.
                let mut end = false;
                let mut keep_d0 = false;
                if acc {
                    if emitted >= max_new || !sink(d0) {
                        stopped = true;
                        end = true;
                    } else {
                        emitted += 1;
                        keep_d0 = emitted < max_new;
                        end = !keep_d0;
                    }
                }
                let n_kept = usize::from(keep_d0) + 1;

                self.commit_state(gpu, n_kept)?;
                for j in 0..n_kept {
                    let p = (pos as usize) + j;
                    if self.tok_hist.len() <= p {
                        self.tok_hist.resize(p + 1, 0);
                    }
                    self.tok_hist[p] = batch_toks[j];
                }
                self.record_kv_written(pos as usize, &batch_toks[..n_kept], false);
                let prev_pos = pos;
                pos += n_kept as u32;
                self.mtp_kv_len = pos;
                pending_sync = Some((keep_d0, d0, prev_pos));

                if end {
                    break;
                }
                if emitted >= max_new {
                    break;
                }
                let bonus = preds[n_acc];
                if !sink(bonus) {
                    stopped = true;
                    break;
                }
                emitted += 1;
                next_tok = bonus;

                if emitted < max_new && pos + 2 <= self.ctx {
                    // Start background PLE prefetch for next_tok while GPU executes ONE fused sync+draft submit!
                    if let Some(ref mut ple) = self.ple_table {
                        let base_len = (pos as usize).min(self.tok_hist.len());
                        let rows = self.cfg.ple_row_indices(next_tok, &self.tok_hist[base_len.saturating_sub(2)..base_len]);
                        ple.start_prefetch(&rows);
                    }
                    let e_dim = self.cfg.n_embd as usize;
                    let fb = [pos, 0u32, 0u32, 0u32];
                    gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&fb))?;
                    let secs = if acc {
                        self.embed_token(d0, &mut emb_ab[..e_dim]);
                        self.embed_token(next_tok, &mut emb_ab[e_dim..]);
                        gpu.write_buf(&self.keep[self.i_mtp_tok_emb_a], bytemuck::cast_slice(&emb_ab))?;
                        let fa = [prev_pos + 1, 0u32, 0u32, 0u32];
                        gpu.write_buf(&self.keep[self.i_mtp_frame_a], bytemuck::cast_slice(&fa))?;
                        gpu.submit_recorded(self.cmd_mtp_acc_and_draft.as_ref().unwrap())?
                    } else {
                        self.embed_token(next_tok, &mut emb_ab[..e_dim]);
                        gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&emb_ab[..e_dim]))?;
                        gpu.submit_recorded(self.cmd_mtp_rej_and_draft.as_ref().unwrap())?
                    };
                    if acc {
                        self.record_kv_written((prev_pos + 1) as usize, &[d0], true);
                    }
                    self.record_kv_written(pos as usize, &[next_tok], true);
                    pending_sync = None;
                    let mut dtok = [0u32; 1];
                    gpu.read_buf(&self.keep[self.i_mtp_argmax], bytemuck::cast_slice_mut(&mut dtok))?;
                    stats.draft_secs += secs;
                    stats.drafted += 1;
                    cur_draft = Some(dtok[0]);
                }
            }
            // Finalize MTP KV & h_in for the last round so turn-end prefix checkpoint is 100% synced!
            if let Some((acc, d0, prev_pos)) = pending_sync {
                if acc {
                    let _ = gpu.submit_recorded(&self.cmd_copy_res_to_mtp[0]);
                    let _ = self.mtp_catchup_staged(gpu, d0, prev_pos + 1);
                    self.record_kv_written((prev_pos + 1) as usize, &[d0], true);
                    let _ = gpu.submit_recorded(&self.cmd_copy_res_to_mtp[1]);
                } else {
                    let _ = gpu.submit_recorded(&self.cmd_copy_res_to_mtp[0]);
                }
                if !self.banked() || self.prefix_slots.len() > self.attn_banks.len() {
                    let _ = self.save_prefix_ckpt_exact(gpu, true, None, None, prefix_cache::AnchorKind::GenEnd);
                }
            }
        } else {
            while emitted < max_new && pos + (m as u32) <= self.ctx {
                // 1. Draft k_draft tokens via MTP (h for d=0 is ALREADY staged in i_mtp_h_in on GPU!),
                //    overlapping background PLE NVMe prefetch for [next_tok, draft[0..k_draft-1]] with GPU compute!
                let mut drafts = Vec::with_capacity(k_draft);
                let mut d_in_tok = next_tok;
                let base_len = (pos as usize).min(self.tok_hist.len());
                let mut pref_hist: Vec<u32> = self.tok_hist[base_len.saturating_sub(2)..base_len].to_vec();
                for d in 0..k_draft {
                    if let Some(ref mut ple) = self.ple_table {
                        let rows = self.cfg.ple_row_indices(d_in_tok, &pref_hist);
                        ple.start_prefetch(&rows);
                    }
                    pref_hist.push(d_in_tok);
                    let (dt, dsecs) = self.mtp_draft_staged(gpu, d_in_tok, pos + d as u32)?;
                    stats.draft_secs += dsecs;
                    drafts.push(dt);
                    d_in_tok = dt;
                    if d + 1 < k_draft {
                        if let Some(ref c) = self.cmd_copy_mtp_chain {
                            stats.draft_secs += gpu.submit_recorded(c)?;
                        }
                    }
                }
                stats.drafted += k_draft;

                // 2. Verify [next_tok, drafts[0..k_draft]] via shape-routed M in {2, 4, 8} trunk pass
                let mut batch_toks = Vec::with_capacity(1 + k_draft);
                batch_toks.push(next_tok);
                batch_toks.extend_from_slice(&drafts);
                let (preds, vsecs) = self.step_verify_slice(gpu, &batch_toks, pos, None)?;
                stats.verify_secs += vsecs;
                stats.rounds += 1;

                // 3. Exact greedy match — stream accepted drafts BEFORE committing so a turn that ends on one
                //    (sink stop or `max_new`-th token) commits only what plain decoding steps!
                let mut n_acc = 0usize;
                while n_acc < k_draft && preds[n_acc] == drafts[n_acc] {
                    n_acc += 1;
                }
                stats.accepted += n_acc;
                let mut n_emitted_drafts = 0usize;
                for &dt in &drafts[..n_acc] {
                    if emitted >= max_new || !sink(dt) {
                        stopped = true;
                        break;
                    }
                    emitted += 1;
                    if emitted >= max_new {
                        stopped = true;
                        break;
                    }
                    n_emitted_drafts += 1;
                }
                let n_kept = 1 + n_emitted_drafts;

                // 4. Zero-copy circular commit of target GDN/conv/PLE state
                self.commit_state(gpu, n_kept)?;

                // Append kept tokens to tok_hist (pos .. pos + n_kept)
                for j in 0..n_kept {
                    let p = (pos as usize) + j;
                    if self.tok_hist.len() <= p {
                        self.tok_hist.resize(p + 1, 0);
                    }
                    self.tok_hist[p] = batch_toks[j];
                }

                // Refresh MTP KV for accepted draft positions pos+1 .. pos+n_emitted_drafts using GPU-side target h copies!
                for j in 1..n_kept {
                    stats.inject_secs += gpu.submit_recorded(&self.cmd_copy_res_to_mtp[j - 1])?;
                    stats.inject_secs += self.mtp_catchup_staged(gpu, batch_toks[j], pos + j as u32)?;
                }
                // Stage target h for next round's draft step 0 directly on GPU!
                stats.inject_secs += gpu.submit_recorded(&self.cmd_copy_res_to_mtp[n_kept - 1])?;
                self.record_kv_written(pos as usize, &batch_toks[..n_kept], true);
                pos += n_kept as u32;
                self.mtp_kv_len = pos;

                // 5. Emit bonus target token (accepted drafts went out before the commit)
                if stopped || emitted >= max_new {
                    break;
                }
                let bonus = preds[n_acc];
                if !sink(bonus) {
                    stopped = true;
                    break;
                }
                emitted += 1;
                next_tok = bonus;
            }
        }

        // Tail fallback if near ctx boundary
        while !stopped && emitted < max_new && pos < self.ctx {
            let (pred, secs) = self.step(gpu, next_tok, pos)?;
            stats.verify_secs += secs;
            stats.rounds += 1;
            let _ = self.mtp_catchup_staged(gpu, next_tok, pos);
            let _ = gpu.submit_recorded(&self.cmd_copy_res_to_mtp[0]);
            self.record_kv_written(pos as usize, &[next_tok], true);
            pos += 1;
            self.mtp_kv_len = pos;
            if !sink(pred) {
                break;
            }
            emitted += 1;
            next_tok = pred;
        }
        if self.tok_hist.len() > prompt_end_len && (!self.banked() || self.prefix_slots.len() > self.attn_banks.len()) {
            let _ = self.save_prefix_ckpt_exact(gpu, true, None, None, prefix_cache::AnchorKind::GenEnd);
        }
        Ok(stats)
    }

    /// Profile per-category isolated GPU timings on M=1 and (if enabled) M=batch_m.
    pub fn profile_categories(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<()> {
        let (_, base_s) = self.step(gpu, tok, pos)?;
        let mut base = 0.0;
        for _ in 0..4 {
            base += self.step(gpu, tok, pos)?.1;
        }
        base /= 4.0;
        let _ = base_s;
        self.profile_steps(gpu, &self.steps_m1, "M=1", base)?;
        if self.steps_batch.is_some() {
            let toks = vec![tok; self.batch_m];
            let mut bm = 0.0;
            for _ in 0..4 {
                bm += self.step_batch(gpu, &toks, pos)?.1;
            }
            bm /= 4.0;
            self.profile_steps(gpu, self.steps_batch.as_ref().unwrap(), &format!("M={}", self.batch_m), bm)?;
        }
        Ok(())
    }

    fn profile_steps(&self, gpu: &Gpu, steps: &[Q4Step], label: &str, base_s: f64) -> Result<()> {
        let mut cats: std::collections::BTreeMap<&'static str, Vec<Item>> = Default::default();
        for Q4Step(pi, push, gx, gy, bar, ind) in steps {
            let b = !self.elide_barriers || *bar;
            let tag = if push.len() == 40 {
                let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                match op {
                    QSA_OP_PREP => "qsa_prep",
                    QSA_OP_IDX_PREP => "qsa_idx_prep",
                    QSA_OP_IDX_SCORE | QSA_OP_IDX_TOPK => "qsa_idx_topk",
                    QSA_OP_ATTN_GATE_Q | QSA_OP_ATTN_GATE_WHT_Q => "qsa_attn_q",
                    _ => "qsa_other",
                }
            } else if push.len() == 24 {
                "gdn_deltarule"
            } else if push.len() == 20 {
                if self.pipes[*pi].n_bufs == 8 {
                    let apply_rw = u32::from_le_bytes(push[16..20].try_into().unwrap());
                    // Bits 24..31 may carry the expert top-k (0 = 8); only the low byte selects gate/up vs down.
                    if apply_rw & 0xFF == 0 { "exps_gate_up" } else { "exps_down" }
                } else {
                    let m_rows = u32::from_le_bytes(push[0..4].try_into().unwrap());
                    if m_rows >= 100_000 { "mm_lm_head" } else { "mm_dense" }
                }
            } else if push.len() == 16 && self.pipes[*pi].n_bufs == 8 {
                "q6kp_lm_head"
            } else if push.len() == 16 && self.pipes[*pi].n_bufs == 11 {
                "ranked_lm_head"
            } else if push.len() == 12 {
                if self.pipes[*pi].n_bufs >= 8 { "mm_moe" } else { "gemv_q8" }
            } else if push.len() == 8 {
                if *gx > 10000 { "kq_lm_head" } else { "kq_dense" }
            } else if push.len() == 32 {
                let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                if self.pipes[*pi].n_bufs == 10 && op == Q4_OP_GEMV_BF16 {
                    "gemv_bf16"
                } else if op == OP_GEMV_F32 && *gx >= 16 {
                    "gemv_f32_router"
                } else {
                    match op {
                        Q4_OP_HC_NORM_Q | Q4_OP_HC_LO_SILU_Q | Q4_OP_HC_GATE_MIX_Q | Q4_OP_HC_COMBINE | Q4_OP_HC_COMBINE_NORM_Q | Q4_OP_HC_UP_GATE_MIX_Q | kernels::qwen4::Q4_OP_HC_UP_MIX_VERIFY => "hc_ops",
                        Q4_OP_PLE_GATE_NORM | Q4_OP_PLE_CONV_ADD => "ple_ops",
                        Q4_OP_GDN_CONV_SILU | Q4_OP_GDN_QK_NORM_GB | Q4_OP_GDN_NORM_GATE_Q => "gdn_ops",
                        Q4_OP_ROUTER_TOP8 | Q4_OP_ROUTER_DEDUP | kernels::qwen4::Q4_OP_ROUTE_VERIFY => "router_ops",
                        Q4_OP_SWIGLU_Q | Q4_OP_MOE_SHEXP_COMBINE | Q4_OP_MOE_COMBINE_NORM_Q => "moe_ops",
                        Q4_OP_WHT128_Q8 => "wht128",
                        _ => "misc_ops",
                    }
                }
            } else {
                "other"
            };
            let item = if let Some((ibuf, ioff)) = ind {
                Item::DispatchIndirect(&self.pipes[*pi], push, &self.keep[*ibuf], *ioff, b)
            } else {
                Item::Dispatch2(&self.pipes[*pi], push, *gx, *gy, b)
            };
            cats.entry(tag).or_default().push(item);
        }

        let mut rows: Vec<(f64, usize, &'static str)> = Vec::new();
        for (name, items) in &cats {
            let n = items.len();
            let rec = gpu.record_items(items)?;
            let _ = gpu.submit_recorded(&rec)?;
            let mut sum = 0.0;
            for _ in 0..3 {
                sum += gpu.submit_recorded(&rec)?;
            }
            rows.push((sum / 3.0 * 1000.0, n, *name));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum_ms: f64 = rows.iter().map(|r| r.0).sum();
        println!(
            "=== Qwen4 per-category GPU time ({label}, full step = {:.2} ms [{:.2} t/s], sum = {:.2} ms) ===",
            base_s * 1000.0,
            if label == "M=1" { 1.0 / base_s } else { self.batch_m as f64 / base_s },
            sum_ms
        );
        for (ms, cnt, name) in rows {
            println!("  {:16}: {:6.2} ms ({:4.1}%) | {:4} dispatches ({:6.1} us/ea)", name, ms, 100.0 * ms / sum_ms, cnt, ms * 1000.0 / cnt as f64);
        }
        Ok(())
    }

    /// Prefill `prompt` after the restored prefix and choose the first token after it, or take what
    /// the cache holds for exactly this prompt. When `defer_post_token` is true, final-chunk DFlash-2
    /// tap commit and `PromptEnd` checkpointing are returned in `PendingFirstToken` so the caller can
    /// emit token 0 to the client first!
    #[allow(clippy::too_many_arguments)]
    fn first_token_inner(
        &mut self,
        gpu: &Gpu,
        prompt: &[u32],
        use_mtp: bool,
        exact_hit: Option<(u32, bool, Option<Vec<f32>>)>,
        sample: Option<&SampleCfg>,
        mut rng: Option<&mut Rng>,
        between: Option<&mut dyn FnMut(&mut Self) -> Result<bool>>,
        defer_post_token: bool,
        next_ple_tokens: Option<&[u32]>,
    ) -> Result<(u32, Option<(bool, u32, bool, Option<(usize, usize, usize)>, usize)>)> {
        let greedy = sample.is_none_or(|sc| sc.temp <= 0.0);
        let mut logits_buf: Vec<f32> = Vec::new();
        let pos0 = self.tok_hist.len() as u32;
        if let Some((ep, _, elog)) = exact_hit {
            let chosen = if greedy {
                ep
            } else {
                let sc = sample.unwrap();
                let lo = self.materialize_restored_logits(gpu, elog)?;
                sample_logits(&lo, sc, rng.as_mut().unwrap())
            };
            Ok((chosen, None))
        } else {
            let raw_pred: u32;
            let mut deferred_df2: Option<(usize, usize, usize)> = None;
            let mut last_row = 0usize;
            let mut have_full_logits = !greedy || self.cmd_lm_full_m1.is_none();
            let verify_bucket = if prompt.len() <= 2 && (self.batch_m == 2 || self.cmd_m2.is_some()) {
                2usize
            } else if prompt.len() <= 4 && (self.batch_m == 4 || self.cmd_m4.is_some()) {
                4usize
            } else if prompt.len() <= 8 && (self.batch_m == 8 || self.cmd_m8.is_some()) {
                8usize
            } else {
                self.batch_m
            };
            let can_small_verify = !use_mtp
                && self.replay_ssm
                && self.cmd_batch.is_some()
                && self.moe_streamer.is_none()
                && self.mrope_delta == 0
                && between.is_none()
                && prompt.len() >= 2
                && prompt.len() <= self.batch_m
                && (pos0 as usize) + verify_bucket <= self.ctx as usize
                && (greedy || self.cmd_verify_logits.contains_key(&(verify_bucket, false)))
                && (prompt.len() < 16 || (cfg!(target_os = "macos") && kernels::qwen4::verify_nax_ok(gpu)));
            let chosen = if can_small_verify {
                if self.is_cancelled() {
                    bail!("generation cancelled by client");
                }
                let v_mode = if greedy {
                    VerifyLogits::Argmax
                } else {
                    ranked_verify_mode_for_sample(sample.unwrap(), verify_bucket)
                };
                let (preds, _) = self.step_verify_impl(gpu, prompt, pos0, None, v_mode)?;
                if let Some(next_toks) = next_ple_tokens {
                    if self.ple_table.is_some() {
                        let next_rows = self.ple_rows_after(&[], next_toks, next_toks.len().min(512), 0, None);
                        if let Some(ref mut ple) = self.ple_table {
                            ple.start_prefetch(&next_rows);
                        }
                    }
                }
                last_row = prompt.len() - 1;
                raw_pred = preds[last_row];
                let out_tok = if greedy {
                    raw_pred
                } else {
                    let sc = sample.unwrap();
                    let mut tiles_buf = Vec::new();
                    let sparse_n = self.read_sorted_lm_tiles(gpu, &mut tiles_buf)?;
                    let lo = self.logits_row(gpu, last_row, &mut logits_buf)?;
                    if let Some(n) = sparse_n {
                        sample_logits_sparse_tiles(lo, &tiles_buf[..n], kernels::qwen4_lm_head::LM_HEAD_TILE_COLS as usize, self.cfg.vocab_size as usize, sc, rng.as_mut().unwrap())
                    } else {
                        sample_logits(lo, sc, rng.as_mut().unwrap())
                    }
                };
                self.commit_linear_tokens(gpu, prompt, pos0)?;
                if let Some(ref df2) = self.dflash2 {
                    let df2_win_start = (pos0 as usize + prompt.len()).saturating_sub(df2.cfg.sliding_window);
                    let skipped = df2_win_start.saturating_sub(pos0 as usize).min(prompt.len());
                    deferred_df2 = Some((pos0 as usize, skipped, prompt.len()));
                }
                // Greedy M=8/16 verify paths and ranked split LM head do not populate all V finite logits in `i_logits`.
                have_full_logits = !greedy && self.i_lm_cfg.is_none();
                out_tok
            } else if self.prefill.is_some() && prompt.len() >= 16 {
                let single_pass_full_logits = !greedy && self.cmd_lm_full_m1.is_some();
                let use_ranked = single_pass_full_logits
                    && sample.is_some_and(|sc| sc.top_k > 0 && sc.top_k <= kernels::qwen4_lm_head::LM_HEAD_RANKED_MAX_K)
                    && self.cmd_out_ranked_m1.is_some()
                    && self.i_lm_cfg.is_some();
                let tail_head = if greedy {
                    PrefillTailHead::Argmax
                } else if use_ranked {
                    PrefillTailHead::Ranked(sample.unwrap().top_k)
                } else if single_pass_full_logits {
                    PrefillTailHead::FullLogits
                } else {
                    PrefillTailHead::Argmax
                };
                let (pred, _, tail_ran) = self.prefill_fast_ex_inner(
                    gpu,
                    prompt,
                    use_mtp,
                    tail_head,
                    true,
                    between,
                    defer_post_token.then_some(&mut deferred_df2),
                    next_ple_tokens,
                )?;
                if greedy {
                    raw_pred = pred;
                    pred
                } else {
                    let sc = sample.unwrap();
                    if use_ranked {
                        if !tail_ran {
                            gpu.write_buf(
                                &self.keep[self.i_lm_cfg.unwrap()],
                                bytemuck::cast_slice(&[sc.top_k, 0u32, 0u32, 0u32]),
                            )?;
                            let _ = gpu.submit_recorded(self.cmd_out_ranked_m1.as_ref().unwrap())?;
                        }
                        let mut am = [0u32; 1];
                        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut am))?;
                        raw_pred = am[0];
                        let mut tiles_buf = Vec::new();
                        let sparse_n = self.read_sorted_lm_tiles(gpu, &mut tiles_buf)?;
                        let lo = self.logits_row(gpu, 0, &mut logits_buf)?;
                        have_full_logits = sparse_n.is_none();
                        if let Some(n) = sparse_n {
                            sample_logits_sparse_tiles(
                                lo,
                                &tiles_buf[..n],
                                kernels::qwen4_lm_head::LM_HEAD_TILE_COLS as usize,
                                self.cfg.vocab_size as usize,
                                sc,
                                rng.as_mut().unwrap(),
                            )
                        } else {
                            sample_logits(lo, sc, rng.as_mut().unwrap())
                        }
                    } else {
                        if single_pass_full_logits && !tail_ran {
                            let _ = gpu.submit_recorded(&self.cmd_out_logits_m1)?;
                        }
                        let lo = self.logits_row(gpu, 0, &mut logits_buf)?;
                        if single_pass_full_logits {
                            let mut best_i = 0usize;
                            let mut best_v = f32::NEG_INFINITY;
                            for (i, &v) in lo.iter().enumerate() {
                                if v > best_v {
                                    best_v = v;
                                    best_i = i;
                                }
                            }
                            raw_pred = best_i as u32;
                        } else {
                            raw_pred = pred;
                        }
                        sample_logits(lo, sc, rng.as_mut().unwrap())
                    }
                }
            } else {
                if use_mtp && pos0 == 0 {
                    gpu.write_buf(&self.keep[self.i_mtp_h_in], &vec![0u8; self.cfg.hc_dim() as usize * 4])?;
                }
                let mut last_pred = 0u32;
                let last_idx = prompt.len().saturating_sub(1);
                for (i, &tok) in prompt.iter().enumerate() {
                    if self.is_cancelled() {
                        bail!("generation cancelled by client");
                    }
                    let p = pos0 + i as u32;
                    let step_mode = if !greedy && i == last_idx {
                        ranked_verify_mode_for_sample(sample.unwrap(), 1)
                    } else {
                        VerifyLogits::Argmax
                    };
                    let (pred, _) = self.step_after_taps_mode(gpu, tok, p, None, step_mode)?;
                    if let Some(ref df2) = self.dflash2 {
                        if defer_post_token && i + 1 == prompt.len() {
                            deferred_df2 = Some((p as usize, 0, 1));
                        } else {
                            df2.commit_staged_taps(gpu, 1, p)?;
                            self.record_df2_kv_written(p as usize, &[tok]);
                        }
                    }
                    if use_mtp {
                        self.mtp_catchup_staged(gpu, tok, p)?;
                        gpu.submit_recorded(&self.cmd_copy_res_to_mtp[0])?;
                        self.record_kv_written(p as usize, &[tok], true);
                    }
                    last_pred = pred;
                }
                if use_mtp {
                    self.mtp_kv_len = pos0 + prompt.len() as u32;
                }
                raw_pred = last_pred;
                if !greedy {
                    let sc = sample.unwrap();
                    let mut tiles_buf = Vec::new();
                    let sparse_n = self.read_sorted_lm_tiles(gpu, &mut tiles_buf)?;
                    let lo = if self.i_lm_cfg.is_some() {
                        self.logits_row(gpu, 0, &mut logits_buf)?
                    } else {
                        self.step_logits_row(gpu, &mut logits_buf)?
                    };
                    last_pred = if let Some(n) = sparse_n {
                        sample_logits_sparse_tiles(lo, &tiles_buf[..n], kernels::qwen4_lm_head::LM_HEAD_TILE_COLS as usize, self.cfg.vocab_size as usize, sc, rng.as_mut().unwrap())
                    } else {
                        sample_logits(lo, sc, rng.as_mut().unwrap())
                    };
                }
                have_full_logits = !greedy && self.i_lm_cfg.is_none();
                last_pred
            };
            if defer_post_token {
                Ok((chosen, Some((use_mtp, raw_pred, have_full_logits, deferred_df2, last_row))))
            } else {
                let _ = self.finish_first_token_ckpt(
                    gpu,
                    (use_mtp, raw_pred, have_full_logits, deferred_df2, last_row),
                    false,
                    None,
                );
                Ok((chosen, None))
            }
        }
    }

    /// Flush deferred final-chunk DFlash-2 tap commit + `PromptEnd` checkpointing after token 0
    /// has been emitted to the client. Returns `true` if `copy_to_lane` was fused into the same GPU copy.
    fn finish_first_token_ckpt(
        &mut self,
        gpu: &Gpu,
        pending: (bool, u32, bool, Option<(usize, usize, usize)>, usize),
        pending_live_only: bool,
        copy_to_lane: Option<usize>,
    ) -> Result<bool> {
        let (use_mtp, raw_pred, have_full_logits, deferred_df2, last_row) = pending;
        if let Some((pos, skipped, chunk_n)) = deferred_df2 {
            if let Some(ref df2) = self.dflash2 {
                if skipped < chunk_n {
                    let _ = df2.commit_staged_taps_from(gpu, skipped, chunk_n - skipped, (pos + skipped) as u32)?;
                }
                if pos + chunk_n <= self.tok_hist.len() {
                    let toks: Vec<u32> = self.tok_hist[pos..pos + chunk_n].to_vec();
                    self.record_df2_kv_written_from(pos, &toks, skipped);
                }
            }
        }
        let vocab = self.cfg.vocab_size as usize;
        let mut cap_logits = if have_full_logits {
            let mut v = vec![0.0f32; vocab];
            gpu.read_buf_at(&self.keep[self.i_logits], (last_row * vocab * 4) as u64, bytemuck::cast_slice_mut(&mut v))
                .ok()
                .map(|()| v)
        } else {
            None
        };
        if last_row > 0 {
            let hc_bytes = (self.cfg.hc_dim() as u64) * 4;
            gpu.run_items(
                &[Item::Copy(
                    &self.keep[self.i_res_hc],
                    last_row as u64 * hc_bytes,
                    &self.keep[self.i_res_hc],
                    0,
                    hc_bytes,
                )],
                1,
            )?;
        }
        if pending_live_only && copy_to_lane.is_none() {
            if self.save_pending_prompt_anchor(gpu, use_mtp, Some(raw_pred), &mut cap_logits)? {
                return Ok(false);
            }
        }
        self.save_prefix_ckpt_exact_inner(
            gpu,
            use_mtp,
            Some(raw_pred),
            cap_logits,
            prefix_cache::AnchorKind::PromptEnd,
            copy_to_lane,
        )
    }

    /// Whether exact multi-child tree rejection sampling is enabled for `T > 0` speculative decoding.
    /// Set stop token IDs for single-lane `DecodeAhead` GPU verification (no-op on non-macOS).
    pub fn set_stop_tokens(&mut self, stops: &[u32]) {
        #[cfg(target_os = "macos")]
        {
            self.stop_tokens.clear();
            self.stop_tokens.extend_from_slice(stops);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = stops;
    }

    /// True when GPU `DecodeAhead` is initialized on this engine instance (always `false` on non-macOS).
    pub fn decode_ahead_active(&self) -> bool {
        #[cfg(target_os = "macos")]
        {
            self.decode_ahead.is_some()
        }
        #[cfg(not(target_os = "macos"))]
        {
            false
        }
    }

    /// True when sampled verification should run on GPU via `Q4_DA_OP == 3` (`reject_pipe`, exact
    /// multi-child residual rejection `walk_drafts_reject`) so GPU `DecodeAhead` and CPU
    /// `LUNATIC_DECODE_AHEAD=0` match bit-for-bit without losing `spec_reject` acceptance rate.
    #[cfg(target_os = "macos")]
    pub(super) fn use_gpu_reject(&self, cfg: &SampleCfg) -> bool {
        self.spec_reject
            && self.relax_think.is_none()
            && !cfg.has_presence_penalty()
            && crate::sample::is_sampled_temp_f32(cfg.temp)
            && cfg.top_k > 0
            && cfg.top_k <= crate::spec_gpu::SPEC_TOP_K as u32
    }

    /// Extract exact sorted Top-64 `(val, id)` pairs on CPU matching `qwen4_decode_ahead.metal` OP 0
    /// bit-for-bit (both compact surviving-tile mode and full-vocab mode).
    #[cfg(target_os = "macos")]
    pub(super) fn cpu_extract_top64(
        row_lg: &[f32],
        sparse_tiles: Option<&[u32]>,
        vocab: usize,
    ) -> [crate::spec_gpu::TopPair; crate::spec_gpu::SPEC_TOP_K] {
        use crate::spec_gpu::{TopPair, SPEC_TOP_K};
        let mut best = [TopPair::default(); SPEC_TOP_K];
        let mut insert = |v: f32, id: u32| {
            if !v.is_finite() {
                return;
            }
            let last = best[SPEC_TOP_K - 1];
            if v < last.val || (v == last.val && id >= last.id) {
                return;
            }
            let mut pos = SPEC_TOP_K - 1;
            while pos > 0 {
                let prev = best[pos - 1];
                if v > prev.val || (v == prev.val && id < prev.id) {
                    best[pos] = prev;
                    pos -= 1;
                } else {
                    break;
                }
            }
            best[pos] = TopPair { val: v, id };
        };
        match sparse_tiles {
            Some(tiles) => {
                let tc = kernels::qwen4_lm_head::LM_HEAD_TILE_COLS as usize;
                for &t in tiles {
                    let base = (t as usize) * tc;
                    let end = (base + tc).min(vocab);
                    for col in base..end {
                        insert(row_lg[col], col as u32);
                    }
                }
            }
            None => {
                for (col, &v) in row_lg[..vocab].iter().enumerate() {
                    insert(v, col as u32);
                }
            }
        }
        best
    }

    /// Execute single-lane `[Target Verify -> (extract_top64) -> GPU Verify -> commit_prep -> ReplaySSM]`
    /// on Ticket 1 (preserving Layer-0 PLE overlap via `submit_runs_gated_async`), immediately chain
    /// `tail_cmd` (`draft_prep + DFlash-2 tap commit [+ 5 draft layers [+ head]]`) on Ticket 2, wait ONLY
    /// for Ticket 1, and return `(SpecLaneOut, Option<new_rng_state>, main_secs, tail_ticket)`.
    #[cfg(target_os = "macos")]
    #[allow(clippy::too_many_arguments)]
    fn step_verify_da_async(
        &mut self,
        gpu: &Gpu,
        tokens: &[u32],
        pos0: u32,
        tree_opt: Option<&Df2DraftTree>,
        logits_mode: VerifyLogits,
        spec_in: &crate::spec_gpu::SpecLaneIn,
        reject_in: Option<&crate::qwen4_decode_ahead::Q4RejectLaneIn>,
        da_cfg: &crate::qwen4_decode_ahead::Q4DaLaneCfg,
        want_draft_tail: bool,
        include_head: bool,
    ) -> Result<(crate::spec_gpu::SpecLaneOut, Option<u64>, f64, vk::GpuCmdTicket)> {
        let full_logits = !matches!(logits_mode, VerifyLogits::Argmax);
        let n = tokens.len();
        let exact_width = matches!(logits_mode, VerifyLogits::Argmax)
            && (5..=7).contains(&n)
            && self.cmd_verify_exact.get(n).is_some_and(|c| c.is_some());
        let b_m = if exact_width {
            n
        } else if n <= 2 && (self.batch_m == 2 || self.cmd_m2.is_some()) {
            2usize
        } else if n <= 4 && (self.batch_m == 4 || self.cmd_m4.is_some()) {
            4usize
        } else if n <= 8 && (self.batch_m == 8 || self.cmd_m8.is_some()) {
            8usize
        } else {
            self.batch_m
        };
        if pos0 + b_m as u32 > self.ctx {
            bail!("pos0+b_m {} exceeds ctx {}", pos0 + b_m as u32, self.ctx);
        }
        let mut padded = Vec::with_capacity(b_m);
        padded.extend_from_slice(tokens);
        let pad_tok = *tokens.last().unwrap();
        while padded.len() < b_m {
            padded.push(pad_tok);
        }
        let is_tree = tree_opt.is_some_and(|t| !t.is_linear)
            && self.replay_ssm
            && self.gdn_f16
            && b_m <= 16;
        let rmode = 0x2000_0000u32 | (if is_tree { Q4_RMODE_TREE } else { 0 }) | (n as u32);
        let short_limit = (self.cfg.idx_top_k / self.cfg.idx_kpool.max(1)) * 4;
        let is_short = pos0 + (b_m as u32) <= short_limit;
        let logits_key = [(b_m, is_short), (b_m, false)]
            .into_iter()
            .find(|k| full_logits && self.cmd_verify_logits.contains_key(k));

        let used = if n >= 32 { u32::MAX } else { (1u32 << n) - 1 };
        if let Some(i_cfg) = self.i_lm_cfg.filter(|_| logits_key.is_some()) {
            let most = match logits_mode {
                VerifyLogits::Full => 0u32,
                VerifyLogits::Ranked(k) => k,
                VerifyLogits::Argmax => 1u32,
            };
            gpu.write_buf(&self.keep[i_cfg], bytemuck::cast_slice(&[most, used, 0u32, 0u32]))?;
        }
        self.stage_res_and_frame(gpu, &padded, pos0, rmode, is_tree.then(|| tree_opt.unwrap()))?;

        // Upload SpecLaneIn + optional Q4RejectLaneIn + Q4DaLaneCfg and ensure cached DA recordings exist.
        let use_reject_pipe = reject_in.is_some();
        let need_top64 = spec_in.input_mode == crate::spec_gpu::SPEC_INPUT_TOP64 || use_reject_pipe;
        let vc_key = (b_m as u32, used, use_reject_pipe);
        {
            let da = self.decode_ahead.as_ref().unwrap();
            da.write_inputs(gpu, &[*spec_in], &[*da_cfg])?;
            if let Some(rej) = reject_in {
                da.write_reject_inputs(gpu, &[*rej])?;
            }
            if !self.da_single_vc_cache.contains_key(&vc_key) {
                let rec = da.record_verify_and_commit_prep(
                    gpu,
                    false,
                    1,
                    b_m as u32,
                    used,
                    need_top64,
                    use_reject_pipe,
                )?;
                self.da_single_vc_cache.insert(vc_key, rec);
            }
            if self.da_single_dp_cmd.is_none() {
                self.da_single_dp_cmd = Some(da.record_draft_prep(gpu, false, 1)?);
            }
        }

        let allow_async_ple = self.ple_table.as_ref().is_some_and(|p| !p.is_mmap())
            && self.moe_streamer.is_none()
            && std::env::var("LUNATIC_NO_ASYNC_PLE").ok().as_deref() != Some("1");
        let has_split = allow_async_ple && self.l0_split_cmds(b_m, is_short, logits_key).is_some();
        let all_ple_rows = if self.ple_table.is_some() {
            let r = self.build_ple_rows(&padded, n, pos0, tree_opt);
            if has_split {
                if let Some(ref mut ple) = self.ple_table {
                    ple.start_prefetch(&r);
                }
            }
            Some(r)
        } else {
            None
        };
        let need_l0_split = has_split
            && self.ple_table.as_ref().is_some_and(|ple| ple.has_prefetch_in_flight());

        let main_tk = if need_l0_split {
            let replay_cmd = if n <= 8 {
                self.cmd_replay_ssm_8.as_ref().or(self.cmd_replay_ssm.as_ref())
            } else {
                self.cmd_replay_ssm.as_ref()
            }
            .context("DecodeAhead requires ReplaySSM command")?;
            let vc_cmd = &self.da_single_vc_cache[&vc_key];
            let extra_fl_cmd = if full_logits && logits_key.is_none() {
                self.cmd_lm_full_batch.get(b_m).and_then(|o| o.as_ref())
            } else {
                None
            };
            let all_rows = all_ple_rows.as_ref().unwrap();
            let pe_dim = self.cfg.ple_emb_dim() as usize;
            let i_ple_emb = self.i_ple_emb;
            let keep = &self.keep;
            let ple_table = &mut self.ple_table;
            let scratch_ple_in = &mut self.scratch_ple_in;
            let ple_io_secs = &mut self.ple_io_secs;
            let split_pair = if let Some(k) = logits_key {
                self.cmd_verify_logits[&k].split.as_ref()
            } else {
                let s = self.cmd_verify_l0_split_short.get(b_m).filter(|_| is_short).and_then(Option::as_ref);
                s.or_else(|| self.cmd_verify_l0_split.get(b_m).and_then(Option::as_ref))
            }
            .unwrap();
            let (l0_cmd, rest_cmd) = (&split_pair.0, &split_pair.1);
            let mut post_runs = Vec::with_capacity(4);
            post_runs.push(vk::Run::whole(rest_cmd));
            if let Some(fl) = extra_fl_cmd {
                post_runs.push(vk::Run::whole(fl));
            }
            post_runs.push(vk::Run::whole(vc_cmd));
            post_runs.push(vk::Run::whole(replay_cmd));
            gpu.submit_runs_gated_async(&[vk::Run::whole(l0_cmd)], &post_runs, || -> Result<()> {
                if let Some(ple) = ple_table.as_mut() {
                    let t_ple = std::time::Instant::now();
                    scratch_ple_in.resize(b_m * pe_dim, 0.0);
                    ple.gather_into(all_rows, &mut scratch_ple_in[..n * pe_dim])?;
                    for pad_i in n..b_m {
                        scratch_ple_in.copy_within((n - 1) * pe_dim..n * pe_dim, pad_i * pe_dim);
                    }
                    *ple_io_secs += t_ple.elapsed().as_secs_f64();
                    gpu.write_buf(&keep[i_ple_emb], bytemuck::cast_slice(scratch_ple_in))?;
                }
                Ok(())
            })?
        } else {
            if let Some(ref all_rows) = all_ple_rows {
                self.gather_and_upload_ple(gpu, all_rows, b_m, n)?;
            }
            let replay_cmd = if n <= 8 {
                self.cmd_replay_ssm_8.as_ref().or(self.cmd_replay_ssm.as_ref())
            } else {
                self.cmd_replay_ssm.as_ref()
            }
            .context("DecodeAhead requires ReplaySSM command")?;
            let vc_cmd = &self.da_single_vc_cache[&vc_key];
            let extra_fl_cmd = if full_logits && logits_key.is_none() {
                self.cmd_lm_full_batch.get(b_m).and_then(|o| o.as_ref())
            } else {
                None
            };
            let verify_cmd = if let Some(k) = logits_key {
                &self.cmd_verify_logits[&k].whole
            } else if let Some(cmd) = self.cmd_verify_exact.get(b_m).and_then(|c| c.as_ref()) {
                if is_short {
                    self.cmd_verify_exact_short.get(b_m).and_then(|c| c.as_ref()).unwrap_or(cmd)
                } else {
                    cmd
                }
            } else if b_m == 2 && self.cmd_m2.is_some() {
                if is_short {
                    self.cmd_m2_short.as_ref().or(self.cmd_m2.as_ref()).unwrap()
                } else {
                    self.cmd_m2.as_ref().unwrap()
                }
            } else if b_m == 4 && self.cmd_m4.is_some() {
                if is_short {
                    self.cmd_m4_short.as_ref().or(self.cmd_m4.as_ref()).unwrap()
                } else {
                    self.cmd_m4.as_ref().unwrap()
                }
            } else if b_m == 8 && self.cmd_m8.is_some() {
                if is_short {
                    self.cmd_m8_short.as_ref().or(self.cmd_m8.as_ref()).unwrap()
                } else {
                    self.cmd_m8.as_ref().unwrap()
                }
            } else if is_short {
                self.cmd_batch_short.as_ref().or(self.cmd_batch.as_ref()).unwrap()
            } else {
                self.cmd_batch.as_ref().unwrap()
            };
            let mut runs = Vec::with_capacity(4);
            runs.push(vk::Run::whole(verify_cmd));
            if let Some(fl) = extra_fl_cmd {
                runs.push(vk::Run::whole(fl));
            }
            runs.push(vk::Run::whole(vc_cmd));
            runs.push(vk::Run::whole(replay_cmd));
            gpu.submit_runs_async(&runs)?
        };

        // Immediately queue `tail_cmd` on Ticket 2 BEFORE waiting for `main_tk`!
        let dp_cmd = self.da_single_dp_cmd.as_ref().unwrap();
        let df2 = self.dflash2.as_ref().unwrap();
        let mut tail_runs = Vec::with_capacity(4);
        tail_runs.push(vk::Run::whole(dp_cmd));
        if want_draft_tail {
            let Some(dr) = df2.da_tail_runs(n, include_head) else {
                let _ = gpu.settle_async();
                bail!("DecodeAhead single-lane tail runs unavailable for n={n}");
            };
            tail_runs.extend(dr);
        } else {
            let Some(cr) = df2.da_commit_only_run(n) else {
                let _ = gpu.settle_async();
                bail!("DecodeAhead single-lane commit-only run unavailable for n={n}");
            };
            tail_runs.push(cr);
        }
        let tail_tk = match gpu.submit_runs_async(&tail_runs) {
            Ok(tk) => tk,
            Err(err) => {
                let _ = gpu.settle_async();
                return Err(err);
            }
        };

        // Wait ONLY for `main_tk` while `tail_cmd` executes on GPU!
        let main_secs = match gpu.wait_cmd(main_tk) {
            Ok(s) => s,
            Err(err) => {
                let _ = gpu.settle_async();
                return Err(err);
            }
        };
        let outs = match self.decode_ahead.as_ref().unwrap().read_outputs(gpu, 1) {
            Ok(o) => o,
            Err(err) => {
                let _ = gpu.settle_async();
                return Err(err);
            }
        };
        let new_rng = if use_reject_pipe {
            match self.decode_ahead.as_ref().unwrap().read_rng_states(gpu, 1) {
                Ok(v) => Some(v[0]),
                Err(err) => {
                    let _ = gpu.settle_async();
                    return Err(err);
                }
            }
        } else {
            None
        };
        Ok((outs[0], new_rng, main_secs, tail_tk))
    }

    pub fn spec_reject(&self) -> bool {
        self.spec_reject
    }

    /// Enable or disable exact multi-child tree rejection sampling (`true` by default).
    /// Setting `false` uses single-draw verification (`walk_drafts`) for exact seeded-reply identity with plain sampling.
    pub fn set_spec_reject(&mut self, enabled: bool) {
        self.spec_reject = enabled;
        #[cfg(target_os = "macos")]
        self.sync_lane_spec_reject_acceptance();
    }

    /// Discovered `(<think>, </think>)` token IDs from the model vocabulary, if present.
    pub fn think_token_ids(&self) -> (Option<u32>, Option<u32>) {
        (self.think_open_id, self.think_close_id)
    }

    /// Current opt-in `<think>`-only relaxed verification configuration (`None` by default).
    pub fn relax_think(&self) -> Option<RelaxThinkCfg> {
        self.relax_think
    }

    /// Override opt-in `<think>`-only relaxed verification configuration (`None` or invalid disables).
    pub fn set_relax_think(&mut self, cfg: Option<RelaxThinkCfg>) {
        self.relax_think = cfg.filter(RelaxThinkCfg::is_valid);
        #[cfg(target_os = "macos")]
        self.sync_lane_relax_think();
    }

    /// Unified Apple Silicon / Vulkan speculative generation combining:
    /// 1. Native **DFlash 2** block-8 drafter (`dflash-Qwen4-35B-A3B-*.gguf`, `7` proposals/round via candidate-selector
    ///    bilinear Markov path walk + dynamic UMA 49K LM-head shortlist),
    /// 2. Zero-VRAM **`ShadowBurstDrafter`** (`BurstEdit` 3-gram warm-forward-cursor + OpenAI `"prediction"` + JSON/diff
    ///    shadow views + Ratio-of-Sums `SpecGovernor` so even MTP-less GGUFs hit multi-token edit speedups!),
    /// 3. Exact **`temperature > 0` sampling**: one target draw per visited draft, followed down the draft tree (`walk_drafts`),
    /// 4. Fallback to 1-layer `MTP` (`generate_stream_mtp`) when `has_mtp && dflash2.is_none()` and no `prediction` / shadow views.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_stream_spec(
        &mut self,
        gpu: &Gpu,
        sc_tgt: Option<&Sidecar>,
        prompt: &[u32],
        max_new: usize,
        n_draft: usize,
        sample: Option<(&SampleCfg, u64)>,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<SpecStats> {
        if prompt.is_empty() && !self.has_restored_exact() {
            bail!("empty prompt");
        }
        // Presence penalty depends on the exact set of emitted tokens and full unscreened logits;
        // run the exact M=1 full-logits path instead of speculative drafting or Q6KP screening.
        if sample.is_some_and(|(sc, _)| sc.has_presence_penalty()) {
            return self.generate_stream(gpu, prompt, max_new, sample, sink);
        }
        let greedy = sample.map(|(sc, _)| sc.temp <= 0.0).unwrap_or(true);
        let has_pred_or_shadow = prediction_tokens.map(|p| !p.is_empty()).unwrap_or(false) || !shadow_views.is_empty();
        let can_verify = self.batch_m >= 2 && self.cmd_batch.is_some();

        // Unified speculative dispatcher across:
        //   1. `DFlash 2` block-8 diffusion drafter + `ShadowBurstDrafter` (`T == 0` & `T > 0`),
        //   2. `blk.40` MTP neural drafter + `ShadowBurstDrafter` (`T == 0` & `T > 0`, multiline code, tool calls, `"prediction"`),
        //   3. Pure `ShadowBurstDrafter` + `SpecGovernor` on MTP-less GGUFs (`T == 0` & `T > 0`).
        let mtp_synced = self.tok_hist.is_empty() || self.mtp_kv_len as usize == self.tok_hist.len();
        let use_mtp = self.dflash2.is_none() && self.has_mtp && n_draft > 0 && can_verify && mtp_synced;
        if self.dflash2.is_none() && !use_mtp {
            if !has_pred_or_shadow || !can_verify {
                return self.generate_stream(gpu, prompt, max_new, sample, sink);
            }
        } else if !can_verify || (n_draft == 0 && !has_pred_or_shadow) {
            return self.generate_stream(gpu, prompt, max_new, sample, sink);
        }
        // Pure greedy MTP with no `prediction` or `shadow_views` uses the leanest dedicated `fused_k1` loop directly.
        if use_mtp && greedy && !has_pred_or_shadow && self.relax_think.is_none() {
            return self.generate_stream_mtp(gpu, prompt, max_new, n_draft, sink);
        }

        let exact_hit = if prompt.is_empty() {
            self.take_restored_exact()
        } else {
            self.clear_restored_exact();
            None
        };
        let _ple_ka = self.ple_table.as_ref().map(|p| p.enter_active());
        let mut stats = SpecStats::default();
        self.spec_gov.reset_for_request();
        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let mut draft_rng = sample.map(|(_, seed)| Rng::new(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xBF58_476D_1CE4_E5B9));
        let vocab = self.cfg.vocab_size as usize;
        let mut logits_buf: Vec<f32> = Vec::new();
        let mut anchor_emb = vec![0.0f32; self.cfg.n_embd as usize];
        let mut mtp_emb_ab = vec![0.0f32; 2 * self.cfg.n_embd as usize];
        let mut mtp_emb_b = vec![0.0f32; self.cfg.n_embd as usize];

        // ---- Prefill prompt (deferring shortlist/burst setup, final-chunk DF2 commit, and PromptEnd
        //      checkpointing until AFTER token 0 is streamed to the client!) ----
        let t0 = std::time::Instant::now();
        let pos0 = self.tok_hist.len() as u32;
        let (mut cur_tok, pending_ft) = self.first_token_inner(
            gpu,
            prompt,
            use_mtp,
            exact_hit,
            sample.map(|(sc, _)| sc),
            rng.as_mut(),
            None,
            true,
            None,
        )?;
        let prompt_end_len = (pos0 + prompt.len() as u32) as usize;
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 {
            if let Some(p) = pending_ft {
                let _ = self.finish_first_token_ckpt(gpu, p, false, None);
            }
            return Ok(stats);
        }
        let mut gen_tokens = 1usize;
        let cont = sink(cur_tok);
        let will_decode = cont && gen_tokens < max_new;
        if let Some(p) = pending_ft {
            let _ = self.finish_first_token_ckpt(gpu, p, will_decode, None);
        }
        if !will_decode {
            return Ok(stats);
        }

        if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc_tgt) {
            // Start from the loaded shortlist and show it the whole text, including a prefix served from the cache.
            df2.restart_shortlist(gpu, sc)?;
            #[cfg(target_os = "macos")]
            {
                self.shortlist_epoch = self.shortlist_epoch.wrapping_add(1).max(1);
            }
            df2.observe_tokens(gpu, sc, &self.tok_hist)?;
            #[cfg(target_os = "macos")]
            if let Some(bi) = self.live_bank_idx {
                let bank = &mut self.attn_banks[bi];
                bank.shortlist_epoch = self.shortlist_epoch;
                bank.shortlist_observed_len = self.tok_hist.len().min(bank.tokens.len());
            }
            if let Some(pred_toks) = prediction_tokens {
                df2.observe_tokens(gpu, sc, pred_toks)?;
            }
            df2.observe_tokens(gpu, sc, &[cur_tok])?;
        }
        // Build `ShadowBurstDrafter` over prior history + current prompt (`self.tok_hist`) + optional OpenAI `prediction` + shadow views!
        let mut burst = ShadowBurstDrafter::new(&self.tok_hist, prediction_tokens, shadow_views);

        let allow_df2_tree = self.replay_ssm
            && self.gdn_f16
            && self.moe_streamer.is_none()
            && !matches!(
                std::env::var("LUNATIC_QWEN4_TREE").ok().as_deref(),
                Some("0" | "false")
            );
        let max_k = (self.batch_m - 1).min(
            self.dflash2
                .as_ref()
                .map(|d| if allow_df2_tree { 15.min(self.batch_m - 1) } else { d.cfg.block_size - 1 })
                .unwrap_or_else(|| {
                    if has_pred_or_shadow {
                        n_draft.max(7)
                    } else {
                        n_draft.max(1)
                    }
                }),
        );
        let mtp_k_cap = n_draft.min(self.batch_m - 1);
        let mut cur_pos = pos0 + prompt.len() as u32;
        let mut in_think = self.relax_think.is_some_and(|rc| rc.state_after(&self.tok_hist, cur_tok));
        let mut burst_full_streak: u32 = 0;
        let mut wide_strikes: u8 = 0;
        let verify_all_rows = matches!(
            std::env::var("LUNATIC_VERIFY_ROWS").ok().as_deref(),
            Some("all")
        );
        let force_k = std::env::var("LUNATIC_FORCE_K").ok().and_then(|v| v.parse::<usize>().ok());
        let dflash_always = verify_all_rows
            || force_k.is_some()
            || matches!(
                std::env::var("LUNATIC_DFLASH_ALWAYS").ok().as_deref(),
                Some("1" | "true")
            );
        let costs = self.step_costs.map(|t| if greedy && self.relax_think.is_none() { t.greedy } else { t.sampled });
        let fast_wide_verify = gpu.has_nax() || gpu.device_local_heap_bytes() >= (48u64 << 30);
        let mut policy =
            DraftPolicy::new(costs.unwrap_or_else(|| StepCosts::untimed(fast_wide_verify)), costs.is_some());
        // Online VerifyBudget trains on (logit(p_raw), target_accept, cap) matching grow_tree();
        // sampled spec_reject uses Acceptance::LEGACY (calibrated for min(1, p/q)).
        #[cfg(target_os = "macos")]
        let gpu_reject_req = sample.is_some_and(|(sc, _)| self.use_gpu_reject(sc));
        #[cfg(not(target_os = "macos"))]
        let gpu_reject_req = false;
        let use_verify_budget = greedy || !self.spec_reject;
        if use_verify_budget {
            policy.set_acceptance(self.verify_budget.acceptance(!greedy));
        }
        let mut tiles_buf: Vec<u32> = Vec::new();
        let mut pending_commit_tk: Option<vk::GpuCmdTicket> = None;
        let mut pending_df2_commit: Option<(bool, usize, u32, Option<u64>)> = None;
        let mut pending_async_draft: Option<(crate::qwen4_dflash2_gpu::PendingDf2Draft, u32, u32)> = None;
        #[cfg(target_os = "macos")]
        struct PendingSingleDaDraft {
            tail_tk: vk::GpuCmdTicket,
            head_tk: Option<vk::GpuCmdTicket>,
            needs_head: bool,
            max_n_kept: usize,
            anchor_tok: u32,
            ctx_pos: u32,
            deferred_observed: Vec<u32>,
        }
        #[cfg(target_os = "macos")]
        let mut pending_da_draft: Option<PendingSingleDaDraft> = None;
        let drain_pending_commit = |gpu: &Gpu, tk: &mut Option<vk::GpuCmdTicket>, stats: &mut SpecStats| -> Result<()> {
            if let Some(t) = tk.take() {
                stats.inject_secs += gpu.wait_cmd(t)?;
            }
            Ok(())
        };
        #[cfg(target_os = "macos")]
        let drain_pending_da_draft = |this: &mut Self,
                                      gpu: &Gpu,
                                      sc_tgt: Option<&Sidecar>,
                                      pend: &mut Option<PendingSingleDaDraft>,
                                      stats: &mut SpecStats|
         -> Result<()> {
            if let Some(p) = pend.take() {
                let r1 = gpu.wait_cmd(p.tail_tk);
                let r2 = if let Some(htk) = p.head_tk { gpu.wait_cmd(htk) } else { Ok(0.0) };
                match (r1, r2) {
                    (Ok(s1), Ok(s2)) => {
                        stats.draft_secs += s1 + s2;
                        if !p.deferred_observed.is_empty() {
                            if let (Some(df2), Some(sc)) = (&mut this.dflash2, sc_tgt) {
                                df2.observe_tokens(gpu, sc, &p.deferred_observed)?;
                            }
                        }
                    }
                    (Err(e), _) | (_, Err(e)) => {
                        let _ = gpu.settle_async();
                        return Err(e);
                    }
                }
            }
            Ok(())
        };
        let drain_pending_async_draft = |this: &Self,
                                         gpu: &Gpu,
                                         pend: &mut Option<(crate::qwen4_dflash2_gpu::PendingDf2Draft, u32, u32)>,
                                         stats: &mut SpecStats|
         -> Result<()> {
            if let Some((p, _, _)) = pend.take() {
                if let Some(ref df2) = this.dflash2 {
                    stats.draft_secs += df2.drain_pending_draft(gpu, p)?;
                }
            }
            Ok(())
        };
        let flush_pending_df2_commit = |this: &mut Self,
                                        gpu: &Gpu,
                                        pend: &mut Option<(bool, usize, u32, Option<u64>)>,
                                        stats: &mut SpecStats|
         -> Result<()> {
            if let Some((do_st, nk, sp, tp)) = pend.take() {
                let (cs, ds, _) = this.commit_state_and_df2_taps(gpu, do_st, nk, sp, tp, false)?;
                stats.verify_secs += cs;
                stats.inject_secs += ds;
            }
            Ok(())
        };
        let mut df_tree = Df2DraftTree::default();

        // Deferred post-verify `blk.40` MTP KV sync state:
        // - `None`: `i_mtp_h_in` ALREADY holds `h_{cur_pos - 1}` and `blk.40` KV is exact up to `cur_pos`.
        // - `Some((was_mtp_draft, prev_pos, kept_toks))`: `i_res_hc[0..kept_toks.len()]` on GPU holds the
        //   post-blk.39 target states for `prev_pos..prev_pos+kept_toks.len()`; if `was_mtp_draft == true`,
        //   `prev_pos` is already exact in `blk.40` KV (only `1..kept_toks.len()` need KV catchup), whereas
        //   if `was_mtp_draft == false` (a `ShadowBurstDrafter` round), `0..kept_toks.len()` need KV catchup!
        let mut pending_mtp: Option<(bool, u32, Vec<u32>)> = None;

        let flush_pending_mtp = |this: &mut Self, pending: &mut Option<(bool, u32, Vec<u32>)>, stats: &mut SpecStats| -> Result<()> {
            if let Some((was_mtp, prev_p, kept)) = pending.take() {
                let n_k = kept.len();
                if !was_mtp {
                    stats.inject_secs += this.mtp_catchup_staged(gpu, kept[0], prev_p)?;
                    this.record_kv_written(prev_p as usize, &[kept[0]], true);
                }
                for j in 1..n_k {
                    stats.inject_secs += gpu.submit_recorded(&this.cmd_copy_res_to_mtp[j - 1])?;
                    stats.inject_secs += this.mtp_catchup_staged(gpu, kept[j], prev_p + j as u32)?;
                    this.record_kv_written(prev_p as usize + j, &[kept[j]], true);
                }
                stats.inject_secs += gpu.submit_recorded(&this.cmd_copy_res_to_mtp[n_k - 1])?;
                this.mtp_kv_len = prev_p + n_k as u32;
            }
            Ok(())
        };

        stats.log.start();
        while gen_tokens < max_new {
            stats.log.lap(Phase::Other);
            let rem_budget = max_new - gen_tokens;
            let k_cap = max_k.min(rem_budget);
            let min_b = if k_cap >= 1 { 2u32 } else { 1u32 };
            if k_cap == 0 || cur_pos + min_b > self.ctx {
                #[cfg(target_os = "macos")]
                drain_pending_da_draft(self, gpu, sc_tgt, &mut pending_da_draft, &mut stats)?;
                drain_pending_async_draft(self, gpu, &mut pending_async_draft, &mut stats)?;
                flush_pending_df2_commit(self, gpu, &mut pending_df2_commit, &mut stats)?;
                drain_pending_commit(gpu, &mut pending_commit_tk, &mut stats)?;
                if use_mtp {
                    flush_pending_mtp(self, &mut pending_mtp, &mut stats)?;
                }
                if cur_pos >= self.ctx {
                    break;
                }
                stats.log.lap(Phase::Commit);
                // Single-token tail
                let (pred, v_s) = self.step(gpu, cur_tok, cur_pos)?;
                stats.log.lap(Phase::Verify(1));
                stats.log.step(1, 1);
                stats.verify_secs += v_s;
                if let Some(ref df2) = self.dflash2 {
                    stats.inject_secs += df2.commit_staged_taps(gpu, 1, cur_pos)?;
                    self.record_df2_kv_written(cur_pos as usize, &[cur_tok]);
                }
                if use_mtp {
                    stats.inject_secs += self.mtp_catchup_staged(gpu, cur_tok, cur_pos)?;
                    stats.inject_secs += gpu.submit_recorded(&self.cmd_copy_res_to_mtp[0])?;
                    self.record_kv_written(cur_pos as usize, &[cur_tok], true);
                    self.mtp_kv_len = cur_pos + 1;
                }
                let next_t = if greedy {
                    pred
                } else {
                    let (sc, _) = sample.unwrap();
                    logits_buf.resize(vocab, 0.0);
                    self.read_full_logits(gpu, &mut logits_buf)?;
                    sample_logits(&logits_buf, sc, rng.as_mut().unwrap())
                };
                burst.push_committed(&[cur_tok]);
                cur_pos += 1;
                cur_tok = next_t;
                if let Some(rc) = self.relax_think {
                    in_think = rc.advance(in_think, cur_tok);
                }
                gen_tokens += 1;
                if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc_tgt) {
                    df2.observe_tokens(gpu, sc, &[cur_tok])?;
                }
                if !sink(cur_tok) {
                    break;
                }
                continue;
            }

            // Clamp `k_cap` so shape-routed verify bucket (`2`, `4`, `8`, or `16`) never exceeds `self.ctx`!
            let avail_ctx = (self.ctx - cur_pos) as usize;
            let max_fit_k = if avail_ctx >= 16 && self.batch_m >= 16 {
                k_cap.min(15)
            } else if avail_ctx >= 8 {
                k_cap.min(7)
            } else if avail_ctx >= 4 {
                k_cap.min(3)
            } else {
                k_cap.min(1)
            };
            let max_fit_k = force_k.map_or(max_fit_k, |fk| max_fit_k.min(fk));
            let verify_all_rows = verify_all_rows || force_k.is_some();

            let wide_disabled = matches!(
                std::env::var("LUNATIC_WIDE_BURST").ok().as_deref(),
                Some("0") | Some("false")
            );
            let wide_max_toks: usize = if (wide_strikes >= 1 && burst_full_streak >= 1) || burst_full_streak >= 3 {
                192
            } else if gpu.device_local_heap_bytes() >= (28u64 << 30) && burst_full_streak >= 2 {
                96
            } else {
                32
            };
            let can_wide_burst = !wide_disabled
                && wide_strikes < 3
                && greedy
                && !use_mtp
                && burst_full_streak >= 1
                && self.wb_backup.is_some()
                && self.prefill.is_some()
                && self.cmd_out_head_m8.is_some()
                && rem_budget >= 12
                && avail_ctx >= 12;
            let wide_fit_k = if can_wide_burst {
                let pf_cap = self.prefill.as_ref().unwrap().n_cap();
                // Cap `max_b` at `rem_budget` (NOT `1 + rem_budget`) so when all `k = max_b - 1` drafts match at the
                // end of `max_tokens`, `n_kept == full_b` commits in 0.0 ms with ZERO rollback prefill (`bonus_tok` is the final token)!
                let max_b = wide_max_toks
                    .min(pf_cap)
                    .min(avail_ctx)
                    .min(rem_budget);
                let safe_b = crate::qwen4_prefill::safe_idx_ring_chunk(cur_pos as usize, max_b);
                safe_b.saturating_sub(1).max(max_fit_k)
            } else {
                max_fit_k
            };

            // 1. Check high-confidence `ShadowBurstDrafter` proposal first.
            //    When `DFlash-2` is present, only skip DFlash-2 on explicit `from_prediction`, greedy wide-burst
            //    copies, or prompt copies whose online `LookupAcceptance` cumulative chance clears `SURE = 0.90`
            //    across `1 + max_fit_k` rows (`!needs_draft`). All shorter/uncertain matches run DFlash-2 and merge
            //    into the verification tree via `burst_alt` so edit hunk divergences hit a DFlash-2 sibling instead
            //    of falling to `1 tok/step`.
            let burst_prop: Option<BurstProposal> = burst.propose(cur_tok, wide_fit_k);
            let use_burst = if let Some(ref bp) = burst_prop {
                if self.dflash2.is_some() {
                    let allow_wide = can_wide_burst
                        && wide_fit_k > max_fit_k.max(10)
                        && bp.from_prompt
                        && bp.locked_cursor
                        && bp.tokens.len() > max_fit_k.max(10);
                    let sure_copy = bp.from_prompt
                        && bp.match_len >= 3
                        && !LookupAcceptance::needs_draft(
                            &self.lookup_acceptance.chances(!greedy, bp.match_len, max_fit_k.min(bp.tokens.len())),
                            1 + max_fit_k,
                        );
                    bp.from_prediction || allow_wide || sure_copy
                } else if use_mtp {
                    bp.from_prediction || bp.locked_cursor || (bp.match_len >= 5 && bp.tokens.len() >= 2)
                } else {
                    bp.tokens.len() >= 2 && self.spec_gov.allow_spec(bp)
                }
            } else {
                false
            };

            let t_round = std::time::Instant::now();
            let mut used_wide_burst = false;
            let mut used_df2_draft = false;
            let mut ran_df2_draft = false;
            let mut used_df2_tree = false;
            let mut df2_pred_acc_round: f32 = 0.0;
            let mut drafts: Vec<u32> = Vec::with_capacity(wide_fit_k);
            let mut drafted_by_mtp = false;
            stats.log.lap(Phase::Other);
            if use_burst {
                if let Some(ref mut ple) = self.ple_table {
                    let base_len = (cur_pos as usize).min(self.tok_hist.len());
                    let rows = self.cfg.ple_row_indices(cur_tok, &self.tok_hist[base_len.saturating_sub(2)..base_len]);
                    ple.start_prefetch(&rows);
                }
                #[cfg(target_os = "macos")]
                drain_pending_da_draft(self, gpu, sc_tgt, &mut pending_da_draft, &mut stats)?;
                drain_pending_async_draft(self, gpu, &mut pending_async_draft, &mut stats)?;
                flush_pending_df2_commit(self, gpu, &mut pending_df2_commit, &mut stats)?;
                if use_mtp {
                    drain_pending_commit(gpu, &mut pending_commit_tk, &mut stats)?;
                    // Flush prior round's `i_res_hc` -> `blk.40` KV & `i_mtp_h_in` before this burst's verify overwrites `i_res_hc`!
                    flush_pending_mtp(self, &mut pending_mtp, &mut stats)?;
                }
                let bp = burst_prop.as_ref().unwrap();
                let allow_wide_here = can_wide_burst
                    && wide_fit_k > max_fit_k.max(10)
                    && bp.from_prompt
                    && (bp.locked_cursor || bp.from_prediction)
                    && bp.tokens.len() > max_fit_k.max(10);
                let eff_k_lim = if allow_wide_here { wide_fit_k } else { max_fit_k };
                drafts.extend_from_slice(&bp.tokens);
                drafts.truncate(eff_k_lim);
                used_wide_burst = drafts.len() > max_fit_k;
                stats.log.lap(Phase::Commit);
            } else if self.dflash2.is_some() && (dflash_always || policy.want_draft()) {
                if let Some(ref mut ple) = self.ple_table {
                    let base_len = (cur_pos as usize).min(self.tok_hist.len());
                    let rows = self.cfg.ple_row_indices(cur_tok, &self.tok_hist[base_len.saturating_sub(2)..base_len]);
                    ple.start_prefetch(&rows);
                }
                ran_df2_draft = true;
                let allow_tree_here = allow_df2_tree && max_fit_k >= 2;
                // Merge any non-overriding `ShadowBurst` n-gram match (`>= 3`-gram) into the DFlash-2 tree!
                let burst_alt = if allow_tree_here {
                    burst_prop.as_ref().and_then(|bp| {
                        if bp.tokens.is_empty() || bp.match_len < 3 {
                            None
                        } else {
                            let eff_mlen = if bp.from_prediction { bp.match_len.max(64) } else { bp.match_len };
                            Some((bp.tokens.as_slice(), eff_mlen))
                        }
                    })
                } else {
                    None
                };
                let mut stoch = if !greedy && self.spec_reject {
                    sample.zip(draft_rng.as_mut()).map(|((sc, _), drng)| (sc, drng))
                } else {
                    None
                };
                #[cfg(target_os = "macos")]
                let matching_da = match pending_da_draft.take() {
                    Some(p) if p.anchor_tok == cur_tok && p.ctx_pos == cur_pos => Some(p),
                    Some(p) => {
                        pending_da_draft = Some(p);
                        drain_pending_da_draft(self, gpu, sc_tgt, &mut pending_da_draft, &mut stats)?;
                        None
                    }
                    None => None,
                };
                let matching_pend = match pending_async_draft.take() {
                    Some((p, pt, pp)) if pt == cur_tok && pp == cur_pos => Some(p),
                    Some((p, _, _)) => {
                        if let Some(ref df2) = self.dflash2 {
                            stats.draft_secs += df2.drain_pending_draft(gpu, p)?;
                        }
                        None
                    }
                    None => None,
                };
                #[cfg(target_os = "macos")]
                let da_hit_secs = if let Some(da_p) = matching_da {
                    let t_da_wait = std::time::Instant::now();
                    if let Err(e) = gpu.wait_cmd(da_p.tail_tk) {
                        let _ = gpu.settle_async();
                        return Err(e);
                    }
                    if let Some(htk) = da_p.head_tk {
                        if let Err(e) = gpu.wait_cmd(htk) {
                            let _ = gpu.settle_async();
                            return Err(e);
                        }
                    } else if da_p.needs_head {
                        if !da_p.deferred_observed.is_empty() {
                            if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc_tgt) {
                                df2.observe_tokens(gpu, sc, &da_p.deferred_observed)?;
                            }
                        }
                        let head_runs = self.dflash2.as_ref().unwrap().da_head_runs(da_p.max_n_kept)
                            .context("DecodeAhead single-lane head runs missing")?;
                        gpu.submit_runs(&head_runs)?;
                    }
                    let secs = t_da_wait.elapsed().as_secs_f64();
                    self.dflash2.as_mut().unwrap().read_propose_and_grow_tree(
                        gpu,
                        cur_tok,
                        max_fit_k,
                        &policy,
                        verify_all_rows,
                        allow_tree_here,
                        burst_alt,
                        Some(&self.lookup_acceptance),
                        !greedy,
                        stoch.as_mut().map(|(c, r)| (*c, &mut **r)),
                        &mut df_tree,
                    )?;
                    Some(secs)
                } else {
                    None
                };
                #[cfg(not(target_os = "macos"))]
                let da_hit_secs: Option<f64> = None;

                let d_s = if let Some(s) = da_hit_secs {
                    s
                } else if let Some(pend) = matching_pend {
                    self.dflash2.as_mut().unwrap().finish_propose_tree_with_lookup(
                        gpu,
                        pend,
                        max_fit_k,
                        &policy,
                        verify_all_rows,
                        allow_tree_here,
                        burst_alt,
                        Some(&self.lookup_acceptance),
                        !greedy,
                        stoch,
                        &mut df_tree,
                    )?
                } else {
                    self.embed_token(cur_tok, &mut anchor_emb);
                    drain_pending_commit(gpu, &mut pending_commit_tk, &mut stats)?;
                    let pre_commit_spec = if let Some((do_st, nk, sp, tp)) = pending_df2_commit.take() {
                        let want_sc = self.prepare_state_commit_only(gpu, do_st, nk, sp, tp)?;
                        Some((want_sc, nk, sp))
                    } else {
                        None
                    };
                    let pre_c = pre_commit_spec.map(|(wsc, nk, sp)| {
                        let rc = if wsc {
                            if nk <= 8 {
                                self.cmd_replay_ssm_8.as_ref().or(self.cmd_replay_ssm.as_ref())
                            } else {
                                self.cmd_replay_ssm.as_ref()
                            }
                        } else {
                            None
                        };
                        (rc, nk, sp)
                    });
                    self.dflash2.as_mut().unwrap().propose_tree_with_commit_stoch_lookup(
                        gpu,
                        cur_tok,
                        &anchor_emb,
                        cur_pos,
                        pre_c,
                        max_fit_k,
                        &policy,
                        verify_all_rows,
                        allow_tree_here,
                        burst_alt,
                        Some(&self.lookup_acceptance),
                        !greedy,
                        stoch,
                        &mut df_tree,
                    )?
                };
                stats.draft_secs += d_s;
                df2_pred_acc_round = df_tree.raw_pred_acc;
                if df_tree.tokens.len() > 1 {
                    drafts.extend_from_slice(&df_tree.tokens[1..]);
                    used_df2_draft = true;
                    used_df2_tree = !df_tree.is_linear;
                }
            } else if use_mtp {
                drain_pending_async_draft(self, gpu, &mut pending_async_draft, &mut stats)?;
                drain_pending_commit(gpu, &mut pending_commit_tk, &mut stats)?;
                let k_mtp = mtp_k_cap.min(max_fit_k);
                if k_mtp == 1
                    && self.cmd_mtp_acc_and_draft.is_some()
                    && self.cmd_mtp_rej_and_draft.is_some()
                    && pending_mtp.as_ref().is_some_and(|(wm, _, kt)| *wm && kt.len() <= 2)
                {
                    // Single-submit fused `[Copy h0 -> optional kv_catchup(d0) -> Copy h_last -> mtp_draft(cur_tok)]`!
                    let (_, prev_p, kept) = pending_mtp.take().unwrap();
                    if let Some(ref mut ple) = self.ple_table {
                        let base_len = (cur_pos as usize).min(self.tok_hist.len());
                        let rows = self.cfg.ple_row_indices(cur_tok, &self.tok_hist[base_len.saturating_sub(2)..base_len]);
                        ple.start_prefetch(&rows);
                    }
                    let e_dim = self.cfg.n_embd as usize;
                    let fb = [cur_pos, 0u32, 0u32, 0u32];
                    gpu.write_buf(&self.keep[self.i_mtp_frame], bytemuck::cast_slice(&fb))?;
                    let secs = if kept.len() == 2 {
                        let d0 = kept[1];
                        self.embed_token(d0, &mut mtp_emb_ab[..e_dim]);
                        self.embed_token(cur_tok, &mut mtp_emb_ab[e_dim..]);
                        gpu.write_buf(&self.keep[self.i_mtp_tok_emb_a], bytemuck::cast_slice(&mtp_emb_ab))?;
                        let fa = [prev_p + 1, 0u32, 0u32, 0u32];
                        gpu.write_buf(&self.keep[self.i_mtp_frame_a], bytemuck::cast_slice(&fa))?;
                        gpu.submit_recorded(self.cmd_mtp_acc_and_draft.as_ref().unwrap())?
                    } else {
                        self.embed_token(cur_tok, &mut mtp_emb_b);
                        gpu.write_buf(&self.keep[self.i_mtp_tok_emb], bytemuck::cast_slice(&mtp_emb_b))?;
                        gpu.submit_recorded(self.cmd_mtp_rej_and_draft.as_ref().unwrap())?
                    };
                    if kept.len() == 2 {
                        self.record_kv_written((prev_p + 1) as usize, &[kept[1]], true);
                    }
                    self.record_kv_written(cur_pos as usize, &[cur_tok], true);
                    self.mtp_kv_len = cur_pos + 1;
                    let mut dtok = [0u32; 1];
                    gpu.read_buf(&self.keep[self.i_mtp_argmax], bytemuck::cast_slice_mut(&mut dtok))?;
                    stats.draft_secs += secs;
                    drafts.push(dtok[0]);
                    drafted_by_mtp = true;
                } else if k_mtp >= 1 {
                    flush_pending_mtp(self, &mut pending_mtp, &mut stats)?;
                    let mut d_in_tok = cur_tok;
                    let base_len = (cur_pos as usize).min(self.tok_hist.len());
                    let mut pref_hist: Vec<u32> = self.tok_hist[base_len.saturating_sub(2)..base_len].to_vec();
                    for d in 0..k_mtp {
                        if let Some(ref mut ple) = self.ple_table {
                            let rows = self.cfg.ple_row_indices(d_in_tok, &pref_hist);
                            ple.start_prefetch(&rows);
                        }
                        pref_hist.push(d_in_tok);
                        let (dt, dsecs) = self.mtp_draft_staged(gpu, d_in_tok, cur_pos + d as u32)?;
                        if d == 0 {
                            self.record_kv_written(cur_pos as usize, &[cur_tok], true);
                        }
                        stats.draft_secs += dsecs;
                        drafts.push(dt);
                        d_in_tok = dt;
                        if d + 1 < k_mtp {
                            if let Some(ref c) = self.cmd_copy_mtp_chain {
                                stats.draft_secs += gpu.submit_recorded(c)?;
                            }
                        }
                    }
                    drafted_by_mtp = true;
                }
            }

            if ran_df2_draft || drafted_by_mtp {
                stats.log.lap(Phase::Draft);
                stats.log.drafts += 1;
                stats.log.dropped += usize::from(drafts.is_empty());
            }

            if drafts.is_empty() {
                #[cfg(target_os = "macos")]
                drain_pending_da_draft(self, gpu, sc_tgt, &mut pending_da_draft, &mut stats)?;
                drain_pending_async_draft(self, gpu, &mut pending_async_draft, &mut stats)?;
                // After another plain step only the drafter's taps wait to be committed; they go in with this step.
                let taps = match pending_df2_commit {
                    Some((false, n, start, None)) => {
                        pending_df2_commit = None;
                        Some((n, start))
                    }
                    _ => None,
                };
                flush_pending_df2_commit(self, gpu, &mut pending_df2_commit, &mut stats)?;
                drain_pending_commit(gpu, &mut pending_commit_tk, &mut stats)?;
                if use_mtp {
                    flush_pending_mtp(self, &mut pending_mtp, &mut stats)?;
                }
                // Plain M=1 decode step (tracks EWMA in `SpecGovernor` when running BurstEdit without DFlash2/MTP!)
                let t_step = std::time::Instant::now();
                stats.log.lap(Phase::Commit);
                let step_mode = if greedy {
                    VerifyLogits::Argmax
                } else {
                    ranked_verify_mode_for_sample(sample.unwrap().0, 1)
                };
                let (pred, v_s) = self.step_after_taps_mode(gpu, cur_tok, cur_pos, taps, step_mode)?;
                stats.log.lap(Phase::Verify(1));
                stats.log.step(1, 1);
                policy.stepped(ran_df2_draft, 0, 1, None);
                stats.verify_secs += v_s;
                let will_continue = gen_tokens + 1 < max_new && cur_pos + 1 < self.ctx;
                if self.dflash2.is_some() {
                    if will_continue && !use_mtp {
                        pending_df2_commit = Some((false, 1, cur_pos, None));
                    } else {
                        let (_, ds, tk) = self.commit_state_and_df2_taps(gpu, false, 1, cur_pos, None, false)?;
                        stats.inject_secs += ds;
                        pending_commit_tk = tk;
                    }
                    self.record_df2_kv_written(cur_pos as usize, &[cur_tok]);
                }
                if use_mtp {
                    stats.inject_secs += self.mtp_catchup_staged(gpu, cur_tok, cur_pos)?;
                    stats.inject_secs += gpu.submit_recorded(&self.cmd_copy_res_to_mtp[0])?;
                    self.record_kv_written(cur_pos as usize, &[cur_tok], true);
                    self.mtp_kv_len = cur_pos + 1;
                }
                stats.log.lap(Phase::Commit);
                let next_t = if greedy {
                    pred
                } else {
                    let (sc, _) = sample.unwrap();
                    let sparse_n = self.read_sorted_lm_tiles(gpu, &mut tiles_buf)?;
                    let logits = if self.i_lm_cfg.is_some() {
                        self.logits_row(gpu, 0, &mut logits_buf)?
                    } else {
                        self.step_logits_row(gpu, &mut logits_buf)?
                    };
                    stats.log.lap(Phase::Verify(1));
                    if let Some(n) = sparse_n {
                        sample_logits_sparse_tiles(logits, &tiles_buf[..n], kernels::qwen4_lm_head::LM_HEAD_TILE_COLS as usize, vocab, sc, rng.as_mut().unwrap())
                    } else {
                        sample_logits(logits, sc, rng.as_mut().unwrap())
                    }
                };
                stats.log.lap(Phase::Sample);
                self.spec_gov.record_plain_step(t_step.elapsed().as_secs_f64() * 1000.0);
                burst.push_committed(&[cur_tok]);
                cur_pos += 1;
                cur_tok = next_t;
                if let Some(rc) = self.relax_think {
                    in_think = rc.advance(in_think, cur_tok);
                }
                gen_tokens += 1;
                if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc_tgt) {
                    df2.observe_tokens(gpu, sc, &[cur_tok])?;
                }
                if !sink(cur_tok) {
                    break;
                }
                continue;
            }

            // 2. Shape-routed batched verification of `[cur_tok, drafts[0..k]]` (`M = 1 + k in {2, 4, 8}`)!
            // Drain any async commit from a preceding `ShadowBurst` round before writing shared `i_frame`!
            flush_pending_df2_commit(self, gpu, &mut pending_df2_commit, &mut stats)?;
            drain_pending_commit(gpu, &mut pending_commit_tk, &mut stats)?;
            stats.log.lap(Phase::Commit);
            let t_spec = std::time::Instant::now();
            let k = drafts.len();
            let mut verify_in = Vec::with_capacity(1 + k);
            verify_in.push(cur_tok);
            verify_in.extend_from_slice(&drafts);

            let relax_active = (!used_wide_burst).then_some(self.relax_think).flatten();
            let need_relax_logits = relax_active.is_some_and(|rc| rc.needs_logits(in_think, &verify_in));

            #[cfg(target_os = "macos")]
            let use_da_round = crate::qwen4_decode_ahead::decode_ahead_enabled()
                && !used_wide_burst
                && !use_mtp
                && relax_active.is_none()
                && (greedy || gpu_reject_req)
                && self.replay_ssm
                && self.moe_streamer.is_none()
                && verify_in.len() >= 2
                && verify_in.len() <= self.batch_m.min(16)
                && self.stop_tokens.len() <= crate::spec_gpu::SPEC_MAX_STOPS
                && self.decode_ahead.as_ref().is_some_and(|da| da.has_single_draft())
                && self.dflash2.as_ref().is_some_and(|df2| df2.da_commit_only_run(verify_in.len()).is_some())
                && self.replay_cmd(verify_in.len()).is_some();
            #[cfg(not(target_os = "macos"))]
            let use_da_round = false;

            #[cfg(target_os = "macos")]
            type DaTailState = (vk::GpuCmdTicket, bool, bool, usize);
            #[cfg(not(target_os = "macos"))]
            type DaTailState = ();
            let (path, bonus_tok, mut da_tail_state): (Vec<usize>, u32, Option<DaTailState>) = if use_da_round {
                #[cfg(target_os = "macos")]
                {
                    let v_mode = if !greedy {
                        ranked_verify_mode_for_sample(sample.unwrap().0, verify_in.len())
                    } else {
                        VerifyLogits::Argmax
                    };
                    let mut spec_in = crate::spec_gpu::SpecLaneIn::default();
                    spec_in.row_offset = 0;
                    spec_in.max_retained = rem_budget as u32;
                    let mut pars_i32 = Vec::with_capacity(verify_in.len());
                    pars_i32.push(-1i32);
                    for idx in 1..verify_in.len() {
                        pars_i32.push(if used_df2_tree { df_tree.parents[idx] as i32 } else { (idx - 1) as i32 });
                    }
                    spec_in.set_tree(&verify_in, &pars_i32);
                    let _ = spec_in.set_stops(&self.stop_tokens);
                    let reject_in = if !greedy {
                        let (sc, _) = sample.unwrap();
                        spec_in.input_mode = crate::spec_gpu::SPEC_INPUT_TOP64;
                        spec_in.set_sample_cfg(sc);
                        let mut rej = crate::qwen4_decode_ahead::Q4RejectLaneIn::default();
                        rej.set_rng(rng.as_ref().unwrap());
                        rej.mode = crate::qwen4_decode_ahead::Q4_REJECT_MODE_SPEC_REJECT;
                        if used_df2_draft && !df_tree.proposals.is_empty() {
                            rej.set_proposals(&df_tree.proposals, &df_tree.is_deterministic);
                        }
                        Some(rej)
                    } else {
                        spec_in.input_mode = crate::spec_gpu::SPEC_INPUT_WINNERS;
                        None
                    };
                    let is_tree_flag = used_df2_tree && self.replay_ssm && self.gdn_f16 && verify_in.len() <= 16;
                    let has_mrope = is_tree_flag && self.mrope_delta != 0;
                    let da_cfg = crate::qwen4_decode_ahead::Q4DaLaneCfg {
                        start_pos: cur_pos,
                        first_row: 0,
                        width: verify_in.len() as u32,
                        target_lane: 0,
                        live_slot: self.live_slot as u32,
                        n_state_slots: self.n_state_slots as u32,
                        flags: (if is_tree_flag { crate::qwen4_decode_ahead::Q4_DA_FLAG_TREE } else { 0 })
                            | (if has_mrope { crate::qwen4_decode_ahead::Q4_DA_FLAG_MROPE } else { 0 }),
                        rpos: if has_mrope { (cur_pos as i32 - self.mrope_delta).max(0) as u32 } else { 0 },
                    };
                    // Suppress speculative draft layers on locked copy bursts or final budget token (still commit taps!).
                    let likely_next_sure_copy = use_burst
                        && (burst_full_streak >= 1 || burst_prop.as_ref().is_some_and(|bp| bp.from_prediction));
                    let want_draft_tail = (dflash_always || policy.want_draft())
                        && rem_budget > 1
                        && cur_pos + 2 <= self.ctx
                        && !likely_next_sure_copy
                        && self.dflash2.as_ref().is_some_and(|df2| df2.da_tail_runs(verify_in.len(), false).is_some());
                    let include_head = want_draft_tail
                        && self.dflash2.as_ref().is_some_and(|df2| !df2.has_shortlist());

                    let (out, new_rng, main_secs, tail_tk) = self.step_verify_da_async(
                        gpu,
                        &verify_in,
                        cur_pos,
                        used_df2_tree.then_some(&df_tree),
                        v_mode,
                        &spec_in,
                        reject_in.as_ref(),
                        &da_cfg,
                        want_draft_tail,
                        include_head,
                    )?;
                    stats.verify_secs += main_secs;
                    stats.log.lap(Phase::Verify(1 + k));
                    stats.rounds += 1;
                    stats.drafted += k;

                    let gpu_retained = (out.retained_count as usize).clamp(1, verify_in.len());
                    if let (Some(st), Some(r)) = (new_rng, rng.as_mut()) {
                        r.set_state(st);
                    }
                    let mut path = Vec::with_capacity(gpu_retained - 1);
                    for s in 1..gpu_retained {
                        path.push(out.retained_rows[s] as usize);
                    }
                    let bonus_tok = out.output_tokens[gpu_retained - 1];
                    (path, bonus_tok, Some((tail_tk, want_draft_tail, include_head, gpu_retained)))
                }
                #[cfg(not(target_os = "macos"))]
                unreachable!()
            } else {
                let (preds, v_s) = if used_wide_burst {
                    self.step_verify_wide_burst(gpu, &verify_in, cur_pos, None)?
                } else {
                    let v_mode = if !greedy {
                        ranked_verify_mode_for_sample(sample.unwrap().0, verify_in.len())
                    } else if need_relax_logits {
                        ranked_verify_mode_for_sample(&RELAX_THINK_GREEDY_CFG, verify_in.len())
                    } else {
                        VerifyLogits::Argmax
                    };
                    self.step_verify_impl(gpu, &verify_in, cur_pos, used_df2_tree.then_some(&df_tree), v_mode)?
                };
                stats.verify_secs += v_s;
                stats.log.lap(Phase::Verify(1 + k));

                stats.rounds += 1;
                stats.drafted += k;

                // 3. Unified verification: exact GPU-matching `verify_lane_reject_cpu` when `gpu_reject_req`
                //    (bit-for-bit identical between `DA=1` and `DA=0` while preserving `spec_reject` exact
                //    residual acceptance), or `verify_draft_tree_relaxed` otherwise.
                let sparse_n = if (!greedy || need_relax_logits) && !used_wide_burst {
                    self.read_sorted_lm_tiles(gpu, &mut tiles_buf)?
                } else {
                    None
                };
                #[cfg(target_os = "macos")]
                let reject_cpu_res = if gpu_reject_req
                    && !used_wide_burst
                    && relax_active.is_none()
                    && verify_in.len() <= crate::qwen4_decode_ahead::Q4_REJECT_MAX_NODES
                    && self.stop_tokens.len() <= crate::spec_gpu::SPEC_MAX_STOPS
                {
                    let (sc, _) = sample.unwrap();
                    let mut spec_in = crate::spec_gpu::SpecLaneIn::default();
                    spec_in.row_offset = 0;
                    spec_in.max_retained = rem_budget as u32;
                    let mut pars_i32 = Vec::with_capacity(verify_in.len());
                    pars_i32.push(-1i32);
                    for idx in 1..verify_in.len() {
                        pars_i32.push(if used_df2_tree { df_tree.parents[idx] as i32 } else { (idx - 1) as i32 });
                    }
                    spec_in.set_tree(&verify_in, &pars_i32);
                    let _ = spec_in.set_stops(&self.stop_tokens);
                    spec_in.input_mode = crate::spec_gpu::SPEC_INPUT_TOP64;
                    spec_in.set_sample_cfg(sc);
                    let mut rej = crate::qwen4_decode_ahead::Q4RejectLaneIn::default();
                    rej.set_rng(rng.as_ref().unwrap());
                    rej.mode = crate::qwen4_decode_ahead::Q4_REJECT_MODE_SPEC_REJECT;
                    if used_df2_draft && !df_tree.proposals.is_empty() {
                        rej.set_proposals(&df_tree.proposals, &df_tree.is_deterministic);
                    }
                    let mut top64_all = vec![crate::spec_gpu::TopPair::default(); verify_in.len() * crate::spec_gpu::SPEC_TOP_K];
                    let sparse = sparse_n.map(|n| &tiles_buf[..n]);
                    for node in 0..verify_in.len() {
                        let lo = self.logits_row(gpu, node, &mut logits_buf)?;
                        let row_t64 = Self::cpu_extract_top64(lo, sparse, vocab);
                        top64_all[node * crate::spec_gpu::SPEC_TOP_K..(node + 1) * crate::spec_gpu::SPEC_TOP_K]
                            .copy_from_slice(&row_t64);
                    }
                    let (out, new_rng) = crate::qwen4_decode_ahead::verify_lane_reject_cpu(&top64_all, &[], &spec_in, &rej);
                    if let Some(r) = rng.as_mut() {
                        r.set_state(new_rng);
                    }
                    let gpu_retained = (out.retained_count as usize).clamp(1, verify_in.len());
                    let mut path = Vec::with_capacity(gpu_retained - 1);
                    for s in 1..gpu_retained {
                        path.push(out.retained_rows[s] as usize);
                    }
                    Some((path, out.output_tokens[gpu_retained - 1]))
                } else {
                    None
                };
                #[cfg(not(target_os = "macos"))]
                let reject_cpu_res: Option<(Vec<usize>, u32)> = None;

                let (path, bonus_tok) = if let Some(res) = reject_cpu_res {
                    res
                } else {
                    let parents = used_df2_tree.then_some(&df_tree.parents[..]);
                    let proposals = (used_df2_draft && !df_tree.proposals.is_empty())
                        .then_some((&df_tree.proposals[..], &df_tree.is_deterministic[..]));
                    let sample_pair = sample
                        .zip(rng.as_mut())
                        .filter(|((sc, _), _)| sc.temp > 0.0)
                        .map(|((sc, _), r)| (sc, r));
                    verify_draft_tree_relaxed(
                        &verify_in,
                        parents,
                        proposals,
                        self.spec_reject,
                        sample_pair,
                        relax_active,
                        in_think,
                        |node| Ok(preds[node]),
                        |node, sc| {
                            let lo = self.logits_row(gpu, node, &mut logits_buf)?;
                            Ok(match sparse_n {
                                Some(n) => target_distribution_sparse_tiles(lo, &tiles_buf[..n], kernels::qwen4_lm_head::LM_HEAD_TILE_COLS as usize, vocab, sc),
                                None => target_distribution(lo, sc),
                            })
                        },
                    )?
                };
                (path, bonus_tok, None)
            };
            let n_acc = path.len();
            let mut accepted_seq = vec![cur_tok];
            accepted_seq.extend(path.iter().map(|&node| verify_in[node]));
            if let Some(rc) = self.relax_think {
                for &dt in &accepted_seq[1..1 + n_acc] {
                    in_think = rc.advance(in_think, dt);
                }
                in_think = rc.advance(in_think, bonus_tok);
            }

            stats.accepted += n_acc;
            stats.log.lap(Phase::Sample);
            // Stream accepted drafts BEFORE committing: a turn that ends on one of them (sink stop or the
            // `max_new`-th token) commits only what plain decoding would have stepped, i.e. every emitted token but
            // the last. Otherwise the turn anchor lands past plain's and the next request prefills from elsewhere.
            let mut stop = false;
            let mut n_emitted_drafts = 0usize;
            for &dt in &accepted_seq[1..1 + n_acc] {
                gen_tokens += 1;
                if !sink(dt) || gen_tokens >= max_new {
                    stop = true;
                    break;
                }
                n_emitted_drafts += 1;
            }
            let n_kept = 1 + n_emitted_drafts;
            let kept_toks = &accepted_seq[..n_kept];
            stats.log.step(1 + k, n_kept);
            stats.log.lap(Phase::Other);
            let mut da_early_sink_stop = false;
            #[cfg(target_os = "macos")]
            if let Some((tail_tk, want_draft_tail, include_head, gpu_retained)) = da_tail_state.take() {
                // `main_cmd` ALREADY ran ReplaySSM + Q4_OP_TREE_COMPACT_KV, and `tail_cmd` is ALREADY running
                // DFlash-2 tap commit [+ 5 draft layers [+ head]] on Ticket 2!
                if n_kept < gpu_retained {
                    // Custom caller sink stopped early on a token not in `self.stop_tokens`:
                    // drain GPU safely and restore exact target state to `cur_pos + n_kept`.
                    if let Err(err) = gpu.wait_cmd(tail_tk) {
                        let _ = gpu.settle_async();
                        return Err(err);
                    }
                    da_early_sink_stop = true;
                } else {
                    if self.dflash2.is_some() {
                        self.record_df2_kv_written(cur_pos as usize, kept_toks);
                    }
                    let next_pos = cur_pos + n_kept as u32;
                    let can_keep_tail = want_draft_tail
                        && !stop
                        && (gen_tokens + 1 < max_new)
                        && (next_pos + 2 <= self.ctx);
                    if can_keep_tail {
                        let mut seen_toks = Vec::with_capacity(n_kept);
                        seen_toks.extend_from_slice(&kept_toks[1..n_kept]);
                        seen_toks.push(bonus_tok);
                        let need_obs = self.dflash2.as_ref().is_some_and(|df2| df2.needs_observe(&seen_toks));
                        if include_head {
                            pending_da_draft = Some(PendingSingleDaDraft {
                                tail_tk,
                                head_tk: None,
                                needs_head: false,
                                max_n_kept: verify_in.len(),
                                anchor_tok: bonus_tok,
                                ctx_pos: next_pos,
                                deferred_observed: Vec::new(),
                            });
                        } else if !need_obs {
                            // Queue deferred draft head IMMEDIATELY onto Ticket 3 while 5 draft layers execute!
                            let head_runs = self.dflash2.as_ref().unwrap().da_head_runs(verify_in.len())
                                .context("DecodeAhead single-lane head runs missing")?;
                            let htk = match gpu.submit_runs_async(&head_runs) {
                                Ok(t) => t,
                                Err(err) => {
                                    let _ = gpu.settle_async();
                                    return Err(err);
                                }
                            };
                            pending_da_draft = Some(PendingSingleDaDraft {
                                tail_tk,
                                head_tk: Some(htk),
                                needs_head: false,
                                max_n_kept: verify_in.len(),
                                anchor_tok: bonus_tok,
                                ctx_pos: next_pos,
                                deferred_observed: Vec::new(),
                            });
                        } else {
                            pending_da_draft = Some(PendingSingleDaDraft {
                                tail_tk,
                                head_tk: None,
                                needs_head: true,
                                max_n_kept: verify_in.len(),
                                anchor_tok: bonus_tok,
                                ctx_pos: next_pos,
                                deferred_observed: seen_toks,
                            });
                        }
                    } else {
                        match gpu.wait_cmd(tail_tk) {
                            Ok(s) => stats.inject_secs += s,
                            Err(err) => {
                                let _ = gpu.settle_async();
                                return Err(err);
                            }
                        }
                    }
                }
            } else if used_wide_burst {
                if let Some(ref df2) = self.dflash2 {
                    stats.inject_secs += df2.commit_staged_taps(gpu, n_kept, cur_pos)?;
                    self.record_df2_kv_written(cur_pos as usize, kept_toks);
                }
                stats.verify_secs += self.commit_wide_burst(gpu, kept_toks, verify_in.len(), cur_pos)?;
            } else {
                // Fuse `ReplaySSM` state commit (`k > 0`, + QSA/tap tree compaction when `used_df2_tree`)
                // and `DFlash-2` tap commit into ONE async GPU submission!
                let tree_pack = if used_df2_tree {
                    let mut pp = 0u64;
                    for (i, &slot) in path[..n_kept - 1].iter().enumerate() {
                        pp |= (slot as u64 & 15) << ((i + 1) * 4);
                    }
                    Some(pp)
                } else {
                    None
                };
                let allow_async = !stop && !use_mtp && (gen_tokens + 1 < max_new);
                let next_pos = cur_pos + n_kept as u32;
                let can_overlap_draft = cfg!(target_os = "macos")
                    && allow_async
                    && next_pos + 2 <= self.ctx
                    && (gen_tokens + 2 < max_new)
                    && (dflash_always || policy.want_draft())
                    && self.dflash2.as_ref().is_some_and(|df2| {
                        !df2.needs_observe(&kept_toks[1..n_kept]) && !df2.needs_observe(&[bonus_tok])
                    });
                if can_overlap_draft {
                    let want_sc = self.prepare_state_commit_only(gpu, k > 0, n_kept, cur_pos, tree_pack)?;
                    let rc = if want_sc {
                        if n_kept <= 8 {
                            self.cmd_replay_ssm_8.as_ref().or(self.cmd_replay_ssm.as_ref())
                        } else {
                            self.cmd_replay_ssm.as_ref()
                        }
                    } else {
                        None
                    };
                    self.embed_token(bonus_tok, &mut anchor_emb);
                    let pend = self.dflash2.as_mut().unwrap().submit_propose_with_commit_async(
                        gpu,
                        bonus_tok,
                        &anchor_emb,
                        next_pos,
                        Some((rc, n_kept, cur_pos)),
                    )?;
                    pending_async_draft = Some((pend, bonus_tok, next_pos));
                } else if cfg!(target_os = "macos") && allow_async && self.dflash2.is_some() {
                    pending_df2_commit = Some((k > 0, n_kept, cur_pos, tree_pack));
                } else {
                    let (cs, ds, tk) = self.commit_state_and_df2_taps(gpu, k > 0, n_kept, cur_pos, tree_pack, allow_async)?;
                    stats.verify_secs += cs;
                    stats.inject_secs += ds;
                    pending_commit_tk = tk;
                }
                if self.dflash2.is_some() {
                    self.record_df2_kv_written(cur_pos as usize, kept_toks);
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let _ = &mut da_tail_state;
                let _ = da_early_sink_stop;
                if used_wide_burst {
                    if let Some(ref df2) = self.dflash2 {
                        stats.inject_secs += df2.commit_staged_taps(gpu, n_kept, cur_pos)?;
                        self.record_df2_kv_written(cur_pos as usize, kept_toks);
                    }
                    stats.verify_secs += self.commit_wide_burst(gpu, kept_toks, verify_in.len(), cur_pos)?;
                } else {
                    let tree_pack = if used_df2_tree {
                        let mut pp = 0u64;
                        for (i, &slot) in path[..n_kept - 1].iter().enumerate() {
                            pp |= (slot as u64 & 15) << ((i + 1) * 4);
                        }
                        Some(pp)
                    } else {
                        None
                    };
                    let allow_async = !stop && !use_mtp && (gen_tokens + 1 < max_new);
                    let (cs, ds, tk) = self.commit_state_and_df2_taps(gpu, k > 0, n_kept, cur_pos, tree_pack, allow_async)?;
                    stats.verify_secs += cs;
                    stats.inject_secs += ds;
                    pending_commit_tk = tk;
                    if self.dflash2.is_some() {
                        self.record_df2_kv_written(cur_pos as usize, kept_toks);
                    }
                }
            }
            #[cfg(target_os = "macos")]
            if da_early_sink_stop {
                if self.tok_hist.len() < cur_pos as usize + n_kept {
                    self.tok_hist.resize(cur_pos as usize + n_kept, 0);
                }
                self.tok_hist[cur_pos as usize..cur_pos as usize + n_kept].copy_from_slice(kept_toks);
                self.tok_hist.truncate(cur_pos as usize + n_kept);
                if !self.is_cancelled() {
                    let saved_prefix_report = self.last_prefix_report.clone();
                    let target_hist = self.tok_hist.clone();
                    let restored = self.restore_prefix_or_reset(gpu, &target_hist, false)?;
                    if restored < target_hist.len() {
                        let pf_end = prompt_end_len.min(target_hist.len());
                        let mut at = restored;
                        if at < pf_end {
                            let _ = self.prefill_fast(gpu, &target_hist[at..pf_end], false)?;
                            at = pf_end;
                        }
                        if at < target_hist.len() {
                            let rem = &target_hist[at..];
                            if rem.len() <= 16 {
                                for (i, &tok) in rem.iter().enumerate() {
                                    self.step(gpu, tok, (at + i) as u32)?;
                                }
                            } else {
                                let _ = self.prefill_fast(gpu, rem, false)?;
                            }
                            self.tok_hist = target_hist.clone();
                            self.record_kv_written(at, rem, false);
                        }
                    }
                    self.last_prefix_report = saved_prefix_report;
                } else {
                    // Request was cancelled mid-draft: live GPU state was already advanced to
                    // `cur_pos + gpu_retained`, so invalidate live state to prevent any desync.
                    let _ = if !self.attn_banks.is_empty() {
                        self.reset_live(gpu)
                    } else {
                        self.reset_state(gpu)
                    };
                }
                break;
            }
            stats.log.lap(Phase::Commit);
            if self.tok_hist.len() < cur_pos as usize + n_kept {
                self.tok_hist.resize(cur_pos as usize + n_kept, 0);
            }
            self.tok_hist[cur_pos as usize..cur_pos as usize + n_kept].copy_from_slice(kept_toks);
            self.record_kv_written(cur_pos as usize, kept_toks, false);
            if use_mtp {
                self.mtp_kv_len = cur_pos + n_kept as u32;
                pending_mtp = Some((drafted_by_mtp, cur_pos, kept_toks.to_vec()));
            }

            policy.stepped(ran_df2_draft, k, 1 + n_acc, used_df2_draft.then_some(df2_pred_acc_round));
            if used_df2_draft && use_verify_budget {
                let labels = df_tree.budget_labels(&path, bonus_tok);
                self.verify_budget.observe_one(!greedy, &labels);
                policy.set_acceptance(self.verify_budget.acceptance(!greedy));
            }
            if let Some(ref bp) = burst_prop {
                if bp.match_len >= 3 && !bp.from_prediction {
                    if use_burst {
                        let n_ver = k.min(bp.tokens.len());
                        if n_ver > 0 {
                            let ver = vec![LookupAgreement::Unknown; n_ver];
                            self.lookup_acceptance.observe(!greedy, bp.match_len, &ver, n_acc.min(n_ver));
                        }
                    } else if used_df2_draft {
                        let out = df_tree.lookup_outcome(&bp.tokens, &path, bonus_tok);
                        if !out.verified.is_empty() {
                            self.lookup_acceptance.observe(!greedy, bp.match_len, &out.verified, out.accepted);
                        }
                    }
                }
            }
            burst.push_committed(kept_toks);
            if use_burst {
                if let Some(ref bp) = burst_prop {
                    burst.record_outcome(bp, n_acc, bonus_tok);
                }
                if used_wide_burst && n_acc + 2 < k {
                    wide_strikes = wide_strikes.saturating_add(1);
                }
                if n_acc == k && k >= 6 {
                    burst_full_streak = burst_full_streak.saturating_add(1);
                } else {
                    burst_full_streak = 0;
                }
            } else if let Some(ref bp) = burst_prop {
                let burst_matched = bp
                    .tokens
                    .iter()
                    .zip(&accepted_seq[1..1 + n_acc])
                    .take_while(|&(a, b)| a == b)
                    .count();
                let next_after = if burst_matched < n_acc {
                    accepted_seq[1 + burst_matched]
                } else {
                    bonus_tok
                };
                burst.record_outcome(bp, burst_matched, next_after);
                if burst_matched >= 6 && burst_matched >= bp.tokens.len().min(7) {
                    burst_full_streak = burst_full_streak.saturating_add(1);
                } else if burst_matched < 3 {
                    burst_full_streak = 0;
                }
            }
            if used_df2_draft {
                self.spec_gov
                    .record_spec_step(t_round.elapsed().as_secs_f64() * 1000.0, n_kept);
            } else if self.dflash2.is_none() && !use_mtp {
                self.spec_gov
                    .record_spec_step(t_spec.elapsed().as_secs_f64() * 1000.0, n_kept);
            }

            #[cfg(target_os = "macos")]
            let has_pending_draft = pending_async_draft.is_some() || pending_da_draft.is_some();
            #[cfg(not(target_os = "macos"))]
            let has_pending_draft = pending_async_draft.is_some();
            if !has_pending_draft {
                if let (Some(df2), Some(sc)) = (&mut self.dflash2, sc_tgt) {
                    df2.observe_tokens(gpu, sc, &kept_toks[1..n_kept])?;
                    if !stop && gen_tokens < max_new {
                        df2.observe_tokens(gpu, sc, &[bonus_tok])?;
                    }
                }
            }

            // Stream out `bonus_tok` (accepted drafts went out before the commit) BEFORE post-verify MTP sync!
            if !stop && gen_tokens < max_new {
                gen_tokens += 1;
                if !sink(bonus_tok) {
                    stop = true;
                }
            }
            cur_pos += n_kept as u32;
            cur_tok = bonus_tok;
            if stop {
                break;
            }
        }

        #[cfg(target_os = "macos")]
        drain_pending_da_draft(self, gpu, sc_tgt, &mut pending_da_draft, &mut stats)?;
        drain_pending_async_draft(self, gpu, &mut pending_async_draft, &mut stats)?;
        flush_pending_df2_commit(self, gpu, &mut pending_df2_commit, &mut stats)?;
        drain_pending_commit(gpu, &mut pending_commit_tk, &mut stats)?;
        if use_mtp {
            let _ = flush_pending_mtp(self, &mut pending_mtp, &mut stats);
        }
        stats.log.lap(Phase::Commit);
        if self.tok_hist.len() > prompt_end_len && (!self.banked() || self.prefix_slots.len() > self.attn_banks.len()) {
            let _ = self.save_prefix_ckpt_exact(gpu, use_mtp, None, None, prefix_cache::AnchorKind::GenEnd);
        }
        self.sync_pending_prompt_bank(gpu, use_mtp);
        Ok(stats)
    }
}

fn default_spec_reject() -> bool {
    match std::env::var("LUNATIC_SPEC_REJECT").ok().as_deref() {
        Some(v)
            if v.eq_ignore_ascii_case("0")
                || v.eq_ignore_ascii_case("false")
                || v.eq_ignore_ascii_case("off") =>
        {
            false
        }
        _ => true,
    }
}

/// One read for sampling and observation together. Do not replace the greedy
/// prediction with a second argmax or derive a probability from a filtered draw.
fn pick_target(
    greedy_id: u32,
    sampler: &mut Option<(&SampleCfg, Rng)>,
    presence: &PresencePenalty,
    scored: bool,
    buf: &mut Vec<f32>,
    read: impl FnOnce(&mut Vec<f32>) -> Result<()>,
) -> Result<u32> {
    if scored || sampler.is_some() {
        read(buf)?;
    }
    Ok(match sampler {
        Some((cfg, rng)) => sample_penalized(buf, cfg, rng, presence),
        None => greedy_id,
    })
}

#[test]
fn logprobs_greedy_reads_only_on_request_and_sampled_reads_once() -> Result<()> {
    let mut buf = Vec::new();
    let mut sampler = None;
    let no_pp = PresencePenalty::default();
    assert_eq!(pick_target(7, &mut sampler, &no_pp, false, &mut buf, |_| panic!("ordinary greedy read"))?, 7);
    let mut calls = 0;
    let mut load = |buf: &mut Vec<f32>| { calls += 1; *buf = vec![1., 2.]; Ok(()) };
    // The decoder's chosen ID, not the rank of the re-materialized logits, is authoritative.
    assert_eq!(pick_target(0, &mut sampler, &no_pp, true, &mut buf, &mut load)?, 0);
    assert_eq!(buf, [1., 2.]);
    let cfg = SampleCfg { temp: 1., top_k: 1, ..SampleCfg::default() };
    let mut sampler = Some((&cfg, Rng::new(1)));
    assert_eq!(pick_target(0, &mut sampler, &no_pp, true, &mut buf, &mut load)?, 1);
    assert_eq!(pick_target(0, &mut sampler, &no_pp, false, &mut buf, &mut load)?, 1);
    assert_eq!(calls, 3);
    let mut restored = Some(vec![2., 1.]);
    assert_eq!(pick_target(1, &mut sampler, &no_pp, true, &mut buf, |b| {
        *b = restored.take().unwrap();
        Ok(())
    })?, 0);
    assert_eq!(buf, [2.,1.]);
    assert!(pick_target(1, &mut sampler, &no_pp, true, &mut buf, |_| bail!("read failed")).is_err());
    Ok(())
}

/// Every `DenseW` verify width and tile against a CPU sum. BF16/F16 rows get garbage in the quantized-activation
/// buffers, as in the engine, where nothing writes them for a projection that reads floats. They run a second time
/// with quantized activations only, as `w_out` and `w_sh_down` do.
#[cfg(target_os = "macos")]
#[test]
fn dense_verify_projections_match_cpu() -> Result<()> {
    let Ok(gpu) = Gpu::new() else { return Ok(()) };
    let mut seed = 0x1234_5678_9ABC_DEF1u64;
    let mut rnd = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed >> 16
    };
    let mut keep: Vec<Buf> = Vec::new();
    let upload = |keep: &mut Vec<Buf>, b: &[u8]| -> Result<usize> {
        let buf = gpu.alloc(b.len().max(1024) as u64)?;
        gpu.write_buf(&buf, b)?;
        keep.push(buf);
        Ok(keep.len() - 1)
    };
    let i_dummy = upload(&mut keep, &[0; 1024])?;
    let i_tab = upload(&mut keep, bytemuck::cast_slice(&kernels::tables_u32()))?;
    let i_zero_ids = upload(&mut keep, &[0; 1024])?;
    let i_ones_rw = upload(&mut keep, bytemuck::cast_slice(&[1.0f32; 256]))?;
    let mut i_dense_dedup = [i_zero_ids; 9];
    for m in 2..=8u32 {
        let desc: Vec<u32> = [1, 0, m].into_iter().chain(0..m).collect();
        i_dense_dedup[m as usize] = upload(&mut keep, bytemuck::cast_slice(&desc))?;
    }
    let i_ones_ws = upload(&mut keep, bytemuck::cast_slice(&[1.0f32; 8]))?;
    let qctx = QuantCtx { i_dummy, i_tab, i_zero_ids, i_ones_rw, i_ones_ws, i_dense_dedup, exact: false, nax_rows: 8 };
    let base = keep.len();
    let half = |v: f32| half::f16::from_f32(v).to_le_bytes();
    use Canonical::*;
    for (canon, float_input) in [
        Q8, Q2K, Q3K, Q4K, Q5K, Q6K, Q4_0, Q4_1, Q5_0, Q5_1, Iq4Nl, Iq4Xs, Iq3S, Iq3Xxs, Iq2S, Iq2Xs, Iq2Xxs, Iq1S, Iq1M,
        Mxfp4, Bf16, F16,
    ]
    .map(|c| (c, false))
    .into_iter()
    .chain([(Bf16, true), (F16, true)])
    {
        for (rows, k) in [(256usize, 2048usize), (260, 8192), (512, 256), (1024, 2048), (2048, 512), (2048, 2048), (8192, 256), (8192, 1024)] {
            keep.truncate(base);
            let (be, bb) = (canon.block_elems() as usize, canon.block_bytes() as usize);
            let (mut codes, mut params, mut w) = (Vec::new(), Vec::new(), vec![0.0f32; rows * k]);
            for b in 0..rows * k / be {
                let mut raw: Vec<u8> = (0..bb).map(|_| rnd() as u8).collect();
                let mut put = |at: usize, v: f32| raw[at..at + 2].copy_from_slice(&half(v));
                match canon {
                    Bf16 | F16 => {
                        let v = ((rnd() % 255) as f32 - 127.0) / 2048.0;
                        raw.copy_from_slice(&if canon == F16 { half(v) } else { ((v.to_bits() >> 16) as u16).to_le_bytes() });
                    }
                    Q4K | Q5K => {
                        put(0, 8e-5);
                        put(2, 4e-5);
                    }
                    Q2K => {
                        put(80, 1e-3);
                        put(82, 5e-4);
                    }
                    Q3K => put(108, 1e-3),
                    Q6K => put(208, 2e-5),
                    Q4_1 | Q5_1 => {
                        put(0, 5e-3);
                        put(2, -4e-2);
                    }
                    Q4_0 | Q5_0 => put(0, 5e-3),
                    Q8 | Iq4Nl => put(0, 4e-4),
                    Iq4Xs => put(0, 1e-5),
                    // The half scale sits in the top nibbles of the four scale words.
                    Iq1M => {
                        let d = half::f16::from_f32(2e-3).to_bits();
                        for i in 0..4 {
                            raw[49 + 2 * i] = raw[49 + 2 * i] & 0x0F | ((d >> (4 * i)) as u8 & 0x0F) << 4;
                        }
                    }
                    Mxfp4 => raw[0] = 120 + raw[0] % 4,
                    _ => put(0, 1e-3),
                }
                quant::dequant_row(canon, &raw, &mut w[b * be..(b + 1) * be]);
                for &(stream, off, len) in quant::segments(canon) {
                    let dst = if stream == quant::STREAM_CODES { &mut codes } else { &mut params };
                    dst.extend_from_slice(&raw[off as usize..(off + len) as usize]);
                }
            }
            let ci = upload(&mut keep, &codes)?;
            let pi = if params.is_empty() { i_dummy } else { upload(&mut keep, &params)? };
            // Normalized activations with outliers, as after an RMSNorm.
            let mut x: Vec<f32> = (0..8 * k)
                .map(|_| ((rnd() % 2001) as f32 / 1000.0 - 1.0) * if rnd() % 97 == 0 { 24.0 } else { 1.7 })
                .collect();
            let (ix, iq, is) = if float_input {
                let garbage: Vec<u8> = (0..8 * k).map(|_| rnd() as u8).collect();
                (upload(&mut keep, bytemuck::cast_slice(&x))?, upload(&mut keep, &garbage)?, upload(&mut keep, bytemuck::cast_slice(&vec![0.3f32; k / 4]))?)
            } else {
                let (q, sa) = quant::quantize_acts(&x);
                for (i, v) in x.iter_mut().enumerate() {
                    *v = q[i] as f32 * sa[i / 32];
                }
                (i_dummy, upload(&mut keep, bytemuck::cast_slice(&q))?, upload(&mut keep, bytemuck::cast_slice(&sa))?)
            };
            let want: Vec<f32> = (0..8 * rows)
                .map(|i| w[i % rows * k..][..k].iter().zip(&x[i / rows * k..][..k]).map(|(a, b)| a * b).sum())
                .collect();
            let rms = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
            let dense = DenseW { ci, pi, canon, k: k as u32, rows: rows as u32, wht128: false, ws: None };
            for m in [1u32, 2, 4, 8] {
                // NaN-filled, so a row the grid misses fails.
                let out = upload(&mut keep, bytemuck::cast_slice(&vec![f32::NAN; m as usize * rows]))?;
                let mut pipes = Vec::new();
                let (p, push, gx, gy) = dense.pipe_m(&gpu, &keep, &mut pipes, m, ix, iq, is, out, qctx)?;
                gpu.run_items(&[Item::Dispatch2(&pipes[p], &push, gx, gy, false)], 1)?;
                let mut got = vec![0.0f32; m as usize * rows];
                gpu.read_buf(&keep[out], bytemuck::cast_slice_mut(&mut got))?;
                for (i, (g, r)) in got.iter().zip(&want).enumerate() {
                    assert!(
                        (g - r).abs() <= 1e-2 * rms,
                        "{canon:?} {rows}x{k} M={m} token {} row {}: got {g}, want {r} (rms {rms})",
                        i / rows,
                        i % rows
                    );
                }
            }
        }
    }
    Ok(())
}
