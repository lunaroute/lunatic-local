//! Native CUDA engine for **Neutrino-2** (`FV51` checkpoint, `FermionResearch/Neutrino-2`).
//!
//! The model is a looped 24-layer / 48-visit sparse MoE with fused packed 4–8 bit expert
//! payloads, NF4/NF5 attention projections, FP16 KV caches and an optional v4 EAGLE3 draft.
//! `crates/cuda/cu/neutrino_ops.cu` holds the kernels; this module owns the loader, the
//! per-visit op graph, prefix checkpoints, and the decode / verify CUDA graphs.
//!
//! Spec: `docs/superpowers/specs/2026-12-28-neutrino-cuda-rtx3090-design.md`.

use crate::cluster::{
    ClusterAck, ClusterCmd, ClusterConn, ClusterEngineKind, ClusterHandshake, ClusterMaster,
    ClusterPeerLost, PeerSpec, DEFAULT_SHUTDOWN_TIMEOUT,
};
use crate::engine::{resolve_cluster_path, ClusterPeerWatch};
use crate::params::*;
use crate::rdma::{discover_roce_rails, IbvLib, RdmaHostBuffer, RdmaMr, RdmaRail};
use crate::rdma_proxy::{
    rdma_dual_rail_threshold, RdmaMailbox, RdmaProxy, RdmaRailExchange, RdmaRingHandshake,
    RdmaRingLayout, RdmaSlotFlags, RdmaSlotRegion, RDMA_MAILBOX_BUF_BYTES, RDMA_MAX_RAILS,
    RDMA_MAX_REGIONS, RDMA_MAX_SLOTS,
};
use crate::runner::{CudaSampleCfg, CudaSpecStats};
use crate::runtime::{
    Context, Device, DeviceBuffer, Graph, GraphExec, HostMappedBuffer, Kernels, LaunchConfig,
    PinnedStaging, Sm, Stream,
};
use anyhow::{bail, ensure, Context as _, Result};
use model::neutrino::host::{
    route_groups, validate_perm, Embeddings, Loader, BATCH, CHECKPOINT_ROWS, CONV_ROWS, D,
    PICKS, PROMPT_CHECKPOINTS, ROUTES, STRIDE, VOCAB, WIDTH, WIDTHS, WINNERS,
};
use prefix_cache::{MissReason, PrefixReport};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex};
use std::time::Instant;

const HIST: usize = 48 * (2 * D + 2048) * 3;
const VISIT_HISTORY: usize = (2 * D + 2048) * 3;
/// Upper bound on expert route groups for a full `BATCH` chunk.
const MAX_GROUPS: usize = 252;
/// Scratch row stride in `f32` words (`4 * D`).
const NEU_STRIDE: usize = STRIDE;
/// Half4 units per `rot` token row (`9216 / 4`).
const ROT_H4: i32 = 2304;
/// Verification snapshot slack (`max(WIDTH, BATCH / CHECKPOINT_ROWS)`).
const HISTORY_SLOTS: usize = 8;

fn max_groups_for(rows: usize) -> usize {
    route_groups(rows.max(1) as u32).max(1) as usize
}

fn table_halfs(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for &v in bytes {
        let h = half::f16::from_f32(v as i8 as f32).to_bits();
        out.extend_from_slice(&h.to_le_bytes());
    }
    out
}

/// One operation of the body / head / draft graph.
#[derive(Clone)]
enum Op {
    Depth(NeuDepthArgs),
    Rotate(NeuRotateArgs),
    RotOut(NeuRotOutArgs),
    Nf4(NeuNf4Args),
    Nf3(NeuNf3Args),
    Nf5(NeuNf5Args),
    DenseH(NeuDenseArgs),
    DenseF(NeuDenseArgs),
    Correction(NeuCorrectionArgs),
    NormPair(NeuNormPairArgs),
    MsgGate(NeuMsgGateArgs),
    Residual(NeuResidualArgs),
    UpdateKv(NeuUpdateKvArgs),
    Attention { dec: NeuAttnDecArgs, sum: NeuAttnDecArgs, pre: NeuAttnPreArgs },
    AttnProj { fast: NeuAttnProjArgs, multi: Vec<Op> },
    GateRoute(NeuGateRouteArgs),
    Expert { gemv: NeuExpertGemvArgs, gemm: NeuExpertGemmArgs },
    Route(NeuRouteArgs),
    LinkRoutes(NeuLinkArgs),
    Tail(NeuTailArgs),
    Unpermute(NeuUnpermuteArgs),
    XchgBegin(NeuXchgArgs),
    Xchg(NeuXchgArgs),
    AddRows(NeuAddRowsArgs),
    Noop,
    Copy(NeuCopyArgs),
    Tap(NeuTapArgs),
    Fuse(NeuFuseArgs),
    DraftNorm(NeuDraftNormArgs),
    DraftInput(NeuDraftInputArgs),
    DraftKv(NeuDraftKvArgs),
    DraftAttn(NeuDraftAttnArgs),
    DraftAdd(NeuDraftAddArgs),
    DraftSilu(NeuDraftSiluArgs),
    DraftPick(NeuDraftPickArgs),
    Restore(NeuRestoreArgs),
}

/// `Decode` = verify/decode attention class (f32 online softmax, per-row); `Prefill` = tiled
/// attention class. Experts use the per-route GEMV only for `rows == 1`.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Exec {
    Decode,
    Prefill,
}

impl Op {
    fn tag(&self) -> &'static str {
        match self {
            Op::Depth(..) => "Depth",
            Op::Rotate(..) => "Rotate",
            Op::RotOut(..) => "RotOut",
            Op::Nf4(..) => "Nf4",
            Op::Nf3(..) => "Nf3",
            Op::Nf5(..) => "Nf5",
            Op::DenseH(..) => "DenseH",
            Op::DenseF(..) => "DenseF",
            Op::Correction(..) => "Correction",
            Op::NormPair(..) => "NormPair",
            Op::MsgGate(..) => "MsgGate",
            Op::Residual(..) => "Residual",
            Op::UpdateKv(..) => "UpdateKv",
            Op::Attention { .. } => "Attention",
            Op::AttnProj { .. } => "AttnProj",
            Op::GateRoute(..) => "GateRoute",
            Op::Expert { .. } => "Expert",
            Op::Route(..) => "Route",
            Op::LinkRoutes(..) => "LinkRoutes",
            Op::Tail(..) => "Tail",
            Op::Unpermute(..) => "Unpermute",
            Op::XchgBegin(..) => "XchgBegin",
            Op::Xchg(..) => "Xchg",
            Op::AddRows(..) => "AddRows",
            Op::Noop => "Noop",
            Op::Copy(..) => "Copy",
            Op::Tap(..) => "Tap",
            Op::Fuse(..) => "Fuse",
            Op::DraftNorm(..) => "DraftNorm",
            Op::DraftInput(..) => "DraftInput",
            Op::DraftKv(..) => "DraftKv",
            Op::DraftAttn(..) => "DraftAttn",
            Op::DraftAdd(..) => "DraftAdd",
            Op::DraftSilu(..) => "DraftSilu",
            Op::DraftPick(..) => "DraftPick",
            Op::Restore(..) => "Restore",
        }
    }
}
impl Op {
    fn launch(&self, k: &Kernels, s: &Stream, rows: usize, interval: u32, path: Exec) -> Result<()> {
        let r = rows as u32;
        self.launch_inner(k, s, r, rows, interval, path)
    }
    fn launch_inner(&self, k: &Kernels, s: &Stream, r: u32, rows: usize, interval: u32, path: Exec) -> Result<()> {
        unsafe {
        match self {
            Op::Depth(a) => {
                let mut a = *a;
                let grids = [a.groups as u32, r, 1];
                k.launch("neu_depth", &LaunchConfig::new(grids, [512, 1, 1], s), &mut a)
            }
            Op::Rotate(a) => {
                let group_rows = if a.down != 0 { 8 } else if a.multi != 0 { 3 } else { 1 };
                let mut a = *a;
                let block = if a.down != 0 { 512 } else { a.size as u32 };
                k.launch(
                    "neu_rotate",
                    &LaunchConfig::new([9 * group_rows as u32, r, 1], [block, 1, 1], s),
                    &mut a,
                )
            }
            Op::RotOut(a) => {
                let mut a = *a;
                k.launch("neu_rotate_out", &LaunchConfig::new([3, r, 1], [256, 1, 1], s), &mut a)
            }
            Op::Nf4(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                let gx = (a.n_rows / 32) as u32;
                let gy = rows.div_ceil(32) as u32;
                let name = if rows == 1 { "neu_nf4" } else { "neu_nf4_multi" };
                let block = if rows == 1 && a.n_rows <= 4096 { 1024 } else { 512 };
                k.launch(name, &LaunchConfig::new([gx, gy, 1], [block, 1, 1], s), &mut a)
            }
            Op::Nf3(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                let gx = (a.n_rows / 32) as u32;
                let gy = rows.div_ceil(32) as u32;
                let name = if rows == 1 { "neu_nf3" } else { "neu_nf3_multi" };
                let block = if rows == 1 { 256 } else { 64 };
                k.launch(name, &LaunchConfig::new([gx, gy, 1], [block, 1, 1], s), &mut a)
            }
            Op::Nf5(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                let gx = (a.n_rows / 32) as u32;
                let gy = rows.div_ceil(32) as u32;
                let name = if rows == 1 { "neu_nf5" } else { "neu_nf5_multi" };
                let block = if rows == 1 { 256 } else { 512 };
                k.launch(name, &LaunchConfig::new([gx, gy, 1], [block, 1, 1], s), &mut a)
            }
            Op::DenseH(a) => {
                let mut a = *a;
                k.launch("neu_dense_h", &LaunchConfig::new([a.n_rows as u32, r, 1], [256, 1, 1], s), &mut a)
            }
            Op::DenseF(a) => {
                let mut a = *a;
                k.launch("neu_dense_f", &LaunchConfig::new([a.n_rows as u32, r, 1], [256, 1, 1], s), &mut a)
            }
            Op::Correction(a) => {
                let mut a = *a;
                let gx = ((a.n_rows + 3) / 4) as u32;
                k.launch("neu_correction", &LaunchConfig::new([gx, r, 1], [128, 1, 1], s), &mut a)
            }
            Op::NormPair(a) => {
                let mut a = *a;
                let gx = (2 - a.reuse) as u32;
                k.launch("neu_normalize_pair", &LaunchConfig::new([gx, r, 1], [256, 1, 1], s), &mut a)
            }
            Op::MsgGate(a) => {
                let mut a = *a;
                k.launch(
                    "neu_message_gate",
                    &LaunchConfig::new([(D / 8) as u32, r, 1], [256, 1, 1], s),
                    &mut a,
                )
            }
            Op::Residual(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                a.interval = interval as i32;
                let gy = rows.div_ceil(CONV_ROWS as usize) as u32;
                k.launch("neu_residual", &LaunchConfig::new([9, gy, 1], [256, 1, 1], s), &mut a)
            }
            Op::UpdateKv(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                a.interval = interval as i32;
                let gy = rows.div_ceil(CONV_ROWS as usize) as u32;
                let gx = if a.shard != 0 { 8 } else { 16 };
                k.launch("neu_update_kv", &LaunchConfig::new([gx, gy, 1], [128, 1, 1], s), &mut a)
            }
            Op::Attention { dec, sum, pre } => {
                if path == Exec::Decode {
                    let nkv = dec.kv_heads.max(1) as u32;
                    let mut d = *dec;
                    let mut sm = *sum;
                    k.launch(
                        "neu_attn_dec_part",
                        &LaunchConfig::new([nkv, d.n_splits as u32, r], [128, 1, 1], s),
                        &mut d,
                    )?;
                    k.launch("neu_attn_dec_sum", &LaunchConfig::new([nkv, r, 1], [128, 1, 1], s), &mut sm)
                } else {
                    let mut p = *pre;
                    p.rows = rows as i32;
                    let gy = rows.div_ceil(32) as u32;
                    let gx = p.kv_heads.max(1) as u32 * 3;
                    k.launch("neu_attn_prefill", &LaunchConfig::new([gx, gy, 1], [128, 1, 1], s), &mut p)
                }
            }
            Op::Expert { gemv, gemm } => {
                if rows == 1 {
                    let mut g = *gemv;
                    g.n_slots = 8;
                    k.launch("neu_expert_gemv", &LaunchConfig::new([72, 8, 1], [256, 1, 1], s), &mut g)
                } else {
                    let mut g = *gemm;
                    let ng = max_groups_for(rows) as i32;
                    g.n_groups = ng;
                    let (name, block) = if rows <= 16 { ("neu_expert_gemm1", 256) } else { ("neu_expert_gemm", 128) };
                    k.launch(name, &LaunchConfig::new([72, ng as u32, 1], [block, 1, 1], s), &mut g)
                }
            }
            Op::AttnProj { fast, multi } => {
                if rows == 1 {
                    let mut a = *fast;
                    let gx: u32 = a.n_rows.iter().map(|&n| (n as u32) / 32).sum();
                    k.launch("neu_attn_proj", &LaunchConfig::new([gx, 1, 1], [384, 1, 1], s), &mut a)
                } else {
                    for op in multi {
                        op.launch(k, s, rows, interval, path)?;
                    }
                    Ok(())
                }
            }
            Op::GateRoute(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                k.launch("neu_gate_route", &LaunchConfig::new([r * 128, 1, 1], [512, 1, 1], s), &mut a)
            }
            Op::Route(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                k.launch("neu_route", &LaunchConfig::new([r, 1, 1], [32, 1, 1], s), &mut a)
            }
            Op::LinkRoutes(a) => {
                if rows == 1 && path == Exec::Decode {
                    return Ok(());
                }
                let mut a = *a;
                a.rows = rows as i32;
                a.max_groups = max_groups_for(rows) as i32;
                k.launch("neu_link_routes", &LaunchConfig::new([1, 1, 1], [32, 1, 1], s), &mut a)
            }
            Op::Tail(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                let gx = (a.n_rows / 32) as u32;
                k.launch("neu_tail", &LaunchConfig::new([gx, r, 1], [128, 1, 1], s), &mut a)
            }
            Op::Unpermute(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                k.launch(
                    "neu_unpermute",
                    &LaunchConfig::new([((VOCAB as u32) + 255) / 256, r, 1], [256, 1, 1], s),
                    &mut a,
                )
            }
            Op::Copy(a) => {
                let mut a = *a;
                let gx = (a.n as u32 + 255) / 256;
                k.launch("neu_copy", &LaunchConfig::new([gx, r, 1], [256, 1, 1], s), &mut a)
            }
            Op::XchgBegin(a) => {
                let mut a = *a;
                k.launch("neu_xchg_begin", &LaunchConfig::new([1, 1, 1], [1, 1, 1], s), &mut a)
            }
            Op::Xchg(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                let d = a.d as usize;
                a.elems = (rows * d) as i32;
                if rows == 1 {
                    k.launch("neu_xchg_fast", &LaunchConfig::new([1, 1, 1], [256, 1, 1], s), &mut a)
                } else {
                    let gy = rows as u32;
                    let gx_pack = (((d / 4) + 255) / 256) as u32;
                    k.launch(
                        "neu_xchg_pack",
                        &LaunchConfig::new([gx_pack, gy, 1], [256, 1, 1], s),
                        &mut a,
                    )?;
                    let bytes = rows * d * 4;
                    let slot = (a.sync_idx & 3) as usize;
                    let host_dst = (a.peer_inbox_host as usize + slot * a.slot_stride as usize * 4)
                        as *mut u8;
                    unsafe {
                        crate::runtime::copy_dtoh_raw_async(host_dst, a.pack, bytes, s)?;
                    }
                    let gx = ((rows * d + 2047) / 2048) as u32;
                    k.launch(
                        "neu_xchg_sum",
                        &LaunchConfig::new([gx, 1, 1], [512, 1, 1], s),
                        &mut a,
                    )
                }
            }
            Op::Noop => Ok(()),
            Op::AddRows(a) => {
                let mut a = *a;
                a.rows = rows as i32;
                let gx = (a.n as u32 + 255) / 256;
                k.launch("neu_add_rows", &LaunchConfig::new([gx, r, 1], [256, 1, 1], s), &mut a)
            }
            Op::Tap(a) => {
                let mut a = *a;
                k.launch(
                    "neu_tap",
                    &LaunchConfig::new([((D as u32) + 255) / 256, r, 1], [256, 1, 1], s),
                    &mut a,
                )
            }
            Op::Fuse(a) => {
                let mut a = *a;
                k.launch("neu_fuse", &LaunchConfig::new([4, r, 1], [256, 1, 1], s), &mut a)
            }
            Op::DraftNorm(a) => {
                let mut a = *a;
                k.launch("neu_draft_norm", &LaunchConfig::new([1, r, 1], [256, 1, 1], s), &mut a)
            }
            Op::DraftInput(a) => {
                let mut a = *a;
                k.launch("neu_draft_input", &LaunchConfig::new([1, 1, 1], [256, 1, 1], s), &mut a)
            }
            Op::DraftKv(a) => {
                let mut a = *a;
                let gx = if a.chain != 0 { 32 } else { 8 };
                k.launch("neu_draft_kv", &LaunchConfig::new([gx, r, 1], [128, 1, 1], s), &mut a)
            }
            Op::DraftAttn(a) => {
                let mut a = *a;
                k.launch("neu_draft_attn", &LaunchConfig::new([24, 1, 1], [128, 1, 1], s), &mut a)
            }
            Op::DraftAdd(a) => {
                let mut a = *a;
                let gx = (a.n as u32 + 255) / 256;
                k.launch("neu_draft_add", &LaunchConfig::new([gx, r, 1], [256, 1, 1], s), &mut a)
            }
            Op::DraftSilu(a) => {
                let mut a = *a;
                let gx = (a.n as u32 + 255) / 256;
                k.launch("neu_draft_silu", &LaunchConfig::new([gx, r, 1], [256, 1, 1], s), &mut a)
            }
            Op::DraftPick(a) => {
                let mut a = *a;
                let gx = (a.n as u32 + 255) / 256;
                k.launch("neu_draft_pick", &LaunchConfig::new([gx, 1, 1], [256, 1, 1], s), &mut a)
            }
            Op::Restore(a) => {
                let mut a = *a;
                let gx = (a.rows as u32 + 255) / 256;
                k.launch("neu_restore", &LaunchConfig::new([gx, 1, 1], [256, 1, 1], s), &mut a)
            }
        }
        }
    }
}

#[derive(Clone)]
struct XchgBuild {
    state: u64,
    peer_inbox: u64,
    local_inbox: u64,
    remote_flag: u64,
    local_flag: u64,
    pack: u64,
    peer_inbox_host: u64,
    slot_stride: i32,
}

struct Builder {
    loader: Loader,
    ctx: Context,
    bufs: HashMap<String, DeviceBuffer>,
    ptrs: HashMap<String, u64>,
    ops: Vec<Op>,
    shard: Option<usize>,
    xchg: Option<XchgBuild>,
    xchg_count: usize,
}

impl Builder {
    fn new(loader: Loader, ctx: Context, shard: Option<usize>, xchg: Option<XchgBuild>) -> Self {
        Self {
            loader,
            ctx,
            bufs: HashMap::new(),
            ptrs: HashMap::new(),
            ops: Vec::new(),
            shard,
            xchg,
            xchg_count: 0,
        }
    }
    fn sharded(&self) -> bool {
        self.shard.is_some()
    }
    fn rank2(&self) -> usize {
        self.shard.unwrap_or(0)
    }
    fn xchg_op(&mut self, src: &str, dst: &str, d: i32) -> Result<()> {
        self.xchg_full(src, dst, d, 0, 0, 1)
    }
    fn xchg_full(
        &mut self,
        src: &str,
        dst: &str,
        d: i32,
        src_off: i32,
        dst_off: i32,
        add_local: i32,
    ) -> Result<()> {
        let x = self.xchg.clone().context("TP=2 exchange without comm endpoints")?;
        let idx = self.xchg_count as i32;
        self.xchg_count += 1;
        let args = NeuXchgArgs {
            state: x.state,
            src: self.ptr(src)?,
            dst: self.ptr(dst)?,
            peer_inbox: x.peer_inbox,
            local_inbox: x.local_inbox,
            remote_flag: x.remote_flag,
            local_flag: x.local_flag,
            pack: x.pack,
            peer_inbox_host: x.peer_inbox_host,
            elems: 0,
            d,
            src_off,
            dst_off,
            add_local,
            row_stride: NEU_STRIDE as i32,
            slot_stride: x.slot_stride,
            sync_idx: idx,
            syncs_per_step: 0,
            rows: 0,
        };
        self.op(Op::Xchg(args));
        Ok(())
    }
    fn ptr(&self, key: &str) -> Result<u64> {
        self.ptrs.get(key).copied().with_context(|| format!("missing buffer {key}"))
    }
    fn put(&mut self, key: &str, data: &[u8]) -> Result<()> {
        ensure!(!self.bufs.contains_key(key), "duplicate GPU allocation {key}");
        let b = DeviceBuffer::alloc(&self.ctx, data.len().max(16))?;
        b.write(0, data)?;
        self.ptrs.insert(key.to_owned(), b.ptr());
        self.bufs.insert(key.to_owned(), b);
        Ok(())
    }
    fn alloc(&mut self, key: &str, bytes: usize) -> Result<()> {
        ensure!(!self.bufs.contains_key(key), "duplicate GPU allocation {key}");
        let b = DeviceBuffer::alloc(&self.ctx, bytes.max(16))?;
        b.zero()?;
        self.ptrs.insert(key.to_owned(), b.ptr());
        self.bufs.insert(key.to_owned(), b);
        Ok(())
    }
    fn weight(&mut self, key: &str, nbytes: usize) -> Result<()> {
        if self.bufs.contains_key(key) {
            return Ok(());
        }
        let v = self.loader.bytes(key, nbytes)?;
        self.put(key, &v)
    }
    fn op(&mut self, op: Op) {
        self.ops.push(op);
    }
    fn dense_h(
        &mut self,
        wname: &str,
        x: &str,
        y: &str,
        n_rows: u32,
        k: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        self.weight(wname, (n_rows as usize) * (k as usize) * 2)?;
        let args = NeuDenseArgs {
            w: self.ptr(wname)?,
            x: self.ptr(x)?,
            y: self.ptr(y)?,
            k: k as i32,
            x_off: x_off as i32,
            x_row_stride: NEU_STRIDE as i32,
            y_row_stride: NEU_STRIDE as i32,
            y_off: y_off as i32,
            n_rows: n_rows as i32,
            rows: 0,
            _pad: 0,
            _pad2: 0,
        };
        self.op(Op::DenseH(args));
        Ok(())
    }
    fn dense_f(
        &mut self,
        wname: &str,
        x: &str,
        y: &str,
        n_rows: u32,
        k: u32,
        x_off: u32,
        y_off: u32,
    ) -> Result<()> {
        self.weight(wname, (n_rows as usize) * (k as usize) * 4)?;
        let args = NeuDenseArgs {
            w: self.ptr(wname)?,
            x: self.ptr(x)?,
            y: self.ptr(y)?,
            k: k as i32,
            x_off: x_off as i32,
            x_row_stride: NEU_STRIDE as i32,
            y_row_stride: NEU_STRIDE as i32,
            y_off: y_off as i32,
            n_rows: n_rows as i32,
            rows: 0,
            _pad: 0,
            _pad2: 0,
        };
        self.op(Op::DenseF(args));
        Ok(())
    }
    fn correction(
        &mut self,
        wname: &str,
        x: &str,
        y: &str,
        n_rows: u32,
        rank: u32,
        y_off: u32,
    ) -> Result<()> {
        self.weight(wname, (n_rows as usize) * (rank as usize) * 2)?;
        self.op(Op::Correction(NeuCorrectionArgs {
            w: self.ptr(wname)?,
            x: self.ptr(x)?,
            y: self.ptr(y)?,
            rank: rank as i32,
            x_row_stride: NEU_STRIDE as i32,
            y_row_stride: NEU_STRIDE as i32,
            y_off: y_off as i32,
            n_rows: n_rows as i32,
            rows: 0,
            _pad: 0,
            _pad2: 0,
            _pad3: 0,
        }));
        Ok(())
    }
    fn depth(
        &mut self,
        cur: &str,
        blocks: &str,
        q: &str,
        out: &str,
        n_blocks: u32,
        q_group: u32,
        store: u32,
        groups: u32,
    ) -> Result<()> {
        self.op(Op::Depth(NeuDepthArgs {
            cur: self.ptr(cur)?,
            blocks: self.ptr(blocks)?,
            q: self.ptr(q)?,
            out: self.ptr(out)?,
            n_blocks: n_blocks as i32,
            q_group: q_group as i32,
            store: store as i32,
            rows: 0,
            groups: groups as i32,
        }));
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn rotate(
        &mut self,
        x: &str,
        norm: &str,
        signs: &str,
        q: &str,
        rot: &str,
        normed: &str,
        size: u32,
        multi: bool,
        down: bool,
        norm_rows: bool,
        rw: &str,
    ) -> Result<()> {
        self.op(Op::Rotate(NeuRotateArgs {
            x: self.ptr(x)?,
            norm: self.ptr(norm)?,
            signs: self.ptr(signs)?,
            q: self.ptr(q)?,
            rot: self.ptr(rot)?,
            normed: self.ptr(normed)?,
            rw: if rw.is_empty() { 0 } else { self.ptr(rw)? },
            size: size as i32,
            multi: i32::from(multi),
            down: i32::from(down),
            rows: 0,
            norm_rows: i32::from(norm_rows),
            _pad: 0,
        }));
        Ok(())
    }
    fn nf4(
        &mut self,
        pay: &str,
        sc: &str,
        x: &str,
        y: &str,
        k_groups: u32,
        x_off_h4: u32,
        out_row_stride: u32,
        out_off: u32,
        n_rows: u32,
    ) -> Result<()> {
        self.op(Op::Nf4(NeuNf4Args {
            pay: self.ptr(pay)?,
            sc: self.ptr(sc)?,
            x: self.ptr(x)?,
            y: self.ptr(y)?,
            k_groups: k_groups as i32,
            x_off_h4: x_off_h4 as i32,
            x_row_stride_h4: ROT_H4,
            out_row_stride: out_row_stride as i32,
            out_off: out_off as i32,
            n_rows: n_rows as i32,
            rows: 0,
        }));
        Ok(())
    }
    fn layer_weights(&mut self, ip: usize) -> Result<()> {
        let a = format!("L{ip:02}");
        let m = format!("{a}.moe");
        let meta = format!("{m}.meta");
        let raw = self.loader.bytes(&meta, 128 * 16)?;
        let mut pay_sizes = [0u64; 2];
        for (i, part) in ["gu", "dn"].iter().enumerate() {
            let pay = format!("{m}.{part}_pay");
            let size = self.loader.index.get(&pay).context("missing expert weights")?.nbytes;
            model::neutrino::host::validate_experts(&raw, i, size)
                .with_context(|| format!("invalid {pay}"))?;
            pay_sizes[i] = size;
        }
        let field = |e: usize, k: usize| -> u64 {
            u32::from_le_bytes(raw[e * 16 + k * 4..e * 16 + k * 4 + 4].try_into().unwrap()) as u64
        };
        if let Some(rk) = self.shard {
            let base = rk * 64;
            let end = base + 64;
            let gu_start = if base == 0 { 0 } else { field(base, 2) };
            let gu_end = if end == 128 { pay_sizes[0] } else { field(end, 2) };
            let dn_start = if base == 0 { 0 } else { field(base, 3) };
            let dn_end = if end == 128 { pay_sizes[1] } else { field(end, 3) };
            let gu_pay = format!("{m}.gu_pay");
            let dn_pay = format!("{m}.dn_pay");
            let gu_v = self.loader.bytes_range(&gu_pay, gu_start, (gu_end - gu_start) as usize)?;
            let dn_v = self.loader.bytes_range(&dn_pay, dn_start, (dn_end - dn_start) as usize)?;
            let mut meta_new = vec![0u8; 64 * 16];
            for e in 0..64 {
                let g = base + e;
                meta_new[e * 16..e * 16 + 4].copy_from_slice(&raw[g * 16..g * 16 + 4]);
                meta_new[e * 16 + 4..e * 16 + 8].copy_from_slice(&raw[g * 16 + 4..g * 16 + 8]);
                let sg = (field(g, 2) - gu_start) as u32;
                let sd = (field(g, 3) - dn_start) as u32;
                meta_new[e * 16 + 8..e * 16 + 12].copy_from_slice(&sg.to_le_bytes());
                meta_new[e * 16 + 12..e * 16 + 16].copy_from_slice(&sd.to_le_bytes());
            }
            self.put(&meta, &meta_new)?;
            self.put(&format!("{m}.gu"), &gu_v)?;
            self.put(&format!("{m}.dn"), &dn_v)?;
            for part in ["gu", "dn"] {
                let al = format!("{m}.{part}_al");
                let v = self.loader.bytes_range(&al, (base * D * 2) as u64, 64 * D * 2)?;
                self.put(&al, &v)?;
            }
        } else {
            self.put(&meta, &raw)?;
            for (i, part) in ["gu", "dn"].iter().enumerate() {
                let pay = format!("{m}.{part}_pay");
                let v = self.loader.bytes(&pay, pay_sizes[i] as usize)?;
                self.put(&format!("{m}.{part}"), &v)?;
                self.weight(&format!("{m}.{part}_al"), 128 * D * 2)?;
            }
        }
        for (key, n, r) in [
            ("attn_in", D, 9),
            ("o_in", 3072, 3),
            ("gu", D, 9),
            ("dn", 1152, 9),
        ] {
            self.weight(&format!("{a}.sg.{key}"), n * 4)?;
            self.weight(&format!("{a}.Q.{key}"), r * r * 4)?;
        }
        for (key, n, k) in [
            ("q", 3072, D),
            ("k", 1024, D),
            ("v", 1024, D),
            ("o", D, 3072),
            ("og", 3072, D),
            ("rel", 384, D),
        ] {
            let five = (6..18).contains(&ip) && matches!(key, "k" | "v");
            let pay_name = format!("{a}.attn.{key}.pay");
            let sc_name = format!("{a}.attn.{key}.sc");
            let k_groups = k / 128;
            let full_pay = if five { n * k * 5 / 8 } else { n * k / 2 };
            let full_sc = n * k / if five { 32 } else { 64 };
            match self.shard {
                None => {
                    self.weight(&pay_name, full_pay)?;
                    self.weight(&sc_name, full_sc)?;
                }
                Some(rk) => {
                    let per_rg_pay = if five { 36 * 80 * 16 } else { k_groups * 128 * 16 };
                    let per_rg_sc = if five { 36 * 32 * 2 } else { k_groups * 32 * 2 };
                    let n_total_rg = n / 32;
                    if key == "o" {
                        // o_proj is replicated in full (after the f32 RotOut exchange).
                        self.weight(&pay_name, full_pay)?;
                        self.weight(&sc_name, full_sc)?;
                    } else {
                        let nrg = n_total_rg / 2;
                        let rg0 = rk * nrg;
                        let pv = self
                            .loader
                            .bytes_range(&pay_name, (rg0 * per_rg_pay) as u64, nrg * per_rg_pay)?;
                        let sv = self
                            .loader
                            .bytes_range(&sc_name, (rg0 * per_rg_sc) as u64, nrg * per_rg_sc)?;
                        self.put(&pay_name, &pv)?;
                        self.put(&sc_name, &sv)?;
                    }
                }
            }
        }
        let s = format!("side.layers.{ip}");
        let global = ip % 6 == 5;
        let mut nw = Vec::new();
        if global {
            for c in ["q", "k", "v"] {
                nw.extend(self.loader.bytes(&format!("{s}.{c}_input_layernorm.weight"), D * 4)?);
            }
        } else {
            nw = self.loader.bytes(&format!("{s}.input_layernorm.weight"), D * 4)?;
        }
        self.put(&format!("{s}.nw"), &nw)?;
        if ip != 0 {
            self.weight(
                &format!("{s}.attention_input.query"),
                if global { 12 * D } else { 4 * D },
            )?;
        }
        for (key, n) in [
            ("mlp_input.query", D),
            ("post_attention_layernorm.weight", D),
            ("post_attention_convolution.conv1d.weight", 4 * D),
            ("post_mlp_convolution.conv1d.weight", 4 * D),
            ("self_attn.q_proj.norm.scale", 3072),
            ("self_attn.relative_position_bias.norm.scale", 384),
            ("self_attn.relative_position_bias.proj", 16384),
        ] {
            self.weight(&format!("{s}.{key}"), n * 4)?;
        }
        for c in ["k", "v"] {
            let end = if global { "static_weight" } else { "conv1d.weight" };
            self.weight(&format!("{s}.self_attn.{c}_proj.sconv.{end}"), 4 * 4096)?;
        }
        if (6..18).contains(&ip) {
            self.weight(&format!("{a}.attn.q.eora_B"), 32 * 2304 * 2)?;
            match self.shard {
                None => {
                    self.weight(&format!("{a}.attn.q.eora_A"), 3072 * 32 * 2)?;
                }
                Some(rk) => {
                    let name = format!("{a}.attn.q.eora_A");
                    let v = self.loader.bytes_range(
                        &name,
                        (rk * 1536 * 32 * 2) as u64,
                        1536 * 32 * 2,
                    )?;
                    self.put(&name, &v)?;
                }
            }
            self.weight(&format!("{a}.attn.o.eora_B"), 32 * 3072 * 2)?;
            self.weight(&format!("{a}.attn.o.eora_A"), 2304 * 32 * 2)?;
        }
        self.weight(&format!("{s}.self_attn.sink_proj.weight"), 24 * 2304 * 4)?;
        if global {
            for c in ["k", "v"] {
                self.weight(
                    &format!("{s}.self_attn.{c}_proj.sconv.weight_proj.weight"),
                    32 * 2304 * 4,
                )?;
            }
        }
        self.weight(&format!("{s}.mlp.gate.weight"), 128 * 2304 * 2)?;
        Ok(())
    }
    fn gates(&mut self, ip: usize, attn: bool) -> Result<()> {
        let input = if attn && ip == 6 { "prelude" } else { "mixed" };
        let channels: &[&str] = if attn { &["q", "k", "v"] } else { &["mlp"] };
        for (j, key) in channels.iter().enumerate() {
            let base = format!("side.layers.{ip}.{key}_message_gate");
            let a_ch = if ip % 6 == 5 { j as u32 } else { 0 };
            let b_ch = if attn { j as u32 } else { 3 };
            let reuse = u32::from(a_ch == 0 && j > 0);
            self.op(Op::NormPair(NeuNormPairArgs {
                a: self.ptr(input)?,
                b: self.ptr("msg")?,
                z: self.ptr("pair")?,
                a_off: a_ch as i32,
                b_off: b_ch as i32,
                reuse: reuse as i32,
                rows: 0,
                _pad: 0,
            }));
            self.dense_h(&format!("{base}.down_proj.weight"), "pair", "low", 64, 4608, 0, 0)?;
            let gain = format!("{base}.message_gate_proj.weight");
            let forget = format!("{base}.forget_gate_proj.weight");
            self.weight(&gain, D * 64 * 2)?;
            self.weight(&forget, D * 64 * 2)?;
            self.op(Op::MsgGate(NeuMsgGateArgs {
                gain: self.ptr(&gain)?,
                forget: self.ptr(&forget)?,
                low: self.ptr("low")?,
                mixed: self.ptr(input)?,
                msg: self.ptr("msg")?,
                out: self.ptr("gated")?,
                x_ch: a_ch as i32,
                y_ch: b_ch as i32,
                z_ch: j as i32,
                rows: 0,
            }));
        }
        Ok(())
    }
    fn visit(
        &mut self,
        ip: usize,
        pass: usize,
        slot: usize,
        ctx_len: usize,
        n_splits_local: i32,
        n_splits_global: i32,
    ) -> Result<()> {
        let s = format!("side.layers.{ip}");
        let a = format!("L{ip:02}");
        let m = format!("{a}.moe");
        let global = ip % 6 == 5;
        let count = (ip / 6) as u32;
        let hist = (slot * VISIT_HISTORY) as u32;
        let kv_key = format!("cache.{slot}");
        let len = if global { ctx_len } else { ctx_len.min(1024 + BATCH) };
        let kv_bytes_per_tok = if self.sharded() { 1024 * 2 } else { 1024 * 4 };
        self.alloc(&kv_key, len * kv_bytes_per_tok)?;
        let repeat = pass > 0;
        if repeat {
            let add = self.ptr("rot")?;
            let _ = add;
            self.depth(
                "bank_out",
                "bank",
                "side.message_input.query",
                "msg",
                1,
                ((ip - 6) * 4) as u32,
                0,
                4,
            )?;
        }
        let input = if ip == 6 { "prelude" } else { "mixed" };
        if ip > 0 && !(repeat && ip == 6) {
            self.depth(
                "cur",
                "blocks",
                &format!("{s}.attention_input.query"),
                input,
                ip.div_ceil(6) as u32,
                0,
                0,
                if global { 3 } else { 1 },
            )?;
        }
        if repeat {
            self.gates(ip, true)?;
        }
        let x = if repeat {
            "gated"
        } else if ip == 0 {
            "cur"
        } else {
            input
        };
        let multi = global || repeat;
        self.rotate(
            x,
            &format!("{s}.nw"),
            &format!("{a}.sg.attn_in"),
            &format!("{a}.Q.attn_in"),
            "rot",
            "norm",
            256,
            multi,
            false,
            global,
            "",
        )?;
        {
            let names = ["q", "og", "rel", "k", "v"];
            let nrows = [3072i32, 3072, 384, 1024, 1024];
            let offs = [0i32, 0, 0, 576, 1152];
            let rk = self.rank2() as i32;
            let shard = self.sharded();
            let ln = [1536i32, 1536, 192, 512, 512];
            let mut pay = [0u64; 5];
            let mut sc = [0u64; 5];
            let mut out = [0u64; 5];
            let mut x_off = [0i32; 5];
            let mut out_off = [0i32; 5];
            let mut nr = [0i32; 5];
            let mut kind = [0i32; 5];
            let mut multi_ops = Vec::new();
            for (t, c) in names.iter().enumerate() {
                pay[t] = self.ptr(&format!("{a}.attn.{c}.pay"))?;
                sc[t] = self.ptr(&format!("{a}.attn.{c}.sc"))?;
                out[t] = self.ptr(c)?;
                x_off[t] = if multi { offs[t] } else { 0 };
                nr[t] = if shard { ln[t] } else { nrows[t] };
                out_off[t] = if shard { rk * ln[t] } else { 0 };
                if (6..18).contains(&ip) && matches!(*c, "k" | "v") {
                    kind[t] = 1;
                    multi_ops.push(Op::Nf5(NeuNf5Args {
                        pay: pay[t],
                        sc: sc[t],
                        x: self.ptr("rot")?,
                        y: out[t],
                        x_off_h4: x_off[t],
                        x_row_stride_h4: ROT_H4,
                        out_row_stride: NEU_STRIDE as i32,
                        out_off: out_off[t],
                        n_rows: nr[t],
                        rows: 0,
                        _pad: 0,
                        _pad2: 0,
                    }));
                } else {
                    multi_ops.push(Op::Nf4(NeuNf4Args {
                        pay: pay[t],
                        sc: sc[t],
                        x: self.ptr("rot")?,
                        y: out[t],
                        k_groups: (D / 128) as i32,
                        x_off_h4: x_off[t],
                        x_row_stride_h4: ROT_H4,
                        out_row_stride: NEU_STRIDE as i32,
                        out_off: out_off[t],
                        n_rows: nr[t],
                        rows: 0,
                    }));
                }
            }
            let fast = NeuAttnProjArgs {
                x: self.ptr("rot")?,
                pay,
                sc,
                out,
                x_row_stride_h4: ROT_H4,
                out_row_stride: NEU_STRIDE as i32,
                rows: 1,
                k_groups: (D / 128) as i32,
                x_off,
                out_off,
                n_rows: nr,
                kind,
                _pad: 0,
            };
            self.op(Op::AttnProj { fast, multi: multi_ops });
        }
        if (6..18).contains(&ip) {
            self.dense_h(&format!("{a}.attn.q.eora_B"), "norm", "low", 32, 2304, 0, 0)?;
            if self.sharded() {
                let rk = self.rank2() as u32;
                self.correction(&format!("{a}.attn.q.eora_A"), "low", "q", 1536, 32, rk * 1536)?;
            } else {
                self.correction(&format!("{a}.attn.q.eora_A"), "low", "q", 3072, 32, 0)?;
            }
        }
        let sa = format!("{s}.self_attn");
        self.dense_f(&format!("{sa}.sink_proj.weight"), "norm", "extra", 24, 2304, 0, 0)?;
        if global {
            for (c, j) in [("k", 1u32), ("v", 2u32)] {
                self.dense_f(
                    &format!("{sa}.{c}_proj.sconv.weight_proj.weight"),
                    "norm",
                    "extra",
                    32,
                    2304,
                    j * 2304,
                    24 + (j - 1) * 32,
                )?;
            }
        }
        let end = if global { "static_weight" } else { "conv1d.weight" };
        self.op(Op::UpdateKv(NeuUpdateKvArgs {
            k: self.ptr("k")?,
            v: self.ptr("v")?,
            kw: self.ptr(&format!("{sa}.k_proj.sconv.{end}"))?,
            vw: self.ptr(&format!("{sa}.v_proj.sconv.{end}"))?,
            dynp: self.ptr("extra")?,
            history: self.ptr("history")?,
            kv: self.ptr(&kv_key)?,
            pos: self.ptr("pos")?,
            hist_off: hist as i32,
            global: i32::from(global),
            ring: len as i32,
            rows: 0,
            interval: 0,
            head_base: if self.sharded() { self.rank2() as i32 * 512 } else { 0 },
            shard: i32::from(self.sharded()),
        }));
        let n_splits = if global { n_splits_global } else { n_splits_local };
        let dec = NeuAttnDecArgs {
            q: self.ptr("q")?,
            rel: self.ptr("rel")?,
            gate: self.ptr("og")?,
            extra: self.ptr("extra")?,
            qscale: self.ptr(&format!("{sa}.q_proj.norm.scale"))?,
            rscale: self.ptr(&format!("{sa}.relative_position_bias.norm.scale"))?,
            rproj: self.ptr(&format!("{sa}.relative_position_bias.proj"))?,
            cache: self.ptr(&kv_key)?,
            pos: self.ptr("pos")?,
            y: self.ptr("att")?,
            part: self.ptr("att_part")?,
            ring: len as i32,
            global: i32::from(global),
            n_splits,
            row: 0,
            q_pos: 0,
            single: 0,
            head_base: if self.sharded() { self.rank2() as i32 * 12 } else { 0 },
            kv_heads: if self.sharded() { 4 } else { 8 },
        };
        let pre = NeuAttnPreArgs {
            q: dec.q,
            rel: dec.rel,
            gate: dec.gate,
            extra: dec.extra,
            qscale: dec.qscale,
            rscale: dec.rscale,
            rproj: dec.rproj,
            cache: dec.cache,
            pos: dec.pos,
            y: dec.y,
            ring: len as i32,
            global: i32::from(global),
            rows: 0,
            head_base: if self.sharded() { self.rank2() as i32 * 12 } else { 0 },
            kv_heads: if self.sharded() { 4 } else { 8 },
            _pad: 0,
        };
        self.op(Op::Attention { dec, sum: dec, pre });
        if self.sharded() {
            let rk = self.rank2() as i32;
            self.xchg_full("att", "att", 1536, rk * 1536, (1 - rk) * 1536, 0)?;
        }
        let att_src = "att";
        self.op(Op::RotOut(NeuRotOutArgs {
            x: self.ptr(att_src)?,
            sg: self.ptr(&format!("{a}.sg.o_in"))?,
            q: self.ptr(&format!("{a}.Q.o_in"))?,
            y: self.ptr("rot")?,
            rows: 0,
            out_f32: 0,
        }));
        self.nf4(
            &format!("{a}.attn.o.pay"),
            &format!("{a}.attn.o.sc"),
            "rot",
            "post",
            24,
            0,
            NEU_STRIDE as u32,
            0,
            2304,
        )?;
        if (6..18).contains(&ip) {
            self.dense_h(&format!("{a}.attn.o.eora_B"), att_src, "low", 32, 3072, 0, 0)?;
            self.correction(&format!("{a}.attn.o.eora_A"), "low", "post", 2304, 32, 0)?;
        }
        if ip % 6 == 0 && !(repeat && ip == 6) {
            self.depth("cur", "norm", "post", "blocks", 0, 0, 1 + count * D as u32, 1)?;
        }
        self.op(Op::Residual(NeuResidualArgs {
            x: self.ptr("post")?,
            rw: self.ptr("rw")?,
            w: self.ptr(&format!("{s}.post_attention_convolution.conv1d.weight"))?,
            history: self.ptr("history")?,
            res: self.ptr("cur")?,
            out: self.ptr("mid")?,
            hist_off: (hist + 6144) as i32,
            mixed: 0,
            has_res: i32::from(ip % 6 != 0),
            rows: 0,
            interval: 0,
        }));
        self.depth(
            "mid",
            "blocks",
            &format!("{s}.mlp_input.query"),
            "mixed",
            count + 1,
            0,
            0,
            1,
        )?;
        if repeat {
            self.gates(ip, false)?;
        }
        let x = if repeat { "gated" } else { "mixed" };
        self.rotate(
            x,
            &format!("{s}.post_attention_layernorm.weight"),
            &format!("{a}.sg.gu"),
            &format!("{a}.Q.gu"),
            "rot",
            "norm",
            256,
            false,
            false,
            false,
            "",
        )?;
        self.weight(&format!("{s}.mlp.gate.weight"), 128 * 2304 * 2)?;
        self.op(Op::GateRoute(NeuGateRouteArgs {
            w: self.ptr(&format!("{s}.mlp.gate.weight"))?,
            x: self.ptr("norm")?,
            bias: self.ptr("router_bias")?,
            ids: self.ptr("ids")?,
            rw: self.ptr("rw")?,
            scores: self.ptr("scores")?,
            counters: self.ptr("route_counters")?,
            layer: ip as i32,
            rows: 0,
            tp_rank: self.shard.map(|r| r as i32).unwrap_or(-1),
            _pad: 0,
        }));
        self.op(Op::LinkRoutes(NeuLinkArgs {
            ids: self.ptr("ids")?,
            slots: self.ptr("slots")?,
            group_expert: self.ptr("group_expert")?,
            group_len: self.ptr("group_len")?,
            n_groups_out: self.ptr("n_groups")?,
            rows: 0,
            max_groups: 0,
        }));
        let gemm_gu = NeuExpertGemmArgs {
            pay: self.ptr(&format!("{m}.gu"))?,
            meta: self.ptr(&format!("{m}.meta"))?,
            al: self.ptr(&format!("{m}.gu_al"))?,
            slots: self.ptr("slots")?,
            group_expert: self.ptr("group_expert")?,
            group_len: self.ptr("group_len")?,
            x: self.ptr("rot")?,
            out: self.ptr("gu")?,
            book: self.ptr("ebook")?,
            n_groups: 0,
            x_token_stride: NEU_STRIDE as i32,
            x_route_stride: 0,
            x_off: 0,
            kind: 0,
            _pad: 0,
            _pad2: 0,
        };
        let n_exp = if self.sharded() { 64 } else { 128 };
        let gemv_gu = NeuExpertGemvArgs {
            pay: gemm_gu.pay,
            meta: gemm_gu.meta,
            al: gemm_gu.al,
            ids: self.ptr("ids")?,
            x: gemm_gu.x,
            out: gemm_gu.out,
            book: gemm_gu.book,
            n_slots: 8,
            x_token_stride: NEU_STRIDE as i32,
            x_route_stride: 0,
            x_off: 0,
            kind: 0,
            n_experts: n_exp,
        };
        self.op(Op::Expert { gemv: gemv_gu, gemm: gemm_gu });
        let down_rw = if self.sharded() { "rw" } else { "" };
        self.rotate(
            "gu",
            "norm",
            &format!("{a}.sg.dn"),
            &format!("{a}.Q.dn"),
            "rot",
            "mixed",
            128,
            false,
            true,
            false,
            down_rw,
        )?;
        let gemm_dn = NeuExpertGemmArgs {
            pay: self.ptr(&format!("{m}.dn"))?,
            meta: self.ptr(&format!("{m}.meta"))?,
            al: self.ptr(&format!("{m}.dn_al"))?,
            slots: self.ptr("slots")?,
            group_expert: self.ptr("group_expert")?,
            group_len: self.ptr("group_len")?,
            x: self.ptr("rot")?,
            out: self.ptr("dn")?,
            book: self.ptr("ebook")?,
            n_groups: 0,
            x_token_stride: NEU_STRIDE as i32,
            x_route_stride: 1152,
            x_off: 0,
            kind: 1,
            _pad: 0,
            _pad2: 0,
        };
        let gemv_dn = NeuExpertGemvArgs {
            pay: gemm_dn.pay,
            meta: gemm_dn.meta,
            al: gemm_dn.al,
            ids: self.ptr("ids")?,
            x: gemm_dn.x,
            out: gemm_dn.out,
            book: gemm_dn.book,
            n_slots: 8,
            x_token_stride: NEU_STRIDE as i32,
            x_route_stride: 1152,
            x_off: 0,
            kind: 1,
            n_experts: n_exp,
        };
        self.op(Op::Expert { gemv: gemv_dn, gemm: gemm_dn });
        if self.sharded() {
            self.op(Op::Residual(NeuResidualArgs {
                x: self.ptr("dn")?,
                rw: self.ptr("rw")?,
                w: self.ptr(&format!("{s}.post_mlp_convolution.conv1d.weight"))?,
                history: self.ptr("history")?,
                res: self.ptr("mid")?,
                out: self.ptr("curp")?,
                hist_off: (hist + 13056) as i32,
                mixed: 1,
                has_res: 0,
                rows: 0,
                interval: 0,
            }));
            self.xchg_op("curp", "curp", D as i32)?;
            self.op(Op::AddRows(NeuAddRowsArgs {
                a: self.ptr("curp")?,
                b: self.ptr("mid")?,
                dst: self.ptr("cur")?,
                n: D as i32,
                stride: NEU_STRIDE as i32,
                rows: 0,
                _pad: 0,
            }));
        } else {
            self.op(Op::Residual(NeuResidualArgs {
                x: self.ptr("dn")?,
                rw: self.ptr("rw")?,
                w: self.ptr(&format!("{s}.post_mlp_convolution.conv1d.weight"))?,
                history: self.ptr("history")?,
                res: self.ptr("mid")?,
                out: self.ptr("cur")?,
                hist_off: (hist + 13056) as i32,
                mixed: 1,
                has_res: 1,
                rows: 0,
                interval: 0,
            }));
        }
        Ok(())
    }
}

struct Checkpoint {
    end: usize,
    histories: Vec<Vec<u8>>,
}

struct Draft {
    propose: Option<GraphExec>,
    verify: Vec<GraphExec>,
    restore: GraphExec,
}

struct Rank {
    kernels: Kernels,
    ctx: Context,
    stream: Stream,
    bufs: HashMap<String, DeviceBuffer>,
    body_ops: Vec<Op>,
    head_ops: Vec<Op>,
    decode_graph: GraphExec,
    draft: Option<Draft>,
    embed_stage: PinnedStaging,
    small_stage: PinnedStaging,
}

struct XchgKeep {
    _state: Vec<DeviceBuffer>,
    _inbox: Vec<HostMappedBuffer>,
    _flags: Vec<HostMappedBuffer>,
}

/// Dual-rail RoCEv2 RDMA ring transport for Neutrino-2's 4-slot f32 exchange ring.
///
/// Field drop order is safety-critical: `proxy` joins and stops before `_mrs` are deregistered
/// and before the backing `RdmaHostBuffer`s are unmapped.
struct NeutrinoRdmaComm {
    proxy: RdmaProxy,
    _mrs: Vec<RdmaMr>,
    _tx_inbox: RdmaHostBuffer,
    _rx_inbox: RdmaHostBuffer,
    _tx_flags: RdmaHostBuffer,
    _rx_flags: RdmaHostBuffer,
    _rx_rail_flags: RdmaHostBuffer,
    _state: DeviceBuffer,
    n_rails: usize,
}

impl NeutrinoRdmaComm {
    fn open_rdma(
        ctx: &Context,
        rank: usize,
        peer_ip_hint: Option<std::net::Ipv4Addr>,
        exchange: impl FnOnce(RdmaRingHandshake) -> Result<RdmaRingHandshake>,
    ) -> Result<(Arc<Self>, XchgBuild, Arc<RdmaMailbox>)> {
        ensure!(rank < 2, "NeutrinoRdmaComm rank must be 0 or 1 (got {rank})");
        let lib = IbvLib::load()?;
        let rail_infos = discover_roce_rails(peer_ip_hint)?;
        ensure!(
            !rail_infos.is_empty(),
            "NeutrinoRdmaComm::open_rdma: no active RoCEv2 RDMA rails discovered"
        );
        let n_local_rails = rail_infos.len().min(RDMA_MAX_RAILS);
        let mut rails = Vec::with_capacity(n_local_rails);
        for info in &rail_infos[..n_local_rails] {
            rails.push(RdmaRail::open(&lib, info)?);
        }

        const SLOTS: usize = 4;
        let slot_stride = BATCH * 3072;
        let slot_bytes = slot_stride * 4;
        let inbox_bytes = SLOTS * slot_bytes;
        let flag_bytes = SLOTS * 16 * 8;
        let rail_flag_bytes = RDMA_MAX_RAILS * SLOTS * 128;

        let tx_inbox = RdmaHostBuffer::alloc_zeroed(ctx, inbox_bytes)?;
        let rx_inbox = RdmaHostBuffer::alloc_zeroed(ctx, inbox_bytes)?;
        let tx_flags = RdmaHostBuffer::alloc_zeroed(ctx, flag_bytes)?;
        let rx_flags = RdmaHostBuffer::alloc_zeroed(ctx, flag_bytes)?;
        let rx_rail_flags = RdmaHostBuffer::alloc_zeroed(ctx, rail_flag_bytes)?;

        let mb_tx_buf = RdmaHostBuffer::alloc_zeroed(ctx, RDMA_MAILBOX_BUF_BYTES)?;
        let mb_rx_buf = RdmaHostBuffer::alloc_zeroed(ctx, RDMA_MAILBOX_BUF_BYTES)?;
        let mut mb_tx_mrs = Vec::with_capacity(n_local_rails);
        let mut mb_rx_mrs = Vec::with_capacity(n_local_rails);
        let mut mb_qps = Vec::with_capacity(n_local_rails);

        let mut data_qps = Vec::with_capacity(n_local_rails);
        let mut tx_inbox_lkey = [0u32; RDMA_MAX_RAILS];
        let mut mrs: Vec<RdmaMr> = Vec::with_capacity(n_local_rails * 5);
        let mut local_rail_exchanges = Vec::with_capacity(n_local_rails);

        for (ri, rail) in rails.iter().enumerate() {
            let m_tx_inbox = rail.reg_mr(&tx_inbox)?;
            let m_rx_inbox = rail.reg_mr(&rx_inbox)?;
            let m_tx_flags = rail.reg_mr(&tx_flags)?;
            let m_rx_flags = rail.reg_mr(&rx_flags)?;
            let m_rail_flags = rail.reg_mr(&rx_rail_flags)?;
            let qp = rail.create_qp(128, 256)?;

            let m_mb_tx = rail.reg_mr(&mb_tx_buf)?;
            let m_mb_rx = rail.reg_mr(&mb_rx_buf)?;
            let mb_qp = rail.create_qp(128, 256)?;

            tx_inbox_lkey[ri] = m_tx_inbox.lkey();

            local_rail_exchanges.push(RdmaRailExchange {
                dev_name: rail.info().dev_name.clone(),
                data_qp: qp.local_info(),
                mailbox_qp: Some(mb_qp.local_info()),
                rx_inbox: m_rx_inbox.remote_info(),
                rx_pkt: None,
                rx_bulk: None,
                rx_flags: m_rx_flags.remote_info(),
                rx_rail_flags: m_rail_flags.remote_info(),
                mailbox_rx: Some(m_mb_rx.remote_info()),
            });

            data_qps.push(qp);
            mb_tx_mrs.push(m_mb_tx);
            mb_rx_mrs.push(m_mb_rx);
            mb_qps.push(mb_qp);
            mrs.push(m_tx_inbox);
            mrs.push(m_rx_inbox);
            mrs.push(m_tx_flags);
            mrs.push(m_rx_flags);
            mrs.push(m_rail_flags);
        }

        let local_gids: Vec<[u8; 16]> = local_rail_exchanges
            .iter()
            .map(|r| r.data_qp.gid)
            .collect();
        let peer_hs = exchange(RdmaRingHandshake {
            rails: local_rail_exchanges,
            rdma_fp8: false,
        })?;
        ensure!(
            !peer_hs.rails.is_empty(),
            "NeutrinoRdmaComm::open_rdma: peer handshake reported 0 RDMA rails"
        );
        let peer_gids: Vec<[u8; 16]> = peer_hs.rails.iter().map(|r| r.data_qp.gid).collect();
        let rail_pairs = crate::tp::match_peer_rail_pairs(&local_gids, &peer_gids);
        let n_rails = rail_pairs.len();
        ensure!(
            n_rails >= 1,
            "NeutrinoRdmaComm::open_rdma: no matching RDMA rails between peers"
        );

        let mut rails_opt: Vec<Option<_>> = rails.into_iter().map(Some).collect();
        let mut qps_opt: Vec<Option<_>> = data_qps.into_iter().map(Some).collect();
        let mut mb_tx_opt: Vec<Option<_>> = mb_tx_mrs.into_iter().map(Some).collect();
        let mut mb_rx_opt: Vec<Option<_>> = mb_rx_mrs.into_iter().map(Some).collect();
        let mut mb_qp_opt: Vec<Option<_>> = mb_qps.into_iter().map(Some).collect();

        let mut rails = Vec::with_capacity(n_rails);
        let mut data_qps = Vec::with_capacity(n_rails);
        let mut mb_tx_mrs = Vec::with_capacity(n_rails);
        let mut mb_rx_mrs = Vec::with_capacity(n_rails);
        let mut mb_qps = Vec::with_capacity(n_rails);
        let mut sel_local_gids = Vec::with_capacity(n_rails);
        let mut sel_tx_inbox_lkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_idx = Vec::with_capacity(n_rails);

        for (ri, &(li, pi)) in rail_pairs.iter().enumerate() {
            ensure!(
                pi < RDMA_MAX_RAILS && pi < peer_hs.rails.len(),
                "NeutrinoRdmaComm::open_rdma: matched peer rail index {pi} out of bounds (max={RDMA_MAX_RAILS}, peer_rails={})",
                peer_hs.rails.len()
            );
            rails.push(rails_opt[li].take().context("duplicate matched local rail")?);
            data_qps.push(qps_opt[li].take().context("duplicate matched local QP")?);
            mb_tx_mrs.push(mb_tx_opt[li].take().context("duplicate matched mailbox TX MR")?);
            mb_rx_mrs.push(mb_rx_opt[li].take().context("duplicate matched mailbox RX MR")?);
            mb_qps.push(mb_qp_opt[li].take().context("duplicate matched mailbox QP")?);
            sel_local_gids.push(local_gids[li]);
            sel_tx_inbox_lkey[ri] = tx_inbox_lkey[li];
            peer_idx.push(pi);
        }
        drop(mb_qp_opt);
        drop(mb_tx_opt);
        drop(mb_rx_opt);
        drop(qps_opt);
        drop(rails_opt);
        let tx_inbox_lkey = sel_tx_inbox_lkey;
        let local_gids = sel_local_gids;

        let mut peer_inbox_rkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_flags_rkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_rail_flags_rkey = [0u32; RDMA_MAX_RAILS];

        let p0 = &peer_hs.rails[peer_idx[0]];
        let peer_inbox_base = p0.rx_inbox.addr;
        let peer_flags_base = p0.rx_flags.addr;
        let peer_rail_flags_base = p0.rx_rail_flags.addr;

        for ri in 0..n_rails {
            let pi = peer_idx[ri];
            let pr = &peer_hs.rails[pi];
            let need_rail_flag_bytes = rail_flag_bytes.max((pi + 1) * SLOTS * 128);

            ensure!(
                pr.rx_inbox.addr != 0 && pr.rx_inbox.len as usize >= inbox_bytes,
                "peer RDMA rail {} rx_inbox MR invalid (addr=0x{:x}, len={}, need>={inbox_bytes})",
                pr.dev_name,
                pr.rx_inbox.addr,
                pr.rx_inbox.len
            );
            ensure!(
                pr.rx_flags.addr != 0 && pr.rx_flags.len as usize >= flag_bytes,
                "peer RDMA rail {} rx_flags MR invalid (addr=0x{:x}, len={}, need>={flag_bytes})",
                pr.dev_name,
                pr.rx_flags.addr,
                pr.rx_flags.len
            );
            ensure!(
                pr.rx_rail_flags.addr != 0 && pr.rx_rail_flags.len as usize >= need_rail_flag_bytes,
                "peer RDMA rail {} rx_rail_flags MR invalid (addr=0x{:x}, len={}, need>={need_rail_flag_bytes})",
                pr.dev_name,
                pr.rx_rail_flags.addr,
                pr.rx_rail_flags.len
            );
            ensure!(
                pr.rx_inbox.addr == peer_inbox_base,
                "peer RDMA rail {} rx_inbox base mismatch (0x{:x} != 0x{:x})",
                pr.dev_name,
                pr.rx_inbox.addr,
                peer_inbox_base
            );
            ensure!(
                pr.rx_flags.addr == peer_flags_base,
                "peer RDMA rail {} rx_flags base mismatch (0x{:x} != 0x{:x})",
                pr.dev_name,
                pr.rx_flags.addr,
                peer_flags_base
            );
            ensure!(
                pr.rx_rail_flags.addr == peer_rail_flags_base,
                "peer RDMA rail {} rx_rail_flags base mismatch (0x{:x} != 0x{:x})",
                pr.dev_name,
                pr.rx_rail_flags.addr,
                peer_rail_flags_base
            );

            peer_inbox_rkey[ri] = pr.rx_inbox.rkey;
            peer_flags_rkey[ri] = pr.rx_flags.rkey;
            peer_rail_flags_rkey[ri] = pr.rx_rail_flags.rkey;
        }

        for ri in 0..n_rails {
            rails[ri].connect_qp(&data_qps[ri], &peer_hs.rails[peer_idx[ri]].data_qp)?;
        }

        let mb_local_ri = (0..n_rails)
            .filter(|&ri| {
                let pr = &peer_hs.rails[peer_idx[ri]];
                pr.mailbox_qp.is_some() && pr.mailbox_rx.is_some()
            })
            .min_by_key(|&ri| {
                let lg = local_gids[ri];
                let pg = peer_hs.rails[peer_idx[ri]].data_qp.gid;
                lg.min(pg)
            })
            .context("peer Neutrino RDMA handshake missing mailbox_qp/mailbox_rx on any matched rail")?;
        let pr_mb = &peer_hs.rails[peer_idx[mb_local_ri]];
        let peer_mb_qp = pr_mb
            .mailbox_qp
            .as_ref()
            .context("peer Neutrino RDMA handshake missing mailbox_qp")?;
        let peer_mb_rx = pr_mb
            .mailbox_rx
            .context("peer Neutrino RDMA handshake missing mailbox_rx")?;
        ensure!(
            peer_mb_rx.addr != 0 && peer_mb_rx.len as usize >= RDMA_MAILBOX_BUF_BYTES,
            "peer RDMA mailbox_rx MR invalid (addr=0x{:x}, len={}, need>={RDMA_MAILBOX_BUF_BYTES})",
            peer_mb_rx.addr,
            peer_mb_rx.len
        );

        let mb_qp = mb_qps.swap_remove(mb_local_ri);
        let mb_tx_mr = mb_tx_mrs.swap_remove(mb_local_ri);
        let mb_rx_mr = mb_rx_mrs.swap_remove(mb_local_ri);
        drop(mb_qps);
        drop(mb_tx_mrs);
        drop(mb_rx_mrs);
        rails[mb_local_ri].connect_qp(&mb_qp, peer_mb_qp)?;

        let mut slot_flags = [RdmaSlotFlags::default(); RDMA_MAX_SLOTS];
        let mut regions: [[Option<RdmaSlotRegion>; RDMA_MAX_SLOTS]; RDMA_MAX_REGIONS] =
            [[None; RDMA_MAX_SLOTS]; RDMA_MAX_REGIONS];

        for slot in 0..SLOTS {
            let flag_off = (slot * 128) as u64;
            let mut rf_host = [0u64; RDMA_MAX_RAILS];
            let mut rf_rem = [0u64; RDMA_MAX_RAILS];
            for ri in 0..n_rails {
                let off_loc = ((ri * SLOTS + slot) * 128) as u64;
                let off_rem = ((peer_idx[ri] * SLOTS + slot) * 128) as u64;
                rf_host[ri] = rx_rail_flags.host_ptr() as u64 + off_loc;
                rf_rem[ri] = peer_rail_flags_base + off_rem;
            }
            slot_flags[slot] = RdmaSlotFlags {
                tx_flag_host: tx_flags.host_ptr() as u64 + flag_off,
                rx_flag_host: rx_flags.host_ptr() as u64 + flag_off,
                rx_flag_remote: peer_flags_base + flag_off,
                rx_flag_rkey: peer_flags_rkey,
                rx_rail_flag_host: rf_host,
                rx_rail_flag_remote: rf_rem,
                rx_rail_flag_rkey: peer_rail_flags_rkey,
            };

            let inbox_off = (slot * slot_bytes) as u64;
            regions[0][slot] = Some(RdmaSlotRegion {
                tx_host_base: tx_inbox.host_ptr() as u64 + inbox_off,
                tx_lkey: tx_inbox_lkey,
                rx_remote_base: peer_inbox_base + inbox_off,
                rx_rkey: peer_inbox_rkey,
                capacity: slot_bytes,
            });
        }

        let ncpus = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        let pin_cpu = if ncpus >= 4 {
            Some((ncpus as usize) - 1 - (rank & 1))
        } else {
            None
        };
        let shared_abort = Arc::new(AtomicBool::new(false));
        let layout = RdmaRingLayout {
            n_slots: SLOTS,
            flags: slot_flags,
            regions,
            dual_rail_threshold: rdma_dual_rail_threshold(),
            pin_cpu,
            external_abort: Some(Arc::clone(&shared_abort)),
        };

        let mb_rail = rails[mb_local_ri].clone();
        let proxy = RdmaProxy::start(rails, data_qps, layout)?;
        let mailbox = Arc::new(RdmaMailbox::new(
            mb_rail,
            mb_qp,
            mb_tx_buf,
            mb_rx_buf,
            mb_tx_mr,
            mb_rx_mr,
            peer_mb_rx,
            shared_abort,
        )?);

        let state = DeviceBuffer::alloc(ctx, 512)?;
        state.zero()?;
        let xchg = XchgBuild {
            state: state.ptr(),
            peer_inbox: tx_inbox.dev_ptr(),
            local_inbox: rx_inbox.dev_ptr(),
            remote_flag: tx_flags.dev_ptr(),
            local_flag: rx_flags.dev_ptr(),
            pack: 0,
            peer_inbox_host: tx_inbox.host_ptr() as u64,
            slot_stride: slot_stride as i32,
        };

        let comm = Arc::new(Self {
            proxy,
            _mrs: mrs,
            _tx_inbox: tx_inbox,
            _rx_inbox: rx_inbox,
            _tx_flags: tx_flags,
            _rx_flags: rx_flags,
            _rx_rail_flags: rx_rail_flags,
            _state: state,
            n_rails,
        });
        Ok((comm, xchg, mailbox))
    }

    #[inline]
    fn wake_rdma(&self) {
        self.proxy.wake();
    }

    #[inline]
    fn abort_rdma(&self) {
        self.proxy.abort();
    }

    #[inline]
    fn is_rdma_aborted(&self) -> bool {
        self.proxy.is_aborted()
    }

    #[inline]
    fn rdma_last_error(&self) -> Option<String> {
        self.proxy.last_error()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct NeuClusterOpts {
    has_draft: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum NeuRpcReq {
    Reset,
    Prompt {
        ids: Vec<u32>,
        cached: usize,
        base_end: Option<usize>,
    },
    Step {
        id: u32,
        pos: usize,
    },
    DecodeLoop {
        start_seq: u64,
    },
}

#[derive(Clone, Debug, Serialize, Deserialize)]
enum NeuRpcResp {
    Ok,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct NeuInitReady {
    dev_name: String,
}

const NEU_MB_FORWARD: u32 = 1;
const NEU_MB_VERIFY: u32 = 2;
const NEU_MB_RESTORE: u32 = 3;
const NEU_MB_DONE: u32 = 4;

enum NeuMailboxMsg {
    Forward { tok: u32, pos: u32 },
    Verify { choice: u32, width: u32, pos: u32, ids: [u32; WIDTH] },
    Restore { used: u32 },
    Done { final_pos: u32 },
}

fn encode_neu_mb(msg: &NeuMailboxMsg) -> Vec<u8> {
    match *msg {
        NeuMailboxMsg::Forward { tok, pos } => {
            let mut b = Vec::with_capacity(12);
            b.extend_from_slice(&NEU_MB_FORWARD.to_le_bytes());
            b.extend_from_slice(&tok.to_le_bytes());
            b.extend_from_slice(&pos.to_le_bytes());
            b
        }
        NeuMailboxMsg::Verify { choice, width, pos, ids } => {
            let mut b = Vec::with_capacity((4 + WIDTH) * 4);
            b.extend_from_slice(&NEU_MB_VERIFY.to_le_bytes());
            b.extend_from_slice(&choice.to_le_bytes());
            b.extend_from_slice(&width.to_le_bytes());
            b.extend_from_slice(&pos.to_le_bytes());
            for id in ids {
                b.extend_from_slice(&id.to_le_bytes());
            }
            b
        }
        NeuMailboxMsg::Restore { used } => {
            let mut b = Vec::with_capacity(8);
            b.extend_from_slice(&NEU_MB_RESTORE.to_le_bytes());
            b.extend_from_slice(&used.to_le_bytes());
            b
        }
        NeuMailboxMsg::Done { final_pos } => {
            let mut b = Vec::with_capacity(8);
            b.extend_from_slice(&NEU_MB_DONE.to_le_bytes());
            b.extend_from_slice(&final_pos.to_le_bytes());
            b
        }
    }
}

fn decode_neu_mb(bytes: &[u8]) -> Result<NeuMailboxMsg> {
    let u32_at = |off: usize| -> Result<u32> {
        let sl: [u8; 4] = bytes
            .get(off..off + 4)
            .context("truncated Neutrino mailbox message")?
            .try_into()?;
        Ok(u32::from_le_bytes(sl))
    };
    let tag = u32_at(0)?;
    match tag {
        NEU_MB_FORWARD => {
            ensure!(bytes.len() == 12, "bad Neutrino Forward mailbox len {}", bytes.len());
            Ok(NeuMailboxMsg::Forward {
                tok: u32_at(4)?,
                pos: u32_at(8)?,
            })
        }
        NEU_MB_VERIFY => {
            ensure!(
                bytes.len() == (4 + WIDTH) * 4,
                "bad Neutrino Verify mailbox len {}",
                bytes.len()
            );
            let mut ids = [0u32; WIDTH];
            for (i, slot) in ids.iter_mut().enumerate() {
                *slot = u32_at(16 + i * 4)?;
            }
            Ok(NeuMailboxMsg::Verify {
                choice: u32_at(4)?,
                width: u32_at(8)?,
                pos: u32_at(12)?,
                ids,
            })
        }
        NEU_MB_RESTORE => {
            ensure!(bytes.len() == 8, "bad Neutrino Restore mailbox len {}", bytes.len());
            Ok(NeuMailboxMsg::Restore { used: u32_at(4)? })
        }
        NEU_MB_DONE => {
            ensure!(bytes.len() == 8, "bad Neutrino Done mailbox len {}", bytes.len());
            Ok(NeuMailboxMsg::Done { final_pos: u32_at(4)? })
        }
        other => bail!("unknown Neutrino mailbox tag {other}"),
    }
}

struct NeuClusterMaster {
    master: Mutex<ClusterMaster>,
    mailbox: Arc<RdmaMailbox>,
    mb_seq: u64,
    peer_watch: Option<ClusterPeerWatch>,
    comm: Arc<NeutrinoRdmaComm>,
    local_dev_name: String,
    peer_dev_name: String,
    shut_down: bool,
}

impl NeuClusterMaster {
    #[inline]
    fn next_mb_seq(&mut self) -> u64 {
        self.mb_seq += 1;
        self.mb_seq
    }
}

/// Native CUDA Neutrino-2 engine (`TP = 1`, local `TP = 2`, or 2-node RDMA `TP = 2`).
pub struct NeutrinoCuda {
    tp: usize,
    ranks: Vec<Rank>,
    embed: Embeddings,
    ctx_len: usize,
    pos: usize,
    processed: Vec<u32>,
    base: Option<Checkpoint>,
    checkpoints: Vec<Checkpoint>,
    history_zero: Vec<u8>,
    pub next_base: Option<usize>,
    pub last_prefix: PrefixReport,
    _xchg: Option<XchgKeep>,
    cluster: Option<NeuClusterMaster>,
}

fn n_splits_for(ctx: usize, global: bool) -> i32 {
    if global {
        (((ctx + 1023) / 1024).clamp(2, 16)) as i32
    } else {
        4
    }
}

#[inline]
unsafe fn launch_kernel<A: crate::params::KernelArgs>(
    k: &Kernels,
    name: &str,
    grid: [u32; 3],
    block: [u32; 3],
    s: &Stream,
    args: &mut A,
) -> Result<()> {
    unsafe { k.launch(name, &LaunchConfig::new(grid, block, s), args) }
}

fn as_bytes<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}
fn as_bytes_mut<T>(v: &mut [T]) -> &mut [u8] {
    unsafe {
        std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v))
    }
}

fn best_winners(values: &[[u32; 2]]) -> u32 {
    let mut best = f32::NEG_INFINITY;
    let mut token = 0u32;
    for &[bits, id] in values {
        let score = f32::from_bits(bits);
        if score > best || (score == best && id < token) {
            best = score;
            token = id;
        }
    }
    token
}

fn capture_rank_ops(
    kernels: &Kernels,
    ctx: &Context,
    stream: &Stream,
    ops: &[Op],
    rows: usize,
    interval: u32,
    path: Exec,
) -> Result<GraphExec> {
    ctx.bind()?;
    let cap = Graph::begin_capture_relaxed(stream)?;
    for op in ops {
        op.launch(kernels, stream, rows, interval, path)?;
    }
    let g = cap.end()?;
    let exec = g.instantiate(0)?;
    exec.upload(stream)?;
    Ok(exec)
}

#[allow(clippy::too_many_arguments)]
fn build_rank(
    device: Device,
    weights_path: &Path,
    ctx_len: usize,
    draft_path: Option<&Path>,
    shard: Option<usize>,
    xchg: Option<XchgBuild>,
) -> Result<(Rank, Embeddings)> {
    let ctx = Context::primary(&device)?;
    let stream = Stream::new(&ctx, 0)?;
    let sm = Sm::from_cc(device.compute_capability()?);
    let kernels = Kernels::load_auto(&ctx, sm)?;
    let mut loader = Loader::open(weights_path)?;
    let mut wbytes: u64 = 0;
    for (name, t) in &loader.index {
        if name.starts_with("embed.") {
            continue;
        }
        wbytes += t.nbytes;
    }
    let draft_bytes: u64 = if draft_path.is_some() { 160 << 20 } else { 0 };
    let (raw_free, total) = ctx.mem_info()?;
    let free = ctx.memory_for_slots().unwrap_or(raw_free);
    let kv = model::neutrino::host::kv_bytes(ctx_len, if shard.is_some() { 2 } else { 1 }) as u64;
    let need = wbytes / 2 + kv + (1200 << 20) + draft_bytes;
    ensure!(
        need <= (total as u64) * 97 / 100 || need <= free as u64 + (total as u64) / 8,
        "Neutrino-2 needs about {} MiB (VRAM {} MiB free / {} MiB total)",
        need >> 20,
        free >> 20,
        total >> 20
    );
    let embed = Embeddings::load(&mut loader)?;
    let mut b = Builder::new(loader, ctx.clone(), shard, xchg);
    for name in [
        "cur", "blocks", "mixed", "gated", "msg", "pair", "low", "bank_out", "bank", "prelude",
        "norm", "q", "og", "k", "v", "rel", "extra", "att", "post", "mid", "scores",
    ] {
        b.alloc(name, NEU_STRIDE * BATCH * 4)?;
    }
    b.alloc("rot", 2 * D * BATCH * 4)?;
    b.alloc("ids", 8 * BATCH * 4)?;
    b.alloc("rw", 8 * BATCH * 4)?;
    b.alloc("gu", 8 * D * BATCH * 4)?;
    b.alloc("dn", 8 * D * BATCH * 4)?;
    b.alloc("pos", 16)?;
    b.alloc("logits", VOCAB * WIDTH * 4)?;
    b.alloc("result", VOCAB * 4)?;
    b.alloc("candidates", WINNERS * 2 * WIDTH * 4)?;
    b.alloc("slots", MAX_GROUPS * ROUTES as usize * 2)?;
    b.alloc("group_expert", MAX_GROUPS * 4)?;
    b.alloc("group_len", MAX_GROUPS * 4)?;
    b.alloc("n_groups", 16)?;
    b.alloc("route_counters", BATCH * 4)?;
    b.alloc("history", HIST * HISTORY_SLOTS * 4)?;
    let max_splits = n_splits_for(ctx_len, true).max(n_splits_for(ctx_len, false)) as usize;
    b.alloc("att_part", WIDTH * 8 * max_splits * 3 * 132 * 4)?;
    if draft_path.is_some() {
        b.alloc("taps", 4 * D * BATCH * 4)?;
    }
    if shard.is_some() {
        b.alloc("curp", NEU_STRIDE * BATCH * 4)?;
        b.alloc("xchg_pack", 3072 * BATCH * 4)?;
        let pack = b.ptr("xchg_pack")?;
        if let Some(x) = b.xchg.as_mut() {
            x.pack = pack;
        }
    }
    let exp = b.loader.book("exp")?;
    let vbook = b.loader.book("vocab")?;
    b.weight("router_bias", 24 * 128 * 4)?;
    b.weight("side.message_input.query", 12 * 4 * D * 4)?;
    b.put("ebook", &table_halfs(&exp))?;
    b.put("vbook", &table_halfs(&vbook))?;
    if let Some(x) = b.xchg.clone() {
        b.op(Op::XchgBegin(NeuXchgArgs {
            state: x.state,
            ..Default::default()
        }));
    }
    let nsl = n_splits_for(ctx_len, false);
    let nsg = n_splits_for(ctx_len, true);
    let mut slot = 0usize;
    let mut loaded = [false; 24];
    for (pass, layers) in [(0usize, 0usize..18), (1, 6..18), (2, 6..18), (0, 18..24)] {
        if pass > 0 {
            let n = D as i32;
            let a1 = NeuCopyArgs {
                src: b.ptr("cur")?,
                dst: b.ptr("bank_out")?,
                n,
                src_off: 0,
                dst_off: 0,
                rows: 0,
                _pad: 0,
                _pad2: 0,
            };
            let a2 = NeuCopyArgs {
                src: b.ptr("blocks")?,
                dst: b.ptr("bank")?,
                n,
                src_off: (2 * D) as i32,
                dst_off: 0,
                rows: 0,
                _pad: 0,
                _pad2: 0,
            };
            b.op(Op::Copy(a1));
            b.op(Op::Copy(a2));
        }
        for ip in layers {
            if !loaded[ip] {
                b.layer_weights(ip)?;
                loaded[ip] = true;
            }
            b.visit(ip, pass, slot, ctx_len, nsl, nsg)?;
            if draft_path.is_some() && ip == 17 {
                b.op(Op::Tap(NeuTapArgs {
                    x: b.ptr("cur")?,
                    taps: b.ptr("taps")?,
                    tap: pass as i32,
                    rows: 0,
                    _pad: 0,
                    _pad2: 0,
                }));
            }
            slot += 1;
        }
    }
    // Head weights.
    for (name, n) in [
        ("side.final_input.query", D * 4),
        ("side.norm.weight", D * 4),
        ("head.sg", D * 4),
        ("head.Q", 81 * 4),
        ("head.t1_pay", 32768 * 1152),
        ("head.t1_sc", 32768 * 36),
        ("head.t2_pay", 65536 * 864),
        ("head.t2_sc", 65536 * 36),
        ("head.t3_pay", 101696 * 576),
        ("head.t3_al", 101696 * 2),
    ] {
        b.weight(name, n)?;
    }
    let inv = b.loader.bytes("head.inv_perm", VOCAB * 4)?;
    validate_perm(&inv)?;
    b.put("perm", &inv)?;
    let mut body_len = b.ops.len();
    // Final head mixes.
    b.depth("cur", "blocks", "side.final_input.query", "mixed", 4, 0, 0, 1)?;
    b.rotate(
        "mixed",
        "side.norm.weight",
        "head.sg",
        "head.Q",
        "rot",
        "norm",
        256,
        false,
        false,
        false,
        "",
    )?;
    let propose_ops = if let Some(dpath) = draft_path {
        b.op(Op::Tap(NeuTapArgs {
            x: b.ptr("norm")?,
            taps: b.ptr("taps")?,
            tap: 3,
            rows: 0,
            _pad: 0,
            _pad2: 0,
        }));
        let ops = b.build_draft(dpath)?;
        body_len = b.ops.len();
        Some(ops)
    } else {
        None
    };
    // Head ops.
    b.weight("head.t0_w", 58 * D * 2)?;
    b.nf4(
        "head.t1_pay",
        "head.t1_sc",
        "rot",
        "logits",
        18,
        0,
        VOCAB as u32,
        0,
        32768,
    )?;
    b.op(Op::Nf3(NeuNf3Args {
        pay: b.ptr("head.t2_pay")?,
        sc: b.ptr("head.t2_sc")?,
        x: b.ptr("rot")?,
        y: b.ptr("logits")?,
        k_groups: 18,
        x_off_h4: 0,
        x_row_stride_h4: ROT_H4,
        out_row_stride: VOCAB as i32,
        out_off: 32768,
        n_rows: 65536,
        rows: 0,
    }));
    b.op(Op::Tail(NeuTailArgs {
        pay: b.ptr("head.t3_pay")?,
        al: b.ptr("head.t3_al")?,
        x: b.ptr("rot")?,
        book: b.ptr("vbook")?,
        y: b.ptr("logits")?,
        x_off_h4: 0,
        x_row_stride_h4: ROT_H4,
        out_row_stride: VOCAB as i32,
        out_off: 98304,
        n_rows: 101696,
        rows: 0,
    }));
    b.op(Op::DenseH(NeuDenseArgs {
        w: b.ptr("head.t0_w")?,
        x: b.ptr("norm")?,
        y: b.ptr("logits")?,
        k: D as i32,
        x_off: 0,
        x_row_stride: NEU_STRIDE as i32,
        y_row_stride: VOCAB as i32,
        y_off: 200000,
        n_rows: 58,
        rows: 0,
        _pad: 0,
        _pad2: 0,
    }));
    b.op(Op::Unpermute(NeuUnpermuteArgs {
        logits: b.ptr("logits")?,
        perm: b.ptr("perm")?,
        result: b.ptr("result")?,
        candidates: b.ptr("candidates")?,
        logits_stride: VOCAB as i32,
        rows: 0,
        write_scores: 1,
        _pad: 0,
    }));
    let head_ops = b.ops.split_off(body_len);
    let n_xchg = b.xchg_count as i32;
    if n_xchg > 0 {
        for op in b.ops.iter_mut() {
            if let Op::Xchg(a) = op {
                a.syncs_per_step = n_xchg;
            }
        }
    }
    let history_ptr = b.ptr("history")?;
    let step_ptr = if draft_path.is_some() { b.ptr("step")? } else { 0 };
    let body_ops = b.ops;
    let bufs = b.bufs;
    let used: u64 = bufs.values().map(|b| b.len() as u64).sum();
    eprintln!("Neutrino-2 CUDA buffers: {} MiB", used >> 20);
    let embed_stage = PinnedStaging::alloc(&ctx, BATCH * D * 4)?;
    let small_stage = PinnedStaging::alloc(&ctx, 64)?;
    // TP=2 rank 1 only needs the shared trunk (it never produces logits or draft picks): replace
    // its draft / head ops with no-ops so both ranks keep identical op-list lengths for lockstep.
    let (body_ops, head_ops, propose_ops) = if shard == Some(1) {
        let skip = |op: &Op| {
            matches!(
                op.tag(),
                "Fuse"
                    | "Tap"
                    | "DraftNorm"
                    | "DraftInput"
                    | "DraftKv"
                    | "DraftAttn"
                    | "DraftAdd"
                    | "DraftSilu"
                    | "DraftPick"
                    | "Restore"
            )
        };
        let body: Vec<Op> = body_ops
            .into_iter()
            .map(|op| if skip(&op) { Op::Noop } else { op })
            .collect();
        (body, Vec::new(), None)
    } else {
        (body_ops, head_ops, propose_ops)
    };
    let combined: Vec<Op> = body_ops.iter().chain(head_ops.iter()).cloned().collect();
    let decode_graph = capture_rank_ops(&kernels, &ctx, &stream, &combined, 1, 0, Exec::Decode)?;
    let draft = if let Some(propose_ops) = propose_ops {
        let propose = capture_rank_ops(&kernels, &ctx, &stream, &propose_ops, 1, 0, Exec::Decode)?;
        let mut verify = Vec::new();
        for w in WIDTHS {
            verify.push(capture_rank_ops(&kernels, &ctx, &stream, &combined, w, 1, Exec::Decode)?);
        }
        let restore_op = Op::Restore(NeuRestoreArgs {
            h: history_ptr,
            step: step_ptr,
            snapshot_stride: HIST as i32,
            rows: (HIST / 4) as i32,
            _pad: 0,
            _pad2: 0,
        });
        let restore = capture_rank_ops(&kernels, &ctx, &stream, &[restore_op], 1, 0, Exec::Decode)?;
        Some(Draft { propose: Some(propose), verify, restore })
    } else if draft_path.is_some() && shard == Some(1) {
        // Rank 1 runs only the shared trunk for speculation verification (no head/draft ops).
        let mut verify = Vec::new();
        for w in WIDTHS {
            verify.push(capture_rank_ops(&kernels, &ctx, &stream, &combined, w, 1, Exec::Decode)?);
        }
        let restore_op = Op::Restore(NeuRestoreArgs {
            h: history_ptr,
            step: step_ptr,
            snapshot_stride: HIST as i32,
            rows: (HIST / 4) as i32,
            _pad: 0,
            _pad2: 0,
        });
        let restore = capture_rank_ops(&kernels, &ctx, &stream, &[restore_op], 1, 0, Exec::Decode)?;
        Some(Draft { propose: None, verify, restore })
    } else {
        None
    };
    stream.synchronize()?;
    let rank = Rank {
        kernels,
        ctx,
        stream,
        bufs,
        body_ops,
        head_ops,
        decode_graph,
        draft,
        embed_stage,
        small_stage,
    };
    Ok((rank, embed))
}


impl Builder {
    fn rotate_out(&mut self, x: &str, sg: &str, q: &str, y: &str) -> Result<()> {
        self.op(Op::RotOut(NeuRotOutArgs {
            x: self.ptr(x)?,
            sg: self.ptr(sg)?,
            q: self.ptr(q)?,
            y: self.ptr(y)?,
            rows: 0,
            out_f32: 0,
        }));
        Ok(())
    }
    fn draft_norm(&mut self, x: &str, nw: &str, ch: u32) -> Result<()> {
        self.op(Op::DraftNorm(NeuDraftNormArgs {
            x: self.ptr(x)?,
            w: self.ptr(nw)?,
            y: self.ptr("dx")?,
            base: self.ptr("base")?,
            pos: self.ptr("pos")?,
            ch: ch as i32,
            rows: 0,
            _pad: 0,
            _pad2: 0,
        }));
        Ok(())
    }
    fn draft_proj(&mut self, key: &str, x: &str, y: &str, n: usize, k: usize) -> Result<()> {
        let pay = format!("{key}.pay");
        let sc = format!("{key}.sc");
        self.weight(&pay, n * k / 2)?;
        self.weight(&sc, n * k / 64)?;
        self.op(Op::Nf4(NeuNf4Args {
            pay: self.ptr(&pay)?,
            sc: self.ptr(&sc)?,
            x: self.ptr(x)?,
            y: self.ptr(y)?,
            k_groups: (k / 128) as i32,
            x_off_h4: 0,
            x_row_stride_h4: ROT_H4,
            out_row_stride: NEU_STRIDE as i32,
            out_off: 0,
            n_rows: n as i32,
            rows: 0,
        }));
        Ok(())
    }
    fn build_draft(&mut self, dpath: &Path) -> Result<Vec<Op>> {
        self.weight("head.t0_w", 58 * D * 2)?;
        let mut target = std::mem::replace(&mut self.loader, Loader::open_draft(dpath)?);
        for key in ["fused", "dx", "dk", "dv"] {
            self.alloc(key, 4 * D * BATCH * 4)?;
        }
        for key in ["dq", "query", "hidden", "tmp", "dgate", "dup", "demb"] {
            self.alloc(key, 4 * D * 4)?;
        }
        self.alloc("base", (1024 + BATCH) * D * 4)?;
        self.alloc("step", 16)?;
        self.alloc("draft_out", 32826 * 4 + 16)?;
        self.alloc("picks", PICKS * 2 * 4)?;
        let ids = self.loader.bytes("vocab_ids", 32826 * 4)?;
        let perm = target.bytes("head.inv_perm", VOCAB * 4)?;
        for (i, id) in ids.chunks_exact(4).enumerate() {
            let tok = u32::from_le_bytes(id.try_into()?) as usize;
            ensure!(
                tok < VOCAB
                    && u32::from_le_bytes(perm[tok * 4..tok * 4 + 4].try_into()?) as usize
                        == if i < 32768 { i } else { i + 200000 - 32768 },
                "draft vocabulary mismatch"
            );
        }
        self.put("sub", &ids)?;
        let mut norms = Vec::new();
        for j in 0..4 {
            norms.extend(self.loader.bytes(&format!("tap_norm.{j}"), 4 * D)?);
        }
        self.put("tap_norms", &norms)?;
        self.weight("fuse_ch_weight", 16 * D * 4)?;
        self.op(Op::Fuse(NeuFuseArgs {
            taps: self.ptr("taps")?,
            tap_norms: self.ptr("tap_norms")?,
            mix: self.ptr("fuse_ch_weight")?,
            y: self.ptr("fused")?,
            rows: 0,
            _pad: 0,
            _pad2: 0,
            _pad3: 0,
        }));
        for key in [
            "input_dflare_norm",
            "step_bias",
            "gate_tgt",
            "gate_rec",
            "rec_norm",
            "norm.weight",
        ] {
            self.weight(key, 4 * D)?;
        }
        self.draft_norm("fused", "input_dflare_norm", 3)?;
        for (l, win) in [1024usize, 8192, 1024].into_iter().enumerate() {
            let ctxk = format!("context.{l}");
            self.alloc(&ctxk, (win + BATCH) * 1024 * 4)?;
            self.alloc(&format!("self.{l}"), WIDTH * 1024 * 4)?;
            let e = format!("E{l}");
            for key in ["dflare_norm", "in_norm", "post_norm"] {
                self.weight(&format!("{e}.{key}"), D * 4)?;
            }
            for key in ["k_norm_ctx", "q_norm", "k_norm"] {
                self.weight(&format!("{e}.{key}"), 128 * 4)?;
            }
            self.draft_norm("fused", &format!("{e}.dflare_norm"), l as u32)?;
            self.draft_proj(&format!("{e}.attn.k_proj_ctx"), "dx", "dk", 1024, D)?;
            self.draft_proj(&format!("{e}.attn.v_proj_ctx"), "dx", "dv", 1024, D)?;
            self.op(Op::DraftKv(NeuDraftKvArgs {
                k: self.ptr("dk")?,
                v: self.ptr("dv")?,
                nw: self.ptr(&format!("{e}.k_norm_ctx"))?,
                kv: self.ptr(&ctxk)?,
                step: self.ptr("step")?,
                q: self.ptr("dq")?,
                qw: self.ptr(&format!("{e}.q_norm"))?,
                query: self.ptr("query")?,
                ctx_win: (win + BATCH) as i32,
                chain: 0,
                rows: 0,
                _pad: 0,
            }));
        }
        let start = self.ops.len();
        self.op(Op::DraftInput(NeuDraftInputArgs {
            emb: self.ptr("demb")?,
            base: self.ptr("base")?,
            bias: self.ptr("step_bias")?,
            gt: self.ptr("gate_tgt")?,
            gr: self.ptr("gate_rec")?,
            rn: self.ptr("rec_norm")?,
            h: self.ptr("hidden")?,
            step: self.ptr("step")?,
            rows: 0,
            _pad: 0,
            _pad2: 0,
            _pad3: 0,
        }));
        for (l, win) in [1024usize, 8192, 1024].into_iter().enumerate() {
            let e = format!("E{l}");
            self.draft_norm("hidden", &format!("{e}.in_norm"), 0)?;
            for (name, rows, y) in [("q", 3072usize, "dq"), ("k", 1024, "dk"), ("v", 1024, "dv")] {
                self.draft_proj(&format!("{e}.attn.{name}_proj"), "dx", y, rows, D)?;
            }
            let chain = format!("self.{l}");
            self.op(Op::DraftKv(NeuDraftKvArgs {
                k: self.ptr("dk")?,
                v: self.ptr("dv")?,
                nw: self.ptr(&format!("{e}.k_norm"))?,
                kv: self.ptr(&chain)?,
                step: self.ptr("step")?,
                q: self.ptr("dq")?,
                qw: self.ptr(&format!("{e}.q_norm"))?,
                query: self.ptr("query")?,
                ctx_win: WIDTH as i32,
                chain: 1,
                rows: 0,
                _pad: 0,
            }));
            self.op(Op::DraftAttn(NeuDraftAttnArgs {
                q: self.ptr("query")?,
                ctx: self.ptr(&format!("context.{l}"))?,
                chain: self.ptr(&chain)?,
                step: self.ptr("step")?,
                y: self.ptr("dx")?,
                win: win as i32,
                rows: 0,
                _pad: 0,
                _pad2: 0,
            }));
            self.draft_proj(&format!("{e}.attn.o_proj"), "dx", "tmp", D, 3072)?;
            self.op(Op::DraftAdd(NeuDraftAddArgs {
                v: self.ptr("tmp")?,
                h: self.ptr("hidden")?,
                n: D as i32,
                rows: 0,
                v_row_stride: NEU_STRIDE as i32,
                h_row_stride: NEU_STRIDE as i32,
            }));
            self.draft_norm("hidden", &format!("{e}.post_norm"), 0)?;
            self.draft_proj(&format!("{e}.mlp.gate_proj"), "dx", "dgate", 9216, D)?;
            self.draft_proj(&format!("{e}.mlp.up_proj"), "dx", "dup", 9216, D)?;
            self.op(Op::DraftSilu(NeuDraftSiluArgs {
                x: self.ptr("dgate")?,
                u: self.ptr("dup")?,
                y: self.ptr("dx")?,
                n: 9216,
                rows: 0,
                _pad: 0,
                _pad2: 0,
            }));
            self.draft_proj(&format!("{e}.mlp.down_proj"), "dx", "tmp", D, 9216)?;
            self.op(Op::DraftAdd(NeuDraftAddArgs {
                v: self.ptr("tmp")?,
                h: self.ptr("hidden")?,
                n: D as i32,
                rows: 0,
                v_row_stride: NEU_STRIDE as i32,
                h_row_stride: NEU_STRIDE as i32,
            }));
        }
        self.loader = target;
        self.rotate(
            "hidden",
            "norm.weight",
            "head.sg",
            "head.Q",
            "dx",
            "tmp",
            256,
            false,
            false,
            false,
            "",
        )?;
        self.nf4(
            "head.t1_pay",
            "head.t1_sc",
            "dx",
            "draft_out",
            18,
            0,
            NEU_STRIDE as u32,
            0,
            32768,
        )?;
        self.dense_h("head.t0_w", "tmp", "draft_out", 58, 2304, 0, 32768)?;
        self.op(Op::DraftPick(NeuDraftPickArgs {
            x: self.ptr("draft_out")?,
            ids: self.ptr("sub")?,
            y: self.ptr("picks")?,
            n: 32826,
            _pad: 0,
            _pad2: 0,
            _pad3: 0,
        }));
        Ok(self.ops.split_off(start))
    }
}

impl NeutrinoCuda {
    fn buf(&self, r: usize, key: &str) -> Result<&DeviceBuffer> {
        self.ranks[r]
            .bufs
            .get(key)
            .with_context(|| format!("missing buffer {key}"))
    }
    fn sync_all(&self) -> Result<()> {
        for r in &self.ranks {
            r.stream.synchronize()?;
        }
        if let Some(cl) = &self.cluster {
            if cl.comm.is_rdma_aborted() {
                return Err(Self::cluster_rdma_lost(&cl.comm));
            }
        }
        Ok(())
    }
    fn launch_ops_all(&self, rows: usize, interval: u32, path: Exec) -> Result<()> {
        let dbg = std::env::var_os("LUNATIC_NEUTRINO_DEBUG").is_some();
        if dbg {
            for r in 0..self.ranks.len() {
                let rk = &self.ranks[r];
                rk.ctx.bind()?;
                for op in &rk.body_ops {
                    let t0 = std::time::Instant::now();
                    rk.stream.synchronize()?;
                    op.launch(&rk.kernels, &rk.stream, rows, interval, path)?;
                    rk.stream.synchronize()?;
                    let dt = t0.elapsed().as_secs_f64() * 1e3;
                    if dt > 0.02 {
                        eprintln!("neu rank{r} op {}: {:.3} ms", op.tag(), dt);
                    }
                }
            }
            return Ok(());
        }
        let nops = self.ranks[0].body_ops.len();
        for i in 0..nops {
            for r in 0..self.ranks.len() {
                let rk = &self.ranks[r];
                rk.ctx.bind()?;
                rk.body_ops[i].launch(&rk.kernels, &rk.stream, rows, interval, path)?;
            }
        }
        Ok(())
    }
    fn sync_read<T: Copy>(&self, key: &str, off: usize, dst: &mut [T]) -> Result<()> {
        self.sync_all()?;
        self.buf(0, key)?.read(off, as_bytes_mut(dst))
    }
    fn write_u32s(&mut self, key: &str, off: usize, vals: &[u32]) -> Result<()> {
        self.sync_all()?;
        for r in 0..self.ranks.len() {
            let rk = &mut self.ranks[r];
            rk.ctx.bind()?;
            let s = rk.small_stage.as_mut_slice();
            let b = as_bytes(vals);
            s[..b.len()].copy_from_slice(b);
            let ptr = rk.small_stage.as_ptr();
            let stream = &rk.stream;
            unsafe {
                rk.bufs
                    .get(key)
                    .with_context(|| format!("missing buffer {key}"))?
                    .write_from_ptr_async(off, ptr, b.len(), stream)?;
            }
        }
        Ok(())
    }
    fn cluster_rdma_lost(comm: &Arc<NeutrinoRdmaComm>) -> anyhow::Error {
        let msg = comm
            .rdma_last_error()
            .unwrap_or_else(|| "Neutrino-2 RDMA proxy aborted".to_string());
        anyhow::Error::new(ClusterPeerLost(msg))
    }
    fn cluster_mailbox_send_err(cl: &NeuClusterMaster, e: anyhow::Error) -> anyhow::Error {
        cl.mailbox.abort();
        cl.comm.abort_rdma();
        let msg = cl
            .comm
            .rdma_last_error()
            .unwrap_or_else(|| format!("Neutrino-2 RDMA mailbox send failed: {e:#}"));
        anyhow::Error::new(ClusterPeerLost(msg))
    }
    fn cluster_send_inner(
        master: &Mutex<ClusterMaster>,
        comm: &Arc<NeutrinoRdmaComm>,
        req: &NeuRpcReq,
    ) -> Result<()> {
        if comm.is_rdma_aborted() {
            return Err(Self::cluster_rdma_lost(comm));
        }
        comm.wake_rdma();
        let payload_json = serde_json::to_string(req)?;
        let mut m = master
            .lock()
            .map_err(|_| anyhow::anyhow!("Neutrino-2 cluster master mutex poisoned"))?;
        m.conn_mut()
            .send_frame(&ClusterCmd::Rpc { op: "neutrino".into(), payload_json }, &[])
    }
    fn cluster_recv_inner(
        master: &Mutex<ClusterMaster>,
        comm: &Arc<NeutrinoRdmaComm>,
    ) -> Result<NeuRpcResp> {
        let mut m = master
            .lock()
            .map_err(|_| anyhow::anyhow!("Neutrino-2 cluster master mutex poisoned"))?;
        let (ack, _): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
        if comm.is_rdma_aborted() {
            return Err(Self::cluster_rdma_lost(comm));
        }
        match ack {
            ClusterAck::Ok { payload_json } => Ok(serde_json::from_str(&payload_json)?),
            ClusterAck::Err { message } => bail!("Neutrino-2 cluster rank 1 error: {message}"),
            other => bail!("unexpected Neutrino-2 cluster ack: {other:?}"),
        }
    }
    fn cluster_finish_inner<T>(
        master: &Mutex<ClusterMaster>,
        comm: &Arc<NeutrinoRdmaComm>,
        r0: Result<T>,
    ) -> Result<T> {
        if comm.is_rdma_aborted() {
            return Err(Self::cluster_rdma_lost(comm));
        }
        let ack = Self::cluster_recv_inner(master, comm);
        if comm.is_rdma_aborted() {
            return Err(Self::cluster_rdma_lost(comm));
        }
        let val = r0?;
        let _ = ack?;
        Ok(val)
    }
    /// Open a 2-node RoCEv2 RDMA `TP = 2` Neutrino-2 engine (Rank 0 local on device 0 /
    /// `LUNATIC_CUDA_DEVICE`, Rank 1 on `peer`). Accepts either a Neutrino-2 model directory
    /// or a direct `neutrino-2-mac.weights` file path.
    pub fn open_cluster(
        dir_or_weights: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        peer: &PeerSpec,
    ) -> Result<Self> {
        crate::runtime::init()?;
        let dev0 = crate::tp::resolve_tp_devices(1, None)?[0];
        Self::open_cluster_on_device(dev0, dir_or_weights, draft_path, ctx_len, peer)
    }
    /// Open a 2-node RoCEv2 RDMA `TP = 2` Neutrino-2 engine on an explicit local `device`.
    pub fn open_cluster_on_device(
        device: Device,
        dir_or_weights: &Path,
        draft_path: Option<&Path>,
        ctx_len: usize,
        peer: &PeerSpec,
    ) -> Result<Self> {
        ensure!((1..=131_072).contains(&ctx_len), "invalid Neutrino-2 context {ctx_len}");
        let weights_path = if dir_or_weights.is_dir() {
            dir_or_weights.join("neutrino-2-mac.weights")
        } else {
            dir_or_weights.to_path_buf()
        };
        ensure!(
            weights_path.is_file(),
            "Neutrino-2 weights not found: {}",
            weights_path.display()
        );
        if let Some(dp) = draft_path {
            ensure!(dp.is_file(), "Neutrino-2 draft checkpoint not found: {}", dp.display());
        }
        crate::runtime::init()?;
        let abs_model = resolve_cluster_path(&weights_path)?;
        let abs_draft = draft_path.map(resolve_cluster_path).transpose()?;
        let opts = NeuClusterOpts {
            has_draft: abs_draft.is_some(),
        };
        let hs = ClusterHandshake::new(
            ClusterEngineKind::Neutrino,
            abs_model.to_string_lossy(),
            abs_draft.as_ref().map(|p| p.to_string_lossy().into_owned()),
            None,
            ctx_len,
            BATCH,
            usize::from(abs_draft.is_some()),
            serde_json::to_string(&opts)?,
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let ctx0 = Context::primary(&device)?;
        let local_dev_name = device.name()?;
        let peer_ip_hint: Option<std::net::Ipv4Addr> = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());
        let (comm, xchg, mailbox) =
            NeutrinoRdmaComm::open_rdma(&ctx0, 0, peer_ip_hint, |local_hs| {
                master.exchange_rdma(local_hs)
            })?;

        let r0_res = build_rank(device, &weights_path, ctx_len, draft_path, Some(0), Some(xchg));
        let init_ack: Result<(ClusterAck, Vec<u8>)> = master.conn_mut().recv_frame();
        let (rank0, embed, peer_dev_name) = match (r0_res, init_ack) {
            (Ok((r0, emb)), Ok((ClusterAck::Ok { payload_json }, _))) => {
                let ready: NeuInitReady = serde_json::from_str(&payload_json)
                    .context("parse Neutrino-2 cluster init ack")?;
                (r0, emb, ready.dev_name)
            }
            (Err(e), _) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e);
            }
            (Ok(_), Ok((ClusterAck::Err { message }, _))) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("Neutrino-2 cluster rank 1 init failed: {message}");
            }
            (Ok(_), Err(e)) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                return Err(e);
            }
            (Ok(_), Ok((other, _))) => {
                mailbox.abort();
                comm.abort_rdma();
                master.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
                bail!("unexpected Neutrino-2 cluster init ack: {other:?}");
            }
        };

        let watch_stream = master.conn_mut().try_clone_stream()?;
        let comm_w = Arc::clone(&comm);
        let mb_w = Arc::clone(&mailbox);
        let peer_watch = ClusterPeerWatch::start_with_abort(
            watch_stream,
            move || {
                mb_w.abort();
                comm_w.abort_rdma();
            },
            "neutrino-r0",
        )?;

        Ok(Self {
            tp: 2,
            ranks: vec![rank0],
            embed,
            ctx_len,
            pos: 0,
            processed: Vec::new(),
            base: None,
            checkpoints: Vec::new(),
            history_zero: vec![0u8; HIST * 4],
            next_base: None,
            last_prefix: PrefixReport::default(),
            _xchg: None,
            cluster: Some(NeuClusterMaster {
                master: Mutex::new(master),
                mailbox,
                mb_seq: 0,
                peer_watch: Some(peer_watch),
                comm,
                local_dev_name,
                peer_dev_name,
                shut_down: false,
            }),
        })
    }
    pub fn is_cluster(&self) -> bool {
        self.cluster.is_some()
    }
    /// Synchronously shuts down the remote Rank 1 cluster worker (up to 5 s) and aborts RDMA.
    pub fn shutdown_cluster(&mut self) {
        if let Some(cl) = self.cluster.as_mut() {
            if cl.shut_down {
                return;
            }
            cl.shut_down = true;
            if let Some(mut w) = cl.peer_watch.take() {
                w.stop_and_join();
            }
            if let Ok(mut m) = cl.master.lock() {
                m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            }
            cl.mailbox.abort();
            cl.comm.abort_rdma();
        }
    }
    /// Open a `TP = 1` Neutrino-2 engine on `device`.
    pub fn open(
        device: Device,
        weights_path: &Path,
        ctx_len: usize,
        draft_path: Option<&Path>,
    ) -> Result<Self> {
        Self::open_tp(&[device], weights_path, ctx_len, draft_path)
    }
    /// Open a `TP = 1` / `TP = 2` Neutrino-2 engine across `devices`.
    pub fn open_tp(
        devices: &[Device],
        weights_path: &Path,
        ctx_len: usize,
        draft_path: Option<&Path>,
    ) -> Result<Self> {
        ensure!((1..=131_072).contains(&ctx_len), "invalid Neutrino-2 context {ctx_len}");
        ensure!(
            (1..=2).contains(&devices.len()),
            "Neutrino-2 CUDA supports --tp 1 or --tp 2 (got {})",
            devices.len()
        );
        crate::runtime::init()?;
        let tp = devices.len();
        let mut keep: Option<XchgKeep> = None;
        let mut xchg_builds: Vec<Option<XchgBuild>> = vec![None; tp];
        if tp == 2 {
            let ctx0 = Context::primary(&devices[0])?;
            let ctx1 = Context::primary(&devices[1])?;
            let inbox_bytes = 4 * BATCH * 3072 * 4;
            let flag_bytes = 4 * 16 * 8;
            let inbox0 = HostMappedBuffer::alloc_zeroed_wc(&ctx0, inbox_bytes)?;
            let inbox1 = HostMappedBuffer::alloc_zeroed_wc(&ctx0, inbox_bytes)?;
            let flags0 = HostMappedBuffer::alloc_zeroed(&ctx0, flag_bytes)?;
            let flags1 = HostMappedBuffer::alloc_zeroed(&ctx0, flag_bytes)?;
            let st0 = DeviceBuffer::alloc(&ctx0, 512)?;
            st0.zero()?;
            let st1 = DeviceBuffer::alloc(&ctx1, 512)?;
            st1.zero()?;
            let cts = [ctx0, ctx1];
            let sts = [&st0, &st1];
            let boxes = [&inbox0, &inbox1];
            let flg = [&flags0, &flags1];
            for r in 0..2 {
                let peer = 1 - r;
                let my = &cts[r];
                let ctx_r = Context::primary(&devices[r])?;
                xchg_builds[r] = Some(XchgBuild {
                    state: sts[r].ptr(),
                    peer_inbox: boxes[peer].device_ptr_for(my)?,
                    local_inbox: boxes[r].device_ptr_for(my)?,
                    remote_flag: flg[peer].device_ptr_for(my)?,
                    local_flag: flg[r].device_ptr_for(my)?,
                    pack: 0,
                    peer_inbox_host: boxes[peer].host_ptr() as u64,
                    slot_stride: (BATCH * 3072) as i32,
                });
                let _ = ctx_r;
            }
            keep = Some(XchgKeep {
                _state: vec![st0, st1],
                _inbox: vec![inbox0, inbox1],
                _flags: vec![flags0, flags1],
            });
        }
        let mut ranks = Vec::with_capacity(tp);
        let mut embed: Option<Embeddings> = None;
        for (r, dev) in devices.iter().enumerate() {
            let shard = if tp == 2 { Some(r) } else { None };
            let xchg = xchg_builds[r].clone();
            let (rank, emb) = build_rank(*dev, weights_path, ctx_len, draft_path, shard, xchg)?;
            ranks.push(rank);
            if embed.is_none() {
                embed = Some(emb);
            }
        }
        let embed = embed.context("no Neutrino-2 rank built")?;
        Ok(Self {
            tp,
            ranks,
            embed,
            ctx_len,
            pos: 0,
            processed: Vec::new(),
            base: None,
            checkpoints: Vec::new(),
            history_zero: vec![0u8; HIST * 4],
            next_base: None,
            last_prefix: PrefixReport::default(),
            _xchg: keep,
            cluster: None,
        })
    }
    /// Test/diagnostic helper: read a float buffer (first `n` floats of row 0) from `rank`.
    pub fn has_draft(&self) -> bool {
        self.ranks[0]
            .draft
            .as_ref()
            .is_some_and(|d| d.propose.is_some())
    }
    pub fn num_slots(&self) -> usize {
        1
    }
    pub fn slot_ctx_cap(&self) -> usize {
        self.ctx_len
    }
    pub fn trained_ctx_len(&self) -> usize {
        131_072
    }
    pub fn kv_fp8(&self) -> bool {
        false
    }
    pub fn tp_size(&self) -> usize {
        self.tp
    }
    pub fn backend_summary(&self) -> String {
        let mode = if self.has_draft() { "EAGLE3" } else { "plain" };
        if let Some(cl) = &self.cluster {
            format!(
                "cuda neutrino-2 (TP=2 RDMA {} rails, {} + {}, {mode}, Powered by Neutrino, Fermion Research)",
                cl.comm.n_rails, cl.local_dev_name, cl.peer_dev_name
            )
        } else {
            format!(
                "cuda neutrino-2 (TP={}, {mode}, Powered by Neutrino, Fermion Research)",
                self.tp
            )
        }
    }
    pub fn last_prefix_hit(&self) -> usize {
        self.last_prefix.restored_tokens
    }
    pub fn last_prefix_report(&self, _prompt_tokens: usize) -> PrefixReport {
        self.last_prefix.clone()
    }
    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.next_base = hints.base_end;
    }
    pub fn prime_prefix(&mut self, _prefix: &[u32]) -> Result<usize> {
        Ok(0)
    }
    pub fn reusable_prefix_len(&self, ids: &[u32]) -> usize {
        self.reusable_prefix(ids)
    }
    fn reset_local(&mut self) -> Result<()> {
        self.processed.clear();
        self.pos = 0;
        self.base = None;
        self.checkpoints.clear();
        for r in 0..self.ranks.len() {
            let rk = &self.ranks[r];
            rk.ctx.bind()?;
            self.buf(r, "history")?.zero_async(&rk.stream)?;
        }
        self.sync_all()
    }
    pub fn reset(&mut self) -> Result<()> {
        if let Some(cl) = &self.cluster {
            Self::cluster_send_inner(&cl.master, &cl.comm, &NeuRpcReq::Reset)?;
            let r0 = self.reset_local();
            let cl = self.cluster.as_ref().unwrap();
            return Self::cluster_finish_inner(&cl.master, &cl.comm, r0);
        }
        self.reset_local()
    }
    fn before_write(&mut self, end: usize) {
        if end > 1024 + BATCH {
            self.base = None;
            self.checkpoints.retain(|c| c.end + BATCH >= end);
        }
    }
    fn checkpoint(&self, end: usize) -> Option<&Checkpoint> {
        self.checkpoints
            .iter()
            .chain(self.base.iter())
            .filter(|c| c.end <= end)
            .max_by_key(|c| c.end)
    }
    pub fn reusable_prefix(&self, ids: &[u32]) -> usize {
        let lcp = self
            .processed
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count();
        let common = lcp.min(ids.len().saturating_sub(1));
        if self.pos != self.processed.len() {
            return 0;
        }
        if common == self.pos {
            return self.pos;
        }
        self.checkpoint(common).map_or(0, |c| c.end)
    }
    fn read_histories(&self) -> Result<Vec<Vec<u8>>> {
        self.sync_all()?;
        let mut out = Vec::with_capacity(self.ranks.len());
        for r in 0..self.ranks.len() {
            let mut h = vec![0u8; self.history_zero.len()];
            self.buf(r, "history")?.read(0, &mut h)?;
            out.push(h);
        }
        Ok(out)
    }
    fn save_chunk(&mut self, end: usize, slot: usize) -> Result<()> {
        self.sync_all()?;
        let mut histories = if self.checkpoints.len() == PROMPT_CHECKPOINTS {
            self.checkpoints.remove(0).histories
        } else {
            vec![vec![0u8; self.history_zero.len()]; self.ranks.len()]
        };
        for r in 0..self.ranks.len() {
            self.buf(r, "history")?.read(slot * self.history_zero.len(), &mut histories[r])?;
        }
        self.checkpoints.push(Checkpoint { end, histories });
        Ok(())
    }
    fn write_embeds_replicated(&mut self, ids: &[u32]) -> Result<()> {
        let n = ids.len();
        let mut embs: Vec<Vec<f32>> = Vec::with_capacity(n);
        for &id in ids {
            embs.push(self.embed.get(id)?.to_vec());
        }
        self.sync_all()?;
        for r in 0..self.ranks.len() {
            {
                let rk = &mut self.ranks[r];
                rk.ctx.bind()?;
                let stage = rk.embed_stage.as_mut_slice();
                for (row, emb) in embs.iter().enumerate() {
                    let b = as_bytes(emb.as_slice());
                    stage[row * D * 4..(row + 1) * D * 4].copy_from_slice(&b[..D * 4]);
                }
            }
            let stage_ptr = self.ranks[r].embed_stage.as_ptr();
            let stream = &self.ranks[r].stream;
            for row in 0..n {
                unsafe {
                    self.buf(r, "cur")?.write_from_ptr_async(
                        row * NEU_STRIDE * 4,
                        stage_ptr.add(row * D * 4),
                        D * 4,
                        stream,
                    )?;
                }
            }
        }
        Ok(())
    }
    fn prompt_with_plan(
        &mut self,
        ids: &[u32],
        cached: usize,
        base_end: Option<usize>,
    ) -> Result<()> {
        if cached == 0 {
            self.reset_local()?;
        } else if cached < self.pos {
            let saved = self.checkpoint(cached).context("missing prompt history")?;
            let hist = saved.histories.clone();
            self.sync_all()?;
            for r in 0..self.ranks.len() {
                self.buf(r, "history")?.write(0, &hist[r])?;
            }
            self.checkpoints.retain(|c| c.end <= cached);
            if self.base.as_ref().is_some_and(|c| c.end > cached) {
                self.base = None;
            }
            self.pos = cached;
        }
        self.processed.clear();
        if let Some(n) = base_end {
            let part = ids[cached..n].to_vec();
            self.prefill(&part, false)?;
            let histories = self.read_histories()?;
            self.base = Some(Checkpoint { end: n, histories });
        }
        let tail = ids[self.pos..ids.len() - 1].to_vec();
        self.prefill(&tail, true)?;
        self.processed.extend_from_slice(&ids[..ids.len() - 1]);
        let last = *ids.last().unwrap();
        self.forward_local(last)
    }
    fn prompt(&mut self, ids: &[u32]) -> Result<()> {
        ensure!(
            !ids.is_empty() && ids.len() <= self.ctx_len,
            "invalid Neutrino-2 prompt length {}",
            ids.len()
        );
        for &id in ids {
            ensure!((id as usize) < VOCAB, "invalid Neutrino-2 token {id}");
        }
        cancel::check()?;
        let lcp = self
            .processed
            .iter()
            .zip(ids)
            .take_while(|(a, b)| a == b)
            .count();
        let cached = if self.pos != self.processed.len() {
            0
        } else if lcp.min(ids.len().saturating_sub(1)) == self.pos {
            self.pos
        } else {
            self.checkpoint(lcp.min(ids.len().saturating_sub(1))).map_or(0, |c| c.end)
        };
        self.last_prefix = PrefixReport {
            prompt_tokens: ids.len(),
            restored_tokens: cached,
            best_lcp_tokens: lcp,
            reason: if cached > 0 {
                MissReason::PrefixHit
            } else if self.processed.is_empty() {
                MissReason::ColdEmpty
            } else if lcp == 0 {
                MissReason::DivergedEarly
            } else {
                MissReason::AnchorGap
            },
            ..Default::default()
        };
        let base_end = self
            .next_base
            .take()
            .filter(|&n| n > cached && n < ids.len() && n <= 1024 + BATCH);
        if let Some(cl) = &self.cluster {
            Self::cluster_send_inner(
                &cl.master,
                &cl.comm,
                &NeuRpcReq::Prompt {
                    ids: ids.to_vec(),
                    cached,
                    base_end,
                },
            )?;
            let r0 = self
                .prompt_with_plan(ids, cached, base_end)
                .and_then(|()| self.sync_all());
            let cl = self.cluster.as_ref().unwrap();
            let res = Self::cluster_finish_inner(&cl.master, &cl.comm, r0);
            if res.is_err() {
                self.processed.clear();
                self.base = None;
                self.checkpoints.clear();
            }
            return res;
        }
        self.prompt_with_plan(ids, cached, base_end)
    }
    fn prefill(&mut self, ids: &[u32], save: bool) -> Result<()> {
        if ids.is_empty() {
            return Ok(());
        }
        let end = self.pos + ids.len();
        for chunk in ids.chunks(BATCH) {
            cancel::check_single_rank(self.cluster.is_some())?;
            self.write_embeds_replicated(chunk)?;
            self.write_u32s("pos", 0, &[self.pos as u32])?;
            let n = chunk.len();
            let chunk_end = self.pos + chunk.len();
            self.before_write(chunk_end);
            let keep = save
                && chunk.len() >= CHECKPOINT_ROWS
                && (end < 1024 + BATCH || end - chunk_end < BATCH);
            let interval = if keep { CHECKPOINT_ROWS as u32 } else { 0 };
            self.launch_ops_all(n, interval, Exec::Prefill)?;
            if keep {
                for row in (CHECKPOINT_ROWS..=chunk.len()).step_by(CHECKPOINT_ROWS) {
                    let boundary = self.pos + row;
                    if end < 1024 + BATCH || end - boundary < BATCH {
                        let slot = if row == chunk.len() { 0 } else { row / CHECKPOINT_ROWS };
                        self.save_chunk(boundary, slot)?;
                    }
                }
            }
            self.pos = chunk_end;
        }
        Ok(())
    }
    fn forward_local(&mut self, id: u32) -> Result<()> {
        ensure!(self.pos < self.ctx_len, "Neutrino-2 context exhausted");
        let emb = self.embed.get(id)?.to_vec();
        self.sync_all()?;
        for r in 0..self.ranks.len() {
            {
                let rk = &mut self.ranks[r];
                rk.ctx.bind()?;
                let stage = rk.embed_stage.as_mut_slice();
                let b = as_bytes(emb.as_slice());
                stage[..D * 4].copy_from_slice(&b[..D * 4]);
            }
            let stage_ptr = self.ranks[r].embed_stage.as_ptr();
            let stream = &self.ranks[r].stream;
            unsafe {
                self.buf(r, "cur")?.write_from_ptr_async(0, stage_ptr, D * 4, stream)?;
            }
        }
        self.write_u32s("pos", 0, &[self.pos as u32])?;
        self.before_write(self.pos + 1);
        for r in 0..self.ranks.len() {
            let rk = &self.ranks[r];
            rk.ctx.bind()?;
            rk.decode_graph.launch(&rk.stream)?;
        }
        self.processed.push(id);
        self.pos += 1;
        Ok(())
    }
    fn verify_local(&mut self, choice: usize, cur_ids: &[u32]) -> Result<()> {
        let width = cur_ids.len();
        self.write_embeds_replicated(cur_ids)?;
        self.write_u32s("pos", 0, &[self.pos as u32])?;
        self.before_write(self.pos + width);
        for r in 0..self.ranks.len() {
            let rk = &self.ranks[r];
            rk.ctx.bind()?;
            rk.draft.as_ref().unwrap().verify[choice].launch(&rk.stream)?;
        }
        Ok(())
    }
    fn restore_local(&mut self, used: usize) -> Result<()> {
        self.write_u32s("step", 0, &[used as u32, 0])?;
        for r in 0..self.ranks.len() {
            let rk = &self.ranks[r];
            rk.ctx.bind()?;
            rk.draft.as_ref().unwrap().restore.launch(&rk.stream)?;
        }
        Ok(())
    }
    fn forward_in_decode_loop(&mut self, id: u32) -> Result<()> {
        ensure!(self.pos < self.ctx_len, "Neutrino-2 context exhausted");
        ensure!((id as usize) < VOCAB, "invalid Neutrino-2 token {id}");
        if let Some(cl) = self.cluster.as_mut() {
            if cl.comm.is_rdma_aborted() {
                return Err(Self::cluster_rdma_lost(&cl.comm));
            }
            cl.comm.wake_rdma();
            let seq = cl.next_mb_seq();
            let msg = encode_neu_mb(&NeuMailboxMsg::Forward {
                tok: id,
                pos: self.pos as u32,
            });
            cl.mailbox
                .send_bytes(seq, &msg)
                .map_err(|e| Self::cluster_mailbox_send_err(cl, e))?;
        }
        self.forward_local(id)
    }
    fn scores(&self) -> Result<Vec<f32>> {
        let mut out = vec![0f32; VOCAB];
        self.sync_read("result", 0, &mut out)?;
        Ok(out)
    }
    pub fn step_logits(&mut self, id: u32) -> Result<Vec<f32>> {
        ensure!(self.pos < self.ctx_len, "Neutrino-2 context exhausted");
        ensure!((id as usize) < VOCAB, "invalid Neutrino-2 token {id}");
        if let Some(cl) = &self.cluster {
            Self::cluster_send_inner(
                &cl.master,
                &cl.comm,
                &NeuRpcReq::Step { id, pos: self.pos },
            )?;
            let r0 = self.forward_local(id).and_then(|()| self.scores());
            let cl = self.cluster.as_ref().unwrap();
            return Self::cluster_finish_inner(&cl.master, &cl.comm, r0);
        }
        self.forward_local(id)?;
        self.scores()
    }
    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        self.prompt(ids)?;
        Ok((self.scores()?, self.last_prefix.restored_tokens))
    }
    pub fn generate_stream(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate(ids, max_new, sample, sink)
    }
    pub fn chat_stream_with_prediction(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        _prediction: Option<&[u32]>,
        _shadow_views: &[Vec<u32>],
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate(ids, max_new, sample, sink)
    }
    pub fn generate(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let t0 = Instant::now();
        self.prompt(ids)?;
        let mut stats = CudaSpecStats {
            cached_tokens: self.last_prefix.restored_tokens,
            prefill_secs: t0.elapsed().as_secs_f64(),
            ..Default::default()
        };
        if max_new == 0 {
            return Ok(stats);
        }
        let enter_loop = self.cluster.is_some() && max_new > 1;
        if enter_loop {
            let cl = self.cluster.as_ref().unwrap();
            let start_seq = cl.mb_seq + 1;
            Self::cluster_send_inner(
                &cl.master,
                &cl.comm,
                &NeuRpcReq::DecodeLoop { start_seq },
            )?;
        }
        let sampling = sample.filter(|(c, _)| !c.is_greedy());
        let use_spec = self.has_draft() && sampling.is_none();
        let loop_res = if use_spec {
            self.speculate(max_new, sink, &mut stats)
        } else {
            let mut rng = sample.map_or(1u64, |(_, seed)| seed);
            let mut pp = model::sample::PresencePenalty::new(
                sampling.map_or(0.0, |(c, _)| c.presence_penalty),
                VOCAB,
            );
            let mut winners = vec![[0u32; 2]; WINNERS];
            let mut r = Ok(());
            for n in 0..max_new {
                let tok = match sampling {
                    Some((cfg, _)) => match self.scores() {
                        Ok(mut logits) => {
                            crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp)
                        }
                        Err(e) => {
                            r = Err(e);
                            break;
                        }
                    },
                    None => match self.sync_read("candidates", 0, &mut winners) {
                        Ok(()) => best_winners(&winners),
                        Err(e) => {
                            r = Err(e);
                            break;
                        }
                    },
                };
                pp.record(tok);
                let go_on = sink(tok);
                if !go_on || self.pos == self.ctx_len || n + 1 == max_new {
                    break;
                }
                if let Err(e) = self.forward_in_decode_loop(tok) {
                    r = Err(e);
                    break;
                }
            }
            r
        };
        if enter_loop {
            let cl = self.cluster.as_mut().unwrap();
            if cl.comm.is_rdma_aborted() || cl.mailbox.is_aborted() {
                cl.mailbox.abort();
                cl.comm.abort_rdma();
                let err = match loop_res {
                    Err(e) if crate::cluster::is_cluster_peer_lost(&e) => e,
                    _ => Self::cluster_rdma_lost(&cl.comm),
                };
                self.processed.clear();
                self.base = None;
                self.checkpoints.clear();
                return Err(err);
            }
            let seq = cl.next_mb_seq();
            let done_msg = encode_neu_mb(&NeuMailboxMsg::Done {
                final_pos: self.pos as u32,
            });
            if let Err(e) = cl.mailbox.send_bytes(seq, &done_msg) {
                let err = Self::cluster_mailbox_send_err(cl, e);
                self.processed.clear();
                self.base = None;
                self.checkpoints.clear();
                return Err(err);
            }
            let ack = Self::cluster_recv_inner(&cl.master, &cl.comm);
            let aborted = cl.comm.is_rdma_aborted() || cl.mailbox.is_aborted();
            if aborted {
                self.processed.clear();
                self.base = None;
                self.checkpoints.clear();
                return Err(Self::cluster_rdma_lost(&self.cluster.as_ref().unwrap().comm));
            }
            if loop_res.is_err() {
                self.processed.clear();
                self.base = None;
                self.checkpoints.clear();
            }
            loop_res?;
            ack?;
            return Ok(stats);
        }
        if loop_res.is_err() {
            self.processed.clear();
            self.base = None;
            self.checkpoints.clear();
        }
        loop_res?;
        Ok(stats)
    }
    fn propose(&mut self, anchor: u32, step: usize) -> Result<(u32, f32)> {
        let emb = self.embed.get(anchor)?.to_vec();
        self.sync_all()?;
        for r in 0..self.ranks.len() {
            {
                let rk = &mut self.ranks[r];
                rk.ctx.bind()?;
                let stage = rk.embed_stage.as_mut_slice();
                let b = as_bytes(emb.as_slice());
                stage[..D * 4].copy_from_slice(&b[..D * 4]);
            }
            let stage_ptr = self.ranks[r].embed_stage.as_ptr();
            let stream = &self.ranks[r].stream;
            unsafe {
                self.buf(r, "demb")?.write_from_ptr_async(0, stage_ptr, D * 4, stream)?;
            }
        }
        self.write_u32s("step", 0, &[self.pos as u32, step as u32])?;
        for r in 0..self.ranks.len() {
            let rk = &self.ranks[r];
            if let Some(propose) = rk.draft.as_ref().and_then(|d| d.propose.as_ref()) {
                rk.ctx.bind()?;
                propose.launch(&rk.stream)?;
            }
        }
        let mut values = vec![[0u32; 2]; PICKS];
        self.sync_read("picks", 0, &mut values)?;
        let mut top = f32::NEG_INFINITY;
        let mut second = top;
        let mut id = 0u32;
        for [bits, tok] in values {
            let v = f32::from_bits(bits);
            if v > top {
                second = top;
                top = v;
                id = tok;
            } else if v > second {
                second = v;
            }
        }
        let margin = 30.0 * ((top / 30.0).tanh() - (second / 30.0).tanh());
        Ok((id, margin))
    }
    fn speculate(
        &mut self,
        limit: usize,
        sink: &mut dyn FnMut(u32) -> bool,
        stats: &mut CudaSpecStats,
    ) -> Result<()> {
        if limit == 0 {
            return Ok(());
        }
        let mut scores = vec![[0u32; 2]; WINNERS * WIDTH];
        self.sync_read("candidates", 0, &mut scores[..WINNERS])?;
        let mut anchor = best_winners(&scores[..WINNERS]);
        let mut generated = 1usize;
        stats.drafted = 1;
        stats.accepted = 0;
        if !sink(anchor) {
            return Ok(());
        }
        let mut streak = 0usize;
        let mut avg = 0.5f32;
        while generated < limit && self.pos < self.ctx_len {
            if self.pos + WIDTHS[0] > self.ctx_len || generated + 2 >= limit {
                self.forward_in_decode_loop(anchor)?;
                self.sync_read("candidates", 0, &mut scores[..WINNERS])?;
                anchor = best_winners(&scores[..WINNERS]);
                generated += 1;
                stats.drafted += 1;
                if !sink(anchor) {
                    break;
                }
                continue;
            }
            let mut ids = [anchor; WIDTH];
            let remaining = (limit - generated).min(self.ctx_len - self.pos);
            let mut choice = 0usize;
            let mut margin = f32::INFINITY;
            for j in 1..WIDTH {
                if j == WIDTHS[choice] {
                    if self.ctx_len - self.pos < WIDTHS[choice + 1]
                        || remaining <= WIDTHS[choice]
                        || (choice == 0 && margin < 0.65 && avg < 0.7)
                        || (choice == 1 && (streak == 0 || (margin < 2.0 && streak < 2)))
                    {
                        break;
                    }
                    choice += 1;
                }
                let (id, gap) = self.propose(ids[j - 1], j - 1)?;
                ids[j] = id;
                margin = margin.min(gap);
            }
            let width = WIDTHS[choice];
            let cur_ids = ids[..width].to_vec();
            let t1 = Instant::now();
            if let Some(cl) = self.cluster.as_mut() {
                if cl.comm.is_rdma_aborted() {
                    return Err(Self::cluster_rdma_lost(&cl.comm));
                }
                cl.comm.wake_rdma();
                let seq = cl.next_mb_seq();
                let msg = encode_neu_mb(&NeuMailboxMsg::Verify {
                    choice: choice as u32,
                    width: width as u32,
                    pos: self.pos as u32,
                    ids,
                });
                cl.mailbox
                    .send_bytes(seq, &msg)
                    .map_err(|e| Self::cluster_mailbox_send_err(cl, e))?;
            }
            self.verify_local(choice, &cur_ids)?;
            self.sync_read("candidates", 0, &mut scores[..WINNERS * width])?;
            stats.verify_secs += t1.elapsed().as_secs_f64();
            stats.rounds += 1;
            stats.drafted += width - 1;
            let mut used = 0usize;
            let mut stop = false;
            for (j, row) in scores[..width * WINNERS].chunks_exact(WINNERS).enumerate() {
                anchor = best_winners(row);
                used += 1;
                generated += 1;
                stop = !sink(anchor) || generated == limit;
                if stop || j + 1 == width || anchor != ids[j + 1] {
                    break;
                }
            }
            stats.accepted += used.saturating_sub(1);
            avg = 0.75 * avg + 0.25 * (used - 1) as f32 / (width - 1) as f32;
            if used == width && width >= 5 {
                streak += 1;
            } else {
                streak = 0;
            }
            if used != width {
                if let Some(cl) = self.cluster.as_mut() {
                    if cl.comm.is_rdma_aborted() {
                        return Err(Self::cluster_rdma_lost(&cl.comm));
                    }
                    let seq = cl.next_mb_seq();
                    let msg = encode_neu_mb(&NeuMailboxMsg::Restore { used: used as u32 });
                    cl.mailbox
                        .send_bytes(seq, &msg)
                        .map_err(|e| Self::cluster_mailbox_send_err(cl, e))?;
                }
                self.restore_local(used)?;
            }
            self.pos += used;
            self.processed.extend_from_slice(&ids[..used]);
            if stop {
                break;
            }
        }
        Ok(())
    }
}

impl Drop for NeutrinoCuda {
    fn drop(&mut self) {
        self.shutdown_cluster();
    }
}

/// Rank 1 worker event loop for [`ClusterEngineKind::Neutrino`] (Neutrino-2 over RDMA `TP=2`).
pub(crate) fn run_neutrino_worker(
    hs: ClusterHandshake,
    mut conn: ClusterConn,
    device: usize,
) -> Result<()> {
    let opts: NeuClusterOpts =
        serde_json::from_str(&hs.opts_json).context("parse Neutrino-2 cluster opts")?;
    ensure!(
        (1..=131_072).contains(&hs.ctx_len),
        "invalid Neutrino-2 worker ctx_len {}",
        hs.ctx_len
    );
    let peer_ip = conn.peer_addr().ok().and_then(|sa| match sa.ip() {
        std::net::IpAddr::V4(v4) => Some(v4),
        std::net::IpAddr::V6(_) => None,
    });

    crate::runtime::init()?;
    let dev = Device::get(device)?;
    let local_dev_name = dev.name()?;
    let ctx = Context::primary(&dev)?;

    let (comm, xchg, mailbox) = NeutrinoRdmaComm::open_rdma(&ctx, 1, peer_ip, |local_hs| {
        let (cmd, _): (ClusterCmd, Vec<u8>) = conn.recv_frame()?;
        match cmd {
            ClusterCmd::RdmaExchange(peer_hs) => {
                conn.send_frame(&ClusterAck::RdmaExchange(local_hs), &[])?;
                Ok(peer_hs)
            }
            other => bail!("Neutrino-2 worker expected RdmaExchange, got {other:?}"),
        }
    })?;

    let weights_path = Path::new(&hs.model_path);
    let draft_path = hs.draft_path.as_deref().map(Path::new);
    if opts.has_draft != draft_path.is_some() {
        let msg = format!(
            "Neutrino-2 worker draft mismatch (opts.has_draft={}, draft_path={:?})",
            opts.has_draft, draft_path
        );
        let _ = conn.send_frame(&ClusterAck::Err { message: msg.clone() }, &[]);
        mailbox.abort();
        comm.abort_rdma();
        bail!("{msg}");
    }

    let (rank1, embed) = match build_rank(dev, weights_path, hs.ctx_len, draft_path, Some(1), Some(xchg)) {
        Ok(pair) => {
            let payload_json = serde_json::to_string(&NeuInitReady {
                dev_name: local_dev_name,
            })?;
            conn.send_frame(&ClusterAck::Ok { payload_json }, &[])?;
            pair
        }
        Err(e) => {
            let _ = conn.send_frame(&ClusterAck::Err { message: format!("{e:#}") }, &[]);
            mailbox.abort();
            comm.abort_rdma();
            return Err(e);
        }
    };

    let watch_stream = conn.try_clone_stream()?;
    let comm_w = Arc::clone(&comm);
    let mb_w = Arc::clone(&mailbox);
    let mut peer_watch = ClusterPeerWatch::start_with_abort(
        watch_stream,
        move || {
            mb_w.abort();
            comm_w.abort_rdma();
        },
        "neutrino-r1",
    )?;

    let mut worker = NeutrinoCuda {
        tp: 2,
        ranks: vec![rank1],
        embed,
        ctx_len: hs.ctx_len,
        pos: 0,
        processed: Vec::new(),
        base: None,
        checkpoints: Vec::new(),
        history_zero: vec![0u8; HIST * 4],
        next_base: None,
        last_prefix: PrefixReport::default(),
        _xchg: None,
        cluster: None,
    };

    let loop_res: Result<()> = loop {
        let (cmd, _): (ClusterCmd, Vec<u8>) = match conn.recv_frame() {
            Ok(v) => v,
            Err(e) => {
                if crate::cluster::is_cluster_peer_lost(&e) || comm.is_rdma_aborted() {
                    break Ok(());
                }
                break Err(e);
            }
        };
        match cmd {
            ClusterCmd::Ping => {
                conn.send_frame(&ClusterAck::Pong, &[])?;
            }
            ClusterCmd::Shutdown => {
                peer_watch.stop_and_join();
                let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                break Ok(());
            }
            ClusterCmd::Rpc { op, payload_json } if op == "neutrino" => {
                comm.wake_rdma();
                let req: NeuRpcReq = match serde_json::from_str(&payload_json) {
                    Ok(r) => r,
                    Err(e) => {
                        let _ = conn.send_frame(
                            &ClusterAck::Err { message: format!("bad Neutrino RPC: {e:#}") },
                            &[],
                        );
                        continue;
                    }
                };
                let uses_rdma = !matches!(req, NeuRpcReq::Reset);
                let res: Result<()> = match req {
                    NeuRpcReq::Reset => worker.reset_local(),
                    NeuRpcReq::Prompt { ids, cached, base_end } => {
                        let r = worker
                            .prompt_with_plan(&ids, cached, base_end)
                            .and_then(|()| worker.sync_all());
                        if r.is_err() {
                            worker.processed.clear();
                            worker.base = None;
                            worker.checkpoints.clear();
                        }
                        r
                    }
                    NeuRpcReq::Step { id, pos } => (|| {
                        ensure!(
                            worker.pos == pos,
                            "Neutrino-2 rank 1 pos mismatch (local={} peer={pos})",
                            worker.pos
                        );
                        worker.forward_local(id)?;
                        worker.sync_all()
                    })(),
                    NeuRpcReq::DecodeLoop { start_seq } => (|| {
                        let mut seq = start_seq;
                        loop {
                            let Some(bytes) = mailbox.recv_bytes(seq) else {
                                bail!("Neutrino-2 rank 1 mailbox aborted at seq {seq}");
                            };
                            seq += 1;
                            match decode_neu_mb(&bytes)? {
                                NeuMailboxMsg::Forward { tok, pos } => {
                                    worker.pos = pos as usize;
                                    worker.forward_local(tok)?;
                                }
                                NeuMailboxMsg::Verify { choice, width, pos, ids } => {
                                    ensure!(
                                        (choice as usize) < WIDTHS.len()
                                            && width as usize == WIDTHS[choice as usize],
                                        "invalid Neutrino-2 verify choice={choice} width={width}"
                                    );
                                    worker.pos = pos as usize;
                                    worker.verify_local(choice as usize, &ids[..width as usize])?;
                                }
                                NeuMailboxMsg::Restore { used } => {
                                    worker.restore_local(used as usize)?;
                                }
                                NeuMailboxMsg::Done { final_pos } => {
                                    worker.pos = final_pos as usize;
                                    worker.sync_all()?;
                                    break;
                                }
                            }
                        }
                        Ok(())
                    })(),
                };
                if comm.is_rdma_aborted() || mailbox.is_aborted() {
                    break Ok(());
                }
                match res {
                    Ok(()) => {
                        let payload_json = serde_json::to_string(&NeuRpcResp::Ok)?;
                        conn.send_frame(&ClusterAck::Ok { payload_json }, &[])?;
                    }
                    Err(e) => {
                        if uses_rdma {
                            mailbox.abort();
                            comm.abort_rdma();
                        }
                        let _ = conn.send_frame(
                            &ClusterAck::Err { message: format!("{e:#}") },
                            &[],
                        );
                        if uses_rdma {
                            break Err(e);
                        }
                    }
                }
            }
            other => {
                let _ = conn.send_frame(
                    &ClusterAck::Err {
                        message: format!("unexpected Neutrino-2 worker cmd: {other:?}"),
                    },
                    &[],
                );
            }
        }
    };

    peer_watch.stop_and_join();
    mailbox.abort();
    comm.abort_rdma();
    loop_res
}

#[cfg(test)]
mod cluster_tests {
    use super::*;

    #[test]
    fn mailbox_codec_round_trips_all_variants_and_rejects_bad_frames() -> Result<()> {
        let f = encode_neu_mb(&NeuMailboxMsg::Forward { tok: 42, pos: 123 });
        assert_eq!(f.len(), 12);
        match decode_neu_mb(&f)? {
            NeuMailboxMsg::Forward { tok, pos } => {
                assert_eq!(tok, 42);
                assert_eq!(pos, 123);
            }
            _ => bail!("expected Forward"),
        }

        let mut ids = [0u32; WIDTH];
        for (i, v) in ids.iter_mut().enumerate() {
            *v = 100 + i as u32;
        }
        let v = encode_neu_mb(&NeuMailboxMsg::Verify {
            choice: 2,
            width: WIDTH as u32,
            pos: 77,
            ids,
        });
        assert_eq!(v.len(), (4 + WIDTH) * 4);
        match decode_neu_mb(&v)? {
            NeuMailboxMsg::Verify { choice, width, pos, ids: got } => {
                assert_eq!(choice, 2);
                assert_eq!(width, WIDTH as u32);
                assert_eq!(pos, 77);
                assert_eq!(got, ids);
            }
            _ => bail!("expected Verify"),
        }

        let r = encode_neu_mb(&NeuMailboxMsg::Restore { used: 3 });
        match decode_neu_mb(&r)? {
            NeuMailboxMsg::Restore { used } => assert_eq!(used, 3),
            _ => bail!("expected Restore"),
        }

        let d = encode_neu_mb(&NeuMailboxMsg::Done { final_pos: 999 });
        match decode_neu_mb(&d)? {
            NeuMailboxMsg::Done { final_pos } => assert_eq!(final_pos, 999),
            _ => bail!("expected Done"),
        }

        assert!(decode_neu_mb(&[]).is_err());
        assert!(decode_neu_mb(&[1, 0, 0, 0]).is_err());
        assert!(decode_neu_mb(&[99, 0, 0, 0, 0, 0, 0, 0]).is_err());
        Ok(())
    }
}
