//! Native zero-`cuBLAS` / zero-`NCCL` Muse Glimmer 1.5 (`muse-glimmer`, 30B dense Q4_K) CUDA engine.
//!
//! Supports `TP = 1 | 2 | 4` across RTX 3090 (`sm_86`) and Blackwell (`sm_120a`) via zero-NCCL
//! host-mapped posted-write AllReduce rings and vocab-parallel argmax, plus optional `DFlash 2`
//! block speculative decoding (5-layer drafter reusing [`crate::dflash::DFlashCuda`]).
//!
//! Architecture (52 dense layers, `H = 6656`, `FF = 19968`, `32Q / 2KV x 128`, GQA-16):
//! - unweighted RMSNorm on token embeddings, per-head Q/K RMSNorm (`eps = 1e-5`)
//! - hybrid SWA-2048 (39 local layers, normal interleaved RoPE) + Global NoPE (13 layers)
//! - gated attention (`attn_out * sigmoid(attn_gate @ attn_inp)`), post-norm before residual add
//! - SwiGLU FFN, final `output_norm -> output.weight * logit_scale -> softcap * tanh(x / softcap)`

use crate::cluster::{
    ClusterAck, ClusterCmd, ClusterConn, ClusterEngineKind, ClusterHandshake, ClusterMaster,
    ClusterPeerLost, PeerSpec, DEFAULT_SHUTDOWN_TIMEOUT,
};
use crate::dflash::DFlashCuda;
use crate::engine::{resolve_cluster_path, ClusterPeerWatch};
use crate::host::{clamp_gpu_sample_top_k_f32, inkling_sample_seed};
use crate::params::{
    GlimmerEmbArgs, GlimmerGemmArgs, GlimmerGemmGroup, GlimmerHeadArgs, GlimmerPostArgs,
    GlimmerQ4kAttnArgs, GlimmerSwigluArgs, GlimmerTpArgs, Ink2VocabRedArgs, Q4ArgmaxArgs,
    QscLinearArgs, QscSplitKReduceArgs, Tp2StepArgs,
};
use crate::qsc_cuda::{pdl_cfg, QscLinear};
use crate::rdma::{discover_roce_rails, IbvLib, RdmaHostBuffer, RdmaMr, RdmaRail};
use crate::rdma_proxy::{
    rdma_dual_rail_threshold, RdmaMailbox, RdmaProxy, RdmaRailExchange, RdmaRingHandshake,
    RdmaRingLayout, RdmaSlotFlags, RdmaSlotRegion, RDMA_MAILBOX_BUF_BYTES, RDMA_MAX_RAILS,
    RDMA_MAX_REGIONS, RDMA_MAX_SLOTS,
};
use crate::runner::{sample_host_logits, try_capture_graph, CudaSampleCfg, CudaSpecStats};
use crate::runtime::{
    Context, Device, DeviceBuffer, Event, GraphExec, HostMappedBuffer, Kernels, LaunchConfig, Sm, Stream,
};
use anyhow::{bail, ensure, Context as _, Result};
use gguf::Gguf;
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::collections::HashMap;
use std::sync::Arc;

/// Keep the existing general CUDA engine for other GGUF formats and
/// Blackwell TP=1. The RTX 3090 tree path requires Q4_K and FP16 KV.
pub fn prefer_q4k(g: &Gguf, tp: usize, devices: Option<&str>) -> Result<bool> {
    // A mixed K-quant checkpoint may also have a Q4_K first projection.
    let mut matrices = g.tensors.iter().filter(|t| t.dims.len() == 2);
    let q4k = matrices.clone().any(|t| t.name == "blk.0.attn_q.weight")
        && matrices.all(|t| matches!(t.ty, Some(gguf::GgufType::Q4K)));
    let q8 = std::env::var("LUNATIC_GLIMMER_KV_Q8")
        .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
    if tp != 1 {
        let has_nvfp4 = g.tensors.iter().any(|t| matches!(t.ty, Some(gguf::GgufType::Nvfp4 | gguf::GgufType::Mxfp4)));
        if has_nvfp4 {
            ensure!(tp == 2, "Glimmer NVFP4 multi-GPU supports TP=2 (got TP={tp})");
            return Ok(false);
        }
        ensure!(matches!(tp, 2 | 4) && !q8, "Glimmer TP=2/4 requires FP16 KV (unset LUNATIC_GLIMMER_KV_Q8)");
        return Ok(true);
    }
    Ok(q4k && !q8 && matches!(crate::tp::resolve_tp_devices(1, devices)?[0].sm()?.cc_num(), 86 | 89))
}

pub const GLIMMER_MAX_SMALL_M: usize = 16;

pub const GLIMMER_TP_RING_SLOTS: usize = 4;
// The last slot of the preceding collective can still be read by a slower
// peer when the next collective starts. Never queue a full ring of writes.
const MAX_DMA_WAVES: usize = GLIMMER_TP_RING_SLOTS - 1;
const PIPELINE_MIN_ROWS: usize = 256;

// ============================ Configuration & sharding ============================

#[derive(Debug, Clone)]
pub struct GlimmerCudaConfig {
    pub n_layer: u32,
    pub n_embd: u32,
    pub n_ff: u32,
    pub n_head: u32,
    pub n_kv: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
    pub post_norm_eps: f32,
    pub rope_base: f32,
    pub n_swa: u32,
    pub is_swa: Vec<bool>,
    pub use_rope: Vec<bool>,
    pub logit_scale: f32,
    pub final_logit_softcapping: f32,
    pub vocab_size: u32,
    pub max_ctx: u32,
}

impl GlimmerCudaConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let m = &g.meta;
        let arch = m.get_str("general.architecture").unwrap_or("");
        if arch != "muse-glimmer" {
            bail!("GlimmerCudaConfig: expected architecture 'muse-glimmer', got '{arch}'");
        }
        let n_layer = m.get_u32("muse-glimmer.block_count").context("muse-glimmer.block_count")?;
        let n_embd = m.get_u32("muse-glimmer.embedding_length").context("muse-glimmer.embedding_length")?;
        let n_ff = m.get_u32("muse-glimmer.feed_forward_length").context("muse-glimmer.feed_forward_length")?;
        let n_head = m.get_u32("muse-glimmer.attention.head_count").context("muse-glimmer.attention.head_count")?;
        let n_kv = m.get_u32("muse-glimmer.attention.head_count_kv").context("muse-glimmer.attention.head_count_kv")?;
        let head_dim = m.get_u32("muse-glimmer.attention.key_length").unwrap_or(128);
        let rms_eps = m.get_f32("muse-glimmer.attention.layer_norm_rms_epsilon").unwrap_or(1e-5);
        let post_norm_eps = 1e-8f32;
        let rope_base = m
            .get_f32("muse-glimmer.rope.freq_base_swa")
            .or_else(|| m.get_f32("muse-glimmer.rope.freq_base"))
            .unwrap_or(500_000.0);
        let n_swa = m.get_u32("muse-glimmer.attention.sliding_window").unwrap_or(2048);
        let is_swa = if let Some(arr) = m.get_bool_array("muse-glimmer.attention.sliding_window_pattern") {
            arr
        } else {
            let period = m.get_u32("muse-glimmer.attention.sliding_window_pattern").unwrap_or(4).max(1) as usize;
            (0..n_layer as usize).map(|i| (i + 1) % period != 0).collect()
        };
        ensure!(is_swa.len() as u32 == n_layer, "sliding_window_pattern len != block_count");
        let use_rope = is_swa.clone();
        let logit_scale = m.get_f32("muse-glimmer.logit_scale").unwrap_or(1.0);
        let final_logit_softcapping = m.get_f32("muse-glimmer.final_logit_softcapping").unwrap_or(0.0);
        let vocab_size = g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .context("token_embd.weight dims")? as u32;
        let max_ctx = m.get_u32("muse-glimmer.context_length").unwrap_or(1_048_576);
        ensure!(head_dim == 128, "Glimmer CUDA requires head_dim == 128 (got {head_dim})");
        ensure!(n_embd % 256 == 0, "Glimmer CUDA requires n_embd % 256 == 0 (got {n_embd})");
        ensure!(n_ff % 256 == 0, "Glimmer CUDA requires n_ff % 256 == 0 (got {n_ff})");
        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_kv,
            head_dim,
            rms_eps,
            post_norm_eps,
            rope_base,
            n_swa,
            is_swa,
            use_rope,
            logit_scale,
            final_logit_softcapping,
            vocab_size,
            max_ctx,
        })
    }

    pub fn n_swa_layers(&self) -> usize {
        self.is_swa.iter().filter(|&&b| b).count()
    }

    pub fn n_global_layers(&self) -> usize {
        self.n_layer as usize - self.n_swa_layers()
    }
}

#[derive(Debug, Clone, Copy)]
pub struct GlimmerShard {
    pub rank: usize,
    pub tp: usize,
    pub n_head: usize,
    pub q_head0: usize,
    pub n_kv: usize,
    pub kv_head0: usize,
    pub gqa: usize,
    pub n_ff: usize,
    pub ff_off: usize,
    pub local_vocab: usize,
    pub vocab_offset: usize,
}

impl GlimmerCudaConfig {
    pub fn shard(&self, rank: usize, tp: usize) -> Result<GlimmerShard> {
        ensure!(matches!(tp, 1 | 2 | 4), "Glimmer CUDA supports TP=1|2|4 (got {tp})");
        ensure!(self.n_head as usize % tp == 0, "n_head {} not divisible by tp {tp}", self.n_head);
        let gqa = (self.n_head / self.n_kv).max(1) as usize;
        let n_head = self.n_head as usize / tp;
        let q_head0 = rank * n_head;
        let n_kv = if self.n_kv as usize >= tp { self.n_kv as usize / tp } else { 1 };
        let kv_head0 = q_head0 / gqa;
        ensure!(
            (q_head0 % gqa) + n_head <= n_kv * gqa,
            "TP={tp} rank={rank} Q heads {q_head0}..{} cross local KV coverage {kv_head0}..{}",
            q_head0 + n_head,
            kv_head0 + n_kv
        );
        let blocks = self.n_ff as usize / 256;
        ensure!(blocks >= tp, "n_ff blocks {blocks} < tp {tp}");
        let base = blocks / tp;
        let rem = blocks % tp;
        let b0 = rank * base + rank.min(rem);
        let nb = base + usize::from(rank < rem);
        let n_ff = nb * 256;
        let ff_off = b0 * 256;
        let vocab = self.vocab_size as usize;
        let vbase = vocab / tp;
        let vrem = vocab % tp;
        let local_vocab = vbase + usize::from(rank < vrem);
        let vocab_offset = rank * vbase + rank.min(vrem);
        Ok(GlimmerShard {
            rank,
            tp,
            n_head,
            q_head0,
            n_kv,
            kv_head0,
            // Attention kernels see only local Q heads. When KV is replicated
            // (TP4), one warp covers two tokens rather than one.
            gqa: n_head / n_kv,
            n_ff,
            ff_off,
            local_vocab,
            vocab_offset,
        })
    }
}

// ============================ TP endpoints ============================

/// Projection -> FP8 pack/D2H -> peer wait/H2D/sum. CUDA stream waits
/// capture the latest event record at submission, so each edge needs only
/// one reusable event, not a separate allocation per layer or wave.
struct PrefillPipeline {
    tx: Stream,
    rx: Stream,
    projected: Event,
    sent: Event,
    prefix_ready: Event,
    tail_ready: Event,
}

impl PrefillPipeline {
    fn new(ctx: &Context) -> Result<Self> {
        Ok(Self {
            tx: Stream::new(ctx, 0)?,
            rx: Stream::new(ctx, 0)?,
            projected: Event::new_disable_timing(ctx)?,
            sent: Event::new_disable_timing(ctx)?,
            prefix_ready: Event::new_disable_timing(ctx)?,
            tail_ready: Event::new_disable_timing(ctx)?,
        })
    }
}

#[derive(Clone)]
pub struct GlimmerTpEndpoints {
    pub rank: usize,
    pub n_ranks: usize,
    pub state_ptr: u64,
    pub inbox_ptr: u64,
    pub bulk_inbox_ptr: u64,
    pub flags_ptr: u64,
    pub pkts_ptr: u64,
    pub slot_stride_elems: usize,
    pub bulk_slot_stride_elems: usize,
    pub syncs_per_step: i32,
    // Copy-Engine DMA bulk path (large payloads)
    pub dma_host_base: usize,
    pub dma_slot_bytes: usize,
    pub dma_slot_elems: usize,
    pub dma_staging_ptr: u64,
    pub dma_pack_ptr: u64,
    pub dma_min_bytes: usize,
}

impl GlimmerTpEndpoints {
    pub fn begin_step(&self, k: &Kernels, s: &Stream) -> Result<()> {
        let mut a = Tp2StepArgs { state: self.state_ptr };
        unsafe { k.launch("tp2_begin_step", &LaunchConfig::new([1, 1, 1], [1, 1, 1], s), &mut a) }
    }

    pub fn allreduce_f32(
        &self,
        k: &Kernels,
        s: &Stream,
        sync_idx: i32,
        local_in: u64,
        sum_out: u64,
        rows: usize,
        hidden: usize,
    ) -> Result<()> {
        let total = rows * hidden;
        ensure!(total <= self.slot_stride_elems, "TP allreduce payload {total} > slot {}", self.slot_stride_elems);
        let ctas = (total as u32).div_ceil(4 * 256 * 2).clamp(1, 64);
        let mut a = GlimmerTpArgs {
            state: self.state_ptr,
            local_in,
            sum_out,
            inboxes: self.inbox_ptr,
            flags: self.flags_ptr,
            pkts: self.pkts_ptr,
            out_toks: 0,
            rank: self.rank as i32,
            n_ranks: self.n_ranks as i32,
            slot_stride_elems: self.slot_stride_elems as i32,
            rows: rows as i32,
            hidden: hidden as i32,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            ..Default::default()
        };
        unsafe {
            k.launch(
                "tpn_push_sum_f32",
                &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], s),
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_dma_allreduce(
        &self,
        k: &Kernels,
        s: &Stream,
        sync_idx: i32,
        local_in_bf16: u64,
        sum_out_f32: u64,
        rows: usize,
        hidden: usize,
        pipeline: Option<&PrefillPipeline>,
    ) -> Result<bool> {
        let total = rows * hidden;
        let payload_bytes = total * 2;
        if !(payload_bytes >= self.dma_min_bytes && payload_bytes <= self.dma_slot_bytes && (total & 31) == 0) {
            return Ok(false);
        }
        let n = self.n_ranks;
        let slot = (sync_idx as usize) & (GLIMMER_TP_RING_SLOTS - 1);
        let packed_len = total + (total / 32) * 2;
        ensure!(
            packed_len <= self.dma_slot_bytes,
            "FP8 packed payload {packed_len} > slot {}",
            self.dma_slot_bytes
        );
        let own_off = (slot * n + self.rank) * self.dma_slot_bytes;
        let own_host = (self.dma_host_base + own_off) as *mut u8;
        let mut fa = GlimmerTpArgs {
            state: self.state_ptr,
            local_in: local_in_bf16,
            sum_out: self.dma_pack_ptr,
            inboxes: self.bulk_inbox_ptr,
            flags: self.flags_ptr,
            pkts: self.pkts_ptr,
            out_toks: 0,
            rank: self.rank as i32,
            n_ranks: n as i32,
            slot_stride_elems: self.bulk_slot_stride_elems as i32,
            rows: rows as i32,
            hidden: hidden as i32,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            ..Default::default()
        };
        unsafe {
            let pctas = ((total / 32) as u32).div_ceil(8 * 2).clamp(1, 2048);
            k.launch("tpn_pack_fp8", &LaunchConfig::new([pctas, 1, 1], [256, 1, 1], s), &mut fa)?;
            crate::runtime::copy_dtoh_raw_async(own_host, self.dma_pack_ptr, packed_len, s)?;
            let s = if let Some(pipe) = pipeline {
                pipe.sent.record(s)?;
                pipe.sent.wait_on(&pipe.rx)?;
                &pipe.rx
            } else {
                s
            };
            let mut ra = fa;
            ra.sum_out = sum_out_f32;
            ra.local_vocab = packed_len as i32;
            k.launch("tpn_bulk_release_wait", &LaunchConfig::new([1, 1, 1], [n as u32, 1, 1], s), &mut ra)?;
            let mut pi = 0usize;
            for src in 0..n {
                if src == self.rank {
                    continue;
                }
                let src_host = (self.dma_host_base + (slot * n + src) * self.dma_slot_bytes) as *const u8;
                let dst_dev = self.dma_staging_ptr + (pi * self.dma_slot_bytes) as u64;
                crate::runtime::copy_htod_raw_async(dst_dev, src_host, packed_len, s)?;
                pi += 1;
            }
            let mut sa = ra;
            sa.inboxes = self.dma_staging_ptr;
            sa.slot_stride_elems = self.dma_slot_bytes as i32;
            let ctas = (total as u32).div_ceil(32 * 8 * 2).clamp(1, 2048);
            k.launch("tpn_bulk_sum_fp8", &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], s), &mut sa)?;
            Ok(true)
        }
    }

    pub fn allreduce_bf16(
        &self,
        k: &Kernels,
        s: &Stream,
        sync_idx: i32,
        local_in_bf16: u64,
        sum_out_f32: u64,
        rows: usize,
        hidden: usize,
    ) -> Result<()> {
        let total = rows * hidden;
        if self.try_dma_allreduce(k, s, sync_idx, local_in_bf16, sum_out_f32, rows, hidden, None)? {
            Ok(())
        } else {
            ensure!(
                total <= self.bulk_slot_stride_elems,
                "TP small allreduce payload {total} > slot {}",
                self.bulk_slot_stride_elems
            );
            let ctas = (total as u32).div_ceil(8 * 256 * 2).clamp(1, 64);
            let mut a = GlimmerTpArgs {
                state: self.state_ptr,
                local_in: local_in_bf16,
                sum_out: sum_out_f32,
                inboxes: self.bulk_inbox_ptr,
                flags: self.flags_ptr,
                pkts: self.pkts_ptr,
                out_toks: 0,
                rank: self.rank as i32,
                n_ranks: self.n_ranks as i32,
                slot_stride_elems: self.bulk_slot_stride_elems as i32,
                rows: rows as i32,
                hidden: hidden as i32,
                sync_idx,
                syncs_per_step: self.syncs_per_step,
                ..Default::default()
            };
            unsafe {
                k.launch(
                    "tpn_push_sum_bf16",
                    &LaunchConfig::new([ctas, 1, 1], [256, 1, 1], s),
                    &mut a,
                )
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vocab_argmax(
        &self,
        k: &Kernels,
        s: &Stream,
        sync_idx: i32,
        local_logits: u64,
        out_toks: u64,
        rows: usize,
        local_vocab: usize,
        vocab_offset: usize,
        full_vocab: usize,
    ) -> Result<()> {
        ensure!(rows <= 64, "tpn_vocab_argmax supports rows <= 64 (got {rows})");
        let mut a = GlimmerTpArgs {
            state: self.state_ptr,
            local_in: local_logits,
            sum_out: 0,
            inboxes: self.inbox_ptr,
            flags: self.flags_ptr,
            pkts: self.pkts_ptr,
            out_toks,
            rank: self.rank as i32,
            n_ranks: self.n_ranks as i32,
            slot_stride_elems: self.slot_stride_elems as i32,
            rows: rows as i32,
            hidden: 0,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            local_vocab: local_vocab as i32,
            vocab_offset: vocab_offset as i32,
            unpadded_vocab: full_vocab as i32,
            ..Default::default()
        };
        unsafe {
            k.launch(
                "tpn_vocab_argmax",
                &LaunchConfig::new([1, 1, 1], [256, 1, 1], s),
                &mut a,
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn vocab_argmax_parts(
        &self,
        k: &Kernels,
        s: &Stream,
        sync_idx: i32,
        part_vals: u64,
        part_idxs: u64,
        out_toks: u64,
        rows: usize,
        num_parts: usize,
        local_vocab: usize,
        vocab_offset: usize,
        full_vocab: usize,
    ) -> Result<()> {
        ensure!(rows <= 64, "tpn_vocab_argmax_parts supports rows <= 64 (got {rows})");
        let mut a = GlimmerTpArgs {
            state: self.state_ptr,
            local_in: part_vals,
            sum_out: part_idxs,
            inboxes: self.inbox_ptr,
            flags: self.flags_ptr,
            pkts: self.pkts_ptr,
            out_toks,
            rank: self.rank as i32,
            n_ranks: self.n_ranks as i32,
            slot_stride_elems: self.slot_stride_elems as i32,
            rows: rows as i32,
            hidden: num_parts as i32,
            sync_idx,
            syncs_per_step: self.syncs_per_step,
            local_vocab: local_vocab as i32,
            vocab_offset: vocab_offset as i32,
            unpadded_vocab: full_vocab as i32,
            ..Default::default()
        };
        unsafe {
            k.launch(
                "tpn_vocab_argmax_parts",
                &LaunchConfig::new([1, 1, 1], [256, 1, 1], s),
                &mut a,
            )
        }
    }
}

struct GlimmerRdmaBacking {
    // Drop order: join proxy thread first, then deregister MRs, then free backing buffers.
    proxy: RdmaProxy,
    _mrs: Vec<RdmaMr>,
    _inbox: RdmaHostBuffer,
    _bulk_dma: RdmaHostBuffer,
    _flags: RdmaHostBuffer,
    _rx_rail_flags: RdmaHostBuffer,
    _pkts: RdmaHostBuffer,
}

/// Shared N-rank (`N = 2 | 4`) host-mapped posted-write (or 2-node RoCEv2 RDMA) ring transport.
pub struct GlimmerTpComm {
    pub n_ranks: usize,
    pub is_rdma: bool,
    pub endpoints: Vec<GlimmerTpEndpoints>,
    _states: Vec<DeviceBuffer>,
    _inboxes: Option<HostMappedBuffer>,
    _bulk: Option<HostMappedBuffer>,
    _bulk_dma: Option<HostMappedBuffer>,
    _bulk_staging: Vec<DeviceBuffer>,
    _bulk_pack: Vec<DeviceBuffer>,
    _flags: Option<HostMappedBuffer>,
    _pkts: Option<HostMappedBuffer>,
    rdma: Option<GlimmerRdmaBacking>,
}

impl GlimmerTpComm {
    pub fn open(
        ctxs: &[Context],
        small_slot_elems: usize,
        bulk_slot_elems: usize,
        syncs_per_step: i32,
    ) -> Result<Self> {
        let n = ctxs.len();
        ensure!(n == 2 || n == 4, "GlimmerTpComm supports 2 or 4 ranks (got {n})");
        let slots = GLIMMER_TP_RING_SLOTS;
        let small_slot = small_slot_elems.max(128).next_multiple_of(128);
        let bulk_slot = bulk_slot_elems.max(128).next_multiple_of(128);
        let inbox_bytes = slots * n * small_slot * 4;
        let bulk_bytes = slots * n * small_slot * 2; // SM-push ring for small payloads only
        let dma_slot_bytes = bulk_slot * 2;
        let bulk_dma_bytes = slots * n * dma_slot_bytes;
        let flag_bytes = slots * n * 16 * 8;
        let pkt_bytes = slots * n * 64 * 16;
        let base = &ctxs[0];
        let inboxes = HostMappedBuffer::alloc_zeroed_wc(base, inbox_bytes)?;
        let bulk = HostMappedBuffer::alloc_zeroed_wc(base, bulk_bytes)?;
        let bulk_dma = HostMappedBuffer::alloc_zeroed(base, bulk_dma_bytes)?;
        let flags = HostMappedBuffer::alloc_zeroed(base, flag_bytes)?;
        let pkts = HostMappedBuffer::alloc_zeroed_wc(base, pkt_bytes)?;
        let dma_min_bytes: usize = std::env::var("LUNATIC_GLIMMER_DMA_MIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(96 * 1024);
        let mut states = Vec::with_capacity(n);
        let mut endpoints = Vec::with_capacity(n);
        let mut staging = Vec::with_capacity(n);
        let mut packs = Vec::with_capacity(n);
        for (r, ctx) in ctxs.iter().enumerate() {
            let st = DeviceBuffer::alloc(ctx, 512)?;
            st.zero()?;
            let state_ptr = st.ptr();
            states.push(st);
            let stg = DeviceBuffer::alloc(ctx, ((n - 1) * dma_slot_bytes).max(256))?;
            let dma_staging_ptr = stg.ptr();
            staging.push(stg);
            let pk = DeviceBuffer::alloc(ctx, dma_slot_bytes.max(256))?;
            let dma_pack_ptr = pk.ptr();
            packs.push(pk);
            endpoints.push(GlimmerTpEndpoints {
                rank: r,
                n_ranks: n,
                state_ptr,
                inbox_ptr: inboxes.device_ptr_for(ctx)?,
                bulk_inbox_ptr: bulk.device_ptr_for(ctx)?,
                flags_ptr: flags.device_ptr_for(ctx)?,
                pkts_ptr: pkts.device_ptr_for(ctx)?,
                slot_stride_elems: small_slot,
                bulk_slot_stride_elems: small_slot,
                syncs_per_step,
                dma_host_base: bulk_dma.host_ptr() as usize,
                dma_slot_bytes,
                dma_slot_elems: bulk_slot,
                dma_staging_ptr,
                dma_pack_ptr,
                dma_min_bytes,
            });
        }
        Ok(Self {
            n_ranks: n,
            is_rdma: false,
            endpoints,
            _states: states,
            _inboxes: Some(inboxes),
            _bulk: Some(bulk),
            _bulk_dma: Some(bulk_dma),
            _bulk_staging: staging,
            _bulk_pack: packs,
            _flags: Some(flags),
            _pkts: Some(pkts),
            rdma: None,
        })
    }

    /// Opens a single-rank `TP=2` RoCEv2 RDMA ring + inline [`RdmaMailbox`] matching
    /// [`GlimmerTpEndpoints`]'s `[slot * 2 + rank]` layout.
    pub fn open_rdma(
        ctx: &Context,
        rank: usize,
        small_slot_elems: usize,
        bulk_slot_elems: usize,
        syncs_per_step: i32,
        exchange: impl FnOnce(RdmaRingHandshake) -> Result<RdmaRingHandshake>,
    ) -> Result<(Self, Arc<RdmaMailbox>)> {
        Self::open_rdma_with_peer_ip(
            ctx,
            rank,
            small_slot_elems,
            bulk_slot_elems,
            syncs_per_step,
            None,
            exchange,
        )
    }

    /// Like [`Self::open_rdma`], optionally preferring active RoCEv2 rails matching `peer_ip`'s `/24`.
    pub fn open_rdma_with_peer_ip(
        ctx: &Context,
        rank: usize,
        small_slot_elems: usize,
        bulk_slot_elems: usize,
        syncs_per_step: i32,
        peer_ip: Option<std::net::Ipv4Addr>,
        exchange: impl FnOnce(RdmaRingHandshake) -> Result<RdmaRingHandshake>,
    ) -> Result<(Self, Arc<RdmaMailbox>)> {
        ensure!(
            rank < 2,
            "GlimmerTpComm::open_rdma requires rank 0 or 1, got {rank}"
        );
        let slots = GLIMMER_TP_RING_SLOTS;
        let small_slot = small_slot_elems.max(128).next_multiple_of(128);
        let bulk_slot = bulk_slot_elems.max(128).next_multiple_of(128);

        let lib = IbvLib::load()?;
        let rail_infos = discover_roce_rails(peer_ip)?;
        ensure!(
            !rail_infos.is_empty(),
            "GlimmerTpComm::open_rdma: no active RoCEv2 RDMA rails discovered"
        );
        let n_local_rails = rail_infos.len().min(RDMA_MAX_RAILS);
        let mut rails = Vec::with_capacity(n_local_rails);
        for info in &rail_infos[..n_local_rails] {
            rails.push(RdmaRail::open(&lib, info)?);
        }

        // Region 0 (`inbox`): shared by `tpn_push_sum_f32` (`small_slot` f32 elems) and
        // `tpn_push_sum_bf16` (`small_slot * 2` bf16 elems) — identical byte stride `small_slot * 4`.
        let inbox_slot_bytes = small_slot * 4;
        let inbox_bytes = slots * 2 * inbox_slot_bytes;
        // Region 1 (`pkts`): 64 x 16B `GlimmerPkt` per `(slot, rank)`.
        let pkt_slot_bytes = 64 * 16;
        let pkt_bytes = slots * 2 * pkt_slot_bytes;
        // Region 2 (`bulk_dma`): FP8-packed or BF16 bulk prefill DMA payloads (`bulk_slot * 2` bytes).
        let dma_slot_bytes = bulk_slot * 2;
        let bulk_dma_bytes = slots * 2 * dma_slot_bytes;
        let flag_bytes = slots * 2 * 16 * 8;
        let rail_flag_bytes = RDMA_MAX_RAILS * slots * 128;

        let inbox = RdmaHostBuffer::alloc_zeroed(ctx, inbox_bytes)?;
        let pkts = RdmaHostBuffer::alloc_zeroed(ctx, pkt_bytes)?;
        let bulk_dma = RdmaHostBuffer::alloc_zeroed(ctx, bulk_dma_bytes)?;
        let flags = RdmaHostBuffer::alloc_zeroed(ctx, flag_bytes)?;
        let rx_rail_flags = RdmaHostBuffer::alloc_zeroed(ctx, rail_flag_bytes)?;

        let mb_tx_buf = RdmaHostBuffer::alloc_zeroed(ctx, RDMA_MAILBOX_BUF_BYTES)?;
        let mb_rx_buf = RdmaHostBuffer::alloc_zeroed(ctx, RDMA_MAILBOX_BUF_BYTES)?;
        let mut mb_tx_mrs = Vec::with_capacity(n_local_rails);
        let mut mb_rx_mrs = Vec::with_capacity(n_local_rails);
        let mut mb_qps = Vec::with_capacity(n_local_rails);

        let mut data_qps = Vec::with_capacity(n_local_rails);
        let mut inbox_lkey = [0u32; RDMA_MAX_RAILS];
        let mut pkts_lkey = [0u32; RDMA_MAX_RAILS];
        let mut bulk_lkey = [0u32; RDMA_MAX_RAILS];
        let mut mrs: Vec<RdmaMr> = Vec::with_capacity(n_local_rails * 5);
        let mut local_rail_exchanges = Vec::with_capacity(n_local_rails);

        for (ri, rail) in rails.iter().enumerate() {
            let m_inbox = rail.reg_mr(&inbox)?;
            let m_pkts = rail.reg_mr(&pkts)?;
            let m_bulk = rail.reg_mr(&bulk_dma)?;
            let m_flags = rail.reg_mr(&flags)?;
            let m_rail_flags = rail.reg_mr(&rx_rail_flags)?;
            let qp = rail.create_qp(128, 256)?;

            let m_mb_tx = rail.reg_mr(&mb_tx_buf)?;
            let m_mb_rx = rail.reg_mr(&mb_rx_buf)?;
            let mb_qp = rail.create_qp(128, 256)?;

            inbox_lkey[ri] = m_inbox.lkey();
            pkts_lkey[ri] = m_pkts.lkey();
            bulk_lkey[ri] = m_bulk.lkey();

            local_rail_exchanges.push(RdmaRailExchange {
                dev_name: rail.info().dev_name.clone(),
                data_qp: qp.local_info(),
                mailbox_qp: Some(mb_qp.local_info()),
                rx_inbox: m_inbox.remote_info(),
                rx_pkt: Some(m_pkts.remote_info()),
                rx_bulk: Some(m_bulk.remote_info()),
                rx_flags: m_flags.remote_info(),
                rx_rail_flags: m_rail_flags.remote_info(),
                mailbox_rx: Some(m_mb_rx.remote_info()),
            });

            data_qps.push(qp);
            mb_tx_mrs.push(m_mb_tx);
            mb_rx_mrs.push(m_mb_rx);
            mb_qps.push(mb_qp);
            mrs.push(m_inbox);
            mrs.push(m_pkts);
            mrs.push(m_bulk);
            mrs.push(m_flags);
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
            "GlimmerTpComm::open_rdma: peer handshake reported 0 RDMA rails"
        );
        let peer_gids: Vec<[u8; 16]> = peer_hs.rails.iter().map(|r| r.data_qp.gid).collect();
        let rail_pairs = crate::tp::match_peer_rail_pairs(&local_gids, &peer_gids);
        let n_rails = rail_pairs.len();
        ensure!(
            n_rails >= 1,
            "GlimmerTpComm::open_rdma: no matching RDMA rails between peers"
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
        let mut sel_inbox_lkey = [0u32; RDMA_MAX_RAILS];
        let mut sel_pkts_lkey = [0u32; RDMA_MAX_RAILS];
        let mut sel_bulk_lkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_idx = Vec::with_capacity(n_rails);

        for (ri, &(li, pi)) in rail_pairs.iter().enumerate() {
            ensure!(
                pi < RDMA_MAX_RAILS && pi < peer_hs.rails.len(),
                "GlimmerTpComm::open_rdma: matched peer rail index {pi} out of bounds (max={RDMA_MAX_RAILS}, peer_rails={})",
                peer_hs.rails.len()
            );
            rails.push(rails_opt[li].take().context("duplicate matched local rail")?);
            data_qps.push(qps_opt[li].take().context("duplicate matched local QP")?);
            mb_tx_mrs.push(mb_tx_opt[li].take().context("duplicate matched mailbox TX MR")?);
            mb_rx_mrs.push(mb_rx_opt[li].take().context("duplicate matched mailbox RX MR")?);
            mb_qps.push(mb_qp_opt[li].take().context("duplicate matched mailbox QP")?);
            sel_local_gids.push(local_gids[li]);
            sel_inbox_lkey[ri] = inbox_lkey[li];
            sel_pkts_lkey[ri] = pkts_lkey[li];
            sel_bulk_lkey[ri] = bulk_lkey[li];
            peer_idx.push(pi);
        }
        drop(mb_qp_opt);
        drop(mb_tx_opt);
        drop(mb_rx_opt);
        drop(qps_opt);
        drop(rails_opt);
        let inbox_lkey = sel_inbox_lkey;
        let pkts_lkey = sel_pkts_lkey;
        let bulk_lkey = sel_bulk_lkey;
        let local_gids = sel_local_gids;

        let mut peer_inbox_rkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_pkts_rkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_bulk_rkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_flags_rkey = [0u32; RDMA_MAX_RAILS];
        let mut peer_rail_flags_rkey = [0u32; RDMA_MAX_RAILS];

        let p0 = &peer_hs.rails[peer_idx[0]];
        let peer_inbox_base = p0.rx_inbox.addr;
        let peer_pkts_base = p0
            .rx_pkt
            .context("peer Glimmer RDMA handshake missing rx_pkt MR")?
            .addr;
        let peer_bulk_base = p0
            .rx_bulk
            .context("peer Glimmer RDMA handshake missing rx_bulk MR")?
            .addr;
        let peer_flags_base = p0.rx_flags.addr;
        let peer_rail_flags_base = p0.rx_rail_flags.addr;

        for ri in 0..n_rails {
            let pi = peer_idx[ri];
            let pr = &peer_hs.rails[pi];
            let pr_pkt = pr
                .rx_pkt
                .with_context(|| format!("peer RDMA rail {} missing rx_pkt MR", pr.dev_name))?;
            let pr_bulk = pr
                .rx_bulk
                .with_context(|| format!("peer RDMA rail {} missing rx_bulk MR", pr.dev_name))?;
            let need_rail_flag_bytes = rail_flag_bytes.max((pi + 1) * slots * 128);

            ensure!(
                pr.rx_inbox.addr != 0 && pr.rx_inbox.len as usize >= inbox_bytes,
                "peer RDMA rail {} rx_inbox MR invalid (addr=0x{:x}, len={}, need>={inbox_bytes})",
                pr.dev_name,
                pr.rx_inbox.addr,
                pr.rx_inbox.len
            );
            ensure!(
                pr_pkt.addr != 0 && pr_pkt.len as usize >= pkt_bytes,
                "peer RDMA rail {} rx_pkt MR invalid (addr=0x{:x}, len={}, need>={pkt_bytes})",
                pr.dev_name,
                pr_pkt.addr,
                pr_pkt.len
            );
            ensure!(
                pr_bulk.addr != 0 && pr_bulk.len as usize >= bulk_dma_bytes,
                "peer RDMA rail {} rx_bulk MR invalid (addr=0x{:x}, len={}, need>={bulk_dma_bytes})",
                pr.dev_name,
                pr_bulk.addr,
                pr_bulk.len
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
                pr_pkt.addr == peer_pkts_base,
                "peer RDMA rail {} rx_pkt base mismatch (0x{:x} != 0x{:x})",
                pr.dev_name,
                pr_pkt.addr,
                peer_pkts_base
            );
            ensure!(
                pr_bulk.addr == peer_bulk_base,
                "peer RDMA rail {} rx_bulk base mismatch (0x{:x} != 0x{:x})",
                pr.dev_name,
                pr_bulk.addr,
                peer_bulk_base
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
            peer_pkts_rkey[ri] = pr_pkt.rkey;
            peer_bulk_rkey[ri] = pr_bulk.rkey;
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
            .context("peer Glimmer RDMA handshake missing mailbox_qp/mailbox_rx on any matched rail")?;
        let pr_mb = &peer_hs.rails[peer_idx[mb_local_ri]];
        let peer_mb_qp = pr_mb
            .mailbox_qp
            .as_ref()
            .context("peer Glimmer RDMA handshake missing mailbox_qp")?;
        let peer_mb_rx = pr_mb
            .mailbox_rx
            .context("peer Glimmer RDMA handshake missing mailbox_rx")?;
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

        // Map `[slot * 2 + rank]` (local TX -> peer RX at same index) and `[slot * 2 + (1 - rank)]`
        // (local RX polled by local GPU).
        let mut slot_flags = [RdmaSlotFlags::default(); RDMA_MAX_SLOTS];
        let mut regions: [[Option<RdmaSlotRegion>; RDMA_MAX_SLOTS]; RDMA_MAX_REGIONS] =
            [[None; RDMA_MAX_SLOTS]; RDMA_MAX_REGIONS];

        for slot in 0..slots {
            let own_idx = slot * 2 + rank;
            let peer_slot_idx = slot * 2 + (1 - rank);
            let tx_flag_off = (own_idx * 128) as u64;
            let rx_flag_off = (peer_slot_idx * 128) as u64;

            let mut rf_host = [0u64; RDMA_MAX_RAILS];
            let mut rf_rem = [0u64; RDMA_MAX_RAILS];
            for ri in 0..n_rails {
                let off_loc = ((ri * slots + slot) * 128) as u64;
                let off_rem = ((peer_idx[ri] * slots + slot) * 128) as u64;
                rf_host[ri] = rx_rail_flags.host_ptr() as u64 + off_loc;
                rf_rem[ri] = peer_rail_flags_base + off_rem;
            }
            slot_flags[slot] = RdmaSlotFlags {
                tx_flag_host: flags.host_ptr() as u64 + tx_flag_off,
                rx_flag_host: flags.host_ptr() as u64 + rx_flag_off,
                rx_flag_remote: peer_flags_base + tx_flag_off,
                rx_flag_rkey: peer_flags_rkey,
                rx_rail_flag_host: rf_host,
                rx_rail_flag_remote: rf_rem,
                rx_rail_flag_rkey: peer_rail_flags_rkey,
            };

            let inbox_off = (own_idx * inbox_slot_bytes) as u64;
            regions[0][slot] = Some(RdmaSlotRegion {
                tx_host_base: inbox.host_ptr() as u64 + inbox_off,
                tx_lkey: inbox_lkey,
                rx_remote_base: peer_inbox_base + inbox_off,
                rx_rkey: peer_inbox_rkey,
                capacity: inbox_slot_bytes,
            });

            let pkt_off = (own_idx * pkt_slot_bytes) as u64;
            regions[1][slot] = Some(RdmaSlotRegion {
                tx_host_base: pkts.host_ptr() as u64 + pkt_off,
                tx_lkey: pkts_lkey,
                rx_remote_base: peer_pkts_base + pkt_off,
                rx_rkey: peer_pkts_rkey,
                capacity: pkt_slot_bytes,
            });

            let bulk_off = (own_idx * dma_slot_bytes) as u64;
            regions[2][slot] = Some(RdmaSlotRegion {
                tx_host_base: bulk_dma.host_ptr() as u64 + bulk_off,
                tx_lkey: bulk_lkey,
                rx_remote_base: peer_bulk_base + bulk_off,
                rx_rkey: peer_bulk_rkey,
                capacity: dma_slot_bytes,
            });
        }

        let ncpus = unsafe { libc::sysconf(libc::_SC_NPROCESSORS_ONLN) };
        let pin_cpu = if ncpus >= 4 {
            Some((ncpus as usize) - 1 - (rank & 1))
        } else {
            None
        };
        let shared_abort = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let layout = RdmaRingLayout {
            n_slots: slots,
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

        let st = DeviceBuffer::alloc(ctx, 512)?;
        st.zero()?;
        let state_ptr = st.ptr();
        let stg = DeviceBuffer::alloc(ctx, dma_slot_bytes.max(256))?;
        let dma_staging_ptr = stg.ptr();
        let pk = DeviceBuffer::alloc(ctx, dma_slot_bytes.max(256))?;
        let dma_pack_ptr = pk.ptr();
        let dma_min_bytes: usize = std::env::var("LUNATIC_GLIMMER_DMA_MIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(96 * 1024);

        let active_ep = GlimmerTpEndpoints {
            rank,
            n_ranks: 2,
            state_ptr,
            inbox_ptr: inbox.dev_ptr(),
            bulk_inbox_ptr: inbox.dev_ptr(),
            flags_ptr: flags.dev_ptr(),
            pkts_ptr: pkts.dev_ptr(),
            slot_stride_elems: small_slot,
            bulk_slot_stride_elems: small_slot * 2,
            syncs_per_step,
            dma_host_base: bulk_dma.host_ptr() as usize,
            dma_slot_bytes,
            dma_slot_elems: bulk_slot,
            dma_staging_ptr,
            dma_pack_ptr,
            dma_min_bytes,
        };
        let dummy_ep = GlimmerTpEndpoints {
            rank: 1 - rank,
            n_ranks: 2,
            state_ptr: 0,
            inbox_ptr: 0,
            bulk_inbox_ptr: 0,
            flags_ptr: 0,
            pkts_ptr: 0,
            slot_stride_elems: small_slot,
            bulk_slot_stride_elems: small_slot * 2,
            syncs_per_step,
            dma_host_base: 0,
            dma_slot_bytes,
            dma_slot_elems: bulk_slot,
            dma_staging_ptr: 0,
            dma_pack_ptr: 0,
            dma_min_bytes,
        };
        let endpoints = if rank == 0 {
            vec![active_ep, dummy_ep]
        } else {
            vec![dummy_ep, active_ep]
        };

        Ok((
            Self {
                n_ranks: 2,
                is_rdma: true,
                endpoints,
                _states: vec![st],
                _inboxes: None,
                _bulk: None,
                _bulk_dma: None,
                _bulk_staging: vec![stg],
                _bulk_pack: vec![pk],
                _flags: None,
                _pkts: None,
                rdma: Some(GlimmerRdmaBacking {
                    proxy,
                    _mrs: mrs,
                    _inbox: inbox,
                    _bulk_dma: bulk_dma,
                    _flags: flags,
                    _rx_rail_flags: rx_rail_flags,
                    _pkts: pkts,
                }),
            },
            mailbox,
        ))
    }

    pub fn wake_rdma(&self) {
        if let Some(r) = &self.rdma {
            r.proxy.wake();
        }
    }

    pub fn abort_rdma(&self) {
        if let Some(r) = &self.rdma {
            r.proxy.abort();
        }
    }

    pub fn is_rdma_aborted(&self) -> bool {
        self.rdma.as_ref().is_some_and(|r| r.proxy.is_aborted())
    }

    pub fn rdma_last_error(&self) -> Option<String> {
        self.rdma.as_ref().and_then(|r| r.proxy.last_error())
    }
}

// ============================ Shared helpers ============================

fn gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

#[inline]
fn q4k_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        (
            (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4),
            (q[j + 4] >> 4) | ((q[j] >> 6) << 4),
        )
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(unsafe_op_in_unsafe_fn)]
unsafe fn dequant_q4k_row_avx2(src: &[u8], out: &mut [f32]) {
    use std::arch::x86_64::*;
    let nb = out.len() / 256;
    for b in 0..nb {
        let s = src.as_ptr().add(b * 144);
        let d = half::f16::from_bits(u16::from_le_bytes([*s, *s.add(1)])).to_f32();
        let min = half::f16::from_bits(u16::from_le_bytes([*s.add(2), *s.add(3)])).to_f32();
        let sc = std::slice::from_raw_parts(s.add(4), 12);
        let qbase = s.add(16);
        let obase = out.as_mut_ptr().add(b * 256);
        for g in 0..4 {
            let (s1, m1) = q4k_scale_min(2 * g, sc);
            let (s2, m2) = q4k_scale_min(2 * g + 1, sc);
            let d1v = _mm256_set1_ps(d * s1 as f32);
            let n1v = _mm256_set1_ps(min * m1 as f32);
            let d2v = _mm256_set1_ps(d * s2 as f32);
            let n2v = _mm256_set1_ps(min * m2 as f32);
            let q = qbase.add(g * 32);
            let o = obase.add(g * 64);
            for t in 0..4 {
                let x = (q.add(t * 8) as *const u64).read_unaligned();
                let xl = x & 0x0F0F_0F0F_0F0F_0F0Fu64;
                let lo = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(xl as i64));
                let lof = _mm256_cvtepi32_ps(lo);
                _mm256_storeu_ps(o.add(t * 8), _mm256_sub_ps(_mm256_mul_ps(d1v, lof), n1v));
                let xh = (x >> 4) & 0x0F0F_0F0F_0F0F_0F0Fu64;
                let hi = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(xh as i64));
                let hif = _mm256_cvtepi32_ps(hi);
                _mm256_storeu_ps(o.add(32 + t * 8), _mm256_sub_ps(_mm256_mul_ps(d2v, hif), n2v));
            }
        }
    }
}

#[inline]
fn dequant_q4k_row_fast(src: &[u8], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        use std::sync::OnceLock;
        static AVX2: OnceLock<bool> = OnceLock::new();
        let avail = *AVX2.get_or_init(|| std::is_x86_feature_detected!("avx2"));
        if avail {
            unsafe {
                dequant_q4k_row_avx2(src, out);
            }
            return;
        }
    }
    dequant_q4k_row_scalar(src, out);
}

/// Fast Q4_K row dequant (bit-identical operation order to `quant::dequant_row`).
fn dequant_q4k_row_scalar(src: &[u8], out: &mut [f32]) {
    let nb = out.len() / 256;
    for b in 0..nb {
        let s = &src[b * 144..(b + 1) * 144];
        let d = half::f16::from_bits(u16::from_le_bytes([s[0], s[1]])).to_f32();
        let min = half::f16::from_bits(u16::from_le_bytes([s[2], s[3]])).to_f32();
        let sc = &s[4..16];
        let qs = &s[16..144];
        let mut yi = b * 256;
        let mut qo = 0usize;
        let mut is = 0usize;
        for _ in 0..4 {
            let (s1, m1) = q4k_scale_min(is, sc);
            let (s2, m2) = q4k_scale_min(is + 1, sc);
            let d1 = d * s1 as f32;
            let n1 = min * m1 as f32;
            let d2 = d * s2 as f32;
            let n2 = min * m2 as f32;
            let q = &qs[qo..qo + 32];
            let dst = &mut out[yi..yi + 32];
            for l in 0..32 {
                dst[l] = d1 * (q[l] & 0xF) as f32 - n1;
            }
            let dst2 = &mut out[yi + 32..yi + 64];
            for l in 0..32 {
                dst2[l] = d2 * (q[l] >> 4) as f32 - n2;
            }
            yi += 64;
            qo += 32;
            is += 2;
        }
    }
}

fn upload_f32(ctx: &Context, data: &[f32]) -> Result<DeviceBuffer> {
    let buf = DeviceBuffer::alloc(ctx, data.len().max(1) * 4)?;
    buf.write(0, bytemuck::cast_slice(data))?;
    Ok(buf)
}

fn align_bytes(n: usize) -> usize {
    (n.max(1) + 255) & !255
}

pub(crate) struct GlTiledW {
    pub codes: DeviceBuffer,
    pub params: DeviceBuffer,
    // Zero for ordinary Q4_K. Otherwise one plus the smallest FP16 d bit pattern.
    compact_base: i32,
}

struct GlTiledLayer {
    wq: Option<GlTiledW>,
    wk: Option<GlTiledW>,
    wv: Option<GlTiledW>,
    wgate: Option<GlTiledW>,
    wo: Option<GlTiledW>,
    wff_gate: Option<GlTiledW>,
    wff_up: Option<GlTiledW>,
    wff_down: Option<GlTiledW>,
}

pub struct GlLayerW {
    wq: QscLinear,
    wk: QscLinear,
    wv: QscLinear,
    wgate: QscLinear,
    wo: QscLinear,
    wff_gate: QscLinear,
    wff_up: QscLinear,
    wff_down: QscLinear,
    attn_norm: DeviceBuffer,
    post_attn_norm: DeviceBuffer,
    ffn_norm: DeviceBuffer,
    post_ffn_norm: DeviceBuffer,
    qk_norms: DeviceBuffer,
    tiled: Option<GlTiledLayer>,
}

/// Muse INT4 exports often repeat the same (scale=1, odd min) pair
/// across all eight K32 groups. Encode those headers *losslessly*, only
/// if the entire matrix qualifies. Keep both FP16 fields as integer bits:
/// 13-bit delta from the matrix minimum, 14-bit minimum scale, 5-bit min/2.
fn compact_q4k_headers(headers: &[u8]) -> Option<(i32, Vec<u8>)> {
    let mut lo = u16::MAX;
    let mut hi = 0;
    for h in headers.chunks_exact(16) {
        let d = u16::from_le_bytes([h[0], h[1]]);
        let min = h[8] & 63;
        if d >= 0x7c00 || h[3] >= 64 || min & 1 == 0 || h[4..8] != [1; 4]
            || h[8..12] != [min | ((min >> 4) << 6); 4] || h[12..16] != [(min << 4) | 1; 4]
        {
            return None;
        }
        lo = lo.min(d);
        hi = hi.max(d);
    }
    if lo > hi || hi - lo >= 8192 {
        return None;
    }
    let mut packed = Vec::with_capacity(headers.len() / 4);
    for h in headers.chunks_exact(16) {
        let d = u16::from_le_bytes([h[0], h[1]]);
        let m = u16::from_le_bytes([h[2], h[3]]);
        let word = (d - lo) as u32 | ((m as u32) << 13) | (((h[8] as u32 & 63) >> 1) << 27);
        packed.extend_from_slice(&word.to_le_bytes());
    }
    Some((lo as i32 + 1, packed))
}

/// Layout: codes `[tile][blk256][row][128B]`, immutable params 4 or 16 bytes per block.
/// Mutable shortlists always use 16 bytes, as replacement rows may not qualify.
pub(crate) fn build_tiled_q4k(
    ctx: &Context,
    codes: &[u8],
    params: &[u8],
    rows: usize,
    cols: usize,
    immutable: bool,
) -> Result<GlTiledW> {
    ensure!(
        cols % 256 == 0 && rows > 0,
        "tiled Q4_K requires cols % 256 == 0 (rows={rows}, cols={cols})"
    );
    let blocks = cols / 256;
    let tiles = rows.div_ceil(64);
    let tile_c = 64 * blocks * 128;
    let tile_p = 64 * blocks * 16;
    ensure!(codes.len() >= rows * blocks * 128, "tiled codes slice too short");
    ensure!(params.len() >= rows * blocks * 16, "tiled params slice too short");
    let mut tc = vec![0u8; tiles * tile_c];
    let mut tp = vec![0u8; tiles * tile_p];
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 16).min(tiles);
    let chunk_tiles = tiles.div_ceil(n_thr);
    std::thread::scope(|scope| {
        let mut cres: &mut [u8] = &mut tc;
        let mut pres: &mut [u8] = &mut tp;
        for tid in 0..n_thr {
            let t0 = tid * chunk_tiles;
            if t0 >= tiles {
                break;
            }
            let nt = (tiles - t0).min(chunk_tiles);
            let (cpart, crest) = cres.split_at_mut(nt * tile_c);
            cres = crest;
            let (ppart, prest) = pres.split_at_mut(nt * tile_p);
            pres = prest;
            scope.spawn(move || {
                for ti in 0..nt {
                    let tile = t0 + ti;
                    let dc_tile = &mut cpart[ti * tile_c..(ti + 1) * tile_c];
                    let dp_tile = &mut ppart[ti * tile_p..(ti + 1) * tile_p];
                    for blk in 0..blocks {
                        for r in 0..64 {
                            let gr = tile * 64 + r;
                            if gr >= rows {
                                break;
                            }
                            let dc = (blk * 64 + r) * 128;
                            let sc = (gr * blocks + blk) * 128;
                            dc_tile[dc..dc + 128].copy_from_slice(&codes[sc..sc + 128]);
                            let dp = (blk * 64 + r) * 16;
                            let sp = (gr * blocks + blk) * 16;
                            dp_tile[dp..dp + 16].copy_from_slice(&params[sp..sp + 16]);
                        }
                    }
                }
            });
        }
    });
    ctx.bind()?;
    let codes_b = crate::weights::upload_bytes(ctx, &tc)?;
    let (compact_base, headers) = if immutable && rows % 64 == 0 {
        compact_q4k_headers(&tp).unwrap_or((0, tp))
    } else {
        (0, tp)
    };
    let params_b = crate::weights::upload_bytes(ctx, &headers)?;
    Ok(GlTiledW { codes: codes_b, params: params_b, compact_base })
}

fn upload_gl_weight(
    ctx: &Context,
    sc: &Sidecar,
    name: &str,
    row0: usize,
    n_rows: usize,
    col0: usize,
    n_cols: usize,
    want_tiled: bool,
) -> Result<(QscLinear, Option<GlTiledW>)> {
    let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
    let total_cols = e.dims[0] as usize;
    let (canon, c_bytes, p_bytes) =
        crate::qsc_cuda::slice_qsc_submatrix_host(sc, e, total_cols, row0, n_rows, col0, n_cols)?;
    let tiled = if want_tiled && canon == Canonical::Q4K && nelems_ok(n_cols) && !p_bytes.is_empty() {
        build_tiled_q4k(ctx, &c_bytes, &p_bytes, n_rows, n_cols, true).ok()
    } else {
        None
    };
    let w = if tiled.is_some() {
        // Tiled layout is the sole resident copy; keep a tiny metadata-only QscLinear for dispatch.
        QscLinear::from_host_streams(ctx, canon, &[0u8; 16], &[], n_rows, n_cols, None)?
    } else {
        QscLinear::from_host_streams(ctx, canon, &c_bytes, &p_bytes, n_rows, n_cols, None)?
    };
    Ok((w, tiled))
}

#[inline]
fn nelems_ok(cols: usize) -> bool {
    cols % 256 == 0
}

fn upload_tiled_slice_only(
    ctx: &Context,
    sc: &Sidecar,
    name: &str,
    row0: usize,
    n_rows: usize,
    col0: usize,
    n_cols: usize,
) -> Result<Option<GlTiledW>> {
    let e = sc.tensor(name).with_context(|| format!("missing .qsc tensor {name}"))?;
    let total_cols = e.dims[0] as usize;
    let (canon, c_bytes, p_bytes) =
        crate::qsc_cuda::slice_qsc_submatrix_host(sc, e, total_cols, row0, n_rows, col0, n_cols)?;
    if canon == Canonical::Q4K && nelems_ok(n_cols) && !p_bytes.is_empty() {
        Ok(build_tiled_q4k(ctx, &c_bytes, &p_bytes, n_rows, n_cols, true).ok())
    } else {
        Ok(None)
    }
}

pub struct GlimmerScratch {
    raw_emb: DeviceBuffer, // f32 [cap, H]
    h: DeviceBuffer,       // f32 [cap, H]
    xn_bf16: DeviceBuffer, // bf16 [cap, H]
    xn_q8: DeviceBuffer,   // i8 [cap, H]
    xn_ds: DeviceBuffer,   // float2 [cap, H/16]
    q_raw: DeviceBuffer,   // f32 [cap, q_dim_local]
    k_raw: DeviceBuffer,   // f32 [cap, kv_dim_local]
    v_raw: DeviceBuffer,   // f32 [cap, kv_dim_local]
    gate_f32: DeviceBuffer, // f32 [cap, q_dim_local]
    attn_part_o: DeviceBuffer,
    attn_part_ml: DeviceBuffer,
    attn_out_bf16: DeviceBuffer,
    attn_out_q8: DeviceBuffer,
    attn_out_ds: DeviceBuffer,
    y_f32: DeviceBuffer,  // f32 [cap, H]
    y_bf16: DeviceBuffer, // bf16 [cap, H]
    ff_gate: DeviceBuffer, // f32 [cap, n_ff_local]
    ff_up: DeviceBuffer,   // f32 [cap, n_ff_local]
    ff_bf16: DeviceBuffer, // bf16 [cap, n_ff_local]
    ff_q8: DeviceBuffer,   // i8 [cap, n_ff_local]
    ff_ds: DeviceBuffer,   // float2 [cap, n_ff_local/16]
    gemm_partials: DeviceBuffer, // f32 split-K partial planes for M<=16 verify GEMM
    logits: DeviceBuffer,  // f32 [16, local_vocab]
    arg_part_vals: DeviceBuffer, // f32 [16 * 64]
    arg_part_idxs: DeviceBuffer, // i32 [16 * 64]
    argmax: DeviceBuffer,  // i32 [16]
    sample_temps: DeviceBuffer, // f32 [16 * 4]
    sample_seeds: DeviceBuffer, // u64 [16]
    sample_ids: DeviceBuffer,   // i32 [16]
    frame: DeviceBuffer,   // position, M, tree flag, 16 ancestor masks
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GlimmerHead {
    Skip,
    LastArgmax,
    AllArgmax,
    LastLogits,
    AllLogits,
}

pub struct GlimmerRank {
    pub dev: Device,
    pub sm: Sm,
    pub ctx: Context,
    pub stream: Stream,
    pub kernels: Kernels,
    pub full_cfg: GlimmerCudaConfig,
    pub shard: GlimmerShard,
    pub g: Arc<Gguf>,
    pub ctx_cap: usize,
    pub chunk: usize,
    pub swa_ring_len: usize,
    pub kv_swa: DeviceBuffer,
    pub kv_glob: DeviceBuffer,
    pub layers: Vec<GlLayerW>,
    pub out_norm: DeviceBuffer,
    pub w_output: QscLinear,
    tiled_output: Option<GlTiledW>,
    pub scratch: GlimmerScratch,
    pub tp: Option<GlimmerTpEndpoints>,
    pipeline: Option<PrefillPipeline>,
    pub tap_buf: u64,
    pub tap_layers: Vec<usize>,
    pub tap_n_taps: usize,
    pub graph_m1: Option<GraphExec>,
    pub m1_warmed: bool,
    pub graph_verify: HashMap<usize, GraphExec>,
    pub verify_warmed: HashMap<usize, bool>,
    pub no_graph: bool,
    pub free_before: usize,
    host_emb: Vec<f32>,
}

pub fn glimmer_tree_inv_temp_for(sm: Sm, gqa: usize, tp: usize, tree_disabled: bool) -> Option<f32> {
    (sm.has_imma_s8() && matches!(gqa, 8 | 16) && !tree_disabled)
        .then_some(if tp == 1 { 0.55 } else { 0.575 })
}

pub fn glimmer_use_64x128_prefill(sm: Sm, rows: usize, m: usize, cols: usize, mode: i32) -> bool {
    sm.has_imma_s8()
        && rows.is_multiple_of(128)
        && m.saturating_mul(cols) <= i32::MAX as usize
        && matches!(mode, 0 | 1)
}

impl GlimmerRank {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        dev: Device,
        g: Arc<Gguf>,
        sc: &Sidecar,
        full_cfg: GlimmerCudaConfig,
        shard: GlimmerShard,
        ctx_len: usize,
        chunk: usize,
        tp: Option<GlimmerTpEndpoints>,
        free_before: usize,
    ) -> Result<Self> {
        let ctx = Context::primary(&dev)?;
        ctx.bind()?;
        // NVFP4 / MXFP4 GGUFs carry a per-tensor global scale in sibling F32 tensors (`<stem>.scale`).
        // This engine builds every projection as a canonical `QscLinear` without one, and its tiled
        // kernels are Q4_K-only, so such a target would load ~1e4 too large and decode garbage.
        // `prefer_q4k` already routes NVFP4 to the general `GlimmerCuda` engine at every TP size;
        // refuse here so a direct `GlimmerQ4kCuda`/`TpNGlimmer` open fails loudly instead.
        ensure!(
            !g.tensors.iter().any(|t| t.name.ends_with(".scale")),
            "{}: NVFP4/MXFP4 targets (per-tensor `.scale` tensors) run on the general Glimmer CUDA engine, not the tiled Q4_K engine",
            g.path.display()
        );
        let sm = dev.sm()?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let stream = Stream::new(&ctx, 0)?;

        let h = full_cfg.n_embd as usize;
        let nh = shard.n_head;
        let nkv = shard.n_kv;
        let hd = full_cfg.head_dim as usize;
        let q_dim_local = nh * hd;
        let kv_dim_local = nkv * hd;
        let n_layer = full_cfg.n_layer as usize;
        let ctx_aligned = ctx_len.next_multiple_of(64).max(64);
        let chunk = chunk.max(GLIMMER_MAX_SMALL_M).min(ctx_aligned);
        let pipeline = if tp.is_some() && chunk >= PIPELINE_MIN_ROWS {
            Some(PrefillPipeline::new(&ctx)?)
        } else {
            None
        };
        let swa_ring_len = full_cfg.n_swa as usize + chunk;
        let kv_u32_per_tok = 2 * nkv * 64; // F16 packed (2 heads * 128 dims / 2)
        let swa_bytes = (full_cfg.n_swa_layers() * swa_ring_len * kv_u32_per_tok * 4).max(256);
        let glob_bytes = (full_cfg.n_global_layers() * ctx_aligned * kv_u32_per_tok * 4).max(256);
        let kv_swa = DeviceBuffer::alloc(&ctx, swa_bytes)?;
        let kv_glob = DeviceBuffer::alloc(&ctx, glob_bytes)?;

        // ---- weights ----
        // Tiled Q4_K layout is the sole resident layer-weight copy (no VRAM duplication):
        // verify (m<=16), M=1 decode and prefill all dispatch through tiled kernels.
        let want_tiled = std::env::var("LUNATIC_GLIMMER_TILED").ok().as_deref() != Some("0");
        let mut layers = Vec::with_capacity(n_layer);
        for l in 0..n_layer {
            let nm = |s: &str| format!("blk.{l}.{s}.weight");
            let (wq, tq) = upload_gl_weight(
                &ctx, sc, &nm("attn_q"), shard.q_head0 * hd, q_dim_local, 0, h, want_tiled,
            )?;
            let (wgate, tgate) = upload_gl_weight(
                &ctx, sc, &nm("attn_gate"), shard.q_head0 * hd, q_dim_local, 0, h, want_tiled,
            )?;
            let (wk, tk) = upload_gl_weight(
                &ctx, sc, &nm("attn_k"), shard.kv_head0 * hd, kv_dim_local, 0, h, want_tiled,
            )?;
            let (wv, tv) = upload_gl_weight(
                &ctx, sc, &nm("attn_v"), shard.kv_head0 * hd, kv_dim_local, 0, h, want_tiled,
            )?;
            let (wo, two) = upload_gl_weight(
                &ctx, sc, &nm("attn_output"), 0, h, shard.q_head0 * hd, q_dim_local, want_tiled,
            )?;
            let (wff_gate, tff_gate) = upload_gl_weight(
                &ctx, sc, &nm("ffn_gate"), shard.ff_off, shard.n_ff, 0, h, want_tiled,
            )?;
            let (wff_up, tff_up) = upload_gl_weight(
                &ctx, sc, &nm("ffn_up"), shard.ff_off, shard.n_ff, 0, h, want_tiled,
            )?;
            let (wff_down, tff_down) = upload_gl_weight(
                &ctx, sc, &nm("ffn_down"), 0, h, shard.ff_off, shard.n_ff, want_tiled,
            )?;
            let tiled = if want_tiled
                && (tq.is_some()
                    || tgate.is_some()
                    || tk.is_some()
                    || tv.is_some()
                    || two.is_some()
                    || tff_gate.is_some()
                    || tff_up.is_some()
                    || tff_down.is_some())
            {
                Some(GlTiledLayer {
                    wq: tq,
                    wk: tk,
                    wv: tv,
                    wgate: tgate,
                    wo: two,
                    wff_gate: tff_gate,
                    wff_up: tff_up,
                    wff_down: tff_down,
                })
            } else {
                None
            };
            let attn_norm = upload_f32(&ctx, &gguf_f32(&g, &nm("attn_norm"))?)?;
            let post_attn_norm = upload_f32(&ctx, &gguf_f32(&g, &nm("post_attention_norm"))?)?;
            let ffn_norm = upload_f32(&ctx, &gguf_f32(&g, &nm("ffn_norm"))?)?;
            let post_ffn_norm = upload_f32(&ctx, &gguf_f32(&g, &nm("post_ffw_norm"))?)?;
            let mut qkn = gguf_f32(&g, &nm("attn_q_norm"))?;
            ensure!(qkn.len() == 128, "attn_q_norm must be 128 wide");
            qkn.extend(gguf_f32(&g, &nm("attn_k_norm"))?);
            let qk_norms = upload_f32(&ctx, &qkn)?;
            layers.push(GlLayerW {
                wq,
                wk,
                wv,
                wgate,
                wo,
                wff_gate,
                wff_up,
                wff_down,
                attn_norm,
                post_attn_norm,
                ffn_norm,
                post_ffn_norm,
                qk_norms,
                tiled,
            });
        }
        let out_norm = upload_f32(&ctx, &gguf_f32(&g, "output_norm.weight")?)?;
        let w_output = QscLinear::upload_submatrix(
            &ctx,
            sc,
            "output.weight",
            shard.vocab_offset,
            shard.local_vocab,
            0,
            h,
            None,
            false,
        )?;
        let tiled_output = if want_tiled {
            let out_bytes = shard.local_vocab.div_ceil(64) * 64 * (h / 256) * 144;
            let (free_now, _) = ctx.mem_info().unwrap_or((0, 0));
            if free_now > out_bytes.saturating_add(1usize << 30) {
                upload_tiled_slice_only(
                    &ctx,
                    sc,
                    "output.weight",
                    shard.vocab_offset,
                    shard.local_vocab,
                    0,
                    h,
                )?
            } else {
                None
            }
        } else {
            None
        };

        // ---- scratch ----
        let cap = chunk;
        let alloc = |bytes: usize| DeviceBuffer::alloc(&ctx, align_bytes(bytes));
        let scratch = GlimmerScratch {
            raw_emb: alloc(cap * h * 4)?,
            h: alloc(cap * h * 4)?,
            xn_bf16: alloc(cap * h * 2)?,
            xn_q8: alloc(cap * h)?,
            xn_ds: alloc(cap * (h / 16) * 8)?,
            q_raw: alloc(cap * q_dim_local * 4)?,
            k_raw: alloc(cap * kv_dim_local * 4)?,
            v_raw: alloc(cap * kv_dim_local * 4)?,
            gate_f32: alloc(cap * q_dim_local * 4)?,
            attn_part_o: alloc(GLIMMER_MAX_SMALL_M * GLIMMER_MAX_SMALL_M * nh * 128 * 4)?,
            attn_part_ml: alloc(GLIMMER_MAX_SMALL_M * GLIMMER_MAX_SMALL_M * nh * 8)?,
            attn_out_bf16: alloc(cap * q_dim_local * 2)?,
            attn_out_q8: alloc(cap * q_dim_local)?,
            attn_out_ds: alloc(cap * (q_dim_local / 16) * 8)?,
            y_f32: alloc(cap * h * 4)?,
            y_bf16: alloc(cap * h * 2)?,
            ff_gate: alloc(cap * shard.n_ff * 4)?,
            ff_up: alloc(cap * shard.n_ff * 4)?,
            ff_bf16: alloc(cap * shard.n_ff * 2)?,
            ff_q8: alloc(cap * shard.n_ff)?,
            ff_ds: alloc(cap * (shard.n_ff / 16) * 8)?,
            gemm_partials: alloc(64 << 20)?,
            logits: alloc(GLIMMER_MAX_SMALL_M * shard.local_vocab * 4)?,
            arg_part_vals: alloc(GLIMMER_MAX_SMALL_M * 64 * 4)?,
            arg_part_idxs: alloc(GLIMMER_MAX_SMALL_M * 64 * 4)?,
            argmax: alloc(GLIMMER_MAX_SMALL_M * 4)?,
            sample_temps: alloc(GLIMMER_MAX_SMALL_M * 4 * 4)?,
            sample_seeds: alloc(GLIMMER_MAX_SMALL_M * 8)?,
            sample_ids: alloc(GLIMMER_MAX_SMALL_M * 4)?,
            frame: alloc((4 + chunk + 2 * GLIMMER_MAX_SMALL_M).max(19) * 4)?,
        };

        let no_graph = std::env::var("LUNATIC_GLIMMER_NO_GRAPH").ok().as_deref() == Some("1");
        Ok(Self {
            dev,
            sm,
            ctx,
            stream,
            kernels,
            full_cfg,
            shard,
            g,
            ctx_cap: ctx_aligned,
            chunk,
            swa_ring_len,
            kv_swa,
            kv_glob,
            layers,
            out_norm,
            w_output,
            tiled_output,
            scratch,
            tp,
            pipeline,
            tap_buf: 0,
            tap_layers: Vec::new(),
            tap_n_taps: 0,
            graph_m1: None,
            m1_warmed: false,
            graph_verify: HashMap::new(),
            verify_warmed: HashMap::new(),
            no_graph,
            free_before,
            host_emb: vec![0.0f32; cap * h],
        })
    }

    fn tree_inv_temp(&self) -> Option<f32> {
        // TP's BF16/FP8 reductions change the features seen by the drafter.
        // A slightly sharper ranking worked better with those features.
        glimmer_tree_inv_temp_for(
            self.sm,
            self.shard.gqa,
            self.shard.tp,
            std::env::var("LUNATIC_GLIMMER_TREE").as_deref() == Ok("0"),
        )
    }

    pub fn set_dflash_taps(&mut self, ptr: u64, target_layers: Vec<usize>) {
        self.tap_buf = ptr;
        self.tap_n_taps = target_layers.len().max(1);
        self.tap_layers = target_layers;
        self.graph_m1 = None;
        self.m1_warmed = false;
        self.graph_verify.clear();
        self.verify_warmed.clear();
    }

    pub fn clear_graphs(&mut self) {
        self.graph_m1 = None;
        self.m1_warmed = false;
        self.graph_verify.clear();
        self.verify_warmed.clear();
    }

    /// Canonical weight format of the trunk projections (e.g. `q4_k`, `q8_0`).
    pub fn quant_label(&self) -> &'static str {
        self.layers.first().map_or("unknown", |l| l.wq.canonical.name())
    }

    pub fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA".to_string())
    }

    pub fn vram_used_bytes(&self) -> usize {
        let (free_now, total) = self.ctx.mem_info().unwrap_or((0, 0));
        if self.free_before > free_now {
            self.free_before - free_now
        } else {
            total.saturating_sub(free_now)
        }
    }

    /// Dequantize `tokens` embedding rows from the host GGUF into `scratch.raw_emb` (f32 `[m, H]`).
    pub fn upload_embeds(&mut self, tokens: &[u32]) -> Result<()> {
        let m = tokens.len();
        let h = self.full_cfg.n_embd as usize;
        let chunk = self.chunk;
        ensure!(m <= chunk, "upload_embeds m={m} > chunk={chunk}");
        let t = self
            .g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .context("missing token_embd.weight")?;
        let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
        let cols = t.dims[0] as usize;
        ensure!(cols == h, "token_embd cols {cols} != H {h}");
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let row_bytes = (cols / be) * bb;
        let raw = self.g.tensor_bytes("token_embd.weight")?;
        let dst = &mut self.host_emb[..m * h];
        // Reuse the projection scratch before the first layer. A block-16
        // verify then uploads 59,904 bytes instead of 425,984 bytes.
        if (2..=GLIMMER_MAX_SMALL_M).contains(&m) && canon == Canonical::Q4K && h % 256 == 0
            && m * row_bytes <= self.scratch.gemm_partials.len()
        {
            let packed = &mut bytemuck::cast_slice_mut::<f32, u8>(dst)[..m * row_bytes];
            for (&tok, row) in tokens.iter().zip(packed.chunks_exact_mut(row_bytes)) {
                let b = tok as usize * row_bytes;
                row.copy_from_slice(raw.get(b..b + row_bytes).context("token_embd row out of range")?);
            }
            self.ctx.bind()?;
            let s = &self.scratch;
            s.gemm_partials.write_async(0, packed, &self.stream)?;
            let mut args = GlimmerEmbArgs {
                raw_emb: s.gemm_partials.ptr(), h: s.raw_emb.ptr(), ..Default::default()
            };
            let cfg = LaunchConfig::new([(m * h / 256) as u32, 1, 1], [256, 1, 1], &self.stream);
            unsafe { self.kernels.launch("gl_unpack_embedding_q4k", &cfg, &mut args)?; }
            return Ok(());
        }
        let max_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 16);
        let n_thr = m.div_ceil(4).clamp(1, max_thr);
        let fast_q4k = canon == Canonical::Q4K && h % 256 == 0;
        let deq_row = |tok: u32, out: &mut [f32]| -> Result<()> {
            let b = tok as usize * row_bytes;
            ensure!(b + row_bytes <= raw.len(), "token_embd row {tok} out of range");
            if fast_q4k {
                dequant_q4k_row_fast(&raw[b..b + row_bytes], out);
            } else {
                dequant_row(canon, &raw[b..b + row_bytes], out);
            }
            Ok(())
        };
        if m <= 16 || n_thr <= 1 {
            for (i, &tok) in tokens.iter().enumerate() {
                deq_row(tok, &mut dst[i * h..(i + 1) * h])?;
            }
        } else {
            let chunk_r = m.div_ceil(n_thr).max(1);
            let res: Result<()> = std::thread::scope(|scope| {
                let mut rest = dst;
                let mut err: Option<anyhow::Error> = None;
                let mut handles = Vec::new();
                for tid in 0..n_thr {
                    let r0 = tid * chunk_r;
                    if r0 >= m {
                        break;
                    }
                    let rc = (m - r0).min(chunk_r);
                    let (part, next) = rest.split_at_mut(rc * h);
                    rest = next;
                    let toks = &tokens[r0..r0 + rc];
                    let deq_ref = &deq_row;
                    handles.push(scope.spawn(move || -> Result<()> {
                        for (i, &tok) in toks.iter().enumerate() {
                            deq_ref(tok, &mut part[i * h..(i + 1) * h])?;
                        }
                        Ok(())
                    }));
                }
                for hnd in handles {
                    match hnd.join() {
                        Ok(Ok(())) => {}
                        Ok(Err(e)) => {
                            if err.is_none() {
                                err = Some(e);
                            }
                        }
                        Err(_) => {
                            if err.is_none() {
                                err = Some(anyhow::anyhow!("embedding dequant thread panicked"));
                            }
                        }
                    }
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            });
            res?;
        }
        self.ctx.bind()?;
        self.scratch
            .raw_emb
            .write_async(0, bytemuck::cast_slice(&self.host_emb[..m * h]), &self.stream)?;
        Ok(())
    }

    fn write_frame(&self, pos: usize, m: usize) -> Result<()> {
        let fr = [pos as i32, m as i32, 0i32, 0i32, 0, 0, 0, 0];
        self.scratch.frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)
    }

    fn write_seg_frame(&self, pos0: usize, packed_m: usize, segs: &[(usize, usize)]) -> Result<()> {
        let stab = 4 + packed_m;
        let mut fr = Vec::with_capacity(stab + 2 * segs.len());
        fr.push(pos0 as u32);
        fr.push(packed_m as u32);
        fr.push(2u32); // segmented batch mode
        fr.push(stab as u32);
        for &(_off, len) in segs {
            for lt in 0..len {
                fr.push((pos0 + lt) as u32);
            }
        }
        for &(off, len) in segs {
            fr.push(off as u32);
            fr.push(len as u32);
        }
        self.scratch.frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)
    }

    fn gl_attn_common(&self, l: usize, m: usize, split_k: i32) -> GlimmerQ4kAttnArgs {
        let cfg = &self.full_cfg;
        let sh = self.shard;
        let is_swa = cfg.is_swa[l];
        let (kv_ptr, kv_len) = if is_swa {
            (self.kv_swa.ptr(), self.swa_ring_len as i32)
        } else {
            (self.kv_glob.ptr(), self.ctx_cap as i32)
        };
        GlimmerQ4kAttnArgs {
            q: self.scratch.q_raw.ptr(),
            k_in: self.scratch.k_raw.ptr(),
            v_in: self.scratch.v_raw.ptr(),
            qk_norms: self.layers[l].qk_norms.ptr(),
            kv_cache: kv_ptr,
            part_o: self.scratch.attn_part_o.ptr(),
            part_ml: self.scratch.attn_part_ml.ptr(),
            out_bf16: self.scratch.attn_out_bf16.ptr(),
            out_q8: self.scratch.attn_out_q8.ptr(),
            out_ds: self.scratch.attn_out_ds.ptr(),
            gate: self.scratch.gate_f32.ptr(),
            frame: self.scratch.frame.ptr(),
            m: m as i32,
            n_head: sh.n_head as i32,
            n_kv: sh.n_kv as i32,
            layer_slot: if is_swa {
                (0..l).filter(|&j| cfg.is_swa[j]).count() as i32
            } else {
                (0..l).filter(|&j| !cfg.is_swa[j]).count() as i32
            },
            kv_len,
            n_swa: if is_swa { cfg.n_swa as i32 } else { 0 },
            split_k,
            flags: (u32::from(is_swa) | (u32::from(cfg.use_rope[l]) << 1)) as i32,
            eps: cfg.rms_eps,
            rope_base: cfg.rope_base,
            scale: 1.0f32 / (cfg.head_dim as f32).sqrt(),
            _pad: 0,
            q_src: 0,
            q_split: 1,
            k_split: 1,
            v_split: 1,
            gate_split: 1,
        }
    }

    /// Dedicated Q4_K M<=16 verify GEMM (`gl_gemm_q4k_m16` / tiled variant) with split-K across K.
    #[allow(clippy::too_many_arguments)]
    fn launch_gemm_m16_into_buf(
        &self,
        w: &QscLinear,
        tw: Option<&GlTiledW>,
        m: usize,
        out_ptr: u64,
        x_q8: u64,
        x_ds: u64,
        out_bf16: bool,
    ) -> Result<()> {
        launch_q4k_m16_into_impl(
            &self.kernels,
            &self.stream,
            w,
            tw,
            m,
            out_ptr,
            x_q8,
            x_ds,
            self.scratch.gemm_partials.ptr(),
            self.scratch.gemm_partials.len(),
            out_bf16,
        )?;
        Ok(())
    }

    fn launch_tiled_m1(
        &self,
        w: &QscLinear,
        tw: &GlTiledW,
        out_ptr: u64,
        x_q8: u64,
        x_ds: u64,
        out_bf16: bool,
    ) -> Result<()> {
        let n = w.rows;
        let k = w.cols;
        let tiles = n.div_ceil(64).max(1);
        let split = self.tiled_m1_split(w);
        let mut a = GlimmerGemmArgs {
            codes: tw.codes.ptr(),
            params: tw.params.ptr(),
            compact_base: tw.compact_base,
            x_q8,
            x_ds,
            out: out_ptr,
            partials: self.scratch.gemm_partials.ptr(),
            n: n as i32,
            k: k as i32,
            m: 1,
            split_k: split as i32,
            out_is_bf16: i32::from(out_bf16 && split == 1),
        };
        unsafe {
            self.kernels.launch(
                "gl_gemv_q4k_m1_tiled",
                &LaunchConfig::new([tiles as u32, split as u32, 1], [128, 1, 1], &self.stream),
                &mut a,
            )?;
        }
        if split > 1 {
            let mut ra = QscSplitKReduceArgs {
                partials: self.scratch.gemm_partials.ptr(),
                out: out_ptr,
                total_elems: n as i32,
                split_k: split as i32,
                mode: if out_bf16 { 0 } else { 1 },
                unpadded_n: 0,
                n: n as i32,
                softcap: 0.0,
            };
            unsafe {
                self.kernels.launch(
                    "qsc_splitk_reduce_f32",
                    &LaunchConfig::new([(n as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                    &mut ra,
                )?;
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_tiled_prefill(
        &self,
        w: &QscLinear,
        tw: &GlTiledW,
        m: usize,
        out_ptr: u64,
        x_q8: u64,
        x_ds: u64,
        mode: i32,
        plan_m: usize,
    ) -> Result<()> {
        let gm = (m as u32).div_ceil(128);
        let plan_gm = plan_m.div_ceil(128);
        let gn = (w.rows as u32).div_ceil(128);
        let smc = self.kernels.sm_count.max(1) as usize;
        let n_b128 = (w.cols / 128).max(1);
        let max_sk = (n_b128 / 2).clamp(1, 16);
        let tiles = plan_gm * gn as usize;
        let target = if plan_gm == 1 { smc * 2 } else { smc };
        let mut split = if tiles < target {
            target.div_ceil(tiles).clamp(1, max_sk)
        } else {
            1
        };
        if split > 1 {
            let cap_floats = self.scratch.gemm_partials.len() / 4;
            let per_split = plan_m.saturating_mul(w.rows);
            if per_split > 0 {
                split = split.min((cap_floats / per_split).max(1));
            }
        }
        let use_partials = split > 1;
        let k_out = if use_partials {
            self.scratch.gemm_partials.ptr()
        } else {
            out_ptr
        };
        let mut la = QscLinearArgs {
            codes: tw.codes.ptr(),
            params: tw.params.ptr(),
            x: x_q8,
            x_q8_ds: x_ds,
            tensor_sc: 0,
            out: k_out,
            m: m as i32,
            n: w.rows as i32,
            k: w.cols as i32,
            // Tiled prefill has a fixed Q4_K format. Negative fmt encodes
            // the compact header base without changing the QSC ABI.
            fmt: if tw.compact_base > 0 { -tw.compact_base } else { w.fmt },
            mode: mode | ((split as i32) << 8),
            softcap: 0.0,
            unpadded_n: 0,
            x_is_q8: 1,
        };
        // Keep the 128-row split heuristic above: changing it changes the
        // accumulation tree. The 64-row kernel only changes CTA ownership.
        let (kernel, grid_m) = if glimmer_use_64x128_prefill(self.kernels.sm, w.rows, m, w.cols, mode) {
            let name = if tw.compact_base > 0 { "gl_prefill_q4k_compact_64x128" } else { "gl_prefill_q4k_64x128" };
            (name, (m as u32).div_ceil(64))
        } else if gm == 1 {
            ("qsc_gemm_imma32_q4k_tiled_short_128x128", gm)
        } else {
            ("qsc_gemm_imma32_q4k_tiled_128x128", gm)
        };
        unsafe {
            self.kernels.launch(
                kernel,
                &LaunchConfig::new([grid_m, gn, split as u32], [256, 1, 1], &self.stream),
                &mut la,
            )?;
        }
        if use_partials {
            let total = m * w.rows;
            let mut ra = QscSplitKReduceArgs {
                partials: self.scratch.gemm_partials.ptr(),
                out: out_ptr,
                total_elems: total as i32,
                split_k: split as i32,
                mode,
                unpadded_n: 0,
                n: w.rows as i32,
                softcap: 0.0,
            };
            unsafe {
                self.kernels.launch(
                    "qsc_splitk_reduce_f32",
                    &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                    &mut ra,
                )?;
            }
        }
        Ok(())
    }

    fn tiled_m1_split(&self, w: &QscLinear) -> usize {
        let target = self.kernels.sm_count.max(1) as usize * 2;
        let fit = self.scratch.gemm_partials.len() / 4 / w.rows.max(1);
        target.div_ceil(w.rows.div_ceil(64).max(1)).clamp(1, (w.cols / 256).min(fit).max(1))
    }

    /// Plan the entire group before launching: if any matrix isn't tiled or the
    /// disjoint split planes don't fit, use independent projections instead.
    fn plan_group(&self, m: usize, inputs: &[(&QscLinear, Option<&GlTiledW>, u64)]) -> Option<GlimmerGemmGroup> {
        if !matches!(inputs.len(), 2 | 4) || m > GLIMMER_MAX_SMALL_M || !self.kernels.sm.has_imma_s8() {
            return None;
        }
        let scratch = &self.scratch.gemm_partials;
        let mut group = GlimmerGemmGroup::default();
        let mut offset = 0usize;
        let mut ctas = 0;
        for (i, &(w, tw, dst)) in inputs.iter().enumerate() {
            let t = tw?;
            // Separate M16 kernels so the two layouts don't each reserve
            // 15 KiB of shared memory in the same CTA.
            if m > 1 && i > 0 && (t.compact_base > 0) != (group.proj[0].compact_base > 0) {
                return None;
            }
            let split = if m == 1 {
                self.tiled_m1_split(w)
            } else {
                q4k_m16_plan(&self.kernels, w, tw, m, scratch.len())?
            };
            let out = if split == 1 {
                dst
            } else {
                let ptr = scratch.ptr() + offset as u64;
                offset += (split * m * w.rows * 4).next_multiple_of(256);
                if offset > scratch.len() {
                    return None;
                }
                ptr
            };
            group.proj[i] = GlimmerGemmArgs {
                codes: t.codes.ptr(),
                params: t.params.ptr(),
                compact_base: t.compact_base,
                x_q8: self.scratch.xn_q8.ptr(),
                x_ds: self.scratch.xn_ds.ptr(),
                out,
                partials: out,
                n: w.rows as i32,
                k: w.cols as i32,
                m: m as i32,
                split_k: split as i32,
                out_is_bf16: 0,
            };
            ctas += split * w.rows.div_ceil(64);
            group.end[i] = ctas as i32;
        }
        group.end[inputs.len()..].fill(ctas as i32);
        Some(group)
    }

    /// Return (source, split count) for each consumer. The group owns the
    /// split scratch until the last consumer (attention or SwiGLU) finishes.
    fn launch_projections<const N: usize>(
        &self,
        m: usize,
        inputs: [(&QscLinear, Option<&GlTiledW>, u64); N],
    ) -> Result<[(u64, i32); N]> {
        if let Some(mut group) = self.plan_group(m, &inputs) {
            let kernel = if m == 1 {
                "gl_group_q4k_m1"
            } else if group.proj[0].compact_base > 0 {
                "gl_group_q4k_m16_compact"
            } else {
                "gl_group_q4k_m16"
            };
            let launch = LaunchConfig::new([group.end[3] as u32, 1, 1], [128, 1, 1], &self.stream);
            unsafe { self.kernels.launch(kernel, &launch, &mut group)?; }
            Ok(std::array::from_fn(|i| (group.proj[i].out, group.proj[i].split_k)))
        } else {
            for (w, tw, out) in inputs {
                self.launch_gemv(w, tw, m, 1, out)?;
            }
            Ok(inputs.map(|(_, _, out)| (out, 1)))
        }
    }

    /// Dispatch one dense projection through tiled kernels when available (all m), else standard.
    #[allow(clippy::too_many_arguments)]
    fn launch_linear_auto(
        &self,
        w: &QscLinear,
        tw: Option<&GlTiledW>,
        m: usize,
        out_ptr: u64,
        x_bf16: u64,
        x_q8: u64,
        x_ds: u64,
        mode: i32,
        out_bf16: bool,
    ) -> Result<()> {
        let can_fast = w.canonical == Canonical::Q4K
            && (w.cols & 255) == 0
            && self.kernels.sm.has_imma_s8()
            && w.q6kp_lo2_off == 0
            && w.q4kp_lo2_off == 0;
        if let Some(t) = tw.filter(|_| can_fast) {
            if m == 1 {
                return self.launch_tiled_m1(w, t, out_ptr, x_q8, x_ds, out_bf16);
            }
            if m <= GLIMMER_MAX_SMALL_M {
                return self.launch_gemm_m16_into_buf(w, Some(t), m, out_ptr, x_q8, x_ds, out_bf16);
            }
            return self.launch_tiled_prefill(w, t, m, out_ptr, x_q8, x_ds, mode, m);
        }
        if (2..=GLIMMER_MAX_SMALL_M).contains(&m) && can_fast {
            return self.launch_gemm_m16_into_buf(w, None, m, out_ptr, x_q8, x_ds, out_bf16);
        }
        // Canonical weights (Q8_0, Q6_K, ...) never take the tiled Q4_K kernels. Their generic
        // verify GEMMs launch `rows / 64` CTAs with `split_k = 1`, which is only 32 CTAs for
        // `attn_q` at TP=2 (16 at TP=4) on an 82-SM RTX 3090. Split K instead.
        if let Some(split) = self.canonical_verify_split(w, m) {
            if w.launch_verify_splitk(
                &self.kernels,
                &self.stream,
                x_q8,
                x_ds,
                out_ptr,
                mode,
                self.scratch.gemm_partials.ptr(),
                m,
                split,
            )? {
                return Ok(());
            }
        }
        // `M == 1` on narrow sharded rows (`attn_k` / `attn_v` are 128 rows at TP=2) falls out
        // of the 2-row/warp GEMV into a sub-warp kernel with ~32 CTAs. Split K to fill a wave.
        if m == 1 && !can_fast {
            if let Some(split) = self.canonical_m1_split(w) {
                if w.try_launch_m1_splitk(
                    &self.kernels,
                    &self.stream,
                    x_bf16,
                    x_q8,
                    x_ds,
                    self.scratch.gemm_partials.ptr(),
                    split,
                )? {
                    let total = w.rows;
                    let mut ra = QscSplitKReduceArgs {
                        partials: self.scratch.gemm_partials.ptr(),
                        out: out_ptr,
                        total_elems: total as i32,
                        split_k: split as i32,
                        mode,
                        unpadded_n: 0,
                        n: w.rows as i32,
                        softcap: 0.0,
                    };
                    unsafe {
                        self.kernels.launch(
                            "qsc_splitk_reduce_f32",
                            &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream),
                            &mut ra,
                        )?;
                    }
                    return Ok(());
                }
            }
        }
        // Canonical prefill (`m > 16`): mirror the tiled path's Split-K plan so a short prompt
        // does not launch 1-CTA `attn_k`/`attn_v` or 16-CTA `attn_q` grids.
        if m > GLIMMER_MAX_SMALL_M && !can_fast {
            if let Some(split) = self.canonical_prefill_split(w, m) {
                if w.try_launch_prefill_splitk(
                    &self.kernels,
                    &self.stream,
                    x_q8,
                    x_ds,
                    out_ptr,
                    m,
                    mode,
                    self.scratch.gemm_partials.ptr(),
                    self.scratch.gemm_partials.len(),
                    split,
                )? {
                    return Ok(());
                }
            }
        }
        w.launch_prequant(
            &self.kernels,
            &self.stream,
            x_bf16,
            x_q8,
            x_ds,
            out_ptr,
            m,
            mode,
            0.0,
            0,
        )
    }

    fn env_off(name: &str) -> bool {
        std::env::var(name).is_ok_and(|v| v == "0" || v.eq_ignore_ascii_case("false"))
    }

    /// Split-K plan for the canonical (non-tiled) `2 <= m <= 16` verify GEMM.
    fn canonical_verify_split(&self, w: &QscLinear, m: usize) -> Option<usize> {
        if !(2..=GLIMMER_MAX_SMALL_M).contains(&m) || Self::env_off("LUNATIC_GLIMMER_VERIFY_SPLIT") {
            return None;
        }
        if w.rows == 0 || w.cols < 128 || w.q6kp_lo2_off != 0 || w.q4kp_lo2_off != 0 {
            return None;
        }
        if !self.kernels.sm.has_imma_s8() {
            return None;
        }
        // Keep the wide projections on the split-free kernel. Besides being the better
        // choice at these shapes, the split-free `BK=256` accumulation tree is what the
        // `M=1` decode and the tree verifier both reproduce on `Q8_0` (16/16 exact argmax
        // on the RTX 3090 check); splitting the 4,992 / 6,656 / 9,984-row matrices flips
        // near-tie argmaxes for a negligible gain.
        if m >= 5 && w.rows > 4096 {
            return None;
        }
        w.verify_splitk_kernel(m)?;
        let base = w.rows.div_ceil(64).max(1);
        let smc = self.kernels.sm_count.max(1) as usize;
        // Measured on RTX 3090 (`82` SMs). Splitting wins only when the split-free grid is small:
        // `m >= 9` below one CTA/SM (`attn_q` 32 CTAs 2.1×, TP=4 16 CTAs 3.4×, `attn_k` 2 CTAs
        // 3.5×); `m = 5..8` only below a quarter wave (`attn_q` 2048 rows is neutral at 0.94×);
        // `m <= 4` (2-row/warp GEMV base) only on the narrow `attn_k` / `attn_v` shards.
        // At or above a full wave the extra planes and the reduce cost more than the parallelism
        // (`6656` / `9984` row matrices lose 20–35%).
        let max_base = match m {
            // `qsc_gemv_*_m4`: fast sub-warp GEMV; only the tiny K/V shards benefit.
            0..=4 => 4,
            // `qsc_gemv_q8_m8_coal` base: at `m = 5` only the Q/K/V shards improve, while
            // at `m = 6..8` the coalesced-GEMV grid is wide enough that the tensor-core
            // split kernel also wins on the 4,992 / 6,656-row projections.
            5 => (smc / 4).max(4),
            6..=8 => smc * 3 / 2,
            // `qsc_gemm_imma32_q8_m16_tc` base (BK=256): splitting only pays while the
            // split-free grid is under ~1.5 waves; the 9,984-row FFN gate/up matrices stay out.
            _ => smc * 3 / 2,
        };
        if base > max_base {
            return None;
        }
        let target = smc * 3 / 2;
        let n_ksteps = w.cols / 128;
        let cap = (self.scratch.gemm_partials.len() / 4) / (m * w.rows).max(1);
        let split = target.div_ceil(base).clamp(2, n_ksteps.min(cap).min(32));
        (split > 1).then_some(split)
    }

    /// Split-K plan for narrow `M == 1` canonical rows (the sub-warp GEMV fallback).
    fn canonical_m1_split(&self, w: &QscLinear) -> Option<usize> {
        if Self::env_off("LUNATIC_GLIMMER_M1_SPLIT") {
            return None;
        }
        if w.rows == 0 || w.rows > 256 || w.cols < 1024 || w.q6kp_lo2_off != 0 || w.q4kp_lo2_off != 0 {
            return None;
        }
        if !self.kernels.sm.has_imma_s8() {
            return None;
        }
        let cap = (self.scratch.gemm_partials.len() / 4) / w.rows.max(1);
        // Measured on RTX 3090: the 128-row K/V shards want 4 planes (128 CTAs);
        // 256 rows want 8 (512 CTAs) over the 2-row/warp GEMV. The generic
        // `sm_count / rows` formula lands on 2-3 planes and is slower than the base.
        let split = if w.rows <= 128 { 4 } else { 8 };
        let n_b32 = w.cols / 32;
        let split = split.clamp(2, n_b32.min(cap).min(32));
        (split > 1).then_some(split)
    }

    /// Split-K plan for canonical prefill (`m > 16`), mirroring `launch_tiled_prefill`.
    fn canonical_prefill_split(&self, w: &QscLinear, m: usize) -> Option<usize> {
        if m <= GLIMMER_MAX_SMALL_M || Self::env_off("LUNATIC_GLIMMER_PREFILL_SPLIT") {
            return None;
        }
        if w.rows == 0 || w.cols < 128 || w.q6kp_lo2_off != 0 || w.q4kp_lo2_off != 0 {
            return None;
        }
        if !self.kernels.sm.has_imma_s8() {
            return None;
        }
        let gn = w.rows.div_ceil(128).max(1);
        let gm = m.div_ceil(128).max(1);
        let smc = self.kernels.sm_count.max(1) as usize;
        let tiles = gn * gm;
        let target = if gm == 1 { smc * 2 } else { smc };
        if tiles >= target {
            return None;
        }
        let max_sk = ((w.cols / 128).max(1) / 2).clamp(1, 8);
        let cap = (self.scratch.gemm_partials.len() / 4) / (m * w.rows).max(1);
        let split = target.div_ceil(tiles).clamp(2, max_sk.min(cap).max(1));
        (split > 1).then_some(split)
    }

    fn launch_gemv(
        &self,
        w: &QscLinear,
        tw: Option<&GlTiledW>,
        m: usize,
        mode: i32,
        out_ptr: u64,
    ) -> Result<()> {
        self.launch_linear_auto(
            w,
            tw,
            m,
            out_ptr,
            self.scratch.xn_bf16.ptr(),
            self.scratch.xn_q8.ptr(),
            self.scratch.xn_ds.ptr(),
            mode,
            false,
        )
    }

    /// Wo and FFN-down both project into disjoint token rows. On long TP
    /// prefills, start moving each slice while the next slice computes.
    fn project_residual(&self, m: usize, l: usize, is_ffn: bool, capture_taps: bool) -> Result<()> {
        let lw = &self.layers[l];
        let tl = lw.tiled.as_ref();
        let s = &self.scratch;
        let (w, tw, x_bf16, x_q8, x_ds) = if is_ffn {
            (&lw.wff_down, tl.and_then(|t| t.wff_down.as_ref()),
                s.ff_bf16.ptr(), s.ff_q8.ptr(), s.ff_ds.ptr())
        } else {
            (&lw.wo, tl.and_then(|t| t.wo.as_ref()),
                s.attn_out_bf16.ptr(), s.attn_out_q8.ptr(), s.attn_out_ds.ptr())
        };
        let sync_idx = (2 * l + is_ffn as usize) as i32;
        let post = |start, rows| self.launch_sublayer_post(start, rows, l, is_ffn, capture_taps, false);
        let y = self.scratch.y_f32.ptr();
        let Some(ep) = &self.tp else {
            // For a two-plane projection the post-norm kernel can add both
            // FP32 inputs directly. No intermediate reduction or copy to y.
            if let Some(t) = tw.filter(|_| w.rows == 6656
                && q4k_m16_plan(&self.kernels, w, tw, m, s.gemm_partials.len()) == Some(2))
            {
                let mut ga = GlimmerGemmArgs {
                    codes: t.codes.ptr(), params: t.params.ptr(), x_q8, x_ds,
                    out: y, partials: s.gemm_partials.ptr(),
                    n: w.rows as i32, k: w.cols as i32, m: m as i32,
                    split_k: 2, out_is_bf16: 0, compact_base: t.compact_base,
                };
                let cfg = LaunchConfig::new([w.rows.div_ceil(64) as u32, 2, 1], [128, 1, 1], &self.stream);
                let kernel = if t.compact_base > 0 { "gl_gemm_q4k_m16_compact" } else { "gl_gemm_q4k_m16_tiled4" };
                unsafe { self.kernels.launch(kernel, &cfg, &mut ga)?; }
                return self.launch_sublayer_post(0, m, l, is_ffn, capture_taps, true);
            }
            self.launch_linear_auto(w, tw, m, y, x_bf16, x_q8, x_ds, 1, false)?;
            return post(0, m);
        };
        let local = self.scratch.y_bf16.ptr();
        let h = self.full_cfg.n_embd as usize;
        // All ranks must agree on the boundaries and slot sequence, even
        // with unequal FFN shards. TP2 benefits from wider GEMMs on short
        // chunks. Never change a BF16 collective to FP8 (or vice versa).
        let waves = if ep.n_ranks == 2 && m < 448 { 2 } else { MAX_DMA_WAVES };
        let tiles = m / 64;
        let pipe = self.pipeline.as_ref().filter(|_| {
            m >= PIPELINE_MIN_ROWS
                && h % 32 == 0
                && m * h * 2 <= ep.dma_slot_bytes
                && (tiles / waves) * 64 * h * 2 >= ep.dma_min_bytes
                && ep.syncs_per_step > (2 * self.layers.len() * waves) as i32
        });
        let Some(pipe) = pipe else {
            self.launch_linear_auto(w, tw, m, local, x_bf16, x_q8, x_ds, 0, true)?;
            ep.allreduce_bf16(&self.kernels, &self.stream, sync_idx, local, y, m, h)?;
            return post(0, m);
        };

        // Only communication geometry must agree across ranks. When a rank
        // doesn't have tiled weights it may still send slices of a full GEMM.
        let tiled = tw.filter(|_| self.kernels.sm.has_imma_s8());
        if tiled.is_none() {
            self.launch_linear_auto(w, tw, m, local, x_bf16, x_q8, x_ds, 0, true)?;
        }
        let mut start = 0;
        let tail = (waves - 1) * tiles / waves * 64;
        for wave in 0..waves {
            let end = if wave + 1 == waves { m } else { (wave + 1) * tiles / waves * 64 };
            let rows = end - start;
            let partial = local + (start * h * 2) as u64;
            if let Some(t) = tiled {
                // Preserve the unsliced reduction tree, including partials capacity.
                let x_off = start * w.cols;
                self.launch_tiled_prefill(
                    w, t, rows, partial, x_q8 + x_off as u64,
                    x_ds + (x_off / 16 * 8) as u64, 0, m,
                )?;
            }
            pipe.projected.record(&self.stream)?;
            pipe.projected.wait_on(&pipe.tx)?;
            // Number waves consecutively so the next projection's TX never
            // overwrites the last slot still being read by a slower peer.
            let seq = sync_idx * waves as i32 + wave as i32;
            ensure!(ep.try_dma_allreduce(
                &self.kernels, &pipe.tx, seq, partial, y + (start * h * 4) as u64,
                rows, h, Some(pipe),
            )?, "invalid Glimmer prefill DMA wave");
            if end == tail {
                pipe.prefix_ready.record(&pipe.rx)?;
            }
            start = end;
        }
        // Normalize the first rows while the final peer reads are in flight.
        pipe.tail_ready.record(&pipe.rx)?;
        pipe.prefix_ready.wait_on(&self.stream)?;
        post(0, tail)?;
        pipe.tail_ready.wait_on(&self.stream)?;
        post(tail, m - tail)
    }

    fn launch_sublayer_post(
        &self,
        start: usize,
        m: usize,
        l: usize,
        is_ffn: bool,
        capture_taps: bool,
        merge_pair: bool,
    ) -> Result<()> {
        let lw = &self.layers[l];
        let h = self.full_cfg.n_embd as usize;
        let (post_w, next_w) = if is_ffn {
            let next = if l + 1 < self.layers.len() {
                self.layers[l + 1].attn_norm.ptr()
            } else {
                self.out_norm.ptr()
            };
            (lw.post_ffn_norm.ptr(), next)
        } else {
            (lw.post_attn_norm.ptr(), lw.ffn_norm.ptr())
        };
        let mut tap_ptr = 0u64;
        let mut tap_col = 0i32;
        if is_ffn && capture_taps && self.tap_buf != 0 {
            if let Some(ti) = self.tap_layers.iter().position(|&tl| tl == l + 1) {
                tap_ptr = self.tap_buf;
                tap_col = (ti * h) as i32;
            }
        }
        let off = (start * h) as u64;
        if tap_ptr != 0 {
            tap_ptr += off * self.tap_n_taps as u64 * 2;
        }
        let mut pa = GlimmerPostArgs {
            sub_in: if merge_pair { self.scratch.gemm_partials.ptr() } else { self.scratch.y_f32.ptr() + off * 4 },
            h: self.scratch.h.ptr() + off * 4,
            post_norm_w: post_w,
            pre_norm_w: next_w,
            out_bf16: self.scratch.xn_bf16.ptr() + off * 2,
            out_q8: self.scratch.xn_q8.ptr() + off,
            out_ds: self.scratch.xn_ds.ptr() + off / 16 * 8,
            tap_out: tap_ptr,
            m: m as i32,
            dim: h as i32,
            flags: 0,
            tap_col_off: tap_col,
            tap_row_stride: (self.tap_n_taps * h) as i32,
            eps_post: self.full_cfg.post_norm_eps,
            eps_pre: self.full_cfg.rms_eps,
            _pad: 0,
        };
        let use_pdl = m <= 4;
        let tpb = if h == 6656 { 512u32 } else { 256u32 };
        unsafe {
            self.kernels.launch(
                if merge_pair { "gl_post_norm_pair_q8" } else { "gl_post_norm_res_pre_norm_q8" },
                &pdl_cfg([m as u32, 1, 1], [tpb, 1, 1], &self.stream, use_pdl),
                &mut pa,
            )
        }
    }

    /// Launch one full trunk forward (`m` tokens starting at `frame[0]`) and head.
    pub fn launch_trunk(&self, m: usize, head: GlimmerHead, capture_taps: bool) -> Result<()> {
        self.launch_trunk_mm(m, head, capture_taps, &[])
    }

    pub fn launch_trunk_mm(
        &self,
        m: usize,
        head: GlimmerHead,
        capture_taps: bool,
        mm_overrides: &[(usize, &[f32])],
    ) -> Result<()> {
        self.launch_trunk_inner(m, head, capture_taps, mm_overrides, None)
    }

    fn launch_trunk_inner(
        &self,
        m: usize,
        head: GlimmerHead,
        capture_taps: bool,
        mm_overrides: &[(usize, &[f32])],
        seg_info: Option<(usize, usize)>,
    ) -> Result<()> {
        ensure!(m >= 1 && m <= self.chunk, "launch_trunk m={m} out of 1..={}", self.chunk);
        let cfg = &self.full_cfg;
        let sh = self.shard;
        let h = cfg.n_embd as usize;
        let use_pdl = m <= 4;

        if let Some(ep) = &self.tp {
            ep.begin_step(&self.kernels, &self.stream)?;
        }

        // 1. Embedding unweighted RMSNorm -> h, pre-attn RMSNorm -> xn q8
        {
            let mut ea = GlimmerEmbArgs {
                raw_emb: self.scratch.raw_emb.ptr(),
                h: self.scratch.h.ptr(),
                pre_norm_w: self.layers[0].attn_norm.ptr(),
                out_bf16: self.scratch.xn_bf16.ptr(),
                out_q8: self.scratch.xn_q8.ptr(),
                out_ds: self.scratch.xn_ds.ptr(),
                m: m as i32,
                dim: h as i32,
                eps: cfg.rms_eps,
                _pad: 0,
            };
            let tpb = if h == 6656 { 512u32 } else { 256u32 };
            unsafe {
                self.kernels.launch(
                    "gl_emb_norm_q8",
                    &pdl_cfg([m as u32, 1, 1], [tpb, 1, 1], &self.stream, use_pdl),
                    &mut ea,
                )?;
            }
            // 1b. Multimodal image spans: `EncodedImage` rows already hold `perception_emb_norm`
            // features, so write them directly into `h` (skipping `embed_norm`) and run `blk.0.attn_norm`.
            for &(row_off, img_f32) in mm_overrides {
                let span_m = img_f32.len() / h;
                if span_m == 0 {
                    continue;
                }
                self.scratch
                    .h
                    .write_async(row_off * h * 4, bytemuck::cast_slice(img_f32), &self.stream)?;
                let mut mm_emb = crate::params::GlimmerElemArgs {
                    tokens: 0,
                    embed_w: 0,
                    h: self.scratch.h.ptr() + (row_off * h * 4) as u64,
                    sub_in: 0,
                    post_norm_w: 0,
                    pre_norm_w: self.layers[0].attn_norm.ptr(),
                    taps_bf16: 0,
                    out_bf16: self.scratch.xn_bf16.ptr() + (row_off * h * 2) as u64,
                    out_q8: self.scratch.xn_q8.ptr() + (row_off * h) as u64,
                    out_ds: self.scratch.xn_ds.ptr() + (row_off * (h / 16) * 8) as u64,
                    m: span_m as i32,
                    dim: h as i32,
                    tap_or_flags: -1,
                    n_taps: 0,
                    post_eps: cfg.post_norm_eps,
                    pre_eps: cfg.rms_eps,
                };
                unsafe {
                    self.kernels.launch(
                        "gl_prenorm_from_h_q8",
                        &pdl_cfg([span_m as u32, 1, 1], [tpb, 1, 1], &self.stream, use_pdl),
                        &mut mm_emb,
                    )?;
                }
            }
        }

        for l in 0..self.layers.len() {
            let lw = &self.layers[l];
            // 2. Q, Gate, K, V projections (split-K reductions folded into qk_norm / attention gate)
            let tl = lw.tiled.as_ref();
            let inputs = [
                (&lw.wq, tl.and_then(|t| t.wq.as_ref()), self.scratch.q_raw.ptr()),
                (&lw.wgate, tl.and_then(|t| t.wgate.as_ref()), self.scratch.gate_f32.ptr()),
                (&lw.wk, tl.and_then(|t| t.wk.as_ref()), self.scratch.k_raw.ptr()),
                (&lw.wv, tl.and_then(|t| t.wv.as_ref()), self.scratch.v_raw.ptr()),
            ];
            let split_k = if seg_info.is_some() {
                1
            } else if m == 1 {
                32
            } else if m <= GLIMMER_MAX_SMALL_M {
                16
            } else {
                1
            };
            let mut aa = self.gl_attn_common(l, m, split_k);
            let [q, gate, k, v] = self.launch_projections(m, inputs)?;
            (aa.q_src, aa.q_split) = q;
            (aa.gate, aa.gate_split) = gate;
            (aa.k_in, aa.k_split) = k;
            (aa.v_in, aa.v_split) = v;

            // 3–4. Normalize/store QKV and attend before Wo reuses gemm_partials.
            unsafe {
                self.kernels.launch(
                    "gl_q4k_qk_norm_rope_kv",
                    &pdl_cfg([(sh.n_head + sh.n_kv) as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl),
                    &mut aa,
                )?;
                if let Some((n_segs, max_seg_len)) = seg_info {
                    let toks_per_cta = (128 / sh.gqa).max(1);
                    self.kernels.launch(
                        "gl_q4k_attn_prefill_tc",
                        &LaunchConfig::new(
                            [max_seg_len.div_ceil(toks_per_cta) as u32, sh.n_kv as u32, n_segs as u32],
                            [256, 1, 1],
                            &self.stream,
                        ),
                        &mut aa,
                    )?;
                } else if m == 1 {
                    self.kernels.launch(
                        "gl_attn_decode_gqa",
                        &pdl_cfg([sh.n_kv as u32, split_k as u32, 1], [sh.gqa.max(8) as u32 * 32, 1, 1], &self.stream, true),
                        &mut aa,
                    )?;
                } else {
                    let toks_per_cta = (128 / sh.gqa).max(1);
                    self.kernels.launch(
                        "gl_q4k_attn_prefill_tc",
                        &LaunchConfig::new(
                            [m.div_ceil(toks_per_cta) as u32, sh.n_kv as u32, split_k as u32],
                            [256, 1, 1],
                            &self.stream,
                        ),
                        &mut aa,
                    )?;
                }
                if split_k > 1 {
                    self.kernels.launch(
                        if split_k == 16 && aa.gate_split == 2 {
                            "gl_attn_merge16_gate2_q8"
                        } else {
                            "gl_q4k_attn_reduce_gate_q8"
                        },
                        &pdl_cfg([sh.n_head as u32, m as u32, 1], [128, 1, 1], &self.stream, use_pdl),
                        &mut aa,
                    )?;
                }
            }

            // 5. Output projection Wo + post-attn norm/residual/pre-norm (+ TP allreduce)
            self.project_residual(m, l, false, false)?;

            // 6. FFN gate/up + SwiGLU
            {
                let [(gate, split_k), (up, up_split)] = self.launch_projections(m, [
                    (&lw.wff_gate, tl.and_then(|t| t.wff_gate.as_ref()), self.scratch.ff_gate.ptr()),
                    (&lw.wff_up, tl.and_then(|t| t.wff_up.as_ref()), self.scratch.ff_up.ptr()),
                ])?;
                ensure!(split_k == up_split, "Glimmer FFN gate/up split mismatch");
                let mut sw = GlimmerSwigluArgs {
                    gate,
                    up,
                    split_k,
                    out_bf16: self.scratch.ff_bf16.ptr(),
                    out_q8: self.scratch.ff_q8.ptr(),
                    out_ds: self.scratch.ff_ds.ptr(),
                    dim: sh.n_ff as i32,
                };
                unsafe {
                    self.kernels.launch(
                        "gl_q4k_swiglu_q8",
                        &pdl_cfg(
                            [((sh.n_ff / 256).max(1)) as u32, m as u32, 1],
                            [256, 1, 1],
                            &self.stream,
                            use_pdl,
                        ),
                        &mut sw,
                    )?;
                }
            }

            // 7. FFN down + post-ffn norm/residual/pre-norm (+ optional DFlash tap + TP allreduce)
            self.project_residual(m, l, true, capture_taps)?;
        }

        // 8. LM head + optional argmax
        self.launch_head(m, head)?;
        Ok(())
    }

    fn launch_head(&self, m: usize, head: GlimmerHead) -> Result<()> {
        let (row_off, rows, want_argmax, write_logits) = match head {
            GlimmerHead::Skip => return Ok(()),
            GlimmerHead::LastArgmax => (m - 1, 1usize, true, true),
            GlimmerHead::AllArgmax => (0, m, true, true),
            GlimmerHead::LastLogits => (m - 1, 1, false, true),
            GlimmerHead::AllLogits => (0, m, false, true),
        };
        let h = self.full_cfg.n_embd as usize;
        let x_bf16 = self.scratch.xn_bf16.ptr() + (row_off * h * 2) as u64;
        let x_q8 = self.scratch.xn_q8.ptr() + (row_off * h) as u64;
        let x_ds = self.scratch.xn_ds.ptr() + (row_off * (h / 16) * 8) as u64;
        if write_logits {
            self.launch_linear_auto(
                &self.w_output,
                self.tiled_output.as_ref(),
                rows,
                self.scratch.logits.ptr(),
                x_bf16,
                x_q8,
                x_ds,
                1,
                false,
            )?;
        }
        if !want_argmax {
            return Ok(());
        }
        if let Some(ep) = &self.tp {
            let num_parts = 64.min(self.shard.local_vocab.max(1)) as i32;
            let mut aa = Q4ArgmaxArgs {
                logits: self.scratch.logits.ptr(),
                part_vals: self.scratch.arg_part_vals.ptr(),
                part_idxs: self.scratch.arg_part_idxs.ptr(),
                out_toks: self.scratch.argmax.ptr(),
                m: rows as i32,
                vocab: self.shard.local_vocab as i32,
                num_parts,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch(
                    "q4_argmax_stage1",
                    &pdl_cfg([num_parts as u32, rows as u32, 1], [256, 1, 1], &self.stream, rows <= 4),
                    &mut aa,
                )?;
            }
            ep.vocab_argmax_parts(
                &self.kernels,
                &self.stream,
                ep.syncs_per_step - 1,
                self.scratch.arg_part_vals.ptr(),
                self.scratch.arg_part_idxs.ptr(),
                self.scratch.argmax.ptr(),
                rows,
                num_parts as usize,
                self.shard.local_vocab,
                self.shard.vocab_offset,
                self.full_cfg.vocab_size as usize,
            )
        } else {
            let num_parts = 64.min(self.shard.local_vocab.max(1)) as i32;
            let mut aa = Q4ArgmaxArgs {
                logits: self.scratch.logits.ptr(),
                part_vals: self.scratch.arg_part_vals.ptr(),
                part_idxs: self.scratch.arg_part_idxs.ptr(),
                out_toks: self.scratch.argmax.ptr(),
                m: rows as i32,
                vocab: self.shard.local_vocab as i32,
                num_parts,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch(
                    "q4_argmax_stage1",
                    &pdl_cfg([num_parts as u32, rows as u32, 1], [256, 1, 1], &self.stream, rows <= 4),
                    &mut aa,
                )?;
                self.kernels.launch(
                    "q4_argmax_stage2",
                    &pdl_cfg([1, rows as u32, 1], [64, 1, 1], &self.stream, rows <= 4),
                    &mut aa,
                )?;
            }
            Ok(())
        }
    }

    pub fn read_argmax(&self, rows: usize) -> Result<Vec<u32>> {
        self.ctx.bind()?;
        let mut out = vec![0i32; rows];
        self.scratch.argmax.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out.into_iter().map(|x| x as u32).collect())
    }

    pub fn read_local_logits(&self, rows: usize) -> Result<Vec<f32>> {
        self.ctx.bind()?;
        let mut out = vec![0.0f32; rows * self.shard.local_vocab];
        self.scratch.logits.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Scale + softcap `[rows, local_vocab]` in `self.scratch.logits` in place on GPU.
    pub fn scale_softcap_local_logits(&self, rows: usize) -> Result<()> {
        let vocab = self.shard.local_vocab;
        let total_elems = rows * vocab;
        let gx = (total_elems as u32).div_ceil(1024).max(1);
        let mut ha = GlimmerHeadArgs {
            logits: self.scratch.logits.ptr(),
            part_vals: 0,
            part_idxs: 0,
            out_ids: 0,
            m: rows as i32,
            vocab: vocab as i32,
            num_parts: 0,
            apply_in_place: 2,
            logit_scale: self.full_cfg.logit_scale,
            softcap: self.full_cfg.final_logit_softcapping,
        };
        unsafe {
            self.kernels.launch(
                "gl_logit_softcap_argmax",
                &pdl_cfg([gx, 1, 1], [256, 1, 1], &self.stream, false),
                &mut ha,
            )
        }
    }

    /// Sample `rows` already-scaled/softcapped full-vocab logits rows on GPU (`logits_ptr` is `[rows, vocab]` f32).
    /// When `tree` is `Some(parents)`, each node receives `inkling_sample_seed(base_seed, start_out_idx + depth(node))`
    /// so seeded `T > 0` tree verification matches non-speculative decoding depth-for-depth.
    #[allow(clippy::too_many_arguments)]
    pub fn sample_scaled_logits_gpu(
        &self,
        logits_ptr: u64,
        vocab: usize,
        rows: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
        tree: Option<&[u32; 16]>,
    ) -> Result<Vec<u32>> {
        ensure!((1..=GLIMMER_MAX_SMALL_M).contains(&rows), "sample_scaled_logits_gpu rows={rows} out of range");
        self.ctx.bind()?;
        let row_param = [cfg.temp, cfg.top_p, cfg.min_p, clamp_gpu_sample_top_k_f32(cfg.top_k)];
        let mut params = [[0.0f32; 4]; GLIMMER_MAX_SMALL_M];
        for p in &mut params[..rows] {
            *p = row_param;
        }
        let mut depths = [0usize; GLIMMER_MAX_SMALL_M];
        if let Some(parents) = tree {
            for i in 1..rows {
                let p = parents[i] as usize;
                ensure!(p < i, "invalid draft parent {p} for node {i}");
                depths[i] = depths[p] + 1;
            }
        } else {
            for (i, d) in depths[..rows].iter_mut().enumerate() {
                *d = i;
            }
        }
        let mut seeds = [0u64; GLIMMER_MAX_SMALL_M];
        for i in 0..rows {
            seeds[i] = inkling_sample_seed(base_seed, start_out_idx + depths[i]);
        }
        self.scratch
            .sample_temps
            .write_async(0, bytemuck::cast_slice(&params[..rows]), &self.stream)?;
        self.scratch
            .sample_seeds
            .write_async(0, bytemuck::cast_slice(&seeds[..rows]), &self.stream)?;
        let mut sa = Ink2VocabRedArgs {
            logits: logits_ptr,
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: self.scratch.sample_ids.ptr(),
            temp_ptr: self.scratch.sample_temps.ptr(),
            rng_ptr: self.scratch.sample_seeds.ptr(),
            rows: rows as i32,
            vocab_size: vocab as i32,
            unpadded_vocab: vocab as i32,
            num_parts: 0,
        };
        unsafe {
            self.kernels.launch(
                "ink2_sample_rows_f32",
                &LaunchConfig::new([rows as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut sa,
            )?;
        }
        self.stream.synchronize()?;
        let mut out_i32 = [0i32; GLIMMER_MAX_SMALL_M];
        self.scratch
            .sample_ids
            .read(0, bytemuck::cast_slice_mut(&mut out_i32[..rows]))?;
        Ok(out_i32[..rows].iter().map(|&v| v as u32).collect())
    }

    /// Apply `logit_scale` + `final_logit_softcapping` in place and sample `rows` rows on GPU (TP=1 only).
    pub fn sample_logits_rows_gpu(
        &self,
        rows: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
        tree: Option<&[u32; 16]>,
    ) -> Result<Vec<u32>> {
        ensure!(self.tp.is_none(), "GlimmerRank GPU row sampling requires TP=1");
        self.ctx.bind()?;
        self.scale_softcap_local_logits(rows)?;
        self.sample_scaled_logits_gpu(
            self.scratch.logits.ptr(),
            self.shard.local_vocab,
            rows,
            cfg,
            base_seed,
            start_out_idx,
            tree,
        )
    }

    /// Single-token decode (greedy argmax or logits).
    pub fn step_m1(&mut self, tok: u32, pos: usize, head: GlimmerHead) -> Result<()> {
        ensure!(pos < self.ctx_cap, "pos {pos} exceeds ctx {}", self.ctx_cap);
        self.ctx.bind()?;
        self.upload_embeds(&[tok])?;
        self.write_frame(pos, 1)?;
        let want_graph = !self.no_graph && head == GlimmerHead::LastArgmax;
        if want_graph {
            if let Some(exec) = self.graph_m1.as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.m1_warmed {
                self.launch_trunk(1, head, false)?;
                self.m1_warmed = true;
            } else {
                self.graph_m1 = try_capture_graph(&self.stream, || self.launch_trunk(1, head, false))?;
            }
        } else if !self.no_graph && head == GlimmerHead::LastLogits {
            let gkey = 1usize | (1usize << 9);
            if let Some(exec) = self.graph_verify.get(&gkey) {
                exec.launch(&self.stream)?;
            } else if !self.verify_warmed.get(&gkey).copied().unwrap_or(false) {
                self.launch_trunk(1, head, false)?;
                self.verify_warmed.insert(gkey, true);
            } else if let Some(e) = try_capture_graph(&self.stream, || self.launch_trunk(1, head, false))? {
                self.graph_verify.insert(gkey, e);
            } else {
                self.no_graph = true;
            }
        } else {
            self.launch_trunk(1, head, false)?;
        }
        self.stream.synchronize()?;
        Ok(())
    }

    /// Verify a block of `toks` (2..=16) starting at `pos`, returning argmax predictions for every row.
    pub fn verify_block(&mut self, toks: &[u32], pos: usize, capture_taps: bool) -> Result<Vec<u32>> {
        self.verify_rows(toks, pos, capture_taps, None)
    }

    fn verify_rows_head(
        &mut self,
        toks: &[u32],
        pos: usize,
        capture_taps: bool,
        tree: Option<&[u32; 16]>,
        head: GlimmerHead,
    ) -> Result<()> {
        let m = toks.len();
        ensure!((2..=GLIMMER_MAX_SMALL_M).contains(&m), "verify_block m={m} out of 2..={GLIMMER_MAX_SMALL_M}");
        ensure!(pos + m <= self.ctx_cap, "verify_block exceeds ctx");
        self.ctx.bind()?;
        self.upload_embeds(toks)?;
        if let Some(parents) = tree {
            let mut fr = [0u32; 19];
            fr[..4].copy_from_slice(&[pos as u32, m as u32, 1, 1]);
            for i in 1..m {
                let parent = parents[i] as usize;
                ensure!(parent < i, "invalid draft parent {parent} for node {i}");
                fr[3 + i] = fr[3 + parent] | (1 << i);
            }
            self.scratch.frame.write_async(0, bytemuck::cast_slice(&fr), &self.stream)?;
        } else {
            self.write_frame(pos, m)?;
        }
        let want_graph = !self.no_graph;
        let is_logits = usize::from(head == GlimmerHead::AllLogits);
        let gkey = m | (usize::from(capture_taps) << 8) | (is_logits << 9);
        if want_graph {
            if let Some(exec) = self.graph_verify.get(&gkey) {
                exec.launch(&self.stream)?;
            } else if !self.verify_warmed.get(&gkey).copied().unwrap_or(false) {
                self.launch_trunk(m, head, capture_taps)?;
                self.verify_warmed.insert(gkey, true);
            } else {
                let exec = try_capture_graph(&self.stream, || {
                    self.launch_trunk(m, head, capture_taps)
                })?;
                if let Some(e) = exec {
                    self.graph_verify.insert(gkey, e);
                } else {
                    self.no_graph = true;
                }
            }
        } else {
            self.launch_trunk(m, head, capture_taps)?;
        }
        Ok(())
    }

    fn verify_rows(&mut self, toks: &[u32], pos: usize, capture_taps: bool, tree: Option<&[u32; 16]>) -> Result<Vec<u32>> {
        self.verify_rows_head(toks, pos, capture_taps, tree, GlimmerHead::AllArgmax)?;
        self.stream.synchronize()?;
        self.read_argmax(toks.len())
    }

    fn verify_rows_sampled(
        &mut self,
        toks: &[u32],
        pos: usize,
        capture_taps: bool,
        tree: Option<&[u32; 16]>,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
    ) -> Result<Vec<u32>> {
        self.verify_rows_head(toks, pos, capture_taps, tree, GlimmerHead::AllLogits)?;
        self.sample_logits_rows_gpu(toks.len(), cfg, base_seed, start_out_idx, tree)
    }

    fn verify_rows_scaled_to_host(
        &mut self,
        toks: &[u32],
        pos: usize,
        capture_taps: bool,
        tree: Option<&[u32; 16]>,
        dst_host_ptr: *mut u8,
    ) -> Result<()> {
        let m = toks.len();
        self.verify_rows_head(toks, pos, capture_taps, tree, GlimmerHead::AllLogits)?;
        self.scale_softcap_local_logits(m)?;
        let bytes = m * self.shard.local_vocab * 4;
        unsafe {
            crate::runtime::copy_dtoh_raw_async(dst_host_ptr, self.scratch.logits.ptr(), bytes, &self.stream)?;
        }
        self.stream.synchronize()?;
        Ok(())
    }

    fn compact_path(&self, pos: usize, path: &[usize]) -> Result<()> {
        if path.iter().copied().eq(0..path.len()) { return Ok(()); }
        // Path rows are strictly increasing. Pack the gather map into one
        // kernel argument; KV (including the SWA ring) and taps move together.
        let mut packed = 0u64;
        for (r, &src) in path.iter().enumerate() {
            packed |= (src as u64) << (4 * r);
        }
        let tap_stride = self.tap_n_taps * self.full_cfg.n_embd as usize / 8;
        let mut args = crate::params::AsrOpArgs {
            b0: self.kv_swa.ptr(), b1: self.kv_glob.ptr(), b2: self.tap_buf,
            b3: packed, b4: self.shard.n_kv as u64, b5: tap_stride as u64,
            a0: pos as u32, a1: path.len() as u32,
            a2: self.full_cfg.n_swa_layers() as u32, a3: self.full_cfg.n_layer,
            a4: self.swa_ring_len as u32, a5: self.ctx_cap as u32,
            ..Default::default()
        };
        let grid = args.a3 * self.shard.n_kv as u32 + tap_stride.div_ceil(32) as u32;
        unsafe {
            self.kernels.launch("gl_commit_path", &LaunchConfig::new([grid, 1, 1], [512, 1, 1], &self.stream), &mut args)?;
        }
        Ok(())
    }

    /// Prefill one chunk (no graph), caller synchronizes and reads head.
    pub fn prefill_chunk(&mut self, toks: &[u32], pos: usize, head: GlimmerHead, capture_taps: bool) -> Result<()> {
        self.prefill_chunk_mm(toks, pos, head, capture_taps, &[])
    }

    /// Prefill one multimodal chunk (text tokens + optional `mm_overrides` image rows), no graph.
    pub fn prefill_chunk_mm(
        &mut self,
        toks: &[u32],
        pos: usize,
        head: GlimmerHead,
        capture_taps: bool,
        mm_overrides: &[(usize, &[f32])],
    ) -> Result<()> {
        let m = toks.len();
        ensure!(m >= 1 && m <= self.chunk, "prefill_chunk m={m} out of 1..={}", self.chunk);
        ensure!(pos + m <= self.ctx_cap, "prefill_chunk exceeds ctx");
        self.ctx.bind()?;
        self.upload_embeds(toks)?;
        self.write_frame(pos, m)?;
        self.launch_trunk_mm(m, head, capture_taps, mm_overrides)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Run a segmented read-only suffix batch starting at logical prefix length `pos0`,
    /// writing suffix KVs into disjoint physical slots `[pos0 .. pos0 + m)` and returning
    /// `[segs.len() * local_vocab]` raw local logits for each segment's final token.
    pub fn prefill_segmented(
        &mut self,
        packed_toks: &[u32],
        pos0: usize,
        segs: &[(usize, usize)],
    ) -> Result<Vec<f32>> {
        let m = packed_toks.len();
        let n_segs = segs.len();
        ensure!(
            n_segs >= 1 && n_segs <= GLIMMER_MAX_SMALL_M,
            "prefill_segmented n_segs={n_segs} out of 1..={GLIMMER_MAX_SMALL_M}"
        );
        ensure!(m >= 1 && m <= self.chunk, "prefill_segmented m={m} out of 1..={}", self.chunk);
        ensure!(pos0 + m <= self.ctx_cap, "prefill_segmented exceeds ctx");
        let max_seg_len = segs.iter().map(|&(_, l)| l).max().unwrap_or(0);
        ensure!(max_seg_len >= 1, "empty segment in prefill_segmented");
        self.ctx.bind()?;
        self.upload_embeds(packed_toks)?;
        self.write_seg_frame(pos0, m, segs)?;
        self.launch_trunk_inner(m, GlimmerHead::Skip, false, &[], Some((n_segs, max_seg_len)))?;
        // Gather the `n_segs` tail rows `seg_off + seg_len - 1` into rows `0..n_segs`.
        // Because `segs` are strictly increasing, `s <= tail` for every segment so in-place copy is safe.
        let h = self.full_cfg.n_embd as usize;
        let bf16_bytes = h * 2;
        let q8_bytes = h;
        let ds_bytes = (h / 16) * 8;
        for (s, &(seg_off, seg_len)) in segs.iter().enumerate() {
            let tail = seg_off + seg_len - 1;
            if tail != s {
                crate::runtime::copy_dtod_async(
                    self.scratch.xn_bf16.ptr() + (s * bf16_bytes) as u64,
                    self.scratch.xn_bf16.ptr() + (tail * bf16_bytes) as u64,
                    bf16_bytes,
                    &self.stream,
                )?;
                crate::runtime::copy_dtod_async(
                    self.scratch.xn_q8.ptr() + (s * q8_bytes) as u64,
                    self.scratch.xn_q8.ptr() + (tail * q8_bytes) as u64,
                    q8_bytes,
                    &self.stream,
                )?;
                crate::runtime::copy_dtod_async(
                    self.scratch.xn_ds.ptr() + (s * ds_bytes) as u64,
                    self.scratch.xn_ds.ptr() + (tail * ds_bytes) as u64,
                    ds_bytes,
                    &self.stream,
                )?;
            }
        }
        self.launch_linear_auto(
            &self.w_output,
            self.tiled_output.as_ref(),
            n_segs,
            self.scratch.logits.ptr(),
            self.scratch.xn_bf16.ptr(),
            self.scratch.xn_q8.ptr(),
            self.scratch.xn_ds.ptr(),
            1,
            false,
        )?;
        self.stream.synchronize()?;
        self.read_local_logits(n_segs)
    }
}

/// Launch the dedicated Q4_K M<=16 verify GEMM with split-K into an f32 output buffer.
/// Returns `Ok(true)` if launched (caller-provided scratch must be >= needed partials, else split clamps to 1).
#[allow(clippy::too_many_arguments)]
pub fn launch_q4k_m16_into(
    kernels: &Kernels,
    stream: &Stream,
    w: &QscLinear,
    m: usize,
    out_ptr: u64,
    x_q8: u64,
    x_ds: u64,
    partials_ptr: u64,
    partials_bytes: usize,
    out_bf16: bool,
) -> Result<bool> {
    launch_q4k_m16_into_impl(
        kernels, stream, w, None, m, out_ptr, x_q8, x_ds, partials_ptr, partials_bytes, out_bf16,
    )
}

/// Dedicated BF16 `M <= 16` HMMA tensor-core GEMM (`gl_gemm_bf16_m16`) with split-K.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_bf16_m16_into(
    kernels: &Kernels,
    stream: &Stream,
    w: &QscLinear,
    m: usize,
    out_ptr: u64,
    x_bf16: u64,
    partials_ptr: u64,
    partials_bytes: usize,
    mode: i32,
) -> Result<bool> {
    if !(1..=GLIMMER_MAX_SMALL_M).contains(&m)
        || w.canonical != Canonical::Bf16
        || (w.cols & 63) != 0
        || w.cols == 0
        || !kernels.sm.has_imma_s8()
    {
        return Ok(false);
    }
    let n = w.rows;
    let k = w.cols;
    let tiles = n.div_ceil(64).max(1);
    let n_b64 = (k / 64).max(1);
    let smc = kernels.sm_count.max(1) as usize;
    let target = smc * 2;
    let mut split = if tiles >= target {
        1
    } else {
        target.div_ceil(tiles).clamp(1, n_b64.min(16))
    };
    let cap_floats = partials_bytes / 4;
    if split > 1 && split.saturating_mul(m).saturating_mul(n) > cap_floats {
        split = (cap_floats / (m.max(1) * n.max(1))).max(1);
    }
    let out_sel = if split > 1 { partials_ptr } else { out_ptr };
    let mut a = QscLinearArgs {
        codes: w.codes.ptr(),
        params: 0,
        x: x_bf16,
        x_q8_ds: 0,
        tensor_sc: w.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
        out: out_sel,
        m: m as i32,
        n: n as i32,
        k: k as i32,
        fmt: w.fmt,
        mode: (mode & 0xFF) | ((split as i32) << 8),
        softcap: 0.0,
        unpadded_n: 0,
        x_is_q8: 0,
    };
    unsafe {
        kernels.launch(
            "gl_gemm_bf16_m16",
            &LaunchConfig::new([tiles as u32, split as u32, 1], [128, 1, 1], stream),
            &mut a,
        )?;
    }
    if split > 1 {
        let total = m * n;
        let mut ra = QscSplitKReduceArgs {
            partials: partials_ptr,
            out: out_ptr,
            total_elems: total as i32,
            split_k: split as i32,
            mode: mode & 0xFF,
            unpadded_n: 0,
            n: n as i32,
            softcap: 0.0,
        };
        unsafe {
            kernels.launch(
                "qsc_splitk_reduce_f32",
                &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                &mut ra,
            )?;
        }
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_q4k_m16_tiled_into(
    kernels: &Kernels,
    stream: &Stream,
    w: &QscLinear,
    tw: &GlTiledW,
    m: usize,
    out_ptr: u64,
    x_q8: u64,
    x_ds: u64,
    partials_ptr: u64,
    partials_bytes: usize,
    out_bf16: bool,
) -> Result<bool> {
    launch_q4k_m16_into_impl(
        kernels,
        stream,
        w,
        Some(tw),
        m,
        out_ptr,
        x_q8,
        x_ds,
        partials_ptr,
        partials_bytes,
        out_bf16,
    )
}

fn q4k_m16_plan(
    kernels: &Kernels,
    w: &QscLinear,
    tiled: Option<&GlTiledW>,
    m: usize,
    partials_bytes: usize,
) -> Option<usize> {
    if !(2..=GLIMMER_MAX_SMALL_M).contains(&m)
        || w.canonical != Canonical::Q4K
        || (w.cols & 255) != 0
        || (w.cols / 128) == 0
        || !kernels.sm.has_imma_s8()
        || w.q6kp_lo2_off != 0
        || w.q4kp_lo2_off != 0
    {
        return None;
    }
    let tiled = tiled.filter(|_| (w.cols & 255) == 0);
    let n = w.rows;
    let k = w.cols;
    let n_tiles = if tiled.is_some() { (k / 256).max(1) } else { (k / 128).max(1) };
    let base_ctas = n.div_ceil(64).max(1);
    let smc = kernels.sm_count.max(1) as usize;
    let target = if tiled.is_some() { smc * 3 / 2 } else { smc * 3 };
    let mut split = if base_ctas >= target { 1 } else { target.div_ceil(base_ctas).clamp(1, n_tiles) };
    let cap_floats = partials_bytes / 4;
    if split > 1 && split.saturating_mul(m).saturating_mul(n) > cap_floats {
        let fit = cap_floats / (m.max(1) * n.max(1));
        split = fit.max(1);
    }
    Some(split)
}

#[allow(clippy::too_many_arguments)]
fn launch_q4k_m16_into_impl(
    kernels: &Kernels,
    stream: &Stream,
    w: &QscLinear,
    tiled: Option<&GlTiledW>,
    m: usize,
    out_ptr: u64,
    x_q8: u64,
    x_ds: u64,
    partials_ptr: u64,
    partials_bytes: usize,
    out_bf16: bool,
) -> Result<bool> {
    let Some(split) = q4k_m16_plan(kernels, w, tiled, m, partials_bytes) else {
        return Ok(false);
    };
    let tiled = tiled.filter(|_| (w.cols & 255) == 0);
    let n = w.rows;
    let k = w.cols;
    let base_ctas = n.div_ceil(64).max(1);
    let (codes_ptr, params_ptr) = match tiled {
        Some(t) => (t.codes.ptr(), t.params.ptr()),
        None => (w.codes.ptr(), w.params.as_ref().map_or(0, DeviceBuffer::ptr)),
    };
    let mut a = GlimmerGemmArgs {
        codes: codes_ptr,
        params: params_ptr,
        compact_base: tiled.map_or(0, |t| t.compact_base),
        x_q8,
        x_ds,
        out: out_ptr,
        partials: partials_ptr,
        n: n as i32,
        k: k as i32,
        m: m as i32,
        split_k: split as i32,
        out_is_bf16: i32::from(out_bf16 && split == 1),
    };
    let kname = match tiled {
        Some(t) if t.compact_base > 0 => "gl_gemm_q4k_m16_compact",
        Some(_) => "gl_gemm_q4k_m16_tiled4",
        None => "gl_gemm_q4k_m16",
    };
    unsafe {
        kernels.launch(
            kname,
            &LaunchConfig::new([base_ctas as u32, split as u32, 1], [128, 1, 1], stream),
            &mut a,
        )?;
    }
    if split > 1 {
        let total = m * n;
        let mut ra = QscSplitKReduceArgs {
            partials: partials_ptr,
            out: out_ptr,
            total_elems: total as i32,
            split_k: split as i32,
            mode: if out_bf16 { 0 } else { 1 },
            unpadded_n: 0,
            n: n as i32,
            softcap: 0.0,
        };
        unsafe {
            kernels.launch(
                "qsc_splitk_reduce_f32",
                &LaunchConfig::new([(total as u32).div_ceil(256), 1, 1], [256, 1, 1], stream),
                &mut ra,
            )?;
        }
    }
    Ok(true)
}

// Nodes arrive in topological order. Only accept a child of the current
// node matching its full target argmax. Compact IDs in place but retain
// physical source rows for the same KV gather on every rank.
fn accepted_path(
    batch: &mut [u32], preds: &[u32], parents: Option<&[u32; 16]>,
) -> ([usize; GLIMMER_MAX_SMALL_M], usize, u32) {
    let mut path = [0; GLIMMER_MAX_SMALL_M];
    let mut n = 0;
    for i in 1..batch.len() {
        let prev = path[n];
        if parents.is_some_and(|p| p[i] as usize != prev) { continue; }
        if preds[prev] == batch[i] {
            n += 1;
            path[n] = i;
            batch[n] = batch[i];
        } else if parents.is_none() { break; }
    }
    (path, n, preds[path[n]])
}

// ============================ Single-rank / DFlash driver ============================

pub struct GlimmerQ4kCuda {
    pub rank: GlimmerRank,
    pub cfg: GlimmerCudaConfig,
    pub dflash: Option<DFlashCuda>,
    pub dflash_lm_head: Option<QscLinear>,
    anchor_emb: DeviceBuffer,
    anchor_host: Vec<f32>,
    pub tok_hist: Vec<u32>,
    pub mm_hist: Vec<u64>,
    dflash_valid_len: usize,
    pub last_prefix_hit: usize,
    kv_snapshot: Option<(std::path::PathBuf, [u64; 3])>,
}

impl GlimmerQ4kCuda {
    pub fn open(
        dev: Device,
        g: Arc<Gguf>,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        draft_path: Option<&std::path::Path>,
    ) -> Result<Self> {
        let cfg = GlimmerCudaConfig::from_gguf(&g)?;
        let shard = cfg.shard(0, 1)?;
        let free_before = {
            let c = Context::primary(&dev)?;
            c.mem_info().map(|(f, _)| f).unwrap_or(0)
        };
        let rank = GlimmerRank::open(dev, g.clone(), sc, cfg.clone(), shard, ctx_len, chunk, None, free_before)?;
        let h = cfg.n_embd as usize;
        let anchor_emb = DeviceBuffer::alloc(&rank.ctx, align_bytes(h * 2))?;
        let anchor_host = vec![0.0f32; h];
        let kv_snapshot = crate::kv_snapshot::env_path(&g.path);
        let mut me = Self {
            rank,
            cfg,
            dflash: None,
            dflash_lm_head: None,
            anchor_emb,
            anchor_host,
            tok_hist: Vec::new(),
            mm_hist: Vec::new(),
            dflash_valid_len: 0,
            last_prefix_hit: 0,
            kv_snapshot,
        };
        if let Some(dp) = draft_path {
            me.attach_dflash(dp)?;
        }
        Ok(me)
    }

    fn want_tiled_dflash(&self, draft_path: &std::path::Path) -> bool {
        if std::env::var("LUNATIC_DFLASH_TILED").ok().as_deref() == Some("0") {
            return false;
        }
        let len = draft_path.metadata().map(|m| m.len() as usize).unwrap_or(0);
        let (free, _) = self.rank.ctx.mem_info().unwrap_or((0, 0));
        len > 0 && free > len.saturating_mul(2).saturating_add(2usize << 30)
    }

    pub fn attach_dflash(&mut self, draft_path: &std::path::Path) -> Result<()> {
        let ctx = &self.rank.ctx;
        let g_tgt = &self.rank.g.clone();
        // Re-open the target sidecar lazily for the drafter (it borrows target embeddings + lm shortlist).
        let sc_path = g_tgt.path.with_extension("qsc");
        let sc_tgt = Sidecar::open(&sc_path).with_context(|| format!("open sidecar {}", sc_path.display()))?;
        let want_tiled = self.want_tiled_dflash(draft_path);
        let df = DFlashCuda::open_from_path_opts(
            ctx,
            draft_path,
            g_tgt,
            &sc_tgt,
            self.cfg.vocab_size as usize,
            self.rank.ctx_cap,
            self.rank.chunk.max(GLIMMER_MAX_SMALL_M).max(64),
            want_tiled,
            self.rank.tree_inv_temp(),
        )?;
        ensure!(
            df.cfg.n_embd == self.cfg.n_embd as usize,
            "DFlash H={} != Glimmer H={}",
            df.cfg.n_embd,
            self.cfg.n_embd
        );
        let target_layers = df.cfg.target_layers.clone();
        self.rank.set_dflash_taps(df.d_taps.ptr(), target_layers);
        self.dflash = Some(df);
        Ok(())
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    /// Canonical weight format of the trunk projections (e.g. `q4_k`, `q8_0`).
    pub fn quant_label(&self) -> &'static str {
        self.rank.quant_label()
    }

    pub fn dflash_summary(&self) -> Option<String> {
        self.dflash.as_ref().map(|d| {
            format!("dflash2 bs={}", d.cfg.block_size)
        })
    }

    pub fn tok_hist(&self) -> &[u32] {
        &self.tok_hist
    }

    pub fn set_kv_snapshot_path(&mut self, path: Option<std::path::PathBuf>) -> Result<()> {
        self.kv_snapshot = path.map(|p| (p, crate::kv_snapshot::ident(&self.rank.g.path)));
        Ok(())
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> crate::kv_snapshot::Header {
        let kv_tok_bytes = 2 * self.rank.shard.n_kv * 64 * 4;
        crate::kv_snapshot::Header {
            engine: crate::kv_snapshot::Engine::GlimmerQ4k,
            ident,
            ctx_cap: self.rank.ctx_cap,
            kv_q8: false,
            n_layers: self.cfg.n_swa_layers() + self.cfg.n_global_layers(),
            kv_tok_bytes,
            mtp: self.dflash.is_some(),
        }
    }

    /// `serve --kv-snapshot`: dump the live SWA/Global KV (and optional DFlash-2 KV) atomically.
    pub fn save_kv_snapshot(&self) -> Result<bool> {
        let Some((ref path, ident)) = self.kv_snapshot else {
            return Ok(false);
        };
        let len = self.tok_hist.len();
        if len == 0 {
            return Ok(false);
        }
        let t0 = std::time::Instant::now();
        self.rank.ctx.bind()?;
        self.rank.stream.synchronize()?;

        let kv_tok_bytes = 2 * self.rank.shard.n_kv * 64 * 4;
        let swa_bytes = self.cfg.n_swa_layers() * self.rank.swa_ring_len * kv_tok_bytes;
        let glob_row_bytes = len * kv_tok_bytes;
        let glob_layer_stride = self.rank.ctx_cap * kv_tok_bytes;
        let n_glob = self.cfg.n_global_layers();

        let mut w = crate::kv_snapshot::Writer::new(&self.kv_snapshot_header(ident));
        w.usize(self.rank.swa_ring_len);
        w.usize(len);
        w.usize(self.dflash_valid_len);
        w.tokens(&self.tok_hist);
        for &d in &self.mm_hist {
            w.u64(d);
        }
        if swa_bytes > 0 {
            let mut buf = vec![0u8; swa_bytes];
            unsafe {
                crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), self.rank.kv_swa.ptr(), swa_bytes, &self.rank.stream)?;
            }
            self.rank.stream.synchronize()?;
            w.bytes(&buf);
        }
        if glob_row_bytes > 0 {
            let mut buf = vec![0u8; glob_row_bytes];
            for gl in 0..n_glob {
                let src = self.rank.kv_glob.ptr() + (gl * glob_layer_stride) as u64;
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), src, glob_row_bytes, &self.rank.stream)?;
                }
                self.rank.stream.synchronize()?;
                w.bytes(&buf);
            }
        }
        if let Some(ref df) = self.dflash {
            let df_bytes = df.export_kv_bytes(&self.rank.stream, self.dflash_valid_len)?;
            w.usize(df_bytes.len());
            w.bytes(&df_bytes);
        } else {
            w.usize(0);
        }
        let raw = w.finish();
        crate::kv_snapshot::write_atomic(path, &raw)?;
        eprintln!(
            "GlimmerQ4k: saved kv snapshot {} ({len} tokens, df={}, {:.1} MiB) in {:.1} ms",
            path.display(),
            self.dflash.is_some(),
            raw.len() as f64 / 1_048_576.0,
            t0.elapsed().as_secs_f64() * 1e3,
        );
        Ok(true)
    }

    /// `serve --kv-snapshot`: restore a matching snapshot at startup; mismatches start cold cleanly.
    pub fn restore_kv_snapshot(&mut self) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => {
                eprintln!("GlimmerQ4k: kv snapshot {} unreadable: {e}", path.display());
                return Ok(false);
            }
        };
        let t0 = std::time::Instant::now();
        match self.apply_kv_snapshot(&bytes, ident) {
            Ok((len, df_valid)) => {
                eprintln!(
                    "GlimmerQ4k: restored kv snapshot {} ({len} tokens, df_valid={df_valid}, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / 1_048_576.0,
                    t0.elapsed().as_secs_f64() * 1e3,
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("GlimmerQ4k: kv snapshot {} ignored: {e}", path.display());
                let _ = self.reset();
                Ok(false)
            }
        }
    }

    fn apply_kv_snapshot(&mut self, bytes: &[u8], ident: [u64; 3]) -> Result<(usize, usize)> {
        let mut r = crate::kv_snapshot::Reader::new(bytes)?;
        self.kv_snapshot_header(ident).check(r.header())?;

        let swa_ring = r.usize()?;
        ensure!(swa_ring == self.rank.swa_ring_len, "written for a different SWA ring ({swa_ring} != {})", self.rank.swa_ring_len);
        let len = r.usize()?;
        let df_valid = r.usize()?;
        ensure!(len > 0 && len <= self.rank.ctx_cap, "invalid snapshot length {len}");
        ensure!(df_valid <= len, "invalid dflash_valid_len {df_valid} > {len}");
        let tok_hist = r.tokens(len)?;
        let mut mm_hist = Vec::with_capacity(len);
        for _ in 0..len {
            mm_hist.push(r.u64()?);
        }

        let kv_tok_bytes = 2 * self.rank.shard.n_kv * 64 * 4;
        let swa_bytes = self.cfg.n_swa_layers() * self.rank.swa_ring_len * kv_tok_bytes;
        let glob_row_bytes = len * kv_tok_bytes;
        let glob_layer_stride = self.rank.ctx_cap * kv_tok_bytes;
        let n_glob = self.cfg.n_global_layers();

        self.rank.ctx.bind()?;
        if swa_bytes > 0 {
            let s = r.bytes(swa_bytes)?;
            unsafe {
                crate::runtime::copy_htod_raw_async(self.rank.kv_swa.ptr(), s.as_ptr(), swa_bytes, &self.rank.stream)?;
            }
        }
        for gl in 0..n_glob {
            let dst = self.rank.kv_glob.ptr() + (gl * glob_layer_stride) as u64;
            let s = r.bytes(glob_row_bytes)?;
            unsafe {
                crate::runtime::copy_htod_raw_async(dst, s.as_ptr(), glob_row_bytes, &self.rank.stream)?;
            }
        }
        let df_len = r.usize()?;
        let df_bytes = r.bytes(df_len)?;
        r.finish()?;
        self.rank.stream.synchronize()?;

        if let Some(ref mut df) = self.dflash {
            df.import_kv_bytes(&self.rank.stream, df_valid, df_bytes)?;
        }
        self.tok_hist = tok_hist;
        self.mm_hist = mm_hist;
        self.dflash_valid_len = if self.dflash.is_some() { df_valid } else { 0 };
        self.last_prefix_hit = 0;
        Ok((len, self.dflash_valid_len))
    }

    pub fn pos(&self) -> usize {
        self.tok_hist.len()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.tok_hist.clear();
        self.mm_hist.clear();
        self.dflash_valid_len = 0;
        self.last_prefix_hit = 0;
        if let Some(df) = &mut self.dflash {
            df.reset_glimmer(&self.rank.kernels, &self.rank.stream, &self.rank.w_output)?;
        }
        Ok(())
    }

    fn restore_live_prefix(&mut self, ids: &[u32], digests: &[u64], need_dflash: bool) -> Result<usize> {
        self.restore_live_prefix_ex(ids, digests, need_dflash, false)
    }

    fn restore_live_prefix_ex(
        &mut self,
        ids: &[u32],
        digests: &[u64],
        need_dflash: bool,
        allow_exact: bool,
    ) -> Result<usize> {
        let max_valid = if need_dflash { self.dflash_valid_len } else { self.tok_hist.len() };
        let hit = live_prefix_hit_ex(
            &self.tok_hist,
            &self.mm_hist,
            ids,
            digests,
            self.cfg.n_swa as usize,
            self.rank.swa_ring_len,
            max_valid,
            allow_exact,
        );
        if hit == 0 {
            self.reset()?;
            return Ok(0);
        }
        self.tok_hist.truncate(hit);
        self.mm_hist.truncate(hit);
        self.dflash_valid_len = self.dflash_valid_len.min(hit);
        if let Some(df) = &mut self.dflash {
            df.committed_len = self.dflash_valid_len;
        }
        self.last_prefix_hit = hit;
        Ok(hit)
    }

    fn record_text_tok(&mut self, pos: usize, tok: u32) {
        if self.tok_hist.len() <= pos {
            self.tok_hist.resize(pos + 1, 0);
            self.mm_hist.resize(pos + 1, 0);
        }
        self.tok_hist[pos] = tok;
        self.mm_hist[pos] = 0;
    }

    fn full_logits_from_local(&self, local: Vec<f32>, rows: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(local.len());
        let scale = self.cfg.logit_scale;
        let cap = self.cfg.final_logit_softcapping;
        for v in local.into_iter().take(rows * self.cfg.vocab_size as usize) {
            let mut x = v * scale;
            if cap > 0.0 {
                x = (x / cap).tanh() * cap;
            }
            out.push(x);
        }
        out
    }

    fn prepare_anchor(&mut self, tok: u32) -> Result<()> {
        let h = self.cfg.n_embd as usize;
        let t = self
            .rank
            .g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .context("missing token_embd.weight")?;
        let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let row_bytes = (h / be) * bb;
        let raw = self.rank.g.tensor_bytes("token_embd.weight")?;
        let b = tok as usize * row_bytes;
        ensure!(b + row_bytes <= raw.len(), "token_embd row {tok} out of range");
        if canon == Canonical::Q4K && h % 256 == 0 {
            dequant_q4k_row_fast(&raw[b..b + row_bytes], &mut self.anchor_host);
        } else {
            dequant_row(canon, &raw[b..b + row_bytes], &mut self.anchor_host);
        }
        let mut bf = vec![0u8; h * 2];
        for (i, &v) in self.anchor_host.iter().enumerate() {
            let bits = half::bf16::from_f32(v).to_bits().to_le_bytes();
            bf[i * 2] = bits[0];
            bf[i * 2 + 1] = bits[1];
        }
        self.anchor_emb.write_async(0, &bf, &self.rank.stream)?;
        Ok(())
    }

    pub fn prefill(&mut self, prompt: &[u32], capture_taps: bool) -> Result<u32> {
        ensure!(!prompt.is_empty(), "empty prompt");
        self.rank.ctx.bind()?;
        let mut pos = self.tok_hist.len();
        ensure!(pos + prompt.len() <= self.rank.ctx_cap, "prompt exceeds ctx");
        let mut off = 0usize;
        let mut last_tok = 0u32;
        while off < prompt.len() {
            let take = (prompt.len() - off).min(self.rank.chunk);
            let slice = &prompt[off..off + take];
            let is_last = off + take == prompt.len();
            let head = if is_last { GlimmerHead::LastArgmax } else { GlimmerHead::Skip };
            self.rank.prefill_chunk(slice, pos, head, capture_taps && self.dflash.is_some())?;
            if capture_taps {
                if let Some(df) = &mut self.dflash {
                    // Commit draft KV in <=16-row slices (commit_taps' internal fc/w_k/w_v path is tuned for small n).
                    let mut r = 0usize;
                    while r < take {
                        let cnt = (take - r).min(GLIMMER_MAX_SMALL_M);
                        df.commit_taps_async(&self.rank.kernels, &self.rank.stream, pos + r, r, cnt)?;
                        r += cnt;
                    }
                    df.ensure_shortlist_tokens_async(
                        &self.rank.kernels,
                        &self.rank.stream,
                        &self.rank.w_output,
                        slice,
                    )?;
                    self.rank.stream.synchronize()?;
                    if self.dflash_valid_len == pos {
                        self.dflash_valid_len = pos + take;
                    }
                }
            }
            self.tok_hist.extend_from_slice(slice);
            self.mm_hist.resize(self.tok_hist.len(), 0);
            pos += take;
            off += take;
            if is_last {
                let arg = self.rank.read_argmax(1)?;
                last_tok = arg[0];
            }
        }
        Ok(last_tok)
    }

    pub fn prefill_logits(&mut self, prompt: &[u32], capture_taps: bool) -> Result<Vec<f32>> {
        ensure!(!prompt.is_empty(), "empty prompt");
        self.rank.ctx.bind()?;
        let mut pos = self.tok_hist.len();
        ensure!(pos + prompt.len() <= self.rank.ctx_cap, "prompt exceeds ctx");
        let mut off = 0usize;
        while off < prompt.len() {
            let take = (prompt.len() - off).min(self.rank.chunk);
            let slice = &prompt[off..off + take];
            let is_last = off + take == prompt.len();
            let head = if is_last { GlimmerHead::LastLogits } else { GlimmerHead::Skip };
            self.rank.prefill_chunk(slice, pos, head, capture_taps && self.dflash.is_some())?;
            if capture_taps {
                if let Some(df) = &mut self.dflash {
                    // Commit draft KV in <=16-row slices (commit_taps' internal fc/w_k/w_v path is tuned for small n).
                    let mut r = 0usize;
                    while r < take {
                        let cnt = (take - r).min(GLIMMER_MAX_SMALL_M);
                        df.commit_taps_async(&self.rank.kernels, &self.rank.stream, pos + r, r, cnt)?;
                        r += cnt;
                    }
                    df.ensure_shortlist_tokens_async(
                        &self.rank.kernels,
                        &self.rank.stream,
                        &self.rank.w_output,
                        slice,
                    )?;
                    self.rank.stream.synchronize()?;
                    if self.dflash_valid_len == pos {
                        self.dflash_valid_len = pos + take;
                    }
                }
            }
            self.tok_hist.extend_from_slice(slice);
            self.mm_hist.resize(self.tok_hist.len(), 0);
            pos += take;
            off += take;
        }
        let local = self.rank.read_local_logits(1)?;
        Ok(self.full_logits_from_local(local, 1))
    }

    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        self.rank.step_m1(tok, pos, GlimmerHead::LastArgmax)?;
        let a = self.rank.read_argmax(1)?;
        self.record_text_tok(pos, tok);
        Ok(a[0])
    }

    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        self.rank.step_m1(tok, pos, GlimmerHead::LastLogits)?;
        let local = self.rank.read_local_logits(1)?;
        let logits = self.full_logits_from_local(local, 1);
        let arg = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        self.record_text_tok(pos, tok);
        Ok((arg, logits))
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        let zeros = vec![0u64; ids.len()];
        let hit = self.restore_live_prefix(ids, &zeros, false)?;
        let logits = self.prefill_logits(&ids[hit..], false)?;
        Ok((logits, hit))
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        if prefix.is_empty() {
            return Ok(0);
        }
        let zeros = vec![0u64; prefix.len()];
        let hit = self.restore_live_prefix_ex(prefix, &zeros, false, true)?;
        if hit < prefix.len() {
            let _ = self.prefill_logits(&prefix[hit..], false)?;
        }
        Ok(hit)
    }

    pub fn eval_logits_batch(
        &mut self,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        ensure!(!suffixes.iter().any(|s| s.is_empty()), "empty suffix in eval_logits_batch");
        let seq_fallback = |this: &mut Self| -> Result<(Vec<Vec<f32>>, usize)> {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_cached = 0usize;
            for suf in suffixes {
                let mut full = Vec::with_capacity(prefix.len() + suf.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suf);
                let (logits, hit) = this.eval_logits(&full)?;
                total_cached += hit;
                out.push(logits);
            }
            Ok((out, total_cached))
        };
        if prefix.is_empty() || suffixes.len() == 1 {
            return seq_fallback(self);
        }
        let pos0 = prefix.len();
        for suf in suffixes {
            ensure!(
                pos0 + suf.len() <= self.rank.ctx_cap,
                "prompt len {} exceeds ctx {}",
                pos0 + suf.len(),
                self.rank.ctx_cap
            );
        }
        let swa_free = self.rank.swa_ring_len.saturating_sub(self.cfg.n_swa as usize);
        let glob_free = self.rank.ctx_cap.saturating_sub(pos0);
        let eff_cap = self.rank.chunk.min(swa_free).min(glob_free);
        if eff_cap < 2 {
            return seq_fallback(self);
        }

        // 1. Prime `prefix` once into `[0..pos0)` (reusing exact live prefix when valid).
        let zeros = vec![0u64; pos0];
        let prefix_hit = self.restore_live_prefix_ex(prefix, &zeros, false, true)?;
        if prefix_hit < pos0 {
            let mut off = prefix_hit;
            while off < pos0 {
                let take = (pos0 - off).min(self.rank.chunk);
                let slice = &prefix[off..off + take];
                self.rank.prefill_chunk(slice, off, GlimmerHead::Skip, false)?;
                self.tok_hist.extend_from_slice(slice);
                self.mm_hist.resize(self.tok_hist.len(), 0);
                off += take;
            }
        }
        self.tok_hist.truncate(pos0);
        self.mm_hist.truncate(pos0);
        self.dflash_valid_len = self.dflash_valid_len.min(pos0);

        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut pending: Vec<usize> = Vec::with_capacity(suffixes.len());
        let mut oversized: Vec<usize> = Vec::new();
        for (i, suf) in suffixes.iter().enumerate() {
            if suf.len() > eff_cap {
                oversized.push(i);
            } else {
                pending.push(i);
            }
        }
        let mut total_cached = prefix_hit + pending.len().saturating_sub(1) * pos0;
        let vocab = self.cfg.vocab_size as usize;

        let mut cursor = 0usize;
        while cursor < pending.len() {
            let mut batch: Vec<usize> = Vec::new();
            let mut sub_n = 0usize;
            while cursor < pending.len() && batch.len() < GLIMMER_MAX_SMALL_M {
                let idx = pending[cursor];
                let len = suffixes[idx].len();
                if sub_n + len > eff_cap {
                    break;
                }
                batch.push(idx);
                sub_n += len;
                cursor += 1;
            }
            let mut packed_toks = Vec::with_capacity(sub_n);
            let mut segs = Vec::with_capacity(batch.len());
            for &idx in &batch {
                let off = packed_toks.len();
                let suf = suffixes[idx];
                packed_toks.extend_from_slice(suf);
                segs.push((off, suf.len()));
            }
            let raw = self.rank.prefill_segmented(&packed_toks, pos0, &segs)?;
            let scaled = self.full_logits_from_local(raw, batch.len());
            for (s, &idx) in batch.iter().enumerate() {
                results[idx] = Some(scaled[s * vocab..(s + 1) * vocab].to_vec());
            }
        }
        for idx in oversized {
            let mut full = Vec::with_capacity(pos0 + suffixes[idx].len());
            full.extend_from_slice(prefix);
            full.extend_from_slice(suffixes[idx]);
            let (logits, hit) = self.eval_logits(&full)?;
            total_cached += hit;
            results[idx] = Some(logits);
        }
        Ok((results.into_iter().map(|r| r.unwrap()).collect(), total_cached))
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32]) -> Result<usize> {
        let zeros = vec![0u64; prompt.len()];
        let need_df = self.dflash.is_some() && !crate::runner::env_flag("LUNATIC_NO_DFLASH");
        self.restore_live_prefix(prompt, &zeros, need_df)
    }

    pub fn prefill_sampled(
        &mut self,
        prompt: &[u32],
        capture_taps: bool,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        out_idx: usize,
    ) -> Result<u32> {
        ensure!(!prompt.is_empty(), "empty prompt");
        self.rank.ctx.bind()?;
        let mut pos = self.tok_hist.len();
        ensure!(pos + prompt.len() <= self.rank.ctx_cap, "prompt exceeds ctx");
        let mut off = 0usize;
        while off < prompt.len() {
            let take = (prompt.len() - off).min(self.rank.chunk);
            let slice = &prompt[off..off + take];
            let is_last = off + take == prompt.len();
            let head = if is_last { GlimmerHead::LastLogits } else { GlimmerHead::Skip };
            self.rank.prefill_chunk(slice, pos, head, capture_taps && self.dflash.is_some())?;
            if let Some(df) = &mut self.dflash {
                let mut r = 0usize;
                while r < take {
                    let cnt = (take - r).min(GLIMMER_MAX_SMALL_M);
                    df.commit_taps_async(&self.rank.kernels, &self.rank.stream, pos + r, r, cnt)?;
                    r += cnt;
                }
                df.ensure_shortlist_tokens_async(
                    &self.rank.kernels,
                    &self.rank.stream,
                    &self.rank.w_output,
                    slice,
                )?;
                self.rank.stream.synchronize()?;
                if self.dflash_valid_len == pos {
                    self.dflash_valid_len = pos + take;
                }
            }
            self.tok_hist.extend_from_slice(slice);
            self.mm_hist.resize(self.tok_hist.len(), 0);
            pos += take;
            off += take;
        }
        Ok(self.rank.sample_logits_rows_gpu(1, cfg, base_seed, out_idx, None)?[0])
    }

    pub fn step_m1_sampled(
        &mut self,
        tok: u32,
        pos: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        out_idx: usize,
    ) -> Result<u32> {
        self.rank.step_m1(tok, pos, GlimmerHead::LastLogits)?;
        let sampled = self.rank.sample_logits_rows_gpu(1, cfg, base_seed, out_idx, None)?[0];
        self.record_text_tok(pos, tok);
        Ok(sampled)
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let has_pp = sample.is_some_and(|(cfg, _)| cfg.has_presence_penalty());
        let sampling = sample.filter(|(cfg, _)| !cfg.is_greedy());
        if !has_pp && self.dflash.is_some() {
            return self.generate_stream_dflash_opt(prompt, max_new, sampling, sink);
        }
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.cfg.vocab_size as usize,
        );
        let mut next_tok = if let Some((cfg, seed)) = sampling {
            if has_pp {
                let mut logits = self.prefill_logits(prompt, false)?;
                let mut rng = inkling_sample_seed(seed, 0);
                crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp)
            } else {
                self.prefill_sampled(prompt, false, cfg, seed, 0)?
            }
        } else {
            self.prefill(prompt, false)?
        };
        pp.record(next_tok);
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        while emitted < max_new && pos < self.rank.ctx_cap {
            let tv = std::time::Instant::now();
            next_tok = if let Some((cfg, seed)) = sampling {
                if has_pp {
                    self.rank.step_m1(next_tok, pos, GlimmerHead::LastLogits)?;
                    self.record_text_tok(pos, next_tok);
                    let raw = self.rank.read_local_logits(1)?;
                    let mut logits = self.full_logits_from_local(raw, 1);
                    let mut rng = inkling_sample_seed(seed, emitted);
                    crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp)
                } else {
                    self.step_m1_sampled(next_tok, pos, cfg, seed, emitted)?
                }
            } else {
                self.step_m1(next_tok, pos)?
            };
            pp.record(next_tok);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
            emitted += 1;
            if !sink(next_tok) {
                break;
            }
        }
        Ok(stats)
    }

    pub fn generate_stream_dflash(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate_stream_dflash_opt(prompt, max_new, None, sink)
    }

    fn generate_stream_dflash_opt(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampling: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        ensure!(self.dflash.is_some(), "generate_stream_dflash requires DFlash");
        let t0 = std::time::Instant::now();
        let next_tok = if let Some((cfg, seed)) = sampling {
            self.prefill_sampled(prompt, true, cfg, seed, 0)?
        } else {
            self.prefill(prompt, true)?
        };
        let prefill_secs = t0.elapsed().as_secs_f64();
        self.decode_after_prefill_dflash(next_tok, prefill_secs, max_new, sampling, sink)
    }

    fn decode_after_prefill_dflash(
        &mut self,
        mut next_tok: u32,
        prefill_secs: f64,
        max_new: usize,
        sampling: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let mut stats = CudaSpecStats { prefill_secs, ..Default::default() };
        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        let cfg_bs = self.dflash.as_ref().unwrap().cfg.block_size.min(GLIMMER_MAX_SMALL_M);
        let req_bs: usize = std::env::var("LUNATIC_DFLASH_BLOCK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(cfg_bs)
            .clamp(2, cfg_bs);

        while emitted < max_new && pos < self.rank.ctx_cap {
            let rem_ctx = self.rank.ctx_cap - pos;
            let rem_gen = max_new - emitted;
            let tree = self.dflash.as_ref().unwrap().tree_inv_temp.is_some();
            let block_len = req_bs.min(rem_ctx).min(rem_gen + 1);
            if block_len < 2 {
                let tv = std::time::Instant::now();
                let pred = if let Some((cfg, seed)) = sampling {
                    self.step_m1_sampled(next_tok, pos, cfg, seed, emitted)?
                } else {
                    self.step_m1(next_tok, pos)?
                };
                stats.verify_secs += tv.elapsed().as_secs_f64();
                stats.rounds += 1;
                pos += 1;
                emitted += 1;
                next_tok = pred;
                if !sink(pred) {
                    break;
                }
                continue;
            }
            let td = std::time::Instant::now();
            self.prepare_anchor(next_tok)?;
            let mut parents = [0u32; 16];
            let prop = {
                let df = self.dflash.as_mut().unwrap();
                let w_out = &self.rank.w_output;
                df.propose_block_inner(
                    &self.rank.kernels,
                    &self.rank.stream,
                    Some(self.rank.g.as_ref()),
                    w_out,
                    next_tok,
                    Some((self.anchor_emb.ptr(), true)),
                    pos,
                    block_len,
                    tree.then_some(&mut parents),
                )?
            };
            let d_use = prop.tokens.len();
            stats.draft_secs += td.elapsed().as_secs_f64();

            let mut batch = Vec::with_capacity(1 + d_use);
            batch.push(next_tok);
            batch.extend_from_slice(&prop.tokens);

            let tv = std::time::Instant::now();
            let preds = if let Some((cfg, seed)) = sampling {
                self.rank.verify_rows_sampled(
                    &batch,
                    pos,
                    true,
                    tree.then_some(&parents),
                    cfg,
                    seed,
                    emitted,
                )?
            } else {
                self.rank.verify_rows(&batch, pos, true, tree.then_some(&parents))?
            };
            let (path, n_acc, bonus) = accepted_path(&mut batch, &preds, tree.then_some(&parents));

            let mut stopped_at: Option<usize> = None;
            for (j, &dt) in batch[1..1 + n_acc].iter().enumerate() {
                emitted += 1;
                if !sink(dt) || emitted >= max_new {
                    stopped_at = Some(j + 1);
                    break;
                }
            }
            let eff_keep = stopped_at.unwrap_or(n_acc + 1);
            self.rank.compact_path(pos, &path[..eff_keep])?;
            if let Some(df) = &mut self.dflash {
                df.ensure_shortlist_tokens_async(
                    &self.rank.kernels,
                    &self.rank.stream,
                    &self.rank.w_output,
                    &batch[..eff_keep],
                )?;
                df.commit_taps_async(&self.rank.kernels, &self.rank.stream, pos, 0, eff_keep)?;
                if self.dflash_valid_len == pos {
                    self.dflash_valid_len = pos + eff_keep;
                }
            }
            for (j, &t) in batch[..eff_keep].iter().enumerate() {
                self.record_text_tok(pos + j, t);
            }
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            stats.drafted += d_use;
            stats.accepted += n_acc;
            pos += eff_keep;

            if stopped_at.is_some() || emitted >= max_new {
                break;
            }
            emitted += 1;
            next_tok = bonus;
            if !sink(bonus) {
                break;
            }
        }
        Ok(stats)
    }
}

pub fn discover_glimmer_dflash(model_path: &std::path::Path, explicit: Option<&std::path::Path>) -> Option<std::path::PathBuf> {
    if let Some(p) = explicit {
        if p.is_file() {
            return Some(p.to_path_buf());
        }
    }
    let dir = model_path.parent()?;
    let mut cands: Vec<std::path::PathBuf> = std::fs::read_dir(dir)
        .ok()?
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p != model_path
                && p.extension().and_then(|s| s.to_str()) == Some("gguf")
                && p.file_name()
                    .and_then(|s| s.to_str())
                    .map(|n| n.to_ascii_lowercase().contains("dflash"))
                    .unwrap_or(false)
        })
        .collect();
    cands.sort();
    cands.into_iter().find(|p| {
        Gguf::open(p).is_ok_and(|g| {
            crate::glimmer_dflash2::GlimmerDFlash2Config::is_dflash2_gguf(&g)
                && g.tensors.iter().any(|t| matches!(t.ty, Some(gguf::GgufType::Q4K)))
        })
    })
}

impl GlimmerQ4kCuda {
    pub fn eval_logits_mm(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        let h = self.rank.full_cfg.n_embd as usize;
        let (flat_ids, mm_digests, img_spans) = flatten_mm_segments(segs, h)?;
        let n_tok = flat_ids.len();
        ensure!(n_tok <= self.rank.ctx_cap, "multimodal prompt ({n_tok}) exceeds ctx {}", self.rank.ctx_cap);
        let hit = self.restore_live_prefix(&flat_ids, &mm_digests, false)?;
        let mut off = hit;
        while off < n_tok {
            let take = (n_tok - off).min(self.rank.chunk);
            let slice = &flat_ids[off..off + take];
            let is_last = off + take == n_tok;
            let head = if is_last { GlimmerHead::LastLogits } else { GlimmerHead::Skip };
            let chunk_mm = slice_mm_overrides(&img_spans, off, take, h);
            self.rank.prefill_chunk_mm(slice, off, head, false, &chunk_mm)?;
            self.tok_hist.extend_from_slice(slice);
            self.mm_hist.extend_from_slice(&mm_digests[off..off + take]);
            off += take;
        }
        let local = self.rank.read_local_logits(1)?;
        let logits = self.full_logits_from_local(local, 1);
        Ok((logits, hit))
    }

    pub fn chat_stream_mm(
        &mut self,
        segs: &[model::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        let h = self.rank.full_cfg.n_embd as usize;
        let (flat_ids, mm_digests, img_spans) = flatten_mm_segments(segs, h)?;
        let n_tok = flat_ids.len();
        ensure!(n_tok <= self.rank.ctx_cap, "multimodal prompt ({n_tok}) exceeds ctx {}", self.rank.ctx_cap);
        let has_pp = sample.is_some_and(|(c, _)| c.has_presence_penalty());
        let sampling = sample.filter(|(c, _)| !c.is_greedy());
        let use_df = !has_pp && self.dflash.is_some() && !crate::runner::env_flag("LUNATIC_NO_DFLASH");
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.cfg.vocab_size as usize,
        );
        let hit = self.restore_live_prefix(&flat_ids, &mm_digests, use_df)?;
        let t0 = std::time::Instant::now();
        let mut off = hit;
        let mut first_tok = 0u32;
        while off < n_tok {
            let take = (n_tok - off).min(self.rank.chunk);
            let slice = &flat_ids[off..off + take];
            let is_last = off + take == n_tok;
            let head = if !is_last {
                GlimmerHead::Skip
            } else if sampling.is_some() {
                GlimmerHead::LastLogits
            } else {
                GlimmerHead::LastArgmax
            };
            let chunk_mm = slice_mm_overrides(&img_spans, off, take, h);
            self.rank.prefill_chunk_mm(slice, off, head, use_df, &chunk_mm)?;
            if use_df {
                if let Some(df) = &mut self.dflash {
                    let mut r = 0usize;
                    while r < take {
                        let cnt = (take - r).min(GLIMMER_MAX_SMALL_M);
                        df.commit_taps_async(&self.rank.kernels, &self.rank.stream, off + r, r, cnt)?;
                        r += cnt;
                    }
                    df.ensure_shortlist_tokens_async(
                        &self.rank.kernels,
                        &self.rank.stream,
                        &self.rank.w_output,
                        slice,
                    )?;
                    self.rank.stream.synchronize()?;
                    if self.dflash_valid_len == off {
                        self.dflash_valid_len = off + take;
                    }
                }
            }
            self.tok_hist.extend_from_slice(slice);
            self.mm_hist.extend_from_slice(&mm_digests[off..off + take]);
            if is_last {
                first_tok = if let Some((cfg, seed)) = sampling {
                    if has_pp {
                        let raw = self.rank.read_local_logits(1)?;
                        let mut logits = self.full_logits_from_local(raw, 1);
                        let mut rng = inkling_sample_seed(seed, 0);
                        crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp)
                    } else {
                        self.rank.sample_logits_rows_gpu(1, cfg, seed, 0, None)?[0]
                    }
                } else {
                    self.rank.read_argmax(1)?[0]
                };
            }
            off += take;
        }
        pp.record(first_tok);
        let prefill_secs = t0.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(max_new.min(256));
        let mut wrapped = |t: u32| -> bool {
            out.push(t);
            sink(t)
        };
        let mut stats = if use_df {
            self.decode_after_prefill_dflash(first_tok, prefill_secs, max_new, sampling, &mut wrapped)?
        } else {
            let mut stats = CudaSpecStats { prefill_secs, ..Default::default() };
            if max_new > 0 && wrapped(first_tok) {
                let mut next = first_tok;
                let mut pos = self.tok_hist.len();
                let mut emitted = 1usize;
                while emitted < max_new && pos < self.rank.ctx_cap {
                    let tv = std::time::Instant::now();
                    next = if let Some((cfg, seed)) = sampling {
                        if has_pp {
                            self.rank.step_m1(next, pos, GlimmerHead::LastLogits)?;
                            self.record_text_tok(pos, next);
                            let raw = self.rank.read_local_logits(1)?;
                            let mut logits = self.full_logits_from_local(raw, 1);
                            let mut rng = inkling_sample_seed(seed, emitted);
                            crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp)
                        } else {
                            self.step_m1_sampled(next, pos, cfg, seed, emitted)?
                        }
                    } else {
                        self.step_m1(next, pos)?
                    };
                    pp.record(next);
                    stats.verify_secs += tv.elapsed().as_secs_f64();
                    stats.rounds += 1;
                    pos += 1;
                    emitted += 1;
                    if !wrapped(next) {
                        break;
                    }
                }
            }
            stats
        };
        stats.cached_tokens = hit;
        Ok((out, stats))
    }
}

struct MmImgSpan<'a> {
    start: usize,
    n_tokens: usize,
    embds: &'a [f32],
}

fn fnv1a_f32_digest(embds: &[f32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytemuck::cast_slice::<f32, u8>(embds) {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    if h == 0 { 1 } else { h }
}

fn live_prefix_hit_ex(
    tok_hist: &[u32],
    mm_hist: &[u64],
    new_ids: &[u32],
    new_digests: &[u64],
    n_swa: usize,
    swa_ring_len: usize,
    max_valid_len: usize,
    allow_exact: bool,
) -> usize {
    let lim = tok_hist
        .len()
        .min(mm_hist.len())
        .min(if allow_exact { new_ids.len() } else { new_ids.len().saturating_sub(1) })
        .min(max_valid_len);
    let mut l = 0usize;
    while l < lim && tok_hist[l] == new_ids[l] && mm_hist[l] == new_digests[l] {
        l += 1;
    }
    if l == 0 {
        return 0;
    }
    let cur_len = tok_hist.len();
    let oldest_swa = l.saturating_sub(n_swa);
    if cur_len > oldest_swa + swa_ring_len {
        return 0;
    }
    l
}

fn flatten_mm_segments<'a>(
    segs: &'a [model::vision::InputSegment<'a>],
    h: usize,
) -> Result<(Vec<u32>, Vec<u64>, Vec<MmImgSpan<'a>>)> {
    let total: usize = segs
        .iter()
        .map(|s| match s {
            model::vision::InputSegment::Text(ids) => ids.len(),
            model::vision::InputSegment::Image(img) => img.n_tokens,
        })
        .sum();
    ensure!(total > 0, "empty multimodal prompt");
    let mut flat_ids = Vec::with_capacity(total);
    let mut mm_digests = Vec::with_capacity(total);
    let mut spans = Vec::new();
    for seg in segs {
        match seg {
            model::vision::InputSegment::Text(ids) => {
                flat_ids.extend_from_slice(ids);
                mm_digests.resize(flat_ids.len(), 0u64);
            }
            model::vision::InputSegment::Image(img) => {
                if img.n_tokens == 0 {
                    continue;
                }
                ensure!(
                    img.embds.len() == img.n_tokens * h,
                    "Glimmer EncodedImage embds len {} != n_tokens({}) * n_embd({h})",
                    img.embds.len(),
                    img.n_tokens
                );
                let digest = fnv1a_f32_digest(&img.embds);
                let start = flat_ids.len();
                flat_ids.resize(start + img.n_tokens, 0u32);
                mm_digests.resize(start + img.n_tokens, digest);
                spans.push(MmImgSpan {
                    start,
                    n_tokens: img.n_tokens,
                    embds: &img.embds,
                });
            }
        }
    }
    Ok((flat_ids, mm_digests, spans))
}

fn slice_mm_overrides<'a>(
    spans: &'a [MmImgSpan<'a>],
    chunk_off: usize,
    chunk_len: usize,
    h: usize,
) -> Vec<(usize, &'a [f32])> {
    let g0 = chunk_off;
    let g1 = chunk_off + chunk_len;
    let mut out = Vec::new();
    for sp in spans {
        let s0 = sp.start;
        let s1 = sp.start + sp.n_tokens;
        let ov0 = s0.max(g0);
        let ov1 = s1.min(g1);
        if ov0 < ov1 {
            let local_off = ov0 - g0;
            let row0 = ov0 - s0;
            let len = ov1 - ov0;
            out.push((local_off, &sp.embds[row0 * h..(row0 + len) * h]));
        }
    }
    out
}

/// The verifier block includes the anchor in addition to the proposed tokens.
/// Apply the user cap after allocating the checkpoint's full-size scratch.
pub fn limit_proposals(draft: &mut Option<DFlashCuda>, n_draft: usize) {
    if n_draft == 0 {
        *draft = None;
    } else if let Some(df) = draft {
        df.cfg.block_size = df.cfg.block_size.min(n_draft.saturating_add(1));
    }
}


// ============================ Multi-GPU TP=2 / TP=4 driver ============================

enum TpCmd {
    Reset,
    PrefillChunk { toks: Vec<u32>, pos: usize, head: GlimmerHead, capture_taps: bool },
    PrefillChunkMm {
        toks: Vec<u32>,
        pos: usize,
        head: GlimmerHead,
        capture_taps: bool,
        mm_overrides: Arc<[(usize, Vec<f32>)]>,
    },
    PrefillSegmented {
        toks: Vec<u32>,
        pos0: usize,
        segs: Vec<(usize, usize)>,
    },
    Verify { toks: Vec<u32>, pos: usize, parents: Option<[u32; 16]> },
    VerifyLogits { toks: Vec<u32>, pos: usize, parents: Option<[u32; 16]> },
    Compact { pos: usize, path: [usize; GLIMMER_MAX_SMALL_M], keep: usize },
    StepM1 { tok: u32, pos: usize, head: GlimmerHead },
    VramUsed,
    Shutdown,
}

#[allow(dead_code)]
enum TpAck {
    Ok,
    Argmax(Vec<u32>),
    Logits(Vec<f32>),
    Vram(usize),
    Err(String),
}

#[derive(serde::Serialize, serde::Deserialize)]
struct GlQ4kClusterOpts {
    small_slot: usize,
    bulk_slot: usize,
    syncs_per_step: i32,
    dma_min_bytes: usize,
}

#[derive(serde::Serialize, serde::Deserialize)]
enum GlQ4kHeadWire {
    Skip,
    LastArgmax,
    LastLogits,
    AllArgmax,
    AllLogits,
}

impl From<GlimmerHead> for GlQ4kHeadWire {
    fn from(h: GlimmerHead) -> Self {
        match h {
            GlimmerHead::Skip => Self::Skip,
            GlimmerHead::LastArgmax => Self::LastArgmax,
            GlimmerHead::LastLogits => Self::LastLogits,
            GlimmerHead::AllArgmax => Self::AllArgmax,
            GlimmerHead::AllLogits => Self::AllLogits,
        }
    }
}

impl From<GlQ4kHeadWire> for GlimmerHead {
    fn from(h: GlQ4kHeadWire) -> Self {
        match h {
            GlQ4kHeadWire::Skip => Self::Skip,
            GlQ4kHeadWire::LastArgmax => Self::LastArgmax,
            GlQ4kHeadWire::LastLogits => Self::LastLogits,
            GlQ4kHeadWire::AllArgmax => Self::AllArgmax,
            GlQ4kHeadWire::AllLogits => Self::AllLogits,
        }
    }
}

#[derive(serde::Serialize, serde::Deserialize)]
enum GlQ4kRpcReq {
    Reset,
    VramUsed,
    PrefillChunk { toks: Vec<u32>, pos: usize, head: GlQ4kHeadWire, capture_taps: bool },
    PrefillChunkMm {
        toks: Vec<u32>,
        pos: usize,
        head: GlQ4kHeadWire,
        capture_taps: bool,
        mm_meta: Vec<(usize, usize)>,
    },
    PrefillSegmented { toks: Vec<u32>, pos0: usize, segs: Vec<(usize, usize)> },
    Verify { toks: Vec<u32>, pos: usize, parents: Option<[u32; 16]> },
    VerifyLogits { toks: Vec<u32>, pos: usize, parents: Option<[u32; 16]> },
    Compact { pos: usize, path: [usize; GLIMMER_MAX_SMALL_M], keep: usize },
    StepM1 { tok: u32, pos: usize, head: GlQ4kHeadWire },
}

#[derive(serde::Serialize, serde::Deserialize)]
enum GlQ4kRpcResp {
    Ok,
    Argmax(Vec<u32>),
    LogitsBlob,
    VerifyLogitsBlob,
    Vram(usize),
}

enum TpWorker {
    Local {
        cmd_tx: std::sync::mpsc::SyncSender<TpCmd>,
        ack_rx: std::sync::mpsc::Receiver<TpAck>,
        handle: Option<std::thread::JoinHandle<()>>,
    },
    Remote {
        master: std::sync::Mutex<ClusterMaster>,
        mailbox: Arc<RdmaMailbox>,
        peer_watch: Option<ClusterPeerWatch>,
        comm: Arc<GlimmerTpComm>,
        logits_dst_addr: usize,
        logits_dst_cap: usize,
        shut_down: std::sync::atomic::AtomicBool,
    },
}

impl TpWorker {
    fn shutdown_cluster(&mut self) {
        if let Self::Remote {
            master,
            mailbox,
            peer_watch,
            comm,
            shut_down,
            ..
        } = self
        {
            if shut_down.swap(true, std::sync::atomic::Ordering::AcqRel) {
                return;
            }
            if let Some(mut w) = peer_watch.take() {
                w.stop_and_join();
            }
            if let Ok(mut m) = master.lock() {
                m.shutdown_sync(DEFAULT_SHUTDOWN_TIMEOUT);
            }
            mailbox.abort();
            comm.abort_rdma();
        }
    }

    fn send(&self, cmd: TpCmd) -> Result<()> {
        match self {
            Self::Local { cmd_tx, .. } => {
                cmd_tx.send(cmd).context("send Glimmer TP command")
            }
            Self::Remote { master, comm, .. } => {
                comm.wake_rdma();
                let (req, blob): (GlQ4kRpcReq, Vec<u8>) = match cmd {
                    TpCmd::Reset => (GlQ4kRpcReq::Reset, Vec::new()),
                    TpCmd::VramUsed => (GlQ4kRpcReq::VramUsed, Vec::new()),
                    TpCmd::PrefillChunk { toks, pos, head, capture_taps } => (
                        GlQ4kRpcReq::PrefillChunk { toks, pos, head: head.into(), capture_taps },
                        Vec::new(),
                    ),
                    TpCmd::PrefillChunkMm { toks, pos, head, capture_taps, mm_overrides } => {
                        let mut mm_meta = Vec::with_capacity(mm_overrides.len());
                        let total_f32: usize = mm_overrides.iter().map(|(_, v)| v.len()).sum();
                        let mut blob = Vec::with_capacity(total_f32 * 4);
                        for (off, vals) in mm_overrides.iter() {
                            mm_meta.push((*off, vals.len()));
                            blob.extend_from_slice(bytemuck::cast_slice(vals));
                        }
                        (
                            GlQ4kRpcReq::PrefillChunkMm {
                                toks,
                                pos,
                                head: head.into(),
                                capture_taps,
                                mm_meta,
                            },
                            blob,
                        )
                    }
                    TpCmd::PrefillSegmented { toks, pos0, segs } => (
                        GlQ4kRpcReq::PrefillSegmented { toks, pos0, segs },
                        Vec::new(),
                    ),
                    TpCmd::Verify { toks, pos, parents } => (
                        GlQ4kRpcReq::Verify { toks, pos, parents },
                        Vec::new(),
                    ),
                    TpCmd::VerifyLogits { toks, pos, parents } => (
                        GlQ4kRpcReq::VerifyLogits { toks, pos, parents },
                        Vec::new(),
                    ),
                    TpCmd::Compact { pos, path, keep } => (
                        GlQ4kRpcReq::Compact { pos, path, keep },
                        Vec::new(),
                    ),
                    TpCmd::StepM1 { tok, pos, head } => (
                        GlQ4kRpcReq::StepM1 { tok, pos, head: head.into() },
                        Vec::new(),
                    ),
                    TpCmd::Shutdown => bail!("use shutdown_cluster() for remote Glimmer worker"),
                };
                let payload_json = serde_json::to_string(&req)?;
                let mut m = master.lock().map_err(|_| anyhow::anyhow!("Glimmer cluster master mutex poisoned"))?;
                m.conn_mut()
                    .send_frame(&ClusterCmd::Rpc { op: "glq4k".into(), payload_json }, &blob)
            }
        }
    }

    fn recv(&self) -> Result<TpAck> {
        match self {
            Self::Local { ack_rx, .. } => ack_rx.recv().context("recv Glimmer TP ack"),
            Self::Remote { master, logits_dst_addr, logits_dst_cap, .. } => {
                let mut m = master.lock().map_err(|_| anyhow::anyhow!("Glimmer cluster master mutex poisoned"))?;
                let (ack, blob): (ClusterAck, Vec<u8>) = m.conn_mut().recv_frame()?;
                match ack {
                    ClusterAck::Ok { payload_json } => {
                        let resp: GlQ4kRpcResp = serde_json::from_str(&payload_json)?;
                        match resp {
                            GlQ4kRpcResp::Ok => Ok(TpAck::Ok),
                            GlQ4kRpcResp::Argmax(v) => Ok(TpAck::Argmax(v)),
                            GlQ4kRpcResp::Vram(v) => Ok(TpAck::Vram(v)),
                            GlQ4kRpcResp::LogitsBlob => {
                                ensure!(blob.len() % 4 == 0, "Glimmer cluster logits blob misaligned ({})", blob.len());
                                let n = blob.len() / 4;
                                let mut out = vec![0.0f32; n];
                                bytemuck::cast_slice_mut::<f32, u8>(&mut out).copy_from_slice(&blob);
                                Ok(TpAck::Logits(out))
                            }
                            GlQ4kRpcResp::VerifyLogitsBlob => {
                                ensure!(
                                    blob.len() <= *logits_dst_cap,
                                    "Glimmer cluster VerifyLogitsBlob overflow ({} > {} B)",
                                    blob.len(),
                                    *logits_dst_cap
                                );
                                if !blob.is_empty() {
                                    unsafe {
                                        std::ptr::copy_nonoverlapping(
                                            blob.as_ptr(),
                                            *logits_dst_addr as *mut u8,
                                            blob.len(),
                                        );
                                    }
                                }
                                Ok(TpAck::Ok)
                            }
                        }
                    }
                    ClusterAck::Err { message } => Ok(TpAck::Err(message)),
                    other => bail!("unexpected Glimmer cluster ack: {other:?}"),
                }
            }
        }
    }
}

impl Drop for TpWorker {
    fn drop(&mut self) {
        match self {
            Self::Local { cmd_tx, handle, .. } => {
                let _ = cmd_tx.send(TpCmd::Shutdown);
                if let Some(h) = handle.take() {
                    let _ = h.join();
                }
            }
            Self::Remote { .. } => self.shutdown_cluster(),
        }
    }
}

pub struct TpNGlimmer {
    pub rank0: GlimmerRank,
    pub cfg: GlimmerCudaConfig,
    pub tp: usize,
    pub dflash: Option<DFlashCuda>,
    pub dflash_lm_head: Option<QscLinear>,
    pub tok_hist: Vec<u32>,
    pub mm_hist: Vec<u64>,
    dflash_valid_len: usize,
    pub last_prefix_hit: usize,
    workers: Vec<TpWorker>, // dropped before `full_logits_host` and `_comm`
    dev_names: Vec<String>,
    anchor_emb: DeviceBuffer,
    anchor_host: Vec<f32>,
    local_vocabs: Vec<usize>,
    vocab_offsets: Vec<usize>,
    full_logits_dev: DeviceBuffer,
    full_logits_host: HostMappedBuffer,
    _comm: Arc<GlimmerTpComm>,
}

impl TpNGlimmer {
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        devices: Vec<Device>,
        g: Arc<Gguf>,
        sc_path: &std::path::Path,
        ctx_len: usize,
        chunk: usize,
        draft_path: Option<&std::path::Path>,
    ) -> Result<Self> {
        let tp = devices.len();
        ensure!(tp == 2 || tp == 4, "TpNGlimmer requires TP=2 or TP=4 (got {tp})");
        let cfg = GlimmerCudaConfig::from_gguf(&g)?;
        let h = cfg.n_embd as usize;
        let syncs_per_step = 2 * cfg.n_layer as i32 * MAX_DMA_WAVES as i32 + 1;
        let mut ctxs = Vec::with_capacity(tp);
        for d in &devices {
            ctxs.push(Context::primary(d)?);
        }
        let small_slot = GLIMMER_MAX_SMALL_M * h;
        let bulk_slot = chunk.max(GLIMMER_MAX_SMALL_M) * h;
        let comm = Arc::new(GlimmerTpComm::open(&ctxs, small_slot, bulk_slot, syncs_per_step)?);
        let eps: Vec<GlimmerTpEndpoints> = comm.endpoints.clone();
        let sc_path_owned = sc_path.to_path_buf();

        // Open all ranks in parallel (host-side weight shard upload + sidecar reads).
        let ranks: Result<Vec<GlimmerRank>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(tp);
            for r in 0..tp {
                let g2 = g.clone();
                let sc_path2 = sc_path_owned.clone();
                let cfg2 = cfg.clone();
                let ep = eps[r].clone();
                let dev = devices[r];
                handles.push(scope.spawn(move || -> Result<GlimmerRank> {
                    let c = Context::primary(&dev)?;
                    let free_before = c.mem_info().map(|(f, _)| f).unwrap_or(0);
                    let sc = Sidecar::open(&sc_path2)
                        .with_context(|| format!("open sidecar {}", sc_path2.display()))?;
                    let shard = cfg2.shard(r, tp)?;
                    GlimmerRank::open(dev, g2, &sc, cfg2, shard, ctx_len, chunk, Some(ep), free_before)
                }));
            }
            let mut out = Vec::with_capacity(tp);
            for hnd in handles {
                match hnd.join() {
                    Ok(Ok(r)) => out.push(r),
                    Ok(Err(e)) => return Err(e),
                    Err(_) => bail!("Glimmer TP rank open thread panicked"),
                }
            }
            Ok(out)
        });
        let mut ranks = ranks?;
        let dev_names: Vec<String> = ranks.iter().map(|r| r.device_name()).collect();
        let local_vocabs: Vec<usize> = ranks.iter().map(|r| r.shard.local_vocab).collect();
        let mut vocab_offsets = Vec::with_capacity(tp);
        let mut voff = 0usize;
        for &lv in &local_vocabs {
            vocab_offsets.push(voff);
            voff += lv;
        }
        let rank0 = ranks.remove(0);
        rank0.ctx.bind()?;
        let full_logits_bytes = GLIMMER_MAX_SMALL_M * cfg.vocab_size as usize * 4;
        let full_logits_dev = DeviceBuffer::alloc(&rank0.ctx, full_logits_bytes)?;
        let full_logits_host = HostMappedBuffer::alloc_zeroed(&rank0.ctx, full_logits_bytes)?;
        let host_base_addr = full_logits_host.host_ptr() as usize;

        let mut workers = Vec::with_capacity(tp - 1);
        for (i, mut r) in ranks.into_iter().enumerate() {
            let worker_dst_addr = host_base_addr + GLIMMER_MAX_SMALL_M * vocab_offsets[i + 1] * 4;
            let (cmd_tx, cmd_rx) = std::sync::mpsc::sync_channel::<TpCmd>(4);
            let (ack_tx, ack_rx) = std::sync::mpsc::sync_channel::<TpAck>(4);
            let name = format!("lunatic-glimmer-tp{}", i + 1);
            let handle = std::thread::Builder::new()
                .name(name)
                .spawn(move || {
                    while let Ok(cmd) = cmd_rx.recv() {
                        let ack = match cmd {
                            TpCmd::Shutdown => break,
                            TpCmd::Reset => TpAck::Ok,
                            TpCmd::VramUsed => TpAck::Vram(r.vram_used_bytes()),
                            TpCmd::PrefillChunk { toks, pos, head, capture_taps } => {
                                match r.prefill_chunk(&toks, pos, head, capture_taps) {
                                    Ok(()) => match head {
                                        GlimmerHead::LastArgmax => match r.read_argmax(1) {
                                            Ok(v) => TpAck::Argmax(v),
                                            Err(e) => TpAck::Err(format!("{e:#}")),
                                        },
                                        GlimmerHead::LastLogits => match r.read_local_logits(1) {
                                            Ok(v) => TpAck::Logits(v),
                                            Err(e) => TpAck::Err(format!("{e:#}")),
                                        },
                                        _ => TpAck::Ok,
                                    },
                                    Err(e) => TpAck::Err(format!("{e:#}")),
                                }
                            }
                            TpCmd::PrefillChunkMm { toks, pos, head, capture_taps, mm_overrides } => {
                                let refs: Vec<(usize, &[f32])> =
                                    mm_overrides.iter().map(|(o, v)| (*o, v.as_slice())).collect();
                                match r.prefill_chunk_mm(&toks, pos, head, capture_taps, &refs) {
                                    Ok(()) => match head {
                                        GlimmerHead::LastArgmax => match r.read_argmax(1) {
                                            Ok(v) => TpAck::Argmax(v),
                                            Err(e) => TpAck::Err(format!("{e:#}")),
                                        },
                                        GlimmerHead::LastLogits => match r.read_local_logits(1) {
                                            Ok(v) => TpAck::Logits(v),
                                            Err(e) => TpAck::Err(format!("{e:#}")),
                                        },
                                        _ => TpAck::Ok,
                                    },
                                    Err(e) => TpAck::Err(format!("{e:#}")),
                                }
                            }
                            TpCmd::PrefillSegmented { toks, pos0, segs } => {
                                match r.prefill_segmented(&toks, pos0, &segs) {
                                    Ok(v) => TpAck::Logits(v),
                                    Err(e) => TpAck::Err(format!("{e:#}")),
                                }
                            }
                            TpCmd::Compact { pos, path, keep } => {
                                match r.compact_path(pos, &path[..keep]) {
                                    Ok(()) => TpAck::Ok,
                                    Err(e) => TpAck::Err(format!("{e:#}")),
                                }
                            }
                            TpCmd::Verify { toks, pos, parents } => {
                                match r.verify_rows(&toks, pos, false, parents.as_ref()) {
                                    Ok(_) => TpAck::Ok,
                                    Err(e) => TpAck::Err(format!("{e:#}")),
                                }
                            }
                            TpCmd::VerifyLogits { toks, pos, parents } => {
                                match r.verify_rows_scaled_to_host(
                                    &toks,
                                    pos,
                                    false,
                                    parents.as_ref(),
                                    worker_dst_addr as *mut u8,
                                ) {
                                    Ok(()) => TpAck::Ok,
                                    Err(e) => TpAck::Err(format!("{e:#}")),
                                }
                            }
                            TpCmd::StepM1 { tok, pos, head } => match r.step_m1(tok, pos, head) {
                                Ok(()) => match head {
                                    GlimmerHead::LastArgmax => match r.read_argmax(1) {
                                        Ok(v) => TpAck::Argmax(v),
                                        Err(e) => TpAck::Err(format!("{e:#}")),
                                    },
                                    GlimmerHead::LastLogits => match r.read_local_logits(1) {
                                        Ok(v) => TpAck::Logits(v),
                                        Err(e) => TpAck::Err(format!("{e:#}")),
                                    },
                                    _ => TpAck::Ok,
                                },
                                Err(e) => TpAck::Err(format!("{e:#}")),
                            },
                        };
                        if ack_tx.send(ack).is_err() {
                            break;
                        }
                    }
                })?;
            workers.push(TpWorker::Local { cmd_tx, ack_rx, handle: Some(handle) });
        }

        let anchor_emb = DeviceBuffer::alloc(&rank0.ctx, align_bytes(h * 2))?;
        let anchor_host = vec![0.0f32; h];
        let mut me = Self {
            rank0,
            cfg,
            tp,
            dflash: None,
            dflash_lm_head: None,
            tok_hist: Vec::new(),
            mm_hist: Vec::new(),
            dflash_valid_len: 0,
            last_prefix_hit: 0,
            workers,
            dev_names,
            anchor_emb,
            anchor_host,
            local_vocabs,
            vocab_offsets,
            full_logits_dev,
            full_logits_host,
            _comm: comm,
        };
        if let Some(dp) = draft_path {
            me.attach_dflash(dp)?;
        }
        Ok(me)
    }

    /// Open a 2-node RoCEv2 RDMA `TP=2` `TpNGlimmer` (`Q4_K`/`Q8_0`, preserving multimodal vision forwarding).
    #[allow(clippy::too_many_arguments)]
    pub fn open_cluster(
        device: Device,
        g: Arc<Gguf>,
        sc_path: &std::path::Path,
        ctx_len: usize,
        chunk: usize,
        draft_path: Option<&std::path::Path>,
        peer: &PeerSpec,
    ) -> Result<Self> {
        let cfg = GlimmerCudaConfig::from_gguf(&g)?;
        let h = cfg.n_embd as usize;
        let syncs_per_step = 2 * cfg.n_layer as i32 * MAX_DMA_WAVES as i32 + 1;
        let small_slot = GLIMMER_MAX_SMALL_M * h;
        let bulk_slot = chunk.max(GLIMMER_MAX_SMALL_M) * h;
        let dma_min_bytes: usize = std::env::var("LUNATIC_GLIMMER_DMA_MIN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(96 * 1024);

        let model_abs = resolve_cluster_path(&g.path)?.to_string_lossy().into_owned();
        let opts = GlQ4kClusterOpts {
            small_slot,
            bulk_slot,
            syncs_per_step,
            dma_min_bytes,
        };
        let hs = ClusterHandshake::new(
            ClusterEngineKind::GlimmerQ4k,
            model_abs,
            None,
            None,
            ctx_len,
            chunk,
            0,
            serde_json::to_string(&opts)?,
        );
        let mut master = ClusterMaster::connect_or_spawn(peer, &hs)?;
        let peer_ip = peer
            .peer_ip_hint()
            .and_then(|s| s.parse::<std::net::Ipv4Addr>().ok());

        let ctx = Context::primary(&device)?;
        let (mut comm, mailbox) = GlimmerTpComm::open_rdma_with_peer_ip(
            &ctx,
            0,
            small_slot,
            bulk_slot,
            syncs_per_step,
            peer_ip,
            |local_hs| master.exchange_rdma(local_hs),
        )?;
        for ep in &mut comm.endpoints {
            ep.dma_min_bytes = dma_min_bytes;
        }
        let comm = Arc::new(comm);
        let ep0 = comm.endpoints[0].clone();

        let free_before = ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
        let sc = Sidecar::open(sc_path)
            .with_context(|| format!("open sidecar {}", sc_path.display()))?;
        let shard0 = cfg.shard(0, 2)?;
        let shard1 = cfg.shard(1, 2)?;
        let rank0 = GlimmerRank::open(
            device,
            g,
            &sc,
            cfg.clone(),
            shard0,
            ctx_len,
            chunk,
            Some(ep0),
            free_before,
        )?;

        let (init_ack, _): (ClusterAck, Vec<u8>) = master.conn_mut().recv_frame()?;
        let r1_dev_name = match init_ack {
            ClusterAck::Ok { payload_json } => {
                let v: serde_json::Value = serde_json::from_str(&payload_json)?;
                v.get("dev_name")
                    .and_then(|s| s.as_str())
                    .unwrap_or("remote-gpu")
                    .to_string()
            }
            ClusterAck::Err { message } => bail!("GlimmerQ4k cluster rank 1 init failed: {message}"),
            other => bail!("unexpected GlimmerQ4k cluster init ack: {other:?}"),
        };

        let watch_stream = master.conn_mut().try_clone_stream()?;
        let peer_watch = ClusterPeerWatch::start_glimmer(
            watch_stream,
            Arc::clone(&comm),
            Arc::clone(&mailbox),
            "glimmer-q4k-r0",
        )?;

        let dev_names = vec![rank0.device_name(), r1_dev_name];
        let local_vocabs = vec![rank0.shard.local_vocab, shard1.local_vocab];
        let vocab_offsets = vec![0, rank0.shard.local_vocab];
        rank0.ctx.bind()?;
        let full_logits_bytes = GLIMMER_MAX_SMALL_M * cfg.vocab_size as usize * 4;
        let full_logits_dev = DeviceBuffer::alloc(&rank0.ctx, full_logits_bytes)?;
        let full_logits_host = HostMappedBuffer::alloc_zeroed(&rank0.ctx, full_logits_bytes)?;
        let logits_dst_addr =
            full_logits_host.host_ptr() as usize + GLIMMER_MAX_SMALL_M * vocab_offsets[1] * 4;
        let logits_dst_cap = GLIMMER_MAX_SMALL_M * shard1.local_vocab * 4;

        let worker = TpWorker::Remote {
            master: std::sync::Mutex::new(master),
            mailbox,
            peer_watch: Some(peer_watch),
            comm: Arc::clone(&comm),
            logits_dst_addr,
            logits_dst_cap,
            shut_down: std::sync::atomic::AtomicBool::new(false),
        };

        let anchor_emb = DeviceBuffer::alloc(&rank0.ctx, align_bytes(h * 2))?;
        let anchor_host = vec![0.0f32; h];
        let mut me = Self {
            rank0,
            cfg,
            tp: 2,
            dflash: None,
            dflash_lm_head: None,
            tok_hist: Vec::new(),
            mm_hist: Vec::new(),
            dflash_valid_len: 0,
            last_prefix_hit: 0,
            workers: vec![worker],
            dev_names,
            anchor_emb,
            anchor_host,
            local_vocabs,
            vocab_offsets,
            full_logits_dev,
            full_logits_host,
            _comm: comm,
        };
        if let Some(dp) = draft_path {
            me.attach_dflash(dp)?;
        }
        Ok(me)
    }

    pub fn is_cluster(&self) -> bool {
        self._comm.is_rdma
    }

    pub fn shutdown_cluster(&mut self) {
        for w in &mut self.workers {
            w.shutdown_cluster();
        }
    }

    fn rdma_lost_err(&self) -> anyhow::Error {
        let detail = self
            ._comm
            .rdma_last_error()
            .unwrap_or_else(|| "GlimmerQ4k RDMA proxy aborted".to_string());
        anyhow::Error::new(ClusterPeerLost(detail))
    }

    fn finish_workers<T>(&self, r0: Result<T>) -> Result<(T, Vec<TpAck>)> {
        let acks = self.wait_workers();
        if self._comm.is_rdma_aborted() {
            return Err(self.rdma_lost_err());
        }
        let val = r0?;
        let acks = acks?;
        Ok((val, acks))
    }

    pub fn device_summary(&self) -> String {
        if self._comm.is_rdma {
            format!("TP=2 RDMA ({})", self.dev_names.join(" + "))
        } else {
            format!("TP={} ({})", self.tp, self.dev_names.join(" + "))
        }
    }

    /// Canonical weight format of the trunk projections (e.g. `q4_k`, `q8_0`).
    pub fn quant_label(&self) -> &'static str {
        self.rank0.quant_label()
    }

    pub fn vram_used_per_rank(&self) -> Result<Vec<usize>> {
        let mut out = vec![self.rank0.vram_used_bytes()];
        for w in &self.workers {
            w.send(TpCmd::VramUsed)?;
        }
        for w in &self.workers {
            match w.recv()? {
                TpAck::Vram(v) => out.push(v),
                TpAck::Err(e) => bail!("Glimmer TP rank error: {e}"),
                _ => bail!("unexpected Glimmer TP ack (expected vram)"),
            }
        }
        Ok(out)
    }

    fn send_workers(&self, mut mk: impl FnMut() -> TpCmd) -> Result<()> {
        for w in &self.workers {
            w.send(mk())?;
        }
        Ok(())
    }

    fn wait_workers(&self) -> Result<Vec<TpAck>> {
        let mut acks = Vec::with_capacity(self.workers.len());
        for w in &self.workers {
            let ack = w.recv()?;
            if let TpAck::Err(e) = &ack {
                bail!("Glimmer TP rank error: {e}");
            }
            acks.push(ack);
        }
        Ok(acks)
    }

    fn combine_logits(&self, local0: Vec<f32>, acks: &[TpAck], rows: usize) -> Vec<f32> {
        let vocab = self.cfg.vocab_size as usize;
        let mut out = vec![0.0f32; rows * vocab];
        let mut shards: Vec<&[f32]> = Vec::with_capacity(self.tp);
        shards.push(&local0);
        for a in acks {
            if let TpAck::Logits(v) = a {
                shards.push(v);
            }
        }
        for r in 0..rows {
            let mut off = 0usize;
            for (i, sh) in shards.iter().enumerate() {
                let lv = self.local_vocabs[i];
                out[r * vocab + off..r * vocab + off + lv]
                    .copy_from_slice(&sh[r * lv..(r + 1) * lv]);
                off += lv;
            }
        }
        let scale = self.cfg.logit_scale;
        let cap = self.cfg.final_logit_softcapping;
        for v in &mut out {
            *v *= scale;
            if cap > 0.0 {
                *v = (*v / cap).tanh() * cap;
            }
        }
        out
    }

    fn want_tiled_dflash(&self, draft_path: &std::path::Path) -> bool {
        if std::env::var("LUNATIC_DFLASH_TILED").ok().as_deref() == Some("0") {
            return false;
        }
        let len = draft_path.metadata().map(|m| m.len() as usize).unwrap_or(0);
        let (free, _) = self.rank0.ctx.mem_info().unwrap_or((0, 0));
        len > 0 && free > len.saturating_mul(2).saturating_add(2usize << 30)
    }

    pub fn attach_dflash(&mut self, draft_path: &std::path::Path) -> Result<()> {
        let sc_path = self.rank0.g.path.with_extension("qsc");
        let sc = Sidecar::open(&sc_path).with_context(|| format!("open sidecar {}", sc_path.display()))?;
        let full = if self.tp > 1 {
            Some(QscLinear::upload_full(&self.rank0.ctx, &sc, "output.weight", None, false)?)
        } else {
            None
        };
        let want_tiled = self.want_tiled_dflash(draft_path);
        let df = DFlashCuda::open_from_path_opts(
            &self.rank0.ctx,
            draft_path,
            self.rank0.g.as_ref(),
            &sc,
            self.cfg.vocab_size as usize,
            self.rank0.ctx_cap,
            self.rank0.chunk.max(GLIMMER_MAX_SMALL_M).max(64),
            want_tiled,
            self.rank0.tree_inv_temp(),
        )?;
        ensure!(
            df.cfg.n_embd == self.cfg.n_embd as usize,
            "DFlash H={} != Glimmer H={}",
            df.cfg.n_embd,
            self.cfg.n_embd
        );
        let target_layers = df.cfg.target_layers.clone();
        self.rank0.set_dflash_taps(df.d_taps.ptr(), target_layers);
        self.dflash_lm_head = full;
        self.dflash = Some(df);
        Ok(())
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.is_some()
    }

    pub fn dflash_summary(&self) -> Option<String> {
        self.dflash.as_ref().map(|d| format!("dflash2 bs={}", d.cfg.block_size))
    }

    pub fn pos(&self) -> usize {
        self.tok_hist.len()
    }

    pub fn reset(&mut self) -> Result<()> {
        self.tok_hist.clear();
        self.mm_hist.clear();
        self.dflash_valid_len = 0;
        self.last_prefix_hit = 0;
        if let Some(df) = &mut self.dflash {
            let lm = self.dflash_lm_head.as_ref().unwrap_or(&self.rank0.w_output);
            df.reset_glimmer(&self.rank0.kernels, &self.rank0.stream, lm)?;
        }
        self.send_workers(|| TpCmd::Reset)?;
        self.wait_workers()?;
        Ok(())
    }

    fn restore_live_prefix(&mut self, ids: &[u32], digests: &[u64], need_dflash: bool) -> Result<usize> {
        self.restore_live_prefix_ex(ids, digests, need_dflash, false)
    }

    fn restore_live_prefix_ex(
        &mut self,
        ids: &[u32],
        digests: &[u64],
        need_dflash: bool,
        allow_exact: bool,
    ) -> Result<usize> {
        let max_valid = if need_dflash { self.dflash_valid_len } else { self.tok_hist.len() };
        let hit = live_prefix_hit_ex(
            &self.tok_hist,
            &self.mm_hist,
            ids,
            digests,
            self.cfg.n_swa as usize,
            self.rank0.swa_ring_len,
            max_valid,
            allow_exact,
        );
        if hit == 0 {
            self.reset()?;
            return Ok(0);
        }
        self.tok_hist.truncate(hit);
        self.mm_hist.truncate(hit);
        self.dflash_valid_len = self.dflash_valid_len.min(hit);
        if let Some(df) = &mut self.dflash {
            df.committed_len = self.dflash_valid_len;
        }
        self.last_prefix_hit = hit;
        Ok(hit)
    }

    fn record_text_tok(&mut self, pos: usize, tok: u32) {
        if self.tok_hist.len() <= pos {
            self.tok_hist.resize(pos + 1, 0);
            self.mm_hist.resize(pos + 1, 0);
        }
        self.tok_hist[pos] = tok;
        self.mm_hist[pos] = 0;
    }

    fn prepare_anchor(&mut self, tok: u32) -> Result<()> {
        let h = self.cfg.n_embd as usize;
        let t = self
            .rank0
            .g
            .tensors
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .context("missing token_embd.weight")?;
        let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let row_bytes = (h / be) * bb;
        let raw = self.rank0.g.tensor_bytes("token_embd.weight")?;
        let b = tok as usize * row_bytes;
        ensure!(b + row_bytes <= raw.len(), "token_embd row {tok} out of range");
        if canon == Canonical::Q4K && h % 256 == 0 {
            dequant_q4k_row_fast(&raw[b..b + row_bytes], &mut self.anchor_host);
        } else {
            dequant_row(canon, &raw[b..b + row_bytes], &mut self.anchor_host);
        }
        let mut bf = vec![0u8; h * 2];
        for (i, &v) in self.anchor_host.iter().enumerate() {
            let bits = half::bf16::from_f32(v).to_bits().to_le_bytes();
            bf[i * 2] = bits[0];
            bf[i * 2 + 1] = bits[1];
        }
        self.anchor_emb.write_async(0, &bf, &self.rank0.stream)?;
        Ok(())
    }

    fn dflash_commit_prefill(&mut self, pos: usize, slice: &[u32]) -> Result<()> {
        if self.dflash.is_none() {
            return Ok(());
        }
        {
            let df = self.dflash.as_mut().unwrap();
            let mut r = 0usize;
            while r < slice.len() {
                let cnt = (slice.len() - r).min(GLIMMER_MAX_SMALL_M);
                df.commit_taps_async(&self.rank0.kernels, &self.rank0.stream, pos + r, r, cnt)?;
                r += cnt;
            }
            let lm_ref = self.dflash_lm_head.as_ref().unwrap_or(&self.rank0.w_output);
            df.ensure_shortlist_tokens_async(&self.rank0.kernels, &self.rank0.stream, lm_ref, slice)?;
        }
        self.rank0.stream.synchronize()?;
        if self.dflash_valid_len == pos {
            self.dflash_valid_len = pos + slice.len();
        }
        Ok(())
    }

    pub fn prefill(&mut self, prompt: &[u32], capture_taps: bool) -> Result<u32> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut pos = self.tok_hist.len();
        ensure!(pos + prompt.len() <= self.rank0.ctx_cap, "prompt exceeds ctx");
        let mut off = 0usize;
        let mut last_tok = 0u32;
        while off < prompt.len() {
            let take = (prompt.len() - off).min(self.rank0.chunk);
            let slice = &prompt[off..off + take];
            let is_last = off + take == prompt.len();
            let head = if is_last { GlimmerHead::LastArgmax } else { GlimmerHead::Skip };
            let toks_v = slice.to_vec();
            self.send_workers(|| TpCmd::PrefillChunk {
                toks: toks_v.clone(),
                pos,
                head,
                capture_taps: false,
            })?;
            let r0 = (|| -> Result<()> {
                self.rank0
                    .prefill_chunk(slice, pos, head, capture_taps && self.dflash.is_some())?;
                if capture_taps && self.dflash.is_some() {
                    self.dflash_commit_prefill(pos, slice)?;
                }
                Ok(())
            })();
            let (_, _acks) = self.finish_workers(r0)?;
            self.tok_hist.extend_from_slice(slice);
            self.mm_hist.resize(self.tok_hist.len(), 0);
            pos += take;
            off += take;
            if is_last {
                let arg = self.rank0.read_argmax(1)?;
                last_tok = arg[0];
            }
        }
        Ok(last_tok)
    }

    pub fn prefill_logits(&mut self, prompt: &[u32], capture_taps: bool) -> Result<Vec<f32>> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut pos = self.tok_hist.len();
        ensure!(pos + prompt.len() <= self.rank0.ctx_cap, "prompt exceeds ctx");
        let mut off = 0usize;
        while off < prompt.len() {
            let take = (prompt.len() - off).min(self.rank0.chunk);
            let slice = &prompt[off..off + take];
            let is_last = off + take == prompt.len();
            let head = if is_last { GlimmerHead::LastLogits } else { GlimmerHead::Skip };
            let toks_v = slice.to_vec();
            self.send_workers(|| TpCmd::PrefillChunk {
                toks: toks_v.clone(),
                pos,
                head,
                capture_taps: false,
            })?;
            let r0 = (|| -> Result<()> {
                self.rank0
                    .prefill_chunk(slice, pos, head, capture_taps && self.dflash.is_some())?;
                if capture_taps && self.dflash.is_some() {
                    self.dflash_commit_prefill(pos, slice)?;
                }
                Ok(())
            })();
            let (_, acks) = self.finish_workers(r0)?;
            self.tok_hist.extend_from_slice(slice);
            self.mm_hist.resize(self.tok_hist.len(), 0);
            pos += take;
            off += take;
            if is_last {
                let local = self.rank0.read_local_logits(1)?;
                return Ok(self.combine_logits(local, &acks, 1));
            }
        }
        bail!("prefill_logits: empty loop")
    }

    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        self.send_workers(|| TpCmd::StepM1 { tok, pos, head: GlimmerHead::LastArgmax })?;
        let r0 = self.rank0.step_m1(tok, pos, GlimmerHead::LastArgmax);
        let (_, _acks) = self.finish_workers(r0)?;
        let arg = self.rank0.read_argmax(1)?;
        self.record_text_tok(pos, tok);
        Ok(arg[0])
    }

    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        self.send_workers(|| TpCmd::StepM1 { tok, pos, head: GlimmerHead::LastLogits })?;
        let r0 = self.rank0.step_m1(tok, pos, GlimmerHead::LastLogits);
        let (_, acks) = self.finish_workers(r0)?;
        let local = self.rank0.read_local_logits(1)?;
        let logits = self.combine_logits(local, &acks, 1);
        let arg = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, _)| i as u32)
            .unwrap_or(0);
        self.record_text_tok(pos, tok);
        Ok((arg, logits))
    }

    pub fn verify_block_greedy(&mut self, toks: &[u32], pos: usize, capture_taps: bool) -> Result<Vec<u32>> {
        self.verify_rows(toks, pos, capture_taps, None)
    }

    fn verify_rows(&mut self, toks: &[u32], pos: usize, capture_taps: bool, parents: Option<&[u32; 16]>) -> Result<Vec<u32>> {
        self.send_workers(|| TpCmd::Verify { toks: toks.to_vec(), pos, parents: parents.copied() })?;
        let r0 = self.rank0.verify_rows(toks, pos, capture_taps && self.dflash.is_some(), parents);
        let (preds, _) = self.finish_workers(r0)?;
        Ok(preds)
    }

    /// Run `AllLogits` verify across all TP ranks, gather scaled/softcapped shards to GPU 0 via pinned DMA,
    /// and sample all rows on GPU 0 via `ink2_sample_rows_f32` with depth-indexed seeds (~1 ms total).
    #[allow(clippy::too_many_arguments)]
    fn verify_and_sample_path(
        &mut self,
        batch: &mut [u32],
        pos: usize,
        capture_taps: bool,
        parents: Option<&[u32; 16]>,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
    ) -> Result<([usize; GLIMMER_MAX_SMALL_M], usize, u32)> {
        let m = batch.len();
        let vocab = self.cfg.vocab_size as usize;
        self.send_workers(|| TpCmd::VerifyLogits {
            toks: batch.to_vec(),
            pos,
            parents: parents.copied(),
        })?;
        let r0 = (|| -> Result<()> {
            self.rank0.verify_rows_head(
                batch,
                pos,
                capture_taps && self.dflash.is_some(),
                parents,
                GlimmerHead::AllLogits,
            )?;
            self.rank0.scale_softcap_local_logits(m)?;
            // Copy rank 0's own `[m, local_vocab_0]` shard into `full_logits_dev` inside GDDR6X while workers DMA.
            let lv0 = self.local_vocabs[0];
            let lv0_bytes = lv0 * 4;
            for row in 0..m {
                let src = self.rank0.scratch.logits.ptr() + (row * lv0_bytes) as u64;
                let dst = self.full_logits_dev.ptr() + (row * vocab * 4) as u64;
                crate::runtime::copy_dtod_async(dst, src, lv0_bytes, &self.rank0.stream)?;
            }
            Ok(())
        })();
        self.finish_workers(r0)?;
        // DMA each worker's already-scaled/softcapped shard from pinned host memory into `full_logits_dev`.
        let host_base = self.full_logits_host.host_ptr() as usize;
        for i in 1..self.tp {
            let lv = self.local_vocabs[i];
            let voff = self.vocab_offsets[i];
            let lv_bytes = lv * 4;
            let src_base = host_base + GLIMMER_MAX_SMALL_M * voff * 4;
            for row in 0..m {
                let src = (src_base + row * lv_bytes) as *const u8;
                let dst = self.full_logits_dev.ptr() + ((row * vocab + voff) * 4) as u64;
                unsafe {
                    crate::runtime::copy_htod_raw_async(dst, src, lv_bytes, &self.rank0.stream)?;
                }
            }
        }
        let preds = self.rank0.sample_scaled_logits_gpu(
            self.full_logits_dev.ptr(),
            vocab,
            m,
            cfg,
            base_seed,
            start_out_idx,
            parents,
        )?;
        Ok(accepted_path(batch, &preds, parents))
    }

    fn compact_path(&self, pos: usize, path: [usize; GLIMMER_MAX_SMALL_M], keep: usize) -> Result<()> {
        // Source rows increase strictly, so an unchanged last row implies
        // an identity gather. Worker streams order the gather before the
        // next verify. Only rank zero owns taps; no KV crosses PCIe.
        if path[keep - 1] == keep - 1 { return Ok(()); }
        self.send_workers(|| TpCmd::Compact { pos, path, keep })?;
        let r0 = self.rank0.compact_path(pos, &path[..keep]);
        self.finish_workers(r0)?;
        Ok(())
    }

    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        let zeros = vec![0u64; ids.len()];
        let hit = self.restore_live_prefix(ids, &zeros, false)?;
        let logits = self.prefill_logits(&ids[hit..], false)?;
        Ok((logits, hit))
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        if prefix.is_empty() {
            return Ok(0);
        }
        let zeros = vec![0u64; prefix.len()];
        let hit = self.restore_live_prefix_ex(prefix, &zeros, false, true)?;
        if hit < prefix.len() {
            let _ = self.prefill_logits(&prefix[hit..], false)?;
        }
        Ok(hit)
    }

    pub fn eval_logits_batch(
        &mut self,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        ensure!(!suffixes.iter().any(|s| s.is_empty()), "empty suffix in eval_logits_batch");
        let seq_fallback = |this: &mut Self| -> Result<(Vec<Vec<f32>>, usize)> {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_cached = 0usize;
            for suf in suffixes {
                let mut full = Vec::with_capacity(prefix.len() + suf.len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suf);
                let (logits, hit) = this.eval_logits(&full)?;
                total_cached += hit;
                out.push(logits);
            }
            Ok((out, total_cached))
        };
        if prefix.is_empty() || suffixes.len() == 1 {
            return seq_fallback(self);
        }
        let pos0 = prefix.len();
        for suf in suffixes {
            ensure!(
                pos0 + suf.len() <= self.rank0.ctx_cap,
                "prompt len {} exceeds ctx {}",
                pos0 + suf.len(),
                self.rank0.ctx_cap
            );
        }
        let swa_free = self.rank0.swa_ring_len.saturating_sub(self.cfg.n_swa as usize);
        let glob_free = self.rank0.ctx_cap.saturating_sub(pos0);
        let eff_cap = self.rank0.chunk.min(swa_free).min(glob_free);
        if eff_cap < 2 {
            return seq_fallback(self);
        }

        // 1. Prime `prefix` once across all ranks into `[0..pos0)`.
        let zeros = vec![0u64; pos0];
        let prefix_hit = self.restore_live_prefix_ex(prefix, &zeros, false, true)?;
        if prefix_hit < pos0 {
            let mut off = prefix_hit;
            while off < pos0 {
                let take = (pos0 - off).min(self.rank0.chunk);
                let slice = &prefix[off..off + take];
                let toks_v = slice.to_vec();
                self.send_workers(|| TpCmd::PrefillChunk {
                    toks: toks_v.clone(),
                    pos: off,
                    head: GlimmerHead::Skip,
                    capture_taps: false,
                })?;
                let r0 = self.rank0.prefill_chunk(slice, off, GlimmerHead::Skip, false);
                let _ = self.finish_workers(r0)?;
                self.tok_hist.extend_from_slice(slice);
                self.mm_hist.resize(self.tok_hist.len(), 0);
                off += take;
            }
        }
        self.tok_hist.truncate(pos0);
        self.mm_hist.truncate(pos0);
        self.dflash_valid_len = self.dflash_valid_len.min(pos0);

        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut pending: Vec<usize> = Vec::with_capacity(suffixes.len());
        let mut oversized: Vec<usize> = Vec::new();
        for (i, suf) in suffixes.iter().enumerate() {
            if suf.len() > eff_cap {
                oversized.push(i);
            } else {
                pending.push(i);
            }
        }
        let mut total_cached = prefix_hit + pending.len().saturating_sub(1) * pos0;
        let vocab = self.cfg.vocab_size as usize;
        let scale = self.cfg.logit_scale;
        let cap = self.cfg.final_logit_softcapping;

        let mut cursor = 0usize;
        while cursor < pending.len() {
            let mut batch: Vec<usize> = Vec::new();
            let mut sub_n = 0usize;
            while cursor < pending.len() && batch.len() < GLIMMER_MAX_SMALL_M {
                let idx = pending[cursor];
                let len = suffixes[idx].len();
                if sub_n + len > eff_cap {
                    break;
                }
                batch.push(idx);
                sub_n += len;
                cursor += 1;
            }
            let mut packed_toks = Vec::with_capacity(sub_n);
            let mut segs = Vec::with_capacity(batch.len());
            for &idx in &batch {
                let off = packed_toks.len();
                let suf = suffixes[idx];
                packed_toks.extend_from_slice(suf);
                segs.push((off, suf.len()));
            }
            let toks_v = packed_toks.clone();
            let segs_v = segs.clone();
            self.send_workers(|| TpCmd::PrefillSegmented {
                toks: toks_v.clone(),
                pos0,
                segs: segs_v.clone(),
            })?;
            let r0 = self.rank0.prefill_segmented(&packed_toks, pos0, &segs);
            let (l0, acks) = self.finish_workers(r0)?;
            let mut rank_logits: Vec<Vec<f32>> = Vec::with_capacity(self.tp);
            rank_logits.push(l0);
            for a in acks {
                match a {
                    TpAck::Logits(v) => rank_logits.push(v),
                    _ => bail!("unexpected TpAck in eval_logits_batch"),
                }
            }
            for (s, &idx) in batch.iter().enumerate() {
                let mut full = Vec::with_capacity(vocab);
                for (r_idx, r_buf) in rank_logits.iter().enumerate() {
                    let lv = self.local_vocabs[r_idx];
                    let slice = &r_buf[s * lv..(s + 1) * lv];
                    for &v in slice {
                        let mut x = v * scale;
                        if cap > 0.0 {
                            x = (x / cap).tanh() * cap;
                        }
                        full.push(x);
                    }
                }
                full.truncate(vocab);
                results[idx] = Some(full);
            }
        }
        for idx in oversized {
            let mut full = Vec::with_capacity(pos0 + suffixes[idx].len());
            full.extend_from_slice(prefix);
            full.extend_from_slice(suffixes[idx]);
            let (logits, hit) = self.eval_logits(&full)?;
            total_cached += hit;
            results[idx] = Some(logits);
        }
        Ok((results.into_iter().map(|r| r.unwrap()).collect(), total_cached))
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32]) -> Result<usize> {
        let zeros = vec![0u64; prompt.len()];
        let need_df = self.dflash.is_some() && !crate::runner::env_flag("LUNATIC_NO_DFLASH");
        self.restore_live_prefix(prompt, &zeros, need_df)
    }

    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let has_pp = sample.is_some_and(|(cfg, _)| cfg.has_presence_penalty());
        let sampling = sample.filter(|(cfg, _)| !cfg.is_greedy());
        if !has_pp && self.dflash.is_some() {
            return self.generate_stream_dflash_opt(prompt, max_new, sampling, sink);
        }
        let mut stats = CudaSpecStats::default();
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.cfg.vocab_size as usize,
        );
        let t0 = std::time::Instant::now();
        let mut next_tok;
        if let Some((cfg, seed)) = sampling {
            let mut logits = self.prefill_logits(prompt, false)?;
            let mut rng = inkling_sample_seed(seed, 0);
            next_tok = crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp);
        } else {
            next_tok = self.prefill(prompt, false)?;
        }
        pp.record(next_tok);
        stats.prefill_secs = t0.elapsed().as_secs_f64();
        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        while emitted < max_new && pos < self.rank0.ctx_cap {
            let tv = std::time::Instant::now();
            if let Some((cfg, seed)) = sampling {
                let (_, mut logits) = self.step_logits(next_tok, pos)?;
                let mut rng = inkling_sample_seed(seed, emitted);
                next_tok = crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp);
            } else {
                next_tok = self.step_m1(next_tok, pos)?;
            }
            pp.record(next_tok);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
            emitted += 1;
            if !sink(next_tok) {
                break;
            }
        }
        Ok(stats)
    }

    pub fn generate_stream_dflash(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate_stream_dflash_opt(prompt, max_new, None, sink)
    }

    fn generate_stream_dflash_opt(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sampling: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        ensure!(self.dflash.is_some(), "generate_stream_dflash requires DFlash");
        let t0 = std::time::Instant::now();
        let next_tok = if let Some((cfg, seed)) = sampling {
            let logits = self.prefill_logits(prompt, true)?;
            let mut rng = inkling_sample_seed(seed, 0);
            sample_host_logits(&logits, cfg, &mut rng)
        } else {
            self.prefill(prompt, true)?
        };
        let prefill_secs = t0.elapsed().as_secs_f64();
        self.decode_after_prefill_dflash(next_tok, prefill_secs, max_new, sampling, sink)
    }

    fn decode_after_prefill_dflash(
        &mut self,
        mut next_tok: u32,
        prefill_secs: f64,
        max_new: usize,
        sampling: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let mut stats = CudaSpecStats { prefill_secs, ..Default::default() };
        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        let tree = self.dflash.as_ref().unwrap().tree_inv_temp.is_some();
        let cfg_bs = self.dflash.as_ref().unwrap().cfg.block_size.min(GLIMMER_MAX_SMALL_M);
        let req_bs: usize = std::env::var("LUNATIC_DFLASH_BLOCK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(cfg_bs)
            .clamp(2, cfg_bs);
        while emitted < max_new && pos < self.rank0.ctx_cap {
            let rem_ctx = self.rank0.ctx_cap - pos;
            let rem_gen = max_new - emitted;
            let block_len = req_bs.min(rem_ctx).min(rem_gen + 1);
            if block_len < 2 {
                let tv = std::time::Instant::now();
                let pred = if let Some((cfg, seed)) = sampling {
                    let (_, logits) = self.step_logits(next_tok, pos)?;
                    let mut rng = inkling_sample_seed(seed, emitted);
                    sample_host_logits(&logits, cfg, &mut rng)
                } else {
                    self.step_m1(next_tok, pos)?
                };
                stats.verify_secs += tv.elapsed().as_secs_f64();
                stats.rounds += 1;
                pos += 1;
                emitted += 1;
                next_tok = pred;
                if !sink(pred) {
                    break;
                }
                continue;
            }
            let td = std::time::Instant::now();
            self.prepare_anchor(next_tok)?;
            let mut parents = [0u32; 16];
            let prop = {
                let df = self.dflash.as_mut().unwrap();
                let lm = self.dflash_lm_head.as_ref().unwrap_or(&self.rank0.w_output);
                df.propose_block_inner(
                    &self.rank0.kernels,
                    &self.rank0.stream,
                    Some(self.rank0.g.as_ref()),
                    lm,
                    next_tok,
                    Some((self.anchor_emb.ptr(), true)),
                    pos,
                    block_len,
                    tree.then_some(&mut parents),
                )?
            };
            let d_use = prop.tokens.len();
            stats.draft_secs += td.elapsed().as_secs_f64();
            let mut batch = Vec::with_capacity(1 + d_use);
            batch.push(next_tok);
            batch.extend_from_slice(&prop.tokens[..d_use]);

            let tv = std::time::Instant::now();
            let parents = tree.then_some(&parents);
            let (path, n_acc, bonus) = if let Some((cfg, seed)) = sampling {
                self.verify_and_sample_path(
                    &mut batch,
                    pos,
                    true,
                    parents,
                    cfg,
                    seed,
                    emitted,
                )?
            } else {
                let preds = self.verify_rows(&batch, pos, true, parents)?;
                accepted_path(&mut batch, &preds, parents)
            };
            let mut stopped_at: Option<usize> = None;
            for (j, &dt) in batch[1..1 + n_acc].iter().enumerate() {
                emitted += 1;
                if !sink(dt) || emitted >= max_new {
                    stopped_at = Some(j + 1);
                    break;
                }
            }
            let eff_keep = stopped_at.unwrap_or(n_acc + 1);
            self.compact_path(pos, path, eff_keep)?;
            {
                let df = self.dflash.as_mut().unwrap();
                let lm = self.dflash_lm_head.as_ref().unwrap_or(&self.rank0.w_output);
                df.ensure_shortlist_tokens_async(
                    &self.rank0.kernels,
                    &self.rank0.stream,
                    lm,
                    &batch[..eff_keep],
                )?;
                df.commit_taps_async(&self.rank0.kernels, &self.rank0.stream, pos, 0, eff_keep)?;
            }
            if self.dflash_valid_len == pos {
                self.dflash_valid_len = pos + eff_keep;
            }
            for (j, &t) in batch[..eff_keep].iter().enumerate() {
                self.record_text_tok(pos + j, t);
            }
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            stats.drafted += d_use;
            stats.accepted += n_acc;
            pos += eff_keep;
            if stopped_at.is_some() || emitted >= max_new {
                break;
            }
            emitted += 1;
            next_tok = bonus;
            if !sink(bonus) {
                break;
            }
        }
        Ok(stats)
    }

    pub fn eval_logits_mm(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        let h = self.rank0.full_cfg.n_embd as usize;
        let (flat_ids, mm_digests, img_spans) = flatten_mm_segments(segs, h)?;
        let n_tok = flat_ids.len();
        ensure!(n_tok <= self.rank0.ctx_cap, "multimodal prompt ({n_tok}) exceeds ctx {}", self.rank0.ctx_cap);
        let hit = self.restore_live_prefix(&flat_ids, &mm_digests, false)?;
        let mut off = hit;
        let mut full_logits = Vec::new();
        while off < n_tok {
            let take = (n_tok - off).min(self.rank0.chunk);
            let slice = &flat_ids[off..off + take];
            let is_last = off + take == n_tok;
            let head = if is_last { GlimmerHead::LastLogits } else { GlimmerHead::Skip };
            let chunk_mm = slice_mm_overrides(&img_spans, off, take, h);
            let owned_mm: Arc<[(usize, Vec<f32>)]> =
                chunk_mm.iter().map(|&(o, s)| (o, s.to_vec())).collect::<Vec<_>>().into();
            let toks_v = slice.to_vec();
            self.send_workers(|| TpCmd::PrefillChunkMm {
                toks: toks_v.clone(),
                pos: off,
                head,
                capture_taps: false,
                mm_overrides: Arc::clone(&owned_mm),
            })?;
            let r0 = self.rank0.prefill_chunk_mm(slice, off, head, false, &chunk_mm);
            let (_, acks) = self.finish_workers(r0)?;
            self.tok_hist.extend_from_slice(slice);
            self.mm_hist.extend_from_slice(&mm_digests[off..off + take]);
            if is_last {
                let l0 = self.rank0.read_local_logits(1)?;
                full_logits = self.combine_logits(l0, &acks, 1);
            }
            off += take;
        }
        Ok((full_logits, hit))
    }

    pub fn chat_stream_mm(
        &mut self,
        segs: &[model::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        let h = self.rank0.full_cfg.n_embd as usize;
        let (flat_ids, mm_digests, img_spans) = flatten_mm_segments(segs, h)?;
        let n_tok = flat_ids.len();
        ensure!(n_tok <= self.rank0.ctx_cap, "multimodal prompt ({n_tok}) exceeds ctx {}", self.rank0.ctx_cap);
        let has_pp = sample.is_some_and(|(c, _)| c.has_presence_penalty());
        let sampling = sample.filter(|(c, _)| !c.is_greedy());
        let use_df = !has_pp && self.dflash.is_some() && !crate::runner::env_flag("LUNATIC_NO_DFLASH");
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.cfg.vocab_size as usize,
        );
        let hit = self.restore_live_prefix(&flat_ids, &mm_digests, use_df)?;
        let t0 = std::time::Instant::now();
        let mut off = hit;
        let mut first_tok = 0u32;
        while off < n_tok {
            let take = (n_tok - off).min(self.rank0.chunk);
            let slice = &flat_ids[off..off + take];
            let is_last = off + take == n_tok;
            let head = if !is_last {
                GlimmerHead::Skip
            } else if sampling.is_some() {
                GlimmerHead::LastLogits
            } else {
                GlimmerHead::LastArgmax
            };
            let chunk_mm = slice_mm_overrides(&img_spans, off, take, h);
            let owned_mm: Arc<[(usize, Vec<f32>)]> =
                chunk_mm.iter().map(|&(o, s)| (o, s.to_vec())).collect::<Vec<_>>().into();
            let toks_v = slice.to_vec();
            self.send_workers(|| TpCmd::PrefillChunkMm {
                toks: toks_v.clone(),
                pos: off,
                head,
                capture_taps: false,
                mm_overrides: Arc::clone(&owned_mm),
            })?;
            let r0 = (|| -> Result<()> {
                self.rank0.prefill_chunk_mm(slice, off, head, use_df, &chunk_mm)?;
                if use_df {
                    self.dflash_commit_prefill(off, slice)?;
                }
                Ok(())
            })();
            let (_, acks) = self.finish_workers(r0)?;
            self.tok_hist.extend_from_slice(slice);
            self.mm_hist.extend_from_slice(&mm_digests[off..off + take]);
            if is_last {
                first_tok = if let Some((cfg, seed)) = sampling {
                    let l0 = self.rank0.read_local_logits(1)?;
                    let mut logits = self.combine_logits(l0, &acks, 1);
                    let mut rng = inkling_sample_seed(seed, 0);
                    crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp)
                } else {
                    self.rank0.read_argmax(1)?[0]
                };
            }
            off += take;
        }
        pp.record(first_tok);
        let prefill_secs = t0.elapsed().as_secs_f64();
        let mut out = Vec::with_capacity(max_new.min(256));
        let mut wrapped = |t: u32| -> bool {
            out.push(t);
            sink(t)
        };
        let mut stats = if use_df {
            self.decode_after_prefill_dflash(first_tok, prefill_secs, max_new, sampling, &mut wrapped)?
        } else {
            let mut stats = CudaSpecStats { prefill_secs, ..Default::default() };
            if max_new > 0 && wrapped(first_tok) {
                let mut next = first_tok;
                let mut pos = self.tok_hist.len();
                let mut emitted = 1usize;
                while emitted < max_new && pos < self.rank0.ctx_cap {
                    let tv = std::time::Instant::now();
                    next = if let Some((cfg, seed)) = sampling {
                        let (_, mut logits) = self.step_logits(next, pos)?;
                        let mut rng = inkling_sample_seed(seed, emitted);
                        crate::runner::sample_host_logits_with_presence(&mut logits, cfg, &mut rng, &pp)
                    } else {
                        self.step_m1(next, pos)?
                    };
                    pp.record(next);
                    stats.verify_secs += tv.elapsed().as_secs_f64();
                    stats.rounds += 1;
                    pos += 1;
                    emitted += 1;
                    if !wrapped(next) {
                        break;
                    }
                }
            }
            stats
        };
        stats.cached_tokens = hit;
        Ok((out, stats))
    }
}

/// Rank 1 worker event loop for [`ClusterEngineKind::GlimmerQ4k`] (`TpNGlimmer` over RDMA `TP=2`).
pub(crate) fn run_glimmer_q4k_worker(
    hs: ClusterHandshake,
    mut conn: ClusterConn,
    device: usize,
) -> Result<()> {
    let opts: GlQ4kClusterOpts = serde_json::from_str(&hs.opts_json)
        .context("parse GlimmerQ4k cluster opts")?;
    let peer_ip = conn
        .peer_addr()
        .ok()
        .and_then(|sa| match sa.ip() {
            std::net::IpAddr::V4(v4) => Some(v4),
            std::net::IpAddr::V6(_) => None,
        });

    let dev = Device::get(device)?;
    let ctx = Context::primary(&dev)?;
    let (mut comm, mailbox) = GlimmerTpComm::open_rdma_with_peer_ip(
        &ctx,
        1,
        opts.small_slot,
        opts.bulk_slot,
        opts.syncs_per_step,
        peer_ip,
        |local_hs| {
            let (cmd, _): (ClusterCmd, Vec<u8>) = conn.recv_frame()?;
            match cmd {
                ClusterCmd::RdmaExchange(peer_hs) => {
                    conn.send_frame(&ClusterAck::RdmaExchange(local_hs), &[])?;
                    Ok(peer_hs)
                }
                other => bail!("GlimmerQ4k worker expected RdmaExchange, got {other:?}"),
            }
        },
    )?;
    for ep in &mut comm.endpoints {
        ep.dma_min_bytes = opts.dma_min_bytes;
    }
    let comm = Arc::new(comm);
    let ep1 = comm.endpoints[1].clone();

    let init_res: Result<GlimmerRank> = (|| {
        let model_path = std::path::Path::new(&hs.model_path);
        let g = Arc::new(Gguf::open(model_path)?);
        let cfg = GlimmerCudaConfig::from_gguf(&g)?;
        let sc_path = model_path.with_extension("qsc");
        let sc = match Sidecar::open(&sc_path) {
            Ok(s) if !s.needs_rebuild(&g) && s.header().align >= 4096 => s,
            _ => {
                sidecar::build(&g, &sc_path, 4096)?;
                Sidecar::open(&sc_path)?
            }
        };
        let free_before = ctx.mem_info().map(|(f, _)| f).unwrap_or(0);
        let shard1 = cfg.shard(1, 2)?;
        GlimmerRank::open(dev, g, &sc, cfg, shard1, hs.ctx_len, hs.chunk, Some(ep1), free_before)
    })();

    let mut rank1 = match init_res {
        Ok(r) => {
            let payload = serde_json::json!({
                "dev_name": r.device_name(),
                "local_vocab": r.shard.local_vocab,
            })
            .to_string();
            conn.send_frame(&ClusterAck::Ok { payload_json: payload }, &[])?;
            r
        }
        Err(e) => {
            let _ = conn.send_frame(&ClusterAck::Err { message: format!("{e:#}") }, &[]);
            return Err(e);
        }
    };

    let watch_stream = conn.try_clone_stream()?;
    let mut peer_watch = ClusterPeerWatch::start_glimmer(
        watch_stream,
        Arc::clone(&comm),
        Arc::clone(&mailbox),
        "glimmer-q4k-r1",
    )?;

    let verify_host_bytes = GLIMMER_MAX_SMALL_M * rank1.shard.local_vocab * 4;
    let verify_host = HostMappedBuffer::alloc_zeroed(&rank1.ctx, verify_host_bytes.max(256))?;

    loop {
        let (cmd, blob): (ClusterCmd, Vec<u8>) = match conn.recv_frame() {
            Ok(v) => v,
            Err(e) => {
                if crate::cluster::is_cluster_peer_lost(&e) {
                    break;
                }
                return Err(e);
            }
        };
        match cmd {
            ClusterCmd::Ping => {
                conn.send_frame(&ClusterAck::Pong, &[])?;
            }
            ClusterCmd::Shutdown => {
                peer_watch.stop_and_join();
                let _ = conn.send_frame(&ClusterAck::ShutdownAck, &[]);
                break;
            }
            ClusterCmd::Rpc { op, payload_json } if op == "glq4k" => {
                comm.wake_rdma();
                let req: GlQ4kRpcReq = serde_json::from_str(&payload_json)?;
                let res: Result<(GlQ4kRpcResp, Vec<u8>)> = match req {
                    GlQ4kRpcReq::Reset => Ok((GlQ4kRpcResp::Ok, Vec::new())),
                    GlQ4kRpcReq::VramUsed => Ok((GlQ4kRpcResp::Vram(rank1.vram_used_bytes()), Vec::new())),
                    GlQ4kRpcReq::PrefillChunk { toks, pos, head, capture_taps } => {
                        let head: GlimmerHead = head.into();
                        rank1.prefill_chunk(&toks, pos, head, capture_taps)?;
                        match head {
                            GlimmerHead::LastArgmax => {
                                Ok((GlQ4kRpcResp::Argmax(rank1.read_argmax(1)?), Vec::new()))
                            }
                            GlimmerHead::LastLogits => {
                                let v = rank1.read_local_logits(1)?;
                                Ok((GlQ4kRpcResp::LogitsBlob, bytemuck::cast_slice(&v).to_vec()))
                            }
                            _ => Ok((GlQ4kRpcResp::Ok, Vec::new())),
                        }
                    }
                    GlQ4kRpcReq::PrefillChunkMm { toks, pos, head, capture_taps, mm_meta } => {
                        let head: GlimmerHead = head.into();
                        ensure!(blob.len() % 4 == 0, "PrefillChunkMm blob misaligned ({})", blob.len());
                        let mut all_f32 = vec![0.0f32; blob.len() / 4];
                        bytemuck::cast_slice_mut::<f32, u8>(&mut all_f32).copy_from_slice(&blob);
                        let mut cursor = 0usize;
                        let mut refs: Vec<(usize, &[f32])> = Vec::with_capacity(mm_meta.len());
                        for (off, len) in mm_meta {
                            ensure!(
                                cursor + len <= all_f32.len(),
                                "PrefillChunkMm blob truncated ({} + {} > {})",
                                cursor,
                                len,
                                all_f32.len()
                            );
                            refs.push((off, &all_f32[cursor..cursor + len]));
                            cursor += len;
                        }
                        rank1.prefill_chunk_mm(&toks, pos, head, capture_taps, &refs)?;
                        match head {
                            GlimmerHead::LastArgmax => {
                                Ok((GlQ4kRpcResp::Argmax(rank1.read_argmax(1)?), Vec::new()))
                            }
                            GlimmerHead::LastLogits => {
                                let v = rank1.read_local_logits(1)?;
                                Ok((GlQ4kRpcResp::LogitsBlob, bytemuck::cast_slice(&v).to_vec()))
                            }
                            _ => Ok((GlQ4kRpcResp::Ok, Vec::new())),
                        }
                    }
                    GlQ4kRpcReq::PrefillSegmented { toks, pos0, segs } => {
                        let v = rank1.prefill_segmented(&toks, pos0, &segs)?;
                        Ok((GlQ4kRpcResp::LogitsBlob, bytemuck::cast_slice(&v).to_vec()))
                    }
                    GlQ4kRpcReq::Compact { pos, path, keep } => {
                        rank1.compact_path(pos, &path[..keep])?;
                        Ok((GlQ4kRpcResp::Ok, Vec::new()))
                    }
                    GlQ4kRpcReq::Verify { toks, pos, parents } => {
                        let _ = rank1.verify_rows(&toks, pos, false, parents.as_ref())?;
                        Ok((GlQ4kRpcResp::Ok, Vec::new()))
                    }
                    GlQ4kRpcReq::VerifyLogits { toks, pos, parents } => {
                        let bytes = toks.len() * rank1.shard.local_vocab * 4;
                        rank1.verify_rows_scaled_to_host(
                            &toks,
                            pos,
                            false,
                            parents.as_ref(),
                            verify_host.host_ptr() as *mut u8,
                        )?;
                        let out = unsafe {
                            std::slice::from_raw_parts(verify_host.host_ptr() as *const u8, bytes).to_vec()
                        };
                        Ok((GlQ4kRpcResp::VerifyLogitsBlob, out))
                    }
                    GlQ4kRpcReq::StepM1 { tok, pos, head } => {
                        let head: GlimmerHead = head.into();
                        rank1.step_m1(tok, pos, head)?;
                        match head {
                            GlimmerHead::LastArgmax => {
                                Ok((GlQ4kRpcResp::Argmax(rank1.read_argmax(1)?), Vec::new()))
                            }
                            GlimmerHead::LastLogits => {
                                let v = rank1.read_local_logits(1)?;
                                Ok((GlQ4kRpcResp::LogitsBlob, bytemuck::cast_slice(&v).to_vec()))
                            }
                            _ => Ok((GlQ4kRpcResp::Ok, Vec::new())),
                        }
                    }
                };
                match res {
                    Ok((resp, resp_blob)) => {
                        let payload_json = serde_json::to_string(&resp)?;
                        conn.send_frame(&ClusterAck::Ok { payload_json }, &resp_blob)?;
                    }
                    Err(e) => {
                        let _ = conn.send_frame(&ClusterAck::Err { message: format!("{e:#}") }, &[]);
                    }
                }
            }
            other => {
                let _ = conn.send_frame(
                    &ClusterAck::Err {
                        message: format!("unexpected GlimmerQ4k worker cmd: {other:?}"),
                    },
                    &[],
                );
            }
        }
    }
    peer_watch.stop_and_join();
    mailbox.abort();
    comm.abort_rdma();
    Ok(())
}


#[cfg(test)]
mod tests {
    use super::*;

    fn test_cfg() -> GlimmerCudaConfig {
        GlimmerCudaConfig {
            n_layer: 4,
            n_embd: 6656,
            n_ff: 19968,
            n_head: 32,
            n_kv: 2,
            head_dim: 128,
            rms_eps: 1e-5,
            post_norm_eps: 1e-8,
            rope_base: 500_000.0,
            n_swa: 2048,
            is_swa: vec![true, true, true, false],
            use_rope: vec![true, true, true, false],
            logit_scale: 1.0,
            final_logit_softcapping: 20.0,
            vocab_size: 202_048,
            max_ctx: 4096,
        }
    }

    #[test]
    #[ignore = "requires GLIMMER_TEST_GGUF and a GPU with room for the target"]
    fn tree_paths_are_isolated_and_compact_across_swa_wrap() -> Result<()> {
        let Some(path) = std::env::var_os("GLIMMER_TEST_GGUF") else { return Ok(()) };
        let path = std::path::Path::new(&path);
        crate::runtime::init()?;
        let ord = std::env::var("GLIMMER_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let g = Arc::new(Gguf::open(path)?);
        let sc = Sidecar::open(&path.with_extension("qsc"))?;
        let mut engine = GlimmerQ4kCuda::open(Device::get(ord)?, g, &sc, 4096, 512, None)?;
        let rank = &mut engine.rank;
        let tap_stride = 2 * rank.full_cfg.n_embd as usize * 2;
        let taps = DeviceBuffer::alloc(&rank.ctx, 16 * tap_stride)?;
        rank.set_dflash_taps(taps.ptr(), vec![2, 14]);
        let vocab = rank.shard.local_vocab;
        let nodes: [u32; 16] = std::array::from_fn(|i| (300 + i * 111) as u32);
        let parents = [0, 0, 0, 1, 2, 2, 3, 5, 4, 7, 8, 9, 6, 11, 12, 13];
        let path = [0, 2, 5, 7, 9, 11, 13, 15];
        // At pos=0 each split covers exactly one key, so the reduction
        // order of the selected keys matches a contiguous verification.
        rank.verify_rows(&nodes, 0, true, Some(&parents))?;
        let branched = rank.read_local_logits(16)?;
        let mut chain = nodes;
        for (i, &row) in path.iter().enumerate() { chain[i] = nodes[row]; }
        rank.verify_block(&chain, 0, true)?;
        let linear = rank.read_local_logits(16)?;
        for (i, &row) in path.iter().enumerate() {
            assert!(branched[row * vocab..(row + 1) * vocab] == linear[i * vocab..(i + 1) * vocab]);
        }

        let pos = rank.swa_ring_len - 4;
        engine.prefill(&vec![31; pos], false)?;
        let rank = &mut engine.rank;
        rank.verify_rows(&nodes, pos, true, Some(&parents))?;
        let reference = rank.read_local_logits(16)?;
        let mut changed = nodes;
        for (i, tok) in changed.iter_mut().enumerate() {
            if !path.contains(&i) { *tok += 100; }
        }
        rank.verify_rows(&changed, pos, true, Some(&parents))?;
        let second = rank.read_local_logits(16)?;
        for &row in &path {
            let span = row * vocab..(row + 1) * vocab;
            assert!(reference[span.clone()] == second[span], "sibling leakage at row {row}");
        }
        let snapshot = |rows: &[usize]| -> Result<Vec<u8>> {
            let mut bytes = Vec::new();
            let mut append = |src: &DeviceBuffer, slot: usize, stride: usize| {
                let start = bytes.len();
                bytes.resize(start + stride, 0);
                src.read(slot * stride, &mut bytes[start..])
            };
            let kv_stride = rank.shard.n_kv * 512;
            for &row in rows {
                append(&taps, row, tap_stride)?;
                append(&rank.kv_swa, (pos + row) % rank.swa_ring_len, kv_stride)?;
                append(&rank.kv_glob, pos + row, kv_stride)?;
            }
            Ok(bytes)
        };
        let expected = snapshot(&path)?;
        rank.compact_path(pos, &path)?;
        rank.stream.synchronize()?;
        assert!(expected == snapshot(&(0..path.len()).collect::<Vec<_>>())?);
        Ok(())
    }

    #[test]
    fn path_ignores_matching_tokens_on_unrelated_branches() {
        let mut nodes = [3, 4, 5, 6, 6, 7, 8];
        let mut parents = [0; 16];
        parents[..7].copy_from_slice(&[0, 0, 0, 1, 2, 3, 4]);
        let preds = [5, 6, 6, 7, 8, 9, 10];
        let (path, n, bonus) = accepted_path(&mut nodes, &preds, Some(&parents));
        assert_eq!(&path[..=n], &[0, 2, 4, 6]);
        assert_eq!(&nodes[..=n], &[3, 5, 6, 8]);
        assert_eq!(bonus, 10);
    }

    #[test]
    #[ignore = "requires GLIMMER_TEST_GGUF and GLIMMER_TEST_TP=2 or 4 consecutive GPUs"]
    fn tp_tree_gather_matches_contiguous_verification() -> Result<()> {
        let Some(model) = std::env::var_os("GLIMMER_TEST_GGUF") else { return Ok(()) };
        let Ok(tp) = std::env::var("GLIMMER_TEST_TP") else { return Ok(()) };
        let tp = tp.parse::<usize>()?;
        let model = std::path::Path::new(&model);
        crate::runtime::init()?;
        let ord = std::env::var("GLIMMER_TEST_DEV").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
        let devices = (ord..ord + tp).map(Device::get).collect::<Result<Vec<_>>>()?;
        let mut engine = TpNGlimmer::open(devices, Arc::new(Gguf::open(model)?),
            &model.with_extension("qsc"), 4096, 512, None)?;
        // Odd M leaves half of the last warp inactive on TP4. Exercise graph
        // replay with both masks and ordinary causal frames on every rank.
        let nodes: [u32; 15] = std::array::from_fn(|i| (300 + i * 111) as u32);
        let parents = [0, 0, 0, 1, 2, 2, 3, 5, 4, 7, 8, 9, 6, 11, 12, 0];
        let chosen = [0, 2, 5, 7, 9, 11, 13];
        let mut path = [0; 16];
        path[..chosen.len()].copy_from_slice(&chosen);
        let mut linear = nodes;
        for (i, &src) in chosen.iter().enumerate() { linear[i] = nodes[src]; }
        let vocab = engine.rank0.shard.local_vocab;
        for _ in 0..2 {
            let branched = engine.verify_rows(&nodes, 0, false, Some(&parents))?;
            let scores = engine.rank0.read_local_logits(nodes.len())?;
            engine.compact_path(0, path, chosen.len())?;
            let (_, continuation) = engine.step_logits(77, chosen.len())?;
            let chain = engine.verify_block_greedy(&linear, 0, false)?;
            let reference = engine.rank0.read_local_logits(nodes.len())?;
            for (i, &src) in chosen.iter().enumerate() {
                assert_eq!(branched[src], chain[i]);
                assert!(scores[src*vocab..(src+1)*vocab] == reference[i*vocab..(i+1)*vocab]);
            }
            // Complete vocabulary after a new token depends on every rank's KV.
            let (_, expected) = engine.step_logits(77, chosen.len())?;
            assert!(continuation == expected, "TP{tp} KV mismatch after compaction");
        }
        Ok(())
    }

    #[test]
    fn shard_covers_heads_kv_ff_vocab_for_tp_1_2_4() {
        let cfg = test_cfg();
        for tp in [1usize, 2, 4] {
            let mut q_heads = Vec::new();
            let mut kv_ranges = Vec::new();
            let mut ff_bytes = Vec::new();
            let mut vocab_ranges = Vec::new();
            for r in 0..tp {
                let sh = cfg.shard(r, tp).unwrap();
                assert_eq!(sh.tp, tp);
                assert_eq!(sh.rank, r);
                assert_eq!(sh.n_head * tp, cfg.n_head as usize);
                assert!(sh.n_kv >= 1);
                assert_eq!(sh.gqa, sh.n_head / sh.n_kv);
                assert_eq!(sh.n_ff % 256, 0);
                // every local Q head must be covered by the locally replicated KV heads
                let gqa = (cfg.n_head / cfg.n_kv) as usize;
                let first_kv = sh.q_head0 / gqa;
                let last_q = sh.q_head0 + sh.n_head - 1;
                assert_eq!(first_kv, sh.kv_head0);
                assert!(last_q / gqa < sh.kv_head0 + sh.n_kv);
                q_heads.push((sh.q_head0, sh.n_head));
                kv_ranges.push((sh.kv_head0, sh.n_kv));
                ff_bytes.push((sh.ff_off, sh.n_ff));
                vocab_ranges.push((sh.vocab_offset, sh.local_vocab));
            }
            // Q heads must partition exactly
            q_heads.sort();
            let mut next = 0usize;
            for (off, n) in q_heads {
                assert_eq!(off, next);
                next += n;
            }
            assert_eq!(next, cfg.n_head as usize);
            // FFN shards must partition exactly and stay 256-block aligned
            ff_bytes.sort();
            let mut next = 0usize;
            for (off, n) in ff_bytes {
                assert_eq!(off, next);
                assert_eq!(off % 256, 0);
                assert_eq!(n % 256, 0);
                next += n;
            }
            assert_eq!(next, cfg.n_ff as usize);
            // Vocab shards must partition exactly
            vocab_ranges.sort();
            let mut next = 0usize;
            for (off, n) in vocab_ranges {
                assert_eq!(off, next);
                next += n;
            }
            assert_eq!(next, cfg.vocab_size as usize);
        }
    }
}


#[cfg(test)]
mod q4k_fast_tests {
    use super::*;

    #[test]
    fn compact_headers_are_lossless_or_rejected() {
        let mut headers = Vec::new();
        for j in 0..32u8 {
            let min = 2 * j + 1;
            let d: u16 = if j == 0 { 0x1000 } else { 0x2fff };
            headers.extend(d.to_le_bytes());
            headers.extend((0x3fff - j as u16).to_le_bytes());
            headers.extend([1; 4]);
            headers.extend([min | ((min >> 4) << 6); 4]);
            headers.extend([(min << 4) | 1; 4]);
        }
        let (base, words) = compact_q4k_headers(&headers).unwrap();
        assert_eq!(words.len(), 128);
        for (h, bytes) in headers.chunks_exact(16).zip(words.chunks_exact(4)) {
            let word = u32::from_le_bytes(bytes.try_into().unwrap());
            assert_eq!(((word & 8191) + base as u32 - 1) as u16, u16::from_le_bytes([h[0], h[1]]));
            assert_eq!(((word >> 13) & 16383) as u16, u16::from_le_bytes([h[2], h[3]]));
            for k in 0..8 {
                assert_eq!(q4k_scale_min(k, &h[4..]), (1, 2 * (word >> 27) as u8 + 1));
            }
        }
        for (i, bit) in [(1, 0x80), (3, 0x40), (5, 1), (8, 1), (11, 64), (15, 16)] {
            let mut bad = headers.clone();
            bad[i] ^= bit;
            assert!(compact_q4k_headers(&bad).is_none());
        }
        headers[16..18].copy_from_slice(&0x3000u16.to_le_bytes());
        assert!(compact_q4k_headers(&headers).is_none());
    }

    #[test]
    fn q4k_fast_dequant_matches_reference() {
        let mut state = 0x1234_5678_9abc_def0u64;
        let mut bytes = vec![0u8; 144 * 8];
        for b in &mut bytes {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *b = (state >> 33) as u8;
        }
        // valid-ish f16 scale/min bytes keep values finite
        for blk in 0..8 {
            bytes[blk * 144] = 0x00;
            bytes[blk * 144 + 1] = 0x3c; // d ~ 1.0
            bytes[blk * 144 + 2] = 0x00;
            bytes[blk * 144 + 3] = 0x38; // min ~ 0.5
        }
        let mut fast = vec![0f32; 256 * 8];
        let mut refv = vec![0f32; 256 * 8];
        dequant_q4k_row_fast(&bytes, &mut fast);
        dequant_row(Canonical::Q4K, &bytes, &mut refv);
        assert_eq!(fast.len(), refv.len());
        for (i, (a, b)) in fast.iter().zip(refv.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mismatch at {i}: {a} vs {b}");
        }
    }
}
