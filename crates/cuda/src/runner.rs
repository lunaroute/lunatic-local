//! Single-slot 48-visit Inkling 2 (`sm_120a` Blackwell CUDA) runner with CUDA Graph decode.

use crate::config::{Inkling2Config, Inkling2QuantConfig};
pub use crate::host::inkling_sample_seed;
use crate::params::*;
use crate::qwen4_config::DFlash2Config;
use crate::qwen4_dflash2::Qwen4DFlash2;
use crate::runtime::{Context, Device, DeviceBuffer, Event, Graph, GraphExec, Kernels, LaunchConfig, Sm, Stream};
use crate::safetensors::Safetensors;
use crate::weights::{
    launch_bf16_linear, launch_bf16_linear_f32, DevExperts, DevLayerWeights, InklingWeights,
    LinearWeight, LinearWeightRef,
};
use anyhow::{bail, Result};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

/// Lock-free L3-cache (`Local`, ~30 ns/round) or inline RoCEv2 RDMA (`Remote`, ~2.5 µs/round)
/// speculative round mailbox locking TP=2 Rank 0 and Rank 1 to identical `(mode, w, draft_toks[..w])`
/// and sampled verdicts so independent MTP drafts or calibration thresholds can never diverge verify
/// width or accepted count and deadlock/corrupt `tp2_push_sum_bf16`.
///
/// On `Remote`, `publish_round` uses `RdmaMailbox` slot `0` and `publish_verdict` uses slot `1`,
/// keeping slot `2` completely disjoint for [`crate::engine::TpTokenGate::Remote`].
pub enum TpInklingDraftSync {
    Local {
        seq: AtomicU64,
        aborted: AtomicBool,
        slots: [[AtomicU32; 2 + MAX_SPEC_WIDTH]; 4],
        verdict_seq: AtomicU64,
        verdict_slots: [[AtomicU32; 1 + MAX_SPEC_WIDTH]; 4],
        mismatches: AtomicU64,
    },
    Remote {
        mailbox: std::sync::Arc<crate::rdma_proxy::RdmaMailbox>,
        is_rank0: bool,
        epoch: AtomicU64,
        mismatches: AtomicU64,
    },
}

const INKLING_SYNC_MAX_ROUND: u64 = 0x03FF_FFFE;
const INKLING_SYNC_ABORT_ROUND: u64 = 0x03FF_FFFF;
const INKLING_SYNC_ABORT_SENTINEL: u32 = u32::MAX;

#[inline]
fn inkling_wire_seq(epoch: u64, seq_key: u64, ch: u64) -> u64 {
    debug_assert!(ch < 2);
    let e = epoch.max(1);
    (e << 28) | ((seq_key & 0x03FF_FFFF) << 2) | ch
}

impl TpInklingDraftSync {
    pub fn new() -> Self {
        Self::Local {
            seq: AtomicU64::new(0),
            aborted: AtomicBool::new(false),
            slots: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU32::new(0))),
            verdict_seq: AtomicU64::new(0),
            verdict_slots: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU32::new(0))),
            mismatches: AtomicU64::new(0),
        }
    }

    pub fn new_remote(
        mailbox: std::sync::Arc<crate::rdma_proxy::RdmaMailbox>,
        is_rank0: bool,
        epoch: u64,
    ) -> Self {
        Self::Remote {
            mailbox,
            is_rank0,
            epoch: AtomicU64::new(epoch.max(1)),
            mismatches: AtomicU64::new(0),
        }
    }

    #[inline]
    pub fn is_remote(&self) -> bool {
        matches!(self, Self::Remote { .. })
    }

    pub fn reset(&self) {
        match self {
            Self::Local { seq, aborted, verdict_seq, .. } => {
                seq.store(0, Ordering::Release);
                verdict_seq.store(0, Ordering::Release);
                aborted.store(false, Ordering::Release);
            }
            Self::Remote { epoch, .. } => {
                epoch.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    /// Rank 0 publishes the sampled round's verdict (`emitted` tokens) so Rank 1 never
    /// samples independently — eliminates cross-rank emitted-count divergence by construction.
    /// `round1 == 0` carries the initial anchor.
    #[inline]
    pub fn publish_verdict(&self, round1: u64, emitted: usize, toks: &[u32]) {
        match self {
            Self::Local { verdict_seq, verdict_slots, .. } => {
                let s = &verdict_slots[(round1 as usize) & 3];
                s[0].store(emitted as u32, Ordering::Relaxed);
                for (i, &t) in toks.iter().enumerate().take(MAX_SPEC_WIDTH) {
                    s[1 + i].store(t, Ordering::Relaxed);
                }
                verdict_seq.store(round1 + 1, Ordering::Release);
            }
            Self::Remote { mailbox, is_rank0, epoch, .. } => {
                if !*is_rank0 {
                    return;
                }
                let ep = epoch.load(Ordering::Acquire);
                let wire_r = round1.saturating_add(1).min(INKLING_SYNC_MAX_ROUND);
                let mut buf = [0u8; 20 + MAX_SPEC_WIDTH * 4];
                buf[0..8].copy_from_slice(&ep.to_le_bytes());
                buf[8..16].copy_from_slice(&round1.to_le_bytes());
                buf[16..20].copy_from_slice(&(emitted.min(MAX_SPEC_WIDTH) as u32).to_le_bytes());
                for (i, &t) in toks.iter().enumerate().take(MAX_SPEC_WIDTH) {
                    let off = 20 + i * 4;
                    buf[off..off + 4].copy_from_slice(&t.to_le_bytes());
                }
                let _ = mailbox.send_bytes(inkling_wire_seq(ep, wire_r, 1), &buf);
            }
        }
    }

    #[inline]
    pub fn wait_verdict(&self, round1: u64, out_toks: &mut [u32; MAX_SPEC_WIDTH]) -> Option<usize> {
        match self {
            Self::Local { aborted, verdict_seq, verdict_slots, .. } => {
                loop {
                    if verdict_seq.load(Ordering::Acquire) > round1 {
                        break;
                    }
                    if aborted.load(Ordering::Acquire) {
                        if verdict_seq.load(Ordering::Acquire) > round1 {
                            break;
                        }
                        return None;
                    }
                    std::hint::spin_loop();
                }
                let s = &verdict_slots[(round1 as usize) & 3];
                let emitted = (s[0].load(Ordering::Relaxed) as usize).min(MAX_SPEC_WIDTH);
                for i in 0..emitted {
                    out_toks[i] = s[1 + i].load(Ordering::Relaxed);
                }
                Some(emitted)
            }
            Self::Remote { mailbox, epoch, .. } => {
                let ep = epoch.load(Ordering::Acquire);
                let wire_r = round1.saturating_add(1).min(INKLING_SYNC_MAX_ROUND);
                let bytes = mailbox.recv_bytes(inkling_wire_seq(ep, wire_r, 1))?;
                if bytes.len() < 20 + MAX_SPEC_WIDTH * 4 {
                    return None;
                }
                let recv_ep = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
                if recv_ep != ep {
                    return None;
                }
                let recv_r = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
                if recv_r != round1 {
                    return None;
                }
                let emitted_raw = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
                if emitted_raw == INKLING_SYNC_ABORT_SENTINEL {
                    return None;
                }
                let emitted = (emitted_raw as usize).min(MAX_SPEC_WIDTH);
                for i in 0..emitted {
                    let off = 20 + i * 4;
                    out_toks[i] = u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
                }
                Some(emitted)
            }
        }
    }

    #[inline]
    pub fn publish_round(&self, round1: u64, mode: u32, w: usize, unpatched_len: usize, drafts: &[u32]) {
        let word0 = (mode & 0xFF) | (((unpatched_len.min(MAX_SPEC_WIDTH)) as u32) << 8);
        match self {
            Self::Local { seq, slots, .. } => {
                let s = &slots[(round1 as usize) & 3];
                s[0].store(word0, Ordering::Relaxed);
                s[1].store(w as u32, Ordering::Relaxed);
                for (i, &t) in drafts.iter().enumerate().take(MAX_SPEC_WIDTH) {
                    s[2 + i].store(t, Ordering::Relaxed);
                }
                seq.store(round1, Ordering::Release);
            }
            Self::Remote { mailbox, is_rank0, epoch, .. } => {
                if !*is_rank0 {
                    return;
                }
                let ep = epoch.load(Ordering::Acquire);
                let r = round1.min(INKLING_SYNC_MAX_ROUND);
                let mut buf = [0u8; 24 + MAX_SPEC_WIDTH * 4];
                buf[0..8].copy_from_slice(&ep.to_le_bytes());
                buf[8..16].copy_from_slice(&r.to_le_bytes());
                buf[16..20].copy_from_slice(&word0.to_le_bytes());
                buf[20..24].copy_from_slice(&(w.min(MAX_SPEC_WIDTH) as u32).to_le_bytes());
                for (i, &t) in drafts.iter().enumerate().take(MAX_SPEC_WIDTH) {
                    let off = 24 + i * 4;
                    buf[off..off + 4].copy_from_slice(&t.to_le_bytes());
                }
                let _ = mailbox.send_bytes(inkling_wire_seq(ep, r, 0), &buf);
            }
        }
    }

    #[inline]
    pub fn wait_round(&self, round1: u64, out_drafts: &mut [u32; MAX_SPEC_WIDTH]) -> Option<(u32, usize, usize)> {
        match self {
            Self::Local { seq, aborted, slots, .. } => {
                loop {
                    if seq.load(Ordering::Acquire) >= round1 {
                        break;
                    }
                    if aborted.load(Ordering::Acquire) {
                        if seq.load(Ordering::Acquire) >= round1 {
                            break;
                        }
                        return None;
                    }
                    std::hint::spin_loop();
                }
                let s = &slots[(round1 as usize) & 3];
                let word0 = s[0].load(Ordering::Relaxed);
                let mode = word0 & 0xFF;
                let unpatched_len = ((word0 >> 8) as usize).min(MAX_SPEC_WIDTH);
                let w = (s[1].load(Ordering::Relaxed) as usize).min(MAX_SPEC_WIDTH);
                for i in 0..w {
                    out_drafts[i] = s[2 + i].load(Ordering::Relaxed);
                }
                Some((mode, w, unpatched_len))
            }
            Self::Remote { mailbox, epoch, .. } => {
                let ep = epoch.load(Ordering::Acquire);
                let r = round1.min(INKLING_SYNC_MAX_ROUND);
                let bytes = mailbox.recv_bytes(inkling_wire_seq(ep, r, 0))?;
                if bytes.len() < 24 + MAX_SPEC_WIDTH * 4 {
                    return None;
                }
                let recv_ep = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
                if recv_ep != ep {
                    return None;
                }
                let recv_r = u64::from_le_bytes(bytes[8..16].try_into().ok()?);
                if recv_r != r {
                    return None;
                }
                let word0 = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
                if word0 == INKLING_SYNC_ABORT_SENTINEL {
                    return None;
                }
                let mode = word0 & 0xFF;
                let unpatched_len = ((word0 >> 8) as usize).min(MAX_SPEC_WIDTH);
                let w = (u32::from_le_bytes(bytes[20..24].try_into().ok()?) as usize).min(MAX_SPEC_WIDTH);
                for i in 0..w {
                    let off = 24 + i * 4;
                    out_drafts[i] = u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
                }
                Some((mode, w, unpatched_len))
            }
        }
    }

    #[inline]
    pub fn record_mismatch(&self) {
        match self {
            Self::Local { mismatches, .. } | Self::Remote { mismatches, .. } => {
                mismatches.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    #[inline]
    pub fn abort(&self) {
        match self {
            Self::Local { aborted, .. } => {
                aborted.store(true, Ordering::Release);
            }
            Self::Remote { mailbox, is_rank0, epoch, .. } => {
                if *is_rank0 {
                    let ep = epoch.load(Ordering::Acquire);
                    let mut round_buf = [0u8; 24 + MAX_SPEC_WIDTH * 4];
                    round_buf[0..8].copy_from_slice(&ep.to_le_bytes());
                    round_buf[8..16].copy_from_slice(&INKLING_SYNC_ABORT_ROUND.to_le_bytes());
                    round_buf[16..20].copy_from_slice(&INKLING_SYNC_ABORT_SENTINEL.to_le_bytes());
                    let _ = mailbox.send_bytes(inkling_wire_seq(ep, INKLING_SYNC_ABORT_ROUND, 0), &round_buf);

                    let mut verdict_buf = [0u8; 20 + MAX_SPEC_WIDTH * 4];
                    verdict_buf[0..8].copy_from_slice(&ep.to_le_bytes());
                    verdict_buf[8..16].copy_from_slice(&INKLING_SYNC_ABORT_ROUND.to_le_bytes());
                    verdict_buf[16..20].copy_from_slice(&INKLING_SYNC_ABORT_SENTINEL.to_le_bytes());
                    let _ = mailbox.send_bytes(inkling_wire_seq(ep, INKLING_SYNC_ABORT_ROUND, 1), &verdict_buf);
                } else {
                    mailbox.abort();
                }
            }
        }
    }

    pub fn mismatches(&self) -> u64 {
        match self {
            Self::Local { mismatches, .. } | Self::Remote { mismatches, .. } => {
                mismatches.load(Ordering::Relaxed)
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CudaSampleCfg {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    /// OpenAI-style presence penalty (`-2.0..=2.0`, default `0.0`): subtracted once from the
    /// logit of every distinct token ID already emitted in the current completion.
    pub presence_penalty: f32,
}

impl Default for CudaSampleCfg {
    fn default() -> Self {
        Self {
            temp: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
        }
    }
}

impl CudaSampleCfg {
    #[inline]
    pub fn has_presence_penalty(&self) -> bool {
        self.presence_penalty != 0.0 && self.presence_penalty.is_finite()
    }

    #[inline]
    pub fn is_greedy(&self) -> bool {
        !(self.temp > 0.0 && self.temp.is_finite()) && !self.has_presence_penalty()
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CudaSpecStats {
    pub cached_tokens: usize,
    pub drafted: usize,
    pub accepted: usize,
    pub rounds: usize,
    pub prefill_secs: f64,
    pub draft_secs: f64,
    pub verify_secs: f64,
}

#[inline]
pub(crate) fn align256(x: usize) -> usize {
    (x + 255) & !255
}

pub(crate) fn env_flag(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

pub(crate) fn env_default_on(name: &str) -> bool {
    std::env::var(name).ok().as_deref() != Some("0")
}

pub const AUTO_FP8_KV_CTX_THRESHOLD: usize = 196_608;

/// Enable side-stream L2 prefetch on Blackwell GPUs with `>= 32 MiB` L2 (proven `+4.3%` on 2x RTX 5060 Ti
/// 32 MiB L2 Inkling speculative decode and `+2.4%` plain decode) unless disabled via `INK_NO_L2_PREFETCH=1`.
pub fn should_enable_l2_prefetch(sm: Sm, _sm_count: u32, l2_bytes: usize, force_on: bool, force_off: bool) -> bool {
    if force_off || !sm.has_cp_async() {
        return false;
    }
    if force_on {
        return true;
    }
    sm.has_clusters() && l2_bytes >= (32 << 20)
}

/// Auto-enable FP8/INT8 KV cache on `< 20 GiB` single-card GPUs (e.g. 1× RTX 5060 Ti 16GB)
/// or on `TP=1` long contexts (`> 196K`).
pub fn should_auto_fp8_kv(total_vram_bytes: usize, tp_size: usize, ctx_len: usize) -> bool {
    const GIB: usize = 1usize << 30;
    (tp_size <= 1 && total_vram_bytes > 0 && total_vram_bytes < 20 * GIB)
        || (tp_size <= 1 && ctx_len > AUTO_FP8_KV_CTX_THRESHOLD)
}
pub const FP8_PREFILL_ATTN_KEY_THRESHOLD: usize = 2_048;
pub const FP8_FA_KEY_TILE: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CudaOpts {
    pub load_mtp: bool,
    /// Explicitly allow 4-bit RTN instead of MXFP8 for Qwen4 HF FP8 experts.
    pub qwen4_nvfp4_moe: bool,
    pub fp8_dense_in: bool,
    pub mxfp8_wo: bool,
    pub fp8_unembed: bool,
    pub fp8_mtp: bool,
    pub kv_fp8: bool,
    pub fp8_prefill_attn_auto: bool,
    pub adaptive_spec: bool,
    pub host_kv_mode: crate::runtime::HostKvMode,
}

impl CudaOpts {
    pub fn fast(load_mtp: bool) -> Self {
        let bf16 = env_flag("INK_BF16");
        let kv_bf16 = env_flag("INK_KV_BF16");
        let wo_bf16 = bf16 || env_flag("INK_BF16_WO");
        let adaptive_env = std::env::var("LUNATIC_ADAPTIVE_DRAFT")
            .map_or(true, |v| v != "0" && v.to_ascii_lowercase() != "false");
        Self {
            load_mtp,
            qwen4_nvfp4_moe: env_flag("LUNATIC_QWEN4_NVFP4_MOE"),
            fp8_dense_in: !bf16,
            mxfp8_wo: !wo_bf16,
            fp8_unembed: !bf16,
            fp8_mtp: !bf16,
            kv_fp8: !kv_bf16,
            fp8_prefill_attn_auto: !bf16 && !kv_bf16,
            adaptive_spec: !bf16 && !env_flag("INK_NO_ADAPTIVE_SPEC") && adaptive_env,
            host_kv_mode: crate::runtime::HostKvMode::from_env(),
        }
    }

    pub fn bf16(load_mtp: bool) -> Self {
        Self {
            load_mtp,
            qwen4_nvfp4_moe: env_flag("LUNATIC_QWEN4_NVFP4_MOE"),
            fp8_dense_in: false,
            mxfp8_wo: false,
            fp8_unembed: false,
            fp8_mtp: false,
            kv_fp8: false,
            fp8_prefill_attn_auto: false,
            adaptive_spec: false,
            host_kv_mode: crate::runtime::HostKvMode::from_env(),
        }
    }

    pub fn disable_fp8_weights(&mut self) {
        self.fp8_dense_in = false;
        self.mxfp8_wo = false;
        self.fp8_unembed = false;
        self.fp8_mtp = false;
        self.fp8_prefill_attn_auto = false;
        self.adaptive_spec = false;
    }

    pub fn with_mtp(mut self, load_mtp: bool) -> Self {
        self.load_mtp = load_mtp;
        self
    }
}

pub(crate) struct VisitSlot {
    pub cache_mode: i32,
    pub cache_cap: usize,
    pub k_ptr: u64,
    pub v_ptr: u64,
    pub k_conv_ptr: u64,
    pub v_conv_ptr: u64,
    pub attn_conv_ptr: u64,
    pub mlp_conv_ptr: u64,
}

#[allow(dead_code)]
pub(crate) struct MtpLayerSlot {
    pub cache_mode: i32,
    pub cache_cap: usize,
    pub k_ptr: u64,
    pub v_ptr: u64,
}

pub const ADAPTIVE_WIDTH_BUCKETS: [usize; 6] = [1, 2, 3, 4, 6, 8];

const INK_HOST_KV_PAGE_TOKS: usize = 4096;

pub(crate) struct InkHostKvBank {
    pub pages: Vec<crate::runtime::HostMappedBuffer>,
}

#[allow(dead_code)]
pub(crate) struct PrefixCache {
    pub enabled: bool,
    pub index: prefix_cache::PrefixCacheIndex,
    pub anchor_slots: Vec<Option<crate::runtime::HostMappedBuffer>>,
    pub anchor_bytes: usize,
    pub host_kv_banks: Vec<InkHostKvBank>,
    pub target_global_kvs: Vec<(u64, u64, usize)>,
    pub mtp_global_kvs: Vec<(u64, u64, usize)>,
    pub mtp_page_off: usize,
    pub page_bytes: usize,
    pub host_bank_max_tokens: usize,
    pub hints: prefix_cache::PromptHints,
    pub last_hit: usize,
    pub last_report: prefix_cache::PrefixReport,
}

/// Maximum anchor snapshot size when `copy_prefix_state` saves only the live SWA window per local ring
/// (`sliding_window_size + 1` tokens) instead of the whole `local_state_bytes` arena (whose rings are
/// sized `swa + chunk + 16`, so saving the full arena copies hundreds of MiB even for short prompts).
fn compact_anchor_bytes(slot: &SingleSlot, cfg: &Inkling2Config, draft: Option<&InklingDraft>) -> usize {
    let t = &cfg.text;
    let mut n = slot.reset_zero_bytes;
    let rb = t.num_key_value_heads * t.head_dim * 2;
    let win = (t.sliding_window_size + 1).min(slot.ctx_cap);
    for v in &slot.visits {
        if v.cache_mode == 1 {
            n += 2 * win.min(v.cache_cap) * rb;
        }
    }
    if let Some(m) = &cfg.mtp {
        let m_rb = m.num_key_value_heads * m.head_dim * 2;
        let m_win = (m.sliding_window_size + 1).min(slot.ctx_cap);
        for ml in &slot.mtp_layers {
            if ml.cache_mode == 1 {
                n += 2 * m_win.min(ml.cache_cap) * m_rb;
            }
        }
    }
    if let Some(InklingDraft::DFlash2 { model, .. }) = draft {
        n += model.k_rings.iter().chain(&model.v_rings).map(|b| b.len()).sum::<usize>();
    }
    n
}

/// Ring token ranges covering the live SWA window `[pos - win, pos)` (at most two wrapped runs).
fn ring_window_runs(pos: usize, win: usize, cap: usize) -> impl Iterator<Item = (usize, usize)> {
    let mut runs = [(0usize, 0usize); 2];
    let mut n_runs = 0usize;
    if win > 0 && cap > 0 {
        let start = (pos - win) % cap;
        let first = win.min(cap - start);
        runs[0] = (start, first);
        n_runs = 1;
        if win > first {
            runs[1] = (0, win - first);
            n_runs = 2;
        }
    }
    runs.into_iter().take(n_runs)
}

pub const MAX_SPEC_WIDTH: usize = 16;
pub const MAX_BATCH_SLOTS: usize = 64;
const MSLOT_BUCKETS: [usize; 6] = [2, 4, 8, 16, 32, 64];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BatchMode {
    SingleSlot,
    MultiSlotDecode,
    RaggedPrefill { num_segs: usize },
    SegmentedDecision { n_segs: usize, max_seg_len: usize, seg_frame_ptr: u64 },
}

pub(crate) struct MultiSlotPool {
    pub n_slots: usize,
    pub total_slots: usize, // `n_slots + 1` (`total_slots - 1` is the dummy padding sink slot)
    pub slot_ctx_cap: usize,
    pub ring_cap: usize,
    pub local_cache_mode: i32,
    pub global_cache_mode: i32,
    pub local_row_bytes: usize,
    pub global_row_bytes: usize,
    pub conv_bytes: usize,
    pub slot_arena_stride: usize,
    pub visit_is_local: Vec<bool>,
    pub visit_rel_offs: Vec<[usize; 6]>, // [k_conv, v_conv, attn_conv, mlp_conv, k_cache, v_cache]
    pub arena: DeviceBuffer,
    pub d_zero_conv: DeviceBuffer,
    pub d_base_and_stride: DeviceBuffer, // [num_visits * 12] u64
    pub d_visit_ptrs: DeviceBuffer,      // [num_visits * 6 * 64] u64
    pub d_batch_io: DeviceBuffer,        // [toks(256B), slots(256B), pos(256B), cfgs(1024B), seeds(512B), out(256B)]
    pub d_ragged_meta: DeviceBuffer,     // [seg_starts(max_rows*4), tok_slot_pos(max_rows*8), seg_bounds(512)]
    pub max_ragged_rows: usize,
    pub mslot_warmed: [bool; 6],
    pub graph_mslot: [Option<GraphExec>; 6],
}

impl MultiSlotPool {
    pub fn allocate(
        ctx: &Context,
        cfg: &Inkling2Config,
        req_ctx_cap: usize,
        max_rows: usize,
        n_slots: usize,
        kv_fp8: bool,
        shared_free_bytes: Option<usize>,
    ) -> Result<Self> {
        let t = &cfg.text;
        let h = t.hidden_size;
        let kv_dim = t.num_key_value_heads * t.head_dim;
        let hist = t.sconv_kernel_size - 1;
        // The local SWA ring only needs the decode window plus slack for the max verify width
        // (`sliding_window_size + 64`). A ragged prefill launch writes every position of a segment
        // (`0..L`) before any query reads it, so the ragged segment length is bounded to this
        // `ring_cap` at the ragged entry points (see `max_ragged_rows` and
        // `prefill_single_mslot_long`) instead of growing the ring — growing it to
        // `sliding_window_size + max_rows + 16` costs ~4x the per-slot VRAM and collapses
        // `slot_ctx_cap` at high `--slots`.
        let ring_cap = t.sliding_window_size + 64;
        let local_cache_mode = if kv_fp8 { 3 } else { 1 };
        let global_cache_mode = if kv_fp8 { 2 } else { 0 };
        let local_row_bytes = if kv_fp8 { kv_dim } else { kv_dim * 2 };
        let global_row_bytes = if kv_fp8 { kv_dim } else { kv_dim * 2 };

        let mut visit_is_local = Vec::with_capacity(t.num_visits());
        let mut num_local = 0usize;
        let mut num_global = 0usize;
        let mut count_layer = |l: usize| {
            let loc = t.is_local_layer(l);
            visit_is_local.push(loc);
            if loc {
                num_local += 1;
            } else {
                num_global += 1;
            }
        };
        if let Some(lc) = &t.loop_config {
            for l in 0..lc.core_start {
                count_layer(l);
            }
            for _ in 0..lc.num_passes {
                for l in lc.core_start..lc.core_end {
                    count_layer(l);
                }
            }
            for l in lc.core_end..t.num_hidden_layers {
                count_layer(l);
            }
        } else {
            for l in 0..t.num_hidden_layers {
                count_layer(l);
            }
        }

        let per_visit_conv = align256(hist * kv_dim * 2) * 2 + align256(hist * h * 2) * 2;
        let conv_bytes = t.num_visits() * per_visit_conv;
        let per_local_kv = align256(ring_cap * local_row_bytes) * 2;
        let fixed_per_slot = conv_bytes + num_local * per_local_kv;
        let total_slots = n_slots + 1;

        // TP=2 passes the tighter of both ranks' free-VRAM figures so every rank derives the same
        // `slot_ctx_cap` that serve advertises from rank 0; otherwise a rank with less free VRAM
        // bails in prefill validation while rank 0 launches the TP collective and blocks forever on
        // rank 1's sync flags.
        let free_probe = shared_free_bytes.or_else(|| ctx.memory_for_slots().ok());
        let slot_ctx_cap = if let Some(free_bytes) = free_probe {
            let reserve = (1152usize) << 20; // leave 1.125 GiB headroom for CUDA Graphs & driver
            let avail = free_bytes.saturating_sub(reserve);
            let avail_per_slot = avail / total_slots.max(1);
            let global_budget = avail_per_slot.saturating_sub(fixed_per_slot);
            let bytes_per_global_tok = (num_global.max(1)) * global_row_bytes * 2;
            let max_afford = (global_budget / bytes_per_global_tok.max(1)) & !63usize;
            req_ctx_cap.min(max_afford.max(128))
        } else {
            req_ctx_cap
        };

        let mut cursor = 0usize;
        let mut visit_rel_offs = vec![[0usize; 6]; t.num_visits()];
        for offs in &mut visit_rel_offs {
            offs[0] = cursor;
            cursor += align256(hist * kv_dim * 2);
            offs[1] = cursor;
            cursor += align256(hist * kv_dim * 2);
            offs[2] = cursor;
            cursor += align256(hist * h * 2);
            offs[3] = cursor;
            cursor += align256(hist * h * 2);
        }
        debug_assert_eq!(cursor, conv_bytes);
        for (v, &loc) in visit_is_local.iter().enumerate() {
            if loc {
                let b = align256(ring_cap * local_row_bytes);
                visit_rel_offs[v][4] = cursor;
                cursor += b;
                visit_rel_offs[v][5] = cursor;
                cursor += b;
            }
        }
        for (v, &loc) in visit_is_local.iter().enumerate() {
            if !loc {
                let b = align256(slot_ctx_cap * global_row_bytes);
                visit_rel_offs[v][4] = cursor;
                cursor += b;
                visit_rel_offs[v][5] = cursor;
                cursor += b;
            }
        }
        let slot_arena_stride = align256(cursor.max(256));
        let arena = DeviceBuffer::alloc(ctx, total_slots * slot_arena_stride)?;
        let d_zero_conv = DeviceBuffer::alloc(ctx, conv_bytes.max(256))?;
        d_zero_conv.zero()?;

        let base0 = arena.ptr();
        let mut host_bs = Vec::with_capacity(t.num_visits() * 12);
        for offs in &visit_rel_offs {
            for &rel in offs {
                host_bs.push(base0 + rel as u64);
                host_bs.push(slot_arena_stride as u64);
            }
        }
        let d_base_and_stride = DeviceBuffer::alloc(ctx, (host_bs.len() * 8).max(64))?;
        d_base_and_stride.write(0, bytemuck::cast_slice(&host_bs))?;

        let d_visit_ptrs = DeviceBuffer::alloc(ctx, (t.num_visits() * 6 * MAX_BATCH_SLOTS * 8).max(256))?;
        d_visit_ptrs.zero()?;
        let d_batch_io = DeviceBuffer::alloc(ctx, 4096)?;
        d_batch_io.zero()?;
        // Never let one ragged launch cover more rows than the ring can hold distinct positions.
        let max_ragged_rows = max_rows.max(MAX_BATCH_SLOTS).min(ring_cap);
        debug_assert!(ring_cap >= max_ragged_rows && ring_cap > t.sliding_window_size);
        let d_ragged_meta = DeviceBuffer::alloc(ctx, (max_ragged_rows * 12 + 1024).max(2048))?;
        d_ragged_meta.zero()?;

        Ok(Self {
            n_slots,
            total_slots,
            slot_ctx_cap,
            ring_cap,
            local_cache_mode,
            global_cache_mode,
            local_row_bytes,
            global_row_bytes,
            conv_bytes,
            slot_arena_stride,
            visit_is_local,
            visit_rel_offs,
            arena,
            d_zero_conv,
            d_base_and_stride,
            d_visit_ptrs,
            d_batch_io,
            d_ragged_meta,
            max_ragged_rows,
            mslot_warmed: [false; 6],
            graph_mslot: std::array::from_fn(|_| None),
        })
    }

    #[inline]
    pub fn toks_ptr(&self) -> u64 {
        self.d_batch_io.ptr()
    }
    #[inline]
    pub fn slot_ids_ptr(&self) -> u64 {
        self.d_batch_io.ptr() + 256
    }
    #[inline]
    pub fn pos_ptr(&self) -> u64 {
        self.d_batch_io.ptr() + 512
    }
    #[inline]
    pub fn sample_cfgs_ptr(&self) -> u64 {
        self.d_batch_io.ptr() + 768
    }
    #[inline]
    pub fn rng_seeds_ptr(&self) -> u64 {
        self.d_batch_io.ptr() + 1792
    }
    #[inline]
    pub fn out_toks_ptr(&self) -> u64 {
        self.d_batch_io.ptr() + 2304
    }
    #[inline]
    pub fn visit_ptr_array(&self, visit: usize, kind: usize) -> u64 {
        self.d_visit_ptrs.ptr() + ((visit * 6 + kind) * MAX_BATCH_SLOTS * 8) as u64
    }
    #[inline]
    pub fn ragged_seg_starts_ptr(&self) -> u64 {
        self.d_ragged_meta.ptr()
    }
    #[inline]
    pub fn ragged_tok_slot_pos_ptr(&self) -> u64 {
        self.d_ragged_meta.ptr() + (self.max_ragged_rows * 4) as u64
    }
    #[inline]
    pub fn ragged_seg_bounds_ptr(&self) -> u64 {
        self.d_ragged_meta.ptr() + (self.max_ragged_rows * 12) as u64
    }
    #[inline]
    pub fn slot_base_ptr(&self, slot: usize) -> u64 {
        self.arena.ptr() + (slot * self.slot_arena_stride) as u64
    }
}

#[allow(dead_code)]
pub(crate) struct SingleSlot {
    pub ctx_cap: usize,
    pub pos: usize,
    pub mtp_len: usize,
    pub arena: DeviceBuffer,
    pub reset_zero_bytes: usize,
    pub local_state_bytes: usize,
    pub visits: Vec<VisitSlot>,
    pub mtp_layers: Vec<MtpLayerSlot>,
    pub d_round_io: DeviceBuffer,    // [pos, mtp_pos, draft_toks[0..bs], spec_argmax[0..bs], draft_confs[0..bs], emitted, emitted_toks[0..bs], old_mtp_len, last_row_idx]
    pub d_sample_temps: DeviceBuffer,// [MAX_SPEC_WIDTH, 4] f32 ([temp, top_p, min_p, top_k])
    pub d_sample_seeds: DeviceBuffer,// [MAX_SPEC_WIDTH] u64
    pub d_mtp_f_rnn_ptr: u64,        // [hidden] BF16 inside arena
    pub d_sconv_ptrs: DeviceBuffer,  // [num_visits * 4 * 2] u64
    pub decode_m1_warmed: bool,
    pub graph_decode_m1: Option<GraphExec>,
    pub decode_m1_sample_warmed: bool,
    pub graph_decode_m1_sample: Option<GraphExec>,
    pub decode_m1_taps_warmed: bool,
    pub graph_decode_m1_taps: Option<GraphExec>,
    pub decode_m1_taps_sample_warmed: bool,
    pub graph_decode_m1_taps_sample: Option<GraphExec>,
    pub verify_warmed: [bool; 6],
    pub graph_verify_w: [Option<GraphExec>; 6],
    pub round_w_warmed: [bool; MAX_SPEC_WIDTH],
    pub graph_round_w: [Option<GraphExec>; MAX_SPEC_WIDTH],
    pub round_w_sample_warmed: [bool; MAX_SPEC_WIDTH],
    pub graph_round_w_sample: [Option<GraphExec>; MAX_SPEC_WIDTH],
    pub measured_round_ms: [f32; MAX_SPEC_WIDTH],
    pub propose_warmed: bool,
    pub graph_propose: Option<GraphExec>,
    pub spec_round_warmed: bool,
    pub graph_spec_round: Option<GraphExec>,
    pub commit_warmed: [bool; 8],
    pub graph_commit: [Option<GraphExec>; 8],
}

impl SingleSlot {
    #[inline]
    pub fn pos_ptr(&self) -> u64 {
        self.d_round_io.ptr()
    }

    #[inline]
    pub fn mtp_pos_ptr(&self) -> u64 {
        self.d_round_io.ptr() + 4
    }

    #[inline]
    pub fn draft_toks_ptr(&self) -> u64 {
        self.d_round_io.ptr() + 8
    }

    #[inline]
    pub fn spec_argmax_ptr(&self, bs: usize) -> u64 {
        let cap = bs.max(MAX_SPEC_WIDTH);
        self.d_round_io.ptr() + (8 + cap * 4) as u64
    }

    #[inline]
    pub fn draft_confs_ptr(&self, bs: usize) -> u64 {
        let cap = bs.max(MAX_SPEC_WIDTH);
        self.d_round_io.ptr() + (8 + 2 * cap * 4) as u64
    }

    #[inline]
    pub fn spec_emitted_ptr(&self, bs: usize) -> u64 {
        let cap = bs.max(MAX_SPEC_WIDTH);
        self.d_round_io.ptr() + ((2 + 3 * cap) * 4) as u64
    }

    #[inline]
    pub fn spec_old_mtp_len_ptr(&self, bs: usize) -> u64 {
        let cap = bs.max(MAX_SPEC_WIDTH);
        self.d_round_io.ptr() + ((3 + 4 * cap) * 4) as u64
    }

    #[inline]
    pub fn spec_last_row_idx_ptr(&self, bs: usize) -> u64 {
        let cap = bs.max(MAX_SPEC_WIDTH);
        self.d_round_io.ptr() + ((4 + 4 * cap) * 4) as u64
    }
}

impl SingleSlot {
    pub fn allocate(ctx: &Context, cfg: &Inkling2Config, ctx_cap: usize, max_rows: usize, has_mtp: bool, kv_fp8: bool) -> Result<Self> {
        let t = &cfg.text;
        let h = t.hidden_size;
        let kv_dim = t.num_key_value_heads * t.head_dim;
        let bf16_row_bytes = kv_dim * 2;
        let global_row_bytes = if kv_fp8 { kv_dim } else { bf16_row_bytes };
        let hist = t.sconv_kernel_size - 1;
        let ring_cap = t.sliding_window_size + max_rows.max(MAX_SPEC_WIDTH) + 16;

        let mut cursor = 0usize;
        for _ in 0..t.num_visits() {
            cursor += align256(hist * kv_dim * 2) * 2 + align256(hist * h * 2) * 2;
        }
        let mtp_h = cfg.mtp.as_ref().map_or(h, |m| m.hidden_size);
        if has_mtp {
            cursor += align256(mtp_h * 2);
        }
        let reset_zero_bytes = cursor;

        // Layout `arena` as `[conv_ptrs + mtp_f_rnn (0..reset_zero_bytes), local SWA rings + MTP local rings (..local_state_bytes), global KV caches (..cursor)]`
        // so chunk-boundary `PrefixCache` snapshots/restores all mutable local state in ONE contiguous DMA copy while global KV stays in-place!
        for v in 0..t.num_visits() {
            if t.is_local_visit(v) {
                cursor += align256(ring_cap * bf16_row_bytes) * 2;
            }
        }
        if has_mtp {
            if let Some(m) = &cfg.mtp {
                let m_kv_dim = m.num_key_value_heads * m.head_dim;
                let m_ring_cap = m.sliding_window_size + max_rows + 16;
                for l in 0..m.num_hidden_layers {
                    if m.local_layer_ids.contains(&l) {
                        cursor += align256(m_ring_cap * m_kv_dim * 2) * 2;
                    }
                }
            }
        }
        let local_state_bytes = cursor;

        for v in 0..t.num_visits() {
            if !t.is_local_visit(v) {
                cursor += align256(ctx_cap * global_row_bytes) * 2;
            }
        }
        if has_mtp {
            if let Some(m) = &cfg.mtp {
                let m_kv_dim = m.num_key_value_heads * m.head_dim;
                let mtp_kv_fp8 = kv_fp8 && ctx_cap > AUTO_FP8_KV_CTX_THRESHOLD;
                for l in 0..m.num_hidden_layers {
                    if !m.local_layer_ids.contains(&l) {
                        let row_b = if mtp_kv_fp8 { m_kv_dim } else { m_kv_dim * 2 };
                        cursor += align256(ctx_cap * row_b) * 2;
                    }
                }
            }
        }

        let arena = DeviceBuffer::alloc(ctx, cursor.max(256))?;
        let base_ptr = arena.ptr();
        let mut off = 0usize;
        fn bump(base_ptr: u64, off: &mut usize, bytes: usize) -> u64 {
            let p = base_ptr + *off as u64;
            *off += align256(bytes);
            p
        }

        let mut conv_ptrs = Vec::with_capacity(t.num_visits());
        for _ in 0..t.num_visits() {
            let kc = bump(base_ptr, &mut off, hist * kv_dim * 2);
            let vc = bump(base_ptr, &mut off, hist * kv_dim * 2);
            let ac = bump(base_ptr, &mut off, hist * h * 2);
            let mc = bump(base_ptr, &mut off, hist * h * 2);
            conv_ptrs.push((kc, vc, ac, mc));
        }
        let d_mtp_f_rnn_ptr = if has_mtp { bump(base_ptr, &mut off, mtp_h * 2) } else { 0 };
        debug_assert_eq!(off, reset_zero_bytes);
        arena.write(0, &vec![0u8; reset_zero_bytes])?;

        // 1. Bump all local SWA rings (target + MTP) first so `0..local_state_bytes` is contiguous
        let mut visit_kv_ptrs = vec![(0u64, 0u64, 0i32, 0usize); t.num_visits()];
        for (v, dst) in visit_kv_ptrs.iter_mut().enumerate() {
            if t.is_local_visit(v) {
                let k_ptr = bump(base_ptr, &mut off, ring_cap * bf16_row_bytes);
                let v_ptr = bump(base_ptr, &mut off, ring_cap * bf16_row_bytes);
                *dst = (k_ptr, v_ptr, 1i32, ring_cap);
            }
        }
        let mut mtp_layers = Vec::new();
        if has_mtp {
            if let Some(m) = &cfg.mtp {
                let m_kv_dim = m.num_key_value_heads * m.head_dim;
                let m_ring_cap = m.sliding_window_size + max_rows + 16;
                for l in 0..m.num_hidden_layers {
                    if m.local_layer_ids.contains(&l) {
                        let k_ptr = bump(base_ptr, &mut off, m_ring_cap * m_kv_dim * 2);
                        let v_ptr = bump(base_ptr, &mut off, m_ring_cap * m_kv_dim * 2);
                        mtp_layers.push(MtpLayerSlot { cache_mode: 1, cache_cap: m_ring_cap, k_ptr, v_ptr });
                    } else {
                        mtp_layers.push(MtpLayerSlot { cache_mode: 0, cache_cap: 0, k_ptr: 0, v_ptr: 0 });
                    }
                }
            }
        }
        debug_assert_eq!(off, local_state_bytes);

        // 2. Bump all global KV caches (target + MTP) after `local_state_bytes`
        for (v, dst) in visit_kv_ptrs.iter_mut().enumerate() {
            if !t.is_local_visit(v) {
                let cache_mode = if kv_fp8 { 2i32 } else { 0i32 };
                let k_ptr = bump(base_ptr, &mut off, ctx_cap * global_row_bytes);
                let v_ptr = bump(base_ptr, &mut off, ctx_cap * global_row_bytes);
                *dst = (k_ptr, v_ptr, cache_mode, ctx_cap);
            }
        }
        if has_mtp {
            if let Some(m) = &cfg.mtp {
                let m_kv_dim = m.num_key_value_heads * m.head_dim;
                let mtp_kv_fp8 = kv_fp8 && ctx_cap > AUTO_FP8_KV_CTX_THRESHOLD;
                for (l, slot_m) in mtp_layers.iter_mut().enumerate() {
                    if !m.local_layer_ids.contains(&l) {
                        let (cache_mode, row_b) = if mtp_kv_fp8 { (2i32, m_kv_dim) } else { (0i32, m_kv_dim * 2) };
                        let k_ptr = bump(base_ptr, &mut off, ctx_cap * row_b);
                        let v_ptr = bump(base_ptr, &mut off, ctx_cap * row_b);
                        *slot_m = MtpLayerSlot { cache_mode, cache_cap: ctx_cap, k_ptr, v_ptr };
                    }
                }
            }
        }

        let mut visits = Vec::with_capacity(t.num_visits());
        for (v, &(k_conv_ptr, v_conv_ptr, attn_conv_ptr, mlp_conv_ptr)) in conv_ptrs.iter().enumerate() {
            let (k_ptr, v_ptr, cache_mode, cache_cap) = visit_kv_ptrs[v];
            visits.push(VisitSlot {
                cache_mode,
                cache_cap,
                k_ptr,
                v_ptr,
                k_conv_ptr,
                v_conv_ptr,
                attn_conv_ptr,
                mlp_conv_ptr,
            });
        }

        let bs = cfg.mtp.as_ref().map_or(8, |m| m.block_size).max(MAX_SPEC_WIDTH);
        let d_round_io = DeviceBuffer::alloc(ctx, ((6 + 4 * bs).max(256)) * 4)?;
        d_round_io.zero()?;
        let d_sample_temps = DeviceBuffer::alloc(ctx, MAX_SPEC_WIDTH * 16)?;
        d_sample_temps.zero()?;
        let d_sample_seeds = DeviceBuffer::alloc(ctx, MAX_SPEC_WIDTH * 8)?;
        d_sample_seeds.zero()?;
        let d_sconv_ptrs = DeviceBuffer::alloc(ctx, (t.num_visits() * 4 * 2 * 8).max(64))?;
        d_sconv_ptrs.zero()?;

        Ok(Self {
            ctx_cap,
            pos: 0,
            mtp_len: 0,
            arena,
            reset_zero_bytes,
            local_state_bytes,
            visits,
            mtp_layers,
            d_round_io,
            d_sample_temps,
            d_sample_seeds,
            d_mtp_f_rnn_ptr,
            d_sconv_ptrs,
            decode_m1_warmed: false,
            graph_decode_m1: None,
            decode_m1_sample_warmed: false,
            graph_decode_m1_sample: None,
            decode_m1_taps_warmed: false,
            graph_decode_m1_taps: None,
            decode_m1_taps_sample_warmed: false,
            graph_decode_m1_taps_sample: None,
            verify_warmed: [false; 6],
            graph_verify_w: std::array::from_fn(|_| None),
            round_w_warmed: [false; MAX_SPEC_WIDTH],
            graph_round_w: std::array::from_fn(|_| None),
            round_w_sample_warmed: [false; MAX_SPEC_WIDTH],
            graph_round_w_sample: std::array::from_fn(|_| None),
            measured_round_ms: [
                2.85, 3.55, 4.15, 4.65, 5.10, 5.55, 5.95, 6.35,
                6.80, 7.15, 7.50, 7.85, 8.20, 8.55, 8.90, 9.25,
            ],
            propose_warmed: false,
            graph_propose: None,
            spec_round_warmed: false,
            graph_spec_round: None,
            commit_warmed: [false; 8],
            graph_commit: std::array::from_fn(|_| None),
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PtrSlice(pub u64);

impl PtrSlice {
    #[inline]
    pub fn ptr(&self) -> u64 {
        self.0
    }
}

/// Phase-aliased activation scratch (`-1.6 GiB` VRAM vs unaliased `v0.2.0`):
/// - Persistent cross-visit buffers (`d_blocks`, `d_prelude_blocks`, `d_bank`, `d_captured_taps`, `d_partial`, `d_attn_out`, `d_qkv_mlp_src`, `d_xq/xs/xa`) never alias.
/// - Disjoint within-visit sub-phases (`Controller`, `Attention`, `MoE`, `Logits`) share a single `d_transient` `DeviceBuffer`.
#[allow(dead_code)]
pub(crate) struct Scratch {
    pub max_rows: usize,
    pub max_logit_rows: usize,
    pub d_tokens: DeviceBuffer,
    pub d_partial: DeviceBuffer,
    pub d_prelude_partial: DeviceBuffer,
    pub d_blocks: Vec<DeviceBuffer>,
    pub d_prelude_blocks: Vec<DeviceBuffer>,
    pub d_bank: Vec<DeviceBuffer>,
    pub d_attn_out: DeviceBuffer,
    pub _d_qkv_src_arena: DeviceBuffer,
    pub d_q_src: PtrSlice,
    pub d_k_src: PtrSlice,
    pub d_v_src: PtrSlice,
    pub d_mlp_normed: PtrSlice,
    pub d_transient: DeviceBuffer,
    pub logits_byte_off: usize,
    // Phase A: Loop controllers
    pub d_ares_f32: PtrSlice,
    pub d_loop_msgs_f32: PtrSlice,
    pub d_ctrl_out_f32: PtrSlice,
    pub d_ctrl_norm_cat: PtrSlice,
    pub d_ctrl_lat: PtrSlice,
    // Phase B: Attention body
    pub d_qpack_tmp: PtrSlice,
    pub d_k_raw: PtrSlice,
    pub d_v_raw: PtrSlice,
    pub d_gate_raw: PtrSlice,
    pub d_sink_raw: PtrSlice,
    pub d_q_clip: PtrSlice,
    pub d_r_clip: PtrSlice,
    pub d_gqa_out: PtrSlice,
    pub d_attn_proj: PtrSlice,
    pub d_attn_splitk: PtrSlice,
    // Phase C: MoE body
    pub d_rtr_logits: PtrSlice,
    pub d_rtr_ids: PtrSlice,
    pub d_rtr_wts: PtrSlice,
    pub d_dst2src: PtrSlice,
    pub d_mbf: PtrSlice,
    pub d_mq: PtrSlice,
    pub d_ms: PtrSlice,
    pub d_ma: PtrSlice,
    pub d_part: PtrSlice,
    pub d_moe_out: PtrSlice,
    // Phase D: Final unembed / logits
    pub d_final_norm: PtrSlice,
    pub d_logits: PtrSlice,
    pub d_vocab_pvals: PtrSlice,
    pub d_vocab_pidxs: PtrSlice,
    // Dedicated small state / counters
    pub d_eoff: DeviceBuffer,
    pub d_splitk_ctrs: DeviceBuffer,
    pub d_xq: DeviceBuffer,
    pub d_xs: DeviceBuffer,
    pub d_xa: DeviceBuffer,
    pub d_argmax_ids: DeviceBuffer,
    pub d_pass_msgs_f32: DeviceBuffer,
    pub d_pass_msgs_norm: DeviceBuffer,
    pub d_captured_taps: Vec<DeviceBuffer>,
    pub _d_verify_conv_arena: DeviceBuffer,
    pub verify_conv_ptrs: Vec<[u64; 4]>,
}

impl Scratch {
    pub fn read_logits(&self, dst: &mut [u8]) -> Result<()> {
        self.d_transient.read(self.logits_byte_off, dst)
    }

    pub fn allocate(ctx: &Context, cfg: &Inkling2Config, max_rows: usize, has_mtp: bool, multi_slot: bool) -> Result<Self> {
        let t = &cfg.text;
        let h = t.hidden_size;
        let q_dim = t.num_attention_heads * t.head_dim;
        let kv_dim = t.num_key_value_heads * t.head_dim;
        let r_dim = t.num_attention_heads * t.d_rel;
        let sc = t.sconv_kernel_size;
        let n_exp = t.n_routed_experts;
        let top_k = t.num_experts_per_tok;
        let inter = t.intermediate_size;
        let gate_rank = t.loop_config.as_ref().map_or(64, |lc| lc.gate_rank);
        let verify_max_rows = cfg.mtp.as_ref().map_or(8, |m| m.block_size.max(MAX_SPEC_WIDTH));
        let max_logit_rows = if multi_slot { MAX_BATCH_SLOTS } else { verify_max_rows.max(16) };
        let max_rows = max_rows.max(max_logit_rows);
        let n_taps = if has_mtp { cfg.mtp.as_ref().map_or(0, |m| m.target_layer_ids.len()) } else { 0 };

        let alloc = |bytes: usize| DeviceBuffer::alloc(ctx, bytes.max(16));

        let mut d_blocks = Vec::with_capacity(10);
        for _ in 0..10 {
            d_blocks.push(alloc(max_rows * h * 2)?);
        }
        let mut d_prelude_blocks = Vec::with_capacity(4);
        let mut d_bank = Vec::with_capacity(4);
        for _ in 0..4 {
            d_prelude_blocks.push(alloc(max_rows * h * 2)?);
            d_bank.push(alloc(max_rows * h * 2)?);
        }
        let mut d_captured_taps = Vec::with_capacity(n_taps);
        for _ in 0..n_taps {
            d_captured_taps.push(alloc(max_rows * h * 2)?);
        }

        let per_visit_vconv = align256(verify_max_rows * kv_dim * 2) * 2 + align256(verify_max_rows * h * 2) * 2;
        let d_verify_conv_arena = alloc(if has_mtp { (t.num_visits() * per_visit_vconv).max(256) } else { 256 })?;
        let vc_base = d_verify_conv_arena.ptr();
        let mut vc_cur = 0usize;
        let mut verify_conv_ptrs = Vec::with_capacity(t.num_visits());
        for _ in 0..t.num_visits() {
            if has_mtp {
                let p0 = vc_base + vc_cur as u64;
                vc_cur += align256(verify_max_rows * kv_dim * 2);
                let p1 = vc_base + vc_cur as u64;
                vc_cur += align256(verify_max_rows * kv_dim * 2);
                let p2 = vc_base + vc_cur as u64;
                vc_cur += align256(verify_max_rows * h * 2);
                let p3 = vc_base + vc_cur as u64;
                vc_cur += align256(verify_max_rows * h * 2);
                verify_conv_ptrs.push([p0, p1, p2, p3]);
            } else {
                verify_conv_ptrs.push([0; 4]);
            }
        }

        let qkv_step = align256(max_rows * h * 2);
        let d_qkv_src_arena = alloc(3 * qkv_step)?;
        let qkv_base = d_qkv_src_arena.ptr();
        let d_q_src = PtrSlice(qkv_base);
        let d_k_src = PtrSlice(qkv_base + qkv_step as u64);
        let d_v_src = PtrSlice(qkv_base + (2 * qkv_step) as u64);
        let d_mlp_normed = PtrSlice(qkv_base); // `d_q_src` is dead before pre-MLP norm writes `d_mlp_normed`!

        let kv_pack_rows = kv_dim + t.num_key_value_heads * sc;
        let full_pack_rows = q_dim + r_dim + q_dim + t.num_attention_heads + 2 * kv_pack_rows;
        let vocab_parts = 64usize;

        // Compute exact byte sizes for each disjoint sub-phase inside `d_transient`:
        let bump_off = |cur: &mut usize, bytes: usize| -> usize {
            let o = *cur;
            *cur += align256(bytes.max(16));
            o
        };

        // Phase A: Loop controllers
        let mut cur_a = 0usize;
        let off_ares = bump_off(&mut cur_a, 3 * max_rows * h * 4);
        let off_msgs = bump_off(&mut cur_a, 3 * max_rows * h * 4);
        let off_cout = bump_off(&mut cur_a, 3 * max_rows * h * 4);
        let off_ncat = bump_off(&mut cur_a, 3 * max_rows * 2 * h * 2);
        let off_clat = bump_off(&mut cur_a, 3 * max_rows * gate_rank * 2);

        // Phase B: Attention body (`d_attn_splitk` only used when `n_rows * group <= 64`, i.e. `<= 64` total Qs!)
        let mut cur_b = 0usize;
        let off_qpack = bump_off(&mut cur_b, max_rows * full_pack_rows * 2);
        let off_kraw = bump_off(&mut cur_b, max_rows * kv_pack_rows * 2);
        let off_vraw = bump_off(&mut cur_b, max_rows * kv_pack_rows * 2);
        let off_gate = bump_off(&mut cur_b, max_rows * q_dim * 2);
        let off_sink = bump_off(&mut cur_b, max_rows * t.num_attention_heads * 2);
        let off_qclip = bump_off(&mut cur_b, max_rows * q_dim * 2);
        let off_rclip = bump_off(&mut cur_b, max_rows * r_dim * 2);
        let off_gqa = bump_off(&mut cur_b, max_rows * q_dim * 2);
        let off_aproj = bump_off(&mut cur_b, max_rows * h * 2);
        let off_splitk = bump_off(&mut cur_b, 64 * t.num_attention_heads.max(8) * 32 * 130 * 4);

        // Phase C: MoE body
        let mut cur_c = 0usize;
        let off_rlog = bump_off(&mut cur_c, max_rows * n_exp * 4);
        let off_rids = bump_off(&mut cur_c, max_rows * top_k * 4);
        let off_rwts = bump_off(&mut cur_c, max_rows * top_k * 4);
        let off_d2s = bump_off(&mut cur_c, max_rows * top_k * 4);
        let off_mbf = bump_off(&mut cur_c, max_rows * top_k * inter * 2);
        let off_mq = bump_off(&mut cur_c, max_rows * top_k * inter);
        let off_ms = bump_off(&mut cur_c, max_rows * top_k * (inter / 16).max(1));
        let off_ma = bump_off(&mut cur_c, max_rows * top_k * 4);
        let off_part = bump_off(&mut cur_c, max_rows * top_k * h * 4);
        let off_mout = bump_off(&mut cur_c, max_rows * h * 2);

        // Phase D: Final norm + unembed logits + argmax scratch
        let mut cur_d = 0usize;
        let off_fnorm = bump_off(&mut cur_d, max_logit_rows * h * 2);
        let off_logits = bump_off(&mut cur_d, max_logit_rows * t.vocab_size * 4);
        let off_vpvals = bump_off(&mut cur_d, max_logit_rows * vocab_parts * 4 * 4);
        let off_vpidxs = bump_off(&mut cur_d, max_logit_rows * vocab_parts * 4);

        let transient_bytes = cur_a.max(cur_b).max(cur_c).max(cur_d).max(256);
        let d_transient = alloc(transient_bytes)?;
        let tb = d_transient.ptr();
        let ps = |off: usize| PtrSlice(tb + off as u64);

        let d_eoff = alloc((n_exp + 1024) * 4)?;
        d_eoff.zero()?;
        let d_splitk_ctrs = alloc((256 + 256 * 256).max(t.num_key_value_heads * 16) * 4)?;
        d_splitk_ctrs.zero()?;
        let max_mx_k = h.max(q_dim).max(2 * h);
        let d_xq = alloc((max_rows * max_mx_k).max(4 * 16 * 4608 * 4 + 4096))?;
        d_xq.zero()?;
        let pass_msg_slots = t.loop_config.as_ref().map_or(1, |lc| 4 * (lc.core_end - lc.core_start));
        let d_pass_msgs_f32 = alloc(pass_msg_slots * max_logit_rows * h * 4)?;
        let d_pass_msgs_norm = alloc(pass_msg_slots * max_logit_rows * h * 2)?;

        Ok(Self {
            max_rows,
            max_logit_rows,
            d_tokens: alloc(max_rows * 4)?,
            d_partial: alloc(max_rows * h * 2)?,
            d_prelude_partial: alloc(max_rows * h * 2)?,
            d_blocks,
            d_prelude_blocks,
            d_bank,
            d_attn_out: alloc(max_rows * h * 2)?,
            _d_qkv_src_arena: d_qkv_src_arena,
            d_q_src,
            d_k_src,
            d_v_src,
            d_mlp_normed,
            d_transient,
            logits_byte_off: off_logits,
            d_ares_f32: ps(off_ares),
            d_loop_msgs_f32: ps(off_msgs),
            d_ctrl_out_f32: ps(off_cout),
            d_ctrl_norm_cat: ps(off_ncat),
            d_ctrl_lat: ps(off_clat),
            d_qpack_tmp: ps(off_qpack),
            d_k_raw: ps(off_kraw),
            d_v_raw: ps(off_vraw),
            d_gate_raw: ps(off_gate),
            d_sink_raw: ps(off_sink),
            d_q_clip: ps(off_qclip),
            d_r_clip: ps(off_rclip),
            d_gqa_out: ps(off_gqa),
            d_attn_proj: ps(off_aproj),
            d_attn_splitk: ps(off_splitk),
            d_rtr_logits: ps(off_rlog),
            d_rtr_ids: ps(off_rids),
            d_rtr_wts: ps(off_rwts),
            d_dst2src: ps(off_d2s),
            d_mbf: ps(off_mbf),
            d_mq: ps(off_mq),
            d_ms: ps(off_ms),
            d_ma: ps(off_ma),
            d_part: ps(off_part),
            d_moe_out: ps(off_mout),
            d_final_norm: ps(off_fnorm),
            d_logits: ps(off_logits),
            d_vocab_pvals: ps(off_vpvals),
            d_vocab_pidxs: ps(off_vpidxs),
            d_eoff,
            d_splitk_ctrs,
            d_xq,
            d_xs: alloc(max_rows * (max_mx_k / 16).max(4) * 8)?,
            d_xa: alloc(max_rows * 4)?,
            d_argmax_ids: alloc(max_logit_rows.max(32) * 4)?,
            d_pass_msgs_f32,
            d_pass_msgs_norm,
            d_captured_taps,
            _d_verify_conv_arena: d_verify_conv_arena,
            verify_conv_ptrs,
        })
    }
}

pub(crate) fn try_capture_graph<F>(stream: &Stream, mut body: F) -> Result<Option<GraphExec>>
where
    F: FnMut() -> Result<()>,
{
    stream.synchronize()?;
    let cap = match Graph::begin_capture_relaxed(stream) {
        Ok(c) => c,
        Err(_) => {
            body()?;
            return Ok(None);
        }
    };
    if body().is_err() {
        drop(cap);
        body()?;
        return Ok(None);
    }
    let g = match cap.end() {
        Ok(g) => g,
        Err(_) => {
            body()?;
            return Ok(None);
        }
    };
    // `CUDA_GRAPH_INSTANTIATE_FLAG_USE_NODE_PRIORITY` (`0x8`) preserves stream priorities
    // on captured kernel nodes so critical-path `stream` (`prio = -1`) preempts background `prefetch_stream` (`prio = 0`).
    let exec = if env_default_on("LUNATIC_INK_GRAPH_NODE_PRIO") {
        g.instantiate(8).or_else(|_| g.instantiate(0))?
    } else {
        g.instantiate(0)?
    };
    exec.upload(stream)?;
    exec.launch(stream)?;
    Ok(Some(exec))
}

impl Drop for InklingCuda {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        let _ = self.prefetch_stream.synchronize();
    }
}

enum InklingDraft {
    DSpark(Box<crate::mtp::MtpCuda>),
    DFlash2 {
        model: Box<Qwen4DFlash2>,
        packed_taps: DeviceBuffer,
    },
}

impl InklingDraft {
    fn dspark(model: crate::mtp::MtpCuda) -> Self {
        Self::DSpark(Box::new(model))
    }
}

struct InklingRankParts {
    dev: Device,
    sm: Sm,
    ctx: Context,
    stream: Stream,
    pf: Stream,
    ef: Event,
    ej: Event,
    kernels: Kernels,
}

/// Cluster-wide parameters planned by Rank 0 for 2-node RDMA `TP=2` Inkling-2-Mini.
#[derive(Clone, Copy, Debug)]
pub(crate) struct InklingClusterPlan {
    pub eff_chunk: usize,
    pub max_rows: usize,
    pub slot_stride_elems: usize,
    pub syncs_per_step: i32,
    pub per_rank_host_budget: usize,
    pub pf_enabled: bool,
    pub explicit_slots: Option<usize>,
}

/// Optional cluster-synced prefix-cache overrides for [`InklingCuda::open_single_tp_rank_hf`] and
/// [`InklingCuda::open_single_tp_rank_gguf`], keeping both RDMA `TP=2` nodes locked to identical
/// prefix-cache layout regardless of per-node `INK_NO_PREFIX_CACHE` / `LUNATIC_HOST_PREFIX_SLOTS`.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct InkPrefixOverrides {
    pub pf_enabled: Option<bool>,
    pub explicit_slots: Option<Option<usize>>,
}

pub struct InklingCuda {
    match_decode_gqa: bool,
    pub(crate) ctx: Context,
    pub(crate) dev: Device,
    pub(crate) sm: Sm,
    pub(crate) stream: Stream,
    pub(crate) prefetch_stream: Stream,
    pub(crate) ev_fork: Event,
    pub(crate) ev_join: Event,
    pub(crate) kernels: Kernels,
    pub cfg: Inkling2Config,
    pub(crate) weights: InklingWeights,
    mtp: Option<InklingDraft>,
    pub(crate) slot: SingleSlot,
    pub(crate) mslot: Option<MultiSlotPool>,
    pub(crate) scratch: Scratch,
    pub(crate) prefix_cache: PrefixCache,
    pub chunk: usize,
    pub(crate) opts: CudaOpts,
    pub(crate) force_fp8_prefill_attn: bool,
    pub(crate) use_pdl: bool,
    pub(crate) use_cluster_ctrl: bool,
    pub(crate) use_persist_moe: bool,
    pub(crate) use_l2_prefetch: bool,
    pub(crate) nvfp4_persist_ctas: u32,
    pub(crate) mxfp8_persist_ctas: u32,
    pub(crate) tp_ep: Option<crate::tp::TpRankEndpoints>,
    model_path: std::path::PathBuf,
    kv_snapshot: Option<(std::path::PathBuf, [u64; 3])>,
}

impl InklingCuda {
    pub fn open(ckpt_dir: &Path, ctx_len: usize, chunk: usize, load_mtp: bool) -> Result<Self> {
        let eff_chunk = if ctx_len > AUTO_FP8_KV_CTX_THRESHOLD { chunk.min(1024) } else { chunk };
        Self::open_with_cuda_opts(ckpt_dir, ctx_len, eff_chunk, CudaOpts::fast(load_mtp))
    }

    pub fn open_with_fp8(
        ckpt_dir: &Path,
        ctx_len: usize,
        chunk: usize,
        load_mtp: bool,
        fp8_mtp: bool,
        fp8_unembed: bool,
    ) -> Result<Self> {
        let kv_fp8 = ctx_len > AUTO_FP8_KV_CTX_THRESHOLD || env_flag("INK_KV_FP8");
        Self::open_with_opts(ckpt_dir, ctx_len, chunk, load_mtp, fp8_mtp, fp8_unembed, kv_fp8)
    }

    pub fn open_with_opts(
        ckpt_dir: &Path,
        ctx_len: usize,
        chunk: usize,
        load_mtp: bool,
        fp8_mtp: bool,
        fp8_unembed: bool,
        kv_fp8: bool,
    ) -> Result<Self> {
        Self::open_with_cuda_opts(
            ckpt_dir,
            ctx_len,
            chunk,
            CudaOpts {
                load_mtp,
                qwen4_nvfp4_moe: false,
                fp8_dense_in: false,
                mxfp8_wo: false,
                fp8_unembed,
                fp8_mtp,
                kv_fp8,
                fp8_prefill_attn_auto: false,
                adaptive_spec: false,
                host_kv_mode: crate::runtime::HostKvMode::from_env(),
            },
        )
    }

    pub fn open_with_cuda_opts(
        ckpt_dir: &Path,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
    ) -> Result<Self> {
        let env_slots = std::env::var("LUNATIC_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1)
            .clamp(1, MAX_BATCH_SLOTS);
        Self::open_with_slots(ckpt_dir, ctx_len, chunk, opts, env_slots)
    }

    pub fn open_with_slots(
        ckpt_dir: &Path,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<Self> {
        Self::open_on_device_with_slots(ckpt_dir, None, Device::get(0)?, ctx_len, chunk, opts, n_slots)
    }

    pub fn open_on_device_with_slots(
        ckpt_dir: &Path,
        draft_dir: Option<&Path>,
        dev: Device,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<Self> {
        let n_slots = n_slots.clamp(1, MAX_BATCH_SLOTS);
        if ctx_len < 16 {
            bail!("ctx must be >= 16, got {ctx_len}");
        }
        let chunk = chunk.clamp(16, 4096);
        let cfg = Inkling2Config::load(ckpt_dir)?;
        let df2 = if let Some(dir) = draft_dir.filter(|_| opts.load_mtp) {
            if n_slots != 1 {
                bail!("Inkling DFlash2 requires one slot");
            }
            let draft = DFlash2Config::load(dir)?;
            draft.validate_inkling(&cfg)?;
            Some((dir, draft))
        } else {
            None
        };
        let quant = Inkling2QuantConfig::load_optional(ckpt_dir, cfg.text.num_hidden_layers)?;
        let st = Safetensors::open_dir(ckpt_dir)?;

        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, -1)?;
        let prefetch_stream = Stream::new(&ctx, 0)?;
        let ev_fork = Event::new_disable_timing(&ctx)?;
        let ev_join = Event::new_disable_timing(&ctx)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let mut weights = InklingWeights::load(&ctx, &stream, &kernels, &st, &cfg, quant.as_ref(), opts.fp8_dense_in, opts.mxfp8_wo)?;
        let max_rows = chunk.max(cfg.mtp.as_ref().map_or(8, |m| m.block_size));

        let load_dspark = opts.load_mtp && df2.is_none();
        let dspark = if opts.fp8_unembed {
            let old = std::mem::replace(&mut weights.unembed_w, LinearWeight::Bf16(DeviceBuffer::alloc(&ctx, 16)?));
            let LinearWeight::Bf16(unembed_bf16) = old else {
                unreachable!("unembed starts as Bf16");
            };
            let unembed_fp8 = LinearWeight::quantize_ref_bf16(&ctx, &stream, &kernels, &unembed_bf16, cfg.text.vocab_size, cfg.text.hidden_size)?;
            let loaded_mtp = if load_dspark {
                crate::mtp::MtpCuda::load_optional(ckpt_dir, &ctx, &stream, &kernels, &cfg, &unembed_bf16, &unembed_fp8, max_rows, opts.fp8_mtp)?
            } else {
                None
            };
            drop(unembed_bf16);
            weights.unembed_w = unembed_fp8;
            loaded_mtp
        } else if load_dspark {
            let LinearWeight::Bf16(ref unembed_bf16) = weights.unembed_w else {
                unreachable!("unembed starts as Bf16 before MTP fold");
            };
            crate::mtp::MtpCuda::load_optional(ckpt_dir, &ctx, &stream, &kernels, &cfg, unembed_bf16, &weights.unembed_w, max_rows, opts.fp8_mtp)?
        } else {
            None
        };

        let mtp = if let Some((dir, draft)) = df2 {
            let t = &cfg.text;
            let embed = st.get("model.llm.embed.weight", crate::safetensors::Dtype::Bf16, &[t.vocab_size, t.hidden_size])?;
            let keep = max_rows.min(draft.sliding_window);
            let packed_taps = DeviceBuffer::alloc(&ctx, keep * t.hidden_size * draft.target_layer_ids.len() * 2)?;
            let shortlist = if matches!(sm, Sm::Sm120a | Sm::Sm121a)
                && opts.fp8_mtp
                && weights.unembed_w.fp8_ptrs().is_some()
            {
                crate::mtp::df2_static_ids(ckpt_dir, &cfg)?
            } else {
                None
            };
            let mut model = Qwen4DFlash2::load(
                &ctx, &stream, &kernels, ckpt_dir, dir, draft, embed, &weights.unembed_w,
                t.unpadded_vocab_size, keep, 1, opts.fp8_mtp, shortlist,
            )?;
            model.reset(&stream)?;
            eprintln!(
                "Inkling DFlash2: {} layers, visits {:?}, block {}, window {}, {} valid tokens",
                model.cfg.num_hidden_layers, model.cfg.target_layer_ids, model.cfg.block_size,
                model.cfg.sliding_window, t.unpadded_vocab_size
            );
            if let Some(sl) = &model.shortlist {
                eprintln!("Inkling DFlash2 draft vocabulary: {} rows", sl.total_len);
            }
            Some(InklingDraft::DFlash2 { model: Box::new(model), packed_taps })
        } else {
            dspark.map(InklingDraft::dspark)
        };

        let has_mtp = mtp.is_some();
        let mut runner = Self::finish_open(
            dev,
            sm,
            ctx,
            stream,
            prefetch_stream,
            ev_fork,
            ev_join,
            kernels,
            cfg,
            weights,
            mtp,
            ctx_len,
            chunk,
            max_rows,
            opts,
            n_slots,
            has_mtp,
            None,
            true,
            None,
            None,
            InkPrefixOverrides::default(),
        )?;
        runner.init_kv_snapshot(ckpt_dir);
        Ok(runner)
    }

    /// Open an `inkling2_loop` GGUF + `.qsc` sidecar (+ optional `dspark-*.gguf` drafter) on CUDA (`sm_86` / `sm_120a`).
    pub fn open_gguf_with_slots(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        dspark_g: Option<&gguf::Gguf>,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<Self> {
        Self::open_gguf_on_device_with_slots(g, sc, dspark_g, Device::get(0)?, ctx_len, chunk, opts, n_slots)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_gguf_on_device_with_slots(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        dspark_g: Option<&gguf::Gguf>,
        dev: Device,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<Self> {
        let n_slots = n_slots.clamp(1, MAX_BATCH_SLOTS);
        if ctx_len < 16 {
            bail!("ctx must be >= 16, got {ctx_len}");
        }
        let chunk = chunk.clamp(16, 4096);
        let eff_dspark = if opts.load_mtp { dspark_g } else { None };
        let cfg = Inkling2Config::from_gguf(g, eff_dspark)?;

        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let stream = Stream::new(&ctx, -1)?;
        let prefetch_stream = Stream::new(&ctx, 0)?;
        let ev_fork = Event::new_disable_timing(&ctx)?;
        let ev_join = Event::new_disable_timing(&ctx)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let mut weights = InklingWeights::load_gguf_qsc(
            &ctx,
            &stream,
            &kernels,
            g,
            sc,
            &cfg,
            opts.fp8_dense_in,
            opts.mxfp8_wo,
            None,
            0,
            1,
        )?;
        let max_rows = chunk.max(cfg.mtp.as_ref().map_or(8, |m| m.block_size));

        if opts.fp8_unembed {
            let old = std::mem::replace(&mut weights.unembed_w, LinearWeight::Bf16(DeviceBuffer::alloc(&ctx, 16)?));
            let LinearWeight::Bf16(unembed_bf16) = old else {
                unreachable!("unembed starts as Bf16");
            };
            weights.unembed_w = LinearWeight::quantize_from_bf16(
                &ctx,
                &stream,
                &kernels,
                unembed_bf16,
                cfg.text.vocab_size,
                cfg.text.hidden_size,
            )?;
        }
        let dspark = if let Some(gd) = eff_dspark {
            crate::mtp::MtpCuda::load_dspark_gguf(
                g,
                gd,
                &ctx,
                &stream,
                &kernels,
                &cfg,
                &weights.unembed_w,
                max_rows,
                opts.fp8_mtp,
            )?
        } else {
            None
        };
        let mtp = dspark.map(InklingDraft::dspark);
        let has_mtp = mtp.is_some();
        let mut runner = Self::finish_open(
            dev,
            sm,
            ctx,
            stream,
            prefetch_stream,
            ev_fork,
            ev_join,
            kernels,
            cfg,
            weights,
            mtp,
            ctx_len,
            chunk,
            max_rows,
            opts,
            n_slots,
            has_mtp,
            None,
            true,
            None,
            None,
            InkPrefixOverrides::default(),
        )?;
        runner.init_kv_snapshot(&g.path);
        Ok(runner)
    }

    /// Build per-rank CUDA contexts, streams, events and kernel handles for an Inkling TP group.
    fn open_tp_rank_parts(devices: &[Device]) -> Result<Vec<InklingRankParts>> {
        let mut parts = Vec::with_capacity(devices.len());
        for d in devices {
            let sm = Sm::from_cc(d.compute_capability()?);
            let ctx = Context::primary(d)?;
            let stream = Stream::new(&ctx, -1)?;
            let pf = Stream::new(&ctx, 0)?;
            let ef = Event::new_disable_timing(&ctx)?;
            let ej = Event::new_disable_timing(&ctx)?;
            let kernels = Kernels::load_auto(&ctx, sm)?;
            parts.push(InklingRankParts { dev: *d, sm, ctx, stream, pf, ef, ej, kernels });
        }
        Ok(parts)
    }

    fn open_tp_comm(
        parts: &[InklingRankParts],
        tp_size: usize,
        max_rows: usize,
        hidden: usize,
        syncs_per_step: i32,
    ) -> Result<crate::tp::InklingTpComm> {
        let syncs = syncs_per_step.max(crate::tp::TP2_DEFAULT_SYNCS_PER_STEP);
        match tp_size {
            2 => Ok(crate::tp::InklingTpComm::Tp2(std::sync::Arc::new(crate::tp::Tp2Comm::open_auto(
                &parts[0].ctx,
                &parts[1].ctx,
                &parts[0].kernels,
                &parts[1].kernels,
                max_rows,
                hidden,
                syncs,
            )?))),
            4 => Ok(crate::tp::InklingTpComm::Tp4(std::sync::Arc::new(crate::tp::Tp4Comm::open_auto(
                [&parts[0].ctx, &parts[1].ctx, &parts[2].ctx, &parts[3].ctx],
                max_rows,
                hidden,
                syncs,
            )?))),
            n => bail!("Inkling TP requires 2 or 4 devices (got {n})"),
        }
    }

    fn warmup_tp_ranks(runners: &mut [Self]) -> Result<()> {
        let Some(first) = runners.first() else { return Ok(()) };
        if first.cfg.text.vocab_size <= 10_000 || env_flag("INK_NO_WARMUP") {
            return Ok(());
        }
        let (r0, rest) = runners.split_first_mut().unwrap();
        std::thread::scope(|scope| -> Result<()> {
            let handles: Vec<_> = rest
                .iter_mut()
                .map(|r| scope.spawn(move || r.warmup_and_capture_graphs()))
                .collect();
            let r0_res = r0.warmup_and_capture_graphs();
            let mut join_err: Option<anyhow::Error> = None;
            for h in handles {
                match h.join() {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => {
                        if join_err.is_none() {
                            join_err = Some(e);
                        }
                    }
                    Err(_) => {
                        if join_err.is_none() {
                            join_err = Some(anyhow::anyhow!("Inkling TP warmup thread panicked"));
                        }
                    }
                }
            }
            r0_res?;
            if let Some(e) = join_err {
                return Err(e);
            }
            Ok(())
        })?;
        let measured = runners[0].slot.measured_round_ms;
        for r in runners.iter_mut().skip(1) {
            r.slot.measured_round_ms = measured;
        }
        Ok(())
    }

    fn finish_tp_ranks(
        parts: Vec<InklingRankParts>,
        endpoints: &[crate::tp::TpRankEndpoints],
        full_cfg: &Inkling2Config,
        weights: Vec<InklingWeights>,
        mtps: Vec<Option<crate::mtp::MtpCuda>>,
        ctx_len: usize,
        chunk: usize,
        max_rows: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<Vec<Self>> {
        let has_mtp = mtps.iter().all(|m| m.is_some());
        let shared_free_bytes = parts
            .iter()
            .filter_map(|p| p.ctx.mem_info().ok().map(|(f, _)| f))
            .min();
        let unique_pinned_embed_bytes = if weights[0].embed_w.is_host_mapped() {
            weights[0].embed_w.len()
        } else {
            0
        };
        let tp_size = parts.len();
        let per_rank_host_budget =
            crate::runtime::host_prefix_cache_budget_bytes_net(tp_size, unique_pinned_embed_bytes);
        let mut weights_iter = weights.into_iter();
        let mut mtp_iter = mtps.into_iter();
        let mut runners = Vec::with_capacity(tp_size);
        for (r, p) in parts.into_iter().enumerate() {
            let local_cfg = full_cfg.sharded_rank(tp_size, r)?;
            runners.push(Self::finish_open(
                p.dev,
                p.sm,
                p.ctx,
                p.stream,
                p.pf,
                p.ef,
                p.ej,
                p.kernels,
                local_cfg,
                weights_iter.next().unwrap(),
                mtp_iter.next().unwrap().map(InklingDraft::dspark),
                ctx_len,
                chunk,
                max_rows,
                opts,
                n_slots,
                has_mtp,
                Some(endpoints[r].clone()),
                false,
                shared_free_bytes,
                Some(per_rank_host_budget),
                InkPrefixOverrides::default(),
            )?);
        }
        Self::warmup_tp_ranks(&mut runners)?;
        Ok(runners)
    }

    /// Open a multi-GPU PCIe `TP=2` or `TP=4` set of `InklingCuda` runners from an HF safetensors
    /// checkpoint directory (`devices.len()` selects the TP degree).
    pub fn open_hf_tpn(
        ckpt_dir: &Path,
        devices: &[Device],
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<(Vec<Self>, crate::tp::InklingTpComm)> {
        let tp_size = devices.len();
        anyhow::ensure!(matches!(tp_size, 2 | 4), "Inkling TP requires 2 or 4 devices (got {tp_size})");
        let n_slots = n_slots.clamp(1, MAX_BATCH_SLOTS);
        if ctx_len < 16 {
            bail!("ctx must be >= 16, got {ctx_len}");
        }
        let chunk = chunk.clamp(16, 4096);
        let full_cfg = Inkling2Config::load(ckpt_dir)?;
        let quant = Inkling2QuantConfig::load_optional(ckpt_dir, full_cfg.text.num_hidden_layers)?;
        let st = Safetensors::open_dir(ckpt_dir)?;
        let max_rows = chunk
            .max(full_cfg.mtp.as_ref().map_or(8, |m| m.block_size))
            .max(if n_slots > 1 { MAX_BATCH_SLOTS } else { MAX_SPEC_WIDTH });
        let parts = Self::open_tp_rank_parts(devices)?;
        let syncs_per_step = (2 * full_cfg.text.num_visits() + 16) as i32;
        let comm = Self::open_tp_comm(&parts, tp_size, max_rows, full_cfg.text.hidden_size, syncs_per_step)?;
        let endpoints = comm.endpoints();

        let w0 = InklingWeights::load_sharded(
            &parts[0].ctx,
            &parts[0].stream,
            &parts[0].kernels,
            &st,
            &full_cfg,
            quant.as_ref(),
            opts.fp8_dense_in,
            opts.mxfp8_wo,
            None,
            0,
            tp_size,
        )?;
        let mut rest = Vec::with_capacity(tp_size - 1);
        for r in 1..tp_size {
            rest.push(InklingWeights::load_sharded(
                &parts[r].ctx,
                &parts[r].stream,
                &parts[r].kernels,
                &st,
                &full_cfg,
                quant.as_ref(),
                opts.fp8_dense_in,
                opts.mxfp8_wo,
                Some(&w0.embed_w),
                r,
                tp_size,
            )?);
        }
        let mut weights = Vec::with_capacity(tp_size);
        weights.push(w0);
        weights.extend(rest);

        let mut mtps: Vec<Option<crate::mtp::MtpCuda>> = Vec::with_capacity(tp_size);
        for r in 0..tp_size {
            let (ctx, stream, kernels) = (&parts[r].ctx, &parts[r].stream, &parts[r].kernels);
            let loaded = if opts.fp8_unembed {
                let old = std::mem::replace(
                    &mut weights[r].unembed_w,
                    LinearWeight::Bf16(DeviceBuffer::alloc(ctx, 16)?),
                );
                let LinearWeight::Bf16(unembed_bf16) = old else { unreachable!() };
                let unembed_fp8 = LinearWeight::quantize_ref_bf16(
                    ctx,
                    stream,
                    kernels,
                    &unembed_bf16,
                    full_cfg.text.vocab_size,
                    full_cfg.text.hidden_size,
                )?;
                let loaded = if opts.load_mtp {
                    crate::mtp::MtpCuda::load_optional(
                        ckpt_dir,
                        ctx,
                        stream,
                        kernels,
                        &full_cfg,
                        &unembed_bf16,
                        &unembed_fp8,
                        max_rows,
                        opts.fp8_mtp,
                    )?
                } else {
                    None
                };
                drop(unembed_bf16);
                weights[r].unembed_w = unembed_fp8;
                loaded
            } else if opts.load_mtp {
                let LinearWeight::Bf16(ref unembed_bf16) = weights[r].unembed_w else { unreachable!() };
                crate::mtp::MtpCuda::load_optional(
                    ckpt_dir,
                    ctx,
                    stream,
                    kernels,
                    &full_cfg,
                    unembed_bf16,
                    &weights[r].unembed_w,
                    max_rows,
                    opts.fp8_mtp,
                )?
            } else {
                None
            };
            mtps.push(loaded);
        }
        let runners = Self::finish_tp_ranks(
            parts,
            &endpoints,
            &full_cfg,
            weights,
            mtps,
            ctx_len,
            chunk,
            max_rows,
            opts,
            n_slots,
        )?;
        Ok((runners, comm))
    }

    /// Open a 2-GPU PCIe `TP=2` pair of `InklingCuda` runners from an HF safetensors checkpoint directory.
    pub fn open_hf_tp2(
        ckpt_dir: &Path,
        devices: [Device; 2],
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<(Self, Self, std::sync::Arc<crate::tp::Tp2Comm>)> {
        let (mut runners, comm) = Self::open_hf_tpn(ckpt_dir, &devices, ctx_len, chunk, opts, n_slots)?;
        let crate::tp::InklingTpComm::Tp2(comm) = comm else {
            bail!("internal error: expected TP=2 comm");
        };
        let r1 = runners.pop().unwrap();
        let r0 = runners.pop().unwrap();
        Ok((r0, r1, comm))
    }

    /// Open a multi-GPU PCIe `TP=2` or `TP=4` set of `InklingCuda` runners from an `inkling2_loop`
    /// GGUF + `.qsc` sidecar (`devices.len()` selects the TP degree).
    pub fn open_gguf_tpn(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        dspark_g: Option<&gguf::Gguf>,
        devices: &[Device],
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<(Vec<Self>, crate::tp::InklingTpComm)> {
        let tp_size = devices.len();
        anyhow::ensure!(matches!(tp_size, 2 | 4), "Inkling TP requires 2 or 4 devices (got {tp_size})");
        let n_slots = n_slots.clamp(1, MAX_BATCH_SLOTS);
        if ctx_len < 16 {
            bail!("ctx must be >= 16, got {ctx_len}");
        }
        let chunk = chunk.clamp(16, 4096);
        let eff_dspark = if opts.load_mtp { dspark_g } else { None };
        let full_cfg = Inkling2Config::from_gguf(g, eff_dspark)?;
        let max_rows = chunk
            .max(full_cfg.mtp.as_ref().map_or(8, |m| m.block_size))
            .max(if n_slots > 1 { MAX_BATCH_SLOTS } else { MAX_SPEC_WIDTH });
        let parts = Self::open_tp_rank_parts(devices)?;
        let syncs_per_step = (2 * full_cfg.text.num_visits() + 16) as i32;
        let comm = Self::open_tp_comm(&parts, tp_size, max_rows, full_cfg.text.hidden_size, syncs_per_step)?;
        let endpoints = comm.endpoints();

        let w0 = InklingWeights::load_gguf_qsc(
            &parts[0].ctx,
            &parts[0].stream,
            &parts[0].kernels,
            g,
            sc,
            &full_cfg,
            opts.fp8_dense_in,
            opts.mxfp8_wo,
            None,
            0,
            tp_size,
        )?;
        let mut rest = Vec::with_capacity(tp_size - 1);
        for r in 1..tp_size {
            rest.push(InklingWeights::load_gguf_qsc(
                &parts[r].ctx,
                &parts[r].stream,
                &parts[r].kernels,
                g,
                sc,
                &full_cfg,
                opts.fp8_dense_in,
                opts.mxfp8_wo,
                Some(&w0.embed_w),
                r,
                tp_size,
            )?);
        }
        let mut weights = Vec::with_capacity(tp_size);
        weights.push(w0);
        weights.extend(rest);

        if opts.fp8_unembed {
            for r in 0..tp_size {
                let (ctx, stream, kernels) = (&parts[r].ctx, &parts[r].stream, &parts[r].kernels);
                let old = std::mem::replace(
                    &mut weights[r].unembed_w,
                    LinearWeight::Bf16(DeviceBuffer::alloc(ctx, 16)?),
                );
                let LinearWeight::Bf16(unembed_bf16) = old else { unreachable!() };
                weights[r].unembed_w = LinearWeight::quantize_from_bf16(
                    ctx,
                    stream,
                    kernels,
                    unembed_bf16,
                    full_cfg.text.vocab_size,
                    full_cfg.text.hidden_size,
                )?;
            }
        }
        let mut mtps: Vec<Option<crate::mtp::MtpCuda>> = Vec::with_capacity(tp_size);
        for r in 0..tp_size {
            let loaded = if let Some(gd) = eff_dspark {
                crate::mtp::MtpCuda::load_dspark_gguf(
                    g,
                    gd,
                    &parts[r].ctx,
                    &parts[r].stream,
                    &parts[r].kernels,
                    &full_cfg,
                    &weights[r].unembed_w,
                    max_rows,
                    opts.fp8_mtp,
                )?
            } else {
                None
            };
            mtps.push(loaded);
        }
        let runners = Self::finish_tp_ranks(
            parts,
            &endpoints,
            &full_cfg,
            weights,
            mtps,
            ctx_len,
            chunk,
            max_rows,
            opts,
            n_slots,
        )?;
        Ok((runners, comm))
    }

    /// Open a 2-GPU PCIe `TP=2` pair of `InklingCuda` runners from an `inkling2_loop` GGUF + `.qsc` sidecar.
    pub fn open_gguf_tp2(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        dspark_g: Option<&gguf::Gguf>,
        devices: [Device; 2],
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
        n_slots: usize,
    ) -> Result<(Self, Self, std::sync::Arc<crate::tp::Tp2Comm>)> {
        let (mut runners, comm) = Self::open_gguf_tpn(g, sc, dspark_g, &devices, ctx_len, chunk, opts, n_slots)?;
        let crate::tp::InklingTpComm::Tp2(comm) = comm else {
            bail!("internal error: expected TP=2 comm");
        };
        let r1 = runners.pop().unwrap();
        let r0 = runners.pop().unwrap();
        Ok((r0, r1, comm))
    }

    pub(crate) fn plan_cluster_tp2_params_hf(
        ckpt_dir: &Path,
        ctx_len: usize,
        chunk: usize,
    ) -> Result<InklingClusterPlan> {
        if ctx_len < 16 {
            bail!("ctx must be >= 16, got {ctx_len}");
        }
        let eff_chunk = chunk.clamp(16, 4096);
        let full_cfg = Inkling2Config::load(ckpt_dir)?;
        let _ = full_cfg.sharded_rank(2, 0)?;
        let max_rows = eff_chunk
            .max(full_cfg.mtp.as_ref().map_or(8, |m| m.block_size))
            .max(MAX_SPEC_WIDTH);
        let syncs_per_step = (2 * full_cfg.text.num_visits() + 16) as i32;
        let slot_stride_elems =
            (max_rows.max(16) * full_cfg.text.hidden_size.max(256)).next_multiple_of(128);
        let per_rank_host_budget = crate::runtime::host_prefix_cache_budget_bytes_net(1, 0);
        let pf_enabled = !env_flag("INK_NO_PREFIX_CACHE");
        let explicit_slots = std::env::var("LUNATIC_HOST_PREFIX_SLOTS")
            .ok()
            .map(|v| v.trim().parse::<usize>().unwrap_or(1));
        Ok(InklingClusterPlan {
            eff_chunk,
            max_rows,
            slot_stride_elems,
            syncs_per_step,
            per_rank_host_budget,
            pf_enabled,
            explicit_slots,
        })
    }

    pub(crate) fn plan_cluster_tp2_params_gguf(
        g: &gguf::Gguf,
        dspark_g: Option<&gguf::Gguf>,
        ctx_len: usize,
        chunk: usize,
        opts: CudaOpts,
    ) -> Result<InklingClusterPlan> {
        if ctx_len < 16 {
            bail!("ctx must be >= 16, got {ctx_len}");
        }
        let eff_chunk = chunk.clamp(16, 4096);
        let eff_dspark = if opts.load_mtp { dspark_g } else { None };
        let full_cfg = Inkling2Config::from_gguf(g, eff_dspark)?;
        let _ = full_cfg.sharded_rank(2, 0)?;
        let max_rows = eff_chunk
            .max(full_cfg.mtp.as_ref().map_or(8, |m| m.block_size))
            .max(MAX_SPEC_WIDTH);
        let syncs_per_step = (2 * full_cfg.text.num_visits() + 16) as i32;
        let slot_stride_elems =
            (max_rows.max(16) * full_cfg.text.hidden_size.max(256)).next_multiple_of(128);
        let per_rank_host_budget = crate::runtime::host_prefix_cache_budget_bytes_net(1, 0);
        let pf_enabled = !env_flag("INK_NO_PREFIX_CACHE");
        let explicit_slots = std::env::var("LUNATIC_HOST_PREFIX_SLOTS")
            .ok()
            .map(|v| v.trim().parse::<usize>().unwrap_or(1));
        Ok(InklingClusterPlan {
            eff_chunk,
            max_rows,
            slot_stride_elems,
            syncs_per_step,
            per_rank_host_budget,
            pf_enabled,
            explicit_slots,
        })
    }

    /// Open a single `TP=2` rank (`rank = 0` or `1`) from an Inkling HF safetensors directory
    /// bound to a caller-supplied `TpRankEndpoints` (used by 2-node RDMA cluster `TP=2`).
    /// Does not run `warmup_and_capture_graphs` so Rank 0 and Rank 1 can warm up concurrently.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_single_tp_rank_hf(
        ckpt_dir: &Path,
        dev: Device,
        ctx_len: usize,
        eff_chunk: usize,
        max_rows: usize,
        opts: CudaOpts,
        per_rank_host_budget: usize,
        prefix_overrides: InkPrefixOverrides,
        tp_ep: crate::tp::TpRankEndpoints,
    ) -> Result<Self> {
        let rank = tp_ep.rank;
        anyhow::ensure!(rank < 2 && tp_ep.n_ranks == 2, "Inkling single TP rank requires rank 0/1 of 2");
        let full_cfg = Inkling2Config::load(ckpt_dir)?;
        let quant = Inkling2QuantConfig::load_optional(ckpt_dir, full_cfg.text.num_hidden_layers)?;
        let st = Safetensors::open_dir(ckpt_dir)?;
        let mut parts = Self::open_tp_rank_parts(&[dev])?;
        let p = parts.remove(0);

        let mut weights = InklingWeights::load_sharded(
            &p.ctx,
            &p.stream,
            &p.kernels,
            &st,
            &full_cfg,
            quant.as_ref(),
            opts.fp8_dense_in,
            opts.mxfp8_wo,
            None,
            rank,
            2,
        )?;
        let loaded_mtp = if opts.fp8_unembed {
            let old = std::mem::replace(
                &mut weights.unembed_w,
                LinearWeight::Bf16(DeviceBuffer::alloc(&p.ctx, 16)?),
            );
            let LinearWeight::Bf16(unembed_bf16) = old else { unreachable!() };
            let unembed_fp8 = LinearWeight::quantize_ref_bf16(
                &p.ctx,
                &p.stream,
                &p.kernels,
                &unembed_bf16,
                full_cfg.text.vocab_size,
                full_cfg.text.hidden_size,
            )?;
            let loaded = if opts.load_mtp {
                crate::mtp::MtpCuda::load_optional(
                    ckpt_dir,
                    &p.ctx,
                    &p.stream,
                    &p.kernels,
                    &full_cfg,
                    &unembed_bf16,
                    &unembed_fp8,
                    max_rows,
                    opts.fp8_mtp,
                )?
            } else {
                None
            };
            drop(unembed_bf16);
            weights.unembed_w = unembed_fp8;
            loaded
        } else if opts.load_mtp {
            let LinearWeight::Bf16(ref unembed_bf16) = weights.unembed_w else { unreachable!() };
            crate::mtp::MtpCuda::load_optional(
                ckpt_dir,
                &p.ctx,
                &p.stream,
                &p.kernels,
                &full_cfg,
                unembed_bf16,
                &weights.unembed_w,
                max_rows,
                opts.fp8_mtp,
            )?
        } else {
            None
        };
        let has_mtp = loaded_mtp.is_some();
        let local_cfg = full_cfg.sharded_rank(2, rank)?;
        Self::finish_open(
            p.dev,
            p.sm,
            p.ctx,
            p.stream,
            p.pf,
            p.ef,
            p.ej,
            p.kernels,
            local_cfg,
            weights,
            loaded_mtp.map(InklingDraft::dspark),
            ctx_len,
            eff_chunk,
            max_rows,
            opts,
            1,
            has_mtp,
            Some(tp_ep),
            false,
            None,
            Some(per_rank_host_budget),
            prefix_overrides,
        )
    }

    /// Open a single `TP=2` rank (`rank = 0` or `1`) from an `inkling2_loop` GGUF + `.qsc` sidecar
    /// bound to a caller-supplied `TpRankEndpoints` (used by 2-node RDMA cluster `TP=2`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_single_tp_rank_gguf(
        g: &gguf::Gguf,
        sc: &sidecar::Sidecar,
        dspark_g: Option<&gguf::Gguf>,
        dev: Device,
        ctx_len: usize,
        eff_chunk: usize,
        max_rows: usize,
        opts: CudaOpts,
        per_rank_host_budget: usize,
        prefix_overrides: InkPrefixOverrides,
        tp_ep: crate::tp::TpRankEndpoints,
    ) -> Result<Self> {
        let rank = tp_ep.rank;
        anyhow::ensure!(rank < 2 && tp_ep.n_ranks == 2, "Inkling single TP rank requires rank 0/1 of 2");
        let eff_dspark = if opts.load_mtp { dspark_g } else { None };
        let full_cfg = Inkling2Config::from_gguf(g, eff_dspark)?;
        let mut parts = Self::open_tp_rank_parts(&[dev])?;
        let p = parts.remove(0);

        let mut weights = InklingWeights::load_gguf_qsc(
            &p.ctx,
            &p.stream,
            &p.kernels,
            g,
            sc,
            &full_cfg,
            opts.fp8_dense_in,
            opts.mxfp8_wo,
            None,
            rank,
            2,
        )?;
        if opts.fp8_unembed {
            let old = std::mem::replace(
                &mut weights.unembed_w,
                LinearWeight::Bf16(DeviceBuffer::alloc(&p.ctx, 16)?),
            );
            let LinearWeight::Bf16(unembed_bf16) = old else { unreachable!() };
            weights.unembed_w = LinearWeight::quantize_from_bf16(
                &p.ctx,
                &p.stream,
                &p.kernels,
                unembed_bf16,
                full_cfg.text.vocab_size,
                full_cfg.text.hidden_size,
            )?;
        }
        let loaded_mtp = if let Some(gd) = eff_dspark {
            crate::mtp::MtpCuda::load_dspark_gguf(
                g,
                gd,
                &p.ctx,
                &p.stream,
                &p.kernels,
                &full_cfg,
                &weights.unembed_w,
                max_rows,
                opts.fp8_mtp,
            )?
        } else {
            None
        };
        let has_mtp = loaded_mtp.is_some();
        let local_cfg = full_cfg.sharded_rank(2, rank)?;
        Self::finish_open(
            p.dev,
            p.sm,
            p.ctx,
            p.stream,
            p.pf,
            p.ef,
            p.ej,
            p.kernels,
            local_cfg,
            weights,
            loaded_mtp.map(InklingDraft::dspark),
            ctx_len,
            eff_chunk,
            max_rows,
            opts,
            1,
            has_mtp,
            Some(tp_ep),
            false,
            None,
            Some(per_rank_host_budget),
            prefix_overrides,
        )
    }

    pub(crate) fn measured_round_ms(&self) -> [f32; MAX_SPEC_WIDTH] {
        self.slot.measured_round_ms
    }

    pub(crate) fn set_measured_round_ms(&mut self, v: [f32; MAX_SPEC_WIDTH]) {
        self.slot.measured_round_ms = v;
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_open(
        dev: Device,
        sm: Sm,
        ctx: Context,
        stream: Stream,
        prefetch_stream: Stream,
        ev_fork: Event,
        ev_join: Event,
        kernels: Kernels,
        cfg: Inkling2Config,
        weights: InklingWeights,
        mtp: Option<InklingDraft>,
        ctx_len: usize,
        chunk: usize,
        max_rows: usize,
        opts: CudaOpts,
        n_slots: usize,
        has_mtp: bool,
        tp_ep: Option<crate::tp::TpRankEndpoints>,
        run_warmup: bool,
        shared_free_bytes: Option<usize>,
        per_rank_host_budget: Option<usize>,
        prefix_overrides: InkPrefixOverrides,
    ) -> Result<Self> {
        let multi_slot = n_slots > 1;
        let scratch = Scratch::allocate(&ctx, &cfg, max_rows, has_mtp, multi_slot)?;
        let df2 = matches!(mtp, Some(InklingDraft::DFlash2 { .. }));
        let slot = SingleSlot::allocate(&ctx, &cfg, ctx_len, max_rows, has_mtp && !df2, opts.kv_fp8)?;
        if has_mtp {
            let mut sconv_pairs = Vec::with_capacity(cfg.text.num_visits() * 4 * 2);
            for visit in 0..cfg.text.num_visits() {
                let vs = &slot.visits[visit];
                let vcp = scratch.verify_conv_ptrs[visit];
                for (vx_ptr, cache_ptr) in [
                    (vcp[0], vs.k_conv_ptr),
                    (vcp[1], vs.v_conv_ptr),
                    (vcp[2], vs.attn_conv_ptr),
                    (vcp[3], vs.mlp_conv_ptr),
                ] {
                    sconv_pairs.push(vx_ptr);
                    sconv_pairs.push(cache_ptr);
                }
            }
            slot.d_sconv_ptrs.write(0, bytemuck::cast_slice(&sconv_pairs))?;
        }
        let mslot = if multi_slot {
            Some(MultiSlotPool::allocate(&ctx, &cfg, ctx_len, scratch.max_rows, n_slots, opts.kv_fp8, shared_free_bytes)?)
        } else {
            None
        };
        stream.synchronize()?;

        let force_fp8_prefill_attn = env_flag("INK_FORCE_FP8_FA");
        let use_pdl = sm.has_pdl() && !env_flag("INK_NO_PDL");
        let use_cluster_ctrl = sm.has_clusters() && env_flag("INK_CLUSTER_CTRL");
        let sm80_plus = sm.has_cp_async();
        let use_persist_moe = sm80_plus && env_flag("INK_PERSIST_MOE");
        let l2_bytes = dev.l2_cache_bytes().unwrap_or(0);
        let use_l2_prefetch = should_enable_l2_prefetch(
            sm,
            kernels.sm_count,
            l2_bytes,
            env_flag("INK_L2_PREFETCH"),
            env_flag("INK_NO_L2_PREFETCH"),
        );
        let nvfp4_persist_ctas = if use_persist_moe && kernels.has("ink2_nvfp4_mlp_persistent") {
            kernels.persistent_cta_grid("ink2_nvfp4_mlp_persistent", 128, 3)?
        } else {
            1
        };
        let mxfp8_persist_ctas = if use_persist_moe && kernels.has("ink2_mxfp8_mlp_persistent") {
            kernels.persistent_cta_grid("ink2_mxfp8_mlp_persistent", 128, 3)?
        } else {
            1
        };
        let pf_enabled = prefix_overrides
            .pf_enabled
            .unwrap_or_else(|| !env_flag("INK_NO_PREFIX_CACHE"));
        let kv_dim = cfg.text.num_key_value_heads * cfg.text.head_dim;
        let m_kv_dim = cfg
            .mtp
            .as_ref()
            .map_or(0, |m| m.num_key_value_heads * m.head_dim);
        let mut target_global_kvs = Vec::new();
        for v in &slot.visits {
            if v.cache_mode != 1 && v.k_ptr != 0 {
                let row_b = if v.cache_mode == 2 { kv_dim } else { kv_dim * 2 };
                target_global_kvs.push((v.k_ptr, v.v_ptr, row_b));
            }
        }
        let mut mtp_global_kvs = Vec::new();
        for ml in &slot.mtp_layers {
            if ml.cache_mode != 1 && ml.k_ptr != 0 {
                let row_b = if ml.cache_mode == 2 { m_kv_dim } else { m_kv_dim * 2 };
                mtp_global_kvs.push((ml.k_ptr, ml.v_ptr, row_b));
            }
        }
        let trunk_page_bytes = align256(
            target_global_kvs
                .iter()
                .map(|&(_, _, rb)| 2 * INK_HOST_KV_PAGE_TOKS * rb)
                .sum::<usize>(),
        );
        let mtp_page_bytes = align256(
            mtp_global_kvs
                .iter()
                .map(|&(_, _, rb)| 2 * INK_HOST_KV_PAGE_TOKS * rb)
                .sum::<usize>(),
        );
        let mtp_page_off = trunk_page_bytes;
        let page_bytes = (trunk_page_bytes + mtp_page_bytes).max(256);

        let tp_div = tp_ep.as_ref().map_or(1, |e| e.n_ranks);
        let host_budget = if !pf_enabled {
            0
        } else if let Some(b) = per_rank_host_budget {
            b
        } else {
            // A host-mapped embedding table is pinned outside the Tier-2 allowance but inside the
            // same cgroup charge, so subtract unique pinned bytes before dividing by `tp_div`.
            let pinned_embed_bytes = if weights.embed_w.is_host_mapped() {
                weights.embed_w.len()
            } else {
                0
            };
            crate::runtime::host_prefix_cache_budget_bytes_net(tp_div, pinned_embed_bytes)
        };
        let anchor_bytes: usize = compact_anchor_bytes(&slot, &cfg, mtp.as_ref());
        let explicit_slots = match prefix_overrides.explicit_slots {
            Some(v) => v,
            None => std::env::var("LUNATIC_HOST_PREFIX_SLOTS")
                .ok()
                .map(|v| v.trim().parse::<usize>().unwrap_or(1)),
        };
        let (n_anchors, n_conv_banks, has_base_bank, host_bank_max_tokens) =
            compute_ink_prefix_cache_layout(
                pf_enabled,
                explicit_slots,
                host_budget,
                anchor_bytes,
                page_bytes,
                ctx_len,
            );
        let cache_cfg = if n_conv_banks > 0 {
            prefix_cache::CacheConfig::banked(n_conv_banks, has_base_bank, n_anchors)
        } else {
            prefix_cache::CacheConfig::unbanked(n_anchors)
        };
        let n_total_banks = n_conv_banks + usize::from(has_base_bank);
        let mut host_kv_banks = Vec::with_capacity(n_total_banks);
        for _ in 0..n_total_banks {
            host_kv_banks.push(InkHostKvBank { pages: Vec::new() });
        }
        let mut anchor_slots: Vec<Option<crate::runtime::HostMappedBuffer>> =
            (0..n_anchors).map(|_| None).collect();
        if pf_enabled && n_anchors > 0 && ctx_len >= chunk * 2 {
            anchor_slots[0] =
                crate::runtime::HostMappedBuffer::alloc_zeroed(&ctx, anchor_bytes).ok();
        }
        if pf_enabled && tp_ep.as_ref().map_or(true, |e| e.rank == 0) {
            eprintln!(
                "InklingCuda prefix cache: {n_anchors} host anchors ({:.1} MiB/anchor), {n_conv_banks} conv + {} base host KV banks (cap {} tok/bank, {:.1} MiB/4K page)",
                anchor_bytes as f64 / (1u64 << 20) as f64,
                usize::from(has_base_bank),
                host_bank_max_tokens,
                page_bytes as f64 / (1u64 << 20) as f64,
            );
        }
        let prefix_cache = PrefixCache {
            enabled: pf_enabled && n_anchors > 0,
            index: prefix_cache::PrefixCacheIndex::new(cache_cfg),
            anchor_slots,
            anchor_bytes,
            host_kv_banks,
            target_global_kvs,
            mtp_global_kvs,
            mtp_page_off,
            page_bytes,
            host_bank_max_tokens,
            hints: prefix_cache::PromptHints::default(),
            last_hit: 0,
            last_report: prefix_cache::PrefixReport::default(),
        };
        let mut runner = Self {
            match_decode_gqa: !env_flag("INK_FAST_VERIFY_GQA") && n_slots == 1,
            ctx,
            dev,
            sm,
            stream,
            prefetch_stream,
            ev_fork,
            ev_join,
            kernels,
            cfg,
            weights,
            mtp,
            slot,
            mslot,
            scratch,
            prefix_cache,
            chunk,
            opts,
            force_fp8_prefill_attn,
            use_pdl,
            use_cluster_ctrl,
            use_persist_moe,
            use_l2_prefetch,
            nvfp4_persist_ctas,
            mxfp8_persist_ctas,
            tp_ep,
            model_path: std::path::PathBuf::new(),
            kv_snapshot: None,
        };
        if run_warmup && runner.cfg.text.vocab_size > 10_000 && !env_flag("INK_NO_WARMUP") {
            runner.warmup_and_capture_graphs()?;
            runner.clear_prefix_cache();
        }
        Ok(runner)
    }

    pub(crate) fn warmup_and_capture_graphs(&mut self) -> Result<()> {
        self.ctx.bind()?;
        // 1. Pre-warm & capture `graph_decode_m1`
        let _ = self.step_m1(1, 0)?;
        let _ = self.step_m1(1, 1)?;
        self.reset()?;

        // 2. Pre-warm, capture & time `graph_propose` + `graph_round_w` (`w = 1..=8, 12, 16, 24, 32`)!
        let bs = self.cfg.mtp.as_ref().map_or(8, |m| m.block_size);
        if self.mtp.is_some() && self.opts.adaptive_spec && bs == 8 && self.slot.ctx_cap >= 64 {
            let max_id = (self.cfg.text.unpadded_vocab_size.saturating_sub(1)).max(1) as i32;
            let warm_seed: [u32; 8] = [
                17i32.min(max_id) as u32,
                503i32.min(max_id) as u32,
                2089i32.min(max_id) as u32,
                8191i32.min(max_id) as u32,
                19937i32.min(max_id) as u32,
                45123i32.min(max_id) as u32,
                98317i32.min(max_id) as u32,
                165001i32.min(max_id) as u32,
            ];
            // Populate positions 0..8 in trunk and MTP KV caches so warmup never reads uninitialized VRAM.
            let _ = self.prefill(&warm_seed, true)?;
            let hdr = [
                8i32,
                8i32,
                warm_seed[0] as i32,
                warm_seed[1] as i32,
                warm_seed[2] as i32,
                warm_seed[3] as i32,
                warm_seed[4] as i32,
                warm_seed[5] as i32,
                warm_seed[6] as i32,
                warm_seed[7] as i32,
                warm_seed[0] as i32,
                warm_seed[1] as i32,
                warm_seed[2] as i32,
                warm_seed[3] as i32,
                warm_seed[4] as i32,
                warm_seed[5] as i32,
                warm_seed[6] as i32,
                warm_seed[7] as i32,
            ];
            self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&hdr[..10]), &self.stream)?;
            self.propose_only_device_body()?;
            self.slot.propose_warmed = true;
            self.slot.graph_propose = try_capture_graph(&self.stream, || self.propose_only_device_body())?;
            self.stream.synchronize()?;

            let mut real_hdr = hdr;
            let mut prop_bytes = [0u8; 32];
            if self.slot.d_round_io.read(8, &mut prop_bytes).is_ok() {
                for (i, c) in prop_bytes.chunks_exact(4).enumerate() {
                    let t = i32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    if t >= 0 && t <= max_id {
                        real_hdr[2 + i] = t;
                    }
                }
            }
            // Mirror realistic repeated-context suffix correlation across slots `8..24` so `w = 10..24`
            // graph timing measures correlated MoE expert activation rather than uniform random routing!
            for k in 8..MAX_SPEC_WIDTH {
                real_hdr[2 + k] = real_hdr[2 + (k % 8)];
            }

            let warm_widths: &[usize] = if env_flag("INK_NO_W16") {
                &[1, 2, 3, 4, 5, 6, 7, 8]
            } else {
                &[1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16]
            };
            for &w in warm_widths {
                let idx = w - 1;
                self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&real_hdr), &self.stream)?;
                self.pipelined_spec_round_body(w, bs, false)?;
                self.slot.round_w_warmed[idx] = true;
                self.slot.graph_round_w[idx] =
                    try_capture_graph(&self.stream, || self.pipelined_spec_round_body(w, bs, false))?;
                self.stream.synchronize()?;
                if let Some(exec) = self.slot.graph_round_w[idx].as_ref() {
                    let t0 = std::time::Instant::now();
                    self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&real_hdr), &self.stream)?;
                    exec.launch(&self.stream)?;
                    self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&real_hdr), &self.stream)?;
                    exec.launch(&self.stream)?;
                    self.stream.synchronize()?;
                    self.slot.measured_round_ms[idx] = (t0.elapsed().as_secs_f32() * 500.0).max(0.5);
                }
            }
            if !env_flag("INK_NO_W16") {
                let anchors = [(8usize, 10usize), (10, 12), (12, 16)];
                for &(lo, hi) in &anchors {
                    let clo = self.slot.measured_round_ms[lo - 1];
                    let chi = self.slot.measured_round_ms[hi - 1];
                    for w in (lo + 1)..hi {
                        let f = (w - lo) as f32 / (hi - lo) as f32;
                        self.slot.measured_round_ms[w - 1] = clo + f * (chi - clo);
                    }
                }
            }
            self.reset()?;
        }

        // 3. Pre-warm & capture multi-slot continuous batching graphs (`[2, 4, 8, 16, 32, 64] <= n_slots`)!
        if let Some(n_slots) = self.mslot.as_ref().map(|m| m.n_slots) {
            for (b_idx, &bucket) in MSLOT_BUCKETS.iter().enumerate() {
                if bucket > n_slots && b_idx > 0 && MSLOT_BUCKETS[b_idx - 1] >= n_slots {
                    break;
                }
                let dummy = self.mslot.as_ref().unwrap().total_slots as i32 - 1;
                let mut hdr_u8 = [0u8; 2304];
                let h_toks = [1i32; MAX_BATCH_SLOTS];
                let h_slots = [dummy; MAX_BATCH_SLOTS];
                let h_pos = [1i32; MAX_BATCH_SLOTS];
                hdr_u8[0..256].copy_from_slice(bytemuck::cast_slice(&h_toks));
                hdr_u8[256..512].copy_from_slice(bytemuck::cast_slice(&h_slots));
                hdr_u8[512..768].copy_from_slice(bytemuck::cast_slice(&h_pos));
                self.mslot.as_ref().unwrap().d_batch_io.write_async(0, &hdr_u8, &self.stream)?;
                self.mslot_step_device_body(bucket)?;
                self.mslot.as_mut().unwrap().mslot_warmed[b_idx] = true;
                let captured = try_capture_graph(&self.stream, || self.mslot_step_device_body(bucket))?;
                self.mslot.as_mut().unwrap().graph_mslot[b_idx] = captured;
                self.stream.synchronize()?;
            }
        }
        Ok(())
    }

    pub fn set_force_fp8_prefill_attn_for_test(&mut self, force: bool) {
        self.force_fp8_prefill_attn = force;
    }

    pub fn opts(&self) -> CudaOpts {
        self.opts
    }

    pub fn kv_fp8(&self) -> bool {
        self.opts.kv_fp8
    }

    pub fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA GPU".into())
    }

    pub fn sm(&self) -> Sm {
        self.sm
    }

    pub fn vram_used_bytes(&self) -> usize {
        self.ctx
            .mem_info()
            .map(|(raw_free, total)| {
                let free = self.ctx.memory_for_slots().unwrap_or(raw_free);
                total.saturating_sub(free)
            })
            .unwrap_or(0)
    }

    pub(crate) fn draft_label(&self) -> &'static str {
        match &self.mtp {
            Some(InklingDraft::DFlash2 { .. }) => "dflash2 bs=8",
            Some(InklingDraft::DSpark(_)) => "dspark bs=8",
            None => "plain m=1",
        }
    }

    pub fn has_mtp(&self) -> bool {
        self.mtp.is_some()
    }

    pub fn num_slots(&self) -> usize {
        self.mslot.as_ref().map_or(1, |m| m.n_slots)
    }

    pub fn slot_ctx_cap(&self) -> usize {
        self.mslot.as_ref().map_or(self.slot.ctx_cap, |m| m.slot_ctx_cap)
    }

    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        let Some(ms) = self.mslot.as_ref() else {
            if slot == 0 {
                return self.reset();
            }
            bail!("slot {slot} out of range for single-slot runner");
        };
        if slot >= ms.n_slots {
            bail!("slot {slot} out of range 0..{}", ms.n_slots);
        }
        self.ctx.bind()?;
        crate::runtime::copy_dtod_async(ms.slot_base_ptr(slot), ms.d_zero_conv.ptr(), ms.conv_bytes, &self.stream)
    }

    pub fn clone_seq_slot(&mut self, src_slot: usize, dst_slot: usize, len: usize) -> Result<()> {
        let Some(ms) = self.mslot.as_ref() else {
            bail!("clone_seq_slot requires multi-slot runner (n_slots > 1)");
        };
        if src_slot >= ms.n_slots || dst_slot >= ms.n_slots {
            bail!("clone_seq_slot({src_slot} -> {dst_slot}) out of range 0..{}", ms.n_slots);
        }
        if src_slot == dst_slot {
            return Ok(());
        }
        self.ctx.bind()?;
        let src_base = ms.slot_base_ptr(src_slot);
        let dst_base = ms.slot_base_ptr(dst_slot);
        crate::runtime::copy_dtod_async(dst_base, src_base, ms.conv_bytes, &self.stream)?;
        for (v, &loc) in ms.visit_is_local.iter().enumerate() {
            let rows = if loc { len.min(ms.ring_cap) } else { len.min(ms.slot_ctx_cap) };
            let bytes = rows * if loc { ms.local_row_bytes } else { ms.global_row_bytes };
            if bytes > 0 {
                for kind in [4usize, 5usize] {
                    let rel = ms.visit_rel_offs[v][kind];
                    crate::runtime::copy_dtod_async(dst_base + rel as u64, src_base + rel as u64, bytes, &self.stream)?;
                }
            }
        }
        Ok(())
    }

    fn mslot_step_device_body(&self, bucket: usize) -> Result<()> {
        let ms = self.mslot.as_ref().expect("mslot allocated");
        let num_visits = self.cfg.text.num_visits();
        let h = self.cfg.text.hidden_size;
        let v = self.cfg.text.vocab_size;
        let n_unpad = self.cfg.text.unpadded_vocab_size;

        let mut bind = Ink2VisElemArgs {
            x: ms.d_visit_ptrs.ptr(),
            y: ms.d_base_and_stride.ptr(),
            z: ms.slot_ids_ptr(),
            out: 0,
            rows: bucket as i32,
            width: ms.total_slots as i32,
            ..Default::default()
        };
        self.launch_pdl("ink2_mslot_bind_step", [num_visits as u32, 1, 1], [64, 1, 1], &mut bind)?;

        let mut emb = Ink2EmbedArgs {
            tokens: ms.toks_ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: bucket as i32,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [bucket as u32, 1, 1], [256, 1, 1], &mut emb)?;

        self.forward_post_embed_mode(bucket, 0, false, true, false, false, bucket, None, BatchMode::MultiSlotDecode)?;

        let mut samp = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: ms.out_toks_ptr(),
            temp_ptr: ms.sample_cfgs_ptr(),
            rng_ptr: ms.rng_seeds_ptr(),
            rows: bucket as i32,
            vocab_size: v as i32,
            unpadded_vocab: n_unpad as i32,
            num_parts: 0,
        };
        self.launch_pdl("ink2_sample_rows_f32", [bucket as u32, 1, 1], [256, 1, 1], &mut samp)
    }

    pub fn step_batched_slots(
        &mut self,
        slots: &[usize],
        toks: &[u32],
        positions: &[usize],
        samples: &[Option<(CudaSampleCfg, u64)>],
    ) -> Result<Vec<u32>> {
        let b = slots.len();
        if b == 0 {
            return Ok(Vec::new());
        }
        if toks.len() != b || positions.len() != b || samples.len() != b || b > MAX_BATCH_SLOTS {
            bail!("step_batched_slots length mismatch or b={b} > {MAX_BATCH_SLOTS}");
        }
        let Some(ms_n) = self.mslot.as_ref().map(|m| (m.n_slots, m.slot_ctx_cap, m.total_slots)) else {
            bail!("step_batched_slots requires multi-slot runner (n_slots > 1)");
        };
        let (n_slots, slot_ctx_cap, total_slots) = ms_n;
        let unpadded = self.cfg.text.unpadded_vocab_size;
        for i in 0..b {
            if slots[i] >= n_slots {
                bail!("slot {} >= n_slots {}", slots[i], n_slots);
            }
            if positions[i] >= slot_ctx_cap {
                bail!("slot {} pos {} >= slot_ctx_cap {}", slots[i], positions[i], slot_ctx_cap);
            }
            if (toks[i] as usize) >= unpadded {
                bail!("invalid token id {} >= {}", toks[i], unpadded);
            }
        }

        let (b_idx, bucket) = MSLOT_BUCKETS
            .iter()
            .enumerate()
            .find(|&(_, &cap)| cap >= b)
            .map_or((MSLOT_BUCKETS.len() - 1, MAX_BATCH_SLOTS), |(idx, &cap)| (idx, cap));
        let dummy_slot = (total_slots - 1) as i32;

        // Pack fixed-layout `2304`-byte upload buffer `[toks(256), slots(256), pos(256), cfgs(1024), seeds(512)]`!
        let mut hdr_u8 = [0u8; 2304];
        let mut h_toks = [0i32; MAX_BATCH_SLOTS];
        let mut h_slots = [dummy_slot; MAX_BATCH_SLOTS];
        let mut h_pos = [0i32; MAX_BATCH_SLOTS];
        let mut h_cfgs = [0.0_f32; MAX_BATCH_SLOTS * 4];
        let mut h_seeds = [0u64; MAX_BATCH_SLOTS];
        for i in 0..b {
            h_toks[i] = toks[i] as i32;
            h_slots[i] = slots[i] as i32;
            h_pos[i] = positions[i] as i32;
            if let Some((cfg, seed)) = samples[i] {
                h_cfgs[i * 4] = cfg.temp;
                h_cfgs[i * 4 + 1] = cfg.top_p;
                h_cfgs[i * 4 + 2] = cfg.min_p;
                h_cfgs[i * 4 + 3] = crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k);
                h_seeds[i] = seed;
            }
        }
        hdr_u8[0..256].copy_from_slice(bytemuck::cast_slice(&h_toks));
        hdr_u8[256..512].copy_from_slice(bytemuck::cast_slice(&h_slots));
        hdr_u8[512..768].copy_from_slice(bytemuck::cast_slice(&h_pos));
        hdr_u8[768..1792].copy_from_slice(bytemuck::cast_slice(&h_cfgs));
        hdr_u8[1792..2304].copy_from_slice(bytemuck::cast_slice(&h_seeds));

        self.ctx.bind()?;
        self.mslot.as_ref().unwrap().d_batch_io.write_async(0, &hdr_u8, &self.stream)?;

        if let Some(exec) = self.mslot.as_ref().unwrap().graph_mslot[b_idx].as_ref() {
            exec.launch(&self.stream)?;
        } else if !self.mslot.as_ref().unwrap().mslot_warmed[b_idx] {
            self.mslot_step_device_body(bucket)?;
            self.mslot.as_mut().unwrap().mslot_warmed[b_idx] = true;
        } else {
            let captured = try_capture_graph(&self.stream, || self.mslot_step_device_body(bucket))?;
            self.mslot.as_mut().unwrap().graph_mslot[b_idx] = captured;
        }
        self.stream.synchronize()?;

        let mut out_raw = [0u8; MAX_BATCH_SLOTS * 4];
        self.mslot.as_ref().unwrap().d_batch_io.read(2304, &mut out_raw[..b * 4])?;
        Ok(out_raw[..b * 4]
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
            .collect())
    }

    pub fn prefill_ragged_slots(
        &mut self,
        reqs: &[(usize, &[u32], Option<(CudaSampleCfg, u64)>)],
    ) -> Result<Vec<u32>> {
        if reqs.is_empty() {
            return Ok(Vec::new());
        }
        let Some((n_slots, slot_ctx_cap, max_ragged_rows)) = self
            .mslot
            .as_ref()
            .map(|m| (m.n_slots, m.slot_ctx_cap, m.max_ragged_rows))
        else {
            bail!("prefill_ragged_slots requires multi-slot runner (n_slots > 1)");
        };
        let unpadded = self.cfg.text.unpadded_vocab_size;
        for &(sl, ids, _) in reqs {
            if sl >= n_slots {
                bail!("slot {sl} >= n_slots {n_slots}");
            }
            if ids.is_empty() || ids.len() >= slot_ctx_cap {
                bail!("prompt len {} invalid for slot_ctx_cap {slot_ctx_cap}", ids.len());
            }
            for &id in ids {
                if (id as usize) >= unpadded {
                    bail!("invalid token id {id} >= {unpadded}");
                }
            }
        }

        // Deduplicate identical prompts in the burst: prefill each unique prompt ONCE in a ragged Tensor-Core pass,
        // then DtoD-clone its KV + ShortConv state to followers and sample each follower with its own RNG seed!
        let mut results = vec![0u32; reqs.len()];
        let mut leaders: Vec<usize> = Vec::with_capacity(reqs.len());
        let mut followers_of: Vec<Vec<usize>> = Vec::with_capacity(reqs.len());
        for (ri, &(_, ids, _)) in reqs.iter().enumerate() {
            if let Some(li) = leaders.iter().position(|&l_ri| reqs[l_ri].1 == ids) {
                followers_of[li].push(ri);
            } else {
                leaders.push(ri);
                followers_of.push(Vec::new());
            }
        }

        self.ctx.bind()?;
        let h = self.cfg.text.hidden_size;
        let v = self.cfg.text.vocab_size;
        let num_visits = self.cfg.text.num_visits();

        let mut cur = 0usize;
        while cur < leaders.len() {
            // If leader prompt exceeds `max_ragged_rows` (`> 4096` tokens), chunk-prefill that single slot!
            let first_ri = leaders[cur];
            let first_ids = reqs[first_ri].1;
            if first_ids.len() > max_ragged_rows {
                let (lead_slot, _, lead_samp) = reqs[first_ri];
                self.prefill_single_mslot_long(lead_slot, first_ids)?;
                // Sample leader + followers from `d_logits` row 0!
                let group_len = 1 + followers_of[cur].len();
                let mut cfgs = vec![0.0_f32; group_len * 4];
                let mut seeds = vec![0u64; group_len];
                let fill_cfg = |dst_i: usize, samp_opt: Option<(CudaSampleCfg, u64)>, cfgs: &mut [f32], seeds: &mut [u64]| {
                    if let Some((c, s)) = samp_opt {
                        cfgs[dst_i * 4] = c.temp;
                        cfgs[dst_i * 4 + 1] = c.top_p;
                        cfgs[dst_i * 4 + 2] = c.min_p;
                        cfgs[dst_i * 4 + 3] = crate::host::clamp_gpu_sample_top_k_f32(c.top_k);
                        seeds[dst_i] = s;
                    }
                };
                fill_cfg(0, lead_samp, &mut cfgs, &mut seeds);
                for (fi, &f_ri) in followers_of[cur].iter().enumerate() {
                    self.clone_seq_slot(lead_slot, reqs[f_ri].0, first_ids.len())?;
                    fill_cfg(1 + fi, reqs[f_ri].2, &mut cfgs, &mut seeds);
                    // Broadcast row 0 of `d_logits` to row `1 + fi` if `1 + fi < MAX_BATCH_SLOTS`
                    if 1 + fi < MAX_BATCH_SLOTS {
                        crate::runtime::copy_dtod_async(
                            self.scratch.d_logits.ptr() + ((1 + fi) * v * 4) as u64,
                            self.scratch.d_logits.ptr(),
                            v * 4,
                            &self.stream,
                        )?;
                    }
                }
                let eff_g = group_len.min(MAX_BATCH_SLOTS);
                let ms = self.mslot.as_ref().unwrap();
                ms.d_batch_io.write_async(768, bytemuck::cast_slice(&cfgs[..eff_g * 4]), &self.stream)?;
                ms.d_batch_io.write_async(1792, bytemuck::cast_slice(&seeds[..eff_g]), &self.stream)?;
                let mut samp = Ink2VocabRedArgs {
                    logits: self.scratch.d_logits.ptr(),
                    out_tok: ms.out_toks_ptr(),
                    temp_ptr: ms.sample_cfgs_ptr(),
                    rng_ptr: ms.rng_seeds_ptr(),
                    rows: eff_g as i32,
                    vocab_size: v as i32,
                    unpadded_vocab: unpadded as i32,
                    ..Default::default()
                };
                self.launch("ink2_sample_rows_f32", [eff_g as u32, 1, 1], [256, 1, 1], &mut samp)?;
                self.stream.synchronize()?;
                let mut out_raw = vec![0u8; eff_g * 4];
                self.mslot.as_ref().unwrap().d_batch_io.read(2304, &mut out_raw)?;
                results[first_ri] = i32::from_le_bytes([out_raw[0], out_raw[1], out_raw[2], out_raw[3]]) as u32;
                for (fi, &f_ri) in followers_of[cur].iter().enumerate() {
                    let src_k = (1 + fi).min(eff_g - 1);
                    let o = src_k * 4;
                    results[f_ri] = i32::from_le_bytes([out_raw[o], out_raw[o + 1], out_raw[o + 2], out_raw[o + 3]]) as u32;
                }
                cur += 1;
                continue;
            }

            // Pack as many leader prompts as fit inside `max_ragged_rows` (`<= 4096` tokens) and `<= 64` segments!
            let mut batch_end = cur;
            let mut tot_toks = 0usize;
            while batch_end < leaders.len() && (batch_end - cur) < MAX_BATCH_SLOTS {
                let len = reqs[leaders[batch_end]].1.len();
                if tot_toks + len > max_ragged_rows {
                    break;
                }
                tot_toks += len;
                batch_end += 1;
            }
            let num_segs = batch_end - cur;

            let mut flat_ids: Vec<i32> = Vec::with_capacity(tot_toks);
            let mut seg_starts: Vec<i32> = Vec::with_capacity(tot_toks);
            let mut tok_slot_pos: Vec<i32> = Vec::with_capacity(tot_toks * 2);
            let mut seg_bounds: Vec<i32> = Vec::with_capacity(num_segs * 2);
            let mut h_slots = [0i32; MAX_BATCH_SLOTS];
            let mut h_cfgs = [0.0_f32; MAX_BATCH_SLOTS * 4];
            let mut h_seeds = [0u64; MAX_BATCH_SLOTS];

            for (b_i, &ri) in leaders[cur..batch_end].iter().enumerate() {
                let (sl, ids, samp_opt) = reqs[ri];
                let s0 = flat_ids.len() as i32;
                for (lp, &tok) in ids.iter().enumerate() {
                    flat_ids.push(tok as i32);
                    seg_starts.push(s0);
                    tok_slot_pos.push(b_i as i32);
                    tok_slot_pos.push(lp as i32);
                }
                let s1 = flat_ids.len() as i32;
                seg_bounds.push(s0);
                seg_bounds.push(s1);
                h_slots[b_i] = sl as i32;
                if let Some((c, s)) = samp_opt {
                    h_cfgs[b_i * 4] = c.temp;
                    h_cfgs[b_i * 4 + 1] = c.top_p;
                    h_cfgs[b_i * 4 + 2] = c.min_p;
                    h_cfgs[b_i * 4 + 3] = crate::host::clamp_gpu_sample_top_k_f32(c.top_k);
                    h_seeds[b_i] = s;
                }
            }

            {
                let ms = self.mslot.as_ref().unwrap();
                self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&flat_ids), &self.stream)?;
                ms.d_batch_io.write_async(256, bytemuck::cast_slice(&h_slots), &self.stream)?;
                ms.d_batch_io.write_async(768, bytemuck::cast_slice(&h_cfgs), &self.stream)?;
                ms.d_batch_io.write_async(1792, bytemuck::cast_slice(&h_seeds), &self.stream)?;
                ms.d_ragged_meta.write_async(0, bytemuck::cast_slice(&seg_starts), &self.stream)?;
                ms.d_ragged_meta.write_async(ms.max_ragged_rows * 4, bytemuck::cast_slice(&tok_slot_pos), &self.stream)?;
                ms.d_ragged_meta.write_async(ms.max_ragged_rows * 12, bytemuck::cast_slice(&seg_bounds), &self.stream)?;

                let mut bind = Ink2VisElemArgs {
                    x: ms.d_visit_ptrs.ptr(),
                    y: ms.d_base_and_stride.ptr(),
                    z: ms.slot_ids_ptr(),
                    out: 0,
                    rows: num_segs as i32,
                    width: ms.total_slots as i32,
                    ..Default::default()
                };
                self.launch("ink2_mslot_bind_step", [num_visits as u32, 1, 1], [64, 1, 1], &mut bind)?;
            }

            let mut emb = Ink2EmbedArgs {
                tokens: self.scratch.d_tokens.ptr(),
                embed_w: self.weights.embed_w.ptr(),
                norm_w: self.weights.embed_norm_w.ptr(),
                out: self.scratch.d_partial.ptr(),
                num_tokens: tot_toks as i32,
                hidden: h as i32,
                eps: self.cfg.text.rms_norm_eps,
                _pad: 0,
            };
            self.launch("ink2_embed_lookup", [tot_toks as u32, 1, 1], [256, 1, 1], &mut emb)?;

            self.forward_post_embed_mode(
                tot_toks,
                0,
                false,
                true,
                false,
                false,
                num_segs,
                None,
                BatchMode::RaggedPrefill { num_segs },
            )?;

            {
                let ms = self.mslot.as_ref().unwrap();
                let mut samp = Ink2VocabRedArgs {
                    logits: self.scratch.d_logits.ptr(),
                    out_tok: ms.out_toks_ptr(),
                    temp_ptr: ms.sample_cfgs_ptr(),
                    rng_ptr: ms.rng_seeds_ptr(),
                    rows: num_segs as i32,
                    vocab_size: v as i32,
                    unpadded_vocab: unpadded as i32,
                    ..Default::default()
                };
                self.launch("ink2_sample_rows_f32", [num_segs as u32, 1, 1], [256, 1, 1], &mut samp)?;
            }
            self.stream.synchronize()?;

            let mut out_raw = [0u8; MAX_BATCH_SLOTS * 4];
            self.mslot.as_ref().unwrap().d_batch_io.read(2304, &mut out_raw[..num_segs * 4])?;
            for (b_i, &ri) in leaders[cur..batch_end].iter().enumerate() {
                let o = b_i * 4;
                results[ri] = i32::from_le_bytes([out_raw[o], out_raw[o + 1], out_raw[o + 2], out_raw[o + 3]]) as u32;
            }

            // Clone KV + ShortConv state to any duplicate-prompt followers and sample each follower independently!
            // Leader logit rows `0..num_segs` are live until every leader's fan-out has run (and are
            // never regenerated), so follower copies are staged at rows `num_segs + fi` instead of
            // rows `0..fi`, which would clobber a later leader's logits.
            let max_logit_rows = self.scratch.max_logit_rows;
            let stage_rows = num_segs.min(max_logit_rows.saturating_sub(1));
            let follower_chunk = max_logit_rows.saturating_sub(stage_rows).max(1);
            for (b_i, li) in (cur..batch_end).enumerate() {
                if followers_of[li].is_empty() {
                    continue;
                }
                let lead_ri = leaders[li];
                let (lead_slot, lead_ids, _) = reqs[lead_ri];
                let lead_logit_ptr = self.scratch.d_logits.ptr() + (b_i * v * 4) as u64;
                for f_chunk in followers_of[li].chunks(follower_chunk) {
                    let nf = f_chunk.len();
                    let mut f_cfgs = [0.0_f32; MAX_BATCH_SLOTS * 4];
                    let mut f_seeds = [0u64; MAX_BATCH_SLOTS];
                    for (fi, &f_ri) in f_chunk.iter().enumerate() {
                        let (dst_slot, _, f_samp) = reqs[f_ri];
                        self.clone_seq_slot(lead_slot, dst_slot, lead_ids.len())?;
                        // Materialize leader's logit vector at the follower's own staging row
                        let dst_logit_ptr = self.scratch.d_logits.ptr() + ((stage_rows + fi) * v * 4) as u64;
                        if dst_logit_ptr != lead_logit_ptr {
                            crate::runtime::copy_dtod_async(dst_logit_ptr, lead_logit_ptr, v * 4, &self.stream)?;
                        }
                        if let Some((c, s)) = f_samp {
                            f_cfgs[fi * 4] = c.temp;
                            f_cfgs[fi * 4 + 1] = c.top_p;
                            f_cfgs[fi * 4 + 2] = c.min_p;
                            f_cfgs[fi * 4 + 3] = crate::host::clamp_gpu_sample_top_k_f32(c.top_k);
                            f_seeds[fi] = s;
                        }
                    }
                    let ms = self.mslot.as_ref().unwrap();
                    ms.d_batch_io.write_async(768, bytemuck::cast_slice(&f_cfgs[..nf * 4]), &self.stream)?;
                    ms.d_batch_io.write_async(1792, bytemuck::cast_slice(&f_seeds[..nf]), &self.stream)?;
                    let mut samp = Ink2VocabRedArgs {
                        logits: self.scratch.d_logits.ptr() + (stage_rows * v * 4) as u64,
                        out_tok: ms.out_toks_ptr(),
                        temp_ptr: ms.sample_cfgs_ptr(),
                        rng_ptr: ms.rng_seeds_ptr(),
                        rows: nf as i32,
                        vocab_size: v as i32,
                        unpadded_vocab: unpadded as i32,
                        ..Default::default()
                    };
                    self.launch("ink2_sample_rows_f32", [nf as u32, 1, 1], [256, 1, 1], &mut samp)?;
                    self.stream.synchronize()?;
                    let mut f_raw = [0u8; MAX_BATCH_SLOTS * 4];
                    self.mslot.as_ref().unwrap().d_batch_io.read(2304, &mut f_raw[..nf * 4])?;
                    for (fi, &f_ri) in f_chunk.iter().enumerate() {
                        let o = fi * 4;
                        results[f_ri] = i32::from_le_bytes([f_raw[o], f_raw[o + 1], f_raw[o + 2], f_raw[o + 3]]) as u32;
                    }
                }
            }

            cur = batch_end;
        }
        Ok(results)
    }

    fn prefill_single_mslot_long(&mut self, slot: usize, ids: &[u32]) -> Result<()> {
        self.reset_seq_slot(slot)?;
        // Bound the first ragged chunk by `ring_cap`: that launch writes positions `0..step` into the
        // local SWA ring before any query reads, so `step > ring_cap` would alias ring slots.
        let ring_cap = self.mslot.as_ref().map_or(usize::MAX, |m| m.ring_cap);
        let max_r = self.scratch.max_rows.min(ring_cap);
        let h = self.cfg.text.hidden_size;
        let num_visits = self.cfg.text.num_visits();
        {
            let ms = self.mslot.as_ref().unwrap();
            let mut h_slots = [0i32; MAX_BATCH_SLOTS];
            h_slots[0] = slot as i32;
            ms.d_batch_io.write_async(256, bytemuck::cast_slice(&h_slots), &self.stream)?;
            let mut bind = Ink2VisElemArgs {
                x: ms.d_visit_ptrs.ptr(),
                y: ms.d_base_and_stride.ptr(),
                z: ms.slot_ids_ptr(),
                out: 0,
                rows: 1,
                width: ms.total_slots as i32,
                ..Default::default()
            };
            self.launch("ink2_mslot_bind_step", [num_visits as u32, 1, 1], [64, 1, 1], &mut bind)?;
        }
        let mut cursor = 0usize;
        while cursor < ids.len() {
            cancel::check_single_rank(self.tp_ep.is_some())?;
            let step = (ids.len() - cursor).min(max_r);
            let is_last = cursor + step == ids.len();
            let i32_toks: Vec<i32> = ids[cursor..cursor + step].iter().map(|&t| t as i32).collect();
            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&i32_toks), &self.stream)?;
            if step == 1 {
                let pos_arr = [cursor as i32; MAX_BATCH_SLOTS];
                self.mslot.as_ref().unwrap().d_batch_io.write_async(512, bytemuck::cast_slice(&pos_arr), &self.stream)?;
                let mut emb = Ink2EmbedArgs {
                    tokens: self.scratch.d_tokens.ptr(),
                    embed_w: self.weights.embed_w.ptr(),
                    norm_w: self.weights.embed_norm_w.ptr(),
                    out: self.scratch.d_partial.ptr(),
                    num_tokens: 1,
                    hidden: h as i32,
                    eps: self.cfg.text.rms_norm_eps,
                    _pad: 0,
                };
                self.launch("ink2_embed_lookup", [1, 1, 1], [256, 1, 1], &mut emb)?;
                self.forward_post_embed_mode(1, cursor, false, true, false, false, usize::from(is_last), None, BatchMode::MultiSlotDecode)?;
            } else if cursor == 0 {
                let seg_starts = vec![0i32; step];
                let mut tsp = Vec::with_capacity(step * 2);
                for lp in 0..step {
                    tsp.push(0i32);
                    tsp.push(lp as i32);
                }
                let bounds = [0i32, step as i32];
                let ms = self.mslot.as_ref().unwrap();
                ms.d_ragged_meta.write_async(0, bytemuck::cast_slice(&seg_starts), &self.stream)?;
                ms.d_ragged_meta.write_async(ms.max_ragged_rows * 4, bytemuck::cast_slice(&tsp), &self.stream)?;
                ms.d_ragged_meta.write_async(ms.max_ragged_rows * 12, bytemuck::cast_slice(&bounds), &self.stream)?;
                let mut emb = Ink2EmbedArgs {
                    tokens: self.scratch.d_tokens.ptr(),
                    embed_w: self.weights.embed_w.ptr(),
                    norm_w: self.weights.embed_norm_w.ptr(),
                    out: self.scratch.d_partial.ptr(),
                    num_tokens: step as i32,
                    hidden: h as i32,
                    eps: self.cfg.text.rms_norm_eps,
                    _pad: 0,
                };
                self.launch("ink2_embed_lookup", [step as u32, 1, 1], [256, 1, 1], &mut emb)?;
                self.forward_post_embed_mode(
                    step,
                    0,
                    false,
                    true,
                    false,
                    false,
                    usize::from(is_last),
                    None,
                    BatchMode::RaggedPrefill { num_segs: 1 },
                )?;
            } else {
                // Subsequent chunks of a >4K prompt step token-by-token? Better: step 1 at a time only if residual, or step via MultiSlotDecode
                for lp in 0..step {
                    let pos_i = (cursor + lp) as i32;
                    let tok_i = ids[cursor + lp] as i32;
                    let ms = self.mslot.as_ref().unwrap();
                    ms.d_batch_io.write_async(0, &tok_i.to_le_bytes(), &self.stream)?;
                    ms.d_batch_io.write_async(512, &pos_i.to_le_bytes(), &self.stream)?;
                    let mut emb = Ink2EmbedArgs {
                        tokens: ms.toks_ptr(),
                        embed_w: self.weights.embed_w.ptr(),
                        norm_w: self.weights.embed_norm_w.ptr(),
                        out: self.scratch.d_partial.ptr(),
                        num_tokens: 1,
                        hidden: h as i32,
                        eps: self.cfg.text.rms_norm_eps,
                        _pad: 0,
                    };
                    self.launch("ink2_embed_lookup", [1, 1, 1], [256, 1, 1], &mut emb)?;
                    let want_l = usize::from(is_last && lp + 1 == step);
                    self.forward_post_embed_mode(1, cursor + lp, false, true, false, false, want_l, None, BatchMode::MultiSlotDecode)?;
                }
            }
            cursor += step;
        }
        Ok(())
    }

    pub fn pos(&self) -> usize {
        self.slot.pos
    }

    pub fn mtp_len(&self) -> usize {
        self.slot.mtp_len
    }

    /// Tokens restored from the GPU prefix cache by the most recent `prefill` call (0 on a miss).
    fn init_kv_snapshot(&mut self, path: &Path) {
        self.model_path = path.to_path_buf();
        self.kv_snapshot = crate::kv_snapshot::env_path(path);
    }

    pub fn tok_hist(&self) -> &[u32] {
        self.prefix_cache.index.live_kv_tokens()
    }

    pub fn set_kv_snapshot_path(&mut self, path: Option<std::path::PathBuf>) -> Result<()> {
        self.kv_snapshot = path.map(|p| (p, crate::kv_snapshot::ident(&self.model_path)));
        Ok(())
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> crate::kv_snapshot::Header {
        let t = &self.cfg.text;
        let kv_tok_bytes = t.num_key_value_heads * t.head_dim * 2;
        crate::kv_snapshot::Header {
            engine: crate::kv_snapshot::Engine::Inkling,
            ident,
            ctx_cap: self.slot.ctx_cap,
            kv_q8: self.opts.kv_fp8,
            n_layers: t.num_hidden_layers,
            kv_tok_bytes,
            mtp: self.mtp.is_some(),
        }
    }

    /// `serve --kv-snapshot`: dump the live `TP = 1` SWA/conv state + Global KV (and optional MTP/dspark state) atomically.
    pub fn save_kv_snapshot(&self) -> Result<bool> {
        if self.tp_ep.is_some() {
            return Ok(false);
        }
        let Some((ref path, ident)) = self.kv_snapshot else {
            return Ok(false);
        };
        let live = self.prefix_cache.index.live_kv_tokens();
        let best_anchor = self
            .prefix_cache
            .index
            .anchors()
            .iter()
            .enumerate()
            .filter(|&(si, a)| {
                !a.tokens.is_empty()
                    && a.tokens.len() <= live.len()
                    && live[..a.tokens.len()] == a.tokens[..]
                    && self.prefix_cache.anchor_slots.get(si).and_then(|s| s.as_ref()).is_some()
            })
            .max_by_key(|(_, a)| (a.tokens.len(), a.last_used_tick));

        let (tok_hist, aux_ok, state_bytes_owned, state_slot_idx): (Vec<u32>, bool, Option<crate::runtime::HostMappedBuffer>, Option<usize>) =
            if let Some((si, a)) = best_anchor {
                (a.tokens.clone(), a.has_aux && self.mtp.is_some(), None, Some(si))
            } else {
                let len = self.slot.pos.min(live.len());
                if len == 0 || len != self.slot.pos {
                    return Ok(false);
                }
                let aux_ok = self.mtp.is_some() && self.slot.mtp_len == len;
                let anchor_bytes = self.prefix_cache.anchor_bytes;
                let tmp = crate::runtime::HostMappedBuffer::alloc_zeroed(&self.ctx, anchor_bytes.max(16))?;
                self.copy_prefix_state(&tmp, aux_ok, false, len)?;
                self.stream.synchronize()?;
                (live[..len].to_vec(), aux_ok, Some(tmp), None)
            };

        let len = tok_hist.len();
        let anchor_bytes = self.prefix_cache.anchor_bytes;
        let t0 = std::time::Instant::now();
        self.ctx.bind()?;
        self.stream.synchronize()?;

        let mut w = crate::kv_snapshot::Writer::new(&self.kv_snapshot_header(ident));
        w.usize(anchor_bytes);
        w.usize(len);
        w.bool(aux_ok);
        w.tokens(&tok_hist);
        if let Some(si) = state_slot_idx {
            let buf = self.prefix_cache.anchor_slots[si].as_ref().unwrap();
            w.bytes(&buf.host_slice()[..anchor_bytes]);
        } else {
            let buf = state_bytes_owned.as_ref().unwrap();
            w.bytes(&buf.host_slice()[..anchor_bytes]);
        }

        for &(k_ptr, v_ptr, rb) in &self.prefix_cache.target_global_kvs {
            let bytes = len * rb;
            if bytes > 0 {
                let mut buf = vec![0u8; bytes];
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), k_ptr, bytes, &self.stream)?;
                }
                self.stream.synchronize()?;
                w.bytes(&buf);
                unsafe {
                    crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), v_ptr, bytes, &self.stream)?;
                }
                self.stream.synchronize()?;
                w.bytes(&buf);
            }
        }
        if aux_ok {
            for &(k_ptr, v_ptr, rb) in &self.prefix_cache.mtp_global_kvs {
                let bytes = len * rb;
                if bytes > 0 {
                    let mut buf = vec![0u8; bytes];
                    unsafe {
                        crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), k_ptr, bytes, &self.stream)?;
                    }
                    self.stream.synchronize()?;
                    w.bytes(&buf);
                    unsafe {
                        crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), v_ptr, bytes, &self.stream)?;
                    }
                    self.stream.synchronize()?;
                    w.bytes(&buf);
                }
            }
        }

        let raw = w.finish();
        crate::kv_snapshot::write_atomic(path, &raw)?;
        eprintln!(
            "Inkling: saved kv snapshot {} ({len} tokens, aux={aux_ok}, {:.1} MiB) in {:.1} ms",
            path.display(),
            raw.len() as f64 / 1_048_576.0,
            t0.elapsed().as_secs_f64() * 1e3,
        );
        Ok(true)
    }

    /// `serve --kv-snapshot`: restore a matching snapshot at startup; mismatches start cold cleanly.
    pub fn restore_kv_snapshot(&mut self) -> Result<bool> {
        if self.tp_ep.is_some() {
            return Ok(false);
        }
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let bytes = match std::fs::read(&path) {
            Ok(b) => b,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(false),
            Err(e) => {
                eprintln!("Inkling: kv snapshot {} unreadable: {e}", path.display());
                return Ok(false);
            }
        };
        let t0 = std::time::Instant::now();
        match self.apply_kv_snapshot(&bytes, ident) {
            Ok((len, aux_ok)) => {
                eprintln!(
                    "Inkling: restored kv snapshot {} ({len} tokens, aux={aux_ok}, {:.1} MiB) in {:.1} ms",
                    path.display(),
                    bytes.len() as f64 / 1_048_576.0,
                    t0.elapsed().as_secs_f64() * 1e3,
                );
                Ok(true)
            }
            Err(e) => {
                eprintln!("Inkling: kv snapshot {} ignored: {e}", path.display());
                let _ = self.reset();
                self.clear_prefix_cache();
                Ok(false)
            }
        }
    }

    fn apply_kv_snapshot(&mut self, bytes: &[u8], ident: [u64; 3]) -> Result<(usize, bool)> {
        let mut r = crate::kv_snapshot::Reader::new(bytes)?;
        self.kv_snapshot_header(ident).check(r.header())?;

        let anchor_bytes = r.usize()?;
        anyhow::ensure!(
            anchor_bytes == self.prefix_cache.anchor_bytes,
            "written for a different anchor layout ({anchor_bytes} != {})",
            self.prefix_cache.anchor_bytes
        );
        let len = r.usize()?;
        let aux_ok = r.bool()?;
        anyhow::ensure!(len > 0 && len <= self.slot.ctx_cap, "invalid snapshot length {len}");
        anyhow::ensure!(!aux_ok || self.mtp.is_some(), "snapshot requires MTP/dspark drafter");
        let tok_hist = r.tokens(len)?;
        let state_slice = r.bytes(anchor_bytes)?;

        let mut tmp = crate::runtime::HostMappedBuffer::alloc_zeroed(&self.ctx, anchor_bytes.max(16))?;
        tmp.host_slice_mut()[..anchor_bytes].copy_from_slice(state_slice);

        self.ctx.bind()?;
        self.copy_prefix_state(&tmp, aux_ok, true, len)?;
        for &(k_ptr, v_ptr, rb) in &self.prefix_cache.target_global_kvs {
            let b = len * rb;
            if b > 0 {
                let ks = r.bytes(b)?;
                let vs = r.bytes(b)?;
                unsafe {
                    crate::runtime::copy_htod_raw_async(k_ptr, ks.as_ptr(), b, &self.stream)?;
                    crate::runtime::copy_htod_raw_async(v_ptr, vs.as_ptr(), b, &self.stream)?;
                }
            }
        }
        if aux_ok {
            for &(k_ptr, v_ptr, rb) in &self.prefix_cache.mtp_global_kvs {
                let b = len * rb;
                if b > 0 {
                    let ks = r.bytes(b)?;
                    let vs = r.bytes(b)?;
                    unsafe {
                        crate::runtime::copy_htod_raw_async(k_ptr, ks.as_ptr(), b, &self.stream)?;
                        crate::runtime::copy_htod_raw_async(v_ptr, vs.as_ptr(), b, &self.stream)?;
                    }
                }
            }
        }
        r.finish()?;
        self.stream.synchronize()?;

        self.slot.pos = len;
        self.slot.mtp_len = if aux_ok { len } else { 0 };
        self.prefix_cache.index.record_live_written(0, &tok_hist, aux_ok);
        self.prefix_cache.last_hit = 0;
        let _ = self.save_inkling_anchor(&tok_hist, aux_ok, prefix_cache::AnchorKind::GenEnd, true);
        // Leave `slot.pos == 0` so the next `generate_stream` / `eval_logits` enters `plan_restore`
        // and reuses the restored live Global KV + host anchor cleanly.
        self.slot.pos = 0;
        self.slot.mtp_len = 0;
        Ok((len, aux_ok))
    }

    pub fn last_prefix_hit(&self) -> usize {
        self.prefix_cache.last_hit
    }

    pub fn last_prefix_report(&self) -> &prefix_cache::PrefixReport {
        &self.prefix_cache.last_report
    }

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.prefix_cache.hints = hints;
    }

    pub fn reusable_prefix_len(&self, prompt: &[u32], want_mtp: bool) -> usize {
        if !self.prefix_cache.enabled {
            return 0;
        }
        self.prefix_cache
            .index
            .reusable_prefix_len(prompt, want_mtp && self.mtp.is_some(), true, false)
    }

    pub fn clear_prefix_cache(&mut self) {
        let _ = self.ctx.bind();
        let _ = self.stream.synchronize();
        self.prefix_cache.index.clear_all();
        for bank in &mut self.prefix_cache.host_kv_banks {
            bank.pages.clear();
        }
        self.prefix_cache.last_hit = 0;
        self.prefix_cache.last_report = prefix_cache::PrefixReport::default();
    }

    pub fn prime_prefix(&mut self, prefix: &[u32]) -> Result<usize> {
        self.prime_prefix_mode(prefix, false)
    }

    /// One-off shared prefix (`/v1/decisions`, `/v1/systemone`): snapshot it as an ephemeral
    /// live-only anchor so priming a decision state never selects or evicts a conversation bank.
    pub fn prime_prefix_ephemeral(&mut self, prefix: &[u32]) -> Result<usize> {
        self.prime_prefix_mode(prefix, true)
    }

    fn prime_prefix_mode(&mut self, prefix: &[u32], ephemeral: bool) -> Result<usize> {
        if prefix.len() < prefix_cache::MIN_ANCHOR_LEN {
            return Ok(0);
        }
        self.reset()?;
        if ephemeral {
            // `save_anchors = false` suppresses the interior periodic targets and the persistent
            // prompt-end bank sync of this prefill: a one-off `/v1/decisions` state must not
            // occupy a conversation bank. The shared state is snapshotted once, ephemerally, below.
            let _ = self.prefill_with_stats_ex(prefix, self.mtp.is_some(), None, false, false)?;
            let aux_ok = self.mtp.is_some() && self.slot.mtp_len == self.slot.pos;
            self.save_inkling_anchor_ephemeral(prefix, aux_ok)?;
        } else {
            let _ = self.prefill_with_stats_ex(prefix, self.mtp.is_some(), None, true, false)?;
        }
        Ok(self.last_prefix_hit())
    }

    fn copy_ink_kv_bank_range(
        &mut self,
        bank_id: usize,
        start_tok: usize,
        end_tok: usize,
        copy_trunk: bool,
        copy_aux: bool,
        save_to_host: bool,
    ) -> Result<()> {
        if end_tok <= start_tok || (!copy_trunk && !copy_aux) {
            return Ok(());
        }
        let need_pages = end_tok.div_ceil(INK_HOST_KV_PAGE_TOKS);
        let page_bytes = self.prefix_cache.page_bytes;
        if save_to_host {
            let bank = &mut self.prefix_cache.host_kv_banks[bank_id];
            if start_tok == 0 && copy_trunk && bank.pages.len() > need_pages {
                bank.pages.truncate(need_pages);
            }
            while bank.pages.len() < need_pages {
                bank.pages.push(crate::runtime::HostMappedBuffer::alloc_zeroed(
                    &self.ctx,
                    page_bytes,
                )?);
            }
        } else if self.prefix_cache.host_kv_banks[bank_id].pages.len() < need_pages {
            bail!(
                "inkling host KV bank {bank_id} under-allocated ({} < {need_pages})",
                self.prefix_cache.host_kv_banks[bank_id].pages.len()
            );
        }

        let mtp_page_off = self.prefix_cache.mtp_page_off;
        let first_page = start_tok / INK_HOST_KV_PAGE_TOKS;
        for page_idx in first_page..need_pages {
            let page_base = page_idx * INK_HOST_KV_PAGE_TOKS;
            let p0 = start_tok.max(page_base) - page_base;
            let p1 = end_tok.min(page_base + INK_HOST_KV_PAGE_TOKS) - page_base;
            let n_toks = p1.saturating_sub(p0);
            if n_toks == 0 {
                continue;
            }
            let abs_p0 = page_base + p0;
            let page_ptr = self.prefix_cache.host_kv_banks[bank_id].pages[page_idx].ptr();

            if copy_trunk {
                let mut h_off = 0usize;
                for &(k_ptr, v_ptr, rb) in &self.prefix_cache.target_global_kvs {
                    let layer_bytes = INK_HOST_KV_PAGE_TOKS * rb;
                    let bytes = n_toks * rb;
                    let gk = k_ptr + (abs_p0 * rb) as u64;
                    let hk = page_ptr + (h_off + p0 * rb) as u64;
                    let (dst_k, src_k) = if save_to_host { (hk, gk) } else { (gk, hk) };
                    crate::runtime::copy_uva_async(dst_k, src_k, bytes, &self.stream)?;
                    h_off += layer_bytes;

                    let gv = v_ptr + (abs_p0 * rb) as u64;
                    let hv = page_ptr + (h_off + p0 * rb) as u64;
                    let (dst_v, src_v) = if save_to_host { (hv, gv) } else { (gv, hv) };
                    crate::runtime::copy_uva_async(dst_v, src_v, bytes, &self.stream)?;
                    h_off += layer_bytes;
                }
            }
            if copy_aux {
                let mut h_off = mtp_page_off;
                for &(k_ptr, v_ptr, rb) in &self.prefix_cache.mtp_global_kvs {
                    let layer_bytes = INK_HOST_KV_PAGE_TOKS * rb;
                    let bytes = n_toks * rb;
                    let gk = k_ptr + (abs_p0 * rb) as u64;
                    let hk = page_ptr + (h_off + p0 * rb) as u64;
                    let (dst_k, src_k) = if save_to_host { (hk, gk) } else { (gk, hk) };
                    crate::runtime::copy_uva_async(dst_k, src_k, bytes, &self.stream)?;
                    h_off += layer_bytes;

                    let gv = v_ptr + (abs_p0 * rb) as u64;
                    let hv = page_ptr + (h_off + p0 * rb) as u64;
                    let (dst_v, src_v) = if save_to_host { (hv, gv) } else { (gv, hv) };
                    crate::runtime::copy_uva_async(dst_v, src_v, bytes, &self.stream)?;
                    h_off += layer_bytes;
                }
            }
        }
        Ok(())
    }

    fn save_inkling_anchor(
        &mut self,
        tokens: &[u32],
        aux_ok: bool,
        kind: prefix_cache::AnchorKind,
        sync_bank: bool,
    ) -> Result<()> {
        if !self.prefix_cache.enabled || tokens.len() < prefix_cache::MIN_ANCHOR_LEN {
            return Ok(());
        }
        let len = tokens.len();
        let can_bank =
            self.prefix_cache.host_bank_max_tokens > 0 && len <= self.prefix_cache.host_bank_max_tokens;
        let eff_kind = if kind == prefix_cache::AnchorKind::PinnedBase && !can_bank {
            prefix_cache::AnchorKind::Structural
        } else {
            kind
        };
        let eff_sync_bank = sync_bank && can_bank;
        let session_key = self.prefix_cache.hints.session_key;
        let Some(plan) = self.prefix_cache.index.plan_save(
            tokens,
            eff_kind,
            aux_ok,
            session_key,
            eff_sync_bank,
        ) else {
            return Ok(());
        };
        self.prefix_cache.index.pre_invalidate_for_save(&plan);

        if let Some(bs) = plan.bank_sync {
            if bs.sync_from < bs.sync_to {
                self.copy_ink_kv_bank_range(bs.bank_id, bs.sync_from, bs.sync_to, true, false, true)?;
            }
            if let Some(aux_from) = bs.sync_aux_from {
                if aux_from < bs.sync_to {
                    self.copy_ink_kv_bank_range(bs.bank_id, aux_from, bs.sync_to, false, true, true)?;
                }
            }
        }

        if plan.copy_recurrent || plan.copy_aux {
            let si = plan.anchor_slot;
            if self.prefix_cache.anchor_slots[si].is_none() {
                self.prefix_cache.anchor_slots[si] = Some(
                    crate::runtime::HostMappedBuffer::alloc_zeroed(
                        &self.ctx,
                        self.prefix_cache.anchor_bytes,
                    )?,
                );
            }
            if let Some(hm) = &self.prefix_cache.anchor_slots[si] {
                self.copy_prefix_state(hm, plan.copy_aux, false, len)?;
            }
        }
        self.stream.synchronize()?;
        let is_prompt_end = eff_kind == prefix_cache::AnchorKind::PromptEnd;
        self.prefix_cache.index.commit_save(
            &plan,
            tokens,
            eff_kind,
            session_key,
            is_prompt_end,
            false,
        );
        Ok(())
    }

    /// Save a one-off anchor (the shared `/v1/decisions` state prefix) as ephemeral: the snapshot
    /// lives only in `anchor_slots[si]` and no host KV bank is chosen, copied, or evicted, so
    /// priming a decision state can never displace a chat session's warm conversation bank.
    fn save_inkling_anchor_ephemeral(&mut self, tokens: &[u32], aux_ok: bool) -> Result<()> {
        if !self.prefix_cache.enabled || tokens.len() < prefix_cache::MIN_ANCHOR_LEN {
            return Ok(());
        }
        let Some(plan) = self.prefix_cache.index.plan_save_ephemeral(tokens, aux_ok) else {
            return Ok(());
        };
        self.prefix_cache.index.pre_invalidate_for_save(&plan);

        if plan.copy_recurrent || plan.copy_aux {
            let si = plan.anchor_slot;
            if self.prefix_cache.anchor_slots[si].is_none() {
                self.prefix_cache.anchor_slots[si] = Some(
                    crate::runtime::HostMappedBuffer::alloc_zeroed(
                        &self.ctx,
                        self.prefix_cache.anchor_bytes,
                    )?,
                );
            }
            if let Some(hm) = &self.prefix_cache.anchor_slots[si] {
                self.copy_prefix_state(hm, plan.copy_aux, false, tokens.len())?;
            }
        }
        self.stream.synchronize()?;
        self.prefix_cache.index.commit_save(
            &plan,
            tokens,
            prefix_cache::AnchorKind::PromptEnd,
            None,
            true,
            false,
        );
        Ok(())
    }

    pub fn spec_graph_captured_for_test(&self) -> (bool, usize) {
        (
            self.slot.graph_spec_round.is_some() || self.slot.graph_round_w.iter().any(Option::is_some),
            self.slot.graph_commit.iter().flatten().count() + self.slot.graph_round_w.iter().flatten().count(),
        )
    }

    pub fn reset(&mut self) -> Result<()> {
        self.ctx.bind()?;
        self.slot.pos = 0;
        self.slot.mtp_len = 0;
        self.slot.d_round_io.zero_async(&self.stream)?;
        self.scratch.d_splitk_ctrs.zero_async(&self.stream)?;
        self.scratch.d_eoff.zero_async(&self.stream)?;
        crate::runtime::check(
            unsafe {
                cudarc::driver::sys::cuMemsetD8Async(
                    self.slot.arena.ptr(),
                    0,
                    self.slot.reset_zero_bytes,
                    self.stream.raw(),
                )
            },
            "cuMemsetD8Async(reset)",
        )?;
        self.stream.synchronize()
    }

    pub(crate) fn launch<A: KernelArgs>(&self, name: &str, grid: [u32; 3], block: [u32; 3], args: &mut A) -> Result<()> {
        let mut cfg = LaunchConfig::new(grid, block, &self.stream);
        cfg.pdl = self.use_pdl && kernel_supports_pdl(name);
        unsafe { self.kernels.launch(name, &cfg, args) }
    }

    pub(crate) fn launch_cluster8<A: KernelArgs>(&self, name: &str, grid: [u32; 3], block: [u32; 3], args: &mut A) -> Result<()> {
        let mut cfg = LaunchConfig::new(grid, block, &self.stream);
        cfg.cluster = Some([grid[0], 1, 1]);
        cfg.pdl = self.use_pdl && kernel_supports_pdl(name);
        unsafe { self.kernels.launch(name, &cfg, args) }
    }

    pub(crate) fn launch_l2_prefetch(&self, ptrs: [(u64, u32); 4]) -> Result<bool> {
        if !self.use_l2_prefetch || ptrs.iter().all(|&(p, s)| p == 0 || s == 0) {
            return Ok(false);
        }
        self.ev_fork.record(&self.stream)?;
        self.ev_fork.wait_on(&self.prefetch_stream)?;
        let mut pa = Ink2PrefetchL2Args {
            ptrs: [ptrs[0].0, ptrs[1].0, ptrs[2].0, ptrs[3].0, 0, 0, 0, 0],
            sizes: [ptrs[0].1, ptrs[1].1, ptrs[2].1, ptrs[3].1, 0, 0, 0, 0],
        };
        let cfg = LaunchConfig::new([8, 1, 1], [32, 1, 1], &self.prefetch_stream);
        unsafe { self.kernels.launch("ink2_l2_prefetch_paced", &cfg, &mut pa)? };
        Ok(true)
    }

    /// 6 MiB-budgeted L2 weight prefetcher forked strictly across TP=2 PCIe AllReduce waits on SM80/SM86
    /// (where 79/82 SMs and 100% of GDDR6X DRAM sit idle while 2–3 CTAs spin on host-mapped PCIe).
    pub(crate) fn launch_ar_l2_prefetch(&self, ptrs: [(u64, u32); 8]) -> Result<bool> {
        if self.tp_ep.is_none()
            || self.use_l2_prefetch
            || !self.sm.has_cp_async()
            || !env_default_on("LUNATIC_INK_OVERLAP_AR_PREFETCH")
            || ptrs.iter().all(|&(p, s)| p == 0 || s == 0)
        {
            return Ok(false);
        }
        self.ev_fork.record(&self.stream)?;
        self.ev_fork.wait_on(&self.prefetch_stream)?;
        let mut pa = Ink2PrefetchL2Args {
            ptrs: ptrs.map(|x| x.0),
            sizes: ptrs.map(|x| x.1),
        };
        let cfg = LaunchConfig::new([24, 1, 1], [128, 1, 1], &self.prefetch_stream);
        unsafe { self.kernels.launch("ink2_l2_prefetch_paced", &cfg, &mut pa)? };
        Ok(true)
    }

    pub(crate) fn join_l2_prefetch(&self, active: bool) -> Result<()> {
        if active {
            self.ev_join.record(&self.prefetch_stream)?;
            self.ev_join.wait_on(&self.stream)?;
        }
        Ok(())
    }

    pub(crate) fn launch_pdl<A: KernelArgs>(&self, name: &str, grid: [u32; 3], block: [u32; 3], args: &mut A) -> Result<()> {
        let mut cfg = LaunchConfig::new(grid, block, &self.stream);
        cfg.pdl = self.use_pdl;
        unsafe { self.kernels.launch(name, &cfg, args) }
    }

    pub(crate) fn copy_bf16_device(&self, dst: u64, src: u64, n_elems: usize) -> Result<()> {
        if n_elems == 0 || dst == src {
            return Ok(());
        }
        let mut c = Ink2ResidualAddArgs {
            partial_in: src,
            attn_out: 0,
            mlp_out: 0,
            partial_out: dst,
            n_elems: n_elems as i32,
            _pad: 0,
        };
        self.launch("ink2_residual_add_bf16", [(n_elems as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut c)
    }

    /// Save/restore the compact local-state snapshot for an anchor of `tokens` length: the zero-reset
    /// region (`conv` states + `d_mtp_f_rnn`) plus only each local SWA ring's live window
    /// `[tokens - min(tokens, swa + 1), tokens)`. Positions older than the sliding window are never read
    /// again (and the ring's `max_rows + 16` slack keeps prefills/verify from wrapping onto the window),
    /// so this is exact while copying ~a few MiB instead of the entire multi-hundred-MiB arena.
    fn copy_prefix_state(
        &self,
        host: &crate::runtime::HostMappedBuffer,
        capture_taps: bool,
        restore: bool,
        tokens: usize,
    ) -> Result<()> {
        let mut offset = 0usize;
        let copy = |device: u64, bytes: usize, offset: &mut usize| -> Result<()> {
            if bytes == 0 {
                return Ok(());
            }
            debug_assert!(*offset + bytes <= host.len());
            let saved = host.ptr() + *offset as u64;
            let (dst, src) = if restore { (device, saved) } else { (saved, device) };
            crate::runtime::copy_uva_async(dst, src, bytes, &self.stream)?;
            *offset += bytes;
            Ok(())
        };
        copy(self.slot.arena.ptr(), self.slot.reset_zero_bytes, &mut offset)?;

        let t = &self.cfg.text;
        let rb = t.num_key_value_heads * t.head_dim * 2;
        let win = tokens.min(t.sliding_window_size + 1);
        for v in &self.slot.visits {
            if v.cache_mode != 1 {
                continue;
            }
            let w = win.min(v.cache_cap);
            for &ring_ptr in &[v.k_ptr, v.v_ptr] {
                for (tok, n) in ring_window_runs(tokens, w, v.cache_cap) {
                    copy(ring_ptr + (tok * rb) as u64, n * rb, &mut offset)?;
                }
            }
        }
        if let Some(m) = &self.cfg.mtp {
            let m_rb = m.num_key_value_heads * m.head_dim * 2;
            let m_win = tokens.min(m.sliding_window_size + 1);
            for ml in &self.slot.mtp_layers {
                if ml.cache_mode != 1 {
                    continue;
                }
                let w = m_win.min(ml.cache_cap);
                for &ring_ptr in &[ml.k_ptr, ml.v_ptr] {
                    for (tok, n) in ring_window_runs(tokens, w, ml.cache_cap) {
                        copy(ring_ptr + (tok * m_rb) as u64, n * m_rb, &mut offset)?;
                    }
                }
            }
        }
        if capture_taps {
            if let Some(InklingDraft::DFlash2 { model, .. }) = self.mtp.as_ref() {
                for b in model.k_rings.iter().chain(&model.v_rings) {
                    copy(b.ptr(), b.len(), &mut offset)?;
                }
            }
        }
        Ok(())
    }

    fn note_draft_tokens(&mut self, reset_dspark: bool, toks: &[u32]) -> Result<()> {
        match self.mtp.as_mut() {
            Some(InklingDraft::DSpark(mtp)) => {
                if reset_dspark {
                    mtp.reset_shortlist_async(&self.stream)?;
                }
                mtp.note_tokens_async(toks, &self.weights, &self.stream, &self.kernels)
            }
            Some(InklingDraft::DFlash2 { model, .. }) => {
                model.note_tokens_async(&self.stream, &self.kernels, &self.weights.unembed_w, toks)
            }
            None => Ok(()),
        }
    }

    pub fn prefill(&mut self, ids: &[u32], capture_taps: bool) -> Result<u32> {
        self.prefill_with_stats(ids, capture_taps).map(|(token, _)| token)
    }

    fn prefill_with_stats(&mut self, ids: &[u32], capture_taps: bool) -> Result<(u32, usize)> {
        self.prefill_with_stats_ex(ids, capture_taps, None, true, false)
    }

    fn prefill_with_stats_ex(
        &mut self,
        ids: &[u32],
        capture_taps: bool,
        sample_first_seed: Option<u64>,
        save_anchors: bool,
        want_full_logits: bool,
    ) -> Result<(u32, usize)> {
        if ids.is_empty() {
            bail!("prefill requires at least 1 token");
        }
        let vocab_cap = self.cfg.text.vocab_size;
        if let Some(&bad) = ids.iter().find(|&&t| (t as usize) >= vocab_cap) {
            bail!("prefill token id {bad} out of range (vocab_size={vocab_cap})");
        }
        if self.slot.pos + ids.len() > self.slot.ctx_cap {
            bail!("prefill pos {} + len {} exceeds ctx {}", self.slot.pos, ids.len(), self.slot.ctx_cap);
        }
        self.ctx.bind()?;
        let cap_taps = capture_taps && self.mtp.is_some();
        let mut cursor = 0usize;
        let was_at_zero = self.slot.pos == 0;
        if was_at_zero {
            if self.prefix_cache.enabled {
                let (plan_opt, report) = self
                    .prefix_cache
                    .index
                    .plan_restore(ids, cap_taps, true, false);
                self.prefix_cache.last_report = report;
                if let Some(plan) = plan_opt {
                    let cached_len = plan.len;
                    let slot_has_buf = self
                        .prefix_cache
                        .anchor_slots
                        .get(plan.anchor_slot)
                        .is_some_and(Option::is_some);
                    if slot_has_buf {
                        if plan.need_kv_copy {
                            if let Some(bi) = plan.bank_id {
                                self.copy_ink_kv_bank_range(bi, 0, cached_len, true, plan.restore_aux, false)?;
                            }
                        }
                        if let Some(hm) = &self.prefix_cache.anchor_slots[plan.anchor_slot] {
                            self.copy_prefix_state(hm, plan.restore_aux, true, cached_len)?;
                        }
                        self.slot.pos = cached_len;
                        self.prefix_cache.index.commit_restore(&plan, ids);
                        // `local_state_bytes` (MTP local SWA rings + `d_mtp_f_rnn`) is copied from the anchor
                        // unconditionally, but a `has_aux=false` anchor's snapshot is stale — it was saved
                        // while taps were not captured, so the MTP rings never advanced. A degraded
                        // (trunk-only) restore keeps a live aux KV prefix the snapshot does not describe, so
                        // leave `mtp_len` at 0: `eff_cap_taps`/`use_spec` gate on `mtp_len == pos` and stay
                        // off instead of decoding against stale MTP-local state.
                        self.slot.mtp_len = if plan.restore_aux {
                            self.prefix_cache.index.live_aux_kv_tokens().len()
                        } else {
                            0
                        };
                        cursor = cached_len;
                        self.prefix_cache.last_hit = cached_len;
                    } else {
                        self.prefix_cache.index.on_live_reset();
                        self.prefix_cache.last_hit = 0;
                    }
                } else {
                    // Cold miss: reset ONLY live working state; keep all banked KV histories & PinnedBase!
                    self.prefix_cache.index.on_live_reset();
                    self.prefix_cache.last_hit = 0;
                }
            } else {
                self.prefix_cache.last_report = prefix_cache::PrefixReport::disabled(ids.len());
                self.prefix_cache.last_hit = 0;
            }
            let eff_cap_taps = cap_taps && self.slot.mtp_len == self.slot.pos;
            if eff_cap_taps {
                let tail = &ids[ids.len().saturating_sub(8192)..];
                self.note_draft_tokens(true, tail)?;
            }
        } else if cap_taps && self.slot.mtp_len == self.slot.pos {
            let tail = &ids[ids.len().saturating_sub(8192)..];
            self.note_draft_tokens(false, tail)?;
        }

        // Tokens served out of the restored anchor, reported to the caller's prefix telemetry.
        let cached_tokens = cursor;
        let eff_cap_taps = cap_taps && self.slot.mtp_len == self.slot.pos;
        let prompt_end_pos = self
            .prefix_cache
            .hints
            .pre_gen_end
            .filter(|&p| p >= prefix_cache::MIN_ANCHOR_LEN && p >= cursor && p <= ids.len())
            .unwrap_or(ids.len());
        let mut anchor_targets: Vec<(usize, prefix_cache::AnchorKind)> =
            if save_anchors && self.prefix_cache.enabled && was_at_zero && prompt_end_pos >= prefix_cache::MIN_ANCHOR_LEN {
                let max_per = self.prefix_cache.anchor_slots.len().saturating_sub(2).min(6);
                let mut t = self.prefix_cache.hints.plan_prefill_anchors(
                    prompt_end_pos,
                    cursor,
                    1,
                    self.chunk.max(2048),
                    max_per,
                );
                if prompt_end_pos > cursor {
                    t.push((prompt_end_pos, prefix_cache::AnchorKind::PromptEnd));
                }
                t
            } else {
                Vec::new()
            };
        let mut next_anchor_idx = 0usize;

        while cursor < ids.len() {
            cancel::check_single_rank(self.tp_ep.is_some())?;
            let mut step = (ids.len() - cursor).min(self.chunk);
            if let Some(&(tp, _)) = anchor_targets.get(next_anchor_idx) {
                let d = tp.saturating_sub(cursor);
                if d > 0 && d < step {
                    step = d;
                }
            }
            let is_last = cursor + step == ids.len();
            let i32s: Vec<i32> = ids[cursor..cursor + step].iter().map(|&t| t as i32).collect();
            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&i32s), &self.stream)?;
            if step * 4 > 64 * 1024 {
                self.stream.synchronize()?;
            }
            let h = self.cfg.text.hidden_size;
            let mut emb = Ink2EmbedArgs {
                tokens: self.scratch.d_tokens.ptr(),
                embed_w: self.weights.embed_w.ptr(),
                norm_w: self.weights.embed_norm_w.ptr(),
                out: self.scratch.d_partial.ptr(),
                num_tokens: step as i32,
                hidden: h as i32,
                eps: self.cfg.text.rms_norm_eps,
                _pad: 0,
            };
            self.launch("ink2_embed_lookup", [step as u32, 1, 1], [256, 1, 1], &mut emb)?;
            let start_pos = self.slot.pos;
            let greedy_tail_out = if !want_full_logits && is_last && sample_first_seed.is_none() && self.cfg.text.vocab_size > 16384 {
                Some(self.scratch.d_argmax_ids.ptr())
            } else {
                None
            };
            self.forward_post_embed_body_ex(step, start_pos, false, true, false, eff_cap_taps, usize::from(is_last), greedy_tail_out)?;
            self.slot.pos += step;
            let next_cursor = cursor + step;
            if eff_cap_taps {
                if let Some(InklingDraft::DSpark(mtp)) = self.mtp.as_ref() {
                    let next_stop = anchor_targets
                        .get(next_anchor_idx)
                        .map(|&(tp, _)| tp)
                        .unwrap_or(ids.len());
                    let rem_safe = next_stop.saturating_sub(next_cursor).min(ids.len() - next_cursor);
                    let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
                    mtp.commit_taps_prefill(&mut self.slot, &self.scratch.d_captured_taps, step, rem_safe, mx_scr, &self.stream, &self.kernels)?;
                } else {
                    self.commit_df2_taps(step, 0, 0)?;
                    self.slot.mtp_len += step;
                }
            }
            self.prefix_cache
                .index
                .record_live_written(start_pos, &ids[cursor..next_cursor], eff_cap_taps);
            cursor = next_cursor;

            while let Some(&(tp, kind)) = anchor_targets.get(next_anchor_idx) {
                if cursor >= tp {
                    if cursor == tp {
                        let sync_bank = kind == prefix_cache::AnchorKind::PromptEnd;
                        let _ = self.save_inkling_anchor(&ids[..cursor], eff_cap_taps, kind, sync_bank);
                    }
                    next_anchor_idx += 1;
                } else {
                    break;
                }
            }
        }
        anchor_targets.clear();
        if let Some(seed0) = sample_first_seed {
            let seeds = [seed0];
            self.slot.d_sample_seeds.write_async(0, bytemuck::cast_slice(&seeds), &self.stream)?;
            self.launch_sample_rows_gpu(1, self.scratch.d_argmax_ids.ptr())?;
            self.stream.synchronize()?;
            let mut id_bytes = [0u8; 4];
            self.scratch.d_argmax_ids.read(0, &mut id_bytes)?;
            Ok((i32::from_le_bytes(id_bytes) as u32, cached_tokens))
        } else if !want_full_logits && self.cfg.text.vocab_size > 16384 {
            self.stream.synchronize()?;
            let mut id_bytes = [0u8; 4];
            self.scratch.d_argmax_ids.read(0, &mut id_bytes)?;
            Ok((i32::from_le_bytes(id_bytes) as u32, cached_tokens))
        } else {
            Ok((self.argmax_row0()?, cached_tokens))
        }
    }

    fn launch_sample_rows_gpu(&self, rows: usize, out_tok_ptr: u64) -> Result<()> {
        let mut samp = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: out_tok_ptr,
            temp_ptr: self.slot.d_sample_temps.ptr(),
            rng_ptr: self.slot.d_sample_seeds.ptr(),
            rows: rows as i32,
            vocab_size: self.cfg.text.vocab_size as i32,
            unpadded_vocab: self.cfg.text.unpadded_vocab_size as i32,
            num_parts: 0,
        };
        self.launch_pdl("ink2_sample_rows_f32", [rows as u32, 1, 1], [256, 1, 1], &mut samp)
    }

    fn write_slot_sample_cfg(&self, cfg: &CudaSampleCfg) -> Result<()> {
        let row = [cfg.temp, cfg.top_p, cfg.min_p, crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k)];
        let rows = [row; MAX_SPEC_WIDTH];
        self.slot.d_sample_temps.write_async(0, bytemuck::cast_slice(&rows), &self.stream)
    }

    pub(crate) fn launch_argmax_row0(&self) -> Result<()> {
        let v = self.cfg.text.vocab_size;
        let n = self.cfg.text.unpadded_vocab_size;
        let num_parts = 64.min(n.max(1));
        let mut vra = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: self.scratch.d_vocab_pvals.ptr(),
            part_idxs: self.scratch.d_vocab_pidxs.ptr(),
            out_tok: self.scratch.d_argmax_ids.ptr(),
            temp_ptr: 0,
            rng_ptr: 0,
            rows: 1,
            vocab_size: v as i32,
            unpadded_vocab: n as i32,
            num_parts: num_parts as i32,
        };
        self.launch("ink2_argmax_stage1", [1, num_parts as u32, 1], [256, 1, 1], &mut vra)?;
        self.launch("ink2_argmax_stage2", [1, 1, 1], [64, 1, 1], &mut vra)
    }

    pub(crate) fn argmax_row0(&self) -> Result<u32> {
        self.launch_argmax_row0()?;
        self.stream.synchronize()?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax_ids.read(0, &mut id_bytes)?;
        Ok(i32::from_le_bytes(id_bytes) as u32)
    }

    fn decode_m1_device_body(&self) -> Result<()> {
        let h = self.cfg.text.hidden_size;
        let mut emb = Ink2EmbedArgs {
            tokens: self.scratch.d_tokens.ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: 1,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [1, 1, 1], [256, 1, 1], &mut emb)?;
        if self.cfg.text.vocab_size > 16384 {
            self.forward_post_embed_body_ex(1, 0, true, true, false, false, 1, Some(self.scratch.d_argmax_ids.ptr()))
        } else {
            self.forward_post_embed_body(1, 0, true, true, false, false, 1)?;
            self.launch_argmax_row0()
        }
    }

    fn decode_m1_taps_device_body(&self) -> Result<()> {
        let h = self.cfg.text.hidden_size;
        let mut emb = Ink2EmbedArgs {
            tokens: self.slot.draft_toks_ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: 1,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [1, 1, 1], [256, 1, 1], &mut emb)?;
        if self.cfg.text.vocab_size > 16384 {
            self.forward_post_embed_body_ex(1, 0, true, true, false, true, 1, Some(self.scratch.d_argmax_ids.ptr()))?;
        } else {
            self.forward_post_embed_body(1, 0, true, true, false, true, 1)?;
            self.launch_argmax_row0()?;
        }
        if let Some(InklingDraft::DSpark(mtp)) = self.mtp.as_ref() {
            let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
            mtp.commit_taps_device_body(&self.slot, &self.scratch.d_captured_taps, 1, true, mx_scr, &self.stream, &self.kernels)?;
        } else {
            self.commit_df2_taps(1, self.slot.mtp_pos_ptr(), 0)?;
        }
        Ok(())
    }

    fn step_m1_taps(&mut self, tok: u32) -> Result<u32> {
        let hdr = [self.slot.pos as i32, self.slot.mtp_len as i32, tok as i32];
        self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&hdr), &self.stream)?;
        if let Some(exec) = self.slot.graph_decode_m1_taps.as_ref() {
            exec.launch(&self.stream)?;
        } else if !self.slot.decode_m1_taps_warmed {
            self.decode_m1_taps_device_body()?;
            self.slot.decode_m1_taps_warmed = true;
        } else {
            self.slot.graph_decode_m1_taps = try_capture_graph(&self.stream, || self.decode_m1_taps_device_body())?;
        }
        self.slot.pos += 1;
        if self.tracks_draft_position() {
            self.slot.mtp_len += 1;
        }
        self.stream.synchronize()?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax_ids.read(0, &mut id_bytes)?;
        Ok(i32::from_le_bytes(id_bytes) as u32)
    }

    fn decode_m1_sample_device_body(&self) -> Result<()> {
        let h = self.cfg.text.hidden_size;
        let mut emb = Ink2EmbedArgs {
            tokens: self.scratch.d_tokens.ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: 1,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [1, 1, 1], [256, 1, 1], &mut emb)?;
        self.forward_post_embed_body(1, 0, true, true, false, false, 1)?;
        self.launch_sample_rows_gpu(1, self.scratch.d_argmax_ids.ptr())
    }

    fn decode_m1_taps_sample_device_body(&self) -> Result<()> {
        let h = self.cfg.text.hidden_size;
        let mut emb = Ink2EmbedArgs {
            tokens: self.slot.draft_toks_ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: 1,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [1, 1, 1], [256, 1, 1], &mut emb)?;
        self.forward_post_embed_body(1, 0, true, true, false, true, 1)?;
        self.launch_sample_rows_gpu(1, self.scratch.d_argmax_ids.ptr())?;
        if let Some(InklingDraft::DSpark(mtp)) = self.mtp.as_ref() {
            let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
            mtp.commit_taps_device_body(&self.slot, &self.scratch.d_captured_taps, 1, true, mx_scr, &self.stream, &self.kernels)?;
        } else {
            self.commit_df2_taps(1, self.slot.mtp_pos_ptr(), 0)?;
        }
        Ok(())
    }

    fn step_m1_taps_sampled(&mut self, tok: u32, seed: u64) -> Result<u32> {
        let hdr = [self.slot.pos as i32, self.slot.mtp_len as i32, tok as i32];
        self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&hdr), &self.stream)?;
        let seeds = [seed];
        self.slot.d_sample_seeds.write_async(0, bytemuck::cast_slice(&seeds), &self.stream)?;
        if let Some(exec) = self.slot.graph_decode_m1_taps_sample.as_ref() {
            exec.launch(&self.stream)?;
        } else if !self.slot.decode_m1_taps_sample_warmed {
            self.decode_m1_taps_sample_device_body()?;
            self.slot.decode_m1_taps_sample_warmed = true;
        } else {
            self.slot.graph_decode_m1_taps_sample = try_capture_graph(&self.stream, || self.decode_m1_taps_sample_device_body())?;
        }
        self.slot.pos += 1;
        if self.tracks_draft_position() {
            self.slot.mtp_len += 1;
        }
        self.stream.synchronize()?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax_ids.read(0, &mut id_bytes)?;
        Ok(i32::from_le_bytes(id_bytes) as u32)
    }

    fn step_m1_sampled_gpu(&mut self, tok: u32, pos: usize, seed: u64) -> Result<u32> {
        if (tok as usize) >= self.cfg.text.vocab_size {
            bail!("step_m1_sampled token id {tok} out of range (vocab_size={})", self.cfg.text.vocab_size);
        }
        if pos + 1 > self.slot.ctx_cap {
            bail!("step_m1_sampled pos {pos} + 1 exceeds ctx {}", self.slot.ctx_cap);
        }
        if pos == 0 {
            self.prefix_cache.index.on_live_reset();
        }
        self.ctx.bind()?;
        let tok_i32 = tok as i32;
        let pos_i32 = pos as i32;
        let seeds = [seed];
        self.scratch.d_tokens.write_async(0, &tok_i32.to_le_bytes(), &self.stream)?;
        self.slot.d_round_io.write_async(0, &pos_i32.to_le_bytes(), &self.stream)?;
        self.slot.d_sample_seeds.write_async(0, bytemuck::cast_slice(&seeds), &self.stream)?;
        if let Some(exec) = self.slot.graph_decode_m1_sample.as_ref() {
            exec.launch(&self.stream)?;
        } else if !self.slot.decode_m1_sample_warmed {
            self.decode_m1_sample_device_body()?;
            self.slot.decode_m1_sample_warmed = true;
        } else {
            self.slot.graph_decode_m1_sample = try_capture_graph(&self.stream, || self.decode_m1_sample_device_body())?;
        }
        self.slot.pos = pos + 1;
        self.stream.synchronize()?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax_ids.read(0, &mut id_bytes)?;
        Ok(i32::from_le_bytes(id_bytes) as u32)
    }
    /// CUDA-graphed single-token greedy decode step (`m = 1`).
    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        if (tok as usize) >= self.cfg.text.vocab_size {
            bail!("step_m1 token id {tok} out of range (vocab_size={})", self.cfg.text.vocab_size);
        }
        if pos + 1 > self.slot.ctx_cap {
            bail!("step_m1 pos {pos} + 1 exceeds ctx {}", self.slot.ctx_cap);
        }
        if pos == 0 {
            self.prefix_cache.index.on_live_reset();
        }
        self.ctx.bind()?;
        let tok_i32 = tok as i32;
        let pos_i32 = pos as i32;
        self.scratch.d_tokens.write_async(0, &tok_i32.to_le_bytes(), &self.stream)?;
        self.slot.d_round_io.write_async(0, &pos_i32.to_le_bytes(), &self.stream)?;

        if let Some(exec) = self.slot.graph_decode_m1.as_ref() {
            exec.launch(&self.stream)?;
        } else if !self.slot.decode_m1_warmed {
            self.decode_m1_device_body()?;
            self.slot.decode_m1_warmed = true;
        } else {
            let captured = try_capture_graph(&self.stream, || self.decode_m1_device_body())?;
            self.slot.graph_decode_m1 = captured;
        }
        self.slot.pos = pos + 1;
        self.stream.synchronize()?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax_ids.read(0, &mut id_bytes)?;
        Ok(i32::from_le_bytes(id_bytes) as u32)
    }

    /// Teacher-forced 1-token step returning `(argmax, softcapped_logits[..unpadded_vocab_size])`.
    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        let cap_taps = self.mtp.is_some() && self.slot.mtp_len == pos;
        self.step_logits_inner(tok, pos, cap_taps)
    }

    pub fn debug_read_captured_taps(&self, row: usize) -> Result<Vec<Vec<f32>>> {
        let h = self.cfg.text.hidden_size;
        let mut out = Vec::with_capacity(self.scratch.d_captured_taps.len());
        for buf in &self.scratch.d_captured_taps {
            let mut raw = vec![0u8; h * 2];
            buf.read(row * h * 2, &mut raw)?;
            let v: Vec<f32> = raw
                .chunks_exact(2)
                .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
                .collect();
            out.push(v);
        }
        Ok(out)
    }

    /// Single-pass evaluation returning `(softcapped_final_logits[..unpadded_vocab_size], cached_tokens)`.
    pub fn eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        if ids.is_empty() {
            bail!("empty prompt");
        }
        self.reset()?;
        // Populate MTP taps during `/v1/decisions` / `/v1/systemone` prefill whenever MTP is loaded
        // so decision calls share the exact same prefix cache pool as speculative chat requests,
        // without saving ephemeral per-question suffixes as new conversation banks!
        let cap_taps = self.mtp.is_some();
        let (_, hit) = self.prefill_with_stats_ex(ids, cap_taps, None, false, true)?;
        let unpad = self.cfg.text.unpadded_vocab_size;
        let mut raw = vec![0u8; unpad * 4];
        self.scratch.read_logits(&mut raw)?;
        let logits: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((logits, hit))
    }

    /// Segmented read-only multi-question decision batching for `/v1/decisions` and `/v1/systemone`.
    /// Evaluates `prefix` once, then packs independent `suffixes` into shared trunk passes while
    /// keeping `[0..prefix.len())` KV + short-conv caches strictly read-only and isolating every segment.
    pub fn eval_logits_batch(
        &mut self,
        prefix: &[u32],
        suffixes: &[&[u32]],
    ) -> Result<(Vec<Vec<f32>>, usize)> {
        if suffixes.is_empty() {
            return Ok((Vec::new(), 0));
        }
        if suffixes.iter().any(|s| s.is_empty()) {
            bail!("empty suffix in eval_logits_batch");
        }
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
        let t_cfg = self.cfg.text.clone();
        if t_cfg.head_dim != 128
            || t_cfg.d_rel > 16
            || prefix.is_empty()
            || suffixes.len() == 1
        {
            return seq_fallback(self);
        }
        let pos0 = prefix.len();
        let vocab_cap = t_cfg.vocab_size;
        for suf in suffixes {
            if pos0 + suf.len() > self.slot.ctx_cap {
                bail!("prompt len {} exceeds ctx {}", pos0 + suf.len(), self.slot.ctx_cap);
            }
            if let Some(&bad) = suf.iter().find(|&&t| (t as usize) >= vocab_cap) {
                bail!("prompt token id {bad} out of range (vocab_size={vocab_cap})");
            }
        }
        // SWA ring disjointness: live prefix window occupies `[pos0 - sliding_window_size .. pos0)` mod `ring_cap`.
        let ring_cap = self
            .slot
            .visits
            .iter()
            .filter(|v| (v.cache_mode & 1) != 0)
            .map(|v| v.cache_cap)
            .min()
            .unwrap_or(self.slot.ctx_cap);
        let swa_free = ring_cap.saturating_sub(t_cfg.sliding_window_size);
        let glob_free = self.slot.ctx_cap.saturating_sub(pos0);
        let eff_cap = self.chunk.min(swa_free).min(glob_free);
        if eff_cap == 0 {
            return seq_fallback(self);
        }

        // 1. Prime `prefix` once at `[0..pos0)` (ephemerally so warm chat banks are never evicted).
        let prefix_hit = if self.slot.pos == pos0
            && self.prefix_cache.index.live_kv_tokens().len() >= pos0
            && self.prefix_cache.index.live_kv_tokens()[..pos0] == *prefix
        {
            pos0
        } else {
            self.reset()?;
            let (_, hit) = self.prefill_with_stats_ex(prefix, self.mtp.is_some(), None, false, false)?;
            let aux_ok = self.mtp.is_some() && self.slot.mtp_len == self.slot.pos;
            let _ = self.save_inkling_anchor_ephemeral(prefix, aux_ok);
            hit
        };
        // Record that segmented suffix writes overwrite slots `[pos0..)` without touching `[0..pos0)`.
        self.prefix_cache.index.record_live_written(pos0, &[], false);

        let h = t_cfg.hidden_size;
        let unpad = t_cfg.unpadded_vocab_size;
        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut pending: Vec<usize> = (0..suffixes.len()).collect();
        let mut total_cached = prefix_hit;
        let mut oversized: Vec<usize> = Vec::new();
        pending.retain(|&i| {
            if suffixes[i].len() > eff_cap {
                oversized.push(i);
                false
            } else {
                true
            }
        });

        self.ctx.bind()?;
        let max_segs = 256usize;
        let d_seg_frame = DeviceBuffer::alloc(&self.ctx, (4 + eff_cap + 2 * max_segs) * 4)?;
        let mut cursor = 0usize;
        while cursor < pending.len() {
            let mut batch: Vec<usize> = Vec::new();
            let mut sub_n = 0usize;
            while cursor < pending.len() && batch.len() < max_segs {
                let idx = pending[cursor];
                let slen = suffixes[idx].len();
                if !batch.is_empty() && sub_n + slen > eff_cap {
                    break;
                }
                batch.push(idx);
                sub_n += slen;
                cursor += 1;
            }
            if batch.len() == 1 {
                oversized.push(batch[0]);
                continue;
            }

            let n_segs = batch.len();
            let mut toks_i32 = Vec::with_capacity(sub_n);
            let stab = 4 + sub_n;
            let mut frame = vec![0i32; stab + 2 * n_segs];
            frame[0] = pos0 as i32;
            frame[1] = stab as i32;
            let mut seg_off = 0usize;
            let mut max_seg_len = 0usize;
            let mut last_rows = Vec::with_capacity(n_segs);
            for (s, &idx) in batch.iter().enumerate() {
                let suf = suffixes[idx];
                for (lt, &t) in suf.iter().enumerate() {
                    toks_i32.push(t as i32);
                    frame[4 + seg_off + lt] = lt as i32;
                }
                frame[stab + 2 * s] = seg_off as i32;
                frame[stab + 2 * s + 1] = suf.len() as i32;
                last_rows.push(seg_off + suf.len() - 1);
                max_seg_len = max_seg_len.max(suf.len());
                seg_off += suf.len();
            }

            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&toks_i32), &self.stream)?;
            d_seg_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;
            let mut emb = Ink2EmbedArgs {
                tokens: self.scratch.d_tokens.ptr(),
                embed_w: self.weights.embed_w.ptr(),
                norm_w: self.weights.embed_norm_w.ptr(),
                out: self.scratch.d_partial.ptr(),
                num_tokens: sub_n as i32,
                hidden: h as i32,
                eps: t_cfg.rms_norm_eps,
                _pad: 0,
            };
            self.launch("ink2_embed_lookup", [sub_n as u32, 1, 1], [256, 1, 1], &mut emb)?;
            self.forward_post_embed_mode(
                sub_n,
                pos0,
                false,
                false,
                false,
                false,
                0,
                None,
                BatchMode::SegmentedDecision {
                    n_segs,
                    max_seg_len,
                    seg_frame_ptr: d_seg_frame.ptr(),
                },
            )?;

            // Project each segment's final normalized row from `d_q_src` through `unembed_w` + softcap.
            let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
            let mut raw = vec![0u8; unpad * 4];
            for (&idx, &row) in batch.iter().zip(&last_rows) {
                let row_ptr = self.scratch.d_q_src.ptr() + (row * h * 2) as u64;
                let fused_softcap = self.weights.unembed_w.as_ref().gemm_softcap_f32_ex_split(
                    &self.kernels,
                    &self.stream,
                    row_ptr,
                    self.scratch.d_logits.ptr(),
                    1,
                    t_cfg.vocab_size,
                    h,
                    t_cfg.final_logit_softcapping,
                    unpad,
                    mx_scr,
                    Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())),
                )?;
                if !fused_softcap {
                    let mut sc_args = Ink2SoftcapLogitsArgs {
                        raw_logits: self.scratch.d_logits.ptr(),
                        out_logits: self.scratch.d_logits.ptr(),
                        tokens: 1,
                        vocab_size: t_cfg.vocab_size as i32,
                        unpadded_vocab: unpad as i32,
                        input_is_bf16: 0,
                        softcap: t_cfg.final_logit_softcapping,
                        _pad: 0,
                    };
                    self.launch(
                        "ink2_softcap_logits",
                        [(t_cfg.vocab_size as u32).div_ceil(256), 1, 1],
                        [256, 1, 1],
                        &mut sc_args,
                    )?;
                }
                self.stream.synchronize()?;
                self.scratch.read_logits(&mut raw)?;
                let logits: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                results[idx] = Some(logits);
            }
            if total_cached == prefix_hit && n_segs > 1 {
                total_cached += (n_segs - 1) * pos0;
            } else {
                total_cached += n_segs * pos0;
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

        let out = results
            .into_iter()
            .map(|r| r.expect("every suffix produced logits"))
            .collect();
        Ok((out, total_cached))
    }

    /// Multimodal chunked prefill for Inkling-2-Mini: text tokens go through `ink2_embed_lookup`
    /// Multimodal chunked prefill for Inkling-2-Mini: text tokens go through `ink2_embed_lookup`
    /// (with `token_embd_norm`), while projected `inkling2v` image embeddings bypass `token_embd_norm`
    /// and are spliced directly into `d_partial` as BF16.
    pub fn prefill_mm(
        &mut self,
        segs: &[model::vision::InputSegment<'_>],
        want_full_logits: bool,
    ) -> Result<(u32, usize)> {
        let h = self.cfg.text.hidden_size;
        let vocab_cap = self.cfg.text.vocab_size;
        let mut all_toks: Vec<u32> = Vec::new();
        let mut img_spans: Vec<(usize, &model::vision::EncodedImage)> = Vec::new();
        for seg in segs {
            match seg {
                model::vision::InputSegment::Text(ids) => {
                    if let Some(&bad) = ids.iter().find(|&&t| (t as usize) >= vocab_cap) {
                        bail!("prompt token id {bad} out of range (vocab_size={vocab_cap})");
                    }
                    all_toks.extend_from_slice(ids);
                }
                model::vision::InputSegment::Image(img) => {
                    if img.embds.len() != img.n_tokens * h {
                        bail!("inkling2 image embd dim mismatch: {} vs {}*{h}", img.embds.len(), img.n_tokens);
                    }
                    img_spans.push((all_toks.len(), *img));
                    all_toks.resize(all_toks.len() + img.n_tokens, 0);
                }
            }
        }
        let total = all_toks.len();
        if total == 0 {
            bail!("empty multimodal prompt");
        }
        if total > self.slot.ctx_cap {
            bail!("multimodal prompt len {total} exceeds ctx {}", self.slot.ctx_cap);
        }

        self.reset()?;
        self.prefix_cache.index.on_live_reset();
        self.ctx.bind()?;

        let mut cursor = 0usize;
        while cursor < total {
            let step = (total - cursor).min(self.chunk);
            let is_last = cursor + step == total;
            let i32s: Vec<i32> = all_toks[cursor..cursor + step].iter().map(|&t| t as i32).collect();
            self.scratch.d_tokens.write_async(0, bytemuck::cast_slice(&i32s), &self.stream)?;
            if step * 4 > 64 * 1024 {
                self.stream.synchronize()?;
            }
            let mut emb = Ink2EmbedArgs {
                tokens: self.scratch.d_tokens.ptr(),
                embed_w: self.weights.embed_w.ptr(),
                norm_w: self.weights.embed_norm_w.ptr(),
                out: self.scratch.d_partial.ptr(),
                num_tokens: step as i32,
                hidden: h as i32,
                eps: self.cfg.text.rms_norm_eps,
                _pad: 0,
            };
            self.launch("ink2_embed_lookup", [step as u32, 1, 1], [256, 1, 1], &mut emb)?;

            // Overlay any intersecting image spans directly into d_partial as BF16 (bypassing token_embd_norm!)
            let mut synced = false;
            for &(s0, img) in &img_spans {
                let s1 = s0 + img.n_tokens;
                let lo = s0.max(cursor);
                let hi = s1.min(cursor + step);
                if lo < hi {
                    if !synced {
                        self.stream.synchronize()?;
                        synced = true;
                    }
                    let src_lo = (lo - s0) * h;
                    let src_hi = (hi - s0) * h;
                    let bf16s: Vec<u16> = img.embds[src_lo..src_hi]
                        .iter()
                        .map(|&v| half::bf16::from_f32(v).to_bits())
                        .collect();
                    let dst_byte = (lo - cursor) * h * 2;
                    self.scratch.d_partial.write(dst_byte, bytemuck::cast_slice(&bf16s))?;
                }
            }

            let start_pos = self.slot.pos;
            let greedy_tail_out = if is_last && !want_full_logits && self.cfg.text.vocab_size > 16384 {
                Some(self.scratch.d_argmax_ids.ptr())
            } else {
                None
            };
            self.forward_post_embed_body_ex(step, start_pos, false, true, false, false, usize::from(is_last), greedy_tail_out)?;
            self.slot.pos += step;
            cursor += step;
        }
        let next_tok = if !want_full_logits && self.cfg.text.vocab_size > 16384 {
            self.stream.synchronize()?;
            let mut id_bytes = [0u8; 4];
            self.scratch.d_argmax_ids.read(0, &mut id_bytes)?;
            i32::from_le_bytes(id_bytes) as u32
        } else {
            self.argmax_row0()?
        };
        Ok((next_tok, total))
    }

    pub fn eval_logits_mm(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        let _ = self.prefill_mm(segs, true)?;
        let unpad = self.cfg.text.unpadded_vocab_size;
        let mut raw = vec![0u8; unpad * 4];
        self.scratch.read_logits(&mut raw)?;
        let logits: Vec<f32> = raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        Ok((logits, 0))
    }

    pub fn generate_stream_mm(
        &mut self,
        segs: &[model::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        let mut stats = CudaSpecStats::default();
        if max_new == 0 {
            return Ok((Vec::new(), stats));
        }
        let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
        let sampling = sample.filter(|(sc, _)| !sc.is_greedy());
        let greedy = sampling.is_none();
        let gpu_sample = sampling.is_some() && !has_pp && self.tp_ep.is_none();
        let mut rng = sample.map_or(1u64, |(_, seed)| seed.max(1));
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.cfg.text.unpadded_vocab_size,
        );

        let t_pre = std::time::Instant::now();
        let mut anchor = if greedy {
            self.prefill_mm(segs, false)?.0
        } else {
            let (mut logits, _) = self.eval_logits_mm(segs)?;
            if let Some((sc, _)) = sampling.filter(|_| gpu_sample) {
                self.write_slot_sample_cfg(sc)?;
            }
            sample_host_logits_with_presence(&mut logits, sample.unwrap().0, &mut rng, &pp)
        };
        pp.record(anchor);
        stats.prefill_secs = t_pre.elapsed().as_secs_f64();

        let mut out = Vec::with_capacity(max_new);
        out.push(anchor);
        if !sink(anchor) || out.len() >= max_new || self.slot.pos >= self.slot.ctx_cap {
            return Ok((out, stats));
        }

        while out.len() < max_new && self.slot.pos < self.slot.ctx_cap {
            let pos = self.slot.pos;
            let tv = std::time::Instant::now();
            let tok = if greedy {
                self.step_m1(anchor, pos)?
            } else if let Some((_, base_seed)) = sampling.filter(|_| gpu_sample) {
                self.step_m1_sampled_gpu(anchor, pos, crate::host::inkling_sample_seed(base_seed, out.len()))?
            } else {
                let (_, mut logits) = self.step_logits_inner(anchor, pos, false)?;
                sample_host_logits_with_presence(&mut logits, sample.unwrap().0, &mut rng, &pp)
            };
            pp.record(tok);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            out.push(tok);
            if !sink(tok) {
                break;
            }
            anchor = tok;
        }
        Ok((out, stats))
    }

    fn step_logits_inner(&mut self, tok: u32, pos: usize, capture_taps: bool) -> Result<(u32, Vec<f32>)> {
        if (tok as usize) >= self.cfg.text.vocab_size {
            bail!("step_logits token id {tok} out of range (vocab_size={})", self.cfg.text.vocab_size);
        }
        if pos + 1 > self.slot.ctx_cap {
            bail!("step_logits pos {pos} + 1 exceeds ctx {}", self.slot.ctx_cap);
        }
        if pos == 0 {
            self.prefix_cache.index.on_live_reset();
        }
        self.ctx.bind()?;
        let tok_i32 = tok as i32;
        let pos_i32 = pos as i32;
        self.scratch.d_tokens.write_async(0, &tok_i32.to_le_bytes(), &self.stream)?;
        self.slot.d_round_io.write_async(0, &pos_i32.to_le_bytes(), &self.stream)?;
        let cap_taps = capture_taps && self.mtp.is_some() && self.slot.mtp_len == pos;
        let h = self.cfg.text.hidden_size;
        let mut emb = Ink2EmbedArgs {
            tokens: self.scratch.d_tokens.ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: 1,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [1, 1, 1], [256, 1, 1], &mut emb)?;
        self.forward_post_embed_body(1, pos, true, true, false, cap_taps, 1)?;
        self.slot.pos = pos + 1;
        if cap_taps {
            if let Some(InklingDraft::DSpark(mtp)) = self.mtp.as_ref() {
                let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
                mtp.commit_taps(&mut self.slot, &self.scratch.d_captured_taps, 1, mx_scr, &self.stream, &self.kernels)?;
            } else {
                self.commit_df2_taps(1, 0, 0)?;
                self.slot.mtp_len += 1;
            }
        }
        self.prefix_cache
            .index
            .record_live_written(pos, &[tok], cap_taps);
        let pred = self.argmax_row0()?;
        let unpad = self.cfg.text.unpadded_vocab_size;
        let mut raw = vec![0u8; unpad * 4];
        self.scratch.read_logits(&mut raw)?;
        let logits: Vec<f32> = raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Ok((pred, logits))
    }

    pub fn perturb_mtp_for_test(&mut self, favored: &[u32]) -> Result<()> {
        self.stream.synchronize()?;
        self.slot.graph_spec_round = None;
        self.slot.graph_propose = None;
        self.slot.graph_round_w = std::array::from_fn(|_| None);
        self.slot.graph_round_w_sample = std::array::from_fn(|_| None);
        self.slot.spec_round_warmed = false;
        self.slot.propose_warmed = false;
        self.slot.round_w_warmed = [false; MAX_SPEC_WIDTH];
        self.slot.round_w_sample_warmed = [false; MAX_SPEC_WIDTH];
        self.clear_prefix_cache();
        if let Some(InklingDraft::DSpark(mtp)) = self.mtp.as_mut() {
            mtp.perturb_for_test(&self.ctx, favored)?;
        }
        Ok(())
    }

    /// Test helper: run `bs = 8` verify rounds with caller-supplied draft continuations (`corrupt_every = 0` -> full 7/7 accepts;
    /// `corrupt_every = 3` -> partial `k = 2` rollback every round) to prove exact ShortConv & KV rollback on identical `m = 8` cuBLAS tiles.
    pub fn generate_scripted_bs8_for_test(
        &mut self,
        ids: &[u32],
        max_new: usize,
        truth: &[u32],
        corrupt_every: usize,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        if !self.has_mtp() {
            bail!("generate_scripted_bs8_for_test requires MTP loaded (load_mtp = true)");
        }
        let mut stats = CudaSpecStats::default();
        let mut anchor = self.prefill(ids, self.mtp.is_some())?;
        let mut out = vec![anchor];
        let bs = self.cfg.mtp.as_ref().map_or(8, |m| m.block_size);
        let gamma = bs - 1;

        while out.len() + 1 < max_new && self.slot.pos + bs <= self.slot.ctx_cap {
            self.ctx.bind()?;
            let mut blk = vec![anchor as i32; bs];
            for j in 0..gamma {
                let idx = out.len() + j;
                let mut cand = truth.get(idx).copied().unwrap_or(0);
                if corrupt_every > 0 && (j + 1) % corrupt_every == 0 {
                    cand = (cand + 1) % (self.cfg.text.unpadded_vocab_size as u32);
                }
                blk[1 + j] = cand as i32;
            }
            let mut upload_hdr = Vec::with_capacity(2 + bs);
            upload_hdr.push(self.slot.pos as i32);
            upload_hdr.push(self.slot.mtp_len as i32);
            upload_hdr.extend_from_slice(&blk);
            self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&upload_hdr), &self.stream)?;

            if let Some(exec) = self.slot.graph_verify_w[3].as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.slot.verify_warmed[3] {
                self.verify_bs_device_body(bs, bs)?;
                self.slot.verify_warmed[3] = true;
            } else {
                self.slot.graph_verify_w[3] = try_capture_graph(&self.stream, || self.verify_bs_device_body(bs, bs))?;
            }
            self.stream.synchronize()?;

            let mut raw_ids = vec![0u8; bs * 4];
            self.slot.d_round_io.read(8 + bs.max(MAX_SPEC_WIDTH) * 4, &mut raw_ids)?;
            let preds: Vec<u32> = raw_ids.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32).collect();

            stats.rounds += 1;
            stats.drafted += gamma;
            let mut n_acc = 0usize;
            for j in 0..gamma {
                if preds[j] == blk[1 + j] as u32 {
                    n_acc += 1;
                } else {
                    break;
                }
            }
            stats.accepted += n_acc;

            let mut emitted = 0usize;
            let mut done = false;
            for j in 0..n_acc {
                out.push(blk[1 + j] as u32);
                emitted += 1;
                if out.len() >= max_new {
                    done = true;
                    break;
                }
            }
            if !done {
                let bonus = preds[n_acc];
                out.push(bonus);
                emitted += 1;
                anchor = bonus;
                if out.len() >= max_new {
                    done = true;
                }
            }
            self.commit_verify_round(emitted)?;
            if done {
                break;
            }
        }
        while out.len() < max_new && self.slot.pos < self.slot.ctx_cap {
            anchor = self.step_m1_taps(anchor)?;
            out.push(anchor);
        }
        Ok((out, stats))
    }

    fn verify_bs_device_body(&self, width: usize, max_bs: usize) -> Result<()> {
        self.verify_bs_device_body_ex(width, max_bs, false)
    }

    fn verify_bs_device_body_ex(&self, width: usize, max_bs: usize, sampled: bool) -> Result<()> {
        let h = self.cfg.text.hidden_size;
        let v = self.cfg.text.vocab_size;
        let n_unpad = self.cfg.text.unpadded_vocab_size;
        let num_parts = 64.min(n_unpad.max(1));
        let mut emb = Ink2EmbedArgs {
            tokens: self.slot.draft_toks_ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: width as i32,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [width as u32, 1, 1], [256, 1, 1], &mut emb)?;
        if sampled {
            self.forward_post_embed_body(width, 0, true, false, true, true, width)?;
            return self.launch_sample_rows_gpu(width, self.slot.spec_argmax_ptr(max_bs));
        }
        if v > 16384 && width <= MAX_SPEC_WIDTH {
            return self.forward_post_embed_body_ex(
                width,
                0,
                true,
                false,
                true,
                true,
                width,
                Some(self.slot.spec_argmax_ptr(max_bs)),
            );
        }
        self.forward_post_embed_body(width, 0, true, false, true, true, width)?;
        let mut vra = Ink2VocabRedArgs {
            logits: self.scratch.d_logits.ptr(),
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: self.scratch.d_vocab_pvals.ptr(),
            part_idxs: self.scratch.d_vocab_pidxs.ptr(),
            out_tok: self.slot.spec_argmax_ptr(max_bs),
            temp_ptr: 0,
            rng_ptr: 0,
            rows: width as i32,
            vocab_size: v as i32,
            unpadded_vocab: n_unpad as i32,
            num_parts: num_parts as i32,
        };
        self.launch("ink2_argmax_stage1", [width as u32, num_parts as u32, 1], [256, 1, 1], &mut vra)?;
        self.launch("ink2_argmax_stage2", [width as u32, 1, 1], [64, 1, 1], &mut vra)
    }

    /// Verify body for the sampled (`temp > 0`) speculative path: full-vocab
    /// softcapped logits in `d_logits` (no sharded argmax reduce), no on-device
    /// accept kernel — acceptance is decided host-side via rejection sampling.
    fn verify_bs_device_body_sampled(&self, width: usize) -> Result<()> {
        let h = self.cfg.text.hidden_size;
        let mut emb = Ink2EmbedArgs {
            tokens: self.slot.draft_toks_ptr(),
            embed_w: self.weights.embed_w.ptr(),
            norm_w: self.weights.embed_norm_w.ptr(),
            out: self.scratch.d_partial.ptr(),
            num_tokens: width as i32,
            hidden: h as i32,
            eps: self.cfg.text.rms_norm_eps,
            _pad: 0,
        };
        self.launch("ink2_embed_lookup", [width as u32, 1, 1], [256, 1, 1], &mut emb)?;
        self.forward_post_embed_body_ex(width, 0, true, false, true, true, width, None)
    }

    fn sampled_verify_round_body(&self, width: usize) -> Result<()> {
        self.verify_bs_device_body_sampled(width)
    }

    fn tracks_draft_position(&self) -> bool {
        match &self.mtp {
            Some(InklingDraft::DFlash2 { .. }) => true,
            Some(InklingDraft::DSpark(_)) => !self.slot.mtp_layers.is_empty(),
            None => false,
        }
    }

    fn commit_df2_taps(&self, rows: usize, d_pos: u64, d_count: u64) -> Result<()> {
        let Some(InklingDraft::DFlash2 { model, packed_taps }) = &self.mtp else {
            return Ok(());
        };
        let keep = rows.min(model.cfg.sliding_window);
        let skip = rows - keep;
        let h = model.cfg.hidden_size;
        let n_taps = model.cfg.target_layer_ids.len();
        let mut pack = Ink2MtpMixArgs {
            out: packed_taps.ptr(),
            tokens: keep as i32,
            num_taps: n_taps as i32,
            hidden: h as i32,
            ..Default::default()
        };
        for (dst, src) in pack.taps.iter_mut().zip(&self.scratch.d_captured_taps) {
            *dst = src.ptr() + (skip * h * 2) as u64;
        }
        self.launch_pdl("ink2_df2_pack_taps", [keep as u32, n_taps as u32, 1], [256, 1, 1], &mut pack)?;
        model.commit_ctx_async(
            &self.stream,
            &self.kernels,
            packed_taps.ptr(),
            keep,
            self.slot.mtp_len + skip,
            d_pos,
            d_count,
            None,
        )
    }

    fn propose_only_device_body(&self) -> Result<()> {
        match self.mtp.as_ref().unwrap() {
            InklingDraft::DSpark(mtp) => mtp.propose_device_body(
                &self.slot,
                &self.weights,
                self.cfg.text.rms_norm_eps,
                &self.stream,
                &self.kernels,
            ),
            InklingDraft::DFlash2 { model, .. } => model.propose_block8_batch_async(
                &self.stream,
                &self.kernels,
                self.weights.embed_w.ptr(),
                &self.weights.unembed_w,
                1,
                self.slot.pos_ptr(),
                self.slot.draft_toks_ptr(),
                0,
                self.slot.draft_toks_ptr(),
                self.slot.draft_confs_ptr(model.cfg.block_size),
                Some((self.weights.embed_norm_w.ptr(), self.cfg.text.rms_norm_eps)),
                None,
            ),
        }
    }

    fn spec_round_device_body(&self, bs: usize) -> Result<()> {
        self.propose_only_device_body()?;
        self.verify_bs_device_body(bs, bs)
    }

    fn pipelined_spec_round_body(&self, width: usize, bs: usize, sampled: bool) -> Result<()> {
        let io_cap = bs.max(MAX_SPEC_WIDTH);
        self.verify_bs_device_body_ex(width, io_cap, sampled)?;
        let mut sa = Ink2SpecAcceptArgs {
            round_io: self.slot.d_round_io.ptr(),
            bs: io_cap as i32,
            width: width as i32,
        };
        self.launch_pdl("ink2_spec_accept_advance", [1, 1, 1], [32, 1, 1], &mut sa)?;

        let t_cfg = &self.cfg.text;
        let h = t_cfg.hidden_size;
        let kv_dim = t_cfg.num_key_value_heads * t_cfg.head_dim;
        let sconv_count = (t_cfg.num_visits() * 4) as i32;
        let mut sc = Ink2SconvCommitArgs {
            verify_x: self.slot.d_sconv_ptrs.ptr(),
            cache: self.slot.spec_emitted_ptr(bs),
            accepted: sconv_count,
            dim: h as i32,
            kernel: t_cfg.sconv_kernel_size as i32,
            _pad: ((kv_dim as i32) << 16) | sconv_count,
        };
        let sconv_grid = [(h.max(kv_dim) as u32).div_ceil(256), sconv_count as u32, 1];
        let overlap_sconv = self.mtp.is_some() && env_default_on("LUNATIC_INK_OVERLAP_SCONV_COMMIT");
        let overlap_mtp_prep = self.mtp.is_some() && env_default_on("LUNATIC_INK_OVERLAP_MTP_PREP");
        if overlap_sconv {
            self.ev_fork.record(&self.stream)?;
            self.ev_fork.wait_on(&self.prefetch_stream)?;
            let cfg = LaunchConfig::new(sconv_grid, [256, 1, 1], &self.prefetch_stream);
            unsafe { self.kernels.launch("ink2_sconv_commit_batched", &cfg, &mut sc)? };
        } else {
            self.launch_pdl("ink2_sconv_commit_batched", sconv_grid, [256, 1, 1], &mut sc)?;
        }

        // Pipelined commit+propose exists only for the DSpark drafter; a DFlash2 drafter takes the
        // serial commit/propose path below.
        if overlap_mtp_prep {
            if let Some(InklingDraft::DSpark(mtp)) = self.mtp.as_ref() {
                let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
                return mtp.commit_and_propose_pipelined(
                    &self.slot,
                    &self.scratch.d_captured_taps,
                    width,
                    Some(self.slot.spec_old_mtp_len_ptr(bs)),
                    Some((self.slot.spec_emitted_ptr(bs), self.slot.spec_last_row_idx_ptr(bs))),
                    mx_scr,
                    &self.weights,
                    self.cfg.text.rms_norm_eps,
                    &self.stream,
                    &self.prefetch_stream,
                    &self.ev_fork,
                    &self.ev_join,
                    overlap_sconv,
                    &self.kernels,
                );
            }
        }

        if let Some(InklingDraft::DSpark(mtp)) = self.mtp.as_ref() {
            let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
            mtp.commit_taps_device_body_ex(
                &self.slot,
                &self.scratch.d_captured_taps,
                width,
                Some(self.slot.spec_old_mtp_len_ptr(bs)),
                Some((self.slot.spec_emitted_ptr(bs), self.slot.spec_last_row_idx_ptr(bs))),
                mx_scr,
                &self.stream,
                &self.kernels,
            )?;
        } else {
            self.commit_df2_taps(width, self.slot.pos_ptr(), self.slot.spec_emitted_ptr(bs))?;
        }
        self.propose_only_device_body()?;
        if overlap_sconv {
            self.ev_join.record(&self.prefetch_stream)?;
            self.ev_join.wait_on(&self.stream)?;
        }
        Ok(())
    }

    fn commit_verify_round_device_body(&self, committed: usize, use_mtp_pos_ptr: bool) -> Result<()> {
        let t_cfg = &self.cfg.text;
        let h = t_cfg.hidden_size;
        let kv_dim = t_cfg.num_key_value_heads * t_cfg.head_dim;
        let sconv_count = (t_cfg.num_visits() * 4) as i32;
        let mut sc = Ink2SconvCommitArgs {
            verify_x: self.slot.d_sconv_ptrs.ptr(),
            cache: 0,
            accepted: committed as i32,
            dim: h as i32,
            kernel: t_cfg.sconv_kernel_size as i32,
            _pad: ((kv_dim as i32) << 16) | sconv_count,
        };
        let sconv_grid = [(h.max(kv_dim) as u32).div_ceil(256), sconv_count as u32, 1];
        let overlap_sconv = self.mtp.is_some()
            && !self.slot.mtp_layers.is_empty()
            && env_default_on("LUNATIC_INK_OVERLAP_SCONV_COMMIT");
        if overlap_sconv {
            self.ev_fork.record(&self.stream)?;
            self.ev_fork.wait_on(&self.prefetch_stream)?;
            let cfg = LaunchConfig::new(sconv_grid, [256, 1, 1], &self.prefetch_stream);
            unsafe { self.kernels.launch("ink2_sconv_commit_batched", &cfg, &mut sc)? };
        } else {
            self.launch("ink2_sconv_commit_batched", sconv_grid, [256, 1, 1], &mut sc)?;
        }
        if let Some(InklingDraft::DSpark(mtp)) = self.mtp.as_ref() {
            let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
            mtp.commit_taps_device_body(
                &self.slot,
                &self.scratch.d_captured_taps,
                committed,
                use_mtp_pos_ptr,
                mx_scr,
                &self.stream,
                &self.kernels,
            )?;
        } else {
            let d_pos = if use_mtp_pos_ptr { self.slot.mtp_pos_ptr() } else { 0 };
            self.commit_df2_taps(committed, d_pos, 0)?;
        }
        if overlap_sconv {
            self.ev_join.record(&self.prefetch_stream)?;
            self.ev_join.wait_on(&self.stream)?;
        }
        Ok(())
    }

    fn commit_verify_round(&mut self, committed: usize) -> Result<()> {
        if committed == 0 {
            return Ok(());
        }
        let can_graph = (1..=8).contains(&committed)
            && match &self.mtp {
                Some(InklingDraft::DSpark(m)) => m.can_graph_commit(committed),
                _ => true,
            };
        if can_graph {
            let idx = committed - 1;
            if let Some(exec) = self.slot.graph_commit[idx].as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.slot.commit_warmed[idx] {
                self.commit_verify_round_device_body(committed, true)?;
                self.slot.commit_warmed[idx] = true;
            } else {
                self.slot.graph_commit[idx] = try_capture_graph(&self.stream, || {
                    self.commit_verify_round_device_body(committed, true)
                })?;
            }
            self.slot.pos += committed;
            if self.tracks_draft_position() {
                self.slot.mtp_len += committed;
            }
            return Ok(());
        }
        self.commit_verify_round_device_body(committed, false)?;
        self.slot.pos += committed;
        if self.tracks_draft_position() {
            self.slot.mtp_len += committed;
        }
        Ok(())
    }

    /// Generate up to `max_new` tokens using 8-token DSpark speculative verify+draft when greedy & MTP loaded,
    /// falling back cleanly to `m = 1` near `ctx` limits, when `--no-draft`, or when `temp > 0.0`.
    pub fn generate_stream(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        self.generate_stream_synced(ids, max_new, sample, None, sink)
    }

    pub(crate) fn generate_stream_synced(
        &mut self,
        ids: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        draft_sync: Option<(&TpInklingDraftSync, bool)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, CudaSpecStats)> {
        let mut stats = CudaSpecStats::default();
        if ids.is_empty() || max_new == 0 {
            return Ok((Vec::new(), stats));
        }
        let vocab_cap = self.cfg.text.vocab_size;
        if let Some(&bad) = ids.iter().find(|&&t| (t as usize) >= vocab_cap) {
            bail!("prompt token id {bad} out of range (vocab_size={vocab_cap})");
        }
        if self.slot.pos + ids.len() > self.slot.ctx_cap {
            bail!("prompt pos {} + len {} exceeds ctx {}", self.slot.pos, ids.len(), self.slot.ctx_cap);
        }
        let has_pp = sample.is_some_and(|(sc, _)| sc.has_presence_penalty());
        let sampling = sample.filter(|(sc, _)| !sc.is_greedy());
        let greedy = sampling.is_none();
        let gpu_sample = sampling.is_some() && !has_pp && self.tp_ep.is_none();
        let mut pp = model::sample::PresencePenalty::new(
            sampling.map_or(0.0, |(c, _)| c.presence_penalty),
            self.cfg.text.unpadded_vocab_size,
        );
        let bs = self.cfg.mtp.as_ref().map_or(8, |m| m.block_size);
        let use_spec = !has_pp
            && self.mtp.is_some()
            && self.slot.mtp_len == self.slot.pos
            && (greedy
                || (sampling.is_some()
                    && self.opts.adaptive_spec
                    && max_new > 1
                    && self.slot.pos + ids.len() + 2 * bs <= self.slot.ctx_cap
                    && !env_flag("INK_NO_SPEC_SAMPLED")));
        let is_follower = matches!(draft_sync, Some((_, false)));
        let mut rng = sample.map_or(1u64, |(_, seed)| seed.max(1));
        let mut verdict_round = 0u64;

        let t_pre = std::time::Instant::now();
        let (mut anchor, cached_tokens) = if greedy {
            self.prefill_with_stats(ids, use_spec)?
        } else if let Some((sc, base_seed)) = sampling.filter(|_| gpu_sample) {
            self.ctx.bind()?;
            self.write_slot_sample_cfg(sc)?;
            self.prefill_with_stats_ex(ids, use_spec, Some(crate::host::inkling_sample_seed(base_seed, 0)), true, false)?
        } else {
            let (_, cached) = self.prefill_with_stats_ex(ids, use_spec, None, true, true)?;
            let a = if is_follower {
                // Rank 1 follows Rank 0's anchor verdict — never samples independently.
                let (sync, _) = draft_sync.unwrap();
                let mut vt = [0u32; MAX_SPEC_WIDTH];
                let Some(_) = sync.wait_verdict(verdict_round, &mut vt) else {
                    bail!("TP rank 0 aborted during Inkling speculative decode");
                };
                vt[0]
            } else {
                let unpad = self.cfg.text.unpadded_vocab_size;
                let mut raw = vec![0u8; unpad * 4];
                self.scratch.read_logits(&mut raw)?;
                let mut logits: Vec<f32> = raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let a = sample_host_logits_with_presence(&mut logits, sample.unwrap().0, &mut rng, &pp);
                if let Some((sync, true)) = draft_sync {
                    sync.publish_verdict(verdict_round, 1, &[a]);
                }
                a
            };
            (a, cached)
        };
        pp.record(anchor);
        stats.cached_tokens = cached_tokens;
        stats.prefill_secs = t_pre.elapsed().as_secs_f64();
        // If prefix restore took a gracefully degraded trunk-only hit, disable spec for this turn.
        let use_spec = use_spec && self.slot.mtp_len == self.slot.pos;

        let mut out = Vec::with_capacity(max_new);
        out.push(anchor);
        if !sink(anchor) || out.len() >= max_new || self.slot.pos >= self.slot.ctx_cap {
            return Ok((out, stats));
        }

        let gamma = bs.saturating_sub(1);
        let adaptive_spec = self.opts.adaptive_spec && bs == 8;

        if use_spec && adaptive_spec && max_new > 1 && self.slot.pos + bs <= self.slot.ctx_cap && (anchor as usize) < self.cfg.text.unpadded_vocab_size {
            self.ctx.bind()?;
            self.note_draft_tokens(false, std::slice::from_ref(&anchor))?;
            let hdr = [self.slot.pos as i32, self.slot.mtp_len as i32, anchor as i32];
            self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&hdr), &self.stream)?;
            let t_d0 = std::time::Instant::now();
            if let Some(exec) = self.slot.graph_propose.as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.slot.propose_warmed {
                self.propose_only_device_body()?;
                self.slot.propose_warmed = true;
            } else {
                self.slot.graph_propose = try_capture_graph(&self.stream, || self.propose_only_device_body())?;
            }
            self.stream.synchronize()?;
            stats.draft_secs += t_d0.elapsed().as_secs_f64();

            let io_cap = bs.max(MAX_SPEC_WIDTH);
            let mut init_io = [0u8; (2 * MAX_SPEC_WIDTH + 8) * 4];
            let init_read_len = (2 * io_cap + gamma) * 4;
            self.slot.d_round_io.read(8, &mut init_io[..init_read_len])?;
            let mut draft_toks = [0u32; MAX_SPEC_WIDTH];
            for (i, c) in init_io[..bs * 4].chunks_exact(4).enumerate() {
                draft_toks[i] = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32;
            }
            let mut confs = [0.0_f32; 7];
            for (j, c) in init_io[2 * io_cap * 4..(2 * io_cap + gamma) * 4].chunks_exact(4).enumerate() {
                confs[j] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
            let uses_shortlist = matches!(self.mtp, Some(InklingDraft::DSpark(_))) && self.cfg.text.vocab_size > 65_536;
            let mut calibration = SpecCalibration::new(uses_shortlist);
            let use_pld = env_flag("INK_PLD");
            let use_w16 = !env_flag("INK_NO_W16");
            let unpadded_v = self.cfg.text.unpadded_vocab_size;
            let mut ctx_hist = Vec::with_capacity(ids.len() + max_new);
            ctx_hist.extend_from_slice(ids);
            ctx_hist.push(anchor);
            let mut sfx_index = SuffixHashTable::new();
            sfx_index.ingest_from(&ctx_hist, 0);

            let mut sync_round = 0u64;
            let mut w_hist = [0u32; MAX_SPEC_WIDTH + 1];
            while out.len() < max_new && self.slot.pos < self.slot.ctx_cap {
                let rem_toks = max_new - out.len();
                let rem_ctx = self.slot.ctx_cap - self.slot.pos;
                sync_round += 1;

                let raw_mtp_confs = confs;
                let (w_idx, w, sfx_patch_from, do_step_m1, do_prose_burst) = if is_follower {
                    let (sync, _) = draft_sync.unwrap();
                    let mut r0_drafts = [0u32; MAX_SPEC_WIDTH];
                    let Some((mode, r0_w, unpatched_len)) = sync.wait_round(sync_round, &mut r0_drafts) else {
                        bail!("TP rank 0 aborted during Inkling speculative decode");
                    };
                    if mode == 0 {
                        (0, 1, None, true, false)
                    } else if mode == 1 {
                        (0, 1, None, false, true)
                    } else {
                        let w = r0_w.clamp(1, MAX_SPEC_WIDTH);
                        let check_n = w.min(bs);
                        let first_diff = (0..check_n).find(|&i| draft_toks[i] != r0_drafts[i]);
                        if first_diff.is_some_and(|i| i < unpatched_len) {
                            sync.record_mismatch();
                        }
                        let patch_start = first_diff.unwrap_or(bs);
                        draft_toks[..w].copy_from_slice(&r0_drafts[..w]);
                        (w - 1, w, (w > patch_start).then_some(patch_start), false, false)
                    }
                } else if rem_toks <= 1 || rem_ctx < bs || (anchor as usize) >= unpadded_v {
                    if let Some((sync, true)) = draft_sync {
                        sync.publish_round(sync_round, 0, 0, 0, &[]);
                    }
                    (0, 1, None, true, false)
                } else {
                    let mut cal_confs = if env_flag("INK_RAW_SPEC") {
                        let mut out_c = [0.0_f32; 7];
                        out_c.copy_from_slice(&confs[..gamma]);
                        out_c
                    } else {
                        calibration.apply(&confs[..gamma])
                    };
                    let pld_from = if use_pld {
                        let mut d8 = [0u32; 8];
                        d8.copy_from_slice(&draft_toks[..8]);
                        let r = try_pld_splice(&ctx_hist, anchor, &mut d8, &mut cal_confs, unpadded_v);
                        draft_toks[..8].copy_from_slice(&d8);
                        r
                    } else {
                        None
                    };
                    let (mut w_idx, mut w) = pick_calibrated_verify_width(
                        &cal_confs[..gamma],
                        &self.slot.measured_round_ms,
                        rem_toks,
                        rem_ctx,
                    );
                    let mut sfx_patch_from: Option<usize> = pld_from.map(|s_j| s_j + 1);
                    if use_w16 && pld_from.is_none() && rem_toks > w && rem_ctx >= MAX_SPEC_WIDTH {
                        if let Some(w_ext) = sfx_index.try_extend_w16(
                            &ctx_hist,
                            anchor,
                            &mut draft_toks,
                            w,
                            &cal_confs[..gamma],
                            &self.slot.measured_round_ms,
                            rem_toks,
                            rem_ctx,
                            unpadded_v,
                        ) {
                            sfx_patch_from = Some(w);
                            w = w_ext;
                            w_idx = w_ext - 1;
                        }
                    }
                    let burst = env_flag("INK_PROSE_BURST")
                        && greedy
                        && self.cfg.text.vocab_size > 10_000
                        && w == 1
                        && confs[0] < 0.08
                        && rem_toks >= 4
                        && rem_ctx >= bs + 4;
                    if let Some((sync, true)) = draft_sync {
                        if burst {
                            sync.publish_round(sync_round, 1, 0, 0, &[]);
                        } else {
                            let unpatched_len = sfx_patch_from.unwrap_or(w).min(bs);
                            sync.publish_round(sync_round, 2, w, unpatched_len, &draft_toks[..w]);
                        }
                    }
                    (w_idx, w, sfx_patch_from, false, burst)
                };

                if do_step_m1 {
                    let t_v = std::time::Instant::now();
                    let pos = self.slot.pos;
                    let tok = if greedy {
                        self.step_m1_taps(anchor)?
                    } else if let Some((_, base_seed)) = sampling.filter(|_| gpu_sample) {
                        self.step_m1_taps_sampled(anchor, crate::host::inkling_sample_seed(base_seed, out.len()))?
                    } else {
                        verdict_round += 1;
                        let (_, logits) = self.step_logits_inner(anchor, pos, true)?;
                        if is_follower {
                            // Rank 1 runs the forward for state, then follows Rank 0's verdict.
                            let (sync, _) = draft_sync.unwrap();
                            let mut vt = [0u32; MAX_SPEC_WIDTH];
                            let Some(_) = sync.wait_verdict(verdict_round, &mut vt) else {
                                bail!("TP rank 0 aborted during Inkling speculative decode");
                            };
                            vt[0]
                        } else {
                            let t = sample_host_logits(&logits, sample.unwrap().0, &mut rng);
                            if let Some((sync, true)) = draft_sync {
                                sync.publish_verdict(verdict_round, 1, &[t]);
                            }
                            t
                        }
                    };
                    stats.verify_secs += t_v.elapsed().as_secs_f64();
                    out.push(tok);
                    if !is_follower {
                        let prev_len = ctx_hist.len();
                        ctx_hist.push(tok);
                        sfx_index.ingest_from(&ctx_hist, prev_len);
                    }
                    self.note_draft_tokens(false, std::slice::from_ref(&tok))?;
                    if !sink(tok) {
                        break;
                    }
                    anchor = tok;
                    continue;
                }

                w_hist[w.min(MAX_SPEC_WIDTH)] += 1;
                if do_prose_burst {
                    let mut burst_stopped = false;
                    let mut burst_toks = [0u32; 4];
                    let mut burst_len = 0usize;
                    let t_b = std::time::Instant::now();
                    for slot_t in &mut burst_toks {
                        let next_tok = self.step_m1_taps(anchor)?;
                        *slot_t = next_tok;
                        burst_len += 1;
                        stats.rounds += 1;
                        out.push(next_tok);
                        if !is_follower {
                            let prev_len = ctx_hist.len();
                            ctx_hist.push(next_tok);
                            sfx_index.ingest_from(&ctx_hist, prev_len);
                        }
                        anchor = next_tok;
                        if !sink(next_tok) || out.len() >= max_new || self.slot.pos + bs > self.slot.ctx_cap {
                            burst_stopped = true;
                            break;
                        }
                    }
                    stats.verify_secs += t_b.elapsed().as_secs_f64();
                    self.note_draft_tokens(false, &burst_toks[..burst_len])?;
                    if burst_stopped {
                        break;
                    }
                    let hdr = [self.slot.pos as i32, self.slot.mtp_len as i32, anchor as i32];
                    self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&hdr), &self.stream)?;
                    let t_p = std::time::Instant::now();
                    if let Some(exec) = self.slot.graph_propose.as_ref() {
                        exec.launch(&self.stream)?;
                    } else if !self.slot.propose_warmed {
                        self.propose_only_device_body()?;
                        self.slot.propose_warmed = true;
                    } else {
                        self.slot.graph_propose = try_capture_graph(&self.stream, || self.propose_only_device_body())?;
                    }
                    self.stream.synchronize()?;
                    stats.draft_secs += t_p.elapsed().as_secs_f64();
                    self.slot.d_round_io.read(8, &mut init_io[..init_read_len])?;
                    for (i, c) in init_io[..bs * 4].chunks_exact(4).enumerate() {
                        draft_toks[i] = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32;
                    }
                    for (j, c) in init_io[2 * io_cap * 4..(2 * io_cap + gamma) * 4].chunks_exact(4).enumerate() {
                        confs[j] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                    continue;
                }
                if let Some(patch_start) = sfx_patch_from {
                    if w > patch_start {
                        let mut patch = [0i32; MAX_SPEC_WIDTH];
                        let n_patch = w - patch_start;
                        for k in 0..n_patch {
                            patch[k] = draft_toks[patch_start + k] as i32;
                        }
                        self.slot.d_round_io.write_async(
                            8 + (patch_start * 4),
                            bytemuck::cast_slice(&patch[..n_patch]),
                            &self.stream,
                        )?;
                    }
                }
                let t_v = std::time::Instant::now();
                if greedy {
                    if let Some(exec) = self.slot.graph_round_w[w_idx].as_ref() {
                        exec.launch(&self.stream)?;
                    } else if !self.slot.round_w_warmed[w_idx] {
                        self.pipelined_spec_round_body(w, bs, false)?;
                        self.slot.round_w_warmed[w_idx] = true;
                    } else {
                        self.slot.graph_round_w[w_idx] = try_capture_graph(&self.stream, || self.pipelined_spec_round_body(w, bs, false))?;
                    }
                } else if let Some((_, base_seed)) = sampling.filter(|_| gpu_sample) {
                    let mut seeds = [0u64; MAX_SPEC_WIDTH];
                    for (i, s) in seeds[..w].iter_mut().enumerate() {
                        *s = crate::host::inkling_sample_seed(base_seed, out.len() + i);
                    }
                    self.slot.d_sample_seeds.write_async(0, bytemuck::cast_slice(&seeds[..w]), &self.stream)?;
                    if let Some(exec) = self.slot.graph_round_w_sample[w_idx].as_ref() {
                        exec.launch(&self.stream)?;
                    } else if !self.slot.round_w_sample_warmed[w_idx] {
                        self.pipelined_spec_round_body(w, bs, true)?;
                        self.slot.round_w_sample_warmed[w_idx] = true;
                    } else {
                        self.slot.graph_round_w_sample[w_idx] = try_capture_graph(&self.stream, || self.pipelined_spec_round_body(w, bs, true))?;
                    }
                } else {
                    // TP=2 `temp > 0` verify: full-vocab softcapped logits for host-side rejection sampling.
                    if let Some(exec) = self.slot.graph_round_w_sample[w_idx].as_ref() {
                        exec.launch(&self.stream)?;
                    } else if !self.slot.round_w_sample_warmed[w_idx] {
                        self.sampled_verify_round_body(w)?;
                        self.slot.round_w_sample_warmed[w_idx] = true;
                    } else {
                        self.slot.graph_round_w_sample[w_idx] = try_capture_graph(&self.stream, || self.sampled_verify_round_body(w))?;
                    }
                }
                self.stream.synchronize()?;
                stats.verify_secs += t_v.elapsed().as_secs_f64();

                let mut emitted_toks = [0u32; MAX_SPEC_WIDTH];
                let emitted;
                let n_acc;
                if greedy || gpu_sample {
                    // Read contiguous `[draft_toks[0..io_cap], spec_argmax[0..io_cap], confs[0..io_cap], emitted, emitted_toks[0..io_cap]]`!
                    let mut full_io = [0u8; (4 * MAX_SPEC_WIDTH + 1) * 4];
                    let read_len = (4 * io_cap + 1) * 4;
                    self.slot.d_round_io.read(8, &mut full_io[..read_len])?;
                    let emit_off = 3 * io_cap * 4;
                    let e = i32::from_le_bytes([
                        full_io[emit_off],
                        full_io[emit_off + 1],
                        full_io[emit_off + 2],
                        full_io[emit_off + 3],
                    ]) as usize;
                    let e = e.clamp(1, w);
                    for i in 0..e {
                        let o = emit_off + 4 + i * 4;
                        emitted_toks[i] = i32::from_le_bytes([full_io[o], full_io[o + 1], full_io[o + 2], full_io[o + 3]]) as u32;
                    }
                    for (i, c) in full_io[..bs * 4].chunks_exact(4).enumerate() {
                        draft_toks[i] = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32;
                    }
                    for (j, c) in full_io[2 * io_cap * 4..(2 * io_cap + gamma) * 4].chunks_exact(4).enumerate() {
                        confs[j] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                    emitted = e;
                    n_acc = e - 1;
                    self.slot.pos += emitted;
                    if self.tracks_draft_position() {
                        self.slot.mtp_len += emitted;
                    }
                } else {
                    verdict_round += 1;
                    if is_follower {
                        // Rank 1 follows Rank 0's verdict — no DtoH logit read, no host sampling.
                        let (sync, _) = draft_sync.unwrap();
                        let mut vt = [0u32; MAX_SPEC_WIDTH];
                        let Some(e) = sync.wait_verdict(verdict_round, &mut vt) else {
                            bail!("TP rank 0 aborted during Inkling speculative decode");
                        };
                        emitted_toks[..e].copy_from_slice(&vt[..e]);
                        emitted = e;
                        n_acc = e.saturating_sub(1);
                    } else {
                        // Host-side exact rejection sampling over the full softcapped logits.
                        let unpad = self.cfg.text.unpadded_vocab_size;
                        let v = self.cfg.text.vocab_size;
                        // One contiguous DtoH copy of the w verify rows (row stride = v floats),
                        // instead of up to w separate blocking full-vocab DeviceBuffer::read calls.
                        let mut rows_raw = vec![0u8; w * v * 4];
                        self.scratch.d_transient.read(self.scratch.logits_byte_off, &mut rows_raw)?;
                        let mut logits = vec![0.0f32; unpad];
                        let copy_row = |row: usize, logits: &mut Vec<f32>| {
                            let off = row * v * 4;
                            for (i, c) in rows_raw[off..off + unpad * 4].chunks_exact(4).enumerate() {
                                logits[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            }
                        };
                        let mut e = 0usize;
                        let mut acc = 0usize;
                        let mut rejected = false;
                        for j in 1..w {
                            copy_row(j - 1, &mut logits);
                            let (ok, tok) = accept_or_resample_host(&logits, draft_toks[j], sample.unwrap().0, &mut rng);
                            emitted_toks[e] = tok;
                            e += 1;
                            if ok {
                                acc += 1;
                            } else {
                                rejected = true;
                                break;
                            }
                        }
                        if !rejected {
                            copy_row(w - 1, &mut logits);
                            emitted_toks[e] = sample_host_logits(&logits, sample.unwrap().0, &mut rng);
                            e += 1;
                        }
                        emitted = e;
                        n_acc = acc;
                        if let Some((sync, true)) = draft_sync {
                            sync.publish_verdict(verdict_round, emitted, &emitted_toks[..emitted]);
                        }
                    }
                    if std::env::var_os("LUNATIC_DEBUG_SPEC_TOKENS").is_some() {
                        let rank = self.tp_ep.as_ref().map_or(0, |ep| ep.rank);
                        eprintln!("[spec-debug] rank={rank} round={sync_round} w={w} emitted={emitted} toks={:?}", &emitted_toks[..emitted]);
                    }
                    if std::env::var_os("LUNATIC_DEBUG_LOGIT_SUM").is_some() {
                        let rank = self.tp_ep.as_ref().map_or(0, |ep| ep.rank);
                        let unpad = self.cfg.text.unpadded_vocab_size;
                        let mut raw = vec![0u8; unpad * 4];
                        self.scratch.d_transient.read(self.scratch.logits_byte_off, &mut raw)?;
                        let mut sum = 0.0f64;
                        let mut maxv = f32::NEG_INFINITY;
                        for c in raw.chunks_exact(4) {
                            let x = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                            sum += x as f64;
                            if x > maxv { maxv = x; }
                        }
                        eprintln!("[logit-debug] rank={rank} round={sync_round} row0_sum={sum:.6} row0_max={maxv:.6}");
                    }
                    // Commit ShortConv + MTP taps for the emitted tokens (advances pos/mtp_len).
                    self.commit_verify_round(emitted)?;
                    // Advance the device [pos, mtp_pos, next_anchor] header BEFORE proposing the next
                    // draft (the greedy path does this inside ink2_spec_accept_advance). Without this,
                    // the propose reads a stale anchor and every later verify re-embeds the initial token.
                    let next_anchor = emitted_toks[emitted - 1];
                    let hdr = [self.slot.pos as i32, self.slot.mtp_len as i32, next_anchor as i32];
                    self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&hdr), &self.stream)?;
                    // Propose the next draft (the greedy path does this inside its verify graph).
                    let t_p = std::time::Instant::now();
                    if let Some(exec) = self.slot.graph_propose.as_ref() {
                        exec.launch(&self.stream)?;
                    } else if !self.slot.propose_warmed {
                        self.propose_only_device_body()?;
                        self.slot.propose_warmed = true;
                    } else {
                        self.slot.graph_propose = try_capture_graph(&self.stream, || self.propose_only_device_body())?;
                    }
                    self.stream.synchronize()?;
                    stats.draft_secs += t_p.elapsed().as_secs_f64();
                    let mut init_io = [0u8; (2 * MAX_SPEC_WIDTH + 8) * 4];
                    let init_read_len = (2 * io_cap + gamma) * 4;
                    self.slot.d_round_io.read(8, &mut init_io[..init_read_len])?;
                    for (i, c) in init_io[..bs * 4].chunks_exact(4).enumerate() {
                        draft_toks[i] = i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32;
                    }
                    for (j, c) in init_io[2 * io_cap * 4..(2 * io_cap + gamma) * 4].chunks_exact(4).enumerate() {
                        confs[j] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                    }
                }
                if !is_follower {
                    let cal_len = sfx_patch_from.map_or(gamma, |ps| ps.saturating_sub(1)).min(gamma);
                    let cal_w = (cal_len + 1).min(w);
                    if cal_w > 1 {
                        calibration.record(&raw_mtp_confs[..cal_len], cal_w, n_acc.min(cal_len));
                    }
                }
                stats.rounds += 1;
                stats.drafted += w - 1;
                stats.accepted += n_acc;
                if !is_follower {
                    let prev_hist_len = ctx_hist.len();
                    ctx_hist.extend_from_slice(&emitted_toks[..emitted]);
                    sfx_index.ingest_from(&ctx_hist, prev_hist_len);
                }
                // Both ranks advance their own draft state over the emitted block (a follower notes
                // rank 0's verdict tokens); `DSpark`/`DFlash2` differ from their own position
                // tracking, which the greedy branch above already advanced.
                self.note_draft_tokens(false, &emitted_toks[..emitted])?;

                let mut stopped = false;
                for &t in &emitted_toks[..emitted] {
                    out.push(t);
                    anchor = t;
                    if !sink(t) || out.len() >= max_new {
                        stopped = true;
                        break;
                    }
                }
                if stopped {
                    break;
                }
            }
            if env_flag("INK_LOG_SPEC") {
                eprintln!(
                    "[spec] out={} rounds={} drafted={} accepted={} ({:.2} tok/rnd) v_ms={:.1} w_hist={:?} costs={:?}",
                    out.len(),
                    stats.rounds,
                    stats.drafted,
                    stats.accepted,
                    (out.len().saturating_sub(1) as f64) / (stats.rounds.max(1) as f64),
                    stats.verify_secs * 1000.0,
                    &w_hist[1..=MAX_SPEC_WIDTH],
                    self.slot.measured_round_ms,
                );
            }
            return Ok((out, stats));
        }

        while out.len() < max_new && self.slot.pos < self.slot.ctx_cap {
            let rem_toks = max_new - out.len();
            let rem_ctx = self.slot.ctx_cap - self.slot.pos;

            if !use_spec || !greedy || rem_toks <= 1 || rem_ctx < bs || (anchor as usize) >= self.cfg.text.unpadded_vocab_size {
                let t_v = std::time::Instant::now();
                let pos = self.slot.pos;
                // The tap-carrying M=1 step is greedy-only: a `temp > 0` request must sample
                // (device or host), never argmax.
                let tok = if use_spec && greedy {
                    self.step_m1_taps(anchor)?
                } else if greedy {
                    self.step_m1(anchor, pos)?
                } else if let Some((_, base_seed)) = sampling.filter(|_| gpu_sample) {
                    self.step_m1_sampled_gpu(anchor, pos, crate::host::inkling_sample_seed(base_seed, out.len()))?
                } else {
                    verdict_round += 1;
                    let (_, mut logits) = self.step_logits_inner(anchor, pos, false)?;
                    if is_follower {
                        let (sync, _) = draft_sync.unwrap();
                        let mut vt = [0u32; MAX_SPEC_WIDTH];
                        let Some(_) = sync.wait_verdict(verdict_round, &mut vt) else {
                            bail!("TP rank 0 aborted during Inkling decode");
                        };
                        vt[0]
                    } else {
                        let t = sample_host_logits_with_presence(&mut logits, sample.unwrap().0, &mut rng, &pp);
                        if let Some((sync, true)) = draft_sync {
                            sync.publish_verdict(verdict_round, 1, &[t]);
                        }
                        t
                    }
                };
                pp.record(tok);
                stats.verify_secs += t_v.elapsed().as_secs_f64();
                out.push(tok);
                if !sink(tok) {
                    break;
                }
                anchor = tok;
                continue;
            }

            self.ctx.bind()?;
            let hdr = [self.slot.pos as i32, self.slot.mtp_len as i32, anchor as i32];
            self.slot.d_round_io.write_async(0, bytemuck::cast_slice(&hdr), &self.stream)?;

            let t_v = std::time::Instant::now();
            if let Some(exec) = self.slot.graph_spec_round.as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.slot.spec_round_warmed {
                self.spec_round_device_body(bs)?;
                self.slot.spec_round_warmed = true;
            } else {
                self.slot.graph_spec_round = try_capture_graph(&self.stream, || self.spec_round_device_body(bs))?;
            }
            self.stream.synchronize()?;

            let io_cap = bs.max(MAX_SPEC_WIDTH);
            let need_bytes = (io_cap + bs) * 4;
            let mut raw_stack = [0u8; 160];
            let mut raw_vec;
            let raw_io: &[u8] = if need_bytes <= raw_stack.len() {
                self.slot.d_round_io.read(8, &mut raw_stack[..need_bytes])?;
                &raw_stack[..need_bytes]
            } else {
                raw_vec = vec![0u8; need_bytes];
                self.slot.d_round_io.read(8, &mut raw_vec)?;
                &raw_vec
            };
            let drafts: Vec<u32> = raw_io[4..bs * 4]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                .collect();
            let preds: Vec<u32> = raw_io[io_cap * 4..(io_cap + bs) * 4]
                .chunks_exact(4)
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                .collect();
            stats.verify_secs += t_v.elapsed().as_secs_f64();

            let drafted_this_round = bs.saturating_sub(1);
            stats.rounds += 1;
            stats.drafted += drafted_this_round;

            let mut n_acc = 0usize;
            for i in 0..drafted_this_round {
                if preds[i] == drafts[i] {
                    n_acc += 1;
                } else {
                    break;
                }
            }
            stats.accepted += n_acc;

            let t_c = std::time::Instant::now();
            let mut emitted_this_round = 0usize;
            let mut stopped = false;
            for &d in &drafts[..n_acc] {
                out.push(d);
                emitted_this_round += 1;
                if !sink(d) || out.len() >= max_new {
                    stopped = true;
                    break;
                }
            }
            if !stopped {
                let bonus = preds[n_acc];
                out.push(bonus);
                emitted_this_round += 1;
                if !sink(bonus) || out.len() >= max_new {
                    stopped = true;
                }
                anchor = bonus;
            }
            self.commit_verify_round(emitted_this_round)?;
            stats.verify_secs += t_c.elapsed().as_secs_f64();
            if stopped {
                break;
            }
        }
        Ok((out, stats))
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_post_embed_body(
        &self,
        n_rows: usize,
        start_pos: usize,
        use_pos_ptr: bool,
        commit_conv: bool,
        save_verify_conv: bool,
        capture_taps: bool,
        logit_tail_rows: usize,
    ) -> Result<()> {
        self.forward_post_embed_body_ex(
            n_rows,
            start_pos,
            use_pos_ptr,
            commit_conv,
            save_verify_conv,
            capture_taps,
            logit_tail_rows,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_post_embed_body_ex(
        &self,
        n_rows: usize,
        start_pos: usize,
        use_pos_ptr: bool,
        commit_conv: bool,
        save_verify_conv: bool,
        capture_taps: bool,
        logit_tail_rows: usize,
        greedy_argmax_out_ptr: Option<u64>,
    ) -> Result<()> {
        self.forward_post_embed_mode(
            n_rows,
            start_pos,
            use_pos_ptr,
            commit_conv,
            save_verify_conv,
            capture_taps,
            logit_tail_rows,
            greedy_argmax_out_ptr,
            BatchMode::SingleSlot,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_post_embed_mode(
        &self,
        n_rows: usize,
        start_pos: usize,
        use_pos_ptr: bool,
        commit_conv: bool,
        save_verify_conv: bool,
        capture_taps: bool,
        logit_tail_rows: usize,
        greedy_argmax_out_ptr: Option<u64>,
        batch_mode: BatchMode,
    ) -> Result<()> {
        let t_cfg = self.cfg.text.clone();
        let h = t_cfg.hidden_size;
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }
        let tap_visits: Vec<usize> = if capture_taps && self.mtp.is_some() {
            self.cfg.mtp.as_ref().map(|m| m.target_layer_ids.clone()).unwrap_or_default()
        } else {
            Vec::new()
        };
        let mut next_tap_slot = 0usize;
        let row_elems_h = n_rows * h;
        let mut cur_partial = self.scratch.d_partial.ptr();
        let mut cur_blocks: Vec<u64> = Vec::with_capacity(10);
        let mut cur_bank: Vec<u64> = Vec::with_capacity(4);
        let mut block_pool_cursor = 0usize;

        let pick_next_partial = |cur_p: u64,
                                 next_visit: usize,
                                 is_prelude_last: bool,
                                 pass_end_slot: Option<usize>,
                                 tap_slot: &mut usize|
         -> u64 {
            if tap_visits.get(*tap_slot) == Some(&next_visit) {
                let p = self.scratch.d_captured_taps[*tap_slot].ptr();
                *tap_slot += 1;
                return p;
            }
            if is_prelude_last {
                return self.scratch.d_prelude_partial.ptr();
            }
            if let Some(bi) = pass_end_slot {
                return self.scratch.d_bank[bi].ptr();
            }
            if cur_p == self.scratch.d_partial.ptr() {
                self.scratch.d_prelude_blocks[0].ptr()
            } else {
                self.scratch.d_partial.ptr()
            }
        };

        if tap_visits.get(next_tap_slot) == Some(&0) {
            self.copy_bf16_device(self.scratch.d_captured_taps[next_tap_slot].ptr(), cur_partial, row_elems_h)?;
            next_tap_slot += 1;
        }

        let mut pending_pf = if batch_mode == BatchMode::SingleSlot && n_rows <= MAX_SPEC_WIDTH && !self.weights.layers.is_empty() {
            let lw0 = &self.weights.layers[0];
            let wo_pb = if !env_flag("INK_NO_PREFETCH_WO") { lw0.wo.main_ptr_and_bytes() } else { (0, 0) };
            self.launch_l2_prefetch([
                lw0.q_all_pack.main_ptr_and_bytes(),
                wo_pb,
                (lw0.gate_w.ptr(), lw0.gate_w.len().min(u32::MAX as usize) as u32),
                (0, 0),
            ])?
        } else {
            false
        };

        if let Some(lc) = t_cfg.loop_config.clone() {
            for l in 0..lc.core_start {
                let next_v = if l + 1 < lc.core_start { l + 1 } else { t_cfg.visit_index(lc.core_start, 0) };
                let next_l = if l + 1 < lc.core_start { Some(l + 1) } else { Some(lc.core_start) };
                let out_p = pick_next_partial(cur_partial, next_v, l + 1 == lc.core_start, None, &mut next_tap_slot);
                self.run_layer_gpu(
                    l,
                    l,
                    next_l,
                    n_rows,
                    start_pos,
                    use_pos_ptr,
                    cur_partial,
                    out_p,
                    &mut cur_blocks,
                    &mut block_pool_cursor,
                    &[],
                    false,
                    commit_conv,
                    save_verify_conv,
                    &mut pending_pf,
                    batch_mode,
                )?;
                cur_partial = out_p;
            }

            let prelude_partial_ptr = cur_partial;
            let prelude_blocks = cur_blocks.clone();

            for pass_idx in 0..lc.num_passes {
                let mut precomp_bank = false;
                if pass_idx > 0 {
                    cur_bank.clear();
                    cur_bank.extend_from_slice(&cur_blocks[prelude_blocks.len() + 1..]);
                    cur_bank.push(cur_partial);
                    cur_partial = prelude_partial_ptr;
                    cur_blocks.clear();
                    cur_blocks.extend_from_slice(&prelude_blocks);

                    if n_rows <= self.scratch.max_logit_rows
                        && t_cfg.attn_res_normalize_values
                        && !env_flag("INK_NO_PASS_BANK")
                    {
                        if let Some(all_q) = self.weights.loop_pass_all_queries.as_ref() {
                            let core = lc.core_end - lc.core_start;
                            let num_msgs = 4 * core;
                            let mut bsrcs = [0u64; 4];
                            for (bi, &bp) in cur_bank.iter().enumerate().take(4) {
                                bsrcs[bi] = bp;
                            }
                            let mut lba = Ink2LoopBankPassArgs {
                                bank_sources: bsrcs,
                                all_queries: all_q.ptr(),
                                msg_f32_out: self.scratch.d_pass_msgs_f32.ptr(),
                                msg_norm_out: self.scratch.d_pass_msgs_norm.ptr(),
                                num_bank_sources: cur_bank.len() as i32,
                                num_msgs: num_msgs as i32,
                                tokens: n_rows as i32,
                                hidden: h as i32,
                                ares_eps: t_cfg.rms_norm_eps,
                                ctrl_eps: t_cfg.rms_norm_eps,
                            };
                            self.launch(
                                "ink2_loop_bank_msgs_pass",
                                [n_rows as u32, (num_msgs as u32).div_ceil(3), 1],
                                [256, 1, 1],
                                &mut lba,
                            )?;
                            precomp_bank = true;
                        }
                    }
                }

                for l in lc.core_start..lc.core_end {
                    let visit = t_cfg.visit_index(l, pass_idx);
                    let is_pass_last = l + 1 == lc.core_end;
                    let (next_v, next_l) = if !is_pass_last {
                        (t_cfg.visit_index(l + 1, pass_idx), Some(l + 1))
                    } else if pass_idx + 1 < lc.num_passes {
                        (t_cfg.visit_index(lc.core_start, pass_idx + 1), Some(lc.core_start))
                    } else if lc.core_end < t_cfg.num_hidden_layers {
                        (t_cfg.visit_index(lc.core_end, 0), Some(lc.core_end))
                    } else {
                        (usize::MAX, None)
                    };
                    let pass_end_slot = if is_pass_last && pass_idx + 1 < lc.num_passes {
                        Some(pass_idx)
                    } else {
                        None
                    };
                    let out_p = pick_next_partial(cur_partial, next_v, false, pass_end_slot, &mut next_tap_slot);
                    self.run_layer_gpu(
                        l,
                        visit,
                        next_l,
                        n_rows,
                        start_pos,
                        use_pos_ptr,
                        cur_partial,
                        out_p,
                        &mut cur_blocks,
                        &mut block_pool_cursor,
                        if pass_idx > 0 { &cur_bank } else { &[] },
                        precomp_bank,
                        commit_conv,
                        save_verify_conv,
                        &mut pending_pf,
                        batch_mode,
                    )?;
                    cur_partial = out_p;
                }
            }

            for l in lc.core_end..t_cfg.num_hidden_layers {
                let visit = t_cfg.visit_index(l, 0);
                let (next_v, next_l) = if l + 1 < t_cfg.num_hidden_layers {
                    (t_cfg.visit_index(l + 1, 0), Some(l + 1))
                } else {
                    (usize::MAX, None)
                };
                let out_p = pick_next_partial(cur_partial, next_v, false, None, &mut next_tap_slot);
                self.run_layer_gpu(
                    l,
                    visit,
                    next_l,
                    n_rows,
                    start_pos,
                    use_pos_ptr,
                    cur_partial,
                    out_p,
                    &mut cur_blocks,
                    &mut block_pool_cursor,
                    &[],
                    false,
                    commit_conv,
                    save_verify_conv,
                    &mut pending_pf,
                    batch_mode,
                )?;
                cur_partial = out_p;
            }
        } else {
            for l in 0..t_cfg.num_hidden_layers {
                let (next_v, next_l) = if l + 1 < t_cfg.num_hidden_layers {
                    (l + 1, Some(l + 1))
                } else {
                    (usize::MAX, None)
                };
                let out_p = pick_next_partial(cur_partial, next_v, false, None, &mut next_tap_slot);
                self.run_layer_gpu(
                    l,
                    l,
                    next_l,
                    n_rows,
                    start_pos,
                    use_pos_ptr,
                    cur_partial,
                    out_p,
                    &mut cur_blocks,
                    &mut block_pool_cursor,
                    &[],
                    false,
                    commit_conv,
                    save_verify_conv,
                    &mut pending_pf,
                    batch_mode,
                )?;
                cur_partial = out_p;
            }
        }

        let num_visits = t_cfg.num_visits();
        let need_tap_final = tap_visits.get(next_tap_slot) == Some(&num_visits);
        let is_ragged_pf = matches!(batch_mode, BatchMode::RaggedPrefill { .. });
        let is_seg_dec = matches!(batch_mode, BatchMode::SegmentedDecision { .. });
        let tail_logits = if let BatchMode::RaggedPrefill { num_segs } = batch_mode {
            if logit_tail_rows > 0 { num_segs.min(self.scratch.max_logit_rows) } else { 0 }
        } else {
            logit_tail_rows.min(n_rows).min(self.scratch.max_logit_rows)
        };

        if need_tap_final || tail_logits > 0 || is_seg_dec {
            let norm_rows = if is_ragged_pf || is_seg_dec || need_tap_final { n_rows } else { tail_logits };
            let src_row_off = ((n_rows - norm_rows) * h * 2) as u64;
            let num_blocks = cur_blocks.len();
            let mut sources = [0u64; 10];
            for (bi, &bp) in cur_blocks.iter().enumerate() {
                sources[bi] = bp + src_row_off;
            }
            sources[num_blocks] = cur_partial + src_row_off;
            let final_dst = if is_ragged_pf || is_seg_dec {
                self.scratch.d_q_src.ptr()
            } else if need_tap_final {
                self.scratch.d_captured_taps[next_tap_slot].ptr()
            } else {
                self.scratch.d_final_norm.ptr()
            };
            let mut out_arn = Ink2AttnResNormArgs {
                sources,
                partial_addend: 0,
                queries: self.weights.output_query_scaled.ptr(),
                norm_weights: [self.weights.norm_w.ptr(), 0, 0],
                norm_outs: [final_dst, 0, 0],
                num_sources: (num_blocks + 1) as i32,
                n_q: 1,
                tokens: norm_rows as i32,
                hidden: h as i32,
                normalize_values: i32::from(t_cfg.attn_res_normalize_values),
                ares_eps: t_cfg.rms_norm_eps,
                norm_eps: t_cfg.rms_norm_eps,
                _pad: 0,
            };
            let use_288 = h == 2304 && !env_flag("INK_ARES_256");
            self.launch(
                if use_288 { "ink2_attn_res_rmsnorm_2304" } else { "ink2_attn_res_rmsnorm_fwd" },
                [norm_rows as u32, 1, 1],
                [if use_288 { 288 } else { 256 }, 1, 1],
                &mut out_arn,
            )?;
            self.join_l2_prefetch(pending_pf)?;
            pending_pf = false;

            if tail_logits > 0 {
                let unembed_in = if let BatchMode::RaggedPrefill { num_segs } = batch_mode {
                    let ms = self.mslot.as_ref().unwrap();
                    let mut g = Ink2VisElemArgs {
                        x: 0,
                        y: final_dst,
                        z: ms.ragged_seg_bounds_ptr(),
                        out: self.scratch.d_final_norm.ptr(),
                        rows: num_segs as i32,
                        width: h as i32,
                        ..Default::default()
                    };
                    self.launch_pdl(
                        "ink2_gather_rows_bf16",
                        [num_segs as u32, (h as u32).div_ceil(256), 1],
                        [256, 1, 1],
                        &mut g,
                    )?;
                    self.scratch.d_final_norm.ptr()
                } else {
                    final_dst + ((norm_rows - tail_logits) * h * 2) as u64
                };
                if let Some(out_tok_ptr) = greedy_argmax_out_ptr.filter(|_| tail_logits <= MAX_SPEC_WIDTH) {
                    let spec_margin = if tail_logits > 1 {
                        std::env::var("INK_SPEC_MARGIN")
                            .ok()
                            .and_then(|s| s.parse::<f32>().ok())
                            .unwrap_or(0.0)
                            .max(0.0)
                    } else {
                        0.0
                    };
                    if let Some(ep) = &self.tp_ep {
                        let n_ranks = ep.n_ranks;
                        let chunk_v = if n_ranks == 2 {
                            (t_cfg.vocab_size / 2) & !15
                        } else {
                            (t_cfg.vocab_size / n_ranks) & !31
                        };
                        if chunk_v >= 16 {
                            let v_off = ep.rank * chunk_v;
                            let v_len = if ep.rank + 1 == n_ranks { t_cfg.vocab_size - v_off } else { chunk_v };
                            let local_unpad = t_cfg.unpadded_vocab_size.saturating_sub(v_off).min(v_len);
                            let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
                            let slice = self.weights.unembed_w.slice_rows(v_off, h);
                            let fused_sc = if save_verify_conv {
                                slice.gemm_softcap_f32_verify_split(&self.kernels, &self.stream, unembed_in, self.scratch.d_logits.ptr(), tail_logits, v_len, h, t_cfg.final_logit_softcapping, local_unpad, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?
                            } else {
                                slice.gemm_softcap_f32_ex_split(&self.kernels, &self.stream, unembed_in, self.scratch.d_logits.ptr(), tail_logits, v_len, h, t_cfg.final_logit_softcapping, local_unpad, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?
                            };
                            if !fused_sc {
                                let total_logits = (tail_logits * v_len) as u32;
                                let mut sc_args = Ink2SoftcapLogitsArgs {
                                    raw_logits: self.scratch.d_logits.ptr(),
                                    out_logits: self.scratch.d_logits.ptr(),
                                    tokens: tail_logits as i32,
                                    vocab_size: v_len as i32,
                                    unpadded_vocab: local_unpad as i32,
                                    input_is_bf16: 0,
                                    softcap: t_cfg.final_logit_softcapping,
                                    _pad: 0,
                                };
                                self.launch("ink2_softcap_logits", [total_logits.div_ceil(256), 1, 1], [256, 1, 1], &mut sc_args)?;
                            }
                            let draft_ptr = if spec_margin > 0.0 && tail_logits > 1 {
                                self.slot.draft_toks_ptr() + 4
                            } else {
                                0
                            };
                            return ep.launch_vocab_argmax_ex(
                                &self.kernels,
                                &self.stream,
                                (2 * t_cfg.num_visits()) as i32,
                                self.scratch.d_logits.ptr(),
                                draft_ptr,
                                out_tok_ptr,
                                tail_logits,
                                v_len,
                                v_off,
                                t_cfg.unpadded_vocab_size,
                                spec_margin,
                                i32::from(tail_logits > 1),
                            );
                        }
                    }
                    return self.weights.unembed_w.as_ref().launch_greedy_argmax_with_margin(
                        &self.kernels,
                        &self.stream,
                        unembed_in,
                        self.scratch.d_logits.ptr(),
                        out_tok_ptr,
                        if spec_margin > 0.0 { self.slot.draft_toks_ptr() } else { 0 },
                        spec_margin,
                        tail_logits,
                        t_cfg.vocab_size,
                        h,
                        t_cfg.final_logit_softcapping,
                        t_cfg.unpadded_vocab_size,
                    );
                }
                let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));
                let fused_softcap = if save_verify_conv {
                    self.weights.unembed_w.as_ref().gemm_softcap_f32_verify_split(
                        &self.kernels,
                        &self.stream,
                        unembed_in,
                        self.scratch.d_logits.ptr(),
                        tail_logits,
                        t_cfg.vocab_size,
                        h,
                        t_cfg.final_logit_softcapping,
                        t_cfg.unpadded_vocab_size,
                        mx_scr,
                        Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?
                } else {
                    self.weights.unembed_w.as_ref().gemm_softcap_f32_ex_split(
                        &self.kernels,
                        &self.stream,
                        unembed_in,
                        self.scratch.d_logits.ptr(),
                        tail_logits,
                        t_cfg.vocab_size,
                        h,
                        t_cfg.final_logit_softcapping,
                        t_cfg.unpadded_vocab_size,
                        mx_scr,
                        Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?
                };
                if !fused_softcap {
                    let total_logits = (tail_logits * t_cfg.vocab_size) as u32;
                    let mut sc_args = Ink2SoftcapLogitsArgs {
                        raw_logits: self.scratch.d_logits.ptr(),
                        out_logits: self.scratch.d_logits.ptr(),
                        tokens: tail_logits as i32,
                        vocab_size: t_cfg.vocab_size as i32,
                        unpadded_vocab: t_cfg.unpadded_vocab_size as i32,
                        input_is_bf16: 0,
                        softcap: t_cfg.final_logit_softcapping,
                        _pad: 0,
                    };
                    self.launch("ink2_softcap_logits", [total_logits.div_ceil(256), 1, 1], [256, 1, 1], &mut sc_args)?;
                }
            }
        }
        self.join_l2_prefetch(pending_pf)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_gpu(
        &self,
        layer_id: usize,
        visit: usize,
        next_layer_id: Option<usize>,
        n_rows: usize,
        start_pos: usize,
        use_pos_ptr: bool,
        in_partial_ptr: u64,
        out_partial_ptr: u64,
        cur_blocks: &mut Vec<u64>,
        block_pool_cursor: &mut usize,
        bank_ptrs: &[u64],
        precomp_bank: bool,
        commit_conv: bool,
        save_verify_conv: bool,
        pending_pf: &mut bool,
        batch_mode: BatchMode,
    ) -> Result<()> {
        let t_cfg = &self.cfg.text;
        let h = t_cfg.hidden_size;
        let q_dim = t_cfg.num_attention_heads * t_cfg.head_dim;
        let kv_dim = t_cfg.num_key_value_heads * t_cfg.head_dim;
        let lw: &DevLayerWeights = &self.weights.layers[layer_id];
        let is_local = lw.is_local;
        let stream_f32_bytes = (n_rows * h * 4) as u64;
        let stream_bf16_bytes = (n_rows * h * 2) as u64;
        let bank_len = bank_ptrs.len();
        let n_cur_blocks = cur_blocks.len();
        let mx_scr = Some((self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr()));

        let has_blocks = n_cur_blocks > 0;
        let same_qkv_src: bool;
        if bank_len > 0 && lw.controllers.is_some() && t_cfg.loop_config.is_some() {
            let ctrls = lw.controllers.as_ref().unwrap();
            let lc = t_cfg.loop_config.as_ref().unwrap();
            same_qkv_src = false;
            let mut sources = [0u64; 10];
            for (bi, &bp) in cur_blocks.iter().enumerate() {
                sources[bi] = bp;
            }
            sources[n_cur_blocks] = in_partial_ptr;
            let c_idx = layer_id - lc.core_start;
            let n_dest_q = if is_local { 1 } else { 3 };
            let d0 = self.scratch.d_ares_f32.ptr();
            let dests = if is_local { [d0, d0, d0] } else { [d0, d0 + stream_f32_bytes, d0 + 2 * stream_f32_bytes] };
            let norms = if is_local {
                let an = lw.attn_norm.as_ref().unwrap().ptr();
                [an, an, an]
            } else {
                [
                    lw.q_input_norm.as_ref().unwrap().ptr(),
                    lw.k_input_norm.as_ref().unwrap().ptr(),
                    lw.v_input_norm.as_ref().unwrap().ptr(),
                ]
            };
            let norm_outs = [self.scratch.d_q_src.ptr(), self.scratch.d_k_src.ptr(), self.scratch.d_v_src.ptr()];
            let fp8_ctrl = ctrls[0].down.fp8_ptrs().is_some();
            let fast_ctrl_rows = if lc.gate_rank == 64 {
                if batch_mode == BatchMode::MultiSlotDecode { MAX_BATCH_SLOTS } else { 64 }
            } else {
                8
            };
            // `d_pass_msgs_*` holds `max_logit_rows` rows/projection (16 single-slot, 64 multi-slot);
            // prefills above that run the fused controller kernels without precompressed banks.
            let use_precomp = precomp_bank && n_rows <= fast_ctrl_rows.min(self.scratch.max_logit_rows);

            let mut bank_srcs = [0u64; 4];
            for (bi, &bp) in bank_ptrs.iter().enumerate().take(4) {
                bank_srcs[bi] = bp;
            }
            let mut dual = Ink2AttnResDualNormCatArgs {
                dest_sources: sources,
                dest_addend: 0,
                dest_queries: self.weights.attn_queries_scaled[layer_id - 1].ptr(),
                bank_sources: bank_srcs,
                msg_queries: self.weights.loop_attn_kv_queries[c_idx].ptr(),
                dest_out: self.scratch.d_ares_f32.ptr(),
                msg_out: self.scratch.d_loop_msgs_f32.ptr(),
                norm_cats_out: self.scratch.d_ctrl_norm_cat.ptr(),
                num_dest_sources: (n_cur_blocks + 1) as i32,
                num_bank_sources: if use_precomp { 0 } else { bank_len as i32 },
                n_dest_q,
                n_mods: 3,
                tokens: n_rows as i32,
                hidden: h as i32,
                normalize_values: i32::from(t_cfg.attn_res_normalize_values),
                ares_eps: t_cfg.rms_norm_eps,
                ctrl_eps: t_cfg.rms_norm_eps,
                _pad: i32::from(use_precomp),
            };
            let dual_gy = if use_precomp { 1 } else { 2 };
            let use_288 = h == 2304 && !env_flag("INK_ARES_256");
            self.launch(
                if use_288 { "ink2_attn_res_dual_2304" } else { "ink2_attn_res_dual_norm_cat" },
                [n_rows as u32, dual_gy, 1],
                [if use_288 { 288 } else { 256 }, 1, 1],
                &mut dual,
            )?;

            if fp8_ctrl && n_rows <= fast_ctrl_rows {
                let nc_base = self.scratch.d_ctrl_norm_cat.ptr();
                let (dest_norms, dest_stride, msgs, msg_norms, msg_stride) = if use_precomp {
                    let dn = if is_local {
                        [nc_base, nc_base, nc_base]
                    } else {
                        [nc_base, nc_base + stream_bf16_bytes, nc_base + 2 * stream_bf16_bytes]
                    };
                    let s0 = 4 * c_idx;
                    let mf_base = self.scratch.d_pass_msgs_f32.ptr();
                    let mn_base = self.scratch.d_pass_msgs_norm.ptr();
                    (
                        dn,
                        h as i32,
                        [
                            mf_base + (s0 as u64) * stream_f32_bytes,
                            mf_base + ((s0 + 1) as u64) * stream_f32_bytes,
                            mf_base + ((s0 + 2) as u64) * stream_f32_bytes,
                        ],
                        [
                            mn_base + (s0 as u64) * stream_bf16_bytes,
                            mn_base + ((s0 + 1) as u64) * stream_bf16_bytes,
                            mn_base + ((s0 + 2) as u64) * stream_bf16_bytes,
                        ],
                        h as i32,
                    )
                } else {
                    let cat_step = 2 * stream_bf16_bytes;
                    let m0 = self.scratch.d_loop_msgs_f32.ptr();
                    (
                        [nc_base, nc_base + cat_step, nc_base + 2 * cat_step],
                        (2 * h) as i32,
                        [m0, m0 + stream_f32_bytes, m0 + 2 * stream_f32_bytes],
                        [
                            nc_base + (h * 2) as u64,
                            nc_base + cat_step + (h * 2) as u64,
                            nc_base + 2 * cat_step + (h * 2) as u64,
                        ],
                        (2 * h) as i32,
                    )
                };
                let (dc0, ds0) = ctrls[0].down.fp8_ptrs().unwrap();
                let (dc1, ds1) = ctrls[1].down.fp8_ptrs().unwrap();
                let (dc2, ds2) = ctrls[2].down.fp8_ptrs().unwrap();
                let (gc0, gs0) = ctrls[0].gain_forget.fp8_ptrs().unwrap();
                let (gc1, gs1) = ctrls[1].gain_forget.fp8_ptrs().unwrap();
                let (gc2, gs2) = ctrls[2].gain_forget.fp8_ptrs().unwrap();
                let mut cf = Ink2CtrlClusterFp8Args {
                    dests,
                    dest_norms,
                    msgs,
                    msg_norms,
                    down_codes: [dc0, dc1, dc2],
                    down_scales: [ds0, ds1, ds2],
                    gf_codes: [gc0, gc1, gc2],
                    gf_scales: [gs0, gs1, gs2],
                    norm_ws: norms,
                    norm_outs,
                    scratch_hs: self.scratch.d_ctrl_lat.ptr(),
                    ctrl_outs: self.scratch.d_ctrl_out_f32.ptr(),
                    ctrs: self.scratch.d_splitk_ctrs.ptr(),
                    dest_norm_stride: dest_stride,
                    msg_norm_stride: msg_stride,
                    tokens: n_rows as i32,
                    hidden: h as i32,
                    rank: lc.gate_rank as i32,
                    n_mods: 3,
                    norm_eps: t_cfg.rms_norm_eps,
                    _pad: 0,
                };
                if self.use_cluster_ctrl && n_rows <= 8 && lc.gate_rank == 64 && h <= 4096 {
                    let c_w = if env_flag("INK_CLUSTER8") { 8 } else { 16 };
                    self.launch_cluster8("ink2_ctrl_cluster8_fp8", [c_w, 1, 3], [256, 1, 1], &mut cf)?;
                } else if h == 2304 && lc.gate_rank == 64 && n_rows <= 16 && n_rows * 3 <= 64 && env_flag("INK_WEIGHT_ONCE_CTRL") {
                    self.launch("ink2_ctrl_down_rows8_fp8", [1, 8, 3], [256, 1, 1], &mut cf)?;
                    self.launch("ink2_ctrl_up_rows8_fp8", [1, 36, 3], [256, 1, 1], &mut cf)?;
                } else {
                    let fast_ctrl = env_default_on("LUNATIC_INK_FAST_CTRL")
                        && h == 2304
                        && lc.gate_rank == 64
                        && n_rows * 3 <= 256;
                    let (down_gy, down_blk) = if fast_ctrl {
                        ((lc.gate_rank as u32).div_ceil(4).max(1), 128u32)
                    } else {
                        ((lc.gate_rank as u32).div_ceil(8).max(1), 256u32)
                    };
                    let up_gy = if fast_ctrl {
                        9
                    } else if lc.gate_rank == 64 && n_rows * 3 <= 256 && (h as u32).div_ceil(16) <= 256 {
                        (h as u32).div_ceil(16).max(1)
                    } else {
                        1
                    };
                    if fast_ctrl && env_default_on("LUNATIC_INK_CTRL_LUT") {
                        cf._pad |= 1;
                    }
                    self.launch("ink2_ctrl_down_rows8_fp8", [n_rows as u32, down_gy, 3], [down_blk, 1, 1], &mut cf)?;
                    self.launch("ink2_ctrl_up_rows8_fp8", [n_rows as u32, up_gy, 3], [256, 1, 1], &mut cf)?;
                }
            } else if fp8_ctrl {
                let m0 = self.scratch.d_loop_msgs_f32.ptr();
                let msgs = [m0, m0 + stream_f32_bytes, m0 + 2 * stream_f32_bytes];
                let nc_bytes = (n_rows * 2 * h * 2) as u64;
                let sh_bytes = (n_rows * lc.gate_rank * 2) as u64;
                for mi in 0..3 {
                    let nc_ptr = self.scratch.d_ctrl_norm_cat.ptr() + (mi as u64) * nc_bytes;
                    let sh_ptr = self.scratch.d_ctrl_lat.ptr() + (mi as u64) * sh_bytes;
                    ctrls[mi].down.as_ref().gemm_bf16_ex_split(&self.kernels, &self.stream, nc_ptr, sh_ptr, n_rows, lc.gate_rank, 2 * h, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
                    ctrls[mi].gain_forget.as_ref().gemm_bf16_ex_split(&self.kernels, &self.stream, sh_ptr, self.scratch.d_ctrl_out_f32.ptr(), n_rows, 2 * h, lc.gate_rank, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
                    let mut ap = Ink2CtrlBatchArgs {
                        dests: [dests[mi], 0, 0],
                        msgs: [msgs[mi], 0, 0],
                        norm_ws: [norms[mi], 0, 0],
                        ctrl_outs: self.scratch.d_ctrl_out_f32.ptr(),
                        norm_outs: [norm_outs[mi], 0, 0],
                        tokens: n_rows as i32,
                        hidden: h as i32,
                        rank: -1,
                        n_mods: 1,
                        ctrl_eps: t_cfg.rms_norm_eps,
                        norm_eps: t_cfg.rms_norm_eps,
                        ..Default::default()
                    };
                    self.launch("ink2_ctrl_apply_gates_rmsnorm", [n_rows as u32, 1, 1], [256, 1, 1], &mut ap)?;
                }
            } else {
                let nc_base = self.scratch.d_ctrl_norm_cat.ptr();
                let m0 = self.scratch.d_loop_msgs_f32.ptr();
                let (msgs, pre_dn, pre_mn) = if use_precomp {
                    let dn = if is_local {
                        [nc_base, nc_base, nc_base]
                    } else {
                        [nc_base, nc_base + stream_bf16_bytes, nc_base + 2 * stream_bf16_bytes]
                    };
                    let s0 = 4 * c_idx;
                    let mf_base = self.scratch.d_pass_msgs_f32.ptr();
                    let mn_base = self.scratch.d_pass_msgs_norm.ptr();
                    (
                        [
                            mf_base + (s0 as u64) * stream_f32_bytes,
                            mf_base + ((s0 + 1) as u64) * stream_f32_bytes,
                            mf_base + ((s0 + 2) as u64) * stream_f32_bytes,
                        ],
                        dn,
                        [
                            mn_base + (s0 as u64) * stream_bf16_bytes,
                            mn_base + ((s0 + 1) as u64) * stream_bf16_bytes,
                            mn_base + ((s0 + 2) as u64) * stream_bf16_bytes,
                        ],
                    )
                } else {
                    ([m0, m0 + stream_f32_bytes, m0 + 2 * stream_f32_bytes], [0; 3], [0; 3])
                };
                let gain_ptrs = [ctrls[0].bf16_gain_ptr().unwrap(), ctrls[1].bf16_gain_ptr().unwrap(), ctrls[2].bf16_gain_ptr().unwrap()];
                let forget_ptrs = [ctrls[0].bf16_forget_ptr().unwrap(), ctrls[1].bf16_forget_ptr().unwrap(), ctrls[2].bf16_forget_ptr().unwrap()];
                let mut cba = Ink2CtrlBatchArgs {
                    dests,
                    msgs,
                    down_ws: [ctrls[0].bf16_down_ptr().unwrap(), ctrls[1].bf16_down_ptr().unwrap(), ctrls[2].bf16_down_ptr().unwrap()],
                    gain_ws: if use_precomp { pre_mn } else { [0; 3] },
                    forget_ws: if use_precomp { pre_dn } else { [0; 3] },
                    norm_ws: norms,
                    norm_cats: nc_base,
                    scratch_hs: self.scratch.d_ctrl_lat.ptr(),
                    ctrl_outs: self.scratch.d_ctrl_out_f32.ptr(),
                    norm_outs,
                    tokens: n_rows as i32,
                    hidden: h as i32,
                    rank: lc.gate_rank as i32,
                    n_mods: 3,
                    ctrl_eps: t_cfg.rms_norm_eps,
                    norm_eps: t_cfg.rms_norm_eps,
                };
                if n_rows > 128 {
                    let nc_bytes = (n_rows * 2 * h * 2) as u64;
                    let sh_bytes = (n_rows * lc.gate_rank * 2) as u64;
                    for mi in 0..3 {
                        let nc_ptr = nc_base + (mi as u64) * nc_bytes;
                        let sh_ptr = self.scratch.d_ctrl_lat.ptr() + (mi as u64) * sh_bytes;
                        launch_bf16_linear(&self.kernels, &self.stream, nc_ptr, cba.down_ws[mi], sh_ptr, n_rows, lc.gate_rank, 2 * h)?;
                        launch_bf16_linear(&self.kernels, &self.stream, sh_ptr, gain_ptrs[mi], self.scratch.d_ctrl_out_f32.ptr(), n_rows, 2 * h, lc.gate_rank)?;
                        let mut ap = Ink2CtrlBatchArgs {
                            dests: [cba.dests[mi], 0, 0],
                            msgs: [cba.msgs[mi], 0, 0],
                            norm_ws: [cba.norm_ws[mi], 0, 0],
                            ctrl_outs: self.scratch.d_ctrl_out_f32.ptr(),
                            norm_outs: [cba.norm_outs[mi], 0, 0],
                            tokens: n_rows as i32,
                            hidden: h as i32,
                            rank: -1,
                            n_mods: 1,
                            ctrl_eps: t_cfg.rms_norm_eps,
                            norm_eps: t_cfg.rms_norm_eps,
                            ..Default::default()
                        };
                        self.launch("ink2_ctrl_apply_gates_rmsnorm", [n_rows as u32, 1, 1], [256, 1, 1], &mut ap)?;
                    }
                } else if self.use_cluster_ctrl && n_rows <= 8 && lc.gate_rank == 64 && h <= 4096 {
                    cba.gain_ws = gain_ptrs;
                    cba.forget_ws = forget_ptrs;
                    self.launch_cluster8("ink2_ctrl_fused_cluster8", [8, 1, 3], [256, 1, 1], &mut cba)?;
                } else if n_rows <= 16 && (h as u32).div_ceil(16) <= 256 {
                    self.launch("ink2_ctrl_down_batched", [n_rows as u32, (lc.gate_rank as u32).div_ceil(8), 3], [256, 1, 1], &mut cba)?;
                    cba.gain_ws = gain_ptrs;
                    cba.forget_ws = forget_ptrs;
                    cba.down_ws[0] = self.scratch.d_splitk_ctrs.ptr();
                    let up_gy = (h as u32).div_ceil(16).max(1);
                    self.launch("ink2_ctrl_up_batched", [n_rows as u32, up_gy, 3], [256, 1, 1], &mut cba)?;
                } else {
                    cba.gain_ws = [0; 3];
                    cba.forget_ws = [0; 3];
                    self.launch("ink2_ctrl_down_batched", [n_rows as u32, (lc.gate_rank as u32).div_ceil(8), 3], [256, 1, 1], &mut cba)?;
                    cba.gain_ws = gain_ptrs;
                    cba.forget_ws = forget_ptrs;
                    cba.down_ws[0] = 0;
                    self.launch("ink2_ctrl_up_batched", [n_rows as u32, (h as u32).div_ceil(16), 3], [256, 1, 1], &mut cba)?;
                    self.launch("ink2_rms_norm_batched3", [n_rows as u32, 1, 3], [256, 1, 1], &mut cba)?;
                }
            }
        } else if has_blocks {
            let mut sources = [0u64; 10];
            for (bi, &bp) in cur_blocks.iter().enumerate() {
                sources[bi] = bp;
            }
            sources[n_cur_blocks] = in_partial_ptr;
            same_qkv_src = is_local;
            let (norm_ws, norm_outs, n_q) = if is_local {
                ([lw.attn_norm.as_ref().unwrap().ptr(), 0, 0], [self.scratch.d_q_src.ptr(), 0, 0], 1)
            } else {
                (
                    [
                        lw.q_input_norm.as_ref().unwrap().ptr(),
                        lw.k_input_norm.as_ref().unwrap().ptr(),
                        lw.v_input_norm.as_ref().unwrap().ptr(),
                    ],
                    [self.scratch.d_q_src.ptr(), self.scratch.d_k_src.ptr(), self.scratch.d_v_src.ptr()],
                    3,
                )
            };
            let mut arn = Ink2AttnResNormArgs {
                sources,
                partial_addend: 0,
                queries: self.weights.attn_queries_scaled[layer_id - 1].ptr(),
                norm_weights: norm_ws,
                norm_outs,
                num_sources: (n_cur_blocks + 1) as i32,
                n_q,
                tokens: n_rows as i32,
                hidden: h as i32,
                normalize_values: i32::from(t_cfg.attn_res_normalize_values),
                ares_eps: t_cfg.rms_norm_eps,
                norm_eps: t_cfg.rms_norm_eps,
                _pad: 0,
            };
            let use_288 = h == 2304 && !env_flag("INK_ARES_256");
            self.launch(
                if use_288 { "ink2_attn_res_rmsnorm_2304" } else { "ink2_attn_res_rmsnorm_fwd" },
                [n_rows as u32, 1, 1],
                [if use_288 { 288 } else { 256 }, 1, 1],
                &mut arn,
            )?;
        } else if is_local {
            same_qkv_src = true;
            let mut rn = Ink2RmsNormArgs {
                x: in_partial_ptr,
                weight: lw.attn_norm.as_ref().unwrap().ptr(),
                out: self.scratch.d_q_src.ptr(),
                rows: n_rows as i32,
                dim: h as i32,
                eps: t_cfg.rms_norm_eps,
                input_is_f32: 0,
            };
            self.launch("ink2_rms_norm_bf16", [n_rows as u32, 1, 1], [256, 1, 1], &mut rn)?;
        } else {
            same_qkv_src = false;
            let mut cba = Ink2CtrlBatchArgs {
                norm_cats: in_partial_ptr,
                ctrl_outs: 0,
                norm_ws: [
                    lw.q_input_norm.as_ref().unwrap().ptr(),
                    lw.k_input_norm.as_ref().unwrap().ptr(),
                    lw.v_input_norm.as_ref().unwrap().ptr(),
                ],
                norm_outs: [self.scratch.d_q_src.ptr(), self.scratch.d_k_src.ptr(), self.scratch.d_v_src.ptr()],
                tokens: n_rows as i32,
                hidden: h as i32,
                n_mods: 3,
                norm_eps: t_cfg.rms_norm_eps,
                ..Default::default()
            };
            self.launch("ink2_rms_norm_batched3", [n_rows as u32, 1, 3], [256, 1, 1], &mut cba)?;
        }

        let k_src_ptr = if same_qkv_src { self.scratch.d_q_src.ptr() } else { self.scratch.d_k_src.ptr() };
        let v_src_ptr = if same_qkv_src { self.scratch.d_q_src.ptr() } else { self.scratch.d_v_src.ptr() };
        if same_qkv_src {
            if save_verify_conv {
                lw.q_all_pack.as_ref().gemm_bf16_verify_split(&self.kernels, &self.stream, self.scratch.d_q_src.ptr(), self.scratch.d_qpack_tmp.ptr(), n_rows, lw.full_pack_rows, h, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
            } else {
                lw.q_all_pack.as_ref().gemm_bf16_ex_split(&self.kernels, &self.stream, self.scratch.d_q_src.ptr(), self.scratch.d_qpack_tmp.ptr(), n_rows, lw.full_pack_rows, h, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
            }
        } else if n_rows <= MAX_SPEC_WIDTH && h >= 128 && (h & 127) == 0 && !env_flag("INK_NO_SEG_GEMM") {
            // Single-launch 3-segment `ink2_rows_gemm` (`q_only_pack + wk_pack + wv_pack`, `-180` launches/pass!)
            let s0 = lw.q_all_pack.as_ref().rows_gemm_seg(self.scratch.d_q_src.ptr(), self.scratch.d_qpack_tmp.ptr(), lw.q_only_pack_rows, 0, false);
            let s1 = lw.q_all_pack.slice_rows(lw.wk_row_offset, h).rows_gemm_seg(k_src_ptr, self.scratch.d_k_raw.ptr(), lw.kv_pack_rows, s0.tile_end, false);
            let s2 = lw.q_all_pack.slice_rows(lw.wv_row_offset, h).rows_gemm_seg(v_src_ptr, self.scratch.d_v_raw.ptr(), lw.kv_pack_rows, s1.tile_end, false);
            LinearWeightRef::launch_rows_gemm_segments(&[s0, s1, s2], &self.kernels, &self.stream, n_rows, h, 0, 0.0, 0, 0)?;
        } else if save_verify_conv {
            lw.q_all_pack.as_ref().gemm_bf16_verify_split(&self.kernels, &self.stream, self.scratch.d_q_src.ptr(), self.scratch.d_qpack_tmp.ptr(), n_rows, lw.q_only_pack_rows, h, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
            lw.q_all_pack.slice_rows(lw.wk_row_offset, h).gemm_bf16_verify_split(&self.kernels, &self.stream, k_src_ptr, self.scratch.d_k_raw.ptr(), n_rows, lw.kv_pack_rows, h, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
            lw.q_all_pack.slice_rows(lw.wv_row_offset, h).gemm_bf16_verify_split(&self.kernels, &self.stream, v_src_ptr, self.scratch.d_v_raw.ptr(), n_rows, lw.kv_pack_rows, h, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
        } else {
            lw.q_all_pack.as_ref().gemm_bf16_ex_split(&self.kernels, &self.stream, self.scratch.d_q_src.ptr(), self.scratch.d_qpack_tmp.ptr(), n_rows, lw.q_only_pack_rows, h, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
            lw.q_all_pack.slice_rows(lw.wk_row_offset, h).gemm_bf16_ex_split(&self.kernels, &self.stream, k_src_ptr, self.scratch.d_k_raw.ptr(), n_rows, lw.kv_pack_rows, h, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
            lw.q_all_pack.slice_rows(lw.wv_row_offset, h).gemm_bf16_ex_split(&self.kernels, &self.stream, v_src_ptr, self.scratch.d_v_raw.ptr(), n_rows, lw.kv_pack_rows, h, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
        }

        let fuse_combine_sconv = self.tp_ep.is_none() && t_cfg.sconv_kernel_size <= 8;
        let is_mslot_dec = batch_mode == BatchMode::MultiSlotDecode;
        let ragged_segs = match batch_mode {
            BatchMode::RaggedPrefill { num_segs } => Some(num_segs),
            _ => None,
        };
        let inline_m1_commit = commit_conv && (n_rows == 1 || is_mslot_dec) && t_cfg.head_dim <= 128 && t_cfg.sconv_kernel_size <= 8;
        let vslot = &self.slot.visits[visit];
        let (k_conv_ptr, v_conv_ptr, attn_conv_ptr, mlp_conv_ptr, k_cache_ptr, v_cache_ptr, eff_cache_mode, eff_cache_cap, pos_ptr) =
            if is_mslot_dec || ragged_segs.is_some() {
                let ms = self.mslot.as_ref().expect("mslot");
                let cm = if is_local { ms.local_cache_mode } else { ms.global_cache_mode };
                let cc = if is_local { ms.ring_cap } else { ms.slot_ctx_cap };
                let pp = if ragged_segs.is_some() {
                    ms.ragged_tok_slot_pos_ptr()
                } else {
                    ms.pos_ptr()
                };
                (
                    ms.visit_ptr_array(visit, 0),
                    ms.visit_ptr_array(visit, 1),
                    ms.visit_ptr_array(visit, 2),
                    ms.visit_ptr_array(visit, 3),
                    ms.visit_ptr_array(visit, 4),
                    ms.visit_ptr_array(visit, 5),
                    cm,
                    cc,
                    pp,
                )
            } else {
                (
                    vslot.k_conv_ptr,
                    vslot.v_conv_ptr,
                    vslot.attn_conv_ptr,
                    vslot.mlp_conv_ptr,
                    vslot.k_ptr,
                    vslot.v_ptr,
                    vslot.cache_mode,
                    vslot.cache_cap,
                    if use_pos_ptr { self.slot.pos_ptr() } else { 0 },
                )
            };
        let log_floor = if !is_local { t_cfg.log_scaling_n_floor.unwrap_or(0) as i32 } else { 0 };
        let (save_k_ptr, save_v_ptr) = if save_verify_conv {
            (self.scratch.verify_conv_ptrs[visit][0], self.scratch.verify_conv_ptrs[visit][1])
        } else if (commit_conv && !inline_m1_commit && same_qkv_src) || (ragged_segs.is_some() && same_qkv_src) {
            (self.scratch.d_k_raw.ptr(), self.scratch.d_v_raw.ptr())
        } else {
            (0, 0)
        };

        let seg_dec = match batch_mode {
            BatchMode::SegmentedDecision { n_segs, max_seg_len, seg_frame_ptr } => Some((n_segs, max_seg_len, seg_frame_ptr)),
            _ => None,
        };
        let prep_pad = if seg_dec.is_some() {
            0x40000
        } else if ragged_segs.is_some() {
            0x20000
        } else if is_mslot_dec {
            0x10000 | 1
        } else if inline_m1_commit {
            0x10000
        } else {
            0
        };
        let prep_pos_ptr = seg_dec.map(|(_, _, p)| p).unwrap_or(pos_ptr);
        let mut prep = Ink2AttnPrepArgs {
            qpack: self.scratch.d_qpack_tmp.ptr(),
            k_in: if same_qkv_src { 0 } else { self.scratch.d_k_raw.ptr() },
            v_in: if same_qkv_src { 0 } else { self.scratch.d_v_raw.ptr() },
            q_scale: lw.q_clip_scale.ptr(),
            rel_scale: lw.rel_clip_scale.ptr(),
            k_sconv_w: lw.k_sconv_w.ptr(),
            v_sconv_w: lw.v_sconv_w.ptr(),
            k_dyn_w: 0,
            v_dyn_w: 0,
            k_conv_cache: k_conv_ptr,
            v_conv_cache: v_conv_ptr,
            pos_ptr: prep_pos_ptr,
            q_clipped: self.scratch.d_q_clip.ptr(),
            r_clipped: self.scratch.d_r_clip.ptr(),
            gate_out: self.scratch.d_gate_raw.ptr(),
            sink_out: self.scratch.d_sink_raw.ptr(),
            save_k: save_k_ptr,
            save_v: save_v_ptr,
            k_cache: k_cache_ptr,
            v_cache: v_cache_ptr,
            tokens: n_rows as i32,
            n_heads: t_cfg.num_attention_heads as i32,
            n_kv_heads: t_cfg.num_key_value_heads as i32,
            head_dim: t_cfg.head_dim as i32,
            d_rel: t_cfg.d_rel as i32,
            kernel: t_cfg.sconv_kernel_size as i32,
            is_dynamic: i32::from(!is_local),
            has_packed_kv: i32::from(same_qkv_src),
            start_pos: start_pos as i32,
            log_floor,
            cache_is_ring: eff_cache_mode,
            cache_cap: eff_cache_cap as i32,
            log_alpha: t_cfg.log_scaling_alpha,
            qk_clip: t_cfg.qk_l2_clip_threshold,
            rel_clip: t_cfg.rel_l2_clip_threshold,
            clip_eps: 1e-6,
            rms_eps: t_cfg.rms_norm_eps,
            _pad: prep_pad,
        };
        self.launch_pdl(
            "ink2_attn_prep_fused",
            [n_rows as u32, (t_cfg.num_attention_heads + t_cfg.num_key_value_heads) as u32, 1],
            [128, 1, 1],
            &mut prep,
        )?;

        if let Some(nsegs) = ragged_segs {
            let ms = self.mslot.as_ref().unwrap();
            let sconv_in_stride = if same_qkv_src { 0 } else { lw.kv_pack_rows as i32 };
            let mut kc = Ink2VisElemArgs {
                x: k_conv_ptr,
                y: self.scratch.d_k_raw.ptr(),
                z: ms.ragged_seg_bounds_ptr(),
                out: 0,
                rows: nsegs as i32,
                width: kv_dim as i32,
                h_super: t_cfg.sconv_kernel_size as i32,
                w_super: sconv_in_stride,
                ..Default::default()
            };
            self.launch_pdl("ink2_sconv_commit_ragged", [(kv_dim as u32).div_ceil(256), nsegs as u32, 1], [256, 1, 1], &mut kc)?;
            let mut vc = kc;
            vc.x = v_conv_ptr;
            vc.y = self.scratch.d_v_raw.ptr();
            self.launch_pdl("ink2_sconv_commit_ragged", [(kv_dim as u32).div_ceil(256), nsegs as u32, 1], [256, 1, 1], &mut vc)?;
        } else if commit_conv && !inline_m1_commit {
            let sconv_in_stride = if same_qkv_src { 0 } else { lw.kv_pack_rows as i32 };
            let mut kc = Ink2SconvCommitArgs {
                verify_x: self.scratch.d_k_raw.ptr(),
                cache: vslot.k_conv_ptr,
                accepted: n_rows as i32,
                dim: kv_dim as i32,
                kernel: t_cfg.sconv_kernel_size as i32,
                _pad: sconv_in_stride,
            };
            self.launch("ink2_sconv_commit", [(kv_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut kc)?;
            let mut vc = Ink2SconvCommitArgs {
                verify_x: self.scratch.d_v_raw.ptr(),
                cache: vslot.v_conv_ptr,
                accepted: n_rows as i32,
                dim: kv_dim as i32,
                kernel: t_cfg.sconv_kernel_size as i32,
                _pad: sconv_in_stride,
            };
            self.launch("ink2_sconv_commit", [(kv_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut vc)?;
        }

        let fast_gqa = t_cfg.head_dim == 128 && t_cfg.d_rel <= 32 && lw.rel_extent <= 1024;
        let group = t_cfg.num_attention_heads / t_cfg.num_key_value_heads;
        let mut gqa = Ink2GqaArgs {
            q_clipped: self.scratch.d_q_clip.ptr(),
            k_conv: 0,
            v_conv: 0,
            r_clipped: self.scratch.d_r_clip.ptr(),
            rel_proj: lw.rel_proj.ptr(),
            gate_raw: self.scratch.d_gate_raw.ptr(),
            sink_raw: self.scratch.d_sink_raw.ptr(),
            k_cache: k_cache_ptr,
            v_cache: v_cache_ptr,
            out: self.scratch.d_gqa_out.ptr(),
            pos_ptr,
            start_pos: start_pos as i32,
            tokens: n_rows as i32,
            n_heads: t_cfg.num_attention_heads as i32,
            n_kv_heads: t_cfg.num_key_value_heads as i32,
            head_dim: t_cfg.head_dim as i32,
            d_rel: t_cfg.d_rel as i32,
            rel_extent: lw.rel_extent as i32,
            is_local: i32::from(is_local),
            sliding_window: t_cfg.sliding_window_size as i32,
            cache_is_ring: eff_cache_mode,
            cache_cap: eff_cache_cap as i32,
            qk_clip: t_cfg.qk_l2_clip_threshold,
            rms_eps: t_cfg.rms_norm_eps,
            _pad: if ragged_segs.is_some() { -2 } else if is_mslot_dec { 101 } else if fast_gqa { 1 } else { 2 },
        };
        if let Some((n_segs, max_seg_len, seg_frame_ptr)) = seg_dec {
            gqa.pos_ptr = seg_frame_ptr;
            gqa._pad = 0x80000;
            if group == 3 {
                self.launch(
                    "ink2_gqa_prefill_tc",
                    [(max_seg_len as u32).div_ceil(64), t_cfg.num_key_value_heads as u32, n_segs as u32],
                    [384, 1, 1],
                    &mut gqa,
                )?;
            } else {
                self.launch(
                    "ink2_gqa_prefill_tc",
                    [(max_seg_len as u32).div_ceil(64), t_cfg.num_attention_heads as u32, n_segs as u32],
                    [128, 1, 1],
                    &mut gqa,
                )?;
            }
        } else if is_mslot_dec && fast_gqa && group == 3 && t_cfg.d_rel <= 16 {
            let num_splits: u32 = if is_local { 4 } else { 8 };
            gqa.k_conv = self.scratch.d_attn_splitk.ptr();
            gqa.v_conv = 0;
            gqa._pad = 0x10000 | (num_splits as i32);
            self.launch_pdl(
                "ink2_gqa_verify_tc_splitk",
                [t_cfg.num_key_value_heads as u32, num_splits, n_rows as u32],
                [64, 1, 1],
                &mut gqa,
            )?;
            self.launch_pdl("ink2_gqa_splitk_reduce", [n_rows as u32, t_cfg.num_attention_heads as u32, 1], [128, 1, 1], &mut gqa)?;
        } else if ragged_segs.is_some() {
            self.launch_pdl(
                "ink2_gqa_rel_sink_fwd",
                [n_rows as u32, t_cfg.num_attention_heads as u32, 1],
                [if fast_gqa { 256 } else { 128 }, 1, 1],
                &mut gqa,
            )?;
        } else if fast_gqa && t_cfg.d_rel <= 16 && n_rows >= 64 && !is_mslot_dec {
            if env_default_on("LUNATIC_INK_PREFILL_FAST") {
                gqa._pad |= 0x40000;
            }
            if env_default_on("LUNATIC_INK_VERIFY_SKIP_UNIT_RESCALE") {
                gqa._pad |= 0x100000;
            }
            // `ink2_gqa_prefill_fp8_tc` uses Blackwell `QMMA.SF.16832` (`#if LF_ARCH >= 1200`);
            // on Ada (`sm_89`) and Ampere (`sm_86`) `ink2_gqa_prefill_tc` (HMMA BF16) is native.
            let use_fp8_fa = (self.sm.has_nvfp4_hw() || self.force_fp8_prefill_attn)
                && self.opts.fp8_prefill_attn_auto
                && !is_local
                && vslot.cache_mode == 2
                && group == 3
                && (start_pos + n_rows > FP8_PREFILL_ATTN_KEY_THRESHOLD || self.force_fp8_prefill_attn);
            if use_fp8_fa {
                self.launch(
                    "ink2_gqa_prefill_fp8_tc",
                    [(n_rows as u32).div_ceil(64), t_cfg.num_key_value_heads as u32, 1],
                    [384, 1, 1],
                    &mut gqa,
                )?;
            } else if group == 3 {
                self.launch(
                    "ink2_gqa_prefill_tc",
                    [(n_rows as u32).div_ceil(64), t_cfg.num_key_value_heads as u32, 1],
                    [384, 1, 1],
                    &mut gqa,
                )?;
            } else {
                self.launch(
                    "ink2_gqa_prefill_tc",
                    [(n_rows as u32).div_ceil(64), t_cfg.num_attention_heads as u32, 1],
                    [128, 1, 1],
                    &mut gqa,
                )?;
            }
        } else if fast_gqa && group == 3 && t_cfg.d_rel <= 16 && !is_local && !is_mslot_dec
            && (use_pos_ptr || start_pos >= 256)
            && (n_rows == 1 || (self.match_decode_gqa && save_verify_conv))
        {
            let num_splits: u32 = if self.kernels.sm_count >= 128 { 32 } else { 16 };
            gqa.k_conv = self.scratch.d_attn_splitk.ptr();
            gqa.v_conv = 0;
            gqa._pad = 0x20000 | (num_splits as i32);
            self.launch_pdl("ink2_gqa_decode_g3_splitk", [n_rows as u32, t_cfg.num_key_value_heads as u32, num_splits], [256, 1, 1], &mut gqa)?;
            self.launch_pdl("ink2_gqa_splitk_reduce", [n_rows as u32, t_cfg.num_attention_heads as u32, 1], [128, 1, 1], &mut gqa)?;
        } else if fast_gqa && group == 3 && t_cfg.d_rel <= 16 && n_rows * group <= 96 && !is_mslot_dec && (use_pos_ptr || start_pos + n_rows >= 256) {
            let num_splits: u32 = if is_local {
                16
            } else if self.kernels.sm_count >= 128 || self.slot.ctx_cap > 40_960 {
                32
            } else {
                16
            };
            let per_row = self.match_decode_gqa && is_local && save_verify_conv && n_rows > 1;
            let fast_global_verify = !is_local && env_default_on("LUNATIC_INK_FAST_GLOBAL_VERIFY");
            let fast_swa_verify = is_local && env_default_on("LUNATIC_INK_FAST_SWA_VERIFY");
            let inline_gqa = !per_row && n_rows <= 8 && env_flag("INK_INLINE_GQA");
            let gqa_blk: u32 = if per_row || n_rows * group <= 32 {
                64
            } else if n_rows * group <= 64 {
                128
            } else {
                192
            };
            gqa.k_conv = self.scratch.d_attn_splitk.ptr();
            gqa.v_conv = if inline_gqa {
                self.scratch.d_splitk_ctrs.ptr() + (48 * 4)
            } else {
                0
            };
            gqa._pad = (num_splits as i32)
                | if per_row { 0x40000 } else { 0 }
                | if fast_global_verify { 0x200000 } else { 0 }
                | if !per_row && fast_swa_verify { 0x80000 } else { 0 }
                | if env_default_on("LUNATIC_INK_VERIFY_SKIP_UNIT_RESCALE") { 0x100000 } else { 0 };
            let swa_wo_pf = is_local
                && !*pending_pf
                && !self.use_l2_prefetch
                && self.tp_ep.is_some()
                && self.sm.has_cp_async()
                && batch_mode == BatchMode::SingleSlot
                && n_rows <= MAX_SPEC_WIDTH
                && env_default_on("LUNATIC_INK_OVERLAP_SWA_WO_PREFETCH");
            if swa_wo_pf {
                let (wp, wsz) = lw.wo.main_ptr_and_bytes();
                if wp != 0 && wsz > 0 {
                    self.ev_fork.record(&self.stream)?;
                    self.ev_fork.wait_on(&self.prefetch_stream)?;
                    let mut pa = Ink2PrefetchL2Args {
                        ptrs: [wp, 0, 0, 0, 0, 0, 0, 0],
                        sizes: [wsz.min(2 * 1024 * 1024), 0, 0, 0, 0, 0, 0, 0],
                    };
                    let cfg = LaunchConfig::new([16, 1, 1], [128, 1, 1], &self.prefetch_stream);
                    unsafe { self.kernels.launch("ink2_l2_prefetch_paced", &cfg, &mut pa)? };
                }
            }
            let slices = if per_row { n_rows as u32 } else { 1 };
            self.launch_pdl("ink2_gqa_verify_tc_splitk", [t_cfg.num_key_value_heads as u32, num_splits, slices], [gqa_blk, 1, 1], &mut gqa)?;
            if !inline_gqa {
                self.launch_pdl("ink2_gqa_splitk_reduce", [n_rows as u32, t_cfg.num_attention_heads as u32, 1], [128, 1, 1], &mut gqa)?;
            }
            if swa_wo_pf {
                let (wp, wsz) = lw.wo.main_ptr_and_bytes();
                if wp != 0 && wsz > 0 {
                    self.ev_join.record(&self.prefetch_stream)?;
                    self.ev_join.wait_on(&self.stream)?;
                }
            }
        } else {
            self.launch("ink2_gqa_rel_sink_fwd", [n_rows as u32, t_cfg.num_attention_heads as u32, 1], [if fast_gqa { 256 } else { 128 }, 1, 1], &mut gqa)?;
        }

        let is_boundary = layer_id.is_multiple_of(t_cfg.n_layers_per_attn_res_block);
        let num_m_src = if is_boundary { n_cur_blocks + 2 } else { n_cur_blocks + 1 };
        let fuse_post_attn_sconv = batch_mode == BatchMode::SingleSlot
            && n_rows <= MAX_SPEC_WIDTH
            && t_cfg.sconv_kernel_size == 4
            && (h & 3) == 0
            && h <= 2304
            && num_m_src <= 7
            && (!commit_conv || inline_m1_commit)
            && !env_flag("INK_NO_INLINE_ATTN_SCONV");
        let wo_dst = if save_verify_conv && self.scratch.verify_conv_ptrs[visit][2] != 0 {
            self.scratch.verify_conv_ptrs[visit][2]
        } else {
            self.scratch.d_attn_proj.ptr()
        };

        if save_verify_conv {
            lw.wo.as_ref().gemm_bf16_verify_split(&self.kernels, &self.stream, self.scratch.d_gqa_out.ptr(), wo_dst, n_rows, h, q_dim, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
        } else {
            lw.wo.as_ref().gemm_bf16_ex_split(&self.kernels, &self.stream, self.scratch.d_gqa_out.ptr(), wo_dst, n_rows, h, q_dim, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
        }
        if let Some(ep) = &self.tp_ep {
            let ar_pf_a = if batch_mode == BatchMode::SingleSlot && n_rows <= MAX_SPEC_WIDTH {
                let mut pf_a = [(0u64, 0u32); 8];
                if bank_len > 0 {
                    if let Some(ctrls) = lw.controllers.as_ref() {
                        pf_a[0] = ctrls[3].down.main_ptr_and_bytes();
                        pf_a[1] = ctrls[3].gain_forget.main_ptr_and_bytes();
                    }
                }
                pf_a[2] = (lw.gate_w.ptr(), lw.gate_w.len().min(u32::MAX as usize) as u32);
                self.launch_ar_l2_prefetch(pf_a)?
            } else {
                false
            };
            ep.launch_allreduce_bf16(
                &self.kernels,
                &self.stream,
                (2 * visit) as i32,
                wo_dst,
                0,
                0,
                wo_dst,
                0,
                0,
                0,
                n_rows,
                h,
                t_cfg.rms_norm_eps,
            )?;
            self.join_l2_prefetch(ar_pf_a)?;
        }

        if !fuse_post_attn_sconv {
            let as_cache = if ragged_segs.is_some() {
                self.mslot.as_ref().unwrap().ragged_seg_starts_ptr()
            } else {
                attn_conv_ptr
            };
            let as_flags = if seg_dec.is_some() {
                8
            } else if ragged_segs.is_some() {
                4
            } else if is_mslot_dec {
                (1 << 8) | 2
            } else if inline_m1_commit {
                2
            } else {
                0
            };
            let mut as2d = Ink2Sconv2dArgs {
                x: wo_dst,
                weight: lw.attn_sconv_w.ptr(),
                cache: as_cache,
                out: self.scratch.d_attn_out.ptr(),
                save_x: if let Some((_, _, p)) = seg_dec {
                    p
                } else if save_verify_conv && wo_dst != self.scratch.verify_conv_ptrs[visit][2] {
                    self.scratch.verify_conv_ptrs[visit][2]
                } else {
                    0
                },
                partial_prev: 0,
                attn_in: 0,
                partial_out: 0,
                save_block_out: 0,
                tokens: n_rows as i32,
                dim: h as i32,
                kernel: t_cfg.sconv_kernel_size as i32,
                is_boundary: as_flags,
            };
            self.launch_pdl("ink2_sconv_2d_fwd", [n_rows as u32, (h as u32).div_ceil(256), 1], [256, 1, 1], &mut as2d)?;
            if let Some(nsegs) = ragged_segs {
                let ms = self.mslot.as_ref().unwrap();
                let mut ac = Ink2VisElemArgs {
                    x: attn_conv_ptr,
                    y: wo_dst,
                    z: ms.ragged_seg_bounds_ptr(),
                    out: 0,
                    rows: nsegs as i32,
                    width: h as i32,
                    h_super: t_cfg.sconv_kernel_size as i32,
                    w_super: 0,
                    ..Default::default()
                };
                self.launch_pdl("ink2_sconv_commit_ragged", [(h as u32).div_ceil(256), nsegs as u32, 1], [256, 1, 1], &mut ac)?;
            } else if commit_conv && !inline_m1_commit {
                let mut ac = Ink2SconvCommitArgs {
                    verify_x: wo_dst,
                    cache: vslot.attn_conv_ptr,
                    accepted: n_rows as i32,
                    dim: h as i32,
                    kernel: t_cfg.sconv_kernel_size as i32,
                    _pad: 0,
                };
                self.launch("ink2_sconv_commit", [(h as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut ac)?;
            }
        }

        let mut m_sources = [0u64; 10];
        for (bi, &bp) in cur_blocks.iter().enumerate() {
            m_sources[bi] = bp;
        }
        m_sources[n_cur_blocks] = in_partial_ptr;
        let addend_ptr = if is_boundary {
            m_sources[n_cur_blocks + 1] = self.scratch.d_attn_out.ptr();
            0
        } else {
            self.scratch.d_attn_out.ptr()
        };
        let sc_pad_flags = if fuse_post_attn_sconv {
            m_sources[7] = wo_dst;
            m_sources[8] = lw.attn_sconv_w.ptr();
            m_sources[9] = vslot.attn_conv_ptr;
            2 | if inline_m1_commit { 4 } else { 0 }
        } else {
            0
        };

        if bank_len > 0 && lw.controllers.is_some() && t_cfg.loop_config.is_some() {
            let ctrls = lw.controllers.as_ref().unwrap();
            let lc = t_cfg.loop_config.as_ref().unwrap();
            let c_idx = layer_id - lc.core_start;
            let fp8_ctrl = ctrls[3].down.fp8_ptrs().is_some();
            let fast_ctrl_rows = if lc.gate_rank == 64 {
                if is_mslot_dec { MAX_BATCH_SLOTS } else { 64 }
            } else {
                8
            };
            let use_precomp = precomp_bank && n_rows <= fast_ctrl_rows.min(self.scratch.max_logit_rows);

            let mut bank_srcs = [0u64; 4];
            for (bi, &bp) in bank_ptrs.iter().enumerate().take(4) {
                bank_srcs[bi] = bp;
            }
            let mut dual = Ink2AttnResDualNormCatArgs {
                dest_sources: m_sources,
                dest_addend: addend_ptr,
                dest_queries: self.weights.mlp_queries_scaled[layer_id].ptr(),
                bank_sources: bank_srcs,
                msg_queries: self.weights.loop_mlp_queries[c_idx].ptr(),
                dest_out: self.scratch.d_ares_f32.ptr(),
                msg_out: self.scratch.d_loop_msgs_f32.ptr(),
                norm_cats_out: self.scratch.d_ctrl_norm_cat.ptr(),
                num_dest_sources: num_m_src as i32,
                num_bank_sources: if use_precomp { 0 } else { bank_len as i32 },
                n_dest_q: 1,
                n_mods: 1,
                tokens: n_rows as i32,
                hidden: h as i32,
                normalize_values: i32::from(t_cfg.attn_res_normalize_values),
                ares_eps: t_cfg.rms_norm_eps,
                ctrl_eps: t_cfg.rms_norm_eps,
                _pad: i32::from(use_precomp) | sc_pad_flags,
            };
            let dual_gy = if use_precomp { 1 } else { 2 };
            let use_288 = h == 2304 && !env_flag("INK_ARES_256");
            self.launch(
                if use_288 { "ink2_attn_res_dual_2304" } else { "ink2_attn_res_dual_norm_cat" },
                [n_rows as u32, dual_gy, 1],
                [if use_288 { 288 } else { 256 }, 1, 1],
                &mut dual,
            )?;

            if fp8_ctrl && n_rows <= fast_ctrl_rows {
                let nc_base = self.scratch.d_ctrl_norm_cat.ptr();
                let (dest_stride, msg_f32, msg_norm, msg_stride) = if use_precomp {
                    let s3 = 4 * c_idx + 3;
                    (
                        h as i32,
                        self.scratch.d_pass_msgs_f32.ptr() + (s3 as u64) * stream_f32_bytes,
                        self.scratch.d_pass_msgs_norm.ptr() + (s3 as u64) * stream_bf16_bytes,
                        h as i32,
                    )
                } else {
                    (
                        (2 * h) as i32,
                        self.scratch.d_loop_msgs_f32.ptr(),
                        nc_base + (h * 2) as u64,
                        (2 * h) as i32,
                    )
                };
                let (dc3, ds3) = ctrls[3].down.fp8_ptrs().unwrap();
                let (gc3, gs3) = ctrls[3].gain_forget.fp8_ptrs().unwrap();
                let mut cf = Ink2CtrlClusterFp8Args {
                    dests: [self.scratch.d_ares_f32.ptr(), 0, 0],
                    dest_norms: [nc_base, 0, 0],
                    msgs: [msg_f32, 0, 0],
                    msg_norms: [msg_norm, 0, 0],
                    down_codes: [dc3, 0, 0],
                    down_scales: [ds3, 0, 0],
                    gf_codes: [gc3, 0, 0],
                    gf_scales: [gs3, 0, 0],
                    norm_ws: [lw.mlp_norm.ptr(), 0, 0],
                    norm_outs: [self.scratch.d_mlp_normed.ptr(), 0, 0],
                    scratch_hs: self.scratch.d_ctrl_lat.ptr(),
                    ctrl_outs: self.scratch.d_ctrl_out_f32.ptr(),
                    ctrs: self.scratch.d_splitk_ctrs.ptr(),
                    dest_norm_stride: dest_stride,
                    msg_norm_stride: msg_stride,
                    tokens: n_rows as i32,
                    hidden: h as i32,
                    rank: lc.gate_rank as i32,
                    n_mods: 1,
                    norm_eps: t_cfg.rms_norm_eps,
                    _pad: 0,
                };
                if self.use_cluster_ctrl && n_rows <= 8 && lc.gate_rank == 64 && h <= 4096 {
                    let c_w = if env_flag("INK_CLUSTER8") { 8 } else { 16 };
                    self.launch_cluster8("ink2_ctrl_cluster8_fp8", [c_w, 1, 1], [256, 1, 1], &mut cf)?;
                } else if h == 2304 && lc.gate_rank == 64 && n_rows <= 16 && env_flag("INK_WEIGHT_ONCE_CTRL") {
                    self.launch("ink2_ctrl_down_rows8_fp8", [1, 8, 1], [256, 1, 1], &mut cf)?;
                    self.launch("ink2_ctrl_up_rows8_fp8", [1, 36, 1], [256, 1, 1], &mut cf)?;
                } else {
                    let fast_ctrl = env_default_on("LUNATIC_INK_FAST_CTRL")
                        && h == 2304
                        && lc.gate_rank == 64
                        && n_rows <= 64;
                    let (down_gy, down_blk) = if fast_ctrl {
                        ((lc.gate_rank as u32).div_ceil(4).max(1), 128u32)
                    } else {
                        ((lc.gate_rank as u32).div_ceil(8).max(1), 256u32)
                    };
                    let up_gy = if fast_ctrl {
                        9
                    } else if lc.gate_rank == 64 && n_rows <= 64 && (h as u32).div_ceil(16) <= 256 {
                        (h as u32).div_ceil(16).max(1)
                    } else {
                        1
                    };
                    if fast_ctrl && env_default_on("LUNATIC_INK_CTRL_LUT") {
                        cf._pad |= 1;
                    }
                    self.launch("ink2_ctrl_down_rows8_fp8", [n_rows as u32, down_gy, 1], [down_blk, 1, 1], &mut cf)?;
                    self.launch("ink2_ctrl_up_rows8_fp8", [n_rows as u32, up_gy, 1], [256, 1, 1], &mut cf)?;
                }
            } else if fp8_ctrl {
                ctrls[3].down.as_ref().gemm_bf16_ex_split(&self.kernels, &self.stream, self.scratch.d_ctrl_norm_cat.ptr(), self.scratch.d_ctrl_lat.ptr(), n_rows, lc.gate_rank, 2 * h, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
                ctrls[3].gain_forget.as_ref().gemm_bf16_ex_split(&self.kernels, &self.stream, self.scratch.d_ctrl_lat.ptr(), self.scratch.d_ctrl_out_f32.ptr(), n_rows, 2 * h, lc.gate_rank, mx_scr, Some((self.scratch.d_xq.ptr(), self.scratch.d_xq.len())))?;
                let mut ap = Ink2CtrlBatchArgs {
                    dests: [self.scratch.d_ares_f32.ptr(), 0, 0],
                    msgs: [self.scratch.d_loop_msgs_f32.ptr(), 0, 0],
                    norm_ws: [lw.mlp_norm.ptr(), 0, 0],
                    ctrl_outs: self.scratch.d_ctrl_out_f32.ptr(),
                    norm_outs: [self.scratch.d_mlp_normed.ptr(), 0, 0],
                    tokens: n_rows as i32,
                    hidden: h as i32,
                    rank: -1,
                    n_mods: 1,
                    ctrl_eps: t_cfg.rms_norm_eps,
                    norm_eps: t_cfg.rms_norm_eps,
                    ..Default::default()
                };
                self.launch("ink2_ctrl_apply_gates_rmsnorm", [n_rows as u32, 1, 1], [256, 1, 1], &mut ap)?;
            } else {
                let nc_base = self.scratch.d_ctrl_norm_cat.ptr();
                let s3 = 4 * c_idx + 3;
                let msg_f32 = if use_precomp {
                    self.scratch.d_pass_msgs_f32.ptr() + (s3 as u64) * stream_f32_bytes
                } else {
                    self.scratch.d_loop_msgs_f32.ptr()
                };
                let msg_norm = if use_precomp {
                    self.scratch.d_pass_msgs_norm.ptr() + (s3 as u64) * stream_bf16_bytes
                } else {
                    0
                };
                let gain_ptr3 = ctrls[3].bf16_gain_ptr().unwrap();
                let forget_ptr3 = ctrls[3].bf16_forget_ptr().unwrap();
                let mut cbm = Ink2CtrlBatchArgs {
                    dests: [self.scratch.d_ares_f32.ptr(), 0, 0],
                    msgs: [msg_f32, 0, 0],
                    down_ws: [ctrls[3].bf16_down_ptr().unwrap(), 0, 0],
                    gain_ws: [if use_precomp { msg_norm } else { 0 }, 0, 0],
                    forget_ws: [if use_precomp { nc_base } else { 0 }, 0, 0],
                    norm_ws: [lw.mlp_norm.ptr(), 0, 0],
                    norm_cats: nc_base,
                    scratch_hs: self.scratch.d_ctrl_lat.ptr(),
                    ctrl_outs: self.scratch.d_ctrl_out_f32.ptr(),
                    norm_outs: [self.scratch.d_mlp_normed.ptr(), 0, 0],
                    tokens: n_rows as i32,
                    hidden: h as i32,
                    rank: lc.gate_rank as i32,
                    n_mods: 1,
                    ctrl_eps: t_cfg.rms_norm_eps,
                    norm_eps: t_cfg.rms_norm_eps,
                };
                if n_rows > 128 {
                    launch_bf16_linear(&self.kernels, &self.stream, nc_base, cbm.down_ws[0], self.scratch.d_ctrl_lat.ptr(), n_rows, lc.gate_rank, 2 * h)?;
                    launch_bf16_linear(&self.kernels, &self.stream, self.scratch.d_ctrl_lat.ptr(), gain_ptr3, self.scratch.d_ctrl_out_f32.ptr(), n_rows, 2 * h, lc.gate_rank)?;
                    cbm.rank = -1;
                    self.launch("ink2_ctrl_apply_gates_rmsnorm", [n_rows as u32, 1, 1], [256, 1, 1], &mut cbm)?;
                } else if self.use_cluster_ctrl && n_rows <= 8 && lc.gate_rank == 64 && h <= 4096 {
                    cbm.gain_ws[0] = gain_ptr3;
                    cbm.forget_ws[0] = forget_ptr3;
                    self.launch_cluster8("ink2_ctrl_fused_cluster8", [8, 1, 1], [256, 1, 1], &mut cbm)?;
                } else if n_rows <= 16 && (h as u32).div_ceil(16) <= 256 {
                    self.launch("ink2_ctrl_down_batched", [n_rows as u32, (lc.gate_rank as u32).div_ceil(8), 1], [256, 1, 1], &mut cbm)?;
                    cbm.gain_ws[0] = gain_ptr3;
                    cbm.forget_ws[0] = forget_ptr3;
                    cbm.down_ws[0] = self.scratch.d_splitk_ctrs.ptr();
                    let up_gy = (h as u32).div_ceil(16).max(1);
                    self.launch("ink2_ctrl_up_batched", [n_rows as u32, up_gy, 1], [256, 1, 1], &mut cbm)?;
                } else {
                    cbm.gain_ws[0] = 0;
                    cbm.forget_ws[0] = 0;
                    self.launch("ink2_ctrl_down_batched", [n_rows as u32, (lc.gate_rank as u32).div_ceil(8), 1], [256, 1, 1], &mut cbm)?;
                    cbm.gain_ws[0] = gain_ptr3;
                    cbm.forget_ws[0] = forget_ptr3;
                    cbm.down_ws[0] = 0;
                    self.launch("ink2_ctrl_up_batched", [n_rows as u32, (h as u32).div_ceil(16), 1], [256, 1, 1], &mut cbm)?;
                    self.launch("ink2_rms_norm_batched3", [n_rows as u32, 1, 1], [256, 1, 1], &mut cbm)?;
                }
            }
        } else {
            let mut mlp_arn = Ink2AttnResNormArgs {
                sources: m_sources,
                partial_addend: addend_ptr,
                queries: self.weights.mlp_queries_scaled[layer_id].ptr(),
                norm_weights: [lw.mlp_norm.ptr(), 0, 0],
                norm_outs: [self.scratch.d_mlp_normed.ptr(), 0, 0],
                num_sources: num_m_src as i32,
                n_q: 1,
                tokens: n_rows as i32,
                hidden: h as i32,
                normalize_values: i32::from(t_cfg.attn_res_normalize_values),
                ares_eps: t_cfg.rms_norm_eps,
                norm_eps: t_cfg.rms_norm_eps,
                _pad: sc_pad_flags,
            };
            let use_288 = h == 2304 && !env_flag("INK_ARES_256");
            self.launch(
                if use_288 { "ink2_attn_res_rmsnorm_2304" } else { "ink2_attn_res_rmsnorm_fwd" },
                [n_rows as u32, 1, 1],
                [if use_288 { 288 } else { 256 }, 1, 1],
                &mut mlp_arn,
            )?;
        }

        let total_pairs = n_rows * t_cfg.num_experts_per_tok;
        let bias_ptr = lw.gate_b.as_ref().map_or(0, DeviceBuffer::ptr);
        let is_mxfp8_layer = matches!(&lw.experts, DevExperts::Mxfp8 { .. });
        let is_qsc_layer = matches!(&lw.experts, DevExperts::Qsc(_));
        let is_repacked_moe = match &lw.experts {
            DevExperts::Nvfp4 { repacked, .. } | DevExperts::Mxfp8 { repacked, .. } => *repacked,
            DevExperts::Bf16 { .. } | DevExperts::Qsc(_) => false,
        };
        let run_persist_moe = self.use_persist_moe
            && n_rows <= 8
            && is_repacked_moe
            && total_pairs <= 128
            && fuse_combine_sconv;
        // The NVFP4/MXFP8 `*_m8` MoE kernels (Ampere IMMA / SM120 QMMA) support up to 64 tokens
        // (`MAX_BATCH_SLOTS`) and are much faster than the HMMA prefill kernels for short prompts,
        // so use them for single-slot prefills up to 64 rows too (`INK_NO_M8_MOE_PREFILL=1` opts out).
        let fast_moe_row_cap = if is_mslot_dec || !env_flag("INK_NO_M8_MOE_PREFILL") { MAX_BATCH_SLOTS } else { MAX_SPEC_WIDTH };
        // The `*_fused_m8` kernels carve `sync_q/w13_done/quant_done/mid_amax_u32` out of
        // `expert_offsets[n_experts + 256 + {0, 4, 132, 260}]` with 128-word windows and document a
        // `m <= 16` contract, so `n_rows <= 16` and `total_pairs <= 128` (which also bounds
        // `tot_b <= 128`) are hard preconditions; the bucket-64 MultiSlotDecode path (up to 512
        // pairs, `tot_b` up to 176) must stay on the 3-launch `w13 -> quant_mid -> w2` chain.
        let fused_m8_ok = n_rows <= MAX_SPEC_WIDTH && total_pairs <= 128;
        let run_fast_m8_moe = !run_persist_moe
            && !is_qsc_layer
            && n_rows <= fast_moe_row_cap
            && total_pairs <= 512
            && t_cfg.n_routed_experts <= 256
            && !env_flag("INK_NO_FAST_M8_MOE");
        let fused_moe_prep = n_rows <= fast_moe_row_cap && t_cfg.n_routed_experts <= 256;
        if fused_moe_prep {
            let mut pf = Ink2MoePrepFusedArgs {
                x: self.scratch.d_mlp_normed.ptr(),
                gate_w: lw.gate_w.ptr(),
                bias: bias_ptr,
                logits_scratch: self.scratch.d_rtr_logits.ptr(),
                out_ids: self.scratch.d_rtr_ids.ptr(),
                out_weights: self.scratch.d_rtr_wts.ptr(),
                dst2src: self.scratch.d_dst2src.ptr(),
                expert_offsets: self.scratch.d_eoff.ptr(),
                x_q: self.scratch.d_xq.ptr(),
                x_scale: self.scratch.d_xs.ptr(),
                x_amax: if is_mxfp8_layer { 0 } else { self.scratch.d_xa.ptr() },
                tokens: n_rows as i32,
                hidden: h as i32,
                n_experts: t_cfg.n_routed_experts as i32,
                top_k: t_cfg.num_experts_per_tok as i32,
                route_scale: t_cfg.route_scale,
                is_mxfp8: i32::from(is_mxfp8_layer)
                    | if run_persist_moe { 2 } else { 0 }
                    | if run_fast_m8_moe { 4 } else { 0 },
            };
            let fast_prep = env_default_on("LUNATIC_INK_FAST_MOE_PREP")
                && t_cfg.n_routed_experts == 128
                && h == 2304
                && t_cfg.num_experts_per_tok == 8
                && n_rows <= 16
                && !env_flag("INK_TC_RTR")
                && !env_flag("INK_OLD_RTR");
            if fast_prep {
                if is_qsc_layer {
                    pf.is_mxfp8 |= 16;
                }
                let q_ctas = if is_qsc_layer { 0 } else { n_rows as u32 };
                let rtr_ctas = if n_rows >= 2 { 64 } else { 32 };
                self.launch("ink2_moe_prep_128_fast", [q_ctas + rtr_ctas, 1, 1], [256, 1, 1], &mut pf)?;
            } else {
                // Weight-once `32` split-K router CTAs (`2` warps/expert) supports `1..=32` tokens in 1 warp!
                let rtr_ctas = if t_cfg.n_routed_experts == 128 && h == 2304 && n_rows <= 16 && env_flag("INK_TC_RTR") {
                    8
                } else if t_cfg.n_routed_experts == 128 && h == 2304 && !env_flag("INK_OLD_RTR") {
                    32
                } else {
                    (t_cfg.n_routed_experts as u32).div_ceil(8)
                };
                self.launch("ink2_moe_prep_fused", [n_rows as u32 + rtr_ctas, 1, 1], [256, 1, 1], &mut pf)?;
            }
        } else {
            launch_bf16_linear_f32(&self.kernels, &self.stream, self.scratch.d_mlp_normed.ptr(), lw.gate_w.ptr(), self.scratch.d_rtr_logits.ptr(), n_rows, t_cfg.n_routed_experts, h)?;
            let mut rtr = Ink2RouteArgs {
                logits: self.scratch.d_rtr_logits.ptr(),
                bias: bias_ptr,
                out_ids: self.scratch.d_rtr_ids.ptr(),
                out_weights: self.scratch.d_rtr_wts.ptr(),
                tokens: n_rows as i32,
                n_experts: t_cfg.n_routed_experts as i32,
                top_k: t_cfg.num_experts_per_tok as i32,
                logits_is_bf16: 0,
                route_scale: t_cfg.route_scale,
                _pad: 0,
            };
            self.launch("ink2_route_topk8", [n_rows as u32, 1, 1], [64, 1, 1], &mut rtr)?;
            let mut bo = Ink2MoeBuildOffsetsArgs {
                ids: self.scratch.d_rtr_ids.ptr(),
                dst2src: self.scratch.d_dst2src.ptr(),
                expert_offsets: self.scratch.d_eoff.ptr(),
                total_pairs: total_pairs as i32,
                n_experts: t_cfg.n_routed_experts as i32,
            };
            self.launch("ink2_moe_build_offsets", [1, 1, 1], [1024, 1, 1], &mut bo)?;
        }

        // Join previous visit's post-MoE side-stream L2 prefetch BEFORE experts saturate GDDR7!
        self.join_l2_prefetch(*pending_pf)?;
        *pending_pf = false;

        let grid_batches = if n_rows > fast_moe_row_cap { 256u32 } else { total_pairs.clamp(1, 512) as u32 };
        let m13_blocks = ((2 * t_cfg.intermediate_size) as u32).div_ceil(64);
        let m2_blocks = (h as u32).div_ceil(64);
        let (combine_grid, combine_block) =
            if n_rows <= 64 && h.is_multiple_of(256) && env_default_on("LUNATIC_INK_2D_COMBINE") {
                ([n_rows as u32, (h as u32) / 256, 1], [64, 1, 1])
            } else {
                ([n_rows as u32, 1, 1], [256, 1, 1])
            };

        match &lw.experts {
            DevExperts::Nvfp4 { w13, w13_scale, w13_amax, w13_denom, w2, w2_scale, w2_amax, w2_denom, repacked } => {
                let mut nv = Ink2MoeNvfp4Args {
                    x: self.scratch.d_mlp_normed.ptr(),
                    ids: self.scratch.d_rtr_ids.ptr(),
                    weights: self.scratch.d_rtr_wts.ptr(),
                    dst2src: self.scratch.d_dst2src.ptr(),
                    expert_offsets: self.scratch.d_eoff.ptr(),
                    w13: w13.ptr(),
                    w13_scale: w13_scale.ptr(),
                    w13_amax: w13_amax.ptr(),
                    w13_denom: w13_denom.ptr(),
                    w2: w2.ptr(),
                    w2_scale: w2_scale.ptr(),
                    w2_amax: w2_amax.ptr(),
                    w2_denom: w2_denom.ptr(),
                    x_q: self.scratch.d_xq.ptr(),
                    x_scale: self.scratch.d_xs.ptr(),
                    x_amax: self.scratch.d_xa.ptr(),
                    mid_bf16: self.scratch.d_mbf.ptr(),
                    mid_q: self.scratch.d_mq.ptr(),
                    mid_scale: self.scratch.d_ms.ptr(),
                    mid_amax: self.scratch.d_ma.ptr(),
                    partials: self.scratch.d_part.ptr(),
                    out: self.scratch.d_moe_out.ptr(),
                    tokens: n_rows as i32,
                    hidden: h as i32,
                    inter: t_cfg.intermediate_size as i32,
                    top_k: t_cfg.num_experts_per_tok as i32,
                    n_experts: t_cfg.n_routed_experts as i32,
                    gate_cap: t_cfg.mlp_gate_softcap,
                    up_cap: t_cfg.mlp_up_softcap,
                    _pad: i32::from(*repacked),
                };
                if run_persist_moe {
                    self.launch_pdl("ink2_nvfp4_mlp_persistent", [self.nvfp4_persist_ctas, 1, 1], [128, 1, 1], &mut nv)?;
                } else if run_fast_m8_moe
                    && fused_m8_ok
                    && fuse_combine_sconv
                    && (2 * t_cfg.intermediate_size).is_multiple_of(16)
                    && h.is_multiple_of(16)
                    && env_flag("INK_FUSED_M8_MOE")
                {
                    let fused_ctas = (n_rows as u32 * 256).clamp(340, 1024);
                    self.launch_pdl("ink2_nvfp4_mlp_fused_m8", [fused_ctas, 1, 1], [128, 1, 1], &mut nv)?;
                } else if run_fast_m8_moe {
                    let m13_b2 = ((2 * t_cfg.intermediate_size) as u32).div_ceil(128);
                    let m2_b2 = (h as u32).div_ceil(128);
                    let inline_qmid = *repacked
                        && t_cfg.intermediate_size == 1152
                        && fused_m8_ok
                        && env_flag("INK_INLINE_QMID");
                    if inline_qmid {
                        nv._pad |= 2;
                    }
                    self.launch_pdl("ink2_nvfp4_w13_m8", [grid_batches, m13_b2, 1], [128, 1, 1], &mut nv)?;
                    if !inline_qmid {
                        self.launch_pdl("ink2_nvfp4_quant_mid", [total_pairs as u32, 1, 1], [128, 1, 1], &mut nv)?;
                    }
                    self.launch_pdl("ink2_nvfp4_w2_m8", [grid_batches, m2_b2, 1], [128, 1, 1], &mut nv)?;
                    if !fuse_combine_sconv {
                        self.launch_pdl("ink2_moe_combine_partials", combine_grid, combine_block, &mut nv)?;
                    }
                } else {
                    if !fused_moe_prep {
                        self.launch("ink2_nvfp4_quant_x", [n_rows as u32, 1, 1], [256, 1, 1], &mut nv)?;
                    }
                    self.launch_pdl("ink2_nvfp4_w13_swiglu", [grid_batches, m13_blocks, 1], [128, 1, 1], &mut nv)?;
                    self.launch_pdl("ink2_nvfp4_quant_mid", [total_pairs as u32, 1, 1], [256, 1, 1], &mut nv)?;
                    self.launch_pdl("ink2_nvfp4_w2", [grid_batches, m2_blocks, 1], [128, 1, 1], &mut nv)?;
                    if !fuse_combine_sconv {
                        self.launch_pdl("ink2_moe_combine_partials", combine_grid, combine_block, &mut nv)?;
                    }
                }
            }
            DevExperts::Mxfp8 { w13, w13_scale, w2, w2_scale, repacked } => {
                let mut mx = Ink2MoeMxfp8Args {
                    x: self.scratch.d_mlp_normed.ptr(),
                    ids: self.scratch.d_rtr_ids.ptr(),
                    weights: self.scratch.d_rtr_wts.ptr(),
                    dst2src: self.scratch.d_dst2src.ptr(),
                    expert_offsets: self.scratch.d_eoff.ptr(),
                    w13: w13.ptr(),
                    w13_scale: w13_scale.ptr(),
                    w2: w2.ptr(),
                    w2_scale: w2_scale.ptr(),
                    x_q: self.scratch.d_xq.ptr(),
                    x_scale: self.scratch.d_xs.ptr(),
                    mid_bf16: self.scratch.d_mbf.ptr(),
                    mid_q: self.scratch.d_mq.ptr(),
                    mid_scale: self.scratch.d_ms.ptr(),
                    partials: self.scratch.d_part.ptr(),
                    out: self.scratch.d_moe_out.ptr(),
                    tokens: n_rows as i32,
                    hidden: h as i32,
                    inter: t_cfg.intermediate_size as i32,
                    top_k: t_cfg.num_experts_per_tok as i32,
                    n_experts: t_cfg.n_routed_experts as i32,
                    gate_cap: t_cfg.mlp_gate_softcap,
                    up_cap: t_cfg.mlp_up_softcap,
                    _pad: i32::from(*repacked),
                };
                if run_persist_moe && t_cfg.intermediate_size.is_multiple_of(32) {
                    self.launch_pdl("ink2_mxfp8_mlp_persistent", [self.mxfp8_persist_ctas, 1, 1], [128, 1, 1], &mut mx)?;
                } else if run_fast_m8_moe
                    && fused_m8_ok
                    && fuse_combine_sconv
                    && t_cfg.intermediate_size.is_multiple_of(32)
                    && h.is_multiple_of(16)
                    && env_flag("INK_FUSED_M8_MOE")
                {
                    let fused_ctas = (n_rows as u32 * 256).clamp(340, 1024);
                    self.launch_pdl("ink2_mxfp8_mlp_fused_m8", [fused_ctas, 1, 1], [128, 1, 1], &mut mx)?;
                } else if run_fast_m8_moe && t_cfg.intermediate_size.is_multiple_of(32) {
                    let grp32 = (t_cfg.intermediate_size as u32) / 32;
                    self.launch_pdl("ink2_mxfp8_w13_m8", [grid_batches, grp32, 1], [128, 1, 1], &mut mx)?;
                    self.launch_pdl("ink2_mxfp8_w2_m8", [grid_batches, m2_blocks, 1], [128, 1, 1], &mut mx)?;
                    if !fuse_combine_sconv {
                        self.launch_pdl("ink2_mxfp8_combine_partials", [n_rows as u32, 1, 1], [256, 1, 1], &mut mx)?;
                    }
                } else {
                    if !fused_moe_prep {
                        self.launch("ink2_mxfp8_quant_x", [n_rows as u32, 1, 1], [256, 1, 1], &mut mx)?;
                    }
                    self.launch_pdl("ink2_mxfp8_w13_swiglu", [grid_batches, m13_blocks, 1], [128, 1, 1], &mut mx)?;
                    self.launch_pdl("ink2_mxfp8_quant_mid", [total_pairs as u32, 1, 1], [256, 1, 1], &mut mx)?;
                    self.launch_pdl("ink2_mxfp8_w2", [grid_batches, m2_blocks, 1], [128, 1, 1], &mut mx)?;
                    if !fuse_combine_sconv {
                        self.launch_pdl("ink2_mxfp8_combine_partials", [n_rows as u32, 1, 1], [256, 1, 1], &mut mx)?;
                    }
                }
            }
            DevExperts::Qsc(qsc_exp) => {
                qsc_exp.launch(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_mlp_normed.ptr(),
                    self.scratch.d_xq.ptr(),
                    self.scratch.d_xs.ptr(),
                    self.scratch.d_dst2src.ptr(),
                    self.scratch.d_eoff.ptr(),
                    self.scratch.d_rtr_wts.ptr(),
                    self.scratch.d_mq.ptr(),
                    self.scratch.d_mbf.ptr(),
                    self.scratch.d_part.ptr(),
                    n_rows,
                    t_cfg.num_experts_per_tok,
                    0, // Inkling SiTU
                    t_cfg.mlp_gate_softcap,
                    t_cfg.mlp_up_softcap,
                )?;
                if !fuse_combine_sconv {
                    let mut nv = Ink2MoeNvfp4Args {
                        partials: self.scratch.d_part.ptr(),
                        out: self.scratch.d_moe_out.ptr(),
                        tokens: n_rows as i32,
                        hidden: h as i32,
                        top_k: t_cfg.num_experts_per_tok as i32,
                        ..Default::default()
                    };
                    self.launch_pdl("ink2_moe_combine_partials", combine_grid, combine_block, &mut nv)?;
                }
            }
            DevExperts::Bf16 { .. } => bail!("unquantized BF16 experts not enabled"),
        }
        let mut ar_pf_b = false;
        if let Some(ep) = &self.tp_ep {
            if batch_mode == BatchMode::SingleSlot && n_rows <= MAX_SPEC_WIDTH {
                let mut pf_b = [(0u64, 0u32); 8];
                if let Some(nl) = next_layer_id {
                    let nlw = &self.weights.layers[nl];
                    let next_v = visit + 1;
                    let next_runs_ctrl = t_cfg.loop_config.as_ref().is_some_and(|lc| {
                        let core = lc.core_end - lc.core_start;
                        next_v >= lc.core_start + core && next_v < lc.core_start + lc.num_passes * core
                    });
                    if next_runs_ctrl {
                        if let Some(nctrls) = nlw.controllers.as_ref() {
                            pf_b[0] = nctrls[0].down.main_ptr_and_bytes();
                            pf_b[1] = nctrls[0].gain_forget.main_ptr_and_bytes();
                            pf_b[2] = nctrls[1].down.main_ptr_and_bytes();
                            pf_b[3] = nctrls[1].gain_forget.main_ptr_and_bytes();
                            pf_b[4] = nctrls[2].down.main_ptr_and_bytes();
                            pf_b[5] = nctrls[2].gain_forget.main_ptr_and_bytes();
                        }
                        let (qp, qsz) = nlw.q_all_pack.main_ptr_and_bytes();
                        pf_b[6] = (qp, qsz.min(1024 * 1024));
                    } else {
                        let (qp, qsz) = nlw.q_all_pack.main_ptr_and_bytes();
                        pf_b[0] = (qp, qsz.min(2 * 1024 * 1024));
                    }
                } else {
                    let (up, usz) = self.weights.unembed_w.main_ptr_and_bytes();
                    let chunk_v = if ep.n_ranks == 2 {
                        (t_cfg.vocab_size / 2) & !15
                    } else {
                        (t_cfg.vocab_size / ep.n_ranks) & !31
                    };
                    let row_bytes = (usz as usize) / t_cfg.vocab_size.max(1);
                    let off_bytes = ep.rank * chunk_v * row_bytes;
                    let rem_bytes = (usz as usize).saturating_sub(off_bytes).min(2 * 1024 * 1024) as u32;
                    pf_b[0] = (up + off_bytes as u64, rem_bytes);
                }
                ar_pf_b = self.launch_ar_l2_prefetch(pf_b)?;
            }
            ep.launch_allreduce_bf16(
                &self.kernels,
                &self.stream,
                (2 * visit + 1) as i32,
                self.scratch.d_moe_out.ptr(),
                0,
                0,
                self.scratch.d_moe_out.ptr(),
                0,
                0,
                0,
                n_rows,
                h,
                t_cfg.rms_norm_eps,
            )?;
        }

        // Fork side-stream L2 prefetch RIGHT AFTER experts finish, overlapping `combine_sconv -> depth_attn -> ctrl -> QKV`!
        if batch_mode == BatchMode::SingleSlot && n_rows <= MAX_SPEC_WIDTH {
            if let Some(nl) = next_layer_id {
                let nlw = &self.weights.layers[nl];
                let wo_pb = if !env_flag("INK_NO_PREFETCH_WO") { nlw.wo.main_ptr_and_bytes() } else { (0, 0) };
                *pending_pf = self.launch_l2_prefetch([
                    nlw.q_all_pack.main_ptr_and_bytes(),
                    wo_pb,
                    (nlw.gate_w.ptr(), nlw.gate_w.len().min(u32::MAX as usize) as u32),
                    (0, 0),
                ])?;
            } else {
                let (up, usz) = self.weights.unembed_w.main_ptr_and_bytes();
                *pending_pf = self.launch_l2_prefetch([
                    (up, usz.min(32 * 1024 * 1024)),
                    (0, 0),
                    (0, 0),
                    (0, 0),
                ])?;
            }
        }

        let save_block_ptr = if is_boundary {
            let p = self.scratch.d_blocks[*block_pool_cursor].ptr();
            *block_pool_cursor += 1;
            cur_blocks.push(p);
            p
        } else {
            0
        };
        let ms_cache = if ragged_segs.is_some() {
            self.mslot.as_ref().unwrap().ragged_seg_starts_ptr()
        } else {
            mlp_conv_ptr
        };
        let ms_flags = i32::from(is_boundary)
            | if seg_dec.is_some() {
                8
            } else if ragged_segs.is_some() {
                4
            } else if is_mslot_dec {
                (1 << 8) | 2
            } else if inline_m1_commit {
                2
            } else {
                0
            };
        if fuse_combine_sconv {
            let mut ms2d = Ink2Sconv2dArgs {
                x: self.scratch.d_part.ptr(),
                weight: lw.mlp_sconv_w.ptr(),
                cache: ms_cache,
                out: 0,
                save_x: if let Some((_, _, p)) = seg_dec {
                    p
                } else if save_verify_conv {
                    self.scratch.verify_conv_ptrs[visit][3]
                } else if ragged_segs.is_some() || (commit_conv && !inline_m1_commit) {
                    self.scratch.d_moe_out.ptr()
                } else {
                    0
                },
                partial_prev: in_partial_ptr,
                attn_in: self.scratch.d_attn_out.ptr(),
                partial_out: out_partial_ptr,
                save_block_out: save_block_ptr,
                tokens: n_rows as i32,
                dim: h as i32,
                kernel: ((t_cfg.num_experts_per_tok as i32) << 16) | (t_cfg.sconv_kernel_size as i32),
                is_boundary: ms_flags,
            };
            self.launch_pdl("ink2_moe_combine_sconv_2d", [(h as u32).div_ceil(16), (n_rows as u32).div_ceil(16), 1], [256, 1, 1], &mut ms2d)?;
        } else {
            let mut ms2d = Ink2Sconv2dArgs {
                x: self.scratch.d_moe_out.ptr(),
                weight: lw.mlp_sconv_w.ptr(),
                cache: ms_cache,
                out: 0,
                save_x: if let Some((_, _, p)) = seg_dec {
                    p
                } else if save_verify_conv {
                    self.scratch.verify_conv_ptrs[visit][3]
                } else {
                    0
                },
                partial_prev: in_partial_ptr,
                attn_in: self.scratch.d_attn_out.ptr(),
                partial_out: out_partial_ptr,
                save_block_out: save_block_ptr,
                tokens: n_rows as i32,
                dim: h as i32,
                kernel: t_cfg.sconv_kernel_size as i32,
                is_boundary: ms_flags,
            };
            self.launch_pdl("ink2_sconv_2d_fwd", [n_rows as u32, (h as u32).div_ceil(256), 1], [256, 1, 1], &mut ms2d)?;
        }
        if let Some(nsegs) = ragged_segs {
            let ms = self.mslot.as_ref().unwrap();
            let mut mc = Ink2VisElemArgs {
                x: mlp_conv_ptr,
                y: self.scratch.d_moe_out.ptr(),
                z: ms.ragged_seg_bounds_ptr(),
                out: 0,
                rows: nsegs as i32,
                width: h as i32,
                h_super: t_cfg.sconv_kernel_size as i32,
                w_super: 0,
                ..Default::default()
            };
            self.launch_pdl("ink2_sconv_commit_ragged", [(h as u32).div_ceil(256), nsegs as u32, 1], [256, 1, 1], &mut mc)?;
        } else if commit_conv && !inline_m1_commit {
            let mut mc = Ink2SconvCommitArgs {
                verify_x: self.scratch.d_moe_out.ptr(),
                cache: vslot.mlp_conv_ptr,
                accepted: n_rows as i32,
                dim: h as i32,
                kernel: t_cfg.sconv_kernel_size as i32,
                _pad: 0,
            };
            self.launch("ink2_sconv_commit", [(h as u32).div_ceil(256), 1, 1], [256, 1, 1], &mut mc)?;
        }
        self.join_l2_prefetch(ar_pf_b)?;
        Ok(())
    }
}

fn xorshift_f64(state: &mut u64) -> f64 {
    // Zero is an absorbing state. Match model::sample::Rng::new on the first draw.
    let mut x = (*state).max(1);
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    ((x.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64) / (1u64 << 53) as f64
}

/// Exact Leviathan/Chen rejection sampling over one verify row, using the same
/// truncation semantics as `sample_host_logits` (top_k <= 64, min_p, top_p).
/// Accept the draft token with probability `p(draft)`; on rejection resample from
/// the truncated distribution with the draft token removed. The marginal
/// distribution is algebraically identical to `sample_host_logits` on this row.
/// Returns `(accepted, token)`.
pub fn accept_or_resample_host(
    logits: &[f32],
    draft_tok: u32,
    cfg: &CudaSampleCfg,
    rng: &mut u64,
) -> (bool, u32) {
    if cfg.temp <= 0.0 {
        let win = logits
            .iter()
            .copied()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map_or(0, |(i, _)| i as u32);
        return (win == draft_tok, win);
    }
    let k = if cfg.top_k == 0 { 64 } else { cfg.top_k.min(64) };
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if top.len() < k {
            top.push((v, i as u32));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            }
        } else if v > top[k - 1].0 {
            top[k - 1] = (v, i as u32);
            top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        }
    }
    if top.is_empty() {
        return (true, draft_tok);
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let max = top[0].0;
    let mut probs: Vec<f32> = top.iter().map(|&(v, _)| ((v - max) / cfg.temp).exp()).collect();
    if cfg.min_p > 0.0 {
        let floor = probs[0] * cfg.min_p;
        let keep = probs.iter().take_while(|&&p| p >= floor).count().max(1);
        probs.truncate(keep);
        top.truncate(keep);
    }
    let mut n = probs.len();
    let mut sum: f32 = probs.iter().sum();
    if cfg.top_p < 1.0 && sum > 0.0 {
        let mut cum = 0.0f32;
        let mut keep = n;
        for (j, &p) in probs.iter().enumerate() {
            cum += p / sum;
            if cum >= cfg.top_p {
                keep = j + 1;
                break;
            }
        }
        n = keep.min(n);
        probs.truncate(n);
        top.truncate(n);
        sum = probs.iter().sum();
    }
    if sum <= 0.0 {
        return (true, draft_tok);
    }
    let mut draft_idx = None;
    for (j, &(_, tid)) in top.iter().enumerate() {
        if tid == draft_tok {
            draft_idx = Some(j);
            break;
        }
    }
    let p_draft = draft_idx.map(|j| probs[j] / sum).unwrap_or(0.0);
    let u = xorshift_f64(rng) as f32;
    if u < p_draft {
        return (true, draft_tok);
    }
    let mut rem_sum = 0.0f32;
    for (j, &w) in probs.iter().enumerate() {
        if Some(j) != draft_idx {
            rem_sum += w;
        }
    }
    if rem_sum <= 0.0 {
        return (true, draft_tok);
    }
    let r = xorshift_f64(rng) as f32 * rem_sum;
    let mut acc = 0.0f32;
    let mut last_valid = top[0].1;
    for (j, &w) in probs.iter().enumerate() {
        if Some(j) == draft_idx {
            continue;
        }
        last_valid = top[j].1;
        acc += w;
        if r <= acc {
            return (false, top[j].1);
        }
    }
    (false, last_valid)
}

/// Apply OpenAI-style `presence_penalty` in place to `logits` and sample (or take argmax when `temp <= 0`).
pub fn sample_host_logits_with_presence(
    logits: &mut [f32],
    cfg: &CudaSampleCfg,
    rng: &mut u64,
    pp: &model::sample::PresencePenalty,
) -> u32 {
    pp.apply_f32(logits);
    sample_host_logits(logits, cfg, rng)
}

pub fn sample_host_logits(logits: &[f32], cfg: &CudaSampleCfg, rng: &mut u64) -> u32 {
    sample_host_indexed_logits(
        logits.iter().copied().enumerate().map(|(i, v)| (i as u32, v)),
        cfg,
        rng,
    )
}

/// Sample logits paired with global token IDs, which must be supplied in strictly
/// ascending ID order to preserve the dense sampler's top-k boundary tie handling.
pub(crate) fn sample_host_indexed_logits(
    logits: impl Iterator<Item = (u32, f32)>,
    cfg: &CudaSampleCfg,
    rng: &mut u64,
) -> u32 {
    if cfg.temp <= 0.0 {
        return logits
            .max_by(|a, b| a.1.total_cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
            .map_or(0, |(i, _)| i);
    }
    let k = if cfg.top_k == 0 { 64 } else { cfg.top_k.min(64) };
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    for (i, v) in logits {
        if !v.is_finite() {
            continue;
        }
        if top.len() < k {
            top.push((v, i));
            if top.len() == k {
                top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            }
        } else if v > top[k - 1].0 {
            top[k - 1] = (v, i);
            top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        }
    }
    if top.is_empty() {
        return 0;
    }
    top.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    let max = top[0].0;
    let mut probs: Vec<f32> = top.iter().map(|&(v, _)| ((v - max) / cfg.temp).exp()).collect();
    if cfg.min_p > 0.0 {
        let floor = probs[0] * cfg.min_p;
        let keep = probs.iter().take_while(|&&p| p >= floor).count().max(1);
        probs.truncate(keep);
    }
    let mut n = probs.len();
    let mut sum: f32 = probs.iter().sum();
    if cfg.top_p < 1.0 && sum > 0.0 {
        let mut cum = 0.0f32;
        let mut keep = n;
        for (j, &p) in probs.iter().enumerate() {
            cum += p / sum;
            if cum >= cfg.top_p {
                keep = j + 1;
                break;
            }
        }
        n = keep.min(n);
        probs.truncate(n);
        sum = probs.iter().sum();
    }
    let r = xorshift_f64(rng) as f32 * sum;
    let mut acc = 0.0f32;
    for (j, &p) in probs.iter().enumerate() {
        acc += p;
        if r <= acc {
            return top[j].1;
        }
    }
    top[n - 1].1
}

fn kernel_supports_pdl(name: &str) -> bool {
    matches!(
        name,
        "ink2_attn_prep_fused"
            | "ink2_gqa_prefill_tc"
            | "ink2_gqa_splitk_reduce"
            | "ink2_gqa_verify_tc_splitk"
            | "ink2_nvfp4_quant_x"
            | "ink2_nvfp4_w13_swiglu"
            | "ink2_nvfp4_quant_mid"
            | "ink2_nvfp4_w2"
            | "ink2_moe_combine_partials"
            | "ink2_mxfp8_quant_x"
            | "ink2_mxfp8_w13_swiglu"
            | "ink2_mxfp8_quant_mid"
            | "ink2_mxfp8_w2"
            | "ink2_mxfp8_combine_partials"
            | "ink2_moe_pack_b_tc"
            | "ink2_moe_prep_fused"
            | "ink2_moe_prep_128_fast"
            | "ink2_df2_pack_taps"
            | "ink2_mtp_mix_rmsnorm"
            | "ink2_mtp_rope1d_qknorm"
            | "ink2_mtp_gqa_block_splitk"
            | "ink2_mtp_gqa_splitk_reduce"
            | "ink2_mtp_swiglu"
            | "ink2_mtp_rnn_fused_step"
            | "ink2_mtp_init_block"
            | "ink2_mtp_norm_skip0"
            | "ink2_mtp_fold_stage1"
            | "ink2_mtp_base_max"
            | "ink2_mtp_fold_stage2"
            | "ink2_argmax_stage1"
            | "ink2_argmax_stage2"
            | "ink2_bf16_gemv_m1"
            | "ink2_bf16_gemm_m16"
            | "ink2_w8a16_gemv_m1"
            | "ink2_w8a16_gemm_m16"
            | "ink2_w8a16_splitk_reduce"
            | "ink2_mxfp8_gemv_m1"
            | "ink2_mtp_fold_stage1_fp8"
            | "ink2_spec_accept_advance"
            | "ink2_mtp_shortlist_gather"
            | "ink2_sample_rows_f32"
            | "ink2_mslot_bind_step"
            | "ink2_gather_rows_bf16"
            | "ink2_sconv_commit_ragged"
            | "ink2_gqa_rel_sink_fwd"
            | "ink2_embed_lookup"
            | "ink2_rms_norm_bf16"
            | "ink2_qk_l2_clip"
            | "ink2_attn_res_fwd"
            | "ink2_unpack_qpack"
            | "ink2_argmax_rows"
            | "ink2_residual_add_bf16"
            | "ink2_res_rmsnorm_bf16"
            | "ink2_softcap_logits"
            | "ink2_attn_res_rmsnorm_fwd"
            | "ink2_attn_res_rmsnorm_2304"
            | "ink2_ctrl_norm_cat"
            | "ink2_ctrl_down_batched"
            | "ink2_ctrl_up_batched"
            | "ink2_rms_norm_batched3"
            | "ink2_ctrl_apply_gates_rmsnorm"
            | "ink2_attn_res_dual_norm_cat"
            | "ink2_attn_res_dual_2304"
            | "ink2_sconv_fwd"
            | "ink2_sconv_commit"
            | "ink2_sconv_commit_batched"
            | "ink2_sconv_2d_fwd"
            | "ink2_moe_combine_sconv_2d"
            | "ink2_rows_gemm"
            | "ink2_rows_gemm_s2"
            | "ink2_rows_gemm_s3"
            | "ink2_rows_gemm_s4"
            | "ink2_rows_gemm_s6"
            | "ink2_rows_gemm_s8"
            | "ink2_rows_gemm_nt1"
            | "ink2_rows_gemm_nt2"
            | "ink2_rows_gemm_nt3"
            | "ink2_rows_gemm_nt4"
            | "ink2_rows_gemm_nt128_1"
            | "ink2_rows_gemm_nt128_2"
            | "ink2_rows_gemm_nt128_3"
            | "ink2_rows_gemm_nt128_4"
            | "ink2_rows_gemv_m1"
            | "ink2_rows_gemv_m2"
            | "ink2_rows_gemm8_s3"
            | "ink2_rows_gemm8_s4"
            | "ink2_rows_gemm8_s6"
            | "ink2_vocab_argmax_stage2"
            | "ink2_loop_bank_msgs_pass"
            | "ink2_ctrl_cluster8_fp8"
            | "ink2_ctrl_fused_fp8_nocluster"
            | "ink2_ctrl_down_rows8_fp8"
            | "ink2_ctrl_up_rows8_fp8"
            | "ink2_ctrl_fused_cluster8"
            | "ink2_nvfp4_mlp_persistent"
            | "ink2_mxfp8_mlp_persistent"
            | "ink2_nvfp4_mlp_fused_m8"
            | "ink2_mxfp8_mlp_fused_m8"
            | "ink2_nvfp4_w13_m8"
            | "ink2_nvfp4_w2_m8"
            | "ink2_mxfp8_w13_m8"
            | "ink2_mxfp8_w2_m8"
    )
}

#[derive(Clone, Debug, Default)]
struct SpecCalibration {
    kept: [f64; 10],
    verified: [f64; 10],
    has_shortlist: bool,
}

impl SpecCalibration {
    const PRIOR: f64 = 3.5;

    fn new(has_shortlist: bool) -> Self {
        Self {
            kept: [0.0; 10],
            verified: [0.0; 10],
            has_shortlist,
        }
    }

    #[inline]
    fn bin(conf: f32) -> usize {
        let c = if conf.is_finite() { conf.clamp(0.0, 1.0) } else { 0.0 };
        ((c * 10.0) as usize).min(9)
    }

    fn apply(&self, confs: &[f32]) -> [f32; 7] {
        let mut out = [0.0_f32; 7];
        for (j, &c) in confs.iter().take(7).enumerate() {
            let p = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
            let b = Self::bin(p);
            let sc = if !self.has_shortlist || p >= 0.78 {
                1.0
            } else if j == 0 {
                0.90
            } else {
                0.80
            };
            let prior_p = f64::from(p) * sc;
            out[j] = ((self.kept[b] + Self::PRIOR * prior_p) / (self.verified[b] + Self::PRIOR)) as f32;
        }
        out
    }

    fn record(&mut self, confs: &[f32], width: usize, kept: usize) {
        let reached = (kept + 1).min(width.saturating_sub(1)).min(confs.len()).min(7);
        for (j, &c) in confs[..reached].iter().enumerate() {
            let b = Self::bin(c);
            self.verified[b] += 1.0;
            if j < kept {
                self.kept[b] += 1.0;
            }
            if self.verified[b] > 64.0 {
                self.verified[b] *= 0.5;
                self.kept[b] *= 0.5;
            }
        }
    }
}

/// Lossless Hybrid Context Suffix Lookup (`PLD`) splice:
/// When calibrated MTP confidence at draft step `j` (`0..6`) drops below `0.45`, scans the most recent
/// `6,144` tokens of `[prompt + generated]` for an exact `4`-gram (or `3`-gram if `< 0.30`) suffix match
/// ending at `chain[j]`, splicing the matched continuation into `draft_toks[j+1..8]`.
fn try_pld_splice(
    ctx_hist: &[u32],
    anchor: u32,
    draft_toks: &mut [u32; 8],
    cal_confs: &mut [f32; 7],
    unpadded_vocab: usize,
) -> Option<usize> {
    let h_len = ctx_hist.len();
    if h_len < 6 {
        return None;
    }
    let mut chain = [0u32; 8];
    chain[0] = anchor;
    chain[1..8].copy_from_slice(&draft_toks[1..8]);

    let token_at = |rel: isize| -> u32 {
        if rel >= 0 {
            chain[rel as usize]
        } else {
            // `ctx_hist[h_len - 1]` == `anchor` == `chain[0]`
            ctx_hist[(h_len as isize - 1 + rel) as usize]
        }
    };

    let win_lo = h_len.saturating_sub(6144);
    let search = &ctx_hist[win_lo..h_len - 1];

    for j in 0..6usize {
        if cal_confs[j] >= 0.45 {
            continue;
        }
        let j_is = j as isize;
        let t0 = token_at(j_is);
        let t1 = token_at(j_is - 1);
        let t2 = token_at(j_is - 2);
        let t3 = token_at(j_is - 3);

        // 1. Try exact 4-gram suffix match `[t3, t2, t1, t0]` (most recent first)
        let max_end = search.len().saturating_sub(2);
        let mut hit_end: Option<usize> = None;
        if search.len() >= 5 {
            for idx in (3..=max_end).rev() {
                if search[idx] == t0
                    && search[idx - 1] == t1
                    && search[idx - 2] == t2
                    && search[idx - 3] == t3
                {
                    let cand = search[idx + 1];
                    if (cand as usize) < unpadded_vocab {
                        hit_end = Some(idx);
                        break;
                    }
                }
            }
        }
        // 2. Fallback to exact 3-gram suffix match `[t2, t1, t0]` when MTP confidence is very low (`< 0.30`)
        if hit_end.is_none() && cal_confs[j] < 0.30 && search.len() >= 4 {
            for idx in (2..=max_end).rev() {
                if search[idx] == t0 && search[idx - 1] == t1 && search[idx - 2] == t2 {
                    let cand = search[idx + 1];
                    if (cand as usize) < unpadded_vocab {
                        hit_end = Some(idx);
                        break;
                    }
                }
            }
        }

        if let Some(end_idx) = hit_end {
            let mut wrote_any = false;
            let mut p = 0.72_f32;
            for step in 0..(7 - j) {
                let src_pos = end_idx + 1 + step;
                if src_pos >= search.len() {
                    break;
                }
                let cand = search[src_pos];
                if (cand as usize) >= unpadded_vocab {
                    break;
                }
                if draft_toks[j + 1 + step] != cand {
                    draft_toks[j + 1 + step] = cand;
                    wrote_any = true;
                }
                cal_confs[j + step] = cal_confs[j + step].max(p);
                p *= 0.85;
            }
            if wrote_any {
                return Some(j);
            }
            return None;
        }
    }
    None
}

struct SuffixHashTable {
    // 2-way associative latest-position indices for BOTH 4-grams AND 3-grams (`64 KiB` total, O(1) lookup & insert).
    slots4: Box<[[u32; 2]; 4096]>,
    slots3: Box<[[u32; 2]; 4096]>,
}

impl SuffixHashTable {
    fn new() -> Self {
        Self {
            slots4: Box::new([[u32::MAX; 2]; 4096]),
            slots3: Box::new([[u32::MAX; 2]; 4096]),
        }
    }

    #[inline]
    fn hash4(a: u32, b: u32, c: u32, d: u32) -> usize {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h ^= (d as u64).wrapping_mul(0xD6E8_FEB8_6659_FD93);
        ((h ^ (h >> 32)) as usize) & 4095
    }

    #[inline]
    fn hash3(a: u32, b: u32, c: u32) -> usize {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (c as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((h ^ (h >> 32)) as usize) & 4095
    }

    fn ingest_from(&mut self, hist: &[u32], prev_len: usize) {
        let n = hist.len();
        if n >= 4 {
            let start3 = prev_len.saturating_sub(3);
            for i in start3..(n - 3) {
                let b3 = Self::hash3(hist[i], hist[i + 1], hist[i + 2]);
                let e3 = &mut self.slots3[b3];
                if e3[0] != i as u32 {
                    e3[1] = e3[0];
                    e3[0] = i as u32;
                }
            }
        }
        if n >= 5 {
            let start4 = prev_len.saturating_sub(4);
            for i in start4..(n - 4) {
                let b4 = Self::hash4(hist[i], hist[i + 1], hist[i + 2], hist[i + 3]);
                let e4 = &mut self.slots4[b4];
                if e4[0] != i as u32 {
                    e4[1] = e4[0];
                    e4[0] = i as u32;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_extend_w16(
        &self,
        hist: &[u32],
        anchor: u32,
        draft_toks: &mut [u32; MAX_SPEC_WIDTH],
        w_mtp: usize,
        cal_confs: &[f32],
        round_costs: &[f32; MAX_SPEC_WIDTH],
        rem_toks: usize,
        rem_ctx: usize,
        unpadded_vocab: usize,
    ) -> Option<usize> {
        let max_w = rem_toks.min(rem_ctx).min(MAX_SPEC_WIDTH);
        if w_mtp < 1 || max_w <= w_mtp || hist.len() < 6 {
            return None;
        }
        draft_toks[0] = anchor;
        let h_prefix = hist.len() - 1; // `hist[h_prefix] == anchor == draft_toks[0]`
        let total_chain = h_prefix + w_mtp;
        if total_chain < 4 {
            return None;
        }
        let chain_at = |idx: usize| -> u32 {
            if idx < h_prefix {
                hist[idx]
            } else {
                draft_toks[idx - h_prefix]
            }
        };
        let k0 = chain_at(total_chain - 4);
        let k1 = chain_at(total_chain - 3);
        let k2 = chain_at(total_chain - 2);
        let k3 = chain_at(total_chain - 1);
        let prev1: Option<u32> = (total_chain >= 5).then(|| chain_at(total_chain - 5));
        let prev2: Option<u32> = (total_chain >= 6).then(|| chain_at(total_chain - 6));

        // Compute MTP prefix survival first (`surv == 1.0` when `w_mtp == 1`, i.e., 100% target-verified suffix!)
        let mut surv = 1.0_f32;
        let mut exp_mtp = 1.0_f32;
        for j in 0..(w_mtp - 1) {
            let p = cal_confs.get(j).copied().unwrap_or(0.0).clamp(0.0, 1.0);
            surv *= p;
            exp_mtp += surv;
        }
        if surv < 0.14 {
            return None;
        }

        // Priority 1: 6-gram (`0.93` decay, allowed even at `w_mtp <= 3` and up to `w = 32`!),
        //             5-gram (`0.88` decay, `w_mtp >= 4`, up to `w = 24`),
        //             4-gram (`0.82` decay, `w_mtp >= 6`, up to `w = 16`).
        let b4 = Self::hash4(k0, k1, k2, k3);
        let cands4 = self.slots4[b4];
        let mut match_cont: Option<(usize, f32, usize)> = None;
        for &pos_u32 in &cands4 {
            let pos = pos_u32 as usize;
            if pos == u32::MAX as usize || pos + 5 > hist.len() {
                continue;
            }
            if hist[pos] == k0 && hist[pos + 1] == k1 && hist[pos + 2] == k2 && hist[pos + 3] == k3 {
                let ok5 = prev1.is_some_and(|p1| pos >= 1 && hist[pos - 1] == p1);
                let ok6 = ok5 && prev2.is_some_and(|p2| pos >= 2 && hist[pos - 2] == p2);
                if ok6 {
                    match_cont = Some((pos + 4, 0.93, 16));
                    break;
                } else if ok5 && w_mtp >= 4 {
                    match_cont = Some((pos + 4, 0.86, 16));
                    break;
                } else if w_mtp >= 6 {
                    match_cont = Some((pos + 4, 0.80, 16));
                    break;
                }
            }
        }

        // Priority 2: Unambiguous or consistent 3-gram `[k1, k2, k3]` when `w_mtp >= 6` (`up to w = 16`)
        if match_cont.is_none() && w_mtp >= 6 {
            let b3 = Self::hash3(k1, k2, k3);
            let cands3 = self.slots3[b3];
            let p0 = cands3[0] as usize;
            let p1 = cands3[1] as usize;
            if p0 != u32::MAX as usize && p0 + 4 <= hist.len()
                && hist[p0] == k1 && hist[p0 + 1] == k2 && hist[p0 + 2] == k3
            {
                let unique = p1 == u32::MAX as usize;
                let consistent = !unique
                    && p1 + 4 <= hist.len()
                    && hist[p1] == k1 && hist[p1 + 1] == k2 && hist[p1 + 2] == k3
                    && hist[p0 + 3] == hist[p1 + 3];
                if unique || consistent {
                    match_cont = Some((p0 + 3, 0.78, 16));
                }
            }
        }

        let (cont_idx, step_decay, cap_w) = match_cont?;
        let eff_max_w = max_w.min(cap_w);
        if eff_max_w <= w_mtp {
            return None;
        }
        let avail_ext = (hist.len() - cont_idx).min(eff_max_w - w_mtp);
        if avail_ext == 0 {
            return None;
        }

        let mut filled = w_mtp;
        for step in 0..avail_ext {
            let cand = hist[cont_idx + step];
            if (cand as usize) >= unpadded_vocab {
                break;
            }
            draft_toks[w_mtp + step] = cand;
            filled += 1;
        }
        if filled <= w_mtp || (w_mtp >= 4 && filled <= 8) {
            return None;
        }

        let base_rate = exp_mtp / round_costs[w_mtp - 1].max(0.1);
        let mut best_w = w_mtp;
        let mut best_rate = base_rate * 1.03;
        for &cand_w in &[8usize, 10, 12, 16] {
            let eff_w = cand_w.min(filled);
            if eff_w <= w_mtp || eff_w <= best_w {
                continue;
            }
            let mut s = surv;
            let mut exp_w = exp_mtp;
            for _ in w_mtp..eff_w {
                s *= step_decay;
                exp_w += s;
            }
            let rate = exp_w / round_costs[eff_w - 1].max(0.1);
            if rate > best_rate {
                best_rate = rate;
                best_w = eff_w;
            }
        }
        if best_w > w_mtp { Some(best_w) } else { None }
    }
}

fn pick_calibrated_verify_width(
    confs: &[f32],
    round_costs: &[f32; MAX_SPEC_WIDTH],
    rem_toks: usize,
    rem_ctx: usize,
) -> (usize, usize) {
    const WIDTHS: [usize; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
    let max_w = rem_toks.min(rem_ctx).clamp(1, 8);
    // A/B harness hook: pin the verify width so a lever's effect is not masked by the
    // calibration picking a different w between runs. Requires INK_NO_W16 to also stop
    // the suffix extension from overriding it.
    if let Ok(v) = std::env::var("INK_SPEC_W") {
        if let Ok(fw) = v.parse::<usize>() {
            let fw = fw.clamp(1, max_w);
            return (fw - 1, fw);
        }
    }
    let mut cum_expected = [1.0_f32; 9];
    let mut surv = 1.0_f32;
    for (j, &c) in confs.iter().take(7).enumerate() {
        let p = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
        surv *= p;
        cum_expected[j + 2] = cum_expected[j + 1] + surv;
    }
    for j in (confs.len().min(7) + 2)..=8 {
        cum_expected[j] = cum_expected[j - 1];
    }

    let mut best_w = 1usize;
    let mut best_rate = cum_expected[1] / round_costs[0].max(0.1);
    for &w in &WIDTHS[1..] {
        if w > max_w {
            if max_w > best_w {
                let rate = cum_expected[max_w] / round_costs[max_w - 1].max(0.1);
                if rate > best_rate {
                    best_w = max_w;
                }
            }
            break;
        }
        let rate = cum_expected[w] / round_costs[w - 1].max(0.1);
        if rate > best_rate {
            best_rate = rate;
            best_w = w;
        }
    }
    (best_w - 1, best_w)
}

/// Choose `(bucket_idx, verify_width)` from `ADAPTIVE_WIDTH_BUCKETS = [1, 2, 3, 4, 6, 8]` maximizing expected
/// `emitted_tokens / round_ms` given `confs[0..7]` (`s_j = prod_{i <= j} conf[i]`, matching Siphon's `WidthPolicy`).
pub fn pick_adaptive_verify_width(confs: &[f32], rem_toks: usize, rem_ctx: usize) -> (usize, usize) {
    const BUCKETS: [(usize, usize, f32); 6] = [
        (0, 1, 3.30),
        (1, 2, 4.15),
        (2, 3, 4.75),
        (3, 4, 5.15),
        (4, 6, 6.10),
        (5, 8, 7.05),
    ];
    let max_w = rem_toks.min(rem_ctx).clamp(1, 8);
    let mut cum_expected = [1.0_f32; 9];
    let mut surv = 1.0_f32;
    for (j, &c) in confs.iter().take(7).enumerate() {
        let p = if c.is_finite() { c.clamp(0.0, 1.0) } else { 0.0 };
        surv *= p;
        cum_expected[j + 2] = cum_expected[j + 1] + surv;
    }
    for j in (confs.len().min(7) + 2)..=8 {
        cum_expected[j] = cum_expected[j - 1];
    }

    let mut best = (BUCKETS[0].0, BUCKETS[0].1);
    let mut best_rate = cum_expected[1] / BUCKETS[0].2;
    for &(idx, w, cost_ms) in &BUCKETS[1..] {
        if w > max_w {
            break;
        }
        let rate = cum_expected[w] / cost_ms;
        if rate > best_rate {
            best_rate = rate;
            best = (idx, w);
        }
    }
    best
}

#[cfg(test)]
#[test]
fn gqa3_verification_matches_single_step_taps() -> Result<()> {
    if !crate::runtime::has_cuda_gpu() {
        return Ok(());
    }
    let dev = Device::get(0)?;
    if dev.sm()? != Sm::Sm121a {
        return Ok(());
    }
    let dir = tempfile::tempdir()?;
    let mut cfg = crate::toy_ckpt::toy_inkling2_config(true, true);
    cfg.text.num_attention_heads = 3 * cfg.text.num_key_value_heads;
    cfg.text.swa_num_attention_heads = cfg.text.num_attention_heads;
    cfg.text.loop_config.as_mut().unwrap().gate_rank = 64;
    crate::toy_ckpt::write_toy_checkpoint_with_cfg(dir.path(), &cfg)?;
    let mut runner = InklingCuda::open(dir.path(), 256, 64, true)?;

    let prompt: Vec<u32> = (0..(cfg.text.sliding_window_size - cfg.text.sconv_kernel_size) as u32).collect();
    let inputs: Vec<u32> = (0..MAX_SPEC_WIDTH as u32).collect();
    runner.prefill(&prompt, true)?;
    let mut io = vec![runner.slot.pos as u32, runner.slot.mtp_len as u32];
    io.extend_from_slice(&inputs);
    runner.slot.d_round_io.write_async(0, bytemuck::cast_slice(&io), &runner.stream)?;
    runner.verify_bs_device_body(inputs.len(), MAX_SPEC_WIDTH)?;
    runner.stream.synchronize()?;
    let verified = (0..inputs.len())
        .map(|row| runner.debug_read_captured_taps(row))
        .collect::<Result<Vec<_>>>()?;

    runner.reset()?;
    runner.prefill(&prompt, true)?;
    for (row, token) in inputs.into_iter().enumerate() {
        runner.step_m1_taps(token)?;
        let single = runner.debug_read_captured_taps(0)?;
        for (tap, (a, b)) in single.iter().zip(&verified[row]).enumerate() {
            if let Some(col) = a.iter().zip(b).position(|(x, y)| x.to_bits() != y.to_bits()) {
                bail!("GQA-3 mismatch at row {row} tap {tap} column {col}: {} vs {}", a[col], b[col]);
            }
        }
    }
    Ok(())
}

fn compute_ink_prefix_cache_layout(
    pf_enabled: bool,
    explicit_slots: Option<usize>,
    host_budget: usize,
    anchor_bytes: usize,
    page_bytes: usize,
    ctx_len: usize,
) -> (usize, usize, bool, usize) {
    let n_anchors = if !pf_enabled {
        0
    } else if let Some(s) = explicit_slots {
        s.min(32)
    } else if host_budget > 0 && anchor_bytes > 0 {
        ((host_budget * 3 / 5) / anchor_bytes)
            .clamp(2, 12)
            .min(host_budget / anchor_bytes)
    } else {
        0
    };
    let kv_budget = host_budget.saturating_sub(n_anchors * anchor_bytes);
    let max_kv_pages = if pf_enabled && page_bytes > 0 {
        kv_budget / page_bytes
    } else {
        0
    };
    let (n_conv_banks, has_base_bank, host_bank_max_tokens) = if pf_enabled && max_kv_pages >= 4 {
        let n_cb = if max_kv_pages >= 48 { 3 } else { 2 };
        let per_bank_pages = (max_kv_pages / (n_cb + 1)).max(1);
        (n_cb, true, (per_bank_pages * INK_HOST_KV_PAGE_TOKS).min(ctx_len))
    } else {
        (0, false, 0)
    };
    (n_anchors, n_conv_banks, has_base_bank, host_bank_max_tokens)
}

#[cfg(test)]
mod host_unit_tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    #[test]
    fn tp_inkling_draft_sync_verdict_round_zero_blocks_and_sequences_multi_round() {
        let sync = Arc::new(TpInklingDraftSync::new());
        // Lockstep ack simulates the cross-GPU forward pass + TpSinkGate barrier between rounds
        // so producer never laps the 4-slot ring before follower drains each round.
        let ack = Arc::new(AtomicU64::new(0));
        let expected: Vec<Vec<u32>> = vec![
            vec![777],                            // round 0: prefill anchor
            vec![11, 22, 33, 44],                 // round 1: 4-token spec round
            vec![99],                             // round 2: 1-token spec rejection
            vec![501, 502, 503, 504, 505, 506],   // round 3: 6-token spec burst
            vec![888],                            // round 4: wraps slot 0 (M=1 fallback / do_step_m1)
            vec![1, 2, 3, 4, 5, 6, 7, 8],         // round 5: wraps slot 1 (full bs=8 round)
            vec![42],                             // round 6: wraps slot 2 (outer M=1 fallback)
            vec![314, 159],                       // round 7: wraps slot 3
            vec![2718],                           // round 8: wraps slot 0 again
        ];

        let sync_r1 = Arc::clone(&sync);
        let ack_r1 = Arc::clone(&ack);
        let n_rounds = expected.len() as u64;
        let follower = std::thread::spawn(move || {
            let mut got = Vec::with_capacity(n_rounds as usize);
            for r in 0..n_rounds {
                let mut vt = [0u32; MAX_SPEC_WIDTH];
                let e = sync_r1
                    .wait_verdict(r, &mut vt)
                    .expect("verdict should not abort");
                got.push(vt[..e].to_vec());
                ack_r1.store(r + 1, Ordering::Release);
            }
            got
        });

        // Give follower head-start on round 0 so `wait_verdict(0)` executes BEFORE `publish_verdict(0)`.
        std::thread::sleep(std::time::Duration::from_millis(10));
        assert_eq!(
            ack.load(Ordering::Acquire),
            0,
            "wait_verdict(0) returned prematurely before publish_verdict(0)!"
        );

        for (r, toks) in expected.iter().enumerate() {
            sync.publish_verdict(r as u64, toks.len(), toks);
            while ack.load(Ordering::Acquire) <= r as u64 {
                std::hint::spin_loop();
            }
        }
        let got = follower.join().unwrap();
        assert_eq!(got, expected);

        // Verify `abort()` unblocks `wait_verdict(0)` cleanly with `None`.
        let aborted_sync = TpInklingDraftSync::new();
        aborted_sync.abort();
        let mut vt = [0u32; MAX_SPEC_WIDTH];
        assert_eq!(aborted_sync.wait_verdict(0, &mut vt), None);
    }

    #[test]
    fn tp_inkling_draft_sync_remote_round_trip_and_abort() -> Result<()> {
        if !crate::runtime::has_cuda_gpu()
            || crate::rdma::IbvLib::load().is_err()
            || crate::rdma::discover_roce_rails(None).map_or(true, |r| r.is_empty())
        {
            eprintln!("[skip] tp_inkling_draft_sync_remote_round_trip_and_abort: no CUDA/RoCEv2");
            return Ok(());
        }
        let dev = Device::get(0)?;
        let ctx = Context::primary(&dev)?;
        let (tx01, rx01) = std::sync::mpsc::channel::<crate::rdma_proxy::RdmaRingHandshake>();
        let (tx10, rx10) = std::sync::mpsc::channel::<crate::rdma_proxy::RdmaRingHandshake>();
        let ctx0 = ctx.clone();
        let ctx1 = ctx.clone();
        let (_c0, mb0, _c1, mb1) = std::thread::scope(|s| -> Result<_> {
            let h1 = s.spawn(move || {
                crate::tp::Tp2Comm::open_rdma(&ctx1, 1, 2048, 8, |hs1| {
                    tx10.send(hs1).map_err(|e| anyhow::anyhow!("{e}"))?;
                    rx01.recv().map_err(|e| anyhow::anyhow!("{e}"))
                })
            });
            let (c0, mb0) = crate::tp::Tp2Comm::open_rdma(&ctx0, 0, 2048, 8, |hs0| {
                tx01.send(hs0).map_err(|e| anyhow::anyhow!("{e}"))?;
                rx10.recv().map_err(|e| anyhow::anyhow!("{e}"))
            })?;
            let (c1, mb1) = h1.join().expect("rank1 open_rdma")?;
            Ok((c0, mb0, c1, mb1))
        })?;

        // Epoch 1: round-trip anchor verdict (round 0), spec round (round 1..=2), and verdicts (round 1..=2).
        let sync0 = TpInklingDraftSync::new_remote(Arc::clone(&mb0), true, 1);
        let sync1 = TpInklingDraftSync::new_remote(Arc::clone(&mb1), false, 1);
        assert!(sync0.is_remote());
        assert!(sync1.is_remote());

        sync0.publish_verdict(0, 1, &[777]);
        let mut vt = [0u32; MAX_SPEC_WIDTH];
        assert_eq!(sync1.wait_verdict(0, &mut vt), Some(1));
        assert_eq!(vt[0], 777);

        let d1 = [10u32, 20, 30, 40, 50, 60, 70, 80];
        sync0.publish_round(1, 2, d1.len(), 6, &d1);
        let mut out_d = [0u32; MAX_SPEC_WIDTH];
        assert_eq!(sync1.wait_round(1, &mut out_d), Some((2, d1.len(), 6)));
        assert_eq!(&out_d[..d1.len()], &d1);

        let v1 = [11u32, 22, 33, 44];
        sync0.publish_verdict(1, v1.len(), &v1);
        assert_eq!(sync1.wait_verdict(1, &mut vt), Some(v1.len()));
        assert_eq!(&vt[..v1.len()], &v1);

        // Mode 1 (plain M=1) + mode 0 (skip) on round 2 & 3.
        sync0.publish_round(2, 1, 0, 0, &[]);
        assert_eq!(sync1.wait_round(2, &mut out_d), Some((1, 0, 0)));
        sync0.publish_verdict(2, 1, &[99]);
        assert_eq!(sync1.wait_verdict(2, &mut vt), Some(1));
        assert_eq!(vt[0], 99);

        // Epoch 2: Rank 0 abort unblocks Rank 1 wait_round AND wait_verdict cleanly, leaving mailbox reusable.
        let sync0_e2 = TpInklingDraftSync::new_remote(Arc::clone(&mb0), true, 2);
        let sync1_e2 = Arc::new(TpInklingDraftSync::new_remote(Arc::clone(&mb1), false, 2));
        let s1_wait = Arc::clone(&sync1_e2);
        let h_abort = std::thread::spawn(move || {
            let mut d = [0u32; MAX_SPEC_WIDTH];
            let r_res = s1_wait.wait_round(1, &mut d);
            let v_res = s1_wait.wait_verdict(0, &mut d);
            (r_res, v_res)
        });
        std::thread::sleep(std::time::Duration::from_millis(5));
        sync0_e2.abort();
        let (r_res, v_res) = h_abort.join().unwrap();
        assert_eq!(r_res, None);
        assert_eq!(v_res, None);

        // Epoch 3: Mailbox still works after Rank 0 per-epoch abort!
        let sync0_e3 = TpInklingDraftSync::new_remote(Arc::clone(&mb0), true, 3);
        let sync1_e3 = TpInklingDraftSync::new_remote(Arc::clone(&mb1), false, 3);
        sync0_e3.publish_round(1, 2, 3, 3, &[301, 302, 303]);
        assert_eq!(sync1_e3.wait_round(1, &mut out_d), Some((2, 3, 3)));
        assert_eq!(&out_d[..3], &[301, 302, 303]);

        // Epoch 4: Rank 1 local abort poisons mailbox cleanly.
        let sync1_e4 = TpInklingDraftSync::new_remote(Arc::clone(&mb1), false, 4);
        sync1_e4.abort();
        assert_eq!(sync1_e4.wait_round(1, &mut out_d), None);
        assert_eq!(sync1_e4.wait_verdict(0, &mut vt), None);
        Ok(())
    }

    #[test]
    fn ink_prefix_cache_layout_respects_tight_budget_and_bank_page_cap() {
        let anchor_b = 80 << 20; // 80 MiB (e.g. arena + DFlash2 KV rings)
        let page_b = 20 << 20;   // 20 MiB per 4K-token page
        let ctx_len = 65536;

        // 0 budget -> 0 anchors, 0 banks.
        assert_eq!(
            compute_ink_prefix_cache_layout(true, None, 0, anchor_b, page_b, ctx_len),
            (0, 0, false, 0)
        );
        // Budget smaller than 1 anchor -> 0 anchors (never pins more than budget).
        assert_eq!(
            compute_ink_prefix_cache_layout(true, None, 60 << 20, anchor_b, page_b, ctx_len),
            (0, 0, false, 0)
        );
        // Budget in `[anchor_b, 2 * anchor_b)` -> 1 anchor (must NOT force 2 anchors via clamp(2, 12)!).
        let (na1, ncb1, hb1, cap1) =
            compute_ink_prefix_cache_layout(true, None, 120 << 20, anchor_b, page_b, ctx_len);
        assert_eq!((na1, ncb1, hb1, cap1), (1, 0, false, 0));

        // 2 anchors + exactly 4 KV pages (`160 MiB + 80 MiB = 240 MiB`):
        // `n_cb = 2, has_base = true` -> 3 total banks, so `per_bank_pages = (4 / 3).max(1) = 1`
        // (3 pages total <= 4-page budget, NOT `3 * 4 = 12` pages!).
        let budget_4p = 2 * anchor_b + 4 * page_b;
        let (na4, ncb4, hb4, cap4) =
            compute_ink_prefix_cache_layout(true, None, budget_4p, anchor_b, page_b, ctx_len);
        assert_eq!(na4, 2);
        assert_eq!((ncb4, hb4), (2, true));
        assert_eq!(cap4, INK_HOST_KV_PAGE_TOKS);

        // Across a wide sweep of budgets, total max pinned bytes (anchors + all banks) <= budget.
        for mb in [0usize, 40, 80, 159, 160, 240, 320, 512, 1024, 2048, 4096] {
            let budget = mb << 20;
            let (na, ncb, hb, cap_toks) =
                compute_ink_prefix_cache_layout(true, None, budget, anchor_b, page_b, ctx_len);
            let n_banks = ncb + usize::from(hb);
            let pages_per_bank = cap_toks.div_ceil(INK_HOST_KV_PAGE_TOKS);
            let max_pinned = na * anchor_b + n_banks * pages_per_bank * page_b;
            assert!(
                max_pinned <= budget,
                "budget={mb} MiB exceeded by max_pinned={} MiB (na={na}, banks={n_banks}, cap_toks={cap_toks})",
                max_pinned >> 20
            );
        }
    }

    fn assert_indexed_sampling_matches_dense(
        dense: &[f32],
        sparse: &[(u32, f32)],
        cfg: &CudaSampleCfg,
    ) {
        assert!(sparse.windows(2).all(|w| w[0].0 < w[1].0));
        for seed in [0, 1, 42, 0x9E37_79B9_7F4A_7C15, u64::MAX] {
            let (mut dense_rng, mut sparse_rng, mut expected_rng) = (seed, seed, seed);
            for _ in 0..32 {
                assert_eq!(
                    sample_host_logits(dense, cfg, &mut dense_rng),
                    sample_host_indexed_logits(sparse.iter().copied(), cfg, &mut sparse_rng),
                    "cfg={cfg:?}, seed={seed}"
                );
                if cfg.temp > 0.0 && dense.iter().any(|v| v.is_finite()) {
                    xorshift_f64(&mut expected_rng);
                }
                assert_eq!(dense_rng, expected_rng, "dense RNG, cfg={cfg:?}");
                assert_eq!(sparse_rng, expected_rng, "sparse RNG, cfg={cfg:?}");
            }
        }
    }

    #[test]
    fn host_indexed_sampling_matches_dense_top_candidates() {
        // Non-contiguous global IDs; both varied logits and ties across the cap.
        for tied in [false, true] {
            let mut dense = vec![-20.0; 521];
            for j in 0..96 {
                dense[7 + j * 5] = if tied { 3.0 } else { ((j * 37) % 97) as f32 / 24.0 };
            }
            let mut sparse: Vec<(u32, f32)> = dense.iter().copied().enumerate()
                .map(|(i, v)| (i as u32, v)).collect();
            sparse.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            sparse.truncate(64);
            sparse.sort_unstable_by_key(|&(id, _)| id);
            for top_k in [0, 1, 20, 40, 64, 65, 128] {
                for top_p in [0.0, 0.5, 0.92, 1.0] {
                    for min_p in [0.0, 0.03, 0.5, 1.0] {
                        let cfg = CudaSampleCfg {
                            temp: 0.6, top_k, top_p, min_p, ..Default::default()
                        };
                        assert_indexed_sampling_matches_dense(&dense, &sparse, &cfg);
                    }
                }
            }
        }
    }

    #[test]
    fn host_indexed_sampling_preserves_ties_and_nonfinite_behavior() {
        let cases = [
            (vec![(7, 3.0), (19, 3.0), (43, 2.0)], 7, 7),
            // Greedy uses total_cmp (including NaN); sampling skips nonfinite logits.
            (vec![(7, f32::INFINITY), (19, f32::from_bits(0x7fc0_0000)),
                  (43, 2.0), (59, f32::NEG_INFINITY)], 19, 43),
            // Strict `>` replacement does not replace -0.0 with +0.0 at k=1.
            (vec![(7, -0.0), (19, 0.0)], 19, 7),
        ];
        for (sparse, greedy_token, sampled_token) in cases {
            let mut dense = vec![f32::NEG_INFINITY; 64];
            for &(id, v) in &sparse {
                dense[id as usize] = v;
            }
            for temp in [0.0, 0.6] {
                let cfg = CudaSampleCfg { temp, top_k: 1, ..Default::default() };
                assert_indexed_sampling_matches_dense(&dense, &sparse, &cfg);
                let mut rng = 42;
                assert_eq!(
                    sample_host_indexed_logits(sparse.iter().copied(), &cfg, &mut rng),
                    if temp == 0.0 { greedy_token } else { sampled_token }
                );
            }
            for top_k in [0, 20, 40, 64, 128] {
                let cfg = CudaSampleCfg { temp: 0.6, top_k, ..Default::default() };
                assert_indexed_sampling_matches_dense(&dense, &sparse, &cfg);
            }
        }

        let sparse = [(7, f32::NAN), (19, f32::INFINITY), (43, f32::NEG_INFINITY)];
        let mut dense = vec![f32::NEG_INFINITY; 64];
        for &(id, v) in &sparse {
            dense[id as usize] = v;
        }
        let cfg = CudaSampleCfg { temp: 0.6, ..Default::default() };
        assert_indexed_sampling_matches_dense(&dense, &sparse, &cfg);
        let mut rng = 42;
        assert_eq!(sample_host_indexed_logits(sparse.iter().copied(), &cfg, &mut rng), 0);
        assert_eq!(rng, 42);
        for temp in [0.0, 0.6] {
            let cfg = CudaSampleCfg { temp, ..Default::default() };
            assert_indexed_sampling_matches_dense(&[], &[], &cfg);
            assert_eq!(sample_host_indexed_logits(std::iter::empty(), &cfg, &mut rng), 0);
            assert_eq!(rng, 42);
        }
    }

    #[test]
    fn host_sampling_zero_seed_follows_model_rng() {
        // Each of the five IDs has probability 0.2. An absorbing zero state
        // would repeatedly select ID 0 and accept every in-support draft.
        let logits = [0.0; 5];
        let cfg = CudaSampleCfg { temp: 0.7, top_k: 5, ..Default::default() };
        let reference = model::sample::SampleCfg { temp: 0.7, top_k: 5, top_p: 1.0, ..Default::default() };
        for seed in [0, 1, 42, u64::MAX] {
            let mut expected = model::sample::Rng::new(seed);
            let mut actual = seed;
            for _ in 0..17 {
                let token = model::sample::sample(&logits, &reference, &mut expected);
                assert_eq!(sample_host_logits(&logits, &cfg, &mut actual), token);
                assert_eq!(actual, expected.state());
            }
        }

        let mut zero = 0;
        let mut one = 1;
        let greedy = CudaSampleCfg::default();
        assert_eq!(sample_host_logits(&logits, &greedy, &mut zero), 0);
        assert_eq!(accept_or_resample_host(&logits, 0, &greedy, &mut zero), (true, 0));
        assert_eq!(zero, 0, "greedy decoding must not advance the RNG");

        let result = accept_or_resample_host(&logits, 0, &cfg, &mut zero);
        assert_eq!(result, accept_or_resample_host(&logits, 0, &cfg, &mut one));
        assert!(!result.0);
        assert_eq!(zero, one);
    }

    #[test]
    fn accept_or_resample_host_matches_sample_host_logits_marginal_distribution() {
        let logits = [
            3.1_f32, 2.7, 2.2, 1.8, 1.5, 1.1, 0.7, 0.3, -0.2, -0.9, -2.0, -4.5,
        ];
        let cfg = CudaSampleCfg {
            temp: 0.6,
            top_k: 8,
            top_p: 0.92,
            min_p: 0.03,
            presence_penalty: 0.0,
        };
        let trials = 40_000usize;
        let mut base_counts = [0usize; 12];
        let mut rng_base = 0x9E37_79B9_7F4A_7C15_u64;
        for _ in 0..trials {
            let t = sample_host_logits(&logits, &cfg, &mut rng_base) as usize;
            base_counts[t] += 1;
        }
        // Test high-prob top-1 draft (0), mid-nucleus draft (3), and truncated zero-prob draft (11).
        for draft_tok in [0u32, 3, 11] {
            let mut spec_counts = [0usize; 12];
            let mut rng_spec = 0xD1B5_4A32_D192_ED03_u64 ^ (draft_tok as u64 + 1);
            for _ in 0..trials {
                let (_, t) = accept_or_resample_host(&logits, draft_tok, &cfg, &mut rng_spec);
                spec_counts[t as usize] += 1;
            }
            for i in 0..logits.len() {
                if base_counts[i] == 0 {
                    assert_eq!(
                        spec_counts[i], 0,
                        "draft={draft_tok} leaked token {i} outside truncated support"
                    );
                }
                let p_base = base_counts[i] as f64 / trials as f64;
                let p_spec = spec_counts[i] as f64 / trials as f64;
                assert!(
                    (p_base - p_spec).abs() < 0.012,
                    "draft={draft_tok} tok={i} marginal mismatch: base={p_base:.4} vs spec={p_spec:.4}"
                );
            }
        }
    }
}
