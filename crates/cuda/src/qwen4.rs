//! Native zero-`cuBLAS` / zero-`NCCL` CUDA inference engine for **Qwen4 (`qwen4exp`, e.g. Qwen4-35B-A3B)**
//! supporting both single-card (`TP=1`) and dual-card PCIe (`TP=2`) RTX 3090 (`sm_86`) & RTX 5090 (`sm_120a`):
//!
//! - 4-stream Hyper-Connections (`hc_mult = 4, low_rank = 256`)
//! - 30-layer Gated DeltaNet (`D = 128`, modulo K-head pairing preserved cleanly under `TP=2`)
//! - 10-layer Qwen Sparse Attention (`hd = 256`, partial NeoX RoPE-64, 4-head Lightning Indexer + O(N) 3-pass
//!   FP16 radix `top-512` + `F16` / `Q8_0` KV cache up to `128K+` context)
//! - Dual-mode Layer-1 20.5B PLE (`CudaPleStore::HostPread` for `TP=1` / `--ple-cpu`; automatic
//!   `CudaPleStore::VramSharded` sharded across GPUs at `TP=2` for zero NVMe I/O!)
//! - 256-routed top-8 + 1-shared-expert MoE (`QscMoeExperts::upload_split_gate_up`, exact 256-elem superblock split)
//! - Native `blk.40` (`nextn`) MTP speculative decoding (replicated at `TP=2` -> 0 draft PCIe syncs!)
//! - Captured CUDA Graphs for `M=1` decode, `M=2..4` MTP verify, and `blk.40` draft/catch-up, plus GPU-resident
//!   multi-turn `PrefixSlot` recurrent state caching (`~0.5 ms` restore).

use crate::kv_snapshot::{self, Reader, Writer};
use crate::params::{Ink2VocabRedArgs, Q4ArgmaxArgs, Q4GdnArgs, Q4HcArgs, Q4MoeArgs, Q4QsaArgs, Q4QscPleArgs, QscLinearArgs, QscQuantXArgs};
use crate::qsc_cuda::{qsc_pdl_enabled, stream_bytes_per_block, QscLinear, QscMoeExperts};
use crate::qwen35::{read_nvfp4_expert_scales, read_nvfp4_scalar_scale, scales_match};
use crate::runner::{align256, env_flag, try_capture_graph, CudaSampleCfg, CudaSpecStats};
use crate::runtime::{
    copy_dtod_async, copy_uva_async, host_kv_budget_bytes_net, Context, Device, DeviceBuffer, Event,
    GraphExec, HostKvMode, HostMappedBuffer, Kernels, KvBuf, LaunchConfig, MemBuffer, Sm, Stream,
};
use crate::tp::{PpLink, PpLinkEnd, PpPleComm, PpPleEndpoint, Tp2Comm, Tp4Comm, TpRankEndpoints, TP2_DEFAULT_SYNCS_PER_STEP};
use crate::weights::upload_f32s;
use anyhow::{anyhow, bail, ensure, Context as _, Result};
use gguf::Gguf;
use half::{bf16, f16};
use quant::{dequant_row, segments, Canonical, STREAM_CODES};
use sidecar::{canonical_id, Sidecar};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

/// Host logits from one TP rank. Compact payloads contain, per row, 64 values and
/// 64 global token IDs (stored as raw u32 bits), plus the original shard width.
#[derive(Default)]
pub struct TpSampleLogits {
    values: Vec<f32>,
    compact_vocab: Option<usize>,
}

impl TpSampleLogits {
    fn append_row(&self, row: usize, rows: usize, offset: usize, vocab: usize, out: &mut Vec<(u32, f32)>) -> usize {
        if let Some(width) = self.compact_vocab {
            let src = &self.values[row * 128..(row + 1) * 128];
            for i in 0..64 {
                let id = src[64 + i].to_bits();
                if (id as usize) < vocab && src[i].is_finite() {
                    out.push((id, src[i]));
                }
            }
            width
        } else {
            let width = self.values.len() / rows;
            let src = &self.values[row * width..(row + 1) * width];
            out.extend(src.iter().take(vocab.saturating_sub(offset)).enumerate()
                .map(|(i, &v)| ((offset + i) as u32, v)));
            width
        }
    }
}

/// Lock-free L3-cache (`Local`) or RoCEv2 RDMA mailbox (`Remote`) draft-token sync keeping
/// `TP=2`/`TP=4` ranks locked to identical `(verify_m, n_drafts, batch_toks[..verify_m])` and
/// post-verify `(mode, next_k, suffix_hit)` so split-K prefill noise or suffix matches can never
/// diverge `m` / `n_acc` / `emitted` and deadlock `tp2_push_sum_bf16`.
///
/// On `Remote`, `batch` uses `RdmaMailbox` slot `0` (`wire_seq = (epoch << 28) | (round << 2) | 0`)
/// and `post` uses slot `1` (`wire_seq = (epoch << 28) | (round << 2) | 1`), keeping slots `2..3`
/// completely disjoint for [`crate::engine::TpTokenGate`].
pub enum TpDraftSync {
    Local {
        seq: AtomicU64,
        aborted: AtomicBool,
        slots: [[AtomicU32; 18]; 4],
        post_seq: AtomicU64,
        post_slots: [[AtomicU32; 4]; 4],
        peer_logits_seq: [AtomicU64; 3],
        peer_logits: [std::sync::Mutex<TpSampleLogits>; 3],
        mismatches: AtomicU64,
    },
    Remote {
        mailbox: Arc<crate::rdma_proxy::RdmaMailbox>,
        is_rank0: bool,
        epoch: AtomicU64,
        mismatches: AtomicU64,
    },
}

const DRAFT_SYNC_MAX_ROUND: u64 = 0x03FF_FFFE;
const DRAFT_SYNC_ABORT_ROUND: u64 = 0x03FF_FFFF;
const DRAFT_SYNC_ABORT_SENTINEL: u32 = u32::MAX;

#[inline]
fn draft_wire_seq(epoch: u64, round: u64, ch: u64) -> u64 {
    debug_assert!(ch < 2);
    let e = epoch.max(1);
    (e << 28) | ((round & 0x03FF_FFFF) << 2) | ch
}

impl TpDraftSync {
    pub fn new() -> Self {
        Self::Local {
            seq: AtomicU64::new(0),
            aborted: AtomicBool::new(false),
            slots: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU32::new(0))),
            post_seq: AtomicU64::new(0),
            post_slots: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU32::new(0))),
            peer_logits_seq: std::array::from_fn(|_| AtomicU64::new(0)),
            peer_logits: std::array::from_fn(|_| std::sync::Mutex::new(TpSampleLogits::default())),
            mismatches: AtomicU64::new(0),
        }
    }

    pub fn new_remote(
        mailbox: Arc<crate::rdma_proxy::RdmaMailbox>,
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

    /// Publish Rank `rank` (`1..=3`)'s `[m * local_vocab]` logits for sampled local `TP=2/4` DFlash-2 verification.
    pub fn publish_peer_logits_rank(&self, rank: usize, round1: u64, logits: Vec<f32>) {
        self.publish_peer_sample_rank(rank, round1, TpSampleLogits { values: logits, compact_vocab: None });
    }

    fn publish_peer_sample_rank(&self, rank: usize, round1: u64, logits: TpSampleLogits) {
        if let Self::Local { peer_logits_seq, peer_logits, .. } = self {
            let idx = rank.saturating_sub(1);
            if idx < 3 {
                *peer_logits[idx].lock().unwrap() = logits;
                peer_logits_seq[idx].store(round1, Ordering::Release);
            }
        }
    }

    /// Wait for Rank `rank` (`1..=3`)'s logits for `round1` (local `TP=2/4`), returning `None` if aborted or remote.
    pub fn wait_peer_logits_rank(&self, rank: usize, round1: u64) -> Option<Vec<f32>> {
        self.wait_peer_sample_rank(rank, round1).map(|v| v.values)
    }

    fn wait_peer_sample_rank(&self, rank: usize, round1: u64) -> Option<TpSampleLogits> {
        let Self::Local { peer_logits_seq, peer_logits, aborted, .. } = self else {
            return None;
        };
        let idx = rank.saturating_sub(1);
        if idx >= 3 {
            return None;
        }
        loop {
            if peer_logits_seq[idx].load(Ordering::Acquire) >= round1 {
                break;
            }
            if aborted.load(Ordering::Acquire) {
                if peer_logits_seq[idx].load(Ordering::Acquire) >= round1 {
                    break;
                }
                return None;
            }
            std::hint::spin_loop();
        }
        Some(std::mem::take(&mut *peer_logits[idx].lock().unwrap()))
    }

    /// Publish Rank 1's `[m * local_vocab]` logits for sampled local `TP=2` DFlash-2 verification.
    pub fn publish_peer_logits(&self, round1: u64, logits: Vec<f32>) {
        self.publish_peer_logits_rank(1, round1, logits);
    }

    /// Wait for Rank 1's logits for `round1` (local `TP=2`), returning `None` if aborted or remote.
    pub fn wait_peer_logits(&self, round1: u64) -> Option<Vec<f32>> {
        self.wait_peer_logits_rank(1, round1)
    }

    /// Resets per-request state (on `Remote`, advances the monotonic epoch counter so previous
    /// request flags in `RdmaMailbox` can never alias new rounds).
    pub fn reset(&self) {
        match self {
            Self::Local { seq, aborted, post_seq, peer_logits_seq, .. } => {
                seq.store(0, Ordering::Release);
                post_seq.store(0, Ordering::Release);
                for s in peer_logits_seq {
                    s.store(0, Ordering::Release);
                }
                aborted.store(false, Ordering::Release);
            }
            Self::Remote { epoch, .. } => {
                epoch.fetch_add(1, Ordering::AcqRel);
            }
        }
    }

    /// R4-5: Lockstep post-verify decision mailbox (`~40 ns` local, `~2.5 µs` RDMA inline) so
    /// Rank 0 and Rank 1 always enter `run_mtp_post_and_draft` (or exit/flush) with identical
    /// `(mode, next_k, suffix_hit)`.
    #[inline]
    pub fn publish_post(&self, round1: u64, mode: usize, next_k: usize, suffix_hit: bool) {
        match self {
            Self::Local { post_seq, post_slots, .. } => {
                let s = &post_slots[(round1 as usize) & 3];
                s[0].store(mode as u32, Ordering::Relaxed);
                s[1].store(next_k as u32, Ordering::Relaxed);
                s[2].store(u32::from(suffix_hit), Ordering::Relaxed);
                post_seq.store(round1, Ordering::Release);
            }
            Self::Remote { mailbox, is_rank0, epoch, .. } => {
                if !*is_rank0 {
                    return;
                }
                let ep = epoch.load(Ordering::Acquire);
                let r = round1.min(DRAFT_SYNC_MAX_ROUND);
                let mut buf = [0u8; 32];
                buf[0..8].copy_from_slice(&ep.to_le_bytes());
                buf[8..16].copy_from_slice(&r.to_le_bytes());
                buf[16..20].copy_from_slice(&(mode as u32).to_le_bytes());
                buf[20..24].copy_from_slice(&(next_k as u32).to_le_bytes());
                buf[24..28].copy_from_slice(&u32::from(suffix_hit).to_le_bytes());
                let _ = mailbox.send_bytes(draft_wire_seq(ep, r, 1), &buf);
            }
        }
    }

    #[inline]
    pub fn wait_post(&self, round1: u64) -> Option<(usize, usize, bool)> {
        match self {
            Self::Local { aborted, post_seq, post_slots, .. } => {
                loop {
                    if post_seq.load(Ordering::Acquire) >= round1 {
                        break;
                    }
                    if aborted.load(Ordering::Acquire) {
                        // An abort published after this round's publish must not drop an
                        // already-published round; re-check under the acquired abort store.
                        if post_seq.load(Ordering::Acquire) >= round1 {
                            break;
                        }
                        return None;
                    }
                    std::hint::spin_loop();
                }
                let s = &post_slots[(round1 as usize) & 3];
                Some((
                    s[0].load(Ordering::Relaxed) as usize,
                    s[1].load(Ordering::Relaxed) as usize,
                    s[2].load(Ordering::Relaxed) != 0,
                ))
            }
            Self::Remote { mailbox, epoch, .. } => {
                let ep = epoch.load(Ordering::Acquire);
                let r = round1.min(DRAFT_SYNC_MAX_ROUND);
                let bytes = mailbox.recv_bytes(draft_wire_seq(ep, r, 1))?;
                if bytes.len() < 28 {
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
                let mode = u32::from_le_bytes(bytes[16..20].try_into().ok()?);
                if mode == DRAFT_SYNC_ABORT_SENTINEL {
                    return None;
                }
                let next_k = u32::from_le_bytes(bytes[20..24].try_into().ok()?) as usize;
                let suffix_hit = u32::from_le_bytes(bytes[24..28].try_into().ok()?) != 0;
                Some((mode as usize, next_k, suffix_hit))
            }
        }
    }

    #[inline]
    pub fn publish_batch(&self, round1: u64, verify_m: usize, n_drafts: usize, toks: &[u32]) {
        match self {
            Self::Local { seq, slots, .. } => {
                let s = &slots[(round1 as usize) & 3];
                s[0].store(verify_m as u32, Ordering::Relaxed);
                s[1].store(n_drafts as u32, Ordering::Relaxed);
                for (i, &t) in toks.iter().enumerate().take(16) {
                    s[2 + i].store(t, Ordering::Relaxed);
                }
                seq.store(round1, Ordering::Release);
            }
            Self::Remote { mailbox, is_rank0, epoch, .. } => {
                if !*is_rank0 {
                    return;
                }
                let ep = epoch.load(Ordering::Acquire);
                let r = round1.min(DRAFT_SYNC_MAX_ROUND);
                let mut buf = [0u8; 88];
                buf[0..8].copy_from_slice(&ep.to_le_bytes());
                buf[8..12].copy_from_slice(&(verify_m as u32).to_le_bytes());
                buf[12..16].copy_from_slice(&(n_drafts as u32).to_le_bytes());
                for (i, &t) in toks.iter().enumerate().take(16) {
                    let off = 16 + i * 4;
                    buf[off..off + 4].copy_from_slice(&t.to_le_bytes());
                }
                buf[80..88].copy_from_slice(&r.to_le_bytes());
                let _ = mailbox.send_bytes(draft_wire_seq(ep, r, 0), &buf);
            }
        }
    }

    #[inline]
    pub fn wait_batch(&self, round1: u64, out: &mut [u32]) -> Option<(usize, usize)> {
        match self {
            Self::Local { seq, aborted, slots, mismatches, .. } => {
                loop {
                    if seq.load(Ordering::Acquire) >= round1 {
                        break;
                    }
                    if aborted.load(Ordering::Acquire) {
                        // An abort published after this round's publish must not drop an
                        // already-published round; re-check under the acquired abort store.
                        if seq.load(Ordering::Acquire) >= round1 {
                            break;
                        }
                        return None;
                    }
                    std::hint::spin_loop();
                }
                let s = &slots[(round1 as usize) & 3];
                let vm = (s[0].load(Ordering::Relaxed) as usize).min(16).min(out.len());
                let nd = (s[1].load(Ordering::Relaxed) as usize).min(vm.saturating_sub(1));
                for i in 0..vm {
                    let v = s[2 + i].load(Ordering::Relaxed);
                    if i <= nd && out[i] != v {
                        mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                    out[i] = v;
                }
                Some((vm, nd))
            }
            Self::Remote { mailbox, epoch, mismatches, .. } => {
                let ep = epoch.load(Ordering::Acquire);
                let r = round1.min(DRAFT_SYNC_MAX_ROUND);
                let bytes = mailbox.recv_bytes(draft_wire_seq(ep, r, 0))?;
                if bytes.len() < 88 {
                    return None;
                }
                let recv_ep = u64::from_le_bytes(bytes[0..8].try_into().ok()?);
                if recv_ep != ep {
                    return None;
                }
                let recv_r = u64::from_le_bytes(bytes[80..88].try_into().ok()?);
                if recv_r != r {
                    return None;
                }
                let vm_raw = u32::from_le_bytes(bytes[8..12].try_into().ok()?);
                if vm_raw == DRAFT_SYNC_ABORT_SENTINEL {
                    return None;
                }
                let vm = (vm_raw as usize).min(16).min(out.len());
                let nd = (u32::from_le_bytes(bytes[12..16].try_into().ok()?) as usize)
                    .min(vm.saturating_sub(1));
                for i in 0..vm {
                    let off = 16 + i * 4;
                    let v = u32::from_le_bytes(bytes[off..off + 4].try_into().ok()?);
                    if i <= nd && out[i] != v {
                        mismatches.fetch_add(1, Ordering::Relaxed);
                    }
                    out[i] = v;
                }
                Some((vm, nd))
            }
        }
    }

    /// Unblocks any Rank 1 parked in `wait_batch`/`wait_post`.
    ///
    /// On `Remote`:
    /// - Rank 0 sends a per-epoch abort sentinel on slots `0` and `1` (preserving the mailbox for
    ///   future epochs on recoverable errors).
    /// - Rank 1 poisons the local `RdmaMailbox` immediately via [`RdmaMailbox::abort`].
    #[inline]
    pub fn abort(&self) {
        match self {
            Self::Local { aborted, .. } => {
                aborted.store(true, Ordering::Release);
            }
            Self::Remote { mailbox, is_rank0, epoch, .. } => {
                if *is_rank0 {
                    let ep = epoch.load(Ordering::Acquire);
                    let mut batch_buf = [0u8; 88];
                    batch_buf[0..8].copy_from_slice(&ep.to_le_bytes());
                    batch_buf[8..12].copy_from_slice(&DRAFT_SYNC_ABORT_SENTINEL.to_le_bytes());
                    batch_buf[80..88].copy_from_slice(&DRAFT_SYNC_ABORT_ROUND.to_le_bytes());
                    let _ = mailbox.send_bytes(draft_wire_seq(ep, DRAFT_SYNC_ABORT_ROUND, 0), &batch_buf);

                    let mut post_buf = [0u8; 32];
                    post_buf[0..8].copy_from_slice(&ep.to_le_bytes());
                    post_buf[8..16].copy_from_slice(&DRAFT_SYNC_ABORT_ROUND.to_le_bytes());
                    post_buf[16..20].copy_from_slice(&DRAFT_SYNC_ABORT_SENTINEL.to_le_bytes());
                    let _ = mailbox.send_bytes(draft_wire_seq(ep, DRAFT_SYNC_ABORT_ROUND, 1), &post_buf);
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

/// 128 KiB L2-resident O(1) 2-way associative multi-order (`4`-gram + `3`-gram) suffix table (E7-SUFFIX)
/// extending `blk.40` MTP drafts up to `M = 8` on code refactors, JSON, tool calls, and agentic edits.
#[derive(Clone)]
struct Q4SuffixTable {
    buckets: Vec<[(u64, u32); 2]>,
    hist: Vec<u32>,
    has_prediction_seed: bool,
}

impl Q4SuffixTable {
    // 32,768 2-way buckets (65,536 4-gram slots, 768 KB host RAM) — covers 24K+ coding contexts without hash eviction.
    const MASK: usize = 32767;

    fn new() -> Self {
        Self {
            buckets: vec![[(0, 0); 2]; Self::MASK + 1],
            hist: Vec::with_capacity(32768),
            has_prediction_seed: false,
        }
    }

    fn clear(&mut self) {
        self.hist.clear();
        self.has_prediction_seed = false;
        for b in &mut self.buckets {
            *b = [(0, 0); 2];
        }
    }

    #[inline]
    fn hash4(a: u32, b: u32, c: u32, d: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= (b as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h = h.rotate_left(27).wrapping_add(c as u64);
        h ^= (d as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        (h ^ (h >> 31)) | 1
    }

    #[inline]
    fn hash3(a: u32, b: u32, c: u32) -> u64 {
        let mut h = (a as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        h ^= (b as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
        h = h.rotate_left(23).wrapping_add(c as u64);
        (h ^ (h >> 29)) | 1
    }

    #[inline]
    fn insert(&mut self, key: u64, next_pos: u32) {
        let bi = (key as usize) & Self::MASK;
        let b = &mut self.buckets[bi];
        if b[0].0 == key {
            b[0].1 = next_pos;
        } else {
            b[1] = b[0];
            b[0] = (key, next_pos);
        }
    }

    fn push_tokens(&mut self, toks: &[u32]) {
        for &t in toks {
            let n = self.hist.len();
            self.hist.push(t);
            if n >= 4
                && t != u32::MAX
                && self.hist[n - 4] != u32::MAX
                && self.hist[n - 3] != u32::MAX
                && self.hist[n - 2] != u32::MAX
                && self.hist[n - 1] != u32::MAX
            {
                let k4 = Self::hash4(self.hist[n - 4], self.hist[n - 3], self.hist[n - 2], self.hist[n - 1]);
                self.insert(k4, n as u32);
            }
        }
    }

    /// Seed an auxiliary prediction/shadow view before the live prompt, followed by a 4-token
    /// `u32::MAX` barrier so 4-grams never cross view boundaries or leak sentinels into drafts.
    fn push_seed_view(&mut self, toks: &[u32]) {
        if !toks.is_empty() {
            self.has_prediction_seed = true;
            self.push_tokens(toks);
            self.push_tokens(&[u32::MAX; 4]);
        }
    }

    /// R4-3C: O(1) exact suffix lookup ending at `[hist_tail.., cur_tok]`, returning the exact matched
    /// prefix length (`>= min_ctx`, capped at 8) iff `out.len()` non-sentinel continuation tokens exist.
    fn try_draft_exact(&self, cur_tok: u32, min_ctx: usize, out: &mut [u32]) -> usize {
        let k_want = out.len();
        let (mlen, nd) = self.try_draft_upto(cur_tok, min_ctx, out);
        if mlen >= min_ctx && nd == k_want {
            mlen
        } else {
            0
        }
    }

    /// O(1) exact suffix lookup returning `(matched_ctx_len, n_drafted)` up to `out.len()`,
    /// stopping cleanly before any `u32::MAX` seed-view sentinel and requiring `>= 1` continuation token.
    fn try_draft_upto(&self, cur_tok: u32, min_ctx: usize, out: &mut [u32]) -> (usize, usize) {
        let k_cap = out.len();
        let n = self.hist.len();
        if k_cap == 0 || n < 8 || cur_tok == u32::MAX {
            return (0, 0);
        }
        let c0 = self.hist[n - 3];
        let c1 = self.hist[n - 2];
        let c2 = self.hist[n - 1];
        let c3 = cur_tok;
        if c0 == u32::MAX || c1 == u32::MAX || c2 == u32::MAX {
            return (0, 0);
        }
        let k4 = Self::hash4(c0, c1, c2, c3);
        let bi4 = (k4 as usize) & Self::MASK;
        let mut best_len = 0usize;
        let mut best_avail = 0usize;
        let mut best_p = 0usize;
        for &(key, pos) in &self.buckets[bi4] {
            let p = pos as usize;
            if key == k4
                && p >= min_ctx
                && p < n
                && self.hist[p] != u32::MAX
                && self.hist[p - 4] == c0
                && self.hist[p - 3] == c1
                && self.hist[p - 2] == c2
                && self.hist[p - 1] == c3
            {
                let mut mlen = 4usize;
                let max_back = 8usize.min(p).min(n + 1);
                while mlen < max_back
                    && self.hist[p - 1 - mlen] != u32::MAX
                    && self.hist[n - mlen] != u32::MAX
                    && self.hist[p - 1 - mlen] == self.hist[n - mlen]
                {
                    mlen += 1;
                }
                let mut avail = 0usize;
                let max_fwd = k_cap.min(n - p);
                while avail < max_fwd && self.hist[p + avail] != u32::MAX {
                    avail += 1;
                }
                if mlen >= min_ctx && avail > 0 && (mlen > best_len || (mlen == best_len && avail > best_avail)) {
                    best_len = mlen;
                    best_avail = avail;
                    best_p = p;
                }
            }
        }
        if best_len >= min_ctx && best_avail > 0 {
            out[..best_avail].copy_from_slice(&self.hist[best_p..best_p + best_avail]);
            (best_len, best_avail)
        } else {
            (0, 0)
        }
    }

    /// Extend `block[0..cur_len]` up to `max_len` using an exact 4-gram (or 3-gram) suffix match.
    /// Uses `[prev_hist_tail, block[0..cur_len]]` when `cur_len < 4` (e.g. `cur_len == 3` with `n_draft=2`).
    fn try_extend(&self, block: &mut [u32; 16], cur_len: usize, max_len: usize) -> usize {
        if cur_len < 2 || max_len <= cur_len || self.hist.len() < 8 {
            return cur_len;
        }
        // Build the 4-token context ending at `block[cur_len - 1]`
        let mut ctx4 = [0u32; 4];
        let mut have4 = true;
        for i in 0..4 {
            let back = 4 - i; // 4, 3, 2, 1
            if back <= cur_len {
                ctx4[i] = block[cur_len - back];
            } else {
                let h_back = back - cur_len;
                if h_back <= self.hist.len() {
                    ctx4[i] = self.hist[self.hist.len() - h_back];
                } else {
                    have4 = false;
                    break;
                }
            }
        }

        let mut matched_pos: Option<usize> = None;
        if have4 && ctx4.iter().all(|&t| t != u32::MAX) {
            let k4 = Self::hash4(ctx4[0], ctx4[1], ctx4[2], ctx4[3]);
            let bi4 = (k4 as usize) & Self::MASK;
            for &(key, pos) in &self.buckets[bi4] {
                let p = pos as usize;
                if key == k4
                    && p >= 4
                    && p < self.hist.len()
                    && self.hist[p] != u32::MAX
                    && self.hist[p - 4] == ctx4[0]
                    && self.hist[p - 3] == ctx4[1]
                    && self.hist[p - 2] == ctx4[2]
                    && self.hist[p - 1] == ctx4[3]
                {
                    matched_pos = Some(p);
                    break;
                }
            }
        }
        if matched_pos.is_none()
            && cur_len >= 3
            && block[cur_len - 3] != u32::MAX
            && block[cur_len - 2] != u32::MAX
            && block[cur_len - 1] != u32::MAX
        {
            let k3 = Self::hash3(block[cur_len - 3], block[cur_len - 2], block[cur_len - 1]);
            let bi3 = (k3 as usize) & Self::MASK;
            for &(key, pos) in &self.buckets[bi3] {
                let p = pos as usize;
                if key == k3
                    && p >= 3
                    && p < self.hist.len()
                    && self.hist[p] != u32::MAX
                    && self.hist[p - 3] == block[cur_len - 3]
                    && self.hist[p - 2] == block[cur_len - 2]
                    && self.hist[p - 1] == block[cur_len - 1]
                {
                    matched_pos = Some(p);
                    break;
                }
            }
        }
        let mut out_len = cur_len;
        if let Some(p) = matched_pos {
            let avail = (self.hist.len() - p).min(max_len - cur_len);
            let mut copied = 0usize;
            for j in 0..avail {
                let tok = self.hist[p + j];
                if tok == u32::MAX {
                    break;
                }
                block[cur_len + j] = tok;
                copied += 1;
            }
            out_len = cur_len + copied;
        }
        out_len
    }
}

pub const QWEN4_DEFAULT_CHUNK: usize = 512;
const QSA_SPLIT_K: usize = 8;
use crate::qwen4_slots::{batch_slots_policy, BatchArena, BatchArenaDims, IDX_RAW_RING};

/// `(max_logit_rows, decode_rows)` for the head/sampling and split-K partial scratch at `slots`
/// batched rows: `(max_rows.min(16).max(4).max(slots), 16.max(slots))`. `slots = 1` is today's sizing.
pub fn scratch_row_caps(max_rows: usize, slots: usize) -> (usize, usize) {
    (max_rows.min(16).max(4).max(slots.max(1)), 16.max(slots.max(1)))
}

/// Default Qwen4 prefill chunk size by per-card VRAM and context length:
/// - `>= 40 GiB` (A6000 / H100): `2048`
/// - `>= 30 GiB` (RTX 5090 32 GiB): `2048` for `ctx <= 64K` (only ~0.4 GiB extra scratch with decode-only `d_part_o`),
///   `1024` for `ctx > 64K` (preserves 128K NIAH headroom)
/// - `< 30 GiB` (RTX 3090 24 GiB): `1024` at `TP >= 2`, `512` at `TP = 1`
pub fn default_qwen4_prefill_chunk(tp_size: usize, total_vram_bytes: usize, ctx_len: usize) -> usize {
    const GIB: usize = 1usize << 30;
    if total_vram_bytes >= 64 * GIB {
        4096
    } else if total_vram_bytes >= 40 * GIB {
        2048
    } else if total_vram_bytes >= 30 * GIB {
        if ctx_len <= 65_536 || tp_size > 1 { 2048 } else { 1024 }
    } else if tp_size > 1 && total_vram_bytes >= 20 * GIB {
        2048
    } else if tp_size > 1 {
        1024
    } else {
        512
    }
}

/// Partition `n_layer` trunk layers evenly across `pp_stages` pipeline stages (remainder placed on earlier stages).
pub fn partition_layers(n_layer: usize, pp_stages: usize) -> Vec<(usize, usize)> {
    partition_layers_weighted(n_layer, pp_stages, false)
}

/// VRAM-balanced stage partition: when `has_mtp && pp_stages >= 2 && n_layer >= pp_stages * 2`,
/// Stage `pp_stages - 1` hosts the full MTP MoE layer + `output.weight` (~1.25 trunk layers of VRAM),
/// so we account for 1 virtual layer on the last stage and place any extra layer on Stage 1 (avoiding
/// Stage 0 which holds `embed_w` + Layer-1 `ple_key`/`ple_value`).
/// Examples:
/// - `48` layers, `PP=3`, `has_mtp=true` -> `[0..16, 16..33, 33..48]` (`16, 17, 15+MTP` -> fits 6x 3090 @ 256K!)
/// - `48` layers, `PP=4`, `has_mtp=true` -> `[0..12, 12..25, 25..37, 37..48]` (`12, 13, 12, 11+MTP` -> balanced 8x 3090!)
/// - `48` layers, `PP=7`, `has_mtp=true` -> `[0..7, 7..14, 14..21, 21..28, 28..35, 35..42, 42..48]` (`7×6 + 6+MTP`)
pub fn partition_layers_weighted(n_layer: usize, pp_stages: usize, has_mtp: bool) -> Vec<(usize, usize)> {
    let stages = pp_stages.max(1).min(n_layer.max(1));
    let mut counts = vec![0usize; stages];
    if has_mtp && stages >= 2 && n_layer >= stages * 2 && std::env::var("LUNATIC_PP_UNIFORM").ok().as_deref() != Some("1") {
        let virt = n_layer + 1;
        let base = virt / stages;
        let rem = virt % stages;
        for s in 0..stages {
            counts[s] = base;
        }
        // Distribute `rem` extra layers starting at Stage 1 (wrapping to 0 if needed, never Stage `stages - 1` unless rem == stages - 1)
        let mut r_left = rem;
        for s in 1..stages.saturating_sub(1) {
            if r_left == 0 {
                break;
            }
            counts[s] += 1;
            r_left -= 1;
        }
        if r_left > 0 {
            counts[0] += 1;
            r_left -= 1;
        }
        if r_left > 0 {
            counts[stages - 1] += r_left;
        }
        // Remove the 1 virtual MTP layer from the last stage
        counts[stages - 1] = counts[stages - 1].saturating_sub(1);
    } else {
        let base = n_layer / stages;
        let rem = n_layer % stages;
        for s in 0..stages {
            counts[s] = base + usize::from(s < rem);
        }
    }
    let mut out = Vec::with_capacity(stages);
    let mut cur = 0usize;
    for cnt in counts {
        out.push((cur, cur + cnt));
        cur += cnt;
    }
    out
}

/// Auto-discover an external sibling `mtp-*.gguf` sidecar (e.g. `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`)
/// when the trunk GGUF does not embed `blk.{n_layer}.nextn.*` (`nextn_layers == 0`).
pub fn discover_external_mtp_path(model_path: &Path) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("LUNATIC_QWEN4_MTP") {
        let t = env_p.trim();
        if !t.is_empty() {
            let p = PathBuf::from(t);
            if p.exists() {
                return Some(p);
            }
        }
    }
    let dir = model_path.parent()?;
    let mut search_dirs = vec![dir.to_path_buf()];
    if let Some(parent) = dir.parent() {
        search_dirs.push(parent.to_path_buf());
        search_dirs.push(parent.join("MTP"));
    }
    search_dirs.push(dir.join("MTP"));
    let mut cands: Vec<PathBuf> = Vec::new();
    for sd in search_dirs {
        let Ok(rd) = std::fs::read_dir(&sd) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if let Some(name) = p.file_name().and_then(|s| s.to_str()) {
                let lower = name.to_ascii_lowercase();
                if lower.starts_with("mtp-") && lower.ends_with(".gguf") {
                    cands.push(p);
                }
            }
        }
    }
    cands.sort_by_key(|p| {
        let n = p.file_name().and_then(|s| s.to_str()).unwrap_or("").to_ascii_lowercase();
        let shared_pen = usize::from(n.contains("shared"));
        let q_rank = if n.contains("q8_0") { 0 } else if n.contains("q4_k_m") { 1 } else { 2 };
        (shared_pen, q_rank, n.len())
    });
    cands.into_iter().next()
}

/// Pipeline-parallel stage descriptor for `Qwen4Cuda` (`pp_stages == 1` is the standard single-stage path).
#[derive(Clone)]
pub struct PpStageSpec {
    pub stage_idx: usize,
    pub pp_stages: usize,
    pub layer_start: usize,
    pub layer_end: usize,
    pub pp_in: Option<PpLinkEnd>,
    pub pp_out: Option<PpLinkEnd>,
    pub pp_ple: Option<PpPleEndpoint>,
    pub global_rank: usize,
    pub world_size: usize,
}

impl PpStageSpec {
    pub fn single(n_layer: usize) -> Self {
        Self {
            stage_idx: 0,
            pp_stages: 1,
            layer_start: 0,
            layer_end: n_layer,
            pp_in: None,
            pp_out: None,
            pp_ple: None,
            global_rank: 0,
            world_size: 1,
        }
    }

    #[inline]
    pub fn is_first(&self) -> bool {
        self.stage_idx == 0
    }

    #[inline]
    pub fn is_last(&self) -> bool {
        self.stage_idx + 1 == self.pp_stages
    }
}

/// Bundle returned by `Qwen4Cuda::open_pp_tp` holding all `PP × TP` stage ranks and owning all communicators.
pub struct Qwen4PpBundle {
    pub stages: Vec<Vec<Qwen4Cuda>>,
    pub tp_comms: Vec<Arc<Tp2Comm>>,
    pub pp_links: Vec<PpLink>,
    pub pp_ple_comm: Option<PpPleComm>,
    pub pp_stages: usize,
    pub tp_size: usize,
    pub layer_ranges: Vec<(usize, usize)>,
}

/// Dynamic QSA decode Split-K factor (`32` on 128+ SM GPUs like 170-SM RTX 5090 for 4x KV MLP, `8` on 36–84 SM GPUs).
pub fn default_qsa_split_k(sm_count: u32) -> usize {
    if sm_count >= 128 { 32 } else { QSA_SPLIT_K }
}

pub(crate) fn plan_gguf_kv_tier(
    mode: HostKvMode,
    is_integrated: bool,
    kv_bytes_needed: usize,
    avail_vram_for_kv: usize,
    per_rank_host_kv_budget: usize,
) -> Result<bool> {
    const GIB: f64 = (1u64 << 30) as f64;
    match mode {
        HostKvMode::ForceOff => Ok(false),
        HostKvMode::ForceOn => {
            ensure!(
                kv_bytes_needed <= per_rank_host_kv_budget,
                "Qwen4 host KV cache needs {:.2} GiB/rank, exceeding host KV budget {:.2} GiB/rank; lower --ctx or raise LUNATIC_HOST_KV_MB",
                kv_bytes_needed as f64 / GIB,
                per_rank_host_kv_budget as f64 / GIB,
            );
            Ok(true)
        }
        HostKvMode::Auto => {
            if is_integrated || kv_bytes_needed <= avail_vram_for_kv {
                Ok(false)
            } else if kv_bytes_needed <= per_rank_host_kv_budget {
                Ok(true)
            } else {
                bail!(
                    "Qwen4 KV cache needs {:.2} GiB/rank (avail VRAM {:.2} GiB, host KV budget {:.2} GiB); lower --ctx or raise LUNATIC_HOST_KV_MB",
                    kv_bytes_needed as f64 / GIB,
                    avail_vram_for_kv as f64 / GIB,
                    per_rank_host_kv_budget as f64 / GIB,
                );
            }
        }
    }
}

pub(crate) fn effective_prefix_host_budget_after_host_kv(
    per_rank_prefix_budget: usize,
    per_rank_host_kv_budget: usize,
    use_host_kv: bool,
    geom_host_kv_bytes: usize,
) -> usize {
    if use_host_kv {
        per_rank_prefix_budget.min(per_rank_host_kv_budget.saturating_sub(geom_host_kv_bytes))
    } else {
        per_rank_prefix_budget
    }
}

pub(crate) fn choose_gguf_prefill_stage_tok_cap(
    use_host_kv: bool,
    ctx_aligned: usize,
    kv_tok_bytes: usize,
    free_vram_after_all: usize,
) -> usize {
    if !use_host_kv || kv_tok_bytes == 0 {
        return 0;
    }
    const RESERVE: usize = 256usize << 20;
    const MAX_STAGE_BYTES: usize = 600usize << 20;
    let avail = free_vram_after_all.saturating_sub(RESERVE).min(MAX_STAGE_BYTES);
    let fit = (avail / kv_tok_bytes) & !31;
    let cap = ctx_aligned.min(fit);
    if cap >= 256 { cap } else { 0 }
}

/// Enable Q8_0 KV cache earlier (`ctx > 2048`) on `< 20 GiB` cards (e.g. RTX 5060 Ti 16GB),
/// keep FP16 KV up to `128K` on `>= 80 GiB` cards (e.g. 96 GiB RTX PRO 6000),
/// and keep `ctx > 8192` on 20–80 GiB cards.
pub fn default_qwen4_kv_q8(total_vram_bytes: usize, ctx_len: usize) -> bool {
    const GIB: usize = 1usize << 30;
    if total_vram_bytes >= 80 * GIB {
        ctx_len > 131_072
    } else {
        (total_vram_bytes > 0 && total_vram_bytes < 20 * GIB && ctx_len > 2_048) || ctx_len > 8_192
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PleModePref {
    Auto,
    CpuPread,
    GpuVram,
}

impl PleModePref {
    pub fn from_env() -> Self {
        match std::env::var("LUNATIC_PLE_MODE").ok().as_deref() {
            Some("gpu") | Some("vram") | Some("1") => Self::GpuVram,
            Some("cpu") | Some("pread") | Some("0") => Self::CpuPread,
            _ => Self::Auto,
        }
    }
}

/// Cluster-uniform `TP=2` parameters computed on Rank 0 and transmitted in [`crate::cluster::ClusterHandshake`].
#[derive(Clone, Debug)]
pub struct Q4ClusterPlan {
    pub eff_chunk: usize,
    pub slot_stride_elems: usize,
    pub syncs_per_step: i32,
    pub ple_file: Option<PathBuf>,
    pub resolved_ple_pref: PleModePref,
    pub kv_q8: bool,
    pub cluster_total_vram: usize,
    pub per_rank_host_budget: usize,
}

#[derive(Debug, Clone)]
pub struct Qwen4CudaConfig {
    pub n_embd: u32,
    pub block_count: u32,
    pub nextn_layers: u32,
    pub n_ff_exp: u32,
    pub n_ff_shexp: u32,
    pub n_expert: u32,
    pub n_expert_used: u32,
    pub expert_weights_scale: f32,
    pub head_count: u32,
    pub head_count_kv: u32,
    pub head_dim: u32,
    pub rms_eps: f32,
    pub rope_dims: u32,
    pub rope_base: f32,
    pub d_inner: u32,
    pub d_state: u32,
    pub conv_kernel: u32,
    pub n_group: u32,
    pub dt_rank: u32,
    pub hc_mult: u32,
    pub hc_low_rank: u32,
    pub idx_n_head: u32,
    pub idx_head_dim: u32,
    pub idx_top_k: u32,
    pub idx_kpool: u32,
    pub is_recr: Vec<bool>,
    pub compress_ratios: Vec<u32>,
    pub ple_layer: Option<u32>,
    pub ple_ngram_size: u32,
    pub ple_heads_per_ngram: u32,
    pub ple_n_heads: u32,
    pub ple_head_dim: u32,
    pub ple_conv_kernel: u32,
    pub ple_eos_token_id: u32,
    pub ple_image_token_id: u32,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u32>,
    pub ple_head_vocab_sizes: Vec<u32>,
    pub vocab_size: u32,
    pub ctx_len: u32,
}

impl Qwen4CudaConfig {
    pub fn from_gguf(g: &Gguf) -> Result<Self> {
        let arch = g
            .meta
            .get_str("general.architecture")
            .context("missing general.architecture")?;
        if arch != "qwen4exp" {
            bail!("unsupported architecture {arch:?}: expected qwen4exp");
        }
        let m = &g.meta;
        let req = |k: &str| -> Result<u32> {
            m.get_u32(&format!("qwen4exp.{k}"))
                .with_context(|| format!("missing qwen4exp.{k}"))
        };

        let block_count = req("block_count")?;
        let nextn_layers = m.get_u32("qwen4exp.nextn_predict_layers").unwrap_or(0);
        ensure!(block_count >= nextn_layers, "block_count {block_count} < nextn_layers {nextn_layers}");
        let n_layer = block_count - nextn_layers;

        let n_embd = req("embedding_length")?;
        let head_dim = req("attention.key_length")?;
        let value_len = req("attention.value_length")?;
        ensure!(head_dim == value_len, "key_length {head_dim} != value_length {value_len}");
        let d_inner = req("ssm.inner_size")?;
        let d_state = req("ssm.state_size")?;
        let dt_rank = req("ssm.time_step_rank")?;
        ensure!(d_inner == dt_rank * d_state, "ssm.inner_size {d_inner} != dt_rank {dt_rank} * d_state {d_state}");

        let is_recr = if let Some(arr) = m.get_bool_array("qwen4exp.attention.recurrent_layers") {
            let mut v = arr;
            v.resize(block_count as usize, false);
            v
        } else {
            let interval = m.get_u32("qwen4exp.full_attention_interval").unwrap_or(4).max(1);
            (0..block_count).map(|i| i < n_layer && (i + 1) % interval != 0).collect()
        };

        let compress_ratios = m
            .get_u32_array("qwen4exp.attention.compress_ratios")
            .unwrap_or_else(|| vec![0; block_count as usize]);
        let idx_kpool = compress_ratios.iter().copied().find(|&r| r > 0).unwrap_or(4);

        let ple_layers = m.get_u32_array("qwen4exp.ple.layers").unwrap_or_default();
        let ple_layer = ple_layers.first().copied();
        let (
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
        ) = if ple_layer.is_some() {
            let ngram = req("ple.ngram_size")?;
            let hpn = req("ple.heads_per_ngram")?;
            let n_heads = (ngram - 1) * hpn;
            let hdim = req("embedding_length_per_layer_input")?;
            let ck = req("ple.conv_kernel")?;
            let eos = req("ple.eos_token_id")?;
            let img_tok = m.get_u32("qwen4exp.ple.image_token_id").filter(|&v| v != 0).unwrap_or(eos);
            let mults = m.get_u64_array("qwen4exp.ple.layer_multipliers").context("missing ple.layer_multipliers")?;
            let offs: Vec<u32> = m
                .get_u64_array("qwen4exp.ple.head_offsets")
                .context("missing ple.head_offsets")?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            let vocabs: Vec<u32> = m
                .get_u64_array("qwen4exp.ple.head_vocab_sizes")
                .context("missing ple.head_vocab_sizes")?
                .into_iter()
                .map(|x| x as u32)
                .collect();
            (ngram, hpn, n_heads, hdim, ck, eos, img_tok, mults, offs, vocabs)
        } else {
            (0, 0, 0, 0, 0, 0, 0, Vec::new(), Vec::new(), Vec::new())
        };

        let vocab_size = g
            .tensors
            .iter()
            .find(|t| t.name == "output.weight" || t.name == "token_embd.weight")
            .and_then(|t| t.dims.get(1).copied())
            .map(|v| v as u32)
            .context("cannot determine vocab_size")?;

        Ok(Self {
            n_embd,
            block_count,
            nextn_layers,
            n_ff_exp: m.get_u32("qwen4exp.expert_feed_forward_length").unwrap_or(512),
            n_ff_shexp: m.get_u32("qwen4exp.expert_shared_feed_forward_length").unwrap_or(512),
            n_expert: m.get_u32("qwen4exp.expert_count").unwrap_or(256),
            n_expert_used: m.get_u32("qwen4exp.expert_used_count").unwrap_or(8),
            expert_weights_scale: m.get_f32("qwen4exp.expert_weights_scale").unwrap_or(1.0),
            head_count: req("attention.head_count")?,
            head_count_kv: req("attention.head_count_kv")?,
            head_dim,
            rms_eps: m.get_f32("qwen4exp.attention.layer_norm_rms_epsilon").unwrap_or(1e-6),
            rope_dims: req("rope.dimension_count")?,
            rope_base: m.get_f32("qwen4exp.rope.freq_base").unwrap_or(10_000_000.0),
            d_inner,
            d_state,
            conv_kernel: req("ssm.conv_kernel")?,
            n_group: req("ssm.group_count")?,
            dt_rank,
            hc_mult: req("hyper_connection.count")?,
            hc_low_rank: req("hyper_connection.low_rank")?,
            idx_n_head: req("attention.indexer.head_count")?,
            idx_head_dim: req("attention.indexer.key_length")?,
            idx_top_k: req("attention.indexer.top_k")?,
            idx_kpool,
            is_recr,
            compress_ratios,
            ple_layer,
            ple_ngram_size,
            ple_heads_per_ngram,
            ple_n_heads,
            ple_head_dim,
            ple_conv_kernel,
            ple_eos_token_id,
            ple_image_token_id,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            vocab_size,
            ctx_len: m.get_u32("qwen4exp.context_length").unwrap_or(1_048_576),
        })
    }

    pub fn n_layer(&self) -> u32 {
        self.block_count - self.nextn_layers
    }

    pub fn hc_dim(&self) -> u32 {
        self.hc_mult * self.n_embd
    }

    pub fn key_dim(&self) -> u32 {
        self.d_state * self.n_group
    }

    pub fn value_dim(&self) -> u32 {
        self.d_inner
    }

    pub fn conv_dim(&self) -> u32 {
        2 * self.key_dim() + self.value_dim()
    }

    pub fn n_gdn_layers(&self) -> u32 {
        self.is_recr[..self.n_layer() as usize].iter().filter(|&&r| r).count() as u32
    }

    pub fn n_qsa_layers(&self) -> u32 {
        self.n_layer() - self.n_gdn_layers()
    }

    pub fn ple_emb_dim(&self) -> u32 {
        self.ple_n_heads * self.ple_head_dim
    }

    pub fn ple_conv_hist(&self) -> u32 {
        (self.ple_conv_kernel.saturating_sub(1)) * self.ple_ngram_size
    }

    /// Compute the `ple_n_heads` row indices into `out[..ple_n_heads]` with zero heap allocations.
    pub fn ple_row_indices_into(&self, cur_tok: u32, prev_tokens: &[u32], out: &mut [u32]) {
        let n_gram = self.ple_ngram_size as usize;
        let per_gram = self.ple_heads_per_ngram as usize;
        let n_heads = self.ple_n_heads as usize;
        debug_assert!(out.len() >= n_heads);
        let eos = self.ple_eos_token_id;
        let mut ctx_stack = [0u64; 16];
        let mut ctx_heap = Vec::new();
        let ctx: &mut [u64] = if n_gram <= ctx_stack.len() {
            &mut ctx_stack[..n_gram]
        } else {
            ctx_heap.resize(n_gram, 0);
            &mut ctx_heap[..]
        };
        ctx[0] = cur_tok as u64;
        let mut cut = false;
        for s in 1..n_gram {
            let t = if cut || prev_tokens.len() < s {
                None
            } else {
                Some(prev_tokens[prev_tokens.len() - s])
            };
            match t {
                Some(tok) if tok != eos => ctx[s] = tok as u64,
                _ => {
                    cut = true;
                    ctx[s] = eos as u64;
                }
            }
        }
        for n in 2..=n_gram {
            let mut mixed = ctx[0].wrapping_mul(self.ple_layer_multipliers[0]);
            for j in 1..n {
                mixed ^= ctx[j].wrapping_mul(self.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                out[h_i] = (mixed % self.ple_head_vocab_sizes[h_i] as u64) as u32 + self.ple_head_offsets[h_i];
            }
        }
    }

    /// Compute the `ple_n_heads` row indices in `per_layer_token_embd.weight`.
    pub fn ple_row_indices(&self, cur_tok: u32, prev_tokens: &[u32]) -> Vec<u32> {
        let mut out = vec![0u32; self.ple_n_heads as usize];
        self.ple_row_indices_into(cur_tok, prev_tokens, &mut out);
        out
    }

    /// Per-rank trunk dimensions under `tp_size ∈ {1, 2, 4}` (preserving exact GDN `h % nk` pairing and GQA ratio;
    /// at `TP=4` with `head_count_kv == 2`, KV heads replicate 2-way `[0, 0, 1, 1]` so each rank keeps `1` local KV head).
    pub fn sharded(&self, tp_size: usize) -> Result<Self> {
        if tp_size <= 1 {
            return Ok(self.clone());
        }
        ensure!(
            matches!(tp_size, 2 | 4),
            "unsupported Qwen4 tp_size {tp_size} (expected 1, 2, or 4)"
        );
        let tp = tp_size as u32;
        let kv_ok = self.head_count_kv % tp == 0 || (tp == 4 && self.head_count_kv == 2);
        ensure!(
            self.head_count % tp == 0
                && kv_ok
                && self.n_group % tp == 0
                && self.dt_rank % tp == 0
                && self.dt_rank % self.n_group == 0
                && self.n_ff_exp % tp == 0
                && self.n_ff_shexp % tp == 0,
            "Qwen4 dimensions (nh={}, nkv={}, ng={}, dtr={}, ff={}, shff={}) not divisible for TP={tp_size}",
            self.head_count,
            self.head_count_kv,
            self.n_group,
            self.dt_rank,
            self.n_ff_exp,
            self.n_ff_shexp
        );
        let mut s = self.clone();
        s.head_count /= tp;
        s.head_count_kv = if self.head_count_kv >= tp { self.head_count_kv / tp } else { 1 };
        s.n_group /= tp;
        s.dt_rank /= tp;
        s.d_inner /= tp;
        s.n_ff_exp /= tp;
        s.n_ff_shexp /= tp;
        Ok(s)
    }
}

pub fn default_ple_path(shard1: &Path) -> Option<PathBuf> {
    for sib in gguf::sibling_split_shards(shard1) {
        if let Ok((_, tensors, _)) = Gguf::open_header_only(&sib) {
            if tensors.iter().any(|t| t.name == "per_layer_token_embd.weight") {
                return Some(sib);
            }
        }
    }
    let name = shard1.file_name()?.to_str()?;
    if name.contains("-00001-of-") {
        let cand = shard1.with_file_name(name.replace("-00001-of-", "-00002-of-"));
        if cand.exists() {
            return Some(cand);
        }
    }
    None
}

// ======================= Dual-Mode PLE Store (HostPread & VramSharded) =======================

struct PreadPool {
    txs: Vec<std::sync::mpsc::Sender<Vec<(u64, usize)>>>,
    done: Arc<(Mutex<usize>, Condvar)>,
    bg_rows: Vec<(u64, usize)>,
    bg_buf: Vec<u8>,
    bg_in_flight: bool,
}

impl PreadPool {
    fn new(file: Arc<File>, data_offset: u64, row_bytes: usize, n_workers: usize) -> Self {
        let done = Arc::new((Mutex::new(0usize), Condvar::new()));
        let mut txs = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let (tx, rx) = std::sync::mpsc::channel::<Vec<(u64, usize)>>();
            txs.push(tx);
            let f_c = Arc::clone(&file);
            let done_c = Arc::clone(&done);
            std::thread::spawn(move || {
                while let Ok(items) = rx.recv() {
                    for (r, addr) in items {
                        let slice = unsafe { std::slice::from_raw_parts_mut(addr as *mut u8, row_bytes) };
                        let _ = f_c.read_exact_at(slice, data_offset + r * row_bytes as u64);
                    }
                    let (lock, cv) = &*done_c;
                    let mut rem = lock.lock().unwrap();
                    *rem -= 1;
                    if *rem == 0 {
                        cv.notify_all();
                    }
                }
            });
        }
        Self { txs, done, bg_rows: Vec::new(), bg_buf: Vec::new(), bg_in_flight: false }
    }

    fn dispatch(&self, rows: &[(u64, usize)], buf: &mut [u8], row_bytes: usize) {
        if rows.is_empty() {
            return;
        }
        let nw = rows.len().min(self.txs.len());
        let chunk = rows.len().div_ceil(nw);
        let base_addr = buf.as_mut_ptr() as usize;
        let mut jobs = Vec::with_capacity(nw);
        let mut start = 0usize;
        while start < rows.len() {
            let cnt = chunk.min(rows.len() - start);
            let mut batch = Vec::with_capacity(cnt);
            for k in start..start + cnt {
                batch.push((rows[k].0, base_addr + k * row_bytes));
            }
            jobs.push(batch);
            start += cnt;
        }
        let (lock, _) = &*self.done;
        *lock.lock().unwrap() = jobs.len();
        for (i, j) in jobs.into_iter().enumerate() {
            let _ = self.txs[i].send(j);
        }
    }

    fn wait(&self) {
        let (lock, cv) = &*self.done;
        let mut rem = lock.lock().unwrap();
        while *rem > 0 {
            rem = cv.wait(rem).unwrap();
        }
    }
}

pub struct PlePreadTable {
    file: Arc<File>,
    data_offset: u64,
    row_bytes: usize,
    row_elems: usize,
    n_rows: u64,
    canon: Canonical,
    scale: f32,
    cache_mask: usize,
    tags: Vec<u64>,
    vals_bf16: Vec<u16>,
    pool: PreadPool,
    sync_tmp: Vec<u8>,
    misses_tmp: Vec<(u64, usize)>,
    frow_tmp: Vec<f32>,
    scratch_tmp: Vec<u8>,
    last_rows: Vec<u32>,
    last_bf16: Vec<u16>,
    pub hits: u64,
    pub misses: u64,
}

impl PlePreadTable {
    pub fn open(path: &Path, cache_mib: usize) -> Result<Self> {
        let (_meta, tensors, data_start) = Gguf::open_header_only(path)?;
        let t = tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .ok_or_else(|| anyhow!("no per_layer_token_embd.weight in {}", path.display()))?;
        let ty = t.ty.ok_or_else(|| anyhow!("unsupported PLE type id {}", t.ty_raw))?;
        let canon = Canonical::from_ggml(ty)
            .ok_or_else(|| anyhow!("unsupported PLE canonical type {}", ty.name()))?;
        let row_elems = *t.dims.first().context("empty PLE dims")? as usize;
        let n_rows = *t.dims.get(1).context("missing PLE row count")?;
        let row_bytes = ty.nbytes(&[row_elems as u64]) as usize;

        let file = Arc::new(File::open(path)?);
        {
            use std::os::unix::io::AsRawFd;
            crate::host::fadvise::random(file.as_raw_fd());
        }
        let mut scale = 1.0f32;
        if let Some(st) = tensors.iter().find(|t| t.name == "per_layer_token_embd.scale") {
            let mut sb = [0u8; 4];
            file.read_exact_at(&mut sb, data_start + st.offset)?;
            scale = f32::from_le_bytes(sb);
        }

        let budget = cache_mib.max(1) * (1024 * 1024);
        let slot_cost = row_elems * 2 + 8;
        let raw_slots = (budget / slot_cost).max(1024);
        let n_slots = (raw_slots.next_power_of_two() >> 1).max(1024);

        let data_offset = data_start + t.offset;
        let pool = PreadPool::new(Arc::clone(&file), data_offset, row_bytes, 16);

        Ok(Self {
            file,
            data_offset,
            row_bytes,
            row_elems,
            n_rows,
            canon,
            scale,
            cache_mask: n_slots - 1,
            tags: vec![u64::MAX; n_slots],
            vals_bf16: vec![0u16; n_slots * row_elems],
            pool,
            sync_tmp: Vec::new(),
            misses_tmp: Vec::with_capacity(64),
            frow_tmp: vec![0.0f32; row_elems],
            scratch_tmp: vec![0u8; row_bytes],
            last_rows: Vec::with_capacity(64),
            last_bf16: Vec::with_capacity(64 * row_elems),
            hits: 0,
            misses: 0,
        })
    }

    #[inline]
    fn decode_raw_to_bf16(canon: Canonical, scale: f32, raw: &[u8], frow_tmp: &mut [f32], dst: &mut [u16]) {
        if canon == Canonical::Q8 && raw.len() == (dst.len() / 32) * 34 && (dst.len() & 31) == 0 {
            for (b, blk) in raw.chunks_exact(34).enumerate() {
                let d = f16::from_le_bytes([blk[0], blk[1]]).to_f32() * scale;
                let out_b = &mut dst[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    let q = blk[2 + j] as i8 as f32;
                    out_b[j] = bf16::from_f32(q * d).to_bits();
                }
            }
            return;
        }
        dequant_row(canon, raw, frow_tmp);
        if scale != 1.0 {
            for (o, &v) in dst.iter_mut().zip(frow_tmp.iter()) {
                *o = bf16::from_f32(v * scale).to_bits();
            }
        } else {
            for (o, &v) in dst.iter_mut().zip(frow_tmp.iter()) {
                *o = bf16::from_f32(v).to_bits();
            }
        }
    }

    pub fn finish_prefetch(&mut self) {
        if !self.pool.bg_in_flight {
            return;
        }
        self.pool.wait();
        let rb = self.row_bytes;
        let re = self.row_elems;
        let canon = self.canon;
        let scale = self.scale;
        for (k, &(r, slot)) in self.pool.bg_rows.iter().enumerate() {
            let raw = &self.pool.bg_buf[k * rb..(k + 1) * rb];
            let dst = &mut self.vals_bf16[slot * re..(slot + 1) * re];
            Self::decode_raw_to_bf16(canon, scale, raw, &mut self.frow_tmp, dst);
            self.tags[slot] = r;
        }
        self.pool.bg_rows.clear();
        self.pool.bg_in_flight = false;
    }

    pub fn start_prefetch(&mut self, rows: &[u32]) {
        self.finish_prefetch();
        self.pool.bg_rows.clear();
        for &r_u32 in rows {
            let r = r_u32 as u64;
            if r >= self.n_rows {
                continue;
            }
            let slot = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & self.cache_mask;
            if self.tags[slot] != r && !self.pool.bg_rows.iter().any(|&(mr, _)| mr == r) {
                self.pool.bg_rows.push((r, slot));
            }
        }
        if self.pool.bg_rows.is_empty() {
            return;
        }
        self.misses += self.pool.bg_rows.len() as u64;
        let need = self.pool.bg_rows.len() * self.row_bytes;
        if self.pool.bg_buf.len() < need {
            self.pool.bg_buf.resize(need, 0);
        }
        let rows_copy = std::mem::take(&mut self.pool.bg_rows);
        let mut buf_copy = std::mem::take(&mut self.pool.bg_buf);
        self.pool.dispatch(&rows_copy, &mut buf_copy, self.row_bytes);
        self.pool.bg_rows = rows_copy;
        self.pool.bg_buf = buf_copy;
        self.pool.bg_in_flight = true;
    }

    pub fn gather_into_bf16(&mut self, rows: &[u32], out_bf16: &mut [u16]) -> Result<()> {
        debug_assert_eq!(out_bf16.len(), rows.len() * self.row_elems);
        // TP>=2 peer memo: Rank 1 requests the exact same `rows` slice microseconds after Rank 0!
        if !rows.is_empty() && rows.len() <= 128 && rows == self.last_rows.as_slice() && self.last_bf16.len() == out_bf16.len() {
            out_bf16.copy_from_slice(&self.last_bf16);
            self.hits += rows.len() as u64;
            return Ok(());
        }
        self.finish_prefetch();
        let rb = self.row_bytes;
        let re = self.row_elems;
        let canon = self.canon;
        let scale = self.scale;

        self.misses_tmp.clear();
        for &r_u32 in rows {
            let r = r_u32 as u64;
            ensure!(r < self.n_rows, "PLE row {r} out of range (n_rows={})", self.n_rows);
            let slot = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & self.cache_mask;
            if self.tags[slot] == r {
                self.hits += 1;
            } else {
                self.misses += 1;
                if !self.misses_tmp.iter().any(|&(mr, _)| mr == r) {
                    self.misses_tmp.push((r, slot));
                }
            }
        }
        if !self.misses_tmp.is_empty() {
            let need = self.misses_tmp.len() * rb;
            if self.sync_tmp.len() < need {
                self.sync_tmp.resize(need, 0);
            }
            if self.misses_tmp.len() == 1 {
                let (r, _) = self.misses_tmp[0];
                self.file.read_exact_at(&mut self.sync_tmp[..rb], self.data_offset + r * rb as u64)?;
            } else {
                self.pool.dispatch(&self.misses_tmp, &mut self.sync_tmp[..need], rb);
                self.pool.wait();
            }
            for (k, &(r, slot)) in self.misses_tmp.iter().enumerate() {
                let raw = &self.sync_tmp[k * rb..(k + 1) * rb];
                let dst = &mut self.vals_bf16[slot * re..(slot + 1) * re];
                Self::decode_raw_to_bf16(canon, scale, raw, &mut self.frow_tmp, dst);
                self.tags[slot] = r;
            }
        }

        for (i, &r_u32) in rows.iter().enumerate() {
            let r = r_u32 as u64;
            let slot = (r.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 32) as usize & self.cache_mask;
            let dst = &mut out_bf16[i * re..(i + 1) * re];
            if self.tags[slot] == r {
                dst.copy_from_slice(&self.vals_bf16[slot * re..(slot + 1) * re]);
            } else {
                self.file.read_exact_at(&mut self.scratch_tmp[..rb], self.data_offset + r * rb as u64)?;
                Self::decode_raw_to_bf16(canon, scale, &self.scratch_tmp[..rb], &mut self.frow_tmp, dst);
            }
        }
        if rows.len() <= 128 {
            self.last_rows.clear();
            self.last_rows.extend_from_slice(rows);
            self.last_bf16.clear();
            self.last_bf16.extend_from_slice(out_bf16);
        }
        Ok(())
    }
}

/// Zero-copy `mmap`-backed PLE Engram table: eliminates `pread` syscalls, mutex locks, threadpool wakeups,
/// and per-token heap allocations during decode, and parallelizes prefill dequantization across CPU cores.
pub struct PleMmapTable {
    _file: File,
    mmap: memmap2::Mmap,
    data_offset: usize,
    row_bytes: usize,
    row_elems: usize,
    n_rows: u64,
    canon: Canonical,
    scale: f32,
    // Direct-mapped pre-dequantized BF16 hot-row cache (eliminates repeated minor page faults,
    // TLB misses across the multi-GiB mmap, and redundant IQ4_NL dequant on decode & prompt n-grams).
    cache: Mutex<PleBf16Cache>,
}

struct PleBf16Cache {
    mask: usize,
    tags: Vec<u64>,
    vals: Vec<u16>,
}

impl PleBf16Cache {
    fn new(row_elems: usize, max_mb: usize) -> Self {
        let row_bytes = (row_elems * 2).max(2);
        let cap = ((max_mb << 20) / row_bytes).max(1024).next_power_of_two() >> 1;
        let cap = cap.max(1024);
        Self {
            mask: cap - 1,
            tags: vec![u64::MAX; cap],
            vals: vec![0u16; cap * row_elems],
        }
    }
}

impl PleMmapTable {
    pub fn open(path: &Path) -> Result<Self> {
        let (_meta, tensors, data_start) = Gguf::open_header_only(path)?;
        let t = tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .ok_or_else(|| anyhow!("no per_layer_token_embd.weight in {}", path.display()))?;
        let ty = t.ty.ok_or_else(|| anyhow!("unsupported PLE type id {}", t.ty_raw))?;
        let canon = Canonical::from_ggml(ty)
            .ok_or_else(|| anyhow!("unsupported PLE canonical type {}", ty.name()))?;
        let row_elems = *t.dims.first().context("empty PLE dims")? as usize;
        let n_rows = *t.dims.get(1).context("missing PLE row count")?;
        let row_bytes = ty.nbytes(&[row_elems as u64]) as usize;

        let file = File::open(path)?;
        let mut scale = 1.0f32;
        if let Some(st) = tensors.iter().find(|t| t.name == "per_layer_token_embd.scale") {
            let mut sb = [0u8; 4];
            file.read_exact_at(&mut sb, data_start + st.offset)?;
            scale = f32::from_le_bytes(sb);
        }
        let data_offset = usize::try_from(data_start + t.offset).context("PLE data_offset overflow")?;
        let need_end = data_offset
            .checked_add((n_rows as usize).checked_mul(row_bytes).context("PLE table size overflow")?)
            .context("PLE end offset overflow")?;
        let mmap = unsafe { memmap2::MmapOptions::new().map(&file)? };
        ensure!(mmap.len() >= need_end, "PLE file truncated ({} < {need_end})", mmap.len());
        // Disable 128 KiB sequential read-ahead thrashing on random n-gram PLE page faults!
        unsafe {
            libc::madvise(mmap.as_ptr() as *mut libc::c_void, mmap.len(), libc::MADV_RANDOM);
        }
        // If host RAM comfortably fits the entire PLE table (`MemAvailable >= 2 * table_len`), warm
        // the OS page cache asynchronously in the background so cold request #1 runs at full RAM speed!
        let ple_bytes = (n_rows as usize).saturating_mul(row_bytes);
        if ple_bytes >= (64 << 20) && !env_flag("LUNATIC_NO_PLE_WARM") {
            let mem_avail = crate::host::integrated_host_memory()
                .or_else(crate::runtime::available_host_memory)
                .unwrap_or(0);
            if mem_avail >= ple_bytes.saturating_mul(2) {
                let warm_path = path.to_path_buf();
                let warm_off = data_offset as u64;
                let warm_len = ple_bytes;
                std::thread::spawn(move || {
                    if let Ok(f) = File::open(&warm_path) {
                        use std::os::unix::io::AsRawFd;
                        let fd = f.as_raw_fd();
                        let step: usize = 64 << 20;
                        let mut done = 0usize;
                        while done < warm_len {
                            let take = (warm_len - done).min(step);
                            crate::host::fadvise::will_need(fd, warm_off + done as u64, take as u64);
                            done += take;
                        }
                    }
                });
            }
        }
        // Cap BF16 hot cache at 128 MiB for tiny test tables or 512 MiB for real 20.5B tables.
        let cache_mb = if ple_bytes >= (64 << 20) { 512 } else { 4 };
        Ok(Self {
            _file: file,
            mmap,
            data_offset,
            row_bytes,
            row_elems,
            n_rows,
            canon,
            scale,
            cache: Mutex::new(PleBf16Cache::new(row_elems, cache_mb)),
        })
    }

    #[inline]
    fn dequant_one(&self, r: u64, dst: &mut [u16], frow: &mut [f32]) {
        let off = self.data_offset + (r as usize) * self.row_bytes;
        dequant_row(self.canon, &self.mmap[off..off + self.row_bytes], frow);
        if self.scale != 1.0 {
            for (o, &v) in dst.iter_mut().zip(frow.iter()) {
                *o = bf16::from_f32(v * self.scale).to_bits();
            }
        } else {
            for (o, &v) in dst.iter_mut().zip(frow.iter()) {
                *o = bf16::from_f32(v).to_bits();
            }
        }
    }

    pub fn gather_into_bf16(&self, rows: &[u32], out_bf16: &mut [u16]) -> Result<()> {
        debug_assert_eq!(out_bf16.len(), rows.len() * self.row_elems);
        for &r_u32 in rows {
            ensure!((r_u32 as u64) < self.n_rows, "PLE row {r_u32} out of range (n_rows={})", self.n_rows);
        }
        let re = self.row_elems;
        if rows.len() <= 32 {
            let mut cache = self.cache.lock().unwrap();
            let mask = cache.mask;
            let mut fstack = [0.0f32; 512];
            let mut fheap = Vec::new();
            let frow: &mut [f32] = if re <= fstack.len() {
                &mut fstack[..re]
            } else {
                fheap.resize(re, 0.0);
                &mut fheap[..]
            };
            for (i, &r_u32) in rows.iter().enumerate() {
                let r = r_u32 as u64;
                let slot = (r as usize) & mask;
                let dst = &mut out_bf16[i * re..(i + 1) * re];
                if cache.tags[slot] == r {
                    dst.copy_from_slice(&cache.vals[slot * re..(slot + 1) * re]);
                } else {
                    self.dequant_one(r, dst, frow);
                    cache.tags[slot] = r;
                    cache.vals[slot * re..(slot + 1) * re].copy_from_slice(dst);
                }
            }
            return Ok(());
        }
        // Prefill (`rows.len() > 32`): serve hits from BF16 cache, dequant misses in parallel via zero-copy mmap!
        let mut misses: Vec<(usize, u64)> = Vec::new();
        {
            let cache = self.cache.lock().unwrap();
            let mask = cache.mask;
            for (i, &r_u32) in rows.iter().enumerate() {
                let r = r_u32 as u64;
                let slot = (r as usize) & mask;
                if cache.tags[slot] == r {
                    out_bf16[i * re..(i + 1) * re].copy_from_slice(&cache.vals[slot * re..(slot + 1) * re]);
                } else {
                    misses.push((i, r));
                }
            }
        }
        if misses.is_empty() {
            return Ok(());
        }
        let n_miss = misses.len();
        let mut miss_bf16 = vec![0u16; n_miss * re];
        let n_thr = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(8)
            .clamp(1, 16)
            .min(n_miss.div_ceil(16));
        let chunk_r = n_miss.div_ceil(n_thr).max(1);
        std::thread::scope(|scope| {
            let mut dst_rest = miss_bf16.as_mut_slice();
            let mut m_off = 0usize;
            while m_off < n_miss {
                let cnt = chunk_r.min(n_miss - m_off);
                let miss_sl = &misses[m_off..m_off + cnt];
                let (dst_sl, next) = dst_rest.split_at_mut(cnt * re);
                dst_rest = next;
                m_off += cnt;
                scope.spawn(move || {
                    let mut fstack = [0.0f32; 512];
                    let mut fheap = Vec::new();
                    let frow: &mut [f32] = if re <= fstack.len() {
                        &mut fstack[..re]
                    } else {
                        fheap.resize(re, 0.0);
                        &mut fheap[..]
                    };
                    for (j, &(_, r)) in miss_sl.iter().enumerate() {
                        self.dequant_one(r, &mut dst_sl[j * re..(j + 1) * re], frow);
                    }
                });
            }
        });
        {
            let mut cache = self.cache.lock().unwrap();
            let mask = cache.mask;
            for (j, &(i, r)) in misses.iter().enumerate() {
                let src = &miss_bf16[j * re..(j + 1) * re];
                out_bf16[i * re..(i + 1) * re].copy_from_slice(src);
                let slot = (r as usize) & mask;
                cache.tags[slot] = r;
                cache.vals[slot * re..(slot + 1) * re].copy_from_slice(src);
            }
        }
        Ok(())
    }
}

pub enum CudaPleStore {
    HostMmap {
        table: Arc<PleMmapTable>,
    },
    HostPread {
        table: Arc<Mutex<PlePreadTable>>,
    },
    VramSharded {
        codes: DeviceBuffer,
        params: Option<DeviceBuffer>,
        fmt: i32,
        scale: f32,
        head_start: usize,
        local_heads: usize,
        row_offset: usize,
        head_dim: usize,
    },
}

impl CudaPleStore {
    pub fn is_vram(&self) -> bool {
        matches!(self, Self::VramSharded { .. })
    }

    pub fn mode_label(&self) -> &'static str {
        match self {
            Self::HostMmap { .. } => "HostMmap",
            Self::HostPread { .. } => "HostPread",
            Self::VramSharded { .. } => "VramSharded",
        }
    }

    /// Open host-side PLE store: defaults to `HostPread` (persistent parallel worker pool + 512 MiB
    /// direct-mapped BF16 hot cache, preventing single-thread page-fault stalls on cold 8-head PLE lookups);
    /// set `LUNATIC_PLE_MMAP=1` to opt into `HostMmap`.
    pub fn open_host(path: &Path) -> Result<Self> {
        if env_flag("LUNATIC_PLE_MMAP") && !env_flag("LUNATIC_PLE_PREAD") {
            if let Ok(t) = PleMmapTable::open(path) {
                return Ok(Self::HostMmap { table: Arc::new(t) });
            }
        }
        Ok(Self::HostPread {
            table: Arc::new(Mutex::new(PlePreadTable::open(path, 512)?)),
        })
    }

    /// Stream-upload rows `[row_start..row_end)` of `per_layer_token_embd.weight` directly into VRAM
    /// in bounded 64 MiB chunks (zero full-file mmap; `POSIX_FADV_DONTNEED` per chunk).
    pub fn upload_vram_shard(
        ctx: &Context,
        path: &Path,
        cfg: &Qwen4CudaConfig,
        tp_rank: usize,
        tp_size: usize,
    ) -> Result<Self> {
        let (_meta, tensors, data_start) = Gguf::open_header_only(path)?;
        let t = tensors
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .ok_or_else(|| anyhow!("no per_layer_token_embd.weight in {}", path.display()))?;
        let ty = t.ty.ok_or_else(|| anyhow!("unsupported PLE type id {}", t.ty_raw))?;
        let canon = Canonical::from_ggml(ty)
            .ok_or_else(|| anyhow!("unsupported PLE canonical type {}", ty.name()))?;
        let row_elems = *t.dims.first().context("empty PLE dims")? as usize;
        let total_rows = *t.dims.get(1).context("missing PLE row count")? as usize;
        ensure!(row_elems == cfg.ple_head_dim as usize, "PLE row_elems {row_elems} != head_dim {}", cfg.ple_head_dim);
        ensure!(cfg.ple_n_heads as usize % tp_size == 0, "ple_n_heads {} not divisible by tp_size {tp_size}", cfg.ple_n_heads);

        let local_heads = (cfg.ple_n_heads as usize) / tp_size;
        let head_start = tp_rank * local_heads;
        let row_start = cfg.ple_head_offsets[head_start] as usize;
        let row_end = if head_start + local_heads < cfg.ple_n_heads as usize {
            cfg.ple_head_offsets[head_start + local_heads] as usize
        } else {
            total_rows
        };
        let n_rows = row_end.saturating_sub(row_start);
        ensure!(n_rows > 0, "empty PLE VRAM shard [{row_start}..{row_end})");

        let file = File::open(path)?;
        let mut scale = 1.0f32;
        if let Some(st) = tensors.iter().find(|t| t.name == "per_layer_token_embd.scale") {
            let mut sb = [0u8; 4];
            file.read_exact_at(&mut sb, data_start + st.offset)?;
            scale = f32::from_le_bytes(sb);
        }

        let be = canon.block_elems() as usize;
        let bb = canon.block_bytes() as usize;
        let (cpb, ppb) = stream_bytes_per_block(canon);
        let bpr = row_elems / be;
        let src_row_bytes = bpr * bb;
        let c_row_bytes = bpr * cpb;
        let p_row_bytes = bpr * ppb;

        let d_codes = DeviceBuffer::alloc(ctx, (n_rows * c_row_bytes).max(16))?;
        let d_params = if p_row_bytes > 0 {
            Some(DeviceBuffer::alloc(ctx, (n_rows * p_row_bytes).max(16))?)
        } else {
            None
        };

        let chunk_rows = ((64 * 1024 * 1024) / src_row_bytes.max(1)).clamp(1, n_rows);
        let mut raw_buf = vec![0u8; chunk_rows * src_row_bytes];
        let mut c_buf = vec![0u8; chunk_rows * c_row_bytes];
        let mut p_buf = vec![0u8; chunk_rows * p_row_bytes];
        let segs = segments(canon);
        let base_off = data_start + t.offset;

        use std::os::unix::io::AsRawFd;
        let fd = file.as_raw_fd();
        let mut done = 0usize;
        while done < n_rows {
            let take = (n_rows - done).min(chunk_rows);
            let file_off = base_off + ((row_start + done) * src_row_bytes) as u64;
            let raw_sl = &mut raw_buf[..take * src_row_bytes];
            file.read_exact_at(raw_sl, file_off)?;
            crate::host::fadvise::dont_need(fd, file_off, raw_sl.len() as u64);
            let c_sl = &mut c_buf[..take * c_row_bytes];
            let p_sl = &mut p_buf[..take * p_row_bytes];
            let (mut co, mut po) = (0usize, 0usize);
            for blk in raw_sl.chunks_exact(bb) {
                for &(st, start, len) in segs {
                    let s = start as usize;
                    let l = len as usize;
                    if st == STREAM_CODES {
                        c_sl[co..co + l].copy_from_slice(&blk[s..s + l]);
                        co += l;
                    } else {
                        p_sl[po..po + l].copy_from_slice(&blk[s..s + l]);
                        po += l;
                    }
                }
            }
            d_codes.write(done * c_row_bytes, c_sl)?;
            if let Some(ref dp) = d_params {
                dp.write(done * p_row_bytes, p_sl)?;
            }
            done += take;
        }

        Ok(Self::VramSharded {
            codes: d_codes,
            params: d_params,
            fmt: canonical_id(canon) as i32,
            scale,
            head_start,
            local_heads,
            row_offset: row_start,
            head_dim: row_elems,
        })
    }
}

// ======================= Weights =======================

fn gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

fn gguf_2d_bf16(g: &Gguf, name: &str) -> Result<Vec<u8>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing GGUF tensor {name}"))?;
    let cols = t.dims[0] as usize;
    let rows = t.dims.get(1).copied().unwrap_or(1) as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped ggml type")?;
    let be = canon.block_elems() as usize;
    let bb = canon.block_bytes() as usize;
    let src_rb = (cols / be) * bb;
    let raw = g.tensor_bytes(name)?;
    let scale = read_nvfp4_scalar_scale(g, name)?.unwrap_or(1.0);
    let mut out = vec![0u8; rows * cols * 2];
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 16);
    let chunk_r = rows.div_ceil(n_thr).max(1);
    std::thread::scope(|scope| {
        let mut rest = out.as_mut_slice();
        for tid in 0..n_thr {
            let r0 = tid * chunk_r;
            if r0 >= rows {
                break;
            }
            let rc = (rows - r0).min(chunk_r);
            let (dst_chunk, next) = rest.split_at_mut(rc * cols * 2);
            rest = next;
            let src_chunk = &raw[r0 * src_rb..(r0 + rc) * src_rb];
            scope.spawn(move || {
                let mut frow = vec![0.0f32; cols];
                for r in 0..rc {
                    dequant_row(canon, &src_chunk[r * src_rb..(r + 1) * src_rb], &mut frow);
                    let dst_r = &mut dst_chunk[r * cols * 2..(r + 1) * cols * 2];
                    for (c, &v) in frow.iter().enumerate() {
                        let b = bf16::from_f32(v * scale).to_bits().to_le_bytes();
                        dst_r[c * 2] = b[0];
                        dst_r[c * 2 + 1] = b[1];
                    }
                }
            });
        }
    });
    Ok(out)
}

/// Quantize rows `[row_start .. row_start + row_count)` of `output.weight` into canonical `Q4_K` for fast lossless MTP proposals.
fn upload_mtp_lm_head_q4k(ctx: &Context, g: &Gguf, row_start: usize, row_count: usize) -> Result<QscLinear> {
    let t = g.tensors.iter().find(|t| t.name == "output.weight").context("missing output.weight")?;
    let k = t.dims[0] as usize;
    let total_rows = t.dims[1] as usize;
    let rows = row_count.min(total_rows.saturating_sub(row_start));
    let canon = Canonical::from_ggml(t.ty.context("unknown output.weight type")?).context("unmapped output.weight type")?;
    if k % 256 != 0 {
        // Toy checkpoints with `k < 256` use BF16 directly
        let raw_bf = gguf_2d_bf16(g, "output.weight")?;
        let off = row_start * k * 2;
        return QscLinear::from_host_streams(ctx, Canonical::Bf16, &raw_bf[off..off + rows * k * 2], &[], rows, k, None);
    }
    let src_rb = (k / canon.block_elems() as usize) * canon.block_bytes() as usize;
    let src_all = g.tensor_bytes("output.weight")?;
    let weight_scale = read_nvfp4_scalar_scale(g, "output.weight")?.unwrap_or(1.0);
    let n_blk = k / 256;
    let c_rb = n_blk * 128;
    let p_rb = n_blk * 16;

    let mut codes = vec![0u8; rows * c_rb];
    let mut params = vec![0u8; rows * p_rb];
    let n_thr = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).clamp(1, 16);
    let chunk_r = rows.div_ceil(n_thr).max(1);
    std::thread::scope(|scope| {
        let mut c_rest = codes.as_mut_slice();
        let mut p_rest = params.as_mut_slice();
        for tid in 0..n_thr {
            let r0 = tid * chunk_r;
            if r0 >= rows {
                break;
            }
            let rc = (rows - r0).min(chunk_r);
            let (c_ch, c_n) = c_rest.split_at_mut(rc * c_rb);
            let (p_ch, p_n) = p_rest.split_at_mut(rc * p_rb);
            c_rest = c_n;
            p_rest = p_n;
            scope.spawn(move || {
                let mut fbuf = vec![0.0f32; k];
                let mut sc_f = [0.0f32; 8];
                let mut mn_f = [0.0f32; 8];
                let mut sc_u = [0u8; 8];
                let mut mn_u = [0u8; 8];
                let mut qbuf = [0u8; 256];
                for rl in 0..rc {
                    let row = row_start + r0 + rl;
                    dequant_row(canon, &src_all[row * src_rb..(row + 1) * src_rb], &mut fbuf);
                    if weight_scale != 1.0 {
                        for v in fbuf.iter_mut() {
                            *v *= weight_scale;
                        }
                    }
                    let cd_row = &mut c_ch[rl * c_rb..(rl + 1) * c_rb];
                    let pr_row = &mut p_ch[rl * p_rb..(rl + 1) * p_rb];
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
                        let d_h = f16::from_f32(max_sc * (1.0 / 63.0));
                        let dm_h = f16::from_f32(max_mn * (1.0 / 63.0));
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
    QscLinear::from_host_streams(ctx, Canonical::Q4K, &codes, &params, rows, k, None)
}

struct DevPleWeights {
    w_key: QscLinear,
    w_val: QscLinear,
    norms_cat: DeviceBuffer, // F32 [3 * hc_dim]
    conv_w: DeviceBuffer,    // F32 [hc_dim * 4]
    sharded_k: bool,
}

/// Sibling projections merged into one contiguous `QscLinear` when canonical formats match,
/// saving kernel launches and doubling CTA occupancy without extra VRAM.
enum QscPair {
    Merged(QscLinear),
    Split(QscLinear, QscLinear),
}

enum DevMixer {
    Gdn {
        gdn_idx: u32,
        w_qkvz: QscLinear,
        w_ba: QscLinear,
        conv_w: DeviceBuffer,
        ssm_dt: DeviceBuffer,
        ssm_a: DeviceBuffer,
        ssm_norm: DeviceBuffer,
        w_out: QscLinear,
    },
    Qsa {
        qsa_idx: u32,
        w_q: QscLinear,
        w_kv: QscPair,
        qk_norms: DeviceBuffer,
        w_idx_q: QscLinear,
        w_idx_k: QscLinear,
        idx_norms: DeviceBuffer,
        w_out: QscLinear,
    },
}

enum DevMoeExperts {
    Resident(QscMoeExperts),
    Streamed {
        layer_idx: usize,
        w13_canonical: Canonical,
        w13_exp_scale: Option<DeviceBuffer>,
        w2_exp_scale: Option<DeviceBuffer>,
    },
}

impl DevMoeExperts {
    fn w13_canonical(&self) -> Canonical {
        match self {
            Self::Resident(e) => e.w13_canonical,
            Self::Streamed { w13_canonical, .. } => *w13_canonical,
        }
    }
}

struct DevBlock {
    ple: Option<DevPleWeights>,
    hc_attn_norm: DeviceBuffer,
    w_hc_attn_down: QscLinear,
    w_hc_attn_up: QscLinear,
    mixer: DevMixer,
    hc_ffn_norm: DeviceBuffer,
    w_hc_ffn_down: QscLinear,
    w_hc_ffn_up: QscLinear,
    w_router: QscLinear,
    experts: DevMoeExperts,
    shexp_gate_w: DeviceBuffer,
    w_sh_gu: QscPair,
    w_sh_down: QscLinear,
}

struct DevMtp {
    enorm_hnorm: DeviceBuffer,
    w_eh_proj: QscLinear,
    block: DevBlock,
    hc_head_norm: DeviceBuffer,
    w_hc_head_down: QscLinear,
    w_hc_head_up: QscLinear,
    w_mtp_output: QscLinear,
    tp_sharded: bool,
    vocab_offset: usize,
    full_vocab: usize,
}

/// Upload a fused `[down; inject]` (or `[a; b]`) matrix from either a pre-fused tensor (`fused_name`)
/// or two split GGUF tensors (`a_name`, `b_name`, as used by `Qwen3.8-Flash-Next`!).
fn upload_fused_or_split_pair(
    ctx: &Context,
    g: &Gguf,
    sc: &Sidecar,
    fused_name: &str,
    a_name: &str,
    b_name: &str,
    dontneed: bool,
) -> Result<QscLinear> {
    if sc.tensor(fused_name).is_some() {
        let fused_sc = read_nvfp4_scalar_scale(g, fused_name)?;
        return QscLinear::upload_full(ctx, sc, fused_name, fused_sc, dontneed);
    }
    let ea = sc.tensor(a_name).with_context(|| format!("missing {fused_name} and split {a_name}"))?;
    let eb = sc.tensor(b_name).with_context(|| format!("missing {fused_name} and split {b_name}"))?;
    let cols = ea.dims[0] as usize;
    ensure!(eb.dims[0] as usize == cols, "split tensor col mismatch: {a_name} ({cols}) vs {b_name} ({})", eb.dims[0]);
    let ra = ea.rows as usize;
    let rb = eb.rows as usize;
    let a_sc = read_nvfp4_scalar_scale(g, a_name)?;
    let b_sc = read_nvfp4_scalar_scale(g, b_name)?;
    if scales_match(a_sc, b_sc) {
        if let Some(merged) = QscLinear::upload_merged_rows(ctx, sc, &[(a_name, 0, ra), (b_name, 0, rb)], cols, a_sc, dontneed)? {
            return Ok(merged);
        }
    }
    let mut bf = gguf_2d_bf16(g, a_name)?;
    bf.extend_from_slice(&gguf_2d_bf16(g, b_name)?);
    if dontneed {
        sc.advise_dontneed(ea);
        sc.advise_dontneed(eb);
    }
    QscLinear::from_host_streams(ctx, Canonical::Bf16, &bf, &[], ra + rb, cols, None)
}

/// Upload sharded row ranges across either a pre-fused tensor (`fused_name`) or two split tensors (`a_name`, `b_name`)
/// where rows `0..a_rows` live in `a_name` and rows `a_rows..a_rows+b_rows` live in `b_name`.
#[allow(clippy::too_many_arguments)]
fn upload_sharded_fused_or_split_pair(
    ctx: &Context,
    g: &Gguf,
    sc: &Sidecar,
    fused_name: &str,
    a_name: &str,
    b_name: &str,
    a_rows: usize,
    ranges: &[(usize, usize)],
    cols: usize,
    dontneed: bool,
) -> Result<QscLinear> {
    if sc.tensor(fused_name).is_some() {
        let fused_sc = read_nvfp4_scalar_scale(g, fused_name)?;
        return QscLinear::upload_row_ranges(ctx, sc, fused_name, ranges, 0, cols, fused_sc, dontneed);
    }
    let mut a_ranges = Vec::new();
    let mut b_ranges = Vec::new();
    for &(r0, nr) in ranges {
        if r0 < a_rows {
            ensure!(r0 + nr <= a_rows, "range ({r0}, {nr}) crosses split boundary {a_rows} for {a_name}/{b_name}");
            a_ranges.push((r0, nr));
        } else {
            b_ranges.push((r0 - a_rows, nr));
        }
    }
    let a_sc = read_nvfp4_scalar_scale(g, a_name)?;
    let b_sc = read_nvfp4_scalar_scale(g, b_name)?;
    if scales_match(a_sc, b_sc) {
        if let Some(merged) = QscLinear::upload_merged_row_ranges(
            ctx,
            sc,
            &[(a_name, a_ranges.as_slice()), (b_name, b_ranges.as_slice())],
            cols,
            a_sc,
            dontneed,
        )? {
            return Ok(merged);
        }
    }
    let bf_a = gguf_2d_bf16(g, a_name)?;
    let bf_b = gguf_2d_bf16(g, b_name)?;
    let total_r: usize = ranges.iter().map(|&(_, nr)| nr).sum();
    let mut out = Vec::with_capacity(total_r * cols * 2);
    for &(r0, nr) in ranges {
        if r0 < a_rows {
            out.extend_from_slice(&bf_a[r0 * cols * 2..(r0 + nr) * cols * 2]);
        } else {
            let br0 = r0 - a_rows;
            out.extend_from_slice(&bf_b[br0 * cols * 2..(br0 + nr) * cols * 2]);
        }
    }
    QscLinear::from_host_streams(ctx, Canonical::Bf16, &out, &[], total_r, cols, None)
}

struct OutputHeadWeights {
    out_hc_norm: DeviceBuffer,
    w_out_hc_down: QscLinear,
    w_out_hc_up: QscLinear,
    w_output: QscLinear,
}

struct Qwen4Weights {
    embed_w: MemBuffer,
    blocks: Vec<DevBlock>,
    head: Option<OutputHeadWeights>,
    vocab_offset: usize,
    local_vocab: usize,
    mtp: Option<DevMtp>,
}

/// Returns `true` when single-GPU (`TP=1`, `PP=1`) `Qwen4Cuda` can run full-vocabulary on-GPU
/// position-seeded `ink2_sample_rows_f32` sampling across `M=1`, `MTP` (`m <= 4`), and `DFlash-2` (`m <= 8`).
#[inline]
pub fn can_gpu_row_sample(tp_is_single: bool, pp_stages: usize, cfg: &CudaSampleCfg) -> bool {
    tp_is_single
        && pp_stages == 1
        && cfg.temp > 0.0
        && !cfg.has_presence_penalty()
        && std::env::var("LUNATIC_GPU_ROW_SAMPLE").ok().as_deref() != Some("0")
}

// Defaults stay on the measured RTX3090 Qwen4 geometry; explicit 0 opts out.
fn tp1_exact_geometry(sm: Sm, tp_is_single: bool, pp_stages: usize, hidden: u32) -> bool {
    sm == Sm::Sm86 && tp_is_single && pp_stages == 1 && hidden == 2048
}

fn tp1_sample_compact_geometry(sm: Sm, tp_is_single: bool, pp_stages: usize, vocab: usize, width: usize) -> bool {
    sm == Sm::Sm86 && tp_is_single && pp_stages == 1 && vocab == 248320 && width == 248320
}

fn tp1_sample_compact_config(cfg: &CudaSampleCfg) -> bool {
    (2..=64).contains(&cfg.top_k)
        && cfg.temp.is_finite()
        && cfg.temp > 1e-5 // Lower temperatures take the native sampler's cheaper greedy guard.
        && cfg.top_p.is_finite()
        && cfg.top_p > 0.0
        && cfg.top_p <= 1.0
        && cfg.min_p.is_finite()
        && (0.0..=1.0).contains(&cfg.min_p)
        && cfg.presence_penalty == 0.0
}

/// Returns `true` when `head.w_output`'s `codes` stream has been permuted out of canonical
/// row-major `.qsc` layout (`Q6KP` split-plane or `NVFP4` `16×64` MMA tile repack), requiring
/// `DFlashCuda` dynamic shortlist row gathering (`df_gather_shortlist_rows`) to use an unpacked
/// `dflash_w_out` copy. `Q8P` allocates a separate `q8p_hi4` buffer and leaves `codes` row-major.
#[inline]
pub fn dflash_needs_unpacked_lm_head(is_q6kp: bool, is_nvfp4_rep: bool) -> bool {
    is_q6kp || is_nvfp4_rep
}

/// Returns `true` when `TP=1` has enough free device/UMA memory (`>= 1 GiB`) to retain `Q6KP`
/// on `head.w_output` for `M = 1..16` greedy verify screening alongside an unpacked `dflash_w_out`
/// (`~395 MiB` on Qwen4) for `DFlashCuda` shortlist row copies and `T > 0` full-logit sampling.
#[inline]
pub fn should_retain_q6kp_with_dflash(is_tp: bool, free_bytes: usize) -> bool {
    !is_tp && free_bytes >= (1usize << 30)
}

impl QscPair {
    fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        match self {
            Self::Merged(w) => {
                w.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
            Self::Split(a, b) => {
                a.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                b.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
        }
        Ok(())
    }
}

impl DevBlock {
    fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        if let Some(ref mut ple) = self.ple {
            ple.w_key.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            ple.w_val.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        }
        self.w_hc_attn_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        self.w_hc_attn_up.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        match &mut self.mixer {
            DevMixer::Gdn { w_qkvz, w_ba, w_out, .. } => {
                w_qkvz.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                w_ba.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                w_out.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
            DevMixer::Qsa { w_q, w_kv, w_idx_q, w_idx_k, w_out, .. } => {
                w_q.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                w_kv.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                w_idx_q.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                w_idx_k.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
                w_out.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            }
        }
        self.w_hc_ffn_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        self.w_hc_ffn_up.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        self.w_router.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        self.w_sh_gu.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        self.w_sh_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        Ok(())
    }
}

impl Qwen4Weights {
    fn enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()> {
        if !kernels.sm.has_nvfp4_hw() {
            return Ok(());
        }
        for blk in &mut self.blocks {
            blk.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        }
        if let Some(ref mut head) = self.head {
            head.w_out_hc_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            head.w_out_hc_up.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            head.w_output.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.w_eh_proj.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            mtp.block.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            mtp.w_hc_head_down.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            mtp.w_hc_head_up.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
            mtp.w_mtp_output.enable_nvfp4_rep_sm120(ctx, kernels, stream)?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn load(
        ctx: &Context,
        g: &Gguf,
        sc: &Sidecar,
        full_cfg: &Qwen4CudaConfig,
        local_cfg: &Qwen4CudaConfig,
        shared_embed: Option<&MemBuffer>,
        tp_rank: usize,
        tp_size: usize,
        ple_sharded: bool,
        want_mtp: bool,
        ext_mtp: Option<(&Gguf, &Sidecar)>,
    ) -> Result<Self> {
        Self::load_stage(
            ctx,
            g,
            sc,
            full_cfg,
            local_cfg,
            shared_embed,
            tp_rank,
            tp_size,
            ple_sharded,
            want_mtp,
            ext_mtp,
            0,
            full_cfg.n_layer() as usize,
            true,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn load_stage(
        ctx: &Context,
        g: &Gguf,
        sc: &Sidecar,
        full_cfg: &Qwen4CudaConfig,
        local_cfg: &Qwen4CudaConfig,
        shared_embed: Option<&MemBuffer>,
        tp_rank: usize,
        tp_size: usize,
        ple_sharded: bool,
        want_mtp: bool,
        ext_mtp: Option<(&Gguf, &Sidecar)>,
        layer_start: usize,
        layer_end: usize,
        is_first_stage: bool,
        is_last_stage: bool,
    ) -> Result<Self> {
        let dontneed = tp_rank + 1 == tp_size
            && std::env::var("LUNATIC_PARALLEL_LOAD").ok().as_deref() == Some("0");
        let need_embed = is_first_stage || (is_last_stage && want_mtp);
        let embed_w = if !need_embed {
            MemBuffer::Device(DeviceBuffer::alloc(ctx, 16)?)
        } else if let Some(existing) = shared_embed {
            if existing.is_host_mapped() {
                existing.share_for_context(ctx, &[])?
            } else {
                let emb_bf = gguf_2d_bf16(g, "token_embd.weight")?;
                existing.share_for_context(ctx, &emb_bf)?
            }
        } else {
            let emb_bf = gguf_2d_bf16(g, "token_embd.weight")?;
            MemBuffer::upload_host_mapped_or_device(ctx, &emb_bf)?
        };
        if dontneed && is_last_stage {
            if let Some(ee) = sc.tensor("token_embd.weight") {
                sc.advise_dontneed(ee);
            }
        }

        let load_block = |il: usize,
                          bg: &Gguf,
                          bsc: &Sidecar,
                          gdn_idx: &mut u32,
                          qsa_idx: &mut u32,
                          b_rank: usize,
                          b_tp: usize,
                          b_cfg: &Qwen4CudaConfig,
                          b_ple_sharded: bool|
         -> Result<DevBlock> {
            let pfx = |s: &str| format!("blk.{il}.{s}");
            let b_dn = dontneed && b_rank + 1 == b_tp;
            let ple = if full_cfg.ple_layer == Some(il as u32) {
                let (w_key, w_val) = if b_ple_sharded && matches!(b_tp, 2 | 4) {
                    let full_pdim = full_cfg.ple_emb_dim() as usize;
                    let local_pdim = full_pdim / b_tp;
                    let c0 = b_rank * local_pdim;
                    let key_sc = read_nvfp4_scalar_scale(bg, &pfx("ple_key.weight"))?;
                    let val_sc = read_nvfp4_scalar_scale(bg, &pfx("ple_value.weight"))?;
                    (
                        QscLinear::upload_submatrix(ctx, bsc, &pfx("ple_key.weight"), 0, full_cfg.hc_dim() as usize, c0, local_pdim, key_sc, b_dn)?,
                        QscLinear::upload_submatrix(ctx, bsc, &pfx("ple_value.weight"), 0, full_cfg.n_embd as usize, c0, local_pdim, val_sc, b_dn)?,
                    )
                } else {
                    let key_sc = read_nvfp4_scalar_scale(bg, &pfx("ple_key.weight"))?;
                    let val_sc = read_nvfp4_scalar_scale(bg, &pfx("ple_value.weight"))?;
                    (
                        QscLinear::upload_full(ctx, bsc, &pfx("ple_key.weight"), key_sc, b_dn)?,
                        QscLinear::upload_full(ctx, bsc, &pfx("ple_value.weight"), val_sc, b_dn)?,
                    )
                };
                let mut norms_cat = gguf_f32(bg, &pfx("ple_norm_key.weight"))?;
                norms_cat.extend(gguf_f32(bg, &pfx("ple_norm_query.weight"))?);
                norms_cat.extend(gguf_f32(bg, &pfx("ple_norm_conv.weight"))?);
                let conv_w = gguf_f32(bg, &pfx("ple_conv1d.weight"))?;
                Some(DevPleWeights {
                    w_key,
                    w_val,
                    norms_cat: upload_f32s(ctx, &norms_cat)?,
                    conv_w: upload_f32s(ctx, &conv_w)?,
                    sharded_k: b_ple_sharded && matches!(b_tp, 2 | 4),
                })
            } else {
                None
            };

            let hc_attn_norm = upload_f32s(ctx, &gguf_f32(bg, &pfx("hc_attn_norm.weight"))?)?;
            let w_hc_attn_down = upload_fused_or_split_pair(
                ctx,
                bg,
                bsc,
                &pfx("hc_attn_down_inject.weight"),
                &pfx("hc_attn_down.weight"),
                &pfx("hc_attn_inject.weight"),
                b_dn,
            )?;
            let hc_attn_up_sc = read_nvfp4_scalar_scale(bg, &pfx("hc_attn_up.weight"))?;
            let w_hc_attn_up = QscLinear::upload_full(ctx, bsc, &pfx("hc_attn_up.weight"), hc_attn_up_sc, b_dn)?;

            let is_recr_blk = full_cfg.is_recr.get(il).copied().unwrap_or(false);
            let mixer = if is_recr_blk {
                let gi = *gdn_idx;
                *gdn_idx += 1;
                if b_tp == 1 {
                    DevMixer::Gdn {
                        gdn_idx: gi,
                        w_qkvz: upload_fused_or_split_pair(
                            ctx,
                            bg,
                            bsc,
                            &pfx("attn_qkv_gate.weight"),
                            &pfx("attn_qkv.weight"),
                            &pfx("attn_gate.weight"),
                            b_dn,
                        )?,
                        w_ba: upload_fused_or_split_pair(
                            ctx,
                            bg,
                            bsc,
                            &pfx("ssm_beta_alpha.weight"),
                            &pfx("ssm_beta.weight"),
                            &pfx("ssm_alpha.weight"),
                            b_dn,
                        )?,
                        conv_w: upload_f32s(ctx, &gguf_f32(bg, &pfx("ssm_conv1d.weight"))?)?,
                        ssm_dt: upload_f32s(ctx, &gguf_f32(bg, &pfx("ssm_dt.bias"))?)?,
                        ssm_a: upload_f32s(ctx, &gguf_f32(bg, &pfx("ssm_a"))?)?,
                        ssm_norm: upload_f32s(ctx, &gguf_f32(bg, &pfx("ssm_norm.weight"))?)?,
                        w_out: {
                            let out_sc = read_nvfp4_scalar_scale(bg, &pfx("ssm_out.weight"))?;
                            QscLinear::upload_full(ctx, bsc, &pfx("ssm_out.weight"), out_sc, b_dn)?
                        },
                    }
                } else {
                    let ds = full_cfg.d_state as usize;
                    let full_nk = full_cfg.n_group as usize;
                    let local_nk = b_cfg.n_group as usize;
                    let full_nv = full_cfg.dt_rank as usize;
                    let gdn_rep = full_nv / full_nk;
                    let full_kd = full_nk * ds;
                    let local_kd = local_nk * ds;
                    let full_vd = full_nv * ds;

                    let mut qkvz_ranges = Vec::with_capacity(2 + 2 * gdn_rep);
                    qkvz_ranges.push((b_rank * local_kd, local_kd)); // Q
                    qkvz_ranges.push((full_kd + b_rank * local_kd, local_kd)); // K
                    for rep in 0..gdn_rep {
                        qkvz_ranges.push((2 * full_kd + (rep * full_nk + b_rank * local_nk) * ds, local_kd)); // V
                    }
                    for rep in 0..gdn_rep {
                        qkvz_ranges.push((2 * full_kd + full_vd + (rep * full_nk + b_rank * local_nk) * ds, local_kd)); // Z
                    }
                    let mut ba_ranges = Vec::with_capacity(2 * gdn_rep);
                    for rep in 0..gdn_rep {
                        ba_ranges.push((rep * full_nk + b_rank * local_nk, local_nk)); // beta
                    }
                    for rep in 0..gdn_rep {
                        ba_ranges.push((full_nv + rep * full_nk + b_rank * local_nk, local_nk)); // alpha
                    }
                    let mut v_col_ranges = Vec::with_capacity(gdn_rep);
                    for rep in 0..gdn_rep {
                        v_col_ranges.push(((rep * full_nk + b_rank * local_nk) * ds, local_kd));
                    }

                    let cw_full = gguf_f32(bg, &pfx("ssm_conv1d.weight"))?;
                    let mut cw_local = Vec::with_capacity(b_cfg.conv_dim() as usize * 4);
                    for &(r0, nr) in &qkvz_ranges[..2 + gdn_rep] {
                        cw_local.extend_from_slice(&cw_full[r0 * 4..(r0 + nr) * 4]);
                    }
                    let dt_full = gguf_f32(bg, &pfx("ssm_dt.bias"))?;
                    let sa_full = gguf_f32(bg, &pfx("ssm_a"))?;
                    let mut dt_local = Vec::with_capacity(b_cfg.dt_rank as usize);
                    let mut sa_local = Vec::with_capacity(b_cfg.dt_rank as usize);
                    for rep in 0..gdn_rep {
                        let h0 = rep * full_nk + b_rank * local_nk;
                        dt_local.extend_from_slice(&dt_full[h0..h0 + local_nk]);
                        sa_local.extend_from_slice(&sa_full[h0..h0 + local_nk]);
                    }

                    DevMixer::Gdn {
                        gdn_idx: gi,
                        w_qkvz: upload_sharded_fused_or_split_pair(
                            ctx,
                            bg,
                            bsc,
                            &pfx("attn_qkv_gate.weight"),
                            &pfx("attn_qkv.weight"),
                            &pfx("attn_gate.weight"),
                            2 * full_kd + full_vd,
                            &qkvz_ranges,
                            full_cfg.n_embd as usize,
                            b_dn,
                        )?,
                        w_ba: upload_sharded_fused_or_split_pair(
                            ctx,
                            bg,
                            bsc,
                            &pfx("ssm_beta_alpha.weight"),
                            &pfx("ssm_beta.weight"),
                            &pfx("ssm_alpha.weight"),
                            full_nv,
                            &ba_ranges,
                            full_cfg.n_embd as usize,
                            b_dn,
                        )?,
                        conv_w: upload_f32s(ctx, &cw_local)?,
                        ssm_dt: upload_f32s(ctx, &dt_local)?,
                        ssm_a: upload_f32s(ctx, &sa_local)?,
                        ssm_norm: upload_f32s(ctx, &gguf_f32(bg, &pfx("ssm_norm.weight"))?)?,
                        w_out: {
                            let out_sc = read_nvfp4_scalar_scale(bg, &pfx("ssm_out.weight"))?;
                            QscLinear::upload_col_ranges(ctx, bsc, &pfx("ssm_out.weight"), 0, full_cfg.n_embd as usize, &v_col_ranges, out_sc, b_dn)?
                        },
                    }
                }
            } else {
                let qi = *qsa_idx;
                *qsa_idx += 1;
                let hd = full_cfg.head_dim as usize;
                let h = full_cfg.n_embd as usize;
                let k_sc = read_nvfp4_scalar_scale(bg, &pfx("attn_k.weight"))?;
                let v_sc = read_nvfp4_scalar_scale(bg, &pfx("attn_v.weight"))?;
                let q_sc = read_nvfp4_scalar_scale(bg, &pfx("attn_q.weight"))?;
                let o_sc = read_nvfp4_scalar_scale(bg, &pfx("attn_output.weight"))?;
                let (w_q, w_kv, w_out) = if b_tp == 1 {
                    let k_name = pfx("attn_k.weight");
                    let v_name = pfx("attn_v.weight");
                    let kv_rows = (full_cfg.head_count_kv as usize) * hd;
                    let merged = if scales_match(k_sc, v_sc) {
                        QscLinear::upload_merged_rows(
                            ctx,
                            bsc,
                            &[(&k_name, 0, kv_rows), (&v_name, 0, kv_rows)],
                            h,
                            k_sc,
                            b_dn,
                        )?
                    } else {
                        None
                    };
                    let w_kv = if let Some(merged) = merged {
                        QscPair::Merged(merged)
                    } else {
                        QscPair::Split(
                            QscLinear::upload_full(ctx, bsc, &k_name, k_sc, b_dn)?,
                            QscLinear::upload_full(ctx, bsc, &v_name, v_sc, b_dn)?,
                        )
                    };
                    (
                        QscLinear::upload_full(ctx, bsc, &pfx("attn_q.weight"), q_sc, b_dn)?,
                        w_kv,
                        QscLinear::upload_full(ctx, bsc, &pfx("attn_output.weight"), o_sc, b_dn)?,
                    )
                } else {
                    let lnh = b_cfg.head_count as usize;
                    let lnkv = b_cfg.head_count_kv as usize;
                    let full_nkv = full_cfg.head_count_kv as usize;
                    let kv_rep = ((b_tp * lnkv) / full_nkv.max(1)).max(1);
                    let kv_rank = b_rank / kv_rep;
                    let k_name = pfx("attn_k.weight");
                    let v_name = pfx("attn_v.weight");
                    let r0 = kv_rank * lnkv * hd;
                    let nr = lnkv * hd;
                    let merged = if scales_match(k_sc, v_sc) {
                        QscLinear::upload_merged_rows(
                            ctx,
                            bsc,
                            &[(&k_name, r0, nr), (&v_name, r0, nr)],
                            h,
                            k_sc,
                            b_dn,
                        )?
                    } else {
                        None
                    };
                    let w_kv = if let Some(merged) = merged {
                        QscPair::Merged(merged)
                    } else {
                        QscPair::Split(
                            QscLinear::upload_submatrix(ctx, bsc, &k_name, r0, nr, 0, h, k_sc, b_dn)?,
                            QscLinear::upload_submatrix(ctx, bsc, &v_name, r0, nr, 0, h, v_sc, b_dn)?,
                        )
                    };
                    (
                        QscLinear::upload_submatrix(ctx, bsc, &pfx("attn_q.weight"), b_rank * lnh * 2 * hd, lnh * 2 * hd, 0, h, q_sc, b_dn)?,
                        w_kv,
                        QscLinear::upload_submatrix(ctx, bsc, &pfx("attn_output.weight"), 0, h, b_rank * lnh * hd, lnh * hd, o_sc, b_dn)?,
                    )
                };
                let mut qkn = gguf_f32(bg, &pfx("attn_q_norm.weight"))?;
                qkn.extend(gguf_f32(bg, &pfx("attn_k_norm.weight"))?);
                let mut inorms = gguf_f32(bg, &pfx("indexer.q_norm.weight"))?;
                inorms.extend(gguf_f32(bg, &pfx("indexer.k_norm.weight"))?);
                DevMixer::Qsa {
                    qsa_idx: qi,
                    w_q,
                    w_kv,
                    qk_norms: upload_f32s(ctx, &qkn)?,
                    w_idx_q: {
                        let iq_sc = read_nvfp4_scalar_scale(bg, &pfx("indexer.q_proj.weight"))?;
                        QscLinear::upload_full(ctx, bsc, &pfx("indexer.q_proj.weight"), iq_sc, b_dn)?
                    },
                    w_idx_k: {
                        let ik_sc = read_nvfp4_scalar_scale(bg, &pfx("indexer.k_proj.weight"))?;
                        QscLinear::upload_full(ctx, bsc, &pfx("indexer.k_proj.weight"), ik_sc, b_dn)?
                    },
                    idx_norms: upload_f32s(ctx, &inorms)?,
                    w_out,
                }
            };

            let hc_ffn_norm = upload_f32s(ctx, &gguf_f32(bg, &pfx("hc_ffn_norm.weight"))?)?;
            let w_hc_ffn_down = upload_fused_or_split_pair(
                ctx,
                bg,
                bsc,
                &pfx("hc_ffn_down_inject.weight"),
                &pfx("hc_ffn_down.weight"),
                &pfx("hc_ffn_inject.weight"),
                b_dn,
            )?;
            let hc_ffn_up_sc = read_nvfp4_scalar_scale(bg, &pfx("hc_ffn_up.weight"))?;
            let w_hc_ffn_up = QscLinear::upload_full(ctx, bsc, &pfx("hc_ffn_up.weight"), hc_ffn_up_sc, b_dn)?;
            let rtr_name = pfx("ffn_gate_inp.weight");
            let rtr_sc = read_nvfp4_scalar_scale(bg, &rtr_name)?;
            let want_rtr_f16 = std::env::var("LUNATIC_ROUTER_FP16").ok().as_deref() != Some("0");
            let w_router = if want_rtr_f16
                && bsc
                    .tensor(&rtr_name)
                    .is_some_and(|e| e.canonical == Canonical::F32 && (e.dims[0] as usize & 7) == 0)
            {
                let e = bsc.tensor(&rtr_name).unwrap();
                let cols = e.dims[0] as usize;
                let raw_f32: &[f32] = bytemuck::cast_slice(bsc.codes(e));
                if raw_f32.iter().all(|&v| v.is_finite() && v.abs() <= 60_000.0) {
                    let f16_bits: Vec<u16> = raw_f32.iter().map(|&v| f16::from_f32(v).to_bits()).collect();
                    if b_dn {
                        bsc.advise_dontneed(e);
                    }
                    QscLinear::from_host_streams(
                        ctx,
                        Canonical::F16,
                        bytemuck::cast_slice(&f16_bits),
                        &[],
                        e.rows as usize,
                        cols,
                        rtr_sc,
                    )?
                } else {
                    QscLinear::upload_full(ctx, bsc, &rtr_name, rtr_sc, b_dn)?
                }
            } else {
                QscLinear::upload_full(ctx, bsc, &rtr_name, rtr_sc, b_dn)?
            };

            let n_exp = full_cfg.n_expert as usize;
            let ge_sc = read_nvfp4_expert_scales(bg, &pfx("ffn_gate_exps.weight"), n_exp)?;
            let ue_sc = read_nvfp4_expert_scales(bg, &pfx("ffn_up_exps.weight"), n_exp)?;
            let de_sc = read_nvfp4_expert_scales(bg, &pfx("ffn_down_exps.weight"), n_exp)?;
            let stream_bundle = if b_tp == 1 {
                bsc.bundles().iter().find(|b| b.layer_idx as usize == il)
            } else {
                None
            };
            let experts = if let Some(grp) = stream_bundle {
                let w13_exp_scale = if ge_sc.is_some() || ue_sc.is_some() {
                    let mut both = Vec::with_capacity(2 * n_exp);
                    if let Some(gs) = ge_sc.as_deref() {
                        both.extend_from_slice(gs);
                    } else {
                        both.resize(n_exp, 1.0f32);
                    }
                    if let Some(us) = ue_sc.as_deref() {
                        both.extend_from_slice(us);
                    } else {
                        both.resize(2 * n_exp, 1.0f32);
                    }
                    Some(upload_f32s(ctx, &both)?)
                } else {
                    None
                };
                let w2_exp_scale = de_sc.as_deref().map(|s| upload_f32s(ctx, s)).transpose()?;
                DevMoeExperts::Streamed {
                    layer_idx: il,
                    w13_canonical: grp.w13_canon,
                    w13_exp_scale,
                    w2_exp_scale,
                }
            } else {
                DevMoeExperts::Resident(QscMoeExperts::upload_split_gate_up(
                    ctx,
                    bsc,
                    &pfx("ffn_gate_exps.weight"),
                    &pfx("ffn_up_exps.weight"),
                    ge_sc.as_deref(),
                    ue_sc.as_deref(),
                    &pfx("ffn_down_exps.weight"),
                    de_sc.as_deref(),
                    n_exp,
                    full_cfg.n_ff_exp as usize,
                    full_cfg.n_embd as usize,
                    b_rank,
                    b_tp,
                    b_dn,
                )?)
            };

            let shexp_gate_w = upload_f32s(ctx, &gguf_f32(bg, &pfx("ffn_gate_inp_shexp.weight"))?)?;
            let (w_sh_gu, w_sh_down) = if b_tp == 1 {
                let g_name = pfx("ffn_gate_shexp.weight");
                let u_name = pfx("ffn_up_shexp.weight");
                let g_sc = read_nvfp4_scalar_scale(bg, &g_name)?;
                let u_sc = read_nvfp4_scalar_scale(bg, &u_name)?;
                let d_sc = read_nvfp4_scalar_scale(bg, &pfx("ffn_down_shexp.weight"))?;
                let sh_rows = full_cfg.n_ff_shexp as usize;
                let h = full_cfg.n_embd as usize;
                let merged = if scales_match(g_sc, u_sc) {
                    QscLinear::upload_merged_rows(
                        ctx,
                        bsc,
                        &[(&g_name, 0, sh_rows), (&u_name, 0, sh_rows)],
                        h,
                        g_sc,
                        b_dn,
                    )?
                } else {
                    None
                };
                let w_sh_gu = if let Some(merged) = merged {
                    QscPair::Merged(merged)
                } else {
                    QscPair::Split(
                        QscLinear::upload_full(ctx, bsc, &g_name, g_sc, b_dn)?,
                        QscLinear::upload_full(ctx, bsc, &u_name, u_sc, b_dn)?,
                    )
                };
                (w_sh_gu, QscLinear::upload_full(ctx, bsc, &pfx("ffn_down_shexp.weight"), d_sc, b_dn)?)
            } else {
                let lsh = b_cfg.n_ff_shexp as usize;
                let h = full_cfg.n_embd as usize;
                let g_name = pfx("ffn_gate_shexp.weight");
                let u_name = pfx("ffn_up_shexp.weight");
                let g_sc = read_nvfp4_scalar_scale(bg, &g_name)?;
                let u_sc = read_nvfp4_scalar_scale(bg, &u_name)?;
                let d_sc = read_nvfp4_scalar_scale(bg, &pfx("ffn_down_shexp.weight"))?;
                let r0 = b_rank * lsh;
                let merged = if scales_match(g_sc, u_sc) {
                    QscLinear::upload_merged_rows(
                        ctx,
                        bsc,
                        &[(&g_name, r0, lsh), (&u_name, r0, lsh)],
                        h,
                        g_sc,
                        b_dn,
                    )?
                } else {
                    None
                };
                let w_sh_gu = if let Some(merged) = merged {
                    QscPair::Merged(merged)
                } else {
                    QscPair::Split(
                        QscLinear::upload_submatrix(ctx, bsc, &g_name, r0, lsh, 0, h, g_sc, b_dn)?,
                        QscLinear::upload_submatrix(ctx, bsc, &u_name, r0, lsh, 0, h, u_sc, b_dn)?,
                    )
                };
                (
                    w_sh_gu,
                    QscLinear::upload_submatrix(ctx, bsc, &pfx("ffn_down_shexp.weight"), 0, h, r0, lsh, d_sc, b_dn)?,
                )
            };

            Ok(DevBlock {
                ple,
                hc_attn_norm,
                w_hc_attn_down,
                w_hc_attn_up,
                mixer,
                hc_ffn_norm,
                w_hc_ffn_down,
                w_hc_ffn_up,
                w_router,
                experts,
                shexp_gate_w,
                w_sh_gu,
                w_sh_down,
            })
        };

        let n_layer = full_cfg.n_layer() as usize;
        let mut gdn_idx = 0u32;
        let mut qsa_idx = 0u32;
        let mut blocks = Vec::with_capacity(layer_end.saturating_sub(layer_start));
        for il in layer_start..layer_end {
            blocks.push(load_block(il, g, sc, &mut gdn_idx, &mut qsa_idx, tp_rank, tp_size, local_cfg, ple_sharded)?);
        }

        let vocab = full_cfg.vocab_size as usize;
        let (vocab_offset, local_vocab, head) = if is_last_stage {
            let out_hc_norm = upload_f32s(ctx, &gguf_f32(g, "output_hc_norm.weight")?)?;
            let ohc_down_sc = read_nvfp4_scalar_scale(g, "output_hc_down.weight")?;
            let ohc_up_sc = read_nvfp4_scalar_scale(g, "output_hc_up.weight")?;
            let w_out_hc_down = QscLinear::upload_full(ctx, sc, "output_hc_down.weight", ohc_down_sc, dontneed)?;
            let w_out_hc_up = QscLinear::upload_full(ctx, sc, "output_hc_up.weight", ohc_up_sc, dontneed)?;
            let out_sc = read_nvfp4_scalar_scale(g, "output.weight")?;
            let (v_off, v_len, w_output) = if matches!(tp_size, 2 | 4) && vocab >= tp_size * 32 {
                let chunk_v = if tp_size == 2 {
                    (vocab / 2) & !15
                } else {
                    (vocab / tp_size) & !31
                };
                let v_off = tp_rank * chunk_v;
                let v_len = if tp_rank + 1 == tp_size { vocab - v_off } else { chunk_v };
                let wo = QscLinear::upload_submatrix(ctx, sc, "output.weight", v_off, v_len, 0, full_cfg.n_embd as usize, out_sc, dontneed)?;
                (v_off, v_len, wo)
            } else {
                let wo = QscLinear::upload_full(ctx, sc, "output.weight", out_sc, dontneed)?;
                (0, vocab, wo)
            };
            (
                v_off,
                v_len,
                Some(OutputHeadWeights {
                    out_hc_norm,
                    w_out_hc_down,
                    w_out_hc_up,
                    w_output,
                }),
            )
        } else {
            (0, 0, None)
        };

        let (mtp_g, mtp_sc) = if full_cfg.nextn_layers > 0 && sc.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_some() {
            (Some(g), Some(sc))
        } else if let Some((eg, esc)) = ext_mtp {
            if esc.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_some() {
                (Some(eg), Some(esc))
            } else {
                (None, None)
            }
        } else {
            (None, None)
        };

        let mtp = if is_last_stage && want_mtp {
            if let (Some(mg), Some(msc)) = (mtp_g, mtp_sc) {
                let il = n_layer;
                let pfx = |s: &str| format!("blk.{il}.{s}");
                let mut eh_norms = gguf_f32(mg, &pfx("nextn.enorm.weight"))?;
                eh_norms.extend(gguf_f32(mg, &pfx("nextn.hnorm.weight"))?);
                let eh_sc = read_nvfp4_scalar_scale(mg, &pfx("nextn.eh_proj.weight"))?;
                let w_eh_proj = QscLinear::upload_full(ctx, msc, &pfx("nextn.eh_proj.weight"), eh_sc, dontneed)?;
                let tp_sharded = matches!(tp_size, 2 | 4) && std::env::var("LUNATIC_TP2_MTP").ok().as_deref() != Some("0");
                let block = if tp_sharded {
                    load_block(il, mg, msc, &mut gdn_idx, &mut qsa_idx, tp_rank, tp_size, local_cfg, false)?
                } else {
                    load_block(il, mg, msc, &mut gdn_idx, &mut qsa_idx, 0, 1, full_cfg, false)?
                };
                let hc_head_norm = upload_f32s(ctx, &gguf_f32(mg, &pfx("nextn.hc_head_norm.weight"))?)?;
                let hchd_sc = read_nvfp4_scalar_scale(mg, &pfx("nextn.hc_head_down.weight"))?;
                let hchd_up_sc = read_nvfp4_scalar_scale(mg, &pfx("nextn.hc_head_up.weight"))?;
                let w_hc_head_down = QscLinear::upload_full(ctx, msc, &pfx("nextn.hc_head_down.weight"), hchd_sc, dontneed)?;
                let w_hc_head_up = QscLinear::upload_full(ctx, msc, &pfx("nextn.hc_head_up.weight"), hchd_up_sc, dontneed)?;
                let mtp_vocab: usize = std::env::var("QWEN4_MTP_VOCAB")
                    .ok()
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(98_304)
                    .min(vocab);
                let (mtp_v_off, mtp_v_rows) = if tp_sharded {
                    let chunk_mv = if mtp_vocab >= tp_size * 32 {
                        (mtp_vocab / tp_size).next_multiple_of(32).min(mtp_vocab)
                    } else {
                        mtp_vocab / tp_size
                    };
                    let off = (tp_rank * chunk_mv).min(mtp_vocab);
                    let rows = if tp_rank + 1 == tp_size {
                        mtp_vocab.saturating_sub(off)
                    } else {
                        chunk_mv.min(mtp_vocab.saturating_sub(off))
                    };
                    (off, rows)
                } else {
                    (0, mtp_vocab)
                };
                let w_mtp_output = upload_mtp_lm_head_q4k(ctx, g, mtp_v_off, mtp_v_rows)?;
                Some(DevMtp {
                    enorm_hnorm: upload_f32s(ctx, &eh_norms)?,
                    w_eh_proj,
                    block,
                    hc_head_norm,
                    w_hc_head_down,
                    w_hc_head_up,
                    w_mtp_output,
                    tp_sharded,
                    vocab_offset: mtp_v_off,
                    full_vocab: mtp_vocab,
                })
            } else {
                None
            }
        } else {
            None
        };

        if dontneed && is_last_stage {
            g.advise_dontneed();
            sc.advise_dontneed_all();
        }

        Ok(Self {
            embed_w,
            blocks,
            head,
            vocab_offset,
            local_vocab,
            mtp,
        })
    }
}

// ======================= Scratch, State & Prefix Cache =======================

/// Page-locked host staging buffer with automatic 8-byte-aligned pageable `Vec<u64>` fallback
/// if `RLIMIT_MEMLOCK` denies pinning (guarantees alignment for `bytemuck::cast_slice_mut::<u8, i32/u16>`).
pub enum PinnedStage {
    Pinned(HostMappedBuffer),
    Pageable(Vec<u64>, usize),
}

impl PinnedStage {
    pub fn alloc(ctx: &Context, bytes: usize) -> Self {
        let len = bytes.max(16);
        match HostMappedBuffer::alloc_zeroed(ctx, len) {
            Ok(hb) => Self::Pinned(hb),
            Err(_) => Self::pageable(len),
        }
    }

    pub fn pageable(bytes: usize) -> Self {
        let len = bytes.max(16);
        Self::Pageable(vec![0u64; len.div_ceil(8)], len)
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        match self {
            Self::Pinned(hb) => hb.host_ptr() as *const u8,
            Self::Pageable(v, _) => v.as_ptr() as *const u8,
        }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        match self {
            Self::Pinned(hb) => hb.host_slice_mut(),
            Self::Pageable(v, len) => &mut bytemuck::cast_slice_mut::<u64, u8>(v.as_mut_slice())[..*len],
        }
    }
}

#[derive(Clone, Copy)]
struct ScratchSlice {
    ptr: u64,
    len: usize,
}

impl ScratchSlice {
    #[inline]
    fn ptr(&self) -> u64 {
        self.ptr
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }
}

struct Q4Scratch {
    h_tokens: PinnedStage,
    h_frame: PinnedStage,
    h_ple_rows: PinnedStage,
    h_ple_bf16: PinnedStage,
    h_mtp_stage: PinnedStage,
    h_row_slot: PinnedStage,
    h_row_pos: PinnedStage,
    tmp_ple_rows: Vec<u32>,
    // Owned backing pools for strictly lifetime-disjoint scratch phases (`HC` / `PLE` / `GDN` / `QSA` / `MoE`).
    _d_phase_pool: DeviceBuffer,
    _d_idx_exp_pool: DeviceBuffer,
    d_tokens: DeviceBuffer,
    d_frame: DeviceBuffer,
    d_res_hc: DeviceBuffer,
    d_ple_rows: DeviceBuffer,
    d_ple_emb_bf16: DeviceBuffer,
    d_ple_q8: DeviceBuffer,
    d_ple_ds: DeviceBuffer,
    d_ple_key: ScratchSlice,
    d_ple_val: ScratchSlice,
    d_ple_gated: ScratchSlice,
    d_ple_normed: ScratchSlice,
    d_xn_f32: DeviceBuffer,
    d_xn_bf16: DeviceBuffer,
    d_xn_q8: DeviceBuffer,
    d_xn_ds: DeviceBuffer,
    d_lo_inj: DeviceBuffer,
    d_inject_w: DeviceBuffer,
    d_lo_bf16: DeviceBuffer,
    d_lo_q8: DeviceBuffer,
    d_lo_ds: DeviceBuffer,
    d_hc_gate: ScratchSlice,
    d_cur_f32: DeviceBuffer,
    d_cur_bf16: DeviceBuffer,
    d_cur_q8: DeviceBuffer,
    d_cur_ds: DeviceBuffer,
    // GDN / QSA scratch
    d_qkvz: ScratchSlice,
    d_ba: DeviceBuffer,
    d_qkv_silu: ScratchSlice,
    d_gb: DeviceBuffer,
    d_delta_out: DeviceBuffer,
    d_attn_bf16: DeviceBuffer,
    d_attn_q8: DeviceBuffer,
    d_attn_ds: DeviceBuffer,
    d_attn_out: DeviceBuffer, // F32 (`TP=1`) or BF16 (`TP=2`)
    d_q_gate: ScratchSlice,
    d_k_in: ScratchSlice,
    d_v_in: ScratchSlice,
    d_q_buf: ScratchSlice,
    d_gate_buf: ScratchSlice,
    d_idx_q: ScratchSlice,
    d_idx_k: ScratchSlice,
    d_idx_scores: ScratchSlice,
    d_idx_sel: ScratchSlice,
    d_part_o: DeviceBuffer,
    d_part_ml: DeviceBuffer,
    // MoE + Shared expert scratch
    d_router: ScratchSlice,
    d_exp_ids: ScratchSlice,
    d_exp_wts: ScratchSlice,
    d_eoff: DeviceBuffer,
    d_dst2src: ScratchSlice,
    d_mid_q8: ScratchSlice,
    d_mid_ds: ScratchSlice,
    d_exp_partials: ScratchSlice,
    d_sh_gate: ScratchSlice,
    d_sh_up: ScratchSlice,
    d_sh_bf16: ScratchSlice,
    d_sh_q8: ScratchSlice,
    d_sh_ds: ScratchSlice,
    d_sh_down: ScratchSlice,
    d_moe_bf16_part: DeviceBuffer,
    // Logits & Argmax
    d_logits: DeviceBuffer,
    d_am_vals: DeviceBuffer,
    d_am_idxs: DeviceBuffer,
    d_argmax: DeviceBuffer,
    /// Batched `--slots` row addressing: `i32[max_rows]` slot ids and `i32[max_rows]` positions.
    b_row_slot: DeviceBuffer,
    b_row_pos: DeviceBuffer,
    d_q6kp_xabs: DeviceBuffer,
    d_q6kp_meta: DeviceBuffer,
    d_sample_cfg: DeviceBuffer,
    d_row_sample_temps: DeviceBuffer,
    d_row_sample_seeds: DeviceBuffer,
    // MTP scratch
    d_mtp_tok: DeviceBuffer,
    d_mtp_frame: DeviceBuffer,
    d_mtp_tok_emb: DeviceBuffer,
    d_mtp_h_in: DeviceBuffer,
    d_mtp_eh_bf16: DeviceBuffer,
    d_mtp_eh_q8: DeviceBuffer,
    d_mtp_eh_ds: DeviceBuffer,
    d_mtp_hc_out: DeviceBuffer,
    d_mtp_argmax: DeviceBuffer,
}

impl Q4Scratch {
    fn allocate(
        ctx: &Context,
        full_cfg: &Qwen4CudaConfig,
        local_cfg: &Qwen4CudaConfig,
        ctx_aligned: usize,
        max_rows: usize,
        decode_rows: usize,
        qsa_split_k: usize,
        local_vocab: usize,
        mtp_vocab: usize,
        has_ple_block: bool,
        has_head_or_mtp: bool,
        idx_fp16_tc: bool,
        need_xn_bf16: bool,
        slots: usize,
    ) -> Result<Self> {
        let alloc = |bytes: usize| DeviceBuffer::alloc(ctx, align256(bytes.max(16)));
        let max_rows = max_rows.max(16);
        let e = full_cfg.n_embd as usize;
        let hc = full_cfg.hc_mult as usize;
        let hc_dim = full_cfg.hc_dim() as usize;
        let lr = full_cfg.hc_low_rank as usize;
        let pe_dim = full_cfg.ple_emb_dim().max(32) as usize;
        let ple_heads = full_cfg.ple_n_heads.max(1) as usize;

        // Size GDN/QSA/MoE scratch to fit BOTH local trunk (`max_rows`) AND full-width MTP (`1` token)!
        let conv_dim = local_cfg.conv_dim() as usize;
        let val_dim = local_cfg.value_dim() as usize;
        let qkvz_dim = conv_dim + val_dim;
        let nv = local_cfg.dt_rank as usize;
        let nh = local_cfg.head_count as usize;
        let nkv = local_cfg.head_count_kv as usize;
        let full_nh = full_cfg.head_count as usize;
        let full_nkv = full_cfg.head_count_kv as usize;
        let hd = full_cfg.head_dim as usize;
        let idx_h = full_cfg.idx_n_head as usize;
        let idx_hd = full_cfg.idx_head_dim as usize;
        let max_pool = (ctx_aligned / 4).max(1);
        let top_blk = (full_cfg.idx_top_k / full_cfg.idx_kpool).max(1) as usize;
        let n_exp = full_cfg.n_expert as usize;
        let top_k = full_cfg.n_expert_used as usize;
        let inter = local_cfg.n_ff_exp as usize;
        let full_inter = full_cfg.n_ff_exp as usize;
        let sh_inter = local_cfg.n_ff_shexp as usize;
        let full_sh_inter = full_cfg.n_ff_shexp as usize;

        let attn_dim_max = (max_rows * (nh * hd).max(val_dim)).max(full_nh * hd);
        let q_gate_elems = (max_rows * nh * 2 * hd).max(full_nh * 2 * hd);
        let kv_in_elems = (max_rows * nkv * hd).max(full_nkv * hd);
        let q_buf_elems = (max_rows * nh * hd).max(full_nh * hd);
        let force_splitk_prefill = std::env::var("LUNATIC_QSA_SPARSE_TC").ok().as_deref() == Some("0");
        let part_rows = if !force_splitk_prefill && nkv > 0 && (nh / nkv) <= 16 {
            decode_rows.max(16)
        } else {
            max_rows
        };
        let part_o_elems = (part_rows * qsa_split_k * nh * hd).max(qsa_split_k * full_nh * hd);
        let part_ml_elems = (part_rows * qsa_split_k * nh).max(qsa_split_k * full_nh);
        let mid_elems = (max_rows * top_k * inter).max(top_k * full_inter);
        let sh_elems = (max_rows * sh_inter).max(full_sh_inter);
        let (max_logit_rows, _) = scratch_row_caps(max_rows, slots);
        let logits_elems = if has_head_or_mtp {
            (max_logit_rows * local_vocab).max(mtp_vocab)
        } else {
            16
        };
        let ple_blk_rows = if has_ple_block { max_rows } else { 0 };
        let idx_scores_bytes = if idx_fp16_tc {
            (max_rows * max_pool * 2).max(slots.max(16) * max_pool * 4)
        } else {
            max_rows * max_pool * 4
        };
        let exp_partials_bytes = (max_rows * top_k * e * 4).max(16);

        // Pool 1 (`_d_idx_exp_pool`): `d_idx_scores` (only live between QSA `idx_score` and `idx_topk`)
        // strictly aliases `d_exp_partials` (used by MoE `w2` and dense Split-K before/after QSA!).
        let d_idx_exp_pool = alloc(idx_scores_bytes.max(exp_partials_bytes))?;
        let d_idx_scores = ScratchSlice { ptr: d_idx_exp_pool.ptr(), len: idx_scores_bytes.max(16) };
        let d_exp_partials = ScratchSlice { ptr: d_idx_exp_pool.ptr(), len: exp_partials_bytes };

        // Pool 2 (`_d_phase_pool`): strictly lifetime-disjoint `HC` / `PLE` / `GDN` / `QSA` / `MoE` scratch!
        // Reserve `qsa_base` past `launch_mtp_kv_batch`'s `n_kv <= 4` workspace inside `d_qkvz` so
        // `kv_only` MTP batch updates reading `p_hc_out` never overlap QSA `q_gate/k_in/v_in/q_buf/idx_*`.
        let mtp_kv_batch_guard = align256(
            4 * (e * 4 + hc_dim * 4 + hc * 2 * e * 2 + hc * 2 * e + hc * (2 * e / 16).max(1) * 8) + 4096,
        );
        let bump = |cur: &mut usize, bytes: usize| -> (usize, usize) {
            let sz = bytes.max(16);
            let off = align256(*cur);
            *cur = off + sz;
            (off, sz)
        };
        let mut p_hc = 0usize;
        let r_hc_gate = bump(&mut p_hc, max_rows * hc_dim * 4);

        let mut p_ple = 0usize;
        let r_ple_key = bump(&mut p_ple, ple_blk_rows * hc_dim * 4);
        let r_ple_val = bump(&mut p_ple, ple_blk_rows * e * 4);
        let r_ple_gated = bump(&mut p_ple, ple_blk_rows * hc_dim * 4);
        let r_ple_normed = bump(&mut p_ple, ple_blk_rows * hc_dim * 4);

        let mut p_gdn = 0usize;
        let r_qkvz = bump(&mut p_gdn, (max_rows * qkvz_dim * 4).max(mtp_kv_batch_guard));
        let r_qkv_silu = bump(&mut p_gdn, max_rows * conv_dim * 4);

        let mut p_qsa = mtp_kv_batch_guard;
        let r_q_gate = bump(&mut p_qsa, q_gate_elems * 4);
        let r_k_in = bump(&mut p_qsa, 2 * kv_in_elems * 4);
        let r_v_in = bump(&mut p_qsa, kv_in_elems * 4);
        let r_q_buf = bump(&mut p_qsa, q_buf_elems * 4);
        let r_gate_buf = bump(&mut p_qsa, q_buf_elems * 4);
        let r_idx_q = bump(&mut p_qsa, max_rows * idx_h * idx_hd * 4);
        let r_idx_k = bump(&mut p_qsa, max_rows * idx_hd * 4);
        let r_idx_sel = bump(&mut p_qsa, max_rows * top_blk * 4);

        let mut p_moe = 0usize;
        let r_router = bump(&mut p_moe, max_rows * n_exp * 4);
        let r_exp_ids = bump(&mut p_moe, max_rows * top_k * 4);
        let r_exp_wts = bump(&mut p_moe, max_rows * top_k * 4);
        let r_dst2src = bump(&mut p_moe, max_rows * top_k * 4);
        let r_mid_q8 = bump(&mut p_moe, mid_elems);
        let r_mid_ds = bump(&mut p_moe, (mid_elems / 16).max(1) * 8);
        let r_sh_gate = bump(&mut p_moe, 2 * sh_elems * 4);
        let r_sh_up = bump(&mut p_moe, sh_elems * 4);
        let r_sh_bf16 = bump(&mut p_moe, sh_elems * 2);
        let r_sh_q8 = bump(&mut p_moe, sh_elems);
        let r_sh_ds = bump(&mut p_moe, (sh_elems / 16).max(1) * 8);
        let r_sh_down = bump(&mut p_moe, max_rows * e * 4);

        let phase_pool_bytes = p_hc.max(p_ple).max(p_gdn).max(p_qsa).max(p_moe);
        let d_phase_pool = alloc(phase_pool_bytes)?;
        let base_p = d_phase_pool.ptr();
        let mk = |(off, len): (usize, usize)| ScratchSlice { ptr: base_p + off as u64, len };

        // `expert_offsets[0..=ne]` + `n_act` + up to `256` LPT active expert IDs (supports 512E top-10!).
        let d_eoff = alloc((n_exp + 2 + 256) * 4)?;
        d_eoff.zero()?;

        Ok(Self {
            h_tokens: PinnedStage::alloc(ctx, align256(max_rows * 4)),
            h_frame: PinnedStage::alloc(ctx, align256((8 + max_rows * 3) * 4)),
            h_ple_rows: PinnedStage::alloc(ctx, align256(max_rows * ple_heads * 4)),
            h_ple_bf16: PinnedStage::alloc(ctx, align256(max_rows * pe_dim * 2)),
            h_mtp_stage: PinnedStage::alloc(ctx, 64),
            h_row_slot: PinnedStage::alloc(ctx, align256(max_rows.max(1) * 4)),
            h_row_pos: PinnedStage::alloc(ctx, align256(max_rows.max(1) * 4)),
            tmp_ple_rows: Vec::with_capacity(max_rows * ple_heads),
            _d_phase_pool: d_phase_pool,
            _d_idx_exp_pool: d_idx_exp_pool,
            d_tokens: alloc(max_rows * 4)?,
            d_frame: alloc((8 + max_rows * 3) * 4)?,
            d_res_hc: alloc(max_rows * hc_dim * 4)?,
            d_ple_rows: alloc(max_rows * ple_heads * 4)?,
            d_ple_emb_bf16: alloc(max_rows * pe_dim * 2)?,
            d_ple_q8: alloc(ple_blk_rows * pe_dim)?,
            d_ple_ds: alloc(ple_blk_rows * (pe_dim / 16).max(1) * 8)?,
            d_ple_key: mk(r_ple_key),
            d_ple_val: mk(r_ple_val),
            d_ple_gated: mk(r_ple_gated),
            d_ple_normed: mk(r_ple_normed),
            d_xn_f32: alloc(max_rows * hc_dim * 4)?,
            d_xn_bf16: alloc(if need_xn_bf16 { max_rows * hc_dim * 2 } else { 16 })?,
            d_xn_q8: alloc(max_rows * hc_dim)?,
            d_xn_ds: alloc(max_rows * (hc_dim / 16) * 8)?,
            d_lo_inj: alloc((max_rows * (lr + hc)).max(4 * (lr + hc)) * 4)?,
            d_inject_w: alloc(max_rows * hc * 4)?,
            d_lo_bf16: alloc(max_rows * lr * 2)?,
            d_lo_q8: alloc(max_rows * lr)?,
            d_lo_ds: alloc(max_rows * (lr / 16).max(1) * 8)?,
            d_hc_gate: mk(r_hc_gate),
            d_cur_f32: alloc(max_rows * e * 4)?,
            d_cur_bf16: alloc(max_rows * e * 2)?,
            d_cur_q8: alloc(max_rows * e)?,
            d_cur_ds: alloc(max_rows * (e / 16) * 8)?,
            d_qkvz: mk(r_qkvz),
            d_ba: alloc(max_rows * 2 * nv * 4)?,
            d_qkv_silu: mk(r_qkv_silu),
            d_gb: alloc(max_rows * 2 * nv * 4)?,
            d_delta_out: alloc(max_rows * val_dim * 4)?,
            d_attn_bf16: alloc(attn_dim_max * 2)?,
            d_attn_q8: alloc(attn_dim_max)?,
            d_attn_ds: alloc((attn_dim_max / 16).max(1) * 8)?,
            d_attn_out: alloc(max_rows * e * 4)?,
            d_q_gate: mk(r_q_gate),
            d_k_in: mk(r_k_in),
            d_v_in: mk(r_v_in),
            d_q_buf: mk(r_q_buf),
            d_gate_buf: mk(r_gate_buf),
            d_idx_q: mk(r_idx_q),
            d_idx_k: mk(r_idx_k),
            d_idx_scores,
            d_idx_sel: mk(r_idx_sel),
            d_part_o: alloc(part_o_elems * 4)?,
            d_part_ml: alloc(part_ml_elems * 8)?,
            d_router: mk(r_router),
            d_exp_ids: mk(r_exp_ids),
            d_exp_wts: mk(r_exp_wts),
            d_eoff,
            d_dst2src: mk(r_dst2src),
            d_mid_q8: mk(r_mid_q8),
            d_mid_ds: mk(r_mid_ds),
            d_exp_partials,
            d_sh_gate: mk(r_sh_gate),
            d_sh_up: mk(r_sh_up),
            d_sh_bf16: mk(r_sh_bf16),
            d_sh_q8: mk(r_sh_q8),
            d_sh_ds: mk(r_sh_ds),
            d_sh_down: mk(r_sh_down),
            d_moe_bf16_part: alloc(max_rows * e * 2)?,
            d_logits: alloc(logits_elems * 4)?,
            d_am_vals: alloc((max_logit_rows * 64).max(2048) * 4)?,
            d_am_idxs: alloc(max_logit_rows * 64 * 4)?,
            d_argmax: alloc(max_logit_rows.max(8) * 4)?,
            b_row_slot: alloc(max_rows.max(1) * 4)?,
            b_row_pos: alloc(max_rows.max(1) * 4)?,
            d_q6kp_xabs: alloc(16 * (e / 16).max(1) * 4)?,
            d_q6kp_meta: alloc(16 * 32)?,
            d_sample_cfg: alloc(64)?,
            d_row_sample_temps: alloc(max_logit_rows * 16)?,
            d_row_sample_seeds: alloc(max_logit_rows * 8)?,
            d_mtp_tok: alloc(32)?,
            d_mtp_frame: alloc(128)?,
            d_mtp_tok_emb: alloc(e * 4)?,
            d_mtp_h_in: alloc(hc_dim * 4)?,
            d_mtp_eh_bf16: alloc(hc * 2 * e * 2)?,
            d_mtp_eh_q8: alloc(hc * 2 * e)?,
            d_mtp_eh_ds: alloc(hc * (2 * e / 16) * 8)?,
            d_mtp_hc_out: alloc(hc_dim * 4)?,
            d_mtp_argmax: alloc(64)?,
        })
    }
}

const Q4_HOST_KV_PAGE_TOKS: usize = 4096;

enum Q4AnchorStorage {
    Vram {
        d_gdn: DeviceBuffer,
        d_gconv: DeviceBuffer,
        d_pconv: DeviceBuffer,
        d_mtp_h: DeviceBuffer,
        d_idx_tail: DeviceBuffer,
    },
    /// Contiguous pinned host spill slot `[gdn | gconv | pconv | mtp_h | idx_tail]`,
    /// allocated lazily on first save so idle conversations pin 0 host bytes.
    Host {
        buf: Option<HostMappedBuffer>,
    },
}

struct Q4PrefixSlot {
    storage: Q4AnchorStorage,
    tail_base_slot: u32,
    df_kv_copy: Option<crate::dflash::DFlashKvSnapshot>,
}

fn dflash_head_slice_range(
    vocab_offset: usize,
    local_vocab: usize,
    full_vocab: usize,
    is_tp: bool,
) -> (usize, usize) {
    if is_tp {
        (vocab_offset, local_vocab)
    } else {
        (0, full_vocab)
    }
}

/// DFS-ordered draft tree for tree verification (`parent[i] < i`, root `-1`).
#[derive(Clone, Debug)]
pub struct TreeFrame {
    pub tokens: Vec<u32>,
    pub parent: [i32; 16],
    pub depth: [u32; 16],
    pub anc_mask: [u32; 16],
    pub save_mask: u32,
}

impl TreeFrame {
    pub fn new(tokens: &[u32]) -> Self {
        let mut t = TreeFrame { tokens: tokens.to_vec(), parent: [-1; 16], depth: [0; 16], anc_mask: [0; 16], save_mask: 0 };
        t.parent[0] = -1;
        t.anc_mask[0] = 1;
        t
    }
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
    pub fn max_depth(&self) -> usize {
        (0..self.len()).map(|i| self.depth[i] as usize).max().unwrap_or(0)
    }
    pub fn from_draft_tree(d: &crate::draft_tree::DraftTree) -> Self {
        TreeFrame { tokens: d.tokens.clone(), parent: d.parent, depth: d.depth, anc_mask: d.anc_mask, save_mask: d.save_mask }
    }
}

/// Per-node rows saved during a tree verify for the commit-time replay (works with or without a drafter).
struct TreeReplay {
    qkvz: DeviceBuffer,     // [n_gdn][16][qkvz_row_bytes]
    ba: DeviceBuffer,       // [n_gdn][16][ba_row_bytes]
    ple_norm: DeviceBuffer, // [16][hc_dim] f32
    idx_k: DeviceBuffer,     // [n_qsa][16][idx_hd] f32
    path: DeviceBuffer,     // i32[16]
    qkvz_row_bytes: usize,
    ba_row_bytes: usize,
}

/// Greedy acceptance walk over a verified tree: from the anchor, follow the child whose token equals the
/// target's argmax at the current node; the argmax at the last visited node is emitted as the bonus token.
/// Returns `(path, accepted)`: `path` = visited node indices (tokens with verified KV rows, `path[0] == 0`),
/// `accepted` = emitted tokens (`path.len() + 1`, the last being the bonus).
pub fn accept_tree_path(tree: &TreeFrame, preds: &[u32]) -> (Vec<usize>, Vec<u32>) {
    let n = tree.len();
    assert_eq!(preds.len(), n, "preds must cover every node");
    let mut path = vec![0usize];
    let mut accepted = vec![tree.tokens[0]];
    let mut cur = 0usize;
    loop {
        let want = preds[cur];
        let child = (cur + 1..n).find(|&c| tree.parent[c] == cur as i32 && tree.tokens[c] == want);
        accepted.push(want);
        match child {
            Some(c) => {
                path.push(c);
                cur = c;
            }
            None => return (path, accepted),
        }
    }
}

struct Q4DFlashState {
    dflash: Option<crate::dflash::DFlashCuda>,
    dflash_w_out: Option<QscLinear>,
    max_b: usize,
    d_logits: DeviceBuffer,
    d_am_vals: DeviceBuffer,
    d_am_idxs: DeviceBuffer,
    d_argmax: DeviceBuffer,
    d_replay_qkvz: DeviceBuffer,
    d_replay_ba: DeviceBuffer,
    d_replay_ple_norm: DeviceBuffer,
    qkvz_row_bytes: usize,
    ba_row_bytes: usize,
    verify_warmed_mask: u32,
    verify_graphs: std::collections::HashMap<usize, GraphExec>,
    verify_tree_warmed_mask: u32,
    verify_tree_graphs: std::collections::HashMap<usize, GraphExec>,
    verify_sample_warmed_mask: u32,
    verify_sample_graphs: std::collections::HashMap<usize, GraphExec>,
    sample_candidates: Option<(DeviceBuffer, DeviceBuffer)>,
}

/// 4096-token grow-on-demand pinned host KV bank (`trunk_kv | mtp_kv | idx_pool`).
/// Keeps live GPU KV flat and contiguous (`0` kernel or CUDA-Graph changes) while
/// giving multi-session isolation, branching, and pinned base survival at `0` extra VRAM.
struct Q4HostKvBank {
    pages: Vec<HostMappedBuffer>,
}

// Allocated once, only for explicitly enabled/eligible TP1 engines. Fixed 16-row
// capacity matches sample_logits_rows_gpu; no mutable-self or lazy allocations.
struct Tp1SampleCompact {
    partial: DeviceBuffer, // [16, 64 * 128] words
    packet: DeviceBuffer,  // [16, 128] words: 64 floats + 64 original u32 IDs
    flags: DeviceBuffer,   // [16, 64] u32, overwritten by every first-pass CTA
}

pub struct Qwen4Cuda {
    pub dev: Device,
    pub sm: Sm,
    pub ctx: Context,
    pub stream: Stream,
    stream_aux: Stream,
    ple_stream: Stream,
    ev_fork: Event,
    ev_join: Event,
    ev_stage_dma: Event,
    ev_mtp_dma: Event,
    stage_dma_pending: bool,
    mtp_dma_pending: bool,
    pub kernels: Kernels,
    pub full_cfg: Qwen4CudaConfig,
    pub local_cfg: Qwen4CudaConfig,
    pub ctx_cap: usize,
    pub chunk: usize,
    pub batch_m: usize,
    pub qsa_split_k: usize,
    pub ext_m: usize,
    can_m4: bool,
    pub kv_q8: bool,
    pub has_mtp: bool,
    pub last_prefix_hit: usize,
    pub ple_io_secs: f64,
    weights: Qwen4Weights,
    moe_stream: Option<std::sync::Mutex<crate::moe_stream::CudaMoeStreamer>>,
    ple: Option<CudaPleStore>,
    scratch: Q4Scratch,
    tp1_sample_compact: Option<Tp1SampleCompact>,
    tp1_exact_q5_m8: bool,
    tp1_exact_hc_m8: bool,
    tp_ep: Option<TpRankEndpoints>,
    pub pp: PpStageSpec,
    // Persistent recurrent & KV caches
    gdn_fp16: bool,
    n_state_slots: usize,
    live_slot: usize,
    mrope_delta: i32,
    d_gdn_state: DeviceBuffer,
    gdn_state_bytes: usize,
    d_gdn_conv: DeviceBuffer,
    gdn_conv_bytes: usize,
    d_ple_conv: DeviceBuffer,
    ple_conv_bytes: usize,
    d_kv_cache: KvBuf,
    d_mtp_kv_cache: Option<KvBuf>,
    d_kv_stage: Option<DeviceBuffer>,
    kv_stage_tok_cap: usize,
    host_kv_enabled: bool,
    host_kv_bytes: usize,
    d_idx_raw: DeviceBuffer,
    d_idx_pool: DeviceBuffer,
    n_gdn_local: usize,
    n_qsa_trunk: usize,
    n_qsa_total: usize,
    kv_tok_bytes: usize,
    mtp_kv_tok_bytes: usize,
    // Two-tier prefix cache (hot VRAM + pinned host RAM spill & KV banks) & token history
    prefix_index: prefix_cache::PrefixCacheIndex,
    prefix_slots: Vec<Q4PrefixSlot>,
    host_kv_banks: Vec<Q4HostKvBank>,
    host_bank_max_tokens: usize,
    prompt_hints: prefix_cache::PromptHints,
    /// Set while an ephemeral prefill (a one-off `/v1/decisions` payload or a primed shared prefix)
    /// must not emit interior (periodic) anchors that would evict chat anchors.
    suppress_interior_anchors: AtomicBool,
    last_prefix_report: prefix_cache::PrefixReport,
    /// `serve --kv-snapshot <file>`: dump the live conversation at shutdown, reload it at startup.
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
    tok_hist: Vec<u32>,
    /// Batched `--slots N` decode arena; `None` on the single-slot path.
    batch: Option<crate::qwen4_slots::BatchArena>,
    /// Tokens reused from the batched slot's prefix snapshot on the most recent `prefill_slot`.
    last_batch_prefix_hit: usize,
    /// Per-slot cached prefix lengths reused by the most recent `prefill_ragged_slots` call.
    last_batch_prefix_hits: Vec<usize>,
    /// Request slot whose state the next single-sequence launch (prefill) addresses; `None` = the single-slot arena.
    active_slot: Option<usize>,
    /// Rows every `[max_m, …]` scratch buffer holds (`max(chunk, ring_m, slots).max(16)`); bounds a batched step.
    scratch_rows: usize,
    /// Rows the head / sampling scratch holds (`scratch_row_caps(..).0`).
    max_logit_rows: usize,
    /// `[16, n_v_heads, 128, 128]` GDN branch-point scratch for tree verification (lazy).
    tree_scratch: Option<DeviceBuffer>,
    /// Per-node replay rows saved by the last tree verify (lazy).
    tree_replay: Option<TreeReplay>,
    mtp_kv_len: usize,
    // Optional external GGUF DFlash / DFlash 2 block drafter (`0 MiB` when None!)
    dflash: Option<Q4DFlashState>,
    // Captured CUDA Graphs
    graph_m1: Option<GraphExec>,
    graph_m1_sample: [Option<GraphExec>; 2],
    graph_batch: Option<GraphExec>,
    graph_batch_m2: Option<GraphExec>,
    graph_batch_m3: Option<GraphExec>,
    graph_batch_m4: Option<GraphExec>,
    graph_batch_sample: Option<GraphExec>,
    graph_batch_sample_m2: Option<GraphExec>,
    graph_batch_sample_m3: Option<GraphExec>,
    graph_batch_sample_m4: Option<GraphExec>,
    graph_row_sample_logits: [Option<GraphExec>; 9],
    row_sample_logits_warmed_mask: u32,
    /// Per-batch-size CUDA Graphs for `--slots N` batched decode (`1..=64` rows).
    batch_graphs_greedy: std::collections::HashMap<usize, GraphExec>,
    batch_graphs_trunk: std::collections::HashMap<usize, GraphExec>,
    batch_warmed_greedy: u64,
    batch_warmed_trunk: u64,
    graph_batch_ext: Option<GraphExec>,
    graph_mtp_draft: Option<GraphExec>,
    graph_mtp_draft_k: Option<(usize, GraphExec)>,
    graph_mtp_post: [[[Option<GraphExec>; 4]; 5]; 2],
    graph_mtp_kv: Option<GraphExec>,
    m1_warmed: bool,
    m1_sample_warmed: [bool; 2],
    batch_warmed: bool,
    batch_m2_warmed: bool,
    batch_m3_warmed: bool,
    batch_m4_warmed: bool,
    batch_sample_warmed: bool,
    batch_sample_m2_warmed: bool,
    batch_sample_m3_warmed: bool,
    batch_sample_m4_warmed: bool,
    batch_ext_warmed: bool,
    mtp_draft_warmed: bool,
    mtp_draft_k_warmed: usize,
    mtp_post_warmed: [[[bool; 4]; 5]; 2],
    mtp_kv_warmed: bool,
    suffix: Q4SuffixTable,
    vram_baseline_free: usize,
}

/// On integrated GB10 (`Sm121a`), `cuMemGetInfo` omits reclaimable Linux file cache and numeric
/// cgroup v2 headroom; prefer `Context::memory_for_slots()` when available while preserving raw
/// `cuMemGetInfo` free bytes on discrete GPUs.
pub fn effective_auto_ple_free_bytes(
    is_integrated_sm121: bool,
    cu_free_bytes: usize,
    reclaimable_slot_bytes: Option<usize>,
) -> usize {
    if is_integrated_sm121 {
        reclaimable_slot_bytes.unwrap_or(cu_free_bytes)
    } else {
        cu_free_bytes
    }
}

/// Returns `true` when `TP=1` `PleModePref::Auto` should upload the full shard-2 PLE table into
/// GPU VRAM (zero NVMe `pread` I/O). Requires a 48+ GiB card (`total_vram_bytes >= 40 GiB`) and
/// comfortable free headroom after shard-1 trunk weights, PLE bytes, KV cache (~24 KiB/tok), and
/// a 2 GiB safety margin — protecting 24/32 GiB cards, 512K contexts, and higher-quant (`Q6_K`/`Q8_0`) trunks.
pub fn should_auto_vram_ple_tp1(
    total_vram_bytes: usize,
    free_vram_bytes: usize,
    trunk_bytes: u64,
    ple_file_bytes: u64,
    ctx_len: usize,
) -> bool {
    const GIB: u64 = 1u64 << 30;
    if (total_vram_bytes as u64) < 40 * GIB || ple_file_bytes == 0 {
        return false;
    }
    let trunk_est = trunk_bytes.max(22 * GIB);
    let margin = 2 * GIB;
    let kv_est_bytes = (ctx_len as u64).saturating_mul(24_576);
    let req = trunk_est
        .saturating_add(margin)
        .saturating_add(ple_file_bytes)
        .saturating_add(kv_est_bytes);
    (free_vram_bytes as u64) >= req
}

/// Auto-enable `VramSharded` PLE at `TP=2` or `TP=4` only when each card safely fits sharded trunk + sharded PLE + KV + scratch.
pub fn should_auto_vram_ple_tp(
    tp_size: usize,
    free_min_bytes: usize,
    sharded_trunk_bytes: u64,
    replicated_trunk_bytes: u64,
    ple_file_bytes: u64,
    ctx_len: usize,
) -> bool {
    const GIB: u64 = 1u64 << 30;
    let tp = tp_size.max(1) as u64;
    if tp < 2 || ple_file_bytes == 0 || free_min_bytes == 0 {
        return false;
    }
    let trunk_per_card = sharded_trunk_bytes.div_ceil(tp).saturating_add(replicated_trunk_bytes);
    let ple_per_card = ple_file_bytes.div_ceil(tp);
    // Q8_0 KV at TP=2/4 (1 KV head/card x (10 QSA + 1 sharded MTP) + indexer pool) ~ 13.5 KiB/tok, plus scratch/driver headroom.
    let kv_est_bytes = (ctx_len as u64).saturating_mul(14_336);
    let margin = if (free_min_bytes as u64) < 20 * GIB { 1536u64 << 20 } else { 2 * GIB };
    let req = trunk_per_card
        .saturating_add(ple_per_card)
        .saturating_add(kv_est_bytes)
        .saturating_add(margin);
    (free_min_bytes as u64) >= req
}

/// Auto-enable `VramSharded` PLE at `TP=2` only when each card safely fits sharded trunk + sharded PLE + KV + scratch.
/// Unlocks VRAM PLE on dual 16 GiB RTX 5060 Ti for compact trunks (e.g. `IQ2_S`/`IQ3_XXS` + `IQ4_NL` PLE) while
/// protecting 16/24 GiB cards from OOM on larger trunks (`IQ4_XS` on 16 GiB) or `BF16`/`Q8_0` PLE tables!
pub fn should_auto_vram_ple_tp2(
    free_min_bytes: usize,
    sharded_trunk_bytes: u64,
    replicated_trunk_bytes: u64,
    ple_file_bytes: u64,
    ctx_len: usize,
) -> bool {
    should_auto_vram_ple_tp(2, free_min_bytes, sharded_trunk_bytes, replicated_trunk_bytes, ple_file_bytes, ctx_len)
}

pub fn should_auto_vram_ple_tp4(
    free_min_bytes: usize,
    sharded_trunk_bytes: u64,
    replicated_trunk_bytes: u64,
    ple_file_bytes: u64,
    ctx_len: usize,
) -> bool {
    should_auto_vram_ple_tp(4, free_min_bytes, sharded_trunk_bytes, replicated_trunk_bytes, ple_file_bytes, ctx_len)
}

/// Auto-enable `VramSharded` PLE across a hybrid `PP × TP` cluster only when every card safely fits its share of
/// the trunk, the PLE table, the stage's QSA KV and 1.5 GiB of scratch/CUDA-context headroom.
/// Protects 24 GiB RTX 3090 pairs (`Q8_0`/`Q6_K` trunks + `Q8_0` PLE -> `HostPread`), while 4× RTX 3090
/// `--pp 2 --tp 2` with a `Q8_0` trunk (`~10.6 GiB`/card) + `Q8_0` PLE (`~5.1 GiB`/card) fits and stays VRAM-resident.
pub fn should_auto_vram_ple_pp(
    min_free_bytes: usize,
    per_card_trunk_bytes: u64,
    ple_file_bytes: u64,
    kv_per_card_bytes: u64,
    world_size: usize,
) -> bool {
    if ple_file_bytes == 0 || min_free_bytes == 0 || world_size == 0 {
        return false;
    }
    let headroom = 1536u64 << 20;
    let req = per_card_trunk_bytes
        .saturating_add(ple_file_bytes / world_size as u64)
        .saturating_add(kv_per_card_bytes)
        .saturating_add(headroom);
    (min_free_bytes as u64) >= req
}

fn qwen4_trunk_vram_split(g: &Gguf, cfg: &Qwen4CudaConfig) -> (u64, u64) {
    let n_trunk = cfg.n_layer();
    let mtp_pfx = format!("blk.{n_trunk}.");
    let mut sharded = 0u64;
    let mut replicated = 0u64;
    for t in &g.tensors {
        if t.name == "token_embd.weight" || t.name.starts_with("per_layer_token_embd.") {
            continue;
        }
        let is_mtp = t.name.starts_with(&mtp_pfx);
        let is_sharded = !is_mtp
            && (t.name == "output.weight"
                || t.name.ends_with("attn_qkv_gate.weight")
                || t.name.ends_with("ssm_beta_alpha.weight")
                || t.name.ends_with("ssm_out.weight")
                || t.name.ends_with("attn_q.weight")
                || t.name.ends_with("attn_k.weight")
                || t.name.ends_with("attn_v.weight")
                || t.name.ends_with("attn_output.weight")
                || t.name.ends_with("ffn_gate_exps.weight")
                || t.name.ends_with("ffn_up_exps.weight")
                || t.name.ends_with("ffn_down_exps.weight")
                || t.name.ends_with("ffn_gate_shexp.weight")
                || t.name.ends_with("ffn_up_shexp.weight")
                || t.name.ends_with("ffn_down_shexp.weight"));
        if is_sharded {
            sharded = sharded.saturating_add(t.nbytes);
        } else {
            replicated = replicated.saturating_add(t.nbytes);
        }
    }
    (sharded, replicated)
}

impl Qwen4Cuda {
    fn open_ext_mtp(model_path: &Path, full_cfg: &Qwen4CudaConfig, sc: &Sidecar, load_mtp: bool) -> Result<Option<(Gguf, Sidecar)>> {
        if !load_mtp {
            return Ok(None);
        }
        let n_layer = full_cfg.n_layer() as usize;
        if full_cfg.nextn_layers > 0 && sc.tensor(&format!("blk.{n_layer}.nextn.eh_proj.weight")).is_some() {
            return Ok(None);
        }
        let Some(mtp_path) = discover_external_mtp_path(model_path) else {
            return Ok(None);
        };
        let mg = Gguf::open(&mtp_path)?;
        let msc_path = mtp_path.with_extension("qsc");
        let msc = match Sidecar::open(&msc_path) {
            Ok(s) if !s.needs_rebuild(&mg) => s,
            _ => {
                sidecar::build(&mg, &msc_path, 4096)?;
                Sidecar::open(&msc_path)?
            }
        };
        Ok(Some((mg, msc)))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_on_device(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        load_mtp: bool,
    ) -> Result<Self> {
        Self::open_on_device_with_slots(dev, g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp, 1)
    }

    /// [`Self::open_on_device`] with `--slots N` batched decode (`N > 1` allocates the batched arena;
    /// rejected configurations are load errors, see `qwen4_slots::batch_slots_policy`).
    #[allow(clippy::too_many_arguments)]
    pub fn open_on_device_with_slots(
        dev: Device,
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        load_mtp: bool,
        slots: usize,
    ) -> Result<Self> {
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let (free_before, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let eff_free_before = effective_auto_ple_free_bytes(
            sm == Sm::Sm121a && dev.is_integrated().unwrap_or(false),
            free_before,
            ctx.memory_for_slots().ok(),
        );
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;
        let full_cfg = Qwen4CudaConfig::from_gguf(g)?;
        let ext_mtp_owned = Self::open_ext_mtp(&g.path, &full_cfg, sc, load_mtp)?;
        let ext_mtp = ext_mtp_owned.as_ref().map(|(mg, msc)| (mg, msc));

        let ple_file = Self::resolve_ple_path(g, &full_cfg, ple_path)?;
        let trunk_bytes: u64 = g
            .tensors
            .iter()
            .filter(|t| t.name != "token_embd.weight")
            .map(|t| t.nbytes)
            .sum();
        let is_moe_streaming = !sc.bundles().is_empty();
        let use_vram_ple = match (ple_file.as_ref(), ple_pref) {
            (Some(_), PleModePref::GpuVram) => true,
            (Some(p), PleModePref::Auto) if !is_moe_streaming => {
                let ple_bytes = std::fs::metadata(p).map(|m| m.len()).unwrap_or(0);
                should_auto_vram_ple_tp1(total_vram, eff_free_before, trunk_bytes, ple_bytes, ctx_len)
            }
            _ => false,
        };
        let ple = match ple_file {
            Some(ref p) if use_vram_ple => Some(CudaPleStore::upload_vram_shard(&ctx, p, &full_cfg, 0, 1)?),
            Some(ref p) => Some(CudaPleStore::open_host(p)?),
            None => None,
        };

        let weights = Qwen4Weights::load(&ctx, g, sc, &full_cfg, &full_cfg, None, 0, 1, false, load_mtp, ext_mtp)?;
        let unique_pinned_embed_bytes = sum_unique_host_mapped_bytes([&weights.embed_w]);
        let per_rank_host_budget =
            crate::runtime::host_prefix_cache_budget_bytes_net(1, unique_pinned_embed_bytes);
        let per_rank_host_kv_budget = host_kv_budget_bytes_net(1, unique_pinned_embed_bytes);
        let pp = PpStageSpec::single(full_cfg.n_layer() as usize);
        let mut q4 = Self::finish_open(
            dev,
            sm,
            ctx,
            stream,
            kernels,
            full_cfg.clone(),
            full_cfg,
            weights,
            ple,
            ctx_len,
            chunk,
            batch_m,
            None,
            pp,
            free_before,
            total_vram,
            per_rank_host_budget,
            None,
            per_rank_host_kv_budget,
            HostKvMode::from_env(),
            slots,
            is_moe_streaming,
        )?;
        q4.kv_snapshot = kv_snapshot::env_path(&g.path);
        if is_moe_streaming {
            let ms = crate::moe_stream::CudaMoeStreamer::new(&q4.ctx, &q4.dev, &q4.kernels, &q4.stream, g, sc)?;
            q4.moe_stream = Some(std::sync::Mutex::new(ms));
        }
        Ok(q4)
    }

    /// Computes cluster-uniform `TP=2` parameters on Rank 0 before connecting to Rank 1 so both
    /// nodes construct bit-identical RDMA ring capacities, PLE placement, KV precision, and
    /// prefix-cache geometry.
    #[allow(clippy::too_many_arguments)]
    pub fn plan_cluster_tp2_params(
        g: &Gguf,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        dev: Device,
    ) -> Result<Q4ClusterPlan> {
        let full_cfg = Qwen4CudaConfig::from_gguf(g)?;
        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let (raw_free, total) = ctx.mem_info().unwrap_or((0, 0));
        let is_integrated = sm == Sm::Sm121a && dev.is_integrated().unwrap_or(false);
        let eff_free = effective_auto_ple_free_bytes(is_integrated, raw_free, ctx.memory_for_slots().ok());

        let max_ch = if total >= 20 * (1usize << 30) { 2048 } else { 1024 };
        let eff_chunk = chunk.clamp(16, max_ch);
        let max_rows = eff_chunk.max(batch_m.max(1));
        let slot_stride_elems = max_rows * full_cfg.hc_dim().max(full_cfg.n_embd) as usize;
        let syncs_per_step = ((2 + 2 * full_cfg.n_layer() as usize + 8) as i32)
            .max(TP2_DEFAULT_SYNCS_PER_STEP);

        let ple_file = Self::resolve_ple_path(g, &full_cfg, ple_path)?;
        let can_shard_ple = ple_file.is_some()
            && full_cfg.ple_n_heads > 0
            && full_cfg.ple_n_heads % 2 == 0
            && full_cfg.ple_emb_dim() % 64 == 0;
        let (sharded_trunk_bytes, replicated_trunk_bytes) = qwen4_trunk_vram_split(g, &full_cfg);
        let ple_file_bytes = ple_file
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);
        let want_vram_ple = match ple_pref {
            PleModePref::GpuVram => can_shard_ple,
            PleModePref::CpuPread => false,
            PleModePref::Auto => {
                can_shard_ple
                    && should_auto_vram_ple_tp2(
                        eff_free,
                        sharded_trunk_bytes,
                        replicated_trunk_bytes,
                        ple_file_bytes,
                        ctx_len,
                    )
            }
        };
        let resolved_ple_pref = if want_vram_ple {
            PleModePref::GpuVram
        } else {
            PleModePref::CpuPread
        };
        let ctx_aligned = ctx_len.next_multiple_of(32).max(64);
        let kv_q8 = match std::env::var("QWEN4_KV_Q8").ok().as_deref() {
            Some("1") | Some("true") => true,
            Some("0") | Some("false") => false,
            _ => default_qwen4_kv_q8(total, ctx_aligned),
        };
        let embed_bytes = (full_cfg.vocab_size as usize) * (full_cfg.n_embd as usize) * 2;
        let per_rank_host_budget =
            crate::runtime::host_prefix_cache_budget_bytes_net(1, embed_bytes);

        Ok(Q4ClusterPlan {
            eff_chunk,
            slot_stride_elems,
            syncs_per_step,
            ple_file,
            resolved_ple_pref,
            kv_q8,
            cluster_total_vram: total,
            per_rank_host_budget,
        })
    }

    /// Open a single rank (`tp_ep.rank ∈ {0, 1}`) of a two-node RDMA `TP=2` Qwen4 engine on `dev`.
    ///
    /// Automatically builds or opens `<gguf>.qsc` (4096-byte aligned), shards trunk + MTP +
    /// `VramSharded` PLE for `tp_ep.rank`, and applies cluster-uniform `chunk` / `kv_q8` /
    /// prefix-cache geometry so Rank 0 and Rank 1 stay strictly lockstepped.
    #[allow(clippy::too_many_arguments)]
    pub fn open_single_tp_rank(
        gguf_path: &Path,
        ple_path: Option<&Path>,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        load_mtp: bool,
        kv_q8: Option<bool>,
        ple_pref: PleModePref,
        cluster_total_vram: Option<usize>,
        per_rank_host_budget: Option<usize>,
        dev: Device,
        tp_ep: TpRankEndpoints,
    ) -> Result<Self> {
        let g = Gguf::open(gguf_path)
            .with_context(|| format!("open Qwen4 GGUF {}", gguf_path.display()))?;
        let sc_path = gguf_path.with_extension("qsc");
        let sc_stale = match Sidecar::open(&sc_path) {
            Ok(s) => s.needs_rebuild(&g) || s.header().align < 4096,
            Err(_) => true,
        };
        if sc_stale {
            sidecar::build(&g, &sc_path, 4096)
                .with_context(|| format!("build Qwen4 sidecar {}", sc_path.display()))?;
        }
        let sc = Sidecar::open(&sc_path)
            .with_context(|| format!("open Qwen4 sidecar {}", sc_path.display()))?;

        let tp_size = tp_ep.n_ranks as usize;
        ensure!(
            tp_size == 2 && tp_ep.rank < 2,
            "open_single_tp_rank expects TP=2 rank 0 or 1 (got rank={} n_ranks={})",
            tp_ep.rank,
            tp_size
        );
        let full_cfg = Qwen4CudaConfig::from_gguf(&g)?;
        let local_cfg = full_cfg.sharded(tp_size)?;
        let ext_mtp_owned = Self::open_ext_mtp(&g.path, &full_cfg, &sc, load_mtp)?;
        let ext_mtp = ext_mtp_owned.as_ref().map(|(mg, msc)| (mg, msc));

        let sm = Sm::from_cc(dev.compute_capability()?);
        let ctx = Context::primary(&dev)?;
        let (free_before, total_vram) = ctx.mem_info().unwrap_or((0, 0));
        let is_integrated = sm == Sm::Sm121a && dev.is_integrated().unwrap_or(false);
        let eff_free_before =
            effective_auto_ple_free_bytes(is_integrated, free_before, ctx.memory_for_slots().ok());
        let stream = Stream::new(&ctx, 0)?;
        let kernels = Kernels::load_auto(&ctx, sm)?;

        let ple_file = Self::resolve_ple_path(&g, &full_cfg, ple_path)?;
        let can_shard_ple = ple_file.is_some()
            && full_cfg.ple_n_heads > 0
            && full_cfg.ple_n_heads % 2 == 0
            && full_cfg.ple_emb_dim() % 64 == 0;
        let (sharded_trunk_bytes, replicated_trunk_bytes) = qwen4_trunk_vram_split(&g, &full_cfg);
        let ple_file_bytes = ple_file
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);
        let want_vram_ple = match ple_pref {
            PleModePref::GpuVram => can_shard_ple,
            PleModePref::CpuPread => false,
            PleModePref::Auto => {
                can_shard_ple
                    && should_auto_vram_ple_tp2(
                        eff_free_before,
                        sharded_trunk_bytes,
                        replicated_trunk_bytes,
                        ple_file_bytes,
                        ctx_len,
                    )
            }
        };

        let emb_bf = gguf_2d_bf16(&g, "token_embd.weight")?;
        let embed_buf = MemBuffer::upload_host_mapped_or_device(&ctx, &emb_bf)?;
        let w = Qwen4Weights::load(
            &ctx,
            &g,
            &sc,
            &full_cfg,
            &local_cfg,
            Some(&embed_buf),
            tp_ep.rank,
            tp_size,
            want_vram_ple,
            load_mtp,
            ext_mtp,
        )?;
        let ple = match (&ple_file, want_vram_ple) {
            (Some(p), true) => Some(CudaPleStore::upload_vram_shard(
                &ctx, p, &full_cfg, tp_ep.rank, tp_size,
            )?),
            (Some(p), false) => Some(CudaPleStore::open_host(p)?),
            (None, _) => None,
        };

        let unique_pinned_embed_bytes = sum_unique_host_mapped_bytes([&w.embed_w]);
        let host_budget = per_rank_host_budget.unwrap_or_else(|| {
            crate::runtime::host_prefix_cache_budget_bytes_net(1, unique_pinned_embed_bytes)
        });
        let host_kv_budget = host_kv_budget_bytes_net(1, unique_pinned_embed_bytes);
        let host_kv_mode = HostKvMode::from_env();
        let pp = PpStageSpec::single(full_cfg.n_layer() as usize);

        Self::finish_open_ex(
            dev,
            sm,
            ctx,
            stream,
            kernels,
            full_cfg,
            local_cfg,
            w,
            ple,
            ctx_len,
            chunk,
            batch_m,
            Some(tp_ep),
            pp,
            free_before,
            cluster_total_vram.unwrap_or(total_vram),
            host_budget,
            None,
            host_kv_budget,
            host_kv_mode,
            1,
            false,
            kv_q8,
            true,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_tp2(
        devices: [Device; 2],
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        load_mtp: bool,
    ) -> Result<(Self, Self, Arc<Tp2Comm>)> {
        Self::open_tp2_with_slots(devices, g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_tp2_with_slots(
        devices: [Device; 2],
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        load_mtp: bool,
        n_slots: usize,
    ) -> Result<(Self, Self, Arc<Tp2Comm>)> {
        let full_cfg = Qwen4CudaConfig::from_gguf(g)?;
        let n_slots = batch_slots_policy(n_slots, 2, 1, false, false, false, full_cfg.d_state as usize)?;
        let local_cfg = full_cfg.sharded(2)?;
        let ext_mtp_owned = Self::open_ext_mtp(&g.path, &full_cfg, sc, load_mtp)?;
        let ext_mtp = ext_mtp_owned.as_ref().map(|(mg, msc)| (mg, msc));
        let sm0 = Sm::from_cc(devices[0].compute_capability()?);
        let sm1 = Sm::from_cc(devices[1].compute_capability()?);
        let ctx0 = Context::primary(&devices[0])?;
        let ctx1 = Context::primary(&devices[1])?;
        let (free0_before, total0) = ctx0.mem_info().unwrap_or((0, 0));
        let (free1_before, total1) = ctx1.mem_info().unwrap_or((0, 0));
        let s0 = Stream::new(&ctx0, 0)?;
        let s1 = Stream::new(&ctx1, 0)?;
        let k0 = Kernels::load_auto(&ctx0, sm0)?;
        let k1 = Kernels::load_auto(&ctx1, sm1)?;

        let max_ch = if total0.min(total1) >= 20 * (1usize << 30) { 2048 } else { 1024 };
        // Prefix-cache geometry must match on both TP ranks, so size it from the smaller card.
        let cluster_total_vram = total0.min(total1);
        let eff_chunk = chunk.clamp(16, max_ch);
        let max_rows = eff_chunk.max(batch_m.max(1)).max(n_slots);
        let syncs_per_step = (2 + 2 * full_cfg.n_layer() as usize + 8) as i32;
        let comm = Arc::new(Tp2Comm::open_auto(
            &ctx0,
            &ctx1,
            &k0,
            &k1,
            max_rows,
            full_cfg.hc_dim().max(full_cfg.n_embd) as usize,
            syncs_per_step.max(TP2_DEFAULT_SYNCS_PER_STEP),
        )?);

        let ple_file = Self::resolve_ple_path(g, &full_cfg, ple_path)?;
        let can_shard_ple = ple_file.is_some()
            && full_cfg.ple_n_heads > 0
            && full_cfg.ple_n_heads % 2 == 0
            && full_cfg.ple_emb_dim() % 64 == 0;
        let (sharded_trunk_bytes, replicated_trunk_bytes) = qwen4_trunk_vram_split(g, &full_cfg);
        let ple_file_bytes = ple_file
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);
        let want_vram_ple = match ple_pref {
            PleModePref::GpuVram => can_shard_ple,
            PleModePref::CpuPread => false,
            PleModePref::Auto => {
                can_shard_ple
                    && should_auto_vram_ple_tp2(
                        free0_before.min(free1_before),
                        sharded_trunk_bytes,
                        replicated_trunk_bytes,
                        ple_file_bytes,
                        ctx_len,
                    )
            }
        };

        if n_slots > 1 {
            batch_slots_policy(n_slots, 2, 1, false, false, ple_file.is_some() && !want_vram_ple, full_cfg.d_state as usize)?;
        }
        let par_tp2 = devices[0].ordinal() != devices[1].ordinal()
            && std::env::var("LUNATIC_PARALLEL_LOAD").ok().as_deref() != Some("0");
        let shared_emb0 = {
            let emb_bf = gguf_2d_bf16(g, "token_embd.weight")?;
            MemBuffer::upload_host_mapped_or_device(&ctx0, &emb_bf)?
        };
        let host_ple = match (&ple_file, want_vram_ple) {
            (Some(p), false) => Some(CudaPleStore::open_host(p)?),
            _ => None,
        };
        let clone_host_ple = |hp: &Option<CudaPleStore>| -> Option<CudaPleStore> {
            match hp {
                Some(CudaPleStore::HostMmap { table }) => Some(CudaPleStore::HostMmap { table: Arc::clone(table) }),
                Some(CudaPleStore::HostPread { table }) => Some(CudaPleStore::HostPread { table: Arc::clone(table) }),
                _ => None,
            }
        };

        let (w0, ple0, w1, ple1) = if par_tp2 && shared_emb0.is_host_mapped() {
            let emb_ref = &shared_emb0;
            let ple_ref = ple_file.as_ref();
            let cfg_ref = &full_cfg;
            let lcfg_ref = &local_cfg;
            let ctx0_ref = &ctx0;
            let ctx1_ref = &ctx1;
            let (res0, res1) = std::thread::scope(|scope| {
                let h0 = scope.spawn(move || -> Result<(Qwen4Weights, Option<CudaPleStore>)> {
                    ctx0_ref.bind()?;
                    let w = Qwen4Weights::load(ctx0_ref, g, sc, cfg_ref, lcfg_ref, Some(emb_ref), 0, 2, want_vram_ple, load_mtp, ext_mtp)?;
                    let p = if want_vram_ple {
                        match ple_ref {
                            Some(pf) => Some(CudaPleStore::upload_vram_shard(ctx0_ref, pf, cfg_ref, 0, 2)?),
                            None => None,
                        }
                    } else {
                        None
                    };
                    Ok((w, p))
                });
                let h1 = scope.spawn(move || -> Result<(Qwen4Weights, Option<CudaPleStore>)> {
                    ctx1_ref.bind()?;
                    let w = Qwen4Weights::load(ctx1_ref, g, sc, cfg_ref, lcfg_ref, Some(emb_ref), 1, 2, want_vram_ple, load_mtp, ext_mtp)?;
                    let p = if want_vram_ple {
                        match ple_ref {
                            Some(pf) => Some(CudaPleStore::upload_vram_shard(ctx1_ref, pf, cfg_ref, 1, 2)?),
                            None => None,
                        }
                    } else {
                        None
                    };
                    Ok((w, p))
                });
                (h0.join().expect("TP2 rank0 load thread"), h1.join().expect("TP2 rank1 load thread"))
            });
            let (w0, vp0) = res0?;
            let (w1, vp1) = res1?;
            let p0 = if want_vram_ple { vp0 } else { clone_host_ple(&host_ple) };
            let p1 = if want_vram_ple { vp1 } else { host_ple };
            (w0, p0, w1, p1)
        } else {
            let w0 = Qwen4Weights::load(&ctx0, g, sc, &full_cfg, &local_cfg, Some(&shared_emb0), 0, 2, want_vram_ple, load_mtp, ext_mtp)?;
            let w1 = Qwen4Weights::load(&ctx1, g, sc, &full_cfg, &local_cfg, Some(&w0.embed_w), 1, 2, want_vram_ple, load_mtp, ext_mtp)?;
            let (ple0, ple1) = if want_vram_ple {
                let p = ple_file.as_ref().unwrap();
                (
                    Some(CudaPleStore::upload_vram_shard(&ctx0, p, &full_cfg, 0, 2)?),
                    Some(CudaPleStore::upload_vram_shard(&ctx1, p, &full_cfg, 1, 2)?),
                )
            } else {
                (clone_host_ple(&host_ple), host_ple)
            };
            (w0, ple0, w1, ple1)
        };

        let unique_pinned_embed_bytes = sum_unique_host_mapped_bytes([&w0.embed_w, &w1.embed_w]);
        let per_rank_host_budget =
            crate::runtime::host_prefix_cache_budget_bytes_net(2, unique_pinned_embed_bytes);
        let per_rank_host_kv_budget = host_kv_budget_bytes_net(2, unique_pinned_embed_bytes);
        let cluster_free_after_w = ctx0
            .mem_info()
            .unwrap_or((0, 0))
            .0
            .min(ctx1.mem_info().unwrap_or((0, 0)).0);
        let host_kv_mode = HostKvMode::from_env();
        let pp = PpStageSpec::single(full_cfg.n_layer() as usize);
        let r0 = Self::finish_open(
            devices[0],
            sm0,
            ctx0,
            s0,
            k0,
            full_cfg.clone(),
            local_cfg.clone(),
            w0,
            ple0,
            ctx_len,
            eff_chunk,
            batch_m,
            Some(comm.endpoints[0].clone()),
            pp.clone(),
            free0_before,
            cluster_total_vram,
            per_rank_host_budget,
            Some(cluster_free_after_w),
            per_rank_host_kv_budget,
            host_kv_mode,
            n_slots,
            false,
        )?;
        let r1 = Self::finish_open(
            devices[1],
            sm1,
            ctx1,
            s1,
            k1,
            full_cfg,
            local_cfg,
            w1,
            ple1,
            ctx_len,
            eff_chunk,
            batch_m,
            Some(comm.endpoints[1].clone()),
            pp,
            free1_before,
            cluster_total_vram,
            per_rank_host_budget,
            Some(cluster_free_after_w),
            per_rank_host_kv_budget,
            host_kv_mode,
            n_slots,
            false,
        )?;
        Ok((r0, r1, comm))
    }

    /// Open a native 4-GPU Tensor-Parallel (`--tp 4`) Qwen4 engine over PCIe (`Tp4Comm`, zero NCCL, zero cuBLAS):
    /// - Shards all 40 trunk layers, `blk.40` MTP, `output.weight`, and `VramSharded` 20.5B PLE 4-way across all 4 GPUs!
    #[allow(clippy::too_many_arguments)]
    pub fn open_tp4(
        devices: [Device; 4],
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        load_mtp: bool,
    ) -> Result<([Self; 4], Arc<Tp4Comm>)> {
        Self::open_tp4_with_slots(devices, g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp, 1)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn open_tp4_with_slots(
        devices: [Device; 4],
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        load_mtp: bool,
        n_slots: usize,
    ) -> Result<([Self; 4], Arc<Tp4Comm>)> {
        let full_cfg = Qwen4CudaConfig::from_gguf(g)?;
        let n_slots = batch_slots_policy(n_slots, 4, 1, false, false, false, full_cfg.d_state as usize)?;
        let local_cfg = full_cfg.sharded(4)?;
        let ext_mtp_owned = Self::open_ext_mtp(&g.path, &full_cfg, sc, load_mtp)?;
        let ext_mtp = ext_mtp_owned.as_ref().map(|(mg, msc)| (mg, msc));

        let mut sms = Vec::with_capacity(4);
        let mut ctxs = Vec::with_capacity(4);
        let mut frees = [0usize; 4];
        let mut min_free = usize::MAX;
        let mut min_total = usize::MAX;
        for (i, d) in devices.iter().enumerate() {
            let sm = Sm::from_cc(d.compute_capability()?);
            let ctx = Context::primary(d)?;
            let (fb, tb) = ctx.mem_info().unwrap_or((0, 0));
            frees[i] = fb;
            min_free = min_free.min(fb);
            min_total = min_total.min(tb);
            sms.push(sm);
            ctxs.push(ctx);
        }

        let max_ch = if min_total >= 20 * (1usize << 30) { 2048 } else { 1024 };
        let eff_chunk = chunk.clamp(16, max_ch);
        let max_rows = eff_chunk.max(batch_m.max(1)).max(n_slots);
        let syncs_per_step = (2 + 2 * full_cfg.n_layer() as usize + 8) as i32;
        let comm = Arc::new(Tp4Comm::open_auto(
            [&ctxs[0], &ctxs[1], &ctxs[2], &ctxs[3]],
            max_rows,
            full_cfg.hc_dim().max(full_cfg.n_embd) as usize,
            syncs_per_step.max(TP2_DEFAULT_SYNCS_PER_STEP),
        )?);

        let ple_file = Self::resolve_ple_path(g, &full_cfg, ple_path)?;
        let can_shard_ple = ple_file.is_some()
            && full_cfg.ple_n_heads > 0
            && full_cfg.ple_n_heads % 4 == 0
            && (full_cfg.ple_emb_dim() / 4) % 32 == 0;
        let (sharded_trunk_bytes, replicated_trunk_bytes) = qwen4_trunk_vram_split(g, &full_cfg);
        let ple_file_bytes = ple_file
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);
        let want_vram_ple = match ple_pref {
            PleModePref::GpuVram => can_shard_ple,
            PleModePref::CpuPread => false,
            PleModePref::Auto => {
                can_shard_ple
                    && should_auto_vram_ple_tp(
                        4,
                        min_free,
                        sharded_trunk_bytes,
                        replicated_trunk_bytes,
                        ple_file_bytes,
                        ctx_len,
                    )
            }
        };

        let shared_emb0 = {
            let emb_bf = gguf_2d_bf16(g, "token_embd.weight")?;
            MemBuffer::upload_host_mapped_or_device(&ctxs[0], &emb_bf)?
        };
        let host_ple = match (&ple_file, want_vram_ple) {
            (Some(p), false) => Some(CudaPleStore::open_host(p)?),
            _ => None,
        };
        let distinct_devs = {
            let mut s = std::collections::HashSet::new();
            devices.iter().all(|d| s.insert(d.ordinal()))
        };
        let par_load = distinct_devs
            && shared_emb0.is_host_mapped()
            && std::env::var("LUNATIC_PARALLEL_LOAD").ok().as_deref() != Some("0");

        let mut loaded: Vec<(Qwen4Weights, Option<CudaPleStore>)> = Vec::with_capacity(4);
        if par_load {
            let emb_ref = &shared_emb0;
            let ple_ref = ple_file.as_ref();
            let cfg_ref = &full_cfg;
            let lcfg_ref = &local_cfg;
            let ctxs_ref = &ctxs;
            let res_vec: Vec<Result<(Qwen4Weights, Option<CudaPleStore>)>> = std::thread::scope(|scope| {
                let mut hs = Vec::with_capacity(4);
                for r in 0..4 {
                    hs.push(scope.spawn(move || -> Result<(Qwen4Weights, Option<CudaPleStore>)> {
                        ctxs_ref[r].bind()?;
                        let w = Qwen4Weights::load(
                            &ctxs_ref[r],
                            g,
                            sc,
                            cfg_ref,
                            lcfg_ref,
                            Some(emb_ref),
                            r,
                            4,
                            want_vram_ple,
                            load_mtp,
                            ext_mtp,
                        )?;
                        let p = if want_vram_ple {
                            match ple_ref {
                                Some(pf) => Some(CudaPleStore::upload_vram_shard(&ctxs_ref[r], pf, cfg_ref, r, 4)?),
                                None => None,
                            }
                        } else {
                            None
                        };
                        Ok((w, p))
                    }));
                }
                hs.into_iter().map(|h| h.join().expect("TP4 rank load thread")).collect()
            });
            for r in res_vec {
                let (w, vp) = r?;
                let p = if want_vram_ple {
                    vp
                } else {
                    match &host_ple {
                        Some(CudaPleStore::HostMmap { table }) => Some(CudaPleStore::HostMmap { table: Arc::clone(table) }),
                        Some(CudaPleStore::HostPread { table }) => Some(CudaPleStore::HostPread { table: Arc::clone(table) }),
                        _ => None,
                    }
                };
                loaded.push((w, p));
            }
        } else {
            for r in 0..4 {
                ctxs[r].bind()?;
                let w = Qwen4Weights::load(&ctxs[r], g, sc, &full_cfg, &local_cfg, Some(&shared_emb0), r, 4, want_vram_ple, load_mtp, ext_mtp)?;
                let p = if want_vram_ple {
                    Some(CudaPleStore::upload_vram_shard(&ctxs[r], ple_file.as_ref().unwrap(), &full_cfg, r, 4)?)
                } else {
                    match &host_ple {
                        Some(CudaPleStore::HostMmap { table }) => Some(CudaPleStore::HostMmap { table: Arc::clone(table) }),
                        Some(CudaPleStore::HostPread { table }) => Some(CudaPleStore::HostPread { table: Arc::clone(table) }),
                        _ => None,
                    }
                };
                loaded.push((w, p));
            }
        }

        let unique_pinned_embed_bytes =
            sum_unique_host_mapped_bytes(loaded.iter().map(|(w, _)| &w.embed_w));
        let per_rank_host_budget =
            crate::runtime::host_prefix_cache_budget_bytes_net(4, unique_pinned_embed_bytes);
        let per_rank_host_kv_budget = host_kv_budget_bytes_net(4, unique_pinned_embed_bytes);
        let cluster_free_after_w = ctxs
            .iter()
            .map(|c| c.mem_info().unwrap_or((0, 0)).0)
            .min()
            .unwrap_or(0);
        let host_kv_mode = HostKvMode::from_env();
        if n_slots > 1 {
            batch_slots_policy(n_slots, 4, 1, false, false, ple_file.is_some() && !want_vram_ple, full_cfg.d_state as usize)?;
        }
        let cluster_total_vram = min_total;
        let pp = PpStageSpec::single(full_cfg.n_layer() as usize);
        let mut runners = Vec::with_capacity(4);
        for (r, ((w, ple_r), ctx)) in loaded.into_iter().zip(ctxs.into_iter()).enumerate() {
            ctx.bind()?;
            let stream = Stream::new(&ctx, 0)?;
            let kernels = Kernels::load_auto(&ctx, sms[r])?;
            runners.push(Self::finish_open(
                devices[r],
                sms[r],
                ctx,
                stream,
                kernels,
                full_cfg.clone(),
                local_cfg.clone(),
                w,
                ple_r,
                ctx_len,
                eff_chunk,
                batch_m,
                Some(comm.endpoints[r].clone()),
                pp.clone(),
                frees[r],
                cluster_total_vram,
                per_rank_host_budget,
                Some(cluster_free_after_w),
                per_rank_host_kv_budget,
                host_kv_mode,
                n_slots,
                false,
            )?);
        }
        let [r0, r1, r2, r3]: [Self; 4] = runners.try_into().map_err(|_| anyhow!("TP=4 runner count mismatch"))?;
        Ok(([r0, r1, r2, r3], comm))
    }

    /// Open a hybrid Pipeline-Parallel (`pp_stages ∈ 1..=8`) × Tensor-Parallel (`tp_size ∈ 1..=2`) Qwen4 /
    /// Qwen3.8-Flash-Next cluster (e.g. `PP=4 × TP=2` on `8× RTX 3090`, `PP=3 × TP=2` on `6× RTX 3090`,
    /// `PP=2 × TP=2` on `4× RTX 3090`, or `PP=7 × TP=1` on `7× RTX 3090`).
    /// - Splits trunk layers evenly across stages (`48 -> 4 × 12` on `8× 3090`), cutting weights & KV cache by `PP × TP`.
    /// - Uses per-stage co-quadrant `Tp2Comm` (`TP=2`) + 2-slot lock-free `PpLink` between adjacent stages.
    /// - Supports both `HostPread` PLE (`0 GiB` VRAM, ~16.5 GiB/card for `Qwen3.8-Flash-Next Q8_0` @ 256K) and
    ///   distributed all-GPU `VramSharded` PLE (`--ple-gpu`, spreading `50.66 GiB` `Q8_0` PLE evenly at `6.33 GiB/card`!).
    #[allow(clippy::too_many_arguments)]
    pub fn open_pp_tp(
        stage_devices: &[Vec<Device>],
        g: &Gguf,
        sc: &Sidecar,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        ple_path: Option<&Path>,
        ple_pref: PleModePref,
        load_mtp: bool,
    ) -> Result<Qwen4PpBundle> {
        let pp_stages = stage_devices.len();
        ensure!((1..=8).contains(&pp_stages), "unsupported pp_stages={pp_stages}");
        let tp_size = stage_devices[0].len();
        ensure!(tp_size == 1 || tp_size == 2, "unsupported tp_size={tp_size}");
        for sd in stage_devices {
            ensure!(sd.len() == tp_size, "all PP stages must have identical TP width ({tp_size})");
        }
        let world_size = pp_stages * tp_size;

        let full_cfg = Qwen4CudaConfig::from_gguf(g)?;
        let local_cfg = if tp_size == 2 { full_cfg.sharded(2)? } else { full_cfg.clone() };
        let ext_mtp_owned = Self::open_ext_mtp(&g.path, &full_cfg, sc, load_mtp)?;
        let ext_mtp = ext_mtp_owned.as_ref().map(|(mg, msc)| (mg, msc));
        let has_any_mtp = load_mtp
            && (ext_mtp.is_some()
                || (full_cfg.nextn_layers > 0
                    && sc.tensor(&format!("blk.{}.nextn.eh_proj.weight", full_cfg.n_layer())).is_some()));
        let layer_ranges = partition_layers_weighted(full_cfg.n_layer() as usize, pp_stages, has_any_mtp);

        // Initialize CUDA contexts, streams, and kernels for all `pp_stages × tp_size` ranks first.
        let mut stage_ctxs: Vec<Vec<(Device, Sm, Context, Stream, Kernels, usize, usize)>> = Vec::with_capacity(pp_stages);
        let mut min_free_before = usize::MAX;
        let mut min_total_vram = usize::MAX;
        for sd in stage_devices {
            let mut row = Vec::with_capacity(tp_size);
            for &dev in sd {
                let sm = Sm::from_cc(dev.compute_capability()?);
                let ctx = Context::primary(&dev)?;
                let (free_b, total_b) = ctx.mem_info().unwrap_or((0, 0));
                let eff_free_b = effective_auto_ple_free_bytes(
                    sm == Sm::Sm121a && dev.is_integrated().unwrap_or(false),
                    free_b,
                    ctx.memory_for_slots().ok(),
                );
                min_free_before = min_free_before.min(eff_free_b);
                min_total_vram = min_total_vram.min(total_b);
                let stream = Stream::new(&ctx, 0)?;
                let kernels = Kernels::load_auto(&ctx, sm)?;
                row.push((dev, sm, ctx, stream, kernels, eff_free_b, total_b));
            }
            stage_ctxs.push(row);
        }

        // Estimate worst-case stage VRAM before choosing `eff_chunk` ONCE globally so EVERY stage uses
        // the exact same micro-batch size (never desyncing `PpLink` or OOMing a heavier stage!).
        let (sharded_trunk_bytes_est, replicated_trunk_bytes_est) = qwen4_trunk_vram_split(g, &full_cfg);
        let max_stage_layers = layer_ranges.iter().map(|(a, b)| b - a).max().unwrap_or(1) as u64;
        let total_layers_u64 = full_cfg.n_layer().max(1) as u64;
        // Exclude host-mapped `token_embd.weight` & Stage-last `output.weight` from interior-stage weight estimate.
        let worst_stage_trunk = (sharded_trunk_bytes_est * max_stage_layers / (total_layers_u64 * tp_size as u64))
            + (replicated_trunk_bytes_est * max_stage_layers / total_layers_u64);
        let worst_stage_kv = {
            let n_qsa_stage = (full_cfg.n_qsa_layers() as usize).div_ceil(pp_stages);
            let nkv_loc = local_cfg.head_count_kv as usize;
            (n_qsa_stage * ctx_len * 2 * nkv_loc * 272) as u64 + (n_qsa_stage * (ctx_len / 4) * 256) as u64
        };
        let worst_free_est = (min_free_before as u64).saturating_sub(worst_stage_trunk + worst_stage_kv);
        // With lifetime-aliased `Q4Scratch` (`_d_phase_pool` + `_d_idx_exp_pool`), `chunk=1024` adds only
        // ~189 MiB over `chunk=512` while DOUBLING `512`-expert `IMMA.16832` tile fill (`+45%` 250K prefill!).
        let pp_max_ch = if pp_stages > 1 {
            if full_cfg.n_expert >= 512 && worst_free_est >= 2200u64 << 20 {
                2048
            } else if worst_free_est >= 128u64 << 20 {
                1024
            } else {
                512
            }
        } else if min_total_vram >= 20 * (1usize << 30) {
            2048
        } else {
            1024
        };
        let eff_chunk = chunk.clamp(16, pp_max_ch);
        let max_rows = eff_chunk.max(batch_m.max(4));
        let hc_dim = full_cfg.hc_dim() as usize;

        // Per-stage TP=2 communicators (each pair stays local to its co-quadrant PHB root port!).
        let mut tp_comms: Vec<Arc<Tp2Comm>> = Vec::with_capacity(if tp_size == 2 { pp_stages } else { 0 });
        if tp_size == 2 {
            for s in 0..pp_stages {
                let (l0, l1) = layer_ranges[s];
                let syncs = (2 + 2 * (l1 - l0) + 12) as i32;
                let comm = Arc::new(Tp2Comm::open_auto(
                    &stage_ctxs[s][0].2,
                    &stage_ctxs[s][1].2,
                    &stage_ctxs[s][0].4,
                    &stage_ctxs[s][1].4,
                    max_rows,
                    hc_dim.max(full_cfg.n_embd as usize),
                    syncs.max(TP2_DEFAULT_SYNCS_PER_STEP),
                )?);
                tp_comms.push(comm);
            }
        }

        // Adjacent-stage `PpLink` rings: `stage[s][r] -> stage[s+1][r]`.
        let mut pp_links: Vec<PpLink> = Vec::with_capacity(pp_stages.saturating_sub(1) * tp_size);
        let mut stage_pp_in: Vec<Vec<Option<PpLinkEnd>>> = vec![vec![None; tp_size]; pp_stages];
        let mut stage_pp_out: Vec<Vec<Option<PpLinkEnd>>> = vec![vec![None; tp_size]; pp_stages];
        for s in 0..pp_stages.saturating_sub(1) {
            for r in 0..tp_size {
                let link = PpLink::new(&stage_ctxs[s][r].2, &stage_ctxs[s + 1][r].2, max_rows * hc_dim)?;
                stage_pp_out[s][r] = Some(link.producer.clone());
                stage_pp_in[s + 1][r] = Some(link.consumer.clone());
                pp_links.push(link);
            }
        }

        // PLE policy across `PP × TP`:
        // - If `pp_stages == 1`: identical to `open_tp2` / `open_on_device`.
        // - If `pp_stages > 1`:
        //   - Distributed all-GPU `VramSharded` PLE spreads `ple_n_heads` across ALL `world_size = pp * tp` GPUs
        //     (`ple_file_bytes / world_size` per card!) whenever `ple_n_heads % world_size == 0` and budget fits!
        //   - Otherwise uses shared `HostPread` (`0 GiB` VRAM, Stage 0 only).
        let ple_file = Self::resolve_ple_path(g, &full_cfg, ple_path)?;
        let ple_file_bytes = ple_file
            .as_ref()
            .and_then(|p| std::fs::metadata(p).ok())
            .map(|m| m.len())
            .unwrap_or(0);
        let (sharded_trunk_bytes, replicated_trunk_bytes) = qwen4_trunk_vram_split(g, &full_cfg);
        let ext_mtp_card_bytes = ext_mtp_owned
            .as_ref()
            .and_then(|(mg, _)| std::fs::metadata(&mg.path).ok())
            .map(|m| m.len() / tp_size as u64)
            .unwrap_or(0);
        let head_card_bytes = g
            .tensors
            .iter()
            .find(|t| t.name == "output.weight")
            .map(|t| t.nbytes / tp_size as u64)
            .unwrap_or(0);
        // Worst-case card is the last stage (which also hosts `output.weight` and optional external MTP).
        let per_card_trunk = (sharded_trunk_bytes / world_size as u64)
            + (replicated_trunk_bytes / pp_stages as u64)
            + head_card_bytes
            + ext_mtp_card_bytes;
        let can_dist_vram_ple = ple_file.is_some()
            && full_cfg.ple_n_heads > 0
            && (full_cfg.ple_n_heads as usize).is_multiple_of(world_size)
            && (full_cfg.ple_emb_dim() as usize / world_size).is_multiple_of(32);
        let kv_per_card_est = {
            let n_qsa_stage = (full_cfg.n_qsa_layers() as usize).div_ceil(pp_stages) + usize::from(ext_mtp.is_some());
            let nkv_loc = local_cfg.head_count_kv as usize;
            let bytes_per_tok = 2 * nkv_loc * 272; // Q8_0 KV
            (n_qsa_stage * ctx_len * bytes_per_tok) as u64 + (n_qsa_stage * (ctx_len / 4) * 256) as u64
        };
        let want_dist_vram_ple = match ple_pref {
            PleModePref::GpuVram => can_dist_vram_ple,
            PleModePref::CpuPread => false,
            PleModePref::Auto => {
                can_dist_vram_ple
                    && should_auto_vram_ple_pp(
                        min_free_before,
                        per_card_trunk,
                        ple_file_bytes,
                        kv_per_card_est,
                        world_size,
                    )
            }
        };

        let pp_ple_comm = if pp_stages > 1 && want_dist_vram_ple {
            let full_pdim = full_cfg.ple_emb_dim() as usize;
            let local_pdim = full_pdim / world_size;
            let mut all_ctxs: Vec<&Context> = Vec::with_capacity(world_size);
            for s in 0..pp_stages {
                for r in 0..tp_size {
                    all_ctxs.push(&stage_ctxs[s][r].2);
                }
            }
            Some(PpPleComm::new(&all_ctxs, max_rows, full_pdim, local_pdim, tp_size)?)
        } else {
            None
        };

        // Shared host PLE table (only opened once if using HostPread/HostMmap on Stage 0).
        let host_ple_store = if !want_dist_vram_ple {
            match ple_file {
                Some(ref p) => Some(CudaPleStore::open_host(p)?),
                None => None,
            }
        } else {
            None
        };

        // Load weights and finish opening all `pp_stages × tp_size` ranks!
        // When all PP stages run on distinct physical GPUs, spawn 1 loader thread per PP stage so all
        // disjoint layer ranges stream concurrently from NVMe/mmap over PCIe (~4-5x faster startup!).
        let distinct_stage_devs = {
            let mut seen = std::collections::HashSet::new();
            stage_devices.iter().flatten().all(|d| seen.insert(d.ordinal()))
        };
        let use_parallel_load = pp_stages > 1
            && distinct_stage_devs
            && std::env::var("LUNATIC_PARALLEL_LOAD").ok().as_deref() != Some("0");

        struct LoadedPpRank {
            dev: Device,
            sm: Sm,
            ctx: Context,
            stream: Stream,
            kernels: Kernels,
            w: Qwen4Weights,
            rank_ple: Option<CudaPleStore>,
            tp_ep: Option<TpRankEndpoints>,
            pp_spec: PpStageSpec,
            free_b: usize,
        }

        let mut flat_loaded: Vec<LoadedPpRank> = Vec::with_capacity(world_size);
        if use_parallel_load {
            // Spawn 1 loader thread per GPU rank (`pp_stages * tp_size`, e.g. 6 threads on PP=3xTP=2!)
            // so all GPUs stream concurrently over PCIe (~2x faster startup for TP=2!).
            let mut rank_results: Vec<Option<Result<LoadedPpRank>>> = (0..world_size).map(|_| None).collect();
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(world_size);
                for (s, row) in stage_ctxs.into_iter().enumerate() {
                    let (l0, l1) = layer_ranges[s];
                    let is_first = s == 0;
                    let is_last = s + 1 == pp_stages;
                    let pp_in_row = std::mem::take(&mut stage_pp_in[s]);
                    let pp_out_row = std::mem::take(&mut stage_pp_out[s]);
                    for (r, (dev, sm, ctx, stream, kernels, free_b, _total_b)) in row.into_iter().enumerate() {
                        let global_rank = s * tp_size + r;
                        let full_cfg_ref = &full_cfg;
                        let local_cfg_ref = &local_cfg;
                        let tp_comm_ref = if tp_size == 2 { Some(&tp_comms[s]) } else { None };
                        let pp_ple_ref = pp_ple_comm.as_ref();
                        let host_ple_ref = host_ple_store.as_ref();
                        let ple_file_ref = ple_file.as_ref();
                        let pp_in = pp_in_row[r].clone();
                        let pp_out = pp_out_row[r].clone();
                        handles.push((
                            global_rank,
                            scope.spawn(move || -> Result<LoadedPpRank> {
                                ctx.bind()?;
                                let ple_sharded_k = pp_stages == 1 && tp_size == 2 && want_dist_vram_ple;
                                let w = Qwen4Weights::load_stage(
                                    &ctx,
                                    g,
                                    sc,
                                    full_cfg_ref,
                                    local_cfg_ref,
                                    None,
                                    r,
                                    tp_size,
                                    ple_sharded_k,
                                    load_mtp,
                                    ext_mtp,
                                    l0,
                                    l1,
                                    is_first,
                                    is_last,
                                )?;
                                let has_ple_layer = full_cfg_ref.ple_layer.is_some_and(|pl| (l0..l1).contains(&(pl as usize)));
                                let rank_ple = if want_dist_vram_ple {
                                    match ple_file_ref {
                                        Some(p) => Some(CudaPleStore::upload_vram_shard(&ctx, p, full_cfg_ref, global_rank, world_size)?),
                                        None => None,
                                    }
                                } else if has_ple_layer {
                                    match host_ple_ref {
                                        Some(CudaPleStore::HostMmap { table }) => Some(CudaPleStore::HostMmap { table: Arc::clone(table) }),
                                        Some(CudaPleStore::HostPread { table }) => Some(CudaPleStore::HostPread { table: Arc::clone(table) }),
                                        _ => None,
                                    }
                                } else {
                                    None
                                };
                                let pp_spec = PpStageSpec {
                                    stage_idx: s,
                                    pp_stages,
                                    layer_start: l0,
                                    layer_end: l1,
                                    pp_in,
                                    pp_out,
                                    pp_ple: pp_ple_ref.map(|c| c.endpoints[global_rank].clone()),
                                    global_rank,
                                    world_size,
                                };
                                let tp_ep = tp_comm_ref.map(|c| c.endpoints[r].clone());
                                Ok(LoadedPpRank {
                                    dev,
                                    sm,
                                    ctx,
                                    stream,
                                    kernels,
                                    w,
                                    rank_ple,
                                    tp_ep,
                                    pp_spec,
                                    free_b,
                                })
                            }),
                        ));
                    }
                }
                for (gr, h) in handles {
                    let res = match h.join() {
                        Ok(r) => r,
                        Err(_) => Err(anyhow!("PP rank {gr} loader thread panicked")),
                    };
                    rank_results[gr] = Some(res);
                }
            });
            for res in rank_results {
                flat_loaded.push(res.unwrap()?);
            }
            g.advise_dontneed();
            sc.advise_dontneed_all();
        } else {
            let mut shared_embed_ref: Option<MemBuffer> = None;
            for (s, row) in stage_ctxs.into_iter().enumerate() {
                let (l0, l1) = layer_ranges[s];
                let is_first = s == 0;
                let is_last = s + 1 == pp_stages;
                for (r, (dev, sm, ctx, stream, kernels, free_b, _total_b)) in row.into_iter().enumerate() {
                    let global_rank = s * tp_size + r;
                    let ple_sharded_k = pp_stages == 1 && tp_size == 2 && want_dist_vram_ple;
                    let w = Qwen4Weights::load_stage(
                        &ctx,
                        g,
                        sc,
                        &full_cfg,
                        &local_cfg,
                        shared_embed_ref.as_ref(),
                        r,
                        tp_size,
                        ple_sharded_k,
                        load_mtp,
                        ext_mtp,
                        l0,
                        l1,
                        is_first,
                        is_last,
                    )?;
                    if shared_embed_ref.is_none() && w.embed_w.is_host_mapped() {
                        shared_embed_ref = Some(w.embed_w.share_for_context(&ctx, &[])?);
                    }

                    let has_ple_layer = full_cfg.ple_layer.is_some_and(|pl| (l0..l1).contains(&(pl as usize)));
                    let rank_ple = if want_dist_vram_ple {
                        match ple_file {
                            Some(ref p) => Some(CudaPleStore::upload_vram_shard(&ctx, p, &full_cfg, global_rank, world_size)?),
                            None => None,
                        }
                    } else if has_ple_layer {
                        match &host_ple_store {
                            Some(CudaPleStore::HostMmap { table }) => Some(CudaPleStore::HostMmap { table: Arc::clone(table) }),
                            Some(CudaPleStore::HostPread { table }) => Some(CudaPleStore::HostPread { table: Arc::clone(table) }),
                            _ => None,
                        }
                    } else {
                        None
                    };

                    let pp_spec = PpStageSpec {
                        stage_idx: s,
                        pp_stages,
                        layer_start: l0,
                        layer_end: l1,
                        pp_in: stage_pp_in[s][r].clone(),
                        pp_out: stage_pp_out[s][r].clone(),
                        pp_ple: pp_ple_comm.as_ref().map(|c| c.endpoints[global_rank].clone()),
                        global_rank,
                        world_size,
                    };
                    let tp_ep = if tp_size == 2 { Some(tp_comms[s].endpoints[r].clone()) } else { None };
                    flat_loaded.push(LoadedPpRank {
                        dev,
                        sm,
                        ctx,
                        stream,
                        kernels,
                        w,
                        rank_ple,
                        tp_ep,
                        pp_spec,
                        free_b,
                    });
                }
            }
        }

        let unique_pinned_embed_bytes =
            sum_unique_host_mapped_bytes(flat_loaded.iter().map(|r| &r.w.embed_w));
        let per_rank_host_budget =
            crate::runtime::host_prefix_cache_budget_bytes_net(world_size, unique_pinned_embed_bytes);
        let per_rank_host_kv_budget = host_kv_budget_bytes_net(world_size, unique_pinned_embed_bytes);
        let cluster_free_after_w = flat_loaded
            .iter()
            .map(|r| r.ctx.mem_info().unwrap_or((0, 0)).0)
            .min()
            .unwrap_or(0);
        let host_kv_mode = HostKvMode::from_env();
        let mut stages_out: Vec<Vec<Qwen4Cuda>> = Vec::with_capacity(pp_stages);
        let mut it = flat_loaded.into_iter();
        for _ in 0..pp_stages {
            let mut stage_ranks = Vec::with_capacity(tp_size);
            for _ in 0..tp_size {
                let item = it.next().unwrap();
                item.ctx.bind()?;
                let eng = Self::finish_open(
                    item.dev,
                    item.sm,
                    item.ctx,
                    item.stream,
                    item.kernels,
                    full_cfg.clone(),
                    local_cfg.clone(),
                    item.w,
                    item.rank_ple,
                    ctx_len,
                    eff_chunk,
                    batch_m,
                    item.tp_ep,
                    item.pp_spec,
                    item.free_b,
                    min_total_vram,
                    per_rank_host_budget,
                    Some(cluster_free_after_w),
                    per_rank_host_kv_budget,
                    host_kv_mode,
                    1,
                    false,
                )?;
                stage_ranks.push(eng);
            }
            stages_out.push(stage_ranks);
        }

        Ok(Qwen4PpBundle {
            stages: stages_out,
            tp_comms,
            pp_links,
            pp_ple_comm,
            pp_stages,
            tp_size,
            layer_ranges,
        })
    }

    fn resolve_ple_path(g: &Gguf, cfg: &Qwen4CudaConfig, ple_override: Option<&Path>) -> Result<Option<PathBuf>> {
        if cfg.ple_layer.is_none() {
            return Ok(None);
        }
        if let Some(ov) = ple_override {
            return Ok(Some(ov.to_path_buf()));
        }
        if let Ok(env_p) = std::env::var("LUNATIC_PLE_PATH") {
            let trimmed = env_p.trim();
            if !trimmed.is_empty() {
                return Ok(Some(PathBuf::from(trimmed)));
            }
        }
        if g.tensors.iter().any(|t| t.name == "per_layer_token_embd.weight") {
            return Ok(Some(g.path.clone()));
        }
        let cand = default_ple_path(&g.path).ok_or_else(|| {
            anyhow!(
                "Qwen4 PLE table not found next to {} (expected -00002-of-00002.gguf or pass --ple <path>)",
                g.path.display()
            )
        })?;
        Ok(Some(cand))
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_open(
        dev: Device,
        sm: Sm,
        ctx: Context,
        stream: Stream,
        kernels: Kernels,
        full_cfg: Qwen4CudaConfig,
        local_cfg: Qwen4CudaConfig,
        weights: Qwen4Weights,
        ple: Option<CudaPleStore>,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        tp_ep: Option<TpRankEndpoints>,
        pp: PpStageSpec,
        free_before: usize,
        cluster_total_vram: usize,
        per_rank_host_budget: usize,
        cluster_free_after_w: Option<usize>,
        per_rank_host_kv_budget: usize,
        host_kv_mode: HostKvMode,
        slots: usize,
        moe_streaming: bool,
    ) -> Result<Self> {
        Self::finish_open_ex(
            dev,
            sm,
            ctx,
            stream,
            kernels,
            full_cfg,
            local_cfg,
            weights,
            ple,
            ctx_len,
            chunk,
            batch_m,
            tp_ep,
            pp,
            free_before,
            cluster_total_vram,
            per_rank_host_budget,
            cluster_free_after_w,
            per_rank_host_kv_budget,
            host_kv_mode,
            slots,
            moe_streaming,
            None,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_open_ex(
        dev: Device,
        sm: Sm,
        ctx: Context,
        stream: Stream,
        kernels: Kernels,
        full_cfg: Qwen4CudaConfig,
        local_cfg: Qwen4CudaConfig,
        mut weights: Qwen4Weights,
        ple: Option<CudaPleStore>,
        ctx_len: usize,
        chunk: usize,
        batch_m: usize,
        tp_ep: Option<TpRankEndpoints>,
        pp: PpStageSpec,
        free_before: usize,
        cluster_total_vram: usize,
        per_rank_host_budget: usize,
        cluster_free_after_w: Option<usize>,
        per_rank_host_kv_budget: usize,
        host_kv_mode: HostKvMode,
        slots: usize,
        moe_streaming: bool,
        kv_q8_override: Option<bool>,
        fixed_chunk: bool,
    ) -> Result<Self> {
        if let Some(ref mut head) = weights.head {
            // `Q6KP` repacks `codes` in place and restricts full-logit GEMM to `m <= 4`; for high-slot
            // servers (`slots > 8`), keeping canonical `Q6_K` unlocks single-pass IMMA GEMM for greedy
            // `B = 9..64` and `16`-row slabs for sampled waves (vs per-row screening / 4-row slabs).
            let q6kp_ok = slots <= 8 && head.w_output.enable_q6kp_screen(&ctx, &kernels, &stream)?;
            if !q6kp_ok {
                let (free_pre_q8p, _) = ctx.mem_info().unwrap_or((0, 0));
                let q8p_need = (head.w_output.rows * (head.w_output.cols / 2)) + (512usize << 20);
                if free_pre_q8p >= q8p_need {
                    let _ = head.w_output.enable_q8p_screen(&ctx, &kernels, &stream)?;
                }
            }
        }
        if let Some(ref mut mtp) = weights.mtp {
            if !mtp.w_mtp_output.enable_q4kp_screen(&ctx, &kernels, &stream)?
                && !mtp.w_mtp_output.enable_q6kp_screen(&ctx, &kernels, &stream)?
            {
                let _ = mtp.w_mtp_output.enable_q8p_screen(&ctx, &kernels, &stream)?;
            }
        }
        weights.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;
        // `ctx_cap % 32 == 0` (so kernel `max_pool = ctx_cap >> 2` is a multiple of 8) is required by
        // the QSA indexer kernels: `q4_qsa_idx_topk_fp16` loads 16-byte rows and
        // `q4_qsa_idx_score_tc_fp16` stores 4-byte packed scores at stride `max_pool`.
        let ctx_aligned = ctx_len.next_multiple_of(32).max(64);
        let (raw_free_now, _) = ctx.mem_info().unwrap_or((0, 0));
        let free_now = effective_auto_ple_free_bytes(
            sm == Sm::Sm121a && dev.is_integrated().unwrap_or(false),
            raw_free_now,
            ctx.memory_for_slots().ok(),
        );
        // Only allow `chunk = 2048` when >= 4 GiB free VRAM remains after weight + PLE upload.
        // For multi-stage PP (`pp_stages > 1`) or 2-node RDMA cluster (`fixed_chunk`), EVERY rank
        // MUST use the identical `chunk` chosen globally (never clamp per-node based on local
        // `free_now` or ranks will desync on ring slot capacity / chunk boundaries!).
        let eff_chunk = if pp.pp_stages > 1 || fixed_chunk {
            chunk.clamp(16, 2048)
        } else {
            // 4096 doubles tokens/expert per grouped MoE tile on big-memory UMA parts; scratch scales with `max_rows`.
            let max_ch = if free_now >= 32 * (1usize << 30) {
                4096
            } else if free_now >= 4 * (1usize << 30) {
                2048
            } else {
                1024
            };
            let auto_ch = if tp_ep.is_none()
                && chunk == 512
                && free_now >= 6 * (1usize << 30)
                && std::env::var("LUNATIC_NO_AUTO_CHUNK").ok().as_deref() != Some("1")
            {
                1024
            } else {
                chunk
            };
            auto_ch.clamp(16, max_ch)
        };
        let m_cap = batch_m.clamp(1, 4);
        let qsa_split_k = default_qsa_split_k(kernels.sm_count);
        let has_mtp = weights.mtp.is_some();
        let allow_m4 = (has_mtp || pp.pp_stages > 1)
            && m_cap >= 3
            && free_now > (512usize << 20)
            && (std::env::var("LUNATIC_SUFFIX_K3").ok().as_deref() != Some("0")
                || std::env::var("LUNATIC_ADAPTIVE_K3").ok().as_deref() != Some("0"));
        let allow_ext8 = (has_mtp || pp.pp_stages > 1)
            && m_cap > 1
            && !weights.head.as_ref().is_some_and(|h| h.w_output.is_q6kp() || h.w_output.is_q8p())
            && std::env::var("LUNATIC_Q4_SUFFIX_EXT").ok().as_deref() == Some("1")
            && free_now > (1500usize << 20);
        let ext_m = if allow_ext8 { 8usize.max(m_cap) } else { m_cap };
        let ring_m = if allow_m4 { ext_m.max(4) } else { ext_m };
        let n_slots = batch_slots_policy(
            slots,
            if tp_ep.is_some() { 2 } else { 1 },
            pp.pp_stages,
            moe_streaming,
            false,
            !matches!(ple, None | Some(CudaPleStore::VramSharded { .. })),
            full_cfg.d_state as usize,
        )?;
        let max_rows = eff_chunk.max(ring_m).max(n_slots);
        let mtp_vocab = weights.mtp.as_ref().map_or(0, |m| m.w_mtp_output.rows);

        let kv_q8 = kv_q8_override.unwrap_or_else(|| {
            match std::env::var("QWEN4_KV_Q8").ok().as_deref() {
                Some("1") | Some("true") => true,
                Some("0") | Some("false") => false,
                _ => default_qwen4_kv_q8(cluster_total_vram, ctx_aligned),
            }
        });

        // Allocate GDN & QSA KV caches ONLY for this stage's local layers (cuts KV by `PP` factor!).
        let n_gdn = weights.blocks.iter().filter(|b| matches!(b.mixer, DevMixer::Gdn { .. })).count();
        let n_qsa_trunk = weights.blocks.iter().filter(|b| matches!(b.mixer, DevMixer::Qsa { .. })).count();
        let n_qsa_total = n_qsa_trunk + usize::from(has_mtp);
        let n_state_slots = if ring_m > 1 { ring_m + 1 } else { 1 };
        let nv = local_cfg.dt_rank as usize;
        let ds = local_cfg.d_state as usize;
        let conv_dim = local_cfg.conv_dim() as usize;
        let hc_dim = full_cfg.hc_dim() as usize;
        let ple_hist = full_cfg.ple_conv_hist().max(1) as usize;
        let hd = full_cfg.head_dim as usize;
        let nkv_local = local_cfg.head_count_kv as usize;
        let nkv_full = full_cfg.head_count_kv as usize;
        let idx_hd = full_cfg.idx_head_dim as usize;

        let gdn_fp16 = std::env::var("LUNATIC_GDN_FP16_STATE").map(|v| v == "1").unwrap_or(false);
        let gdn_state_bytes = (n_gdn * nv * ds * ds * if gdn_fp16 { 2 } else { 4 }).max(16);
        let d_gdn_state = DeviceBuffer::alloc(&ctx, n_state_slots * gdn_state_bytes)?;
        let gdn_conv_bytes = (n_gdn * conv_dim * (full_cfg.conv_kernel as usize - 1) * 4).max(16);
        let d_gdn_conv = DeviceBuffer::alloc(&ctx, n_state_slots * gdn_conv_bytes)?;
        let has_ple_block = weights.blocks.iter().any(|b| b.ple.is_some());
        let ple_conv_bytes = if has_ple_block { (hc_dim * ple_hist * 4).max(16) } else { 16 };
        let d_ple_conv = DeviceBuffer::alloc(&ctx, n_state_slots * ple_conv_bytes)?;

        let kv_head_u32 = if kv_q8 { 68usize } else { hd / 2 };
        let kv_tok_bytes = 2 * nkv_local * kv_head_u32 * 4;
        let mtp_nkv = if weights.mtp.as_ref().is_some_and(|m| m.tp_sharded) {
            nkv_local
        } else {
            nkv_full
        };
        let mtp_kv_tok_bytes = if has_mtp { 2 * mtp_nkv * kv_head_u32 * 4 } else { 0 };
        let d_idx_raw = DeviceBuffer::alloc(&ctx, (n_qsa_total.max(1) * IDX_RAW_RING * (idx_hd / 2) * 4).max(16))?;
        let d_idx_pool = DeviceBuffer::alloc(&ctx, (n_qsa_total.max(1) * (ctx_aligned / 4) * (idx_hd / 2) * 4).max(16))?;
        d_idx_raw.zero()?;
        d_idx_pool.zero()?;

        let idx_fp16_tc = full_cfg.idx_n_head == 4
            && full_cfg.idx_head_dim == 128
            && kernels.sm.has_imma_s8()
            && std::env::var("LUNATIC_QSA_IDX_TC").ok().as_deref() != Some("0");
        let need_xn_bf16 = weights
            .blocks
            .iter()
            .any(|b| b.w_hc_attn_down.canonical != Canonical::Q8 || b.w_hc_ffn_down.canonical != Canonical::Q8)
            || weights.head.as_ref().is_some_and(|h| h.w_out_hc_down.canonical != Canonical::Q8)
            || weights.mtp.as_ref().is_some_and(|m| {
                m.block.w_hc_attn_down.canonical != Canonical::Q8
                    || m.block.w_hc_ffn_down.canonical != Canonical::Q8
                    || m.w_hc_head_down.canonical != Canonical::Q8
            });
        let scratch = Q4Scratch::allocate(
            &ctx,
            &full_cfg,
            &local_cfg,
            ctx_aligned,
            max_rows,
            m_cap.max(8).max(n_slots),
            qsa_split_k,
            weights.local_vocab,
            mtp_vocab,
            has_ple_block,
            weights.head.is_some() || has_mtp,
            idx_fp16_tc,
            need_xn_bf16,
            n_slots,
        )?;

        let idx_tail_bytes = (n_qsa_total.max(1) * 4 * idx_hd * 2).max(16);
        let hc_bytes = hc_dim * 4;
        // Prefix-cache geometry is shared by every TP rank and PP stage: `CacheConfig` drives
        // `plan_restore`/`plan_save`, so a stage-local `CacheConfig` would let stages restore
        // different prefix lengths. Derive it from the full model layer counts, not this stage's slice.
        let geom_has_mtp = full_cfg.nextn_layers > 0;
        let geom_tp_sharded =
            tp_ep.is_some() && std::env::var("LUNATIC_TP2_MTP").ok().as_deref() != Some("0");
        let geom_mtp_nkv = if geom_tp_sharded { nkv_local } else { nkv_full };
        let geom_mtp_kv_tok_bytes = if geom_has_mtp { 2 * geom_mtp_nkv * kv_head_u32 * 4 } else { 0 };
        let geom_n_gdn = full_cfg.n_gdn_layers() as usize;
        let geom_n_qsa_trunk = full_cfg.n_qsa_layers() as usize;
        let geom_n_qsa_total = geom_n_qsa_trunk + usize::from(geom_has_mtp);
        let geom_gdn_state_bytes = (geom_n_gdn * nv * ds * ds * if gdn_fp16 { 2 } else { 4 }).max(16);
        let geom_gdn_conv_bytes = (geom_n_gdn * conv_dim * (full_cfg.conv_kernel as usize - 1) * 4).max(16);
        let geom_ple_conv_bytes = if full_cfg.ple_layer.is_some() {
            (hc_dim * ple_hist * 4).max(16)
        } else {
            16
        };
        let geom_idx_tail_bytes = (geom_n_qsa_total.max(1) * 4 * idx_hd * 2).max(16);
        let anchor_host_bytes = align256(geom_gdn_state_bytes)
            + align256(geom_gdn_conv_bytes)
            + align256(geom_ple_conv_bytes)
            + align256(hc_bytes)
            + align256(geom_idx_tail_bytes);
        let page_bytes = {
            let idx_hd_bytes = idx_hd * 2;
            let trunk_b = align256(geom_n_qsa_trunk * Q4_HOST_KV_PAGE_TOKS * kv_tok_bytes);
            let mtp_b = align256(if geom_has_mtp { Q4_HOST_KV_PAGE_TOKS * geom_mtp_kv_tok_bytes } else { 0 });
            let pool_b = align256(geom_n_qsa_total * (Q4_HOST_KV_PAGE_TOKS / 4) * idx_hd_bytes);
            (trunk_b + mtp_b + pool_b).max(256)
        };
        let n_vram_slots = crate::runtime::default_prefix_slots(cluster_total_vram, ctx_aligned);

        // Decide VRAM vs UVA pinned host-RAM KV using cluster-uniform geometry so all TP/PP ranks agree.
        let is_integrated = dev.is_integrated().unwrap_or(false) || matches!(sm, Sm::Sm121a);
        let stage_qsa_trunk_max = geom_n_qsa_trunk.div_ceil(pp.pp_stages.max(1)).max(1);
        let stage_qsa_total_max = stage_qsa_trunk_max + usize::from(geom_has_mtp);
        let stage_gdn_max = geom_n_gdn.div_ceil(pp.pp_stages.max(1));
        let geom_kv_bytes_needed = (stage_qsa_trunk_max * ctx_aligned * kv_tok_bytes).max(16)
            + if geom_has_mtp { (ctx_aligned * geom_mtp_kv_tok_bytes).max(16) } else { 0 };
        let vram_anchor_est = n_vram_slots
            * (gdn_state_bytes + gdn_conv_bytes + ple_conv_bytes + hc_bytes + idx_tail_bytes);
        let vram_headroom = if cluster_total_vram > 0 && cluster_total_vram <= 18 * (1usize << 30) {
            512usize << 20
        } else {
            1024usize << 20
        };
        let avail_vram_for_kv = match cluster_free_after_w {
            None => {
                let (raw_free_post_non_kv, _) = ctx.mem_info().unwrap_or((0, 0));
                let free_post_non_kv = effective_auto_ple_free_bytes(
                    is_integrated,
                    raw_free_post_non_kv,
                    ctx.memory_for_slots().ok(),
                );
                free_post_non_kv.saturating_sub(vram_anchor_est + vram_headroom)
            }
            Some(min_free_after_w) => {
                // Cluster-uniform non-KV reserve (identical across TP ranks and PP stages).
                let stage_gdn_s = (stage_gdn_max * nv * ds * ds * if gdn_fp16 { 2 } else { 4 }).max(16);
                let stage_gdn_c = (stage_gdn_max * conv_dim * (full_cfg.conv_kernel as usize - 1) * 4).max(16);
                let stage_idx_raw = (stage_qsa_total_max * IDX_RAW_RING * (idx_hd / 2) * 4).max(16);
                let stage_idx_pool = (stage_qsa_total_max * (ctx_aligned / 4) * (idx_hd / 2) * 4).max(16);
                let stage_anchors = n_vram_slots
                    * (stage_gdn_s + stage_gdn_c + geom_ple_conv_bytes + hc_bytes + (stage_qsa_total_max * 4 * idx_hd * 2).max(16));
                let scratch_and_screen_est = 768usize << 20;
                let cluster_non_kv = n_state_slots * (stage_gdn_s + stage_gdn_c + geom_ple_conv_bytes)
                    + stage_idx_raw
                    + stage_idx_pool
                    + stage_anchors
                    + scratch_and_screen_est;
                min_free_after_w.saturating_sub(cluster_non_kv + vram_headroom)
            }
        };
        let use_host_kv = plan_gguf_kv_tier(
            host_kv_mode,
            is_integrated,
            geom_kv_bytes_needed,
            avail_vram_for_kv,
            per_rank_host_kv_budget,
        )?;
        // `Q4Scratch::allocate` ran before the KV tier was known; the batched arena needs the policy's
        // final answer on host-RAM KV spill too.
        let tp_ranks = tp_ep.as_ref().map_or(1, |e| e.n_ranks as usize);
        batch_slots_policy(n_slots, tp_ranks, pp.pp_stages, false, use_host_kv, false, full_cfg.d_state as usize)?;
        let batch = if n_slots > 1 {
            let gdn_fp16 = std::env::var("LUNATIC_GDN_FP16_STATE").ok().as_deref() != Some("0");
            let dims = BatchArenaDims {
                n_qsa: n_qsa_trunk.max(1),
                n_kv: nkv_local,
                head_dim: hd,
                n_gdn,
                n_v_heads: nv,
                d_state: ds,
                conv_dim,
                hc_dim,
                idx_head_dim: idx_hd,
                ple_hist: full_cfg.ple_conv_hist().max(1) as usize,
            };
            let batch_prefix_cache = !env_flag("LUNATIC_NO_BATCH_PREFIX");
            Some(BatchArena::allocate(&ctx, &dims, ctx_aligned, n_slots, kv_q8, gdn_fp16, batch_prefix_cache)?)
        } else {
            None
        };
        let trunk_kv_len = (n_qsa_trunk.max(1) * ctx_aligned * kv_tok_bytes).max(16);
        let d_kv_cache = KvBuf::alloc(&ctx, trunk_kv_len, use_host_kv)?;
        let d_mtp_kv_cache = if has_mtp {
            Some(KvBuf::alloc(&ctx, (ctx_aligned * mtp_kv_tok_bytes).max(16), use_host_kv)?)
        } else {
            None
        };
        let host_kv_bytes = if use_host_kv {
            d_kv_cache.len() + d_mtp_kv_cache.as_ref().map_or(0, |b| b.len())
        } else {
            0
        };
        if use_host_kv && tp_ep.as_ref().map_or(true, |e| e.rank == 0) && pp.is_first() {
            eprintln!(
                "Qwen4Cuda(GGUF): host_kv=true ({:.2} GiB/rank pinned UVA, ctx={}, kv_q8={})",
                host_kv_bytes as f64 / (1u64 << 30) as f64,
                ctx_aligned,
                kv_q8,
            );
        }

        let effective_prefix_host_budget = effective_prefix_host_budget_after_host_kv(
            per_rank_host_budget,
            per_rank_host_kv_budget,
            use_host_kv,
            geom_kv_bytes_needed,
        );
        let host_slots_override = std::env::var("LUNATIC_HOST_PREFIX_SLOTS")
            .ok()
            .map(|v| v.trim().parse::<usize>().unwrap_or(0).min(32));
        let (n_host_slots, n_conv_banks, has_base_bank, host_bank_max_tokens) = plan_q4_host_prefix_tier(
            effective_prefix_host_budget,
            anchor_host_bytes,
            page_bytes,
            ctx_aligned,
            host_slots_override,
        );

        let n_total_slots = n_vram_slots + n_host_slots;
        let mut prefix_slots = Vec::with_capacity(n_total_slots);
        for _ in 0..n_vram_slots {
            prefix_slots.push(Q4PrefixSlot {
                storage: Q4AnchorStorage::Vram {
                    d_gdn: DeviceBuffer::alloc(&ctx, gdn_state_bytes)?,
                    d_gconv: DeviceBuffer::alloc(&ctx, gdn_conv_bytes)?,
                    d_pconv: DeviceBuffer::alloc(&ctx, ple_conv_bytes)?,
                    d_mtp_h: DeviceBuffer::alloc(&ctx, hc_bytes)?,
                    d_idx_tail: DeviceBuffer::alloc(&ctx, idx_tail_bytes)?,
                },
                tail_base_slot: 0,
                df_kv_copy: None,
            });
        }
        for _ in 0..n_host_slots {
            prefix_slots.push(Q4PrefixSlot {
                storage: Q4AnchorStorage::Host { buf: None },
                tail_base_slot: 0,
                df_kv_copy: None,
            });
        }
        let n_total_banks = n_conv_banks + usize::from(has_base_bank);
        let mut host_kv_banks = Vec::with_capacity(n_total_banks);
        for _ in 0..n_total_banks {
            host_kv_banks.push(Q4HostKvBank { pages: Vec::new() });
        }
        let cache_cfg = if n_conv_banks > 0 {
            prefix_cache::CacheConfig::banked(n_conv_banks, has_base_bank, n_total_slots)
        } else {
            prefix_cache::CacheConfig::unbanked(n_total_slots)
        };
        let prefix_index = prefix_cache::PrefixCacheIndex::new(cache_cfg);
        if tp_ep.as_ref().map_or(true, |e| e.rank == 0) && pp.is_first() && (n_host_slots > 0 || n_conv_banks > 0) {
            eprintln!(
                "Qwen4Cuda prefix cache: {n_vram_slots} VRAM + {n_host_slots} host anchors ({:.1} MiB/anchor), {n_conv_banks} conv + {} base host KV banks (cap {} tok/bank, {:.1} MiB/4K page)",
                anchor_host_bytes as f64 / (1u64 << 20) as f64,
                usize::from(has_base_bank),
                host_bank_max_tokens,
                page_bytes as f64 / (1u64 << 20) as f64,
            );
        }

        let free_post_prefix = ctx.mem_info().unwrap_or((0, 0)).0;
        let kv_stage_tok_cap = if env_flag("LUNATIC_NO_KV_PREFILL_STAGE") {
            0
        } else {
            choose_gguf_prefill_stage_tok_cap(use_host_kv, ctx_aligned, kv_tok_bytes, free_post_prefix)
        };
        let d_kv_stage = if kv_stage_tok_cap > 0 {
            DeviceBuffer::alloc(&ctx, kv_stage_tok_cap * kv_tok_bytes).ok()
        } else {
            None
        };
        let kv_stage_tok_cap = if d_kv_stage.is_some() { kv_stage_tok_cap } else { 0 };
        if use_host_kv && kv_stage_tok_cap > 0 && tp_ep.as_ref().map_or(true, |e| e.rank == 0) && pp.is_first() {
            eprintln!(
                "Qwen4Cuda(GGUF): host_kv prefill_stage={kv_stage_tok_cap} tok/layer ({:.0} MiB VRAM)",
                (kv_stage_tok_cap * kv_tok_bytes) as f64 / (1u64 << 20) as f64,
            );
        }

        let stream_aux = Stream::new(&ctx, 0)?;
        let ple_stream = Stream::new(&ctx, 0)?;
        let ev_fork = Event::new_disable_timing(&ctx)?;
        let ev_join = Event::new_disable_timing(&ctx)?;
        let ev_stage_dma = Event::new_disable_timing(&ctx)?;
        let ev_mtp_dma = Event::new_disable_timing(&ctx)?;

        let tp1_exact = tp1_exact_geometry(sm, tp_ep.is_none(), pp.pp_stages, full_cfg.n_embd);
        let tp1_exact_q5_m8 = tp1_exact
            && std::env::var("LUNATIC_Q4_TP1_Q5_M8").map_or(true, |v| v == "1")
            && std::env::var("LUNATIC_COAL_M16").ok().as_deref() != Some("0");
        let tp1_exact_hc_m8 = tp1_exact
            && std::env::var("LUNATIC_Q4_TP1_HC_M8").map_or(true, |v| v == "1");
        let tp1_sample_compact = if tp1_exact
            && std::env::var("LUNATIC_Q4_TP1_SAMPLE_COMPACT").map_or(true, |v| v == "1")
            && std::env::var("LUNATIC_GPU_ROW_SAMPLE").ok().as_deref() != Some("0")
            && weights.vocab_offset == 0
            && tp1_sample_compact_geometry(sm, tp_ep.is_none(), pp.pp_stages, full_cfg.vocab_size as usize, weights.local_vocab)
        {
            Some(Tp1SampleCompact {
                partial: DeviceBuffer::alloc(&ctx, 16 * 64 * 128 * 4)?,
                packet: DeviceBuffer::alloc(&ctx, 16 * 128 * 4)?,
                flags: DeviceBuffer::alloc(&ctx, 16 * 64 * 4)?,
            })
        } else {
            None
        };

        let mut this = Self {
            dev,
            sm,
            ctx,
            stream,
            stream_aux,
            ple_stream,
            ev_fork,
            ev_join,
            ev_stage_dma,
            ev_mtp_dma,
            stage_dma_pending: false,
            mtp_dma_pending: false,
            kernels,
            full_cfg,
            local_cfg,
            ctx_cap: ctx_aligned,
            chunk: eff_chunk,
            batch_m: m_cap,
            qsa_split_k,
            ext_m,
            can_m4: allow_m4 || m_cap >= 4,
            kv_q8,
            has_mtp,
            last_prefix_hit: 0,
            ple_io_secs: 0.0,
            weights,
            moe_stream: None,
            ple,
            scratch,
            tp1_sample_compact,
            tp1_exact_q5_m8,
            tp1_exact_hc_m8,
            tp_ep,
            pp,
            gdn_fp16,
            n_state_slots,
            live_slot: 0,
            d_gdn_state,
            gdn_state_bytes,
            d_gdn_conv,
            gdn_conv_bytes,
            d_ple_conv,
            ple_conv_bytes,
            d_kv_cache,
            d_mtp_kv_cache,
            d_kv_stage,
            kv_stage_tok_cap,
            host_kv_enabled: use_host_kv,
            host_kv_bytes,
            d_idx_raw,
            d_idx_pool,
            n_gdn_local: n_gdn,
            n_qsa_trunk,
            n_qsa_total,
            kv_tok_bytes,
            mtp_kv_tok_bytes,
            prefix_index,
            prefix_slots,
            host_kv_banks,
            host_bank_max_tokens,
            prompt_hints: prefix_cache::PromptHints::default(),
            suppress_interior_anchors: AtomicBool::new(false),
            last_prefix_report: prefix_cache::PrefixReport::default(),
            kv_snapshot: None,
            tok_hist: Vec::new(),
            batch,
            last_batch_prefix_hit: 0,
            last_batch_prefix_hits: Vec::new(),
            active_slot: None,
            scratch_rows: max_rows.max(16),
            max_logit_rows: scratch_row_caps(max_rows, n_slots).0,
            tree_scratch: None,
            tree_replay: None,
            mrope_delta: 0,
            mtp_kv_len: 0,
            dflash: None,
            graph_m1: None,
            graph_m1_sample: [None, None],
            graph_batch: None,
            graph_batch_m2: None,
            graph_batch_m3: None,
            graph_batch_m4: None,
            graph_batch_sample: None,
            graph_batch_sample_m2: None,
            graph_batch_sample_m3: None,
            graph_batch_sample_m4: None,
            graph_row_sample_logits: std::array::from_fn(|_| None),
            row_sample_logits_warmed_mask: 0,
            batch_graphs_greedy: std::collections::HashMap::new(),
            batch_graphs_trunk: std::collections::HashMap::new(),
            batch_warmed_greedy: 0,
            batch_warmed_trunk: 0,
            graph_batch_ext: None,
            graph_mtp_draft: None,
            graph_mtp_draft_k: None,
            graph_mtp_post: [
                [
                    [None, None, None, None],
                    [None, None, None, None],
                    [None, None, None, None],
                    [None, None, None, None],
                    [None, None, None, None],
                ],
                [
                    [None, None, None, None],
                    [None, None, None, None],
                    [None, None, None, None],
                    [None, None, None, None],
                    [None, None, None, None],
                ],
            ],
            graph_mtp_kv: None,
            m1_warmed: false,
            m1_sample_warmed: [false; 2],
            batch_warmed: false,
            batch_m2_warmed: false,
            batch_m3_warmed: false,
            batch_m4_warmed: false,
            batch_sample_warmed: false,
            batch_sample_m2_warmed: false,
            batch_sample_m3_warmed: false,
            batch_sample_m4_warmed: false,
            batch_ext_warmed: false,
            mtp_draft_warmed: false,
            mtp_draft_k_warmed: 0,
            mtp_post_warmed: [[[false; 4]; 5]; 2],
            mtp_kv_warmed: false,
            suffix: Q4SuffixTable::new(),
            vram_baseline_free: free_before,
        };
        this.reset()?;
        Ok(this)
    }

    pub fn ple_mode_label(&self) -> &'static str {
        self.ple.as_ref().map_or("None", CudaPleStore::mode_label)
    }

    pub fn device_name(&self) -> String {
        self.dev.name().unwrap_or_else(|_| "CUDA".to_string())
    }

    pub fn ple_stats(&self) -> (u64, u64) {
        match &self.ple {
            Some(CudaPleStore::HostPread { table }) => {
                let g = table.lock().unwrap();
                (g.hits, g.misses)
            }
            _ => (0, 0),
        }
    }

    pub fn vram_used_bytes(&self) -> usize {
        let (free_now, total) = self.ctx.mem_info().unwrap_or((0, 0));
        if self.vram_baseline_free > free_now {
            self.vram_baseline_free - free_now
        } else {
            total.saturating_sub(free_now)
        }
    }

    pub fn host_kv_enabled(&self) -> bool {
        self.host_kv_enabled
    }

    pub fn host_kv_bytes(&self) -> usize {
        self.host_kv_bytes
    }

    pub fn moe_stream_stats(&self) -> Option<crate::moe_stream::CudaMoeStreamStats> {
        self.moe_stream.as_ref().and_then(|m| m.lock().ok().map(|s| s.stats()))
    }

    pub fn pos(&self) -> usize {
        self.tok_hist.len()
    }

    pub fn set_prompt_hints(&mut self, hints: prefix_cache::PromptHints) {
        self.prompt_hints = hints;
    }

    pub fn last_prefix_report(&self) -> &prefix_cache::PrefixReport {
        &self.last_prefix_report
    }

    pub fn mtp_is_synced(&self) -> bool {
        self.tok_hist.is_empty() || self.mtp_kv_len == self.tok_hist.len()
    }

    pub fn reusable_prefix_len(&self, prompt: &[u32], need_mtp: bool) -> usize {
        self.prefix_index.reusable_prefix_len(prompt, need_mtp, true, false)
    }

    fn q4_anchor_host_offsets(&self) -> (usize, usize, usize, usize, usize, usize) {
        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        let idx_hd_bytes = self.full_cfg.idx_head_dim as usize * 2;
        let idx_tail_bytes = (self.n_qsa_total.max(1) * 4 * idx_hd_bytes).max(16);
        let gdn_off = 0usize;
        let gconv_off = align256(self.gdn_state_bytes);
        let pconv_off = gconv_off + align256(self.gdn_conv_bytes);
        let mtp_h_off = pconv_off + align256(self.ple_conv_bytes);
        let idx_tail_off = mtp_h_off + align256(hc_bytes);
        let total = idx_tail_off + align256(idx_tail_bytes);
        (gdn_off, gconv_off, pconv_off, mtp_h_off, idx_tail_off, total)
    }

    fn q4_host_kv_page_layout(&self) -> (usize, usize, usize, usize, usize) {
        let idx_hd_bytes = self.full_cfg.idx_head_dim as usize * 2;
        let trunk_layer_bytes = Q4_HOST_KV_PAGE_TOKS * self.kv_tok_bytes;
        let mtp_off = align256(self.n_qsa_trunk * trunk_layer_bytes);
        let mtp_bytes = align256(if self.has_mtp {
            Q4_HOST_KV_PAGE_TOKS * self.mtp_kv_tok_bytes
        } else {
            0
        });
        let pool_off = mtp_off + mtp_bytes;
        let pool_layer_bytes = (Q4_HOST_KV_PAGE_TOKS / 4) * idx_hd_bytes;
        let page_bytes = (pool_off + self.n_qsa_total * pool_layer_bytes).max(256);
        (trunk_layer_bytes, mtp_off, pool_off, pool_layer_bytes, page_bytes)
    }

    fn skip_r1_mtp(&self) -> bool {
        let tp_mtp = self.weights.mtp.as_ref().is_some_and(|m| m.tp_sharded) && self.tp_ep.is_some();
        !tp_mtp
            && self.tp_ep.as_ref().is_some_and(|e| e.rank == 1)
            && std::env::var("LUNATIC_RANK1_SKIP_MTP").ok().as_deref() != Some("0")
    }

    fn copy_kv_bank_range(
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
        let (trunk_layer_bytes, mtp_off, pool_off, pool_layer_bytes, page_bytes) =
            self.q4_host_kv_page_layout();
        let idx_hd_bytes = self.full_cfg.idx_head_dim as usize * 2;
        let need_pages = end_tok.div_ceil(Q4_HOST_KV_PAGE_TOKS);

        if save_to_host {
            let bank = &mut self.host_kv_banks[bank_id];
            if start_tok == 0 && copy_trunk && bank.pages.len() > need_pages {
                bank.pages.truncate(need_pages);
            }
            while bank.pages.len() < need_pages {
                bank.pages.push(HostMappedBuffer::alloc_zeroed(&self.ctx, page_bytes)?);
            }
        } else if self.host_kv_banks[bank_id].pages.len() < need_pages {
            bail!("host KV bank {bank_id} under-allocated ({} < {need_pages})", self.host_kv_banks[bank_id].pages.len());
        }

        let do_aux = copy_aux && !self.skip_r1_mtp();
        let (trunk_pool_layers, aux_pool_layers) =
            q4_qsa_layer_ranges(self.n_qsa_trunk, self.n_qsa_total, copy_trunk, do_aux);
        let first_page = start_tok / Q4_HOST_KV_PAGE_TOKS;
        for page_idx in first_page..need_pages {
            let page_base = page_idx * Q4_HOST_KV_PAGE_TOKS;
            let p0 = start_tok.max(page_base) - page_base;
            let p1 = end_tok.min(page_base + Q4_HOST_KV_PAGE_TOKS) - page_base;
            let n_toks = p1.saturating_sub(p0);
            if n_toks == 0 {
                continue;
            }
            let abs_p0 = page_base + p0;
            let page_ptr = self.host_kv_banks[bank_id].pages[page_idx].ptr();
            let b0 = p0 / 4;
            let b1 = p1 / 4;
            let abs_b0 = (page_base / 4) + b0;
            let pool_bytes = b1.saturating_sub(b0) * idx_hd_bytes;
            let gpu_pool_stride = self.ctx_cap / 4;

            if copy_trunk {
                let kv_bytes = n_toks * self.kv_tok_bytes;
                for layer in 0..self.n_qsa_trunk {
                    let gpu_ptr = self.d_kv_cache.ptr()
                        + ((layer * self.ctx_cap + abs_p0) * self.kv_tok_bytes) as u64;
                    let host_ptr =
                        page_ptr + (layer * trunk_layer_bytes + p0 * self.kv_tok_bytes) as u64;
                    let (dst, src) = if save_to_host { (host_ptr, gpu_ptr) } else { (gpu_ptr, host_ptr) };
                    copy_uva_async(dst, src, kv_bytes, &self.stream)?;
                }
                if b1 > b0 {
                    for layer in trunk_pool_layers.clone() {
                        let gpu_ptr = self.d_idx_pool.ptr()
                            + ((layer * gpu_pool_stride + abs_b0) * idx_hd_bytes) as u64;
                        let host_ptr = page_ptr
                            + (pool_off + layer * pool_layer_bytes + b0 * idx_hd_bytes) as u64;
                        let (dst, src) = if save_to_host { (host_ptr, gpu_ptr) } else { (gpu_ptr, host_ptr) };
                        copy_uva_async(dst, src, pool_bytes, &self.stream)?;
                    }
                }
            }
            if do_aux {
                if let Some(ref mtp_kv) = self.d_mtp_kv_cache {
                    let mtp_bytes = n_toks * self.mtp_kv_tok_bytes;
                    let gpu_ptr = mtp_kv.ptr() + (abs_p0 * self.mtp_kv_tok_bytes) as u64;
                    let host_ptr = page_ptr + (mtp_off + p0 * self.mtp_kv_tok_bytes) as u64;
                    let (dst, src) = if save_to_host { (host_ptr, gpu_ptr) } else { (gpu_ptr, host_ptr) };
                    copy_uva_async(dst, src, mtp_bytes, &self.stream)?;
                }
                if b1 > b0 {
                    for layer in aux_pool_layers.clone() {
                        let gpu_ptr = self.d_idx_pool.ptr()
                            + ((layer * gpu_pool_stride + abs_b0) * idx_hd_bytes) as u64;
                        let host_ptr = page_ptr
                            + (pool_off + layer * pool_layer_bytes + b0 * idx_hd_bytes) as u64;
                        let (dst, src) = if save_to_host { (host_ptr, gpu_ptr) } else { (gpu_ptr, host_ptr) };
                        copy_uva_async(dst, src, pool_bytes, &self.stream)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Reset ONLY the live working state (cold start for the current request),
    /// preserving all pinned-host KV banks and their recurrent anchors (including PinnedBase!).
    fn reset_live(&mut self) -> Result<()> {
        self.ctx.bind()?;
        if let Some(CudaPleStore::HostPread { table }) = &self.ple {
            table.lock().unwrap().finish_prefetch();
        }
        self.d_gdn_state.zero_async(&self.stream)?;
        self.d_gdn_conv.zero_async(&self.stream)?;
        self.d_ple_conv.zero_async(&self.stream)?;
        self.scratch.d_mtp_h_in.zero_async(&self.stream)?;
        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        self.live_slot = 0;
        self.mrope_delta = 0;
        self.tok_hist.clear();
        self.suffix.clear();
        self.mtp_kv_len = 0;
        self.ple_io_secs = 0.0;
        self.last_prefix_hit = 0;
        if let Some(ref mut d) = self.dflash.as_mut().and_then(|df| df.dflash.as_mut()) {
            d.reset();
        }
        self.prefix_index.on_live_reset();
        Ok(())
    }

    /// Decode slots served by this engine: `1` (single-slot arena) or `N` when opened with `--slots N`.
    pub fn num_slots(&self) -> usize {
        self.batch.as_ref().map_or(1, |b| b.n_slots)
    }

    /// Token history of the sequence the next launch addresses (the single slot, or `active_slot`).
    fn hist(&self) -> &[u32] {
        match self.active_slot {
            Some(slot) => self.batch.as_ref().map_or(&[][..], |b| b.slots[slot].tok_hist.as_slice()),
            None => self.tok_hist.as_slice(),
        }
    }

    /// Per-sequence pointers for a single-sequence launch: the single-slot arena, or request slot
    /// `active_slot` in the batched arena (`prefill_slot`).
    fn single_slot_ptrs(&self) -> crate::qwen4_slots::SlotPtrs {
        let hist_len = self.hist().len();
        if let (Some(slot), Some(b)) = (self.active_slot, self.batch.as_ref()) {
            return b.slot_ptrs_seq(slot, hist_len);
        }
        crate::qwen4_slots::SlotPtrs {
            kv: self.d_kv_cache.ptr(),
            kv_slot_stride: 0,
            gdn_state: self.d_gdn_state.ptr(),
            gdn_conv: self.d_gdn_conv.ptr(),
            ple_hist: self.d_ple_conv.ptr(),
            idx_raw: self.d_idx_raw.ptr(),
            idx_pool: self.d_idx_pool.ptr(),
            gdn_fp16: self.gdn_fp16,
            hist_len,
        }
    }

    pub fn has_dflash(&self) -> bool {
        self.dflash.as_ref().is_some_and(|d| d.dflash.is_some())
    }

    pub fn dflash_is_synced(&self) -> bool {
        self.dflash
            .as_ref()
            .and_then(|df| df.dflash.as_ref())
            .is_some_and(|d| is_dflash_len_synced(true, self.tok_hist.len(), d.committed_len))
    }

    pub fn dflash_max_b(&self) -> usize {
        self.dflash.as_ref().map_or(0, |d| d.max_b)
    }

    pub fn dflash_summary(&self) -> Option<String> {
        self.dflash.as_ref().and_then(|d| {
            let df = d.dflash.as_ref()?;
            Some(format!(
                "{} bs={}",
                if df.cfg.is_dflash2 { "dflash2" } else { "dflash" },
                df.cfg.block_size
            ))
        })
    }

    fn prepare_dflash_rank_state(
        &mut self,
        max_b: usize,
        g_tgt: &Gguf,
        sc_tgt: &Sidecar,
        dflash: Option<crate::dflash::DFlashCuda>,
        dflash_w_out: Option<QscLinear>,
    ) -> Result<()> {
        ensure!(self.pp.pp_stages == 1, "Qwen4Cuda DFlash requires PP=1");
        self.ctx.bind()?;
        if self.n_state_slots < 2 {
            self.n_state_slots = 2;
            self.d_gdn_state = DeviceBuffer::alloc(&self.ctx, 2 * self.gdn_state_bytes)?;
            self.d_gdn_conv = DeviceBuffer::alloc(&self.ctx, 2 * self.gdn_conv_bytes)?;
            self.d_ple_conv = DeviceBuffer::alloc(&self.ctx, 2 * self.ple_conv_bytes)?;
            self.d_gdn_state.zero()?;
            self.d_gdn_conv.zero()?;
            self.d_ple_conv.zero()?;
        }
        let is_tp = self.tp_ep.is_some();
        let (v_off, v_len) = dflash_head_slice_range(
            self.weights.vocab_offset,
            self.weights.local_vocab,
            self.full_cfg.vocab_size as usize,
            is_tp,
        );
        let retain_q6kp = !is_tp && dflash_w_out.is_some();
        if let Some(head) = &mut self.weights.head {
            if head.w_output.is_q6kp() && !retain_q6kp {
                let lm_name = if sc_tgt.tensor("output.weight").is_some() {
                    "output.weight"
                } else {
                    "token_embd.weight"
                };
                let sc_f = g_tgt
                    .tensor_bytes(&format!("{lm_name}.scale"))
                    .ok()
                    .and_then(|b| (b.len() >= 4).then(|| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
                // Release the ~395 MiB Q6KP `codes` buffer before re-uploading unpacked weights
                // so tight (< 400 MiB free) discrete cards incur zero transient double-allocation peak.
                head.w_output.codes = DeviceBuffer::alloc(&self.ctx, 16)?;
                head.w_output.q6kp_lo2_off = 0;
                head.w_output = if is_tp {
                    QscLinear::upload_submatrix(
                        &self.ctx,
                        sc_tgt,
                        lm_name,
                        v_off,
                        v_len,
                        0,
                        self.full_cfg.n_embd as usize,
                        sc_f,
                        false,
                    )?
                } else {
                    QscLinear::upload_full(&self.ctx, sc_tgt, lm_name, sc_f, false)?
                };
                self.graph_m1 = None;
                self.graph_m1_sample = [None, None];
                self.graph_batch = None;
                self.graph_batch_m2 = None;
                self.graph_batch_m3 = None;
                self.graph_batch_m4 = None;
                self.graph_row_sample_logits = std::array::from_fn(|_| None);
                self.row_sample_logits_warmed_mask = 0;
                self.graph_batch_ext = None;
                self.m1_warmed = false;
                self.batch_warmed = false;
            }
        }
        let max_b = max_b.max(16);
        let nv = self.local_cfg.dt_rank as usize;
        let ds = self.local_cfg.d_state as usize;
        let qkvz_row_bytes = (self.local_cfg.conv_dim() as usize + nv * ds) * 4;
        let ba_row_bytes = 2 * nv * 4;
        let hc_dim = self.full_cfg.hc_dim() as usize;
        let n_gdn = self.n_gdn_local.max(1);
        let lv = self.weights.local_vocab;
        let align = |n: usize| (n.max(1) + 255) & !255;
        self.dflash = Some(Q4DFlashState {
            dflash,
            dflash_w_out,
            max_b,
            d_logits: DeviceBuffer::alloc(&self.ctx, align(max_b * lv * 4))?,
            d_am_vals: DeviceBuffer::alloc(&self.ctx, align(max_b * 64 * 4))?,
            d_am_idxs: DeviceBuffer::alloc(&self.ctx, align(max_b * 64 * 4))?,
            d_argmax: DeviceBuffer::alloc(&self.ctx, align(max_b * 4))?,
            d_replay_qkvz: DeviceBuffer::alloc(&self.ctx, align(n_gdn * max_b * qkvz_row_bytes))?,
            d_replay_ba: DeviceBuffer::alloc(&self.ctx, align(n_gdn * max_b * ba_row_bytes))?,
            d_replay_ple_norm: DeviceBuffer::alloc(&self.ctx, align(max_b * hc_dim * 4))?,
            qkvz_row_bytes,
            ba_row_bytes,
            verify_warmed_mask: 0,
            verify_graphs: std::collections::HashMap::new(),
            verify_tree_warmed_mask: 0,
            verify_tree_graphs: std::collections::HashMap::new(),
            verify_sample_warmed_mask: 0,
            verify_sample_graphs: std::collections::HashMap::new(),
            sample_candidates: None,
        });
        Ok(())
    }

    fn refresh_prefill_stage_from_free_vram(&mut self) {
        if !self.host_kv_enabled || env_flag("LUNATIC_NO_KV_PREFILL_STAGE") {
            return;
        }
        let free_now = self.ctx.mem_info().unwrap_or((0, 0)).0;
        let cap = choose_gguf_prefill_stage_tok_cap(true, self.ctx_cap, self.kv_tok_bytes, free_now);
        if cap > 0 {
            if let Ok(buf) = DeviceBuffer::alloc(&self.ctx, cap * self.kv_tok_bytes) {
                self.d_kv_stage = Some(buf);
                self.kv_stage_tok_cap = cap;
            }
        }
    }

    pub fn attach_dflash(&mut self, draft_path: &Path, g_tgt: &Gguf, sc_tgt: &Sidecar) -> Result<()> {
        self.attach_dflash_inner(draft_path, g_tgt, sc_tgt, crate::draft_tree::tree_enabled())
    }

    /// [`Self::attach_dflash`] with calibrated best-first tree proposals enabled on the drafter
    /// (`LUNATIC_Q4_TREE=0` keeps tree rounds off at the driver regardless).
    pub fn attach_dflash_with_tree(&mut self, draft_path: &Path, g_tgt: &Gguf, sc_tgt: &Sidecar, tree: bool) -> Result<()> {
        self.attach_dflash_inner(draft_path, g_tgt, sc_tgt, tree)
    }

    fn attach_dflash_inner(&mut self, draft_path: &Path, g_tgt: &Gguf, sc_tgt: &Sidecar, tree: bool) -> Result<()> {
        ensure!(self.pp.pp_stages == 1, "Qwen4Cuda DFlash requires PP=1");
        self.ctx.bind()?;
        // Yield optional 1-layer prefill staging VRAM while loading DFlash so tight cards never OOM,
        // then re-allocate from actual remaining free VRAM afterward.
        self.d_kv_stage = None;
        self.kv_stage_tok_cap = 0;
        let dflash = if tree {
            crate::dflash::DFlashCuda::open_from_path_with_tree(
                &self.ctx, draft_path, g_tgt, sc_tgt, self.full_cfg.vocab_size as usize, self.ctx_cap, self.chunk.max(16), Some(0.85),
            )?
        } else {
            crate::dflash::DFlashCuda::open_from_path(
                &self.ctx, draft_path, g_tgt, sc_tgt, self.full_cfg.vocab_size as usize, self.ctx_cap, self.chunk.max(16),
            )?
        };
        ensure!(
            dflash.cfg.n_embd == self.full_cfg.n_embd as usize,
            "DFlash H={} != Qwen4 H={}",
            dflash.cfg.n_embd,
            self.full_cfg.n_embd
        );
        let max_b = dflash.cfg.block_size.max(16);
        let (raw_free, _) = self.ctx.mem_info().unwrap_or((0, 0));
        let eff_free = effective_auto_ple_free_bytes(
            self.kernels.sm == Sm::Sm121a && self.dev.is_integrated().unwrap_or(false),
            raw_free,
            self.ctx.memory_for_slots().ok(),
        );
        let retain_q6kp = should_retain_q6kp_with_dflash(self.tp_ep.is_some(), eff_free);
        let need_unpacked_dflash_wo = self.tp_ep.is_some()
            || self.weights.head.as_ref().is_some_and(|h| {
                dflash_needs_unpacked_lm_head(
                    h.w_output.is_q6kp() && retain_q6kp,
                    h.w_output.nvfp4_rep_sm120,
                )
            });
        let dflash_w_out = if need_unpacked_dflash_wo {
            let lm_name = if sc_tgt.tensor("output.weight").is_some() {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            let sc_f = g_tgt
                .tensor_bytes(&format!("{lm_name}.scale"))
                .ok()
                .and_then(|b| (b.len() >= 4).then(|| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
            let mut full_wo = QscLinear::upload_full(&self.ctx, sc_tgt, lm_name, sc_f, false)?;
            if dflash_needs_unpacked_lm_head(full_wo.is_q6kp(), full_wo.nvfp4_rep_sm120) {
                // `ensure_shortlist_tokens_async` copies canonical `.qsc` rows; rebuild unpacked if needed.
                let e = sc_tgt.tensor(lm_name).context("missing output.weight in sidecar")?;
                full_wo = QscLinear::from_host_streams(
                    &self.ctx,
                    full_wo.canonical,
                    sc_tgt.codes(e),
                    sc_tgt.params(e),
                    e.dims[1] as usize,
                    e.dims[0] as usize,
                    sc_f,
                )?;
            }
            Some(full_wo)
        } else {
            None
        };
        let res = self.prepare_dflash_rank_state(max_b, g_tgt, sc_tgt, Some(dflash), dflash_w_out);
        self.refresh_prefill_stage_from_free_vram();
        res
    }

    pub fn attach_dflash_tp2_worker(&mut self, max_b: usize, g_tgt: &Gguf, sc_tgt: &Sidecar) -> Result<()> {
        self.d_kv_stage = None;
        self.kv_stage_tok_cap = 0;
        let res = self.prepare_dflash_rank_state(max_b, g_tgt, sc_tgt, None, None);
        self.refresh_prefill_stage_from_free_vram();
        res
    }


    pub fn tok_hist(&self) -> &[u32] {
        &self.tok_hist
    }

    fn kv_snapshot_header(&self, ident: [u64; 3]) -> kv_snapshot::Header {
        kv_snapshot::Header {
            engine: kv_snapshot::Engine::Gguf,
            ident,
            ctx_cap: self.ctx_cap,
            kv_q8: self.kv_q8,
            n_layers: self.n_qsa_total,
            kv_tok_bytes: self.kv_tok_bytes,
            mtp: self.has_mtp,
        }
    }

    /// (index-pool row bytes, hidden bytes, MTP-current, tail base) for rows `[0..len)`. The MTP
    /// length is a parameter so a restore sizes the file from the file, not the engine's pre-restore state.
    fn kv_snapshot_geometry(&self, len: usize, mtp_kv_len: usize) -> (usize, usize, bool, usize) {
        let mtp_ok = self.has_mtp && mtp_kv_len == len && !self.skip_r1_mtp();
        (
            self.full_cfg.idx_head_dim as usize * 2,
            self.full_cfg.hc_dim() as usize * 4,
            mtp_ok,
            (len & !3) & (IDX_RAW_RING - 1),
        )
    }

    /// Pinned staging for snapshot copies, sized to the largest region of one save or restore.
    fn kv_snapshot_stage(&self, len: usize) -> Result<HostMappedBuffer> {
        let bytes = (len * self.kv_tok_bytes)
            .max(len * self.mtp_kv_tok_bytes)
            .max(self.gdn_state_bytes)
            .max(16);
        HostMappedBuffer::alloc_zeroed(&self.ctx, bytes)
    }

    /// Copy `bytes` from any device or UVA-mapped host address into the pinned stage.
    /// `cuMemcpyAsync` accepts every pointer kind (`KvBuf` may be VRAM or host RAM under `--host-kv`).
    fn read_device<'a>(&self, stage: &'a HostMappedBuffer, src: u64, bytes: usize) -> Result<&'a [u8]> {
        ensure!(bytes <= stage.len(), "stage {} < {bytes}", stage.len());
        copy_uva_async(stage.ptr(), src, bytes.max(1), &self.stream)?;
        self.stream.synchronize()?;
        Ok(&stage.host_slice()[..bytes])
    }

    /// Copy `src` from the pinned stage into any device or UVA-mapped host address.
    fn write_device(&self, stage: &mut HostMappedBuffer, dst: u64, src: &[u8]) -> Result<()> {
        ensure!(src.len() <= stage.len(), "stage {} < {}", stage.len(), src.len());
        stage.host_slice_mut()[..src.len()].copy_from_slice(src);
        // The stage is reused by the next region, so the DMA must finish before it is overwritten.
        copy_uva_async(dst, stage.ptr(), src.len(), &self.stream)?;
        self.stream.synchronize()
    }

    /// One anchor per kind in eviction-priority order, newest first. Every anchor's KV is the
    /// dumped live cache (its tokens must prefix the live history), so bank-backed anchors are
    /// saved too; ephemeral one-offs are not. A DFlash KV copy is not persisted: the restored
    /// anchor has none, so the engine resets the drafter for that restore (lossless, slower).
    fn kv_snapshot_anchor_slots(&self) -> Vec<usize> {
        use prefix_cache::{AnchorBacking, AnchorKind};
        let mut out = Vec::new();
        for kind in [
            AnchorKind::PinnedBase,
            AnchorKind::PromptEnd,
            AnchorKind::Structural,
            AnchorKind::GenEnd,
            AnchorKind::Periodic,
        ] {
            if out.len() == kv_snapshot::MAX_ANCHORS {
                break;
            }
            if let Some(si) = self
                .prefix_index
                .anchors()
                .iter()
                .enumerate()
                .filter(|(si, a)| {
                    a.kind == kind
                        && a.tokens.len() >= prefix_cache::MIN_ANCHOR_LEN
                        && self.tok_hist.starts_with(&a.tokens)
                        && !matches!(a.backing, AnchorBacking::Ephemeral)
                        && !out.contains(si)
                })
                .max_by_key(|(_, a)| a.last_used_tick)
                .map(|(si, _)| si)
            {
                out.push(si);
            }
        }
        out
    }

    /// Append anchor slot `si`'s state in host-slot layout `[gdn | gconv | pconv | mtp_h | idx_tail]`.
    fn kv_snapshot_write_anchor(&mut self, stage: &HostMappedBuffer, w: &mut Writer, si: usize, has_aux: bool) -> Result<()> {
        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        let idx_tail_bytes = self.n_qsa_total.max(1) * 4 * self.full_cfg.idx_head_dim as usize * 2;
        match &self.prefix_slots[si].storage {
            Q4AnchorStorage::Vram { d_gdn, d_gconv, d_pconv, d_mtp_h, d_idx_tail } => {
                w.bytes(self.read_device(&stage, d_gdn.ptr(), self.gdn_state_bytes)?);
                w.bytes(self.read_device(&stage, d_gconv.ptr(), self.gdn_conv_bytes)?);
                w.bytes(self.read_device(&stage, d_pconv.ptr(), self.ple_conv_bytes)?);
                if has_aux {
                    w.bytes(self.read_device(&stage, d_mtp_h.ptr(), hc_bytes)?);
                }
                w.bytes(self.read_device(&stage, d_idx_tail.ptr(), idx_tail_bytes)?);
            }
            Q4AnchorStorage::Host { buf } => {
                let s = buf.as_ref().context("host anchor slot missing buffer")?.host_slice();
                let (gdn, gconv, pconv, mtp_h, tail, _) = self.q4_anchor_host_offsets();
                w.bytes(&s[gdn..gdn + self.gdn_state_bytes]);
                w.bytes(&s[gconv..gconv + self.gdn_conv_bytes]);
                w.bytes(&s[pconv..pconv + self.ple_conv_bytes]);
                if has_aux {
                    w.bytes(&s[mtp_h..mtp_h + hc_bytes]);
                }
                w.bytes(&s[tail..tail + idx_tail_bytes]);
            }
        }
        Ok(())
    }

    /// Copy an anchor's state (`[gdn | gconv | pconv | mtp_h | idx_tail]`, `mtp_h` only when
    /// `has_aux`) into prefix slot `si`, VRAM or host storage alike.
    fn kv_snapshot_write_anchor_slot(
        &mut self,
        stage: &mut HostMappedBuffer,
        si: usize,
        has_aux: bool,
        tail_base: usize,
        state: &[u8],
    ) -> Result<()> {
        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        let idx_tail_bytes = self.n_qsa_total.max(1) * 4 * self.full_cfg.idx_head_dim as usize * 2;
        let mut cur = 0usize;
        let mut next = |n: usize| -> &[u8] {
            let s = &state[cur..cur + n];
            cur += n;
            s
        };
        let gdn = next(self.gdn_state_bytes);
        let gconv = next(self.gdn_conv_bytes);
        let pconv = next(self.ple_conv_bytes);
        let mtp_h = next(if has_aux { hc_bytes } else { 0 });
        let tail = next(idx_tail_bytes);
        ensure!(cur == state.len(), "anchor state is {} bytes, layout needs {cur}", state.len());
        let host_offsets = self.q4_anchor_host_offsets();
        let ptrs = match &self.prefix_slots[si].storage {
            Q4AnchorStorage::Vram { d_gdn, d_gconv, d_pconv, d_mtp_h, d_idx_tail } => {
                Some((d_gdn.ptr(), d_gconv.ptr(), d_pconv.ptr(), d_mtp_h.ptr(), d_idx_tail.ptr()))
            }
            Q4AnchorStorage::Host { .. } => None,
        };
        if let Some((d_gdn, d_gconv, d_pconv, d_mtp_h, d_idx_tail)) = ptrs {
            self.write_device(stage, d_gdn, gdn)?;
            self.write_device(stage, d_gconv, gconv)?;
            self.write_device(stage, d_pconv, pconv)?;
            if has_aux {
                self.write_device(stage, d_mtp_h, mtp_h)?;
            }
            self.write_device(stage, d_idx_tail, tail)?;
        } else if let Q4AnchorStorage::Host { buf } = &mut self.prefix_slots[si].storage {
            let (gdn_off, gconv_off, pconv_off, mtp_off, tail_off, total) = host_offsets;
            if buf.is_none() {
                *buf = Some(HostMappedBuffer::alloc_zeroed(&self.ctx, total)?);
            }
            let h = buf.as_mut().unwrap().host_slice_mut();
            h[gdn_off..gdn_off + gdn.len()].copy_from_slice(gdn);
            h[gconv_off..gconv_off + gconv.len()].copy_from_slice(gconv);
            h[pconv_off..pconv_off + pconv.len()].copy_from_slice(pconv);
            if has_aux {
                h[mtp_off..mtp_off + mtp_h.len()].copy_from_slice(mtp_h);
            }
            h[tail_off..tail_off + tail.len()].copy_from_slice(tail);
        }
        self.prefix_slots[si].tail_base_slot = tail_base as u32;
        Ok(())
    }

    /// Dump the live conversation: `[0..len)` KV rows, index pool and tails, the live recurrent state
    /// and up to [`kv_snapshot::MAX_ANCHORS`] anchors. The live cache is linear, so the anchors share
    /// the dumped KV and only their recurrent state is written.
    pub fn save_kv_snapshot(&mut self) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else { return Ok(false) };
        let t0 = std::time::Instant::now();
        let len = self.tok_hist.len();
        if len < prefix_cache::MIN_ANCHOR_LEN {
            eprintln!("Qwen4: kv snapshot skipped: no conversation is populated");
            return Ok(false);
        }
        let header = self.kv_snapshot_header(ident);
        let anchors = self.kv_snapshot_anchor_slots();
        let (idx_hd_bytes, hc_bytes, mtp_ok, tail_base) = self.kv_snapshot_geometry(len, self.mtp_kv_len);
        ensure!(!mtp_ok || self.d_mtp_kv_cache.is_some(), "MTP KV cache missing for an MTP snapshot");
        let (trunk_layers, aux_layers) = q4_qsa_layer_ranges(self.n_qsa_trunk, self.n_qsa_total, true, mtp_ok);
        let stage = self.kv_snapshot_stage(len)?;
        self.ctx.bind()?;
        let mut w = Writer::new(&header);
        w.usize(len);
        w.usize(if mtp_ok { self.mtp_kv_len } else { 0 });
        w.u64(self.prefix_index.tick());
        w.tokens(&self.tok_hist);
        let kv_layer = self.ctx_cap * self.kv_tok_bytes;
        for l in 0..self.n_qsa_trunk {
            let src = self.d_kv_cache.ptr() + (l * kv_layer) as u64;
            w.bytes(self.read_device(&stage, src, len * self.kv_tok_bytes)?);
        }
        if mtp_ok {
            if let Some(mtp_kv) = &self.d_mtp_kv_cache {
                w.bytes(self.read_device(&stage, mtp_kv.ptr(), len * self.mtp_kv_tok_bytes)?);
            }
        }
        let pool_layer = self.ctx_cap / 4 * idx_hd_bytes;
        let ring_layer = IDX_RAW_RING * idx_hd_bytes;
        for l in trunk_layers.clone().chain(aux_layers.clone()) {
            w.bytes(self.read_device(&stage, self.d_idx_pool.ptr() + (l * pool_layer) as u64, (len / 4) * idx_hd_bytes)?);
            let tail = self.d_idx_raw.ptr() + (l * ring_layer + tail_base * idx_hd_bytes) as u64;
            w.bytes(self.read_device(&stage, tail, 4 * idx_hd_bytes)?);
        }
        let live = self.live_slot;
        w.bytes(self.read_device(&stage, self.d_gdn_state.ptr() + (live * self.gdn_state_bytes) as u64, self.gdn_state_bytes)?);
        w.bytes(self.read_device(&stage, self.d_gdn_conv.ptr() + (live * self.gdn_conv_bytes) as u64, self.gdn_conv_bytes)?);
        w.bytes(self.read_device(&stage, self.d_ple_conv.ptr() + (live * self.ple_conv_bytes) as u64, self.ple_conv_bytes)?);
        if mtp_ok {
            w.bytes(self.read_device(&stage, self.scratch.d_mtp_h_in.ptr(), hc_bytes)?);
        }
        w.usize(anchors.len());
        for &si in &anchors {
            let a = self.prefix_index.anchors()[si].clone();
            w.u64(a.kind as u64);
            w.bool(a.has_aux);
            w.u64(a.session_key.unwrap_or(0));
            w.u64(a.last_used_tick);
            w.u64(self.prefix_slots[si].tail_base_slot as u64);
            w.usize(a.tokens.len());
            w.tokens(&a.tokens);
            self.kv_snapshot_write_anchor(&stage, &mut w, si, a.has_aux)?;
            eprintln!("Qwen4: kv snapshot anchor {:?} @{} tokens", a.kind, a.tokens.len());
        }
        let bytes = w.finish();
        kv_snapshot::write_atomic(&path, &bytes)?;
        eprintln!(
            "Qwen4: saved kv snapshot {} ({} tokens, {} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            len,
            anchors.len(),
            bytes.len() as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload the conversation dumped by the previous process into the live cache and recreate
    /// its anchors. A missing file is a cold start; a mismatched or corrupt file resets the engine cold.
    pub fn restore_kv_snapshot(&mut self) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else { return Ok(false) };
        let t0 = std::time::Instant::now();
        let header = self.kv_snapshot_header(ident);
        let bytes = match kv_snapshot::load(&path, &header) {
            Ok(Some(b)) => b,
            Ok(None) => return Ok(false),
            Err(e) => {
                eprintln!("Qwen4: kv snapshot {} ignored: {e:#}", path.display());
                return Ok(false);
            }
        };
        let n_anchors = match self.apply_kv_snapshot(&bytes) {
            Ok(n) => n,
            Err(e) => {
                eprintln!("Qwen4: kv snapshot {} ignored: {e:#}", path.display());
                self.reset()?;
                return Ok(false);
            }
        };
        eprintln!(
            "Qwen4: restored kv snapshot {} ({} tokens, {n_anchors} anchors, {:.1} MiB) in {:.1} ms",
            path.display(),
            self.tok_hist.len(),
            bytes.len() as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Body of [`Self::restore_kv_snapshot`] once the header is validated; returns the anchor count.
    fn apply_kv_snapshot(&mut self, bytes: &[u8]) -> Result<usize> {
        use prefix_cache::AnchorKind;
        self.ctx.bind()?;
        let mut r = Reader::new(bytes)?;
        let len = r.usize()?;
        let mtp_kv_len = r.usize()?;
        let tick = r.u64()?;
        ensure!(
            len >= prefix_cache::MIN_ANCHOR_LEN && len <= self.ctx_cap && mtp_kv_len <= len,
            "bank holds {len} tokens with {mtp_kv_len} MTP rows (ctx {})",
            self.ctx_cap
        );
        ensure!(!self.has_mtp || mtp_kv_len == 0 || mtp_kv_len == len, "MTP rows {mtp_kv_len} of {len}");
        let tokens = r.tokens(len)?;
        let (idx_hd_bytes, hc_bytes, mtp_ok, tail_base) = self.kv_snapshot_geometry(len, mtp_kv_len);
        let (trunk_layers, aux_layers) = q4_qsa_layer_ranges(self.n_qsa_trunk, self.n_qsa_total, true, mtp_ok);
        let pool_blocks = len / 4;
        let mut stage = self.kv_snapshot_stage(len)?;
        self.reset_live()?;
        let kv_layer = self.ctx_cap * self.kv_tok_bytes;
        for l in 0..self.n_qsa_trunk {
            let dst = self.d_kv_cache.ptr() + (l * kv_layer) as u64;
            self.write_device(&mut stage, dst, r.bytes(len * self.kv_tok_bytes)?)?;
        }
        if mtp_ok {
            let dst = self.d_mtp_kv_cache.as_ref().context("MTP KV missing")?.ptr();
            self.write_device(&mut stage, dst, r.bytes(len * self.mtp_kv_tok_bytes)?)?;
        }
        let pool_layer = self.ctx_cap / 4 * idx_hd_bytes;
        let ring_layer = IDX_RAW_RING * idx_hd_bytes;
        for l in trunk_layers.clone().chain(aux_layers.clone()) {
            self.write_device(&mut stage, self.d_idx_pool.ptr() + (l * pool_layer) as u64, r.bytes(pool_blocks * idx_hd_bytes)?)?;
            let tail = self.d_idx_raw.ptr() + (l * ring_layer + tail_base * idx_hd_bytes) as u64;
            self.write_device(&mut stage, tail, r.bytes(4 * idx_hd_bytes)?)?;
        }
        self.write_device(&mut stage, self.d_gdn_state.ptr(), r.bytes(self.gdn_state_bytes)?)?;
        self.write_device(&mut stage, self.d_gdn_conv.ptr(), r.bytes(self.gdn_conv_bytes)?)?;
        self.write_device(&mut stage, self.d_ple_conv.ptr(), r.bytes(self.ple_conv_bytes)?)?;
        if mtp_ok {
            self.write_device(&mut stage, self.scratch.d_mtp_h_in.ptr(), r.bytes(hc_bytes)?)?;
        }
        self.stream.synchronize()?;
        self.tok_hist = tokens;
        self.mtp_kv_len = if mtp_ok { mtp_kv_len } else { 0 };
        self.prefix_index.record_live_written(0, &self.tok_hist, mtp_ok);
        self.prefix_index.set_tick(tick);

        let n_anchors = r.usize()?;
        ensure!(n_anchors <= kv_snapshot::MAX_ANCHORS, "{n_anchors} anchors");
        let mut restored = 0usize;
        for _ in 0..n_anchors {
            let kind = match r.u64()? {
                0 => AnchorKind::GenEnd,
                1 => AnchorKind::Periodic,
                2 => AnchorKind::Structural,
                3 => AnchorKind::PromptEnd,
                4 => AnchorKind::PinnedBase,
                k => bail!("anchor kind {k}"),
            };
            // Size the anchor state from the file's own flag; aux is only usable when the MTP rows were restored.
            let has_aux_file = r.bool()?;
            let has_aux = has_aux_file && mtp_ok;
            let session = r.u64()?;
            let session_key = (session != 0).then_some(session);
            // Anchor tick only ordered the save; `commit_save` stamps the restored anchor afresh.
            r.u64()?;
            let tail_base = r.usize()?;
            let tok_len = r.usize()?;
            ensure!(tok_len >= prefix_cache::MIN_ANCHOR_LEN && tok_len <= len, "anchor holds {tok_len} of {len} tokens");
            let atokens = r.tokens(tok_len)?;
            let anchor_state = r.bytes(
                self.gdn_state_bytes + self.gdn_conv_bytes + self.ple_conv_bytes
                    + if has_aux_file { hc_bytes } else { 0 }
                    + self.n_qsa_total.max(1) * 4 * idx_hd_bytes,
            )?.to_vec();
            if !self.tok_hist.starts_with(&atokens) {
                eprintln!("Qwen4: kv snapshot anchor {} is not a prefix of the conversation; skipped", kind as u64);
                continue;
            }
            // Same admission as a live save: bind the anchor to a host KV bank when the restored
            // live rows fit one, so it survives later live resets instead of living only in the cache.
            let can_bank = self.host_bank_max_tokens > 0 && tok_len <= self.host_bank_max_tokens;
            let eff_kind = if kind == AnchorKind::PinnedBase && !can_bank { AnchorKind::Structural } else { kind };
            let Some(plan) = self.prefix_index.plan_save(&self.tok_hist[..tok_len], eff_kind, has_aux, session_key, can_bank)
            else {
                eprintln!("Qwen4: kv snapshot anchor {} did not plan; skipped", eff_kind as u64);
                continue;
            };
            self.prefix_index.pre_invalidate_for_save(&plan);
            if let Some(bs) = plan.bank_sync {
                if bs.sync_from < bs.sync_to {
                    self.copy_kv_bank_range(bs.bank_id, bs.sync_from, bs.sync_to, true, false, true)?;
                }
                if let Some(aux_from) = bs.sync_aux_from {
                    if aux_from < bs.sync_to {
                        self.copy_kv_bank_range(bs.bank_id, aux_from, bs.sync_to, false, true, true)?;
                    }
                }
            }
            self.kv_snapshot_write_anchor_slot(&mut stage, plan.anchor_slot, has_aux, tail_base, &anchor_state)?;
            self.prefix_index.commit_save(
                &plan,
                &self.tok_hist[..tok_len],
                eff_kind,
                session_key,
                eff_kind == AnchorKind::PromptEnd,
                false,
            );
            self.prefix_slots[plan.anchor_slot].df_kv_copy = None;
            restored += 1;
        }
        r.finish()?;
        Ok(restored)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.reset_live()?;
        self.prefix_index.clear_all();
        for bank in &mut self.host_kv_banks {
            bank.pages.clear();
        }
        if let Some(df) = &mut self.dflash {
            if let Some(ref mut d) = df.dflash {
                d.reset();
            }
        }
        for ps in &mut self.prefix_slots {
            ps.df_kv_copy = None;
        }
        Ok(())
    }

    fn record_kv_written(&mut self, pos0: usize, toks: &[u32], with_mtp: bool) {
        self.prefix_index.record_live_written(pos0, toks, with_mtp);
    }

    pub fn save_prefix_ckpt(&mut self, with_mtp: bool) -> Result<()> {
        self.save_prefix_ckpt_kind(with_mtp, prefix_cache::AnchorKind::PromptEnd, true)
    }

    /// Copy the live recurrent/index-tail/aux snapshot of `tok_hist[..len]` into
    /// `prefix_slots[slot_idx]`, allocating the host anchor buffer lazily. Shared by the
    /// persistent and ephemeral anchor writers so both snapshot the identical state.
    fn write_q4_anchor_snapshot(
        &mut self,
        slot_idx: usize,
        len: usize,
        copy_recurrent: bool,
        copy_aux: bool,
    ) -> Result<()> {
        if !copy_recurrent && !copy_aux {
            return Ok(());
        }
        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        let idx_hd_bytes = self.full_cfg.idx_head_dim as usize * 2;
        let tail_base = ((len & !3) & (IDX_RAW_RING - 1)) as u64;
        let ring_layer_bytes = IDX_RAW_RING * idx_hd_bytes;
        let tail_layer_bytes = 4 * idx_hd_bytes;
        let (gdn_off, gconv_off, pconv_off, mtp_h_off, idx_tail_off, anchor_host_bytes) =
            self.q4_anchor_host_offsets();

        if let Q4AnchorStorage::Host { buf } = &mut self.prefix_slots[slot_idx].storage {
            if buf.is_none() {
                *buf = Some(HostMappedBuffer::alloc_zeroed(&self.ctx, anchor_host_bytes)?);
            }
        }
        let (gdn_dst, gconv_dst, pconv_dst, mtp_h_dst, idx_tail_dst, is_vram) =
            match &self.prefix_slots[slot_idx].storage {
                Q4AnchorStorage::Vram { d_gdn, d_gconv, d_pconv, d_mtp_h, d_idx_tail } => (
                    d_gdn.ptr(),
                    d_gconv.ptr(),
                    d_pconv.ptr(),
                    d_mtp_h.ptr(),
                    d_idx_tail.ptr(),
                    true,
                ),
                Q4AnchorStorage::Host { buf } => {
                    let base = buf.as_ref().unwrap().ptr();
                    (
                        base + gdn_off as u64,
                        base + gconv_off as u64,
                        base + pconv_off as u64,
                        base + mtp_h_off as u64,
                        base + idx_tail_off as u64,
                        false,
                    )
                }
            };
        let copy_fn = |dst: u64, src: u64, bytes: usize| -> Result<()> {
            if is_vram {
                copy_dtod_async(dst, src, bytes, &self.stream)
            } else {
                copy_uva_async(dst, src, bytes, &self.stream)
            }
        };
        let do_aux = copy_aux && !self.skip_r1_mtp();
        let (trunk_tail_layers, aux_tail_layers) =
            q4_qsa_layer_ranges(self.n_qsa_trunk, self.n_qsa_total, copy_recurrent, do_aux);
        if copy_recurrent {
            copy_fn(
                gdn_dst,
                self.d_gdn_state.ptr() + (self.live_slot * self.gdn_state_bytes) as u64,
                self.gdn_state_bytes,
            )?;
            copy_fn(
                gconv_dst,
                self.d_gdn_conv.ptr() + (self.live_slot * self.gdn_conv_bytes) as u64,
                self.gdn_conv_bytes,
            )?;
            copy_fn(
                pconv_dst,
                self.d_ple_conv.ptr() + (self.live_slot * self.ple_conv_bytes) as u64,
                self.ple_conv_bytes,
            )?;
            for l in trunk_tail_layers {
                copy_fn(
                    idx_tail_dst + (l * tail_layer_bytes) as u64,
                    self.d_idx_raw.ptr() + (l * ring_layer_bytes) as u64 + tail_base * idx_hd_bytes as u64,
                    tail_layer_bytes,
                )?;
            }
        }
        if do_aux {
            copy_fn(mtp_h_dst, self.scratch.d_mtp_h_in.ptr(), hc_bytes)?;
            for l in aux_tail_layers {
                copy_fn(
                    idx_tail_dst + (l * tail_layer_bytes) as u64,
                    self.d_idx_raw.ptr() + (l * ring_layer_bytes) as u64 + tail_base * idx_hd_bytes as u64,
                    tail_layer_bytes,
                )?;
            }
        }
        if copy_recurrent || copy_aux {
            self.prefix_slots[slot_idx].tail_base_slot = tail_base as u32;
        }
        Ok(())
    }

    pub(crate) fn save_prefix_ckpt_kind(
        &mut self,
        with_mtp: bool,
        kind: prefix_cache::AnchorKind,
        sync_bank: bool,
    ) -> Result<()> {
        let len = self.tok_hist.len();
        if len < prefix_cache::MIN_ANCHOR_LEN || self.prefix_slots.is_empty() {
            return Ok(());
        }
        let mtp_ok = with_mtp && self.has_mtp && self.mtp_kv_len == len;
        let can_bank = self.host_bank_max_tokens > 0 && len <= self.host_bank_max_tokens;
        let eff_kind = if kind == prefix_cache::AnchorKind::PinnedBase && !can_bank {
            prefix_cache::AnchorKind::Structural
        } else {
            kind
        };
        let eff_sync_bank = sync_bank && can_bank;
        let session_key = self.prompt_hints.session_key;

        let Some(plan) = self.prefix_index.plan_save(
            &self.tok_hist,
            eff_kind,
            mtp_ok,
            session_key,
            eff_sync_bank,
        ) else {
            return Ok(());
        };
        self.prefix_index.pre_invalidate_for_save(&plan);

        self.ctx.bind()?;
        if let Some(bs) = plan.bank_sync {
            if bs.sync_from < bs.sync_to {
                self.copy_kv_bank_range(bs.bank_id, bs.sync_from, bs.sync_to, true, false, true)?;
            }
            if let Some(aux_from) = bs.sync_aux_from {
                if aux_from < bs.sync_to {
                    self.copy_kv_bank_range(bs.bank_id, aux_from, bs.sync_to, false, true, true)?;
                }
            }
        }
        self.write_q4_anchor_snapshot(plan.anchor_slot, len, plan.copy_recurrent, plan.copy_aux)?;

        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        let is_prompt_end = eff_kind == prefix_cache::AnchorKind::PromptEnd;
        self.prefix_index.commit_save(
            &plan,
            &self.tok_hist,
            eff_kind,
            session_key,
            is_prompt_end,
            false,
        );
        // A DFlash drafter's KV snapshot rides with its anchor; a drafter that has not committed
        // `len` tokens has none to bind, and the slot keeps `None` so a later restore will not
        // hand the drafter a foreign request's KV.
        let df_snap = match self.dflash.as_ref().and_then(|df| df.dflash.as_ref()) {
            Some(d) if d.committed_len >= len => Some(d.snapshot_kv(&self.stream, len)?),
            _ => None,
        };
        let slot = plan.anchor_slot;
        self.prefix_slots[slot].df_kv_copy = df_snap;
        Ok(())
    }

    /// Save the one-off shared `/v1/decisions` state prefix as an ephemeral (live-only,
    /// non-persistent) anchor: no host KV bank is chosen, synced, or evicted, so a decision
    /// prime can never displace a chat session's warm conversation bank.
    fn save_prefix_ckpt_ephemeral(&mut self, with_mtp: bool) -> Result<()> {
        let len = self.tok_hist.len();
        if len < prefix_cache::MIN_ANCHOR_LEN || self.prefix_slots.is_empty() {
            return Ok(());
        }
        let mtp_ok = with_mtp && self.has_mtp && self.mtp_kv_len == len;
        let Some(plan) = self.prefix_index.plan_save_ephemeral(&self.tok_hist, mtp_ok) else {
            return Ok(());
        };
        self.prefix_index.pre_invalidate_for_save(&plan);

        self.ctx.bind()?;
        self.write_q4_anchor_snapshot(plan.anchor_slot, len, plan.copy_recurrent, plan.copy_aux)?;

        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        let df_snap = match self.dflash.as_ref().and_then(|df| df.dflash.as_ref()) {
            Some(d) if d.committed_len >= len => Some(d.snapshot_kv(&self.stream, len)?),
            _ => None,
        };
        let slot = plan.anchor_slot;
        self.prefix_slots[slot].df_kv_copy = df_snap;
        self.prefix_index.commit_save(
            &plan,
            &self.tok_hist,
            prefix_cache::AnchorKind::PromptEnd,
            None,
            true,
            false,
        );
        Ok(())
    }

    pub fn restore_prefix_or_reset(&mut self, prompt: &[u32], need_mtp: bool) -> Result<usize> {
        self.restore_prefix_or_reset_ex(prompt, need_mtp, false)
    }

    pub fn restore_prefix_or_reset_ex(&mut self, prompt: &[u32], need_mtp: bool, allow_exact: bool) -> Result<usize> {
        let (plan_opt, report) = self.prefix_index.plan_restore(prompt, need_mtp, true, allow_exact);
        self.last_prefix_report = report;

        let Some(plan) = plan_opt else {
            if self.prefix_index.banked() || self.prefix_index.base_bank_id().is_some() {
                self.reset_live()?;
            } else {
                self.reset()?;
            }
            return Ok(0);
        };

        let si = plan.anchor_slot;
        let l = plan.len;
        self.ctx.bind()?;
        if let Some(CudaPleStore::HostPread { table }) = &self.ple {
            table.lock().unwrap().finish_prefetch();
        }
        if plan.need_kv_copy {
            if let Some(bi) = plan.bank_id {
                self.copy_kv_bank_range(bi, 0, l, true, plan.restore_aux, false)?;
            }
        }

        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        let idx_hd_bytes = self.full_cfg.idx_head_dim as usize * 2;
        let ring_layer_bytes = IDX_RAW_RING * idx_hd_bytes;
        let tail_layer_bytes = 4 * idx_hd_bytes;
        let (gdn_off, gconv_off, pconv_off, mtp_h_off, idx_tail_off, _) =
            self.q4_anchor_host_offsets();
        let tail_base_slot = self.prefix_slots[si].tail_base_slot;
        let (gdn_src, gconv_src, pconv_src, mtp_h_src, idx_tail_src, is_vram) =
            match &self.prefix_slots[si].storage {
                Q4AnchorStorage::Vram { d_gdn, d_gconv, d_pconv, d_mtp_h, d_idx_tail } => (
                    d_gdn.ptr(),
                    d_gconv.ptr(),
                    d_pconv.ptr(),
                    d_mtp_h.ptr(),
                    d_idx_tail.ptr(),
                    true,
                ),
                Q4AnchorStorage::Host { buf } => {
                    let base = buf.as_ref().context("host anchor slot missing buffer")?.ptr();
                    (
                        base + gdn_off as u64,
                        base + gconv_off as u64,
                        base + pconv_off as u64,
                        base + mtp_h_off as u64,
                        base + idx_tail_off as u64,
                        false,
                    )
                }
            };
        let copy_fn = |dst: u64, src: u64, bytes: usize| -> Result<()> {
            if is_vram {
                copy_dtod_async(dst, src, bytes, &self.stream)
            } else {
                copy_uva_async(dst, src, bytes, &self.stream)
            }
        };
        let do_aux = plan.restore_aux && !self.skip_r1_mtp();
        let (trunk_tail_layers, aux_tail_layers) =
            q4_qsa_layer_ranges(self.n_qsa_trunk, self.n_qsa_total, true, do_aux);
        copy_fn(self.d_gdn_state.ptr(), gdn_src, self.gdn_state_bytes)?;
        copy_fn(self.d_gdn_conv.ptr(), gconv_src, self.gdn_conv_bytes)?;
        copy_fn(self.d_ple_conv.ptr(), pconv_src, self.ple_conv_bytes)?;
        for layer in trunk_tail_layers {
            copy_fn(
                self.d_idx_raw.ptr() + (layer * ring_layer_bytes) as u64 + (tail_base_slot as u64) * idx_hd_bytes as u64,
                idx_tail_src + (layer * tail_layer_bytes) as u64,
                tail_layer_bytes,
            )?;
        }
        if do_aux {
            copy_fn(self.scratch.d_mtp_h_in.ptr(), mtp_h_src, hc_bytes)?;
            for layer in aux_tail_layers {
                copy_fn(
                    self.d_idx_raw.ptr() + (layer * ring_layer_bytes) as u64 + (tail_base_slot as u64) * idx_hd_bytes as u64,
                    idx_tail_src + (layer * tail_layer_bytes) as u64,
                    tail_layer_bytes,
                )?;
            }
        }
        // Both TP ranks restore the same trunk prefix `l`; Rank 0 syncs DFlash KV when the anchor
        // carries a snapshot covering `l`, or resets DFlash and degrades this turn to non-DFlash decode.
        if let Some(ref mut d) = self.dflash.as_mut().and_then(|df| df.dflash.as_mut()) {
            if let Some(snap) = self.prefix_slots[si].df_kv_copy.as_ref().filter(|s| s.pos >= l) {
                d.restore_kv(&self.stream, snap)?;
                d.committed_len = l;
            } else {
                d.reset();
                self.last_prefix_report.degraded_spec = true;
            }
        }
        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        self.live_slot = 0;
        self.tok_hist.clear();
        self.tok_hist.extend_from_slice(&prompt[..l]);
        self.suffix.clear();
        self.suffix.push_tokens(&prompt[..l]);
        self.prefix_index.commit_restore(&plan, prompt);
        // Mode-decoupling invariant: `mtp_kv_len` mirrors exact surviving aux KV length, never wiped!
        // A trunk-only restore leaves `d_mtp_h_in` holding a foreign request's hidden state, so
        // the aux KV must not be considered synced at the restore boundary.
        self.mtp_kv_len = if plan.restore_aux {
            self.prefix_index.live_aux_kv_tokens().len()
        } else {
            0
        };
        self.ple_io_secs = 0.0;
        self.last_prefix_hit = l;
        Ok(l)
    }

    /// Seed OpenAI `"prediction"` / `BurstEdit` shadow token views into `self.suffix` BEFORE the
    /// live prompt prefix `prompt[..hit]` so `prefill(&prompt[hit..])` leaves `self.suffix.hist`
    /// ending with the exact live prompt tail and subsequent requests reset cleanly.
    pub fn seed_prediction_before_prefill(
        &mut self,
        prompt: &[u32],
        hit: usize,
        prediction_tokens: Option<&[u32]>,
        shadow_views: &[Vec<u32>],
    ) {
        if prediction_tokens.is_none_or(<[u32]>::is_empty) && shadow_views.is_empty() {
            return;
        }
        self.suffix.clear();
        if let Some(pt) = prediction_tokens {
            self.suffix.push_seed_view(pt);
        }
        for sv in shadow_views {
            self.suffix.push_seed_view(sv);
        }
        let end = hit.min(prompt.len());
        self.suffix.push_tokens(&prompt[..end]);
    }

    fn plan_mid_prefill_anchors(&self, pos0: usize, suffix_len: usize) -> Vec<(usize, prefix_cache::AnchorKind)> {
        if self.prefix_slots.len() < 2 || self.suppress_interior_anchors.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let max_periodic = self.prefix_slots.len().saturating_sub(2).min(6);
        self.prompt_hints.plan_prefill_anchors(
            pos0 + suffix_len,
            pos0,
            1,
            self.chunk.max(2048),
            max_periodic,
        )
    }

    // ======================= Core Device Body Launchers =======================

    #[inline]
    fn splitk_scratch(&self) -> Option<(u64, usize)> {
        Some((self.scratch.d_exp_partials.ptr(), self.scratch.d_exp_partials.len()))
    }

    #[inline]
    fn lcfg<'a>(&self, grid: [u32; 3], block: [u32; 3], stream: &'a Stream, m: usize) -> LaunchConfig<'a> {
        let mut cfg = LaunchConfig::new(grid, block, stream);
        cfg.pdl = m <= 4 && qsc_pdl_enabled();
        cfg
    }

    #[inline]
    fn hc_xn_bf16_prefill(&self, m: usize) -> bool {
        let e = self.full_cfg.n_embd;
        m >= 64
            && (e & 127) == 0
            && e > 0
            && e <= 4096
            && std::env::var("LUNATIC_HC_FAST").ok().as_deref() != Some("0")
            && std::env::var("LUNATIC_HC_GATE_FP32").ok().as_deref() != Some("1")
    }

    #[inline]
    fn linear_needs_bf16_x(w: &QscLinear) -> bool {
        matches!(w.canonical, Canonical::F32 | Canonical::F16 | Canonical::Bf16 | Canonical::Nvfp4)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_hc_mix(
        &self,
        m: usize,
        res_ptr: u64,
        norm_w_ptr: u64,
        w_down: &QscLinear,
        w_up: &QscLinear,
        has_inject: bool,
        skip_norm: bool,
        need_cur_f32: bool,
        need_cur_bf16: bool,
    ) -> Result<()> {
        let e = self.full_cfg.n_embd as i32;
        let hc = self.full_cfg.hc_mult as i32;
        let lr = self.full_cfg.hc_low_rank as i32;
        let inv_hc = 1.0f32 / hc as f32;
        let cur_f32_ptr = if need_cur_f32 { self.scratch.d_cur_f32.ptr() } else { 0 };
        let cur_bf16_ptr = if need_cur_bf16 { self.scratch.d_cur_bf16.ptr() } else { 0 };

        // E9-HC fast path: saturated 1-CTA/row `w_down` + fused `SiLU + w_up + gate_mix + Q8_1_16` for `Q8_0`
        // and mixed `(w_down = Q8_0, w_up = Q6_K)` (`m <= 16`), plus R3-B1 `Q5_K`/`Q4_K` twin (`m <= 4`).
        let is_q8_hc = w_down.canonical == Canonical::Q8 && w_up.canonical == Canonical::Q8;
        let is_q8_q6k_hc = w_down.canonical == Canonical::Q8
            && w_up.canonical == Canonical::Q6K
            && !w_up.is_q6kp()
            && lr == 256
            && hc == 4;
        let blk40_fast = m <= 4
            && ((hc * e) & 255) == 0
            && std::env::var("LUNATIC_BLK40_FAST").ok().as_deref() != Some("0");
        let is_q5k_hc = blk40_fast && w_down.canonical == Canonical::Q5K && w_up.canonical == Canonical::Q5K;
        let is_q4k_hc = blk40_fast && w_down.canonical == Canonical::Q4K && w_up.canonical == Canonical::Q4K;
        let max_fused_m = if !self.kernels.sm.has_imma_s8() && ((is_q8_hc && lr == 256) || is_q8_q6k_hc) {
            16
        } else {
            8
        };
        let use_fused_hc = std::env::var("LUNATIC_FUSED_HC_Q8").ok().as_deref() != Some("0")
            && m <= max_fused_m
            && (lr == 256 || (lr == 320 && hc == 4 && is_q8_hc))
            && (e & 31) == 0
            && (is_q8_hc || is_q8_q6k_hc || is_q5k_hc || is_q4k_hc)
            && w_down.params.is_some()
            && w_up.params.is_some()
            && w_down.cols == (hc * e) as usize
            && w_up.cols == lr as usize;
        let skip_xn_bf16_norm = use_fused_hc || w_down.canonical == Canonical::Q8;
        let xn_bf16_pf = !use_fused_hc && self.hc_xn_bf16_prefill(m);

        if !skip_norm {
            let mut hn = Q4HcArgs {
                res_hc: res_ptr,
                norm_w: norm_w_ptr,
                out_f32: self.scratch.d_xn_f32.ptr(),
                out_bf16: if skip_xn_bf16_norm { 0 } else { self.scratch.d_xn_bf16.ptr() },
                out_q8: self.scratch.d_xn_q8.ptr(),
                out_ds: self.scratch.d_xn_ds.ptr(),
                m: m as i32,
                n_embd: e,
                hc,
                flags: if xn_bf16_pf { 2 } else { 0 },
                eps: self.full_cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                if (hn.n_embd & 127) == 0 && hn.n_embd > 0 && hn.n_embd <= 4096 {
                    let tpb = (hn.n_embd / 4) as u32;
                    self.kernels.launch("q4_hc_norm_q8_v4", &self.lcfg([hc as u32, m as u32, 1], [tpb, 1, 1], &self.stream, m), &mut hn)?;
                } else {
                    self.kernels.launch("q4_hc_norm_q8", &self.lcfg([hc as u32, m as u32, 1], [256, 1, 1], &self.stream, m), &mut hn)?;
                }
            }
        }

        if use_fused_hc {
            let mut hd = Q4HcArgs {
                tokens: w_down.codes.ptr(),
                embed_w: w_down.params.as_ref().unwrap().ptr(),
                norm_w: w_down.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                inject_w: self.scratch.d_inject_w.ptr(),
                out_f32: self.scratch.d_lo_inj.ptr(),
                out_q8: self.scratch.d_xn_q8.ptr(),
                out_ds: self.scratch.d_xn_ds.ptr(),
                m: m as i32,
                n_embd: hc * e,
                hc,
                low_rank: lr,
                stride: w_down.rows as i32,
                flags: i32::from(has_inject),
                inv_hc,
                ..Default::default()
            };
            if is_q5k_hc || is_q4k_hc {
                let dn_k = match (is_q5k_hc, m) {
                    (true, 1) => "q4_hc_down_q5k_m1",
                    (true, 2) => "q4_hc_down_q5k_m2",
                    (true, 3) => "q4_hc_down_q5k_m3",
                    (true, _) => "q4_hc_down_q5k_m4",
                    (false, 1) => "q4_hc_down_q4k_m1",
                    (false, 2) => "q4_hc_down_q4k_m2",
                    (false, 3) => "q4_hc_down_q4k_m3",
                    (false, _) => "q4_hc_down_q4k_m4",
                };
                unsafe {
                    self.kernels.launch(dn_k, &LaunchConfig::new([w_down.rows as u32, 1, 1], [256, 1, 1], &self.stream), &mut hd)?;
                }
                let mut hu = Q4HcArgs {
                    tokens: w_up.codes.ptr(),
                    embed_w: w_up.params.as_ref().unwrap().ptr(),
                    res_hc: self.scratch.d_xn_f32.ptr(),
                    sub_in: self.scratch.d_lo_inj.ptr(),
                    norm_w: w_up.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                    out_f32: cur_f32_ptr,
                    out_bf16: cur_bf16_ptr,
                    out_q8: self.scratch.d_cur_q8.ptr(),
                    out_ds: self.scratch.d_cur_ds.ptr(),
                    m: m as i32,
                    n_embd: e,
                    hc,
                    low_rank: lr,
                    stride: w_down.rows as i32,
                    inv_hc,
                    ..Default::default()
                };
                let up_k = match (is_q5k_hc, m) {
                    (true, 1) => "q4_hc_up_mix_q5k_m1",
                    (true, 2) => "q4_hc_up_mix_q5k_m2",
                    (true, 3) => "q4_hc_up_mix_q5k_m3",
                    (true, _) => "q4_hc_up_mix_q5k_m4",
                    (false, 1) => "q4_hc_up_mix_q4k_m1",
                    (false, 2) => "q4_hc_up_mix_q4k_m2",
                    (false, 3) => "q4_hc_up_mix_q4k_m3",
                    (false, _) => "q4_hc_up_mix_q4k_m4",
                };
                return unsafe {
                    self.kernels.launch(up_k, &LaunchConfig::new([(e as u32) / 32, 1, 1], [256, 1, 1], &self.stream), &mut hu)
                };
            }
            let hc_fast = std::env::var("LUNATIC_HC_FAST").ok().as_deref() != Some("0");
            let use_512_hc = is_q8_hc && std::env::var("LUNATIC_HC_512").ok().as_deref() != Some("0");
            let hc_v3 = hc_fast
                && is_q8_hc
                && lr == 256
                && std::env::var("LUNATIC_HC_V3").ok().as_deref() != Some("0")
                && (m <= 4 || (m <= 8 && use_512_hc))
                && hc == 4
                && (e & 31) == 0;
            if hc_v3 {
                let use_4r = hc * e == 8192
                    && is_q8_hc
                    && std::env::var("LUNATIC_HC_4R").ok().as_deref() != Some("0");
                if use_4r {
                    let dn_k = match m {
                        1 => "q4_hc_down_q8_4r_m1",
                        2 => "q4_hc_down_q8_4r_m2",
                        3 => "q4_hc_down_q8_4r_m3",
                        4 => "q4_hc_down_q8_4r_m4",
                        _ => "q4_hc_down_q8_4r_m8",
                    };
                    let gx = (w_down.rows as u32).div_ceil(4);
                    unsafe {
                        self.kernels.launch(dn_k, &crate::qsc_cuda::pdl_cfg([gx, 1, 1], [512, 1, 1], &self.stream, m <= 4), &mut hd)?;
                    }
                } else {
                    let dn_k = match m {
                        1 => "q4_hc_down_q8_m1",
                        2 => "q4_hc_down_q8_m2",
                        3 => "q4_hc_down_q8_m3",
                        4 => "q4_hc_down_q8_m4",
                        _ => "q4_hc_down_q8_m8",
                    };
                    unsafe {
                        self.kernels.launch(dn_k, &LaunchConfig::new([w_down.rows as u32, 1, 1], [256, 1, 1], &self.stream), &mut hd)?;
                    }
                }
                let mut hu = Q4HcArgs {
                    tokens: w_up.codes.ptr(),
                    embed_w: w_up.params.as_ref().unwrap().ptr(),
                    res_hc: self.scratch.d_xn_f32.ptr(),
                    sub_in: self.scratch.d_lo_inj.ptr(),
                    norm_w: w_up.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                    out_f32: cur_f32_ptr,
                    out_bf16: cur_bf16_ptr,
                    out_q8: self.scratch.d_cur_q8.ptr(),
                    out_ds: self.scratch.d_cur_ds.ptr(),
                    m: m as i32,
                    n_embd: e,
                    hc,
                    low_rank: lr,
                    stride: w_down.rows as i32,
                    inv_hc,
                    ..Default::default()
                };
                if use_512_hc {
                    let up_k = match m {
                        1 => "q4_hc_up_mix_q8_lr256_m1",
                        2 => "q4_hc_up_mix_q8_lr256_m2",
                        3 => "q4_hc_up_mix_q8_lr256_m3",
                        4 => "q4_hc_up_mix_q8_lr256_m4",
                        _ => "q4_hc_up_mix_q8_lr256_m8",
                    };
                    return unsafe {
                        self.kernels.launch(up_k, &crate::qsc_cuda::pdl_cfg([(e as u32) / 32, 1, 1], [512, 1, 1], &self.stream, m <= 4), &mut hu)
                    };
                }
                let up_k = match m {
                    1 => "q4_hc_up_mix_q8_u4_m1",
                    2 => "q4_hc_up_mix_q8_u4_m2",
                    3 => "q4_hc_up_mix_q8_u4_m3",
                    _ => "q4_hc_up_mix_q8_u4_m4",
                };
                return unsafe {
                    self.kernels.launch(up_k, &LaunchConfig::new([(e as u32) / 32, 1, 1], [256, 1, 1], &self.stream), &mut hu)
                };
            }
            let dn_k = if m == 1 {
                "q4_hc_down_q8_m1"
            } else if hc_fast && m == 2 {
                "q4_hc_down_q8_m2"
            } else if hc_fast && m == 3 {
                "q4_hc_down_q8_m3"
            } else if m <= 4 {
                "q4_hc_down_q8_m4"
            } else if m <= 8 {
                "q4_hc_down_q8_m8"
            } else {
                "q4_hc_down_q8_m16"
            };
            unsafe {
                self.kernels.launch(dn_k, &LaunchConfig::new([w_down.rows as u32, 1, 1], [256, 1, 1], &self.stream), &mut hd)?;
            }
            let mut hu = Q4HcArgs {
                tokens: w_up.codes.ptr(),
                embed_w: w_up.params.as_ref().unwrap().ptr(),
                res_hc: self.scratch.d_xn_f32.ptr(),
                sub_in: self.scratch.d_lo_inj.ptr(),
                norm_w: w_up.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                out_f32: cur_f32_ptr,
                out_bf16: cur_bf16_ptr,
                out_q8: self.scratch.d_cur_q8.ptr(),
                out_ds: self.scratch.d_cur_ds.ptr(),
                m: m as i32,
                n_embd: e,
                hc,
                low_rank: lr,
                stride: w_down.rows as i32,
                inv_hc,
                ..Default::default()
            };
            let (up_k, up_tpb) = if is_q8_q6k_hc {
                let k = if m == 1 {
                    "q4_hc_up_mix_q6k_m1"
                } else if hc_fast && m == 2 {
                    "q4_hc_up_mix_q6k_m2"
                } else if hc_fast && m == 3 {
                    "q4_hc_up_mix_q6k_m3"
                } else if m <= 4 {
                    "q4_hc_up_mix_q6k_m4"
                } else if m == 8 && self.tp1_exact_hc_m8 && e == 2048 && hc == 4 && lr == 256 {
                    "q4_hc_up_mix_q6k_m8_exact"
                } else if m <= 8 {
                    "q4_hc_up_mix_q6k_m8"
                } else {
                    "q4_hc_up_mix_q6k_m16"
                };
                (k, 256u32)
            } else if lr == 320 {
                let k = if m == 1 {
                    "q4_hc_up_mix_q8_lr320_m1"
                } else if hc_fast && m == 2 {
                    "q4_hc_up_mix_q8_lr320_m2"
                } else if hc_fast && m == 3 {
                    "q4_hc_up_mix_q8_lr320_m3"
                } else if m <= 4 {
                    "q4_hc_up_mix_q8_lr320_m4"
                } else {
                    "q4_hc_up_mix_q8_lr320_m8"
                };
                (k, 512u32)
            } else {
                let k = if m == 1 {
                    "q4_hc_up_mix_q8_m1"
                } else if hc_fast && m == 2 {
                    "q4_hc_up_mix_q8_m2"
                } else if hc_fast && m == 3 {
                    "q4_hc_up_mix_q8_m3"
                } else if m <= 4 {
                    "q4_hc_up_mix_q8_m4"
                } else if m <= 8 {
                    "q4_hc_up_mix_q8_m8"
                } else {
                    "q4_hc_up_mix_q8_m16"
                };
                (k, 256u32)
            };
            return unsafe {
                self.kernels.launch(up_k, &LaunchConfig::new([(e as u32) / 32, 1, 1], [up_tpb, 1, 1], &self.stream), &mut hu)
            };
        }

        let mut hc_sk = 1i32;
        if m == 1 && self.kernels.sm_count >= 128 && w_down.cols >= 4096 {
            let sk_try = 2usize;
            if w_down.try_launch_m1_splitk(
                &self.kernels,
                &self.stream,
                self.scratch.d_xn_bf16.ptr(),
                self.scratch.d_xn_q8.ptr(),
                self.scratch.d_xn_ds.ptr(),
                self.scratch.d_lo_inj.ptr(),
                sk_try,
            )? {
                hc_sk = sk_try as i32;
            }
        }
        if hc_sk <= 1 {
            w_down.launch_prequant_ex(
                &self.kernels,
                &self.stream,
                self.scratch.d_xn_bf16.ptr(),
                self.scratch.d_xn_q8.ptr(),
                self.scratch.d_xn_ds.ptr(),
                self.scratch.d_lo_inj.ptr(),
                m,
                1,
                0.0,
                0,
                self.splitk_scratch(),
            )?;
        }

        let mut hlo = Q4HcArgs {
            sub_in: self.scratch.d_lo_inj.ptr(),
            inject_w: self.scratch.d_inject_w.ptr(),
            out_bf16: self.scratch.d_lo_bf16.ptr(),
            out_q8: self.scratch.d_lo_q8.ptr(),
            out_ds: self.scratch.d_lo_ds.ptr(),
            m: m as i32,
            hc,
            low_rank: lr,
            stride: w_down.rows as i32,
            flags: i32::from(has_inject) | (if hc_sk > 1 { hc_sk << 8 } else { 0 }),
            inv_hc,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_hc_lo_silu_q8", &self.lcfg([1, m as u32, 1], [256, 1, 1], &self.stream, m), &mut hlo)?;
        }

        // Wave 4A: Write `d_hc_gate` as `BF16` (`mode = 0`) instead of `FP32` (`mode = 1`) -> halves `d_hc_gate`
        // write+read GDDR6X traffic (-2.7 GB/chunk at m=1024!) while keeping full `128x128x128` IMMA.16832 tiles!
        let hc_gate_bf16 = m >= 64 && std::env::var("LUNATIC_HC_GATE_FP32").ok().as_deref() != Some("1");
        w_up.launch_prequant_ex(
            &self.kernels,
            &self.stream,
            self.scratch.d_lo_bf16.ptr(),
            self.scratch.d_lo_q8.ptr(),
            self.scratch.d_lo_ds.ptr(),
            self.scratch.d_hc_gate.ptr(),
            m,
            i32::from(!hc_gate_bf16),
            0.0,
            0,
            self.splitk_scratch(),
        )?;

        let mut hgm = Q4HcArgs {
            res_hc: self.scratch.d_xn_f32.ptr(),
            sub_in: self.scratch.d_hc_gate.ptr(),
            out_f32: cur_f32_ptr,
            out_bf16: cur_bf16_ptr,
            out_q8: self.scratch.d_cur_q8.ptr(),
            out_ds: self.scratch.d_cur_ds.ptr(),
            m: m as i32,
            n_embd: e,
            hc,
            flags: i32::from(hc_gate_bf16) | (if xn_bf16_pf { 2 } else { 0 }),
            inv_hc,
            ..Default::default()
        };
        unsafe {
            if (e & 127) == 0 && e > 0 && e <= 4096 && std::env::var("LUNATIC_HC_FAST").ok().as_deref() != Some("0") {
                self.kernels.launch("q4_hc_gate_mix_q8_v4", &LaunchConfig::new([1, m as u32, 1], [(e / 4) as u32, 1, 1], &self.stream), &mut hgm)
            } else {
                self.kernels.launch("q4_hc_gate_mix_q8", &self.lcfg([(e as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream, m), &mut hgm)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn launch_block(
        &self,
        il: usize,
        blk: &DevBlock,
        m: usize,
        res_ptr: u64,
        frame_ptr: u64,
        b_cfg: &Qwen4CudaConfig,
        kv_cache_ptr: u64,
        kv_layer_idx: usize,
        kv_only: bool,
        use_tp: bool,
    ) -> Result<()> {
        let sp = self.single_slot_ptrs();
        self.launch_block_timed(il, blk, m, res_ptr, frame_ptr, b_cfg, kv_cache_ptr, kv_layer_idx, kv_only, use_tp, false, 0, None, false, false, &sp, None, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn weights_qsa_idx(&self, il: usize) -> i32 {
        self.weights.blocks[..il].iter().filter(|b| matches!(b.mixer, DevMixer::Qsa { .. })).count() as i32
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_block_timed(
        &self,
        il: usize,
        blk: &DevBlock,
        m: usize,
        res_ptr: u64,
        frame_ptr: u64,
        b_cfg: &Qwen4CudaConfig,
        kv_cache_ptr: u64,
        kv_layer_idx: usize,
        kv_only: bool,
        use_tp: bool,
        skip_attn_norm: bool,
        next_norm_w: u64,
        mut prof: Option<&mut Vec<(&'static str, Event, Event)>>,
        capture_taps: bool,
        save_replay: bool,
        sp: &crate::qwen4_slots::SlotPtrs,
        batch: Option<&crate::qwen4_slots::BatchRows>,
        tree: Option<&TreeFrame>,
        seg_info: Option<(usize, usize)>,
    ) -> Result<()> {
        let e = self.full_cfg.n_embd as usize;
        let hc = self.full_cfg.hc_mult as usize;
        let hc_dim = self.full_cfg.hc_dim() as usize;
        let eps = self.full_cfg.rms_eps;
        let tp_ep = if use_tp { self.tp_ep.as_ref() } else { None };
        let mark = |p: &mut Option<&mut Vec<(&'static str, Event, Event)>>| -> Result<Option<Event>> {
            if p.is_some() {
                let ev = Event::new_timed(&self.ctx)?;
                ev.record(&self.stream)?;
                Ok(Some(ev))
            } else {
                Ok(None)
            }
        };
        let end_mark = |p: &mut Option<&mut Vec<(&'static str, Event, Event)>>, label: &'static str, st: Option<Event>| -> Result<()> {
            if let (Some(vec), Some(ev0)) = (p.as_deref_mut(), st) {
                let ev1 = Event::new_timed(&self.ctx)?;
                ev1.record(&self.stream)?;
                vec.push((label, ev0, ev1));
            }
            Ok(())
        };

        // 1. Optional Layer-1 PLE
        let t_ple = mark(&mut prof)?;
        if let Some(ref ple_w) = blk.ple {
            let ple_k_dim = if let Some(ref pp_ple) = self.pp.pp_ple {
                // Distributed all-GPU VramSharded PLE: pull the assembled `[m, full_pdim]` BF16 rows from all ranks!
                let pdim = self.full_cfg.ple_emb_dim() as usize;
                pp_ple.launch_pull(&self.kernels, &self.stream, self.scratch.d_ple_emb_bf16.ptr(), m)?;
                let mut qa = QscQuantXArgs {
                    x_bf16: self.scratch.d_ple_emb_bf16.ptr(),
                    x_q8: self.scratch.d_ple_q8.ptr(),
                    x_ds: self.scratch.d_ple_ds.ptr(),
                    rows: m as i32,
                    cols: pdim as i32,
                };
                unsafe {
                    self.kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &self.stream), &mut qa)?;
                }
                pdim
            } else {
                match self.ple.as_ref() {
                    Some(CudaPleStore::VramSharded {
                        codes,
                        params,
                        fmt,
                        scale,
                        local_heads,
                        row_offset,
                        head_dim,
                        ..
                    }) => {
                        let mut ga = Q4QscPleArgs {
                            row_indices: self.scratch.d_ple_rows.ptr(),
                            ple_codes: codes.ptr(),
                            ple_params: params.as_ref().map_or(0, DeviceBuffer::ptr),
                            out_bf16: self.scratch.d_ple_emb_bf16.ptr(),
                            out_q8: self.scratch.d_ple_q8.ptr(),
                            out_ds: self.scratch.d_ple_ds.ptr(),
                            m: m as i32,
                            local_heads: *local_heads as i32,
                            head_dim: *head_dim as i32,
                            row_offset: *row_offset as i32,
                            fmt_and_flags: *fmt,
                            scale: *scale,
                            ..Default::default()
                        };
                        unsafe {
                            self.kernels.launch("q4_ple_gather_vram", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                        }
                        *local_heads * *head_dim
                    }
                    Some(CudaPleStore::HostPread { .. }) | Some(CudaPleStore::HostMmap { .. }) => {
                        let pdim = self.full_cfg.ple_emb_dim() as usize;
                        let mut qa = QscQuantXArgs {
                            x_bf16: self.scratch.d_ple_emb_bf16.ptr(),
                            x_q8: self.scratch.d_ple_q8.ptr(),
                            x_ds: self.scratch.d_ple_ds.ptr(),
                            rows: m as i32,
                            cols: pdim as i32,
                        };
                        unsafe {
                            self.kernels.launch("qsc_quant_x_q8_1_16", &LaunchConfig::new([m as u32, 1, 1], [128, 1, 1], &self.stream), &mut qa)?;
                        }
                        pdim
                    }
                    None => 0,
                }
            };
            let _ = ple_k_dim;
            let ple_tp = ple_w.sharded_k && tp_ep.is_some();
            let ple_mode = if ple_tp { 0 } else { 1 }; // BF16 partials for TP=2 AllReduce, F32 for TP=1!
            ple_w.w_key.launch_prequant_ex(
                &self.kernels,
                &self.stream,
                self.scratch.d_ple_emb_bf16.ptr(),
                self.scratch.d_ple_q8.ptr(),
                self.scratch.d_ple_ds.ptr(),
                self.scratch.d_ple_key.ptr(),
                m,
                ple_mode,
                0.0,
                0,
                self.splitk_scratch(),
            )?;
            ple_w.w_val.launch_prequant_ex(
                &self.kernels,
                &self.stream,
                self.scratch.d_ple_emb_bf16.ptr(),
                self.scratch.d_ple_q8.ptr(),
                self.scratch.d_ple_ds.ptr(),
                self.scratch.d_ple_val.ptr(),
                m,
                ple_mode,
                0.0,
                0,
                self.splitk_scratch(),
            )?;
            if ple_tp {
                let ep = tp_ep.unwrap();
                ep.launch_allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    0,
                    self.scratch.d_ple_key.ptr(),
                    0,
                    0,
                    self.scratch.d_ple_key.ptr(),
                    0,
                    0,
                    0,
                    m,
                    hc_dim,
                    eps,
                )?;
                ep.launch_allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    1,
                    self.scratch.d_ple_val.ptr(),
                    0,
                    0,
                    self.scratch.d_ple_val.ptr(),
                    0,
                    0,
                    0,
                    m,
                    e,
                    eps,
                )?;
            }
            let mut pa = Q4QscPleArgs {
                ple_key: self.scratch.d_ple_key.ptr(),
                ple_val: self.scratch.d_ple_val.ptr(),
                res_hc: res_ptr,
                norms_cat: ple_w.norms_cat.ptr(),
                conv_w: ple_w.conv_w.ptr(),
                conv_state: sp.ple_hist,
                gated: self.scratch.d_ple_gated.ptr(),
                normed: self.scratch.d_ple_normed.ptr(),
                frame: frame_ptr,
                m: m as i32,
                n_embd: e as i32,
                hc: hc as i32,
                fmt_and_flags: if ple_tp { 0x10000 } else { 0 },
                eps,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("q4_qsc_ple_gate_norm", &LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut pa)?;
            }
            if save_replay {
                if let Some(df) = &self.dflash {
                    copy_dtod_async(df.d_replay_ple_norm.ptr(), self.scratch.d_ple_normed.ptr(), m * hc_dim * 4, &self.stream)?;
                }
                if tree.is_some() {
                    let tr = self.tree_replay.as_ref().context("tree replay buffers missing")?;
                    copy_dtod_async(tr.ple_norm.ptr(), self.scratch.d_ple_normed.ptr(), m * hc_dim * 4, &self.stream)?;
                }
            }
            unsafe {
                if let Some((n_segs, _)) = seg_info {
                    self.kernels.launch("q4_qsc_ple_conv_add", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), 1, n_segs as u32], [256, 1, 1], &self.stream), &mut pa)?;
                } else if let Some(_) = tree {
                    self.kernels.launch("q4_qsc_ple_conv_add_tree", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut pa)?;
                } else if let Some(b) = batch {
                    // Single `grid.y = B` launch: each row reads its own slot from `b.row_slot` (CUDA-Graph safe).
                    let mut pb = pa;
                    pb.fmt_and_flags |= 0x20000;
                    pb.row_indices = b.row_slot;
                    self.kernels.launch("q4_qsc_ple_conv_add", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream), &mut pb)?;
                } else {
                    self.kernels.launch("q4_qsc_ple_conv_add", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut pa)?;
                }
            }
        }
        end_mark(&mut prof, "ple", t_ple)?;

        // 2. HC Pre-Mix (Attn / GDN) + optional DFlash 2 tap capture (`attn_hc` mixed hidden state at `target_layers`!)
        let t_hc1 = mark(&mut prof)?;
        let global_il = self.pp.layer_start + il;
        let df_tap_slot = if capture_taps && !kv_only {
            self.dflash
                .as_ref()
                .and_then(|df| df.dflash.as_ref())
                .and_then(|d| d.cfg.target_layers.iter().position(|&tl| tl == global_il))
        } else {
            None
        };
        let need_mixer_bf16 = df_tap_slot.is_some() || match &blk.mixer {
            DevMixer::Gdn { w_qkvz, w_ba, .. } => Self::linear_needs_bf16_x(w_qkvz) || Self::linear_needs_bf16_x(w_ba),
            DevMixer::Qsa { w_q, w_kv, w_idx_q, w_idx_k, .. } => {
                Self::linear_needs_bf16_x(w_q)
                    || match w_kv {
                        QscPair::Merged(w) => Self::linear_needs_bf16_x(w),
                        QscPair::Split(wk, wv) => Self::linear_needs_bf16_x(wk) || Self::linear_needs_bf16_x(wv),
                    }
                    || Self::linear_needs_bf16_x(w_idx_q)
                    || Self::linear_needs_bf16_x(w_idx_k)
            }
        };
        self.launch_hc_mix(
            m,
            res_ptr,
            blk.hc_attn_norm.ptr(),
            &blk.w_hc_attn_down,
            &blk.w_hc_attn_up,
            !kv_only,
            skip_attn_norm,
            false,
            need_mixer_bf16,
        )?;
        if let (Some(ti), Some(d)) = (df_tap_slot, self.dflash.as_ref().and_then(|df| df.dflash.as_ref())) {
            d.tap_pack_async(&self.kernels, &self.stream, self.scratch.d_cur_bf16.ptr(), true, m, ti)?;
        }
        end_mark(&mut prof, "hc_pre", t_hc1)?;

        // 3. Token Mixer (GDN or Sparse QSA)
        let mixer_lbl = match &blk.mixer { DevMixer::Gdn { .. } => "gdn_mixer", DevMixer::Qsa { .. } => "qsa_mixer" };
        let t_mix = mark(&mut prof)?;
        let t_proj = if matches!(&blk.mixer, DevMixer::Gdn { .. }) { mark(&mut prof)? } else { None };
        let mixer_out_mode = if tp_ep.is_some() { 0 } else { 1 }; // BF16 partial for TP=2 AllReduce, F32 for TP=1!
        let use_mixer_aux = !env_flag("QWEN4_NO_AUX_STREAM")
            && std::env::var("LUNATIC_MIXER_AUX").ok().as_deref() != Some("0")
            && m <= 8
            && !kv_only;
        match &blk.mixer {
            DevMixer::Gdn { gdn_idx, w_qkvz, w_ba, conv_w, ssm_dt, ssm_a, ssm_norm, w_out } => {
                let ba_stream = if use_mixer_aux {
                    self.ev_fork.record(&self.stream)?;
                    self.ev_fork.wait_on(&self.stream_aux)?;
                    &self.stream_aux
                } else {
                    &self.stream
                };
                if self.tp1_exact_q5_m8 && m == 8 && w_qkvz.canonical == Canonical::Q5K
                    && w_qkvz.rows == 12288 && w_qkvz.cols == 2048
                {
                    let mut args = QscLinearArgs {
                        codes: w_qkvz.codes.ptr(),
                        params: w_qkvz.params.as_ref().map_or(0, DeviceBuffer::ptr),
                        x: self.scratch.d_cur_q8.ptr(),
                        x_q8_ds: self.scratch.d_cur_ds.ptr(),
                        tensor_sc: w_qkvz.tensor_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                        out: self.scratch.d_qkvz.ptr(),
                        m: 8, n: 12288, k: 2048, fmt: w_qkvz.fmt,
                        mode: 1, softcap: 0.0, unpadded_n: 0, x_is_q8: 1,
                    };
                    unsafe {
                        self.kernels.launch("qsc_gemv_q5k_m8_k2048_coal",
                            &LaunchConfig::new([3072, 1, 1], [128, 1, 1], &self.stream), &mut args)?;
                    }
                } else {
                    w_qkvz.launch_prequant_ex(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_bf16.ptr(),
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_qkvz.ptr(),
                        m,
                        1,
                        0.0,
                        0,
                        self.splitk_scratch(),
                    )?;
                }
                w_ba.launch_prequant_ex(
                    &self.kernels,
                    ba_stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_ba.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                    self.splitk_scratch(),
                )?;
                if use_mixer_aux {
                    self.ev_join.record(&self.stream_aux)?;
                    self.ev_join.wait_on(&self.stream)?;
                }
                end_mark(&mut prof, "gdn_proj", t_proj)?;
                if save_replay {
                    if let Some(df) = &self.dflash {
                        let gi = *gdn_idx as usize;
                        copy_dtod_async(
                            df.d_replay_qkvz.ptr() + (gi * df.max_b * df.qkvz_row_bytes) as u64,
                            self.scratch.d_qkvz.ptr(),
                            m * df.qkvz_row_bytes,
                            &self.stream,
                        )?;
                        copy_dtod_async(
                            df.d_replay_ba.ptr() + (gi * df.max_b * df.ba_row_bytes) as u64,
                            self.scratch.d_ba.ptr(),
                            m * df.ba_row_bytes,
                            &self.stream,
                        )?;
                    }
                if save_replay && tree.is_some() {
                    let tr = self.tree_replay.as_ref().context("tree replay buffers missing")?;
                    let gi = *gdn_idx as usize;
                    copy_dtod_async(tr.qkvz.ptr() + (gi * 16 * tr.qkvz_row_bytes) as u64, self.scratch.d_qkvz.ptr(), m * tr.qkvz_row_bytes, &self.stream)?;
                    copy_dtod_async(tr.ba.ptr() + (gi * 16 * tr.ba_row_bytes) as u64, self.scratch.d_ba.ptr(), m * tr.ba_row_bytes, &self.stream)?;
                }
                }
                let nk = b_cfg.n_group as i32;
                let nv = b_cfg.dt_rank as i32;
                let ds = b_cfg.d_state as i32;
                let fp16_flag = if sp.gdn_fp16 { 0x20000 } else { 0 };
                let conv_dim = b_cfg.conv_dim();
                let t_scan = mark(&mut prof)?;
                let mut ga = Q4GdnArgs {
                    qkvz: self.scratch.d_qkvz.ptr(),
                    ba: self.scratch.d_ba.ptr(),
                    conv_w: conv_w.ptr(),
                    conv_state: sp.gdn_conv,
                    ssm_dt: ssm_dt.ptr(),
                    ssm_a: ssm_a.ptr(),
                    ssm_norm: ssm_norm.ptr(),
                    qkv_silu: self.scratch.d_qkv_silu.ptr(),
                    gb: self.scratch.d_gb.ptr(),
                    gdn_state: sp.gdn_state,
                    delta_out: self.scratch.d_delta_out.ptr(),
                    out_bf16: self.scratch.d_attn_bf16.ptr(),
                    out_q8: self.scratch.d_attn_q8.ptr(),
                    out_ds: self.scratch.d_attn_ds.ptr(),
                    frame: frame_ptr,
                    m: m as i32,
                    gdn_idx: *gdn_idx as i32,
                    n_gdn: self.n_gdn_local as i32,
                    n_k_heads: nk,
                    n_v_heads: nv,
                    d_state: ds | fp16_flag,
                    flags: 0,
                    eps,
                    ..Default::default()
                };
                let use_gdn_fast = std::env::var("LUNATIC_GDN_FAST").ok().as_deref() != Some("0");
                if let Some(b) = batch {
                    ga.row_slot = b.row_slot;
                    ga.row_pos = b.row_pos;
                }
                if let Some((n_segs, max_seg_len)) = seg_info {
                    // Read-only segmented GDN: each segment starts from the prefix's conv + GDN state
                    // and never writes state back to HBM.
                    ensure!(ds == 128 && self.sm.has_imma_s8(), "segmented GDN requires d_state=128 and IMMA");
                    unsafe {
                        self.kernels.launch("q4_gdn_conv_silu_par", &LaunchConfig::new([conv_dim.div_ceil(256), (max_seg_len as u32).div_ceil(16), n_segs as u32], [256, 1, 1], &self.stream), &mut ga)?;
                        self.kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        self.kernels.launch("q4_gdn_chunk16_tc", &LaunchConfig::new([nv as u32, 4, n_segs as u32], [128, 1, 1], &self.stream), &mut ga)?;
                        self.kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                    }
                } else if let Some(t) = tree {
                    // Read-only tree-aware GDN: conv1d along each node's parent chain, per-node state in the
                    // tree scratch (branch points saved for replay), Qwen4's sigmoid gate (positive `eps`).
                    ensure!(ds == 128 && m == t.len() && m <= 16, "tree verify needs d_state 128 and 2..=16 rows");
                    let scratch = self.tree_scratch.as_ref().context("tree scratch missing")?.ptr();
                    unsafe {
                        self.kernels.launch("q4_gdn_conv_silu_tree", &LaunchConfig::new([(conv_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                        self.kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        ga.row_slot = scratch;
                        self.kernels.launch("q4_gdn_state_step_tree", &LaunchConfig::new([nv as u32, 16, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        ga.row_slot = 0;
                        self.kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                    }
                } else
                // Batched rows always take the per-row `m = 1` kernels with `grid.y = m` (`row_slot` per row).
                if (m == 1 || batch.is_some()) && ds == 128 {
                    unsafe {
                        self.kernels.launch("q4_gdn_prep_m1", &self.lcfg([(2 * nk + nv + 1) as u32, m as u32, 1], [128, 1, 1], &self.stream, 1), &mut ga)?;
                        if nv <= 8 && use_gdn_fast && batch.is_none() && std::env::var("LUNATIC_GDN_M1_PAR").ok().as_deref() != Some("0") {
                            // TP=4 (`nv == 8`): 8-CTA `state_norm_gate_m1` uses <10% of 82 SMs; `[8, 16] = 128` CTAs saturates all SMs!
                            ga.flags = 1;
                            self.kernels.launch("q4_gdn_state_step_256", &LaunchConfig::new([nv as u32, 16, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            self.kernels.launch("q4_gdn_norm_gate_q8", &self.lcfg([nv as u32, 1, 1], [128, 1, 1], &self.stream, 1), &mut ga)?;
                        } else {
                            self.kernels.launch("q4_gdn_state_norm_gate_m1", &self.lcfg([nv as u32, m as u32, 1], [512, 1, 1], &self.stream, 1), &mut ga)?;
                        }
                    }
                } else if use_gdn_fast && m <= 8 && ds == 128 {
                    ga.flags = 1; // pre-exponentiated `dec` in `gb`
                    unsafe {
                        self.kernels.launch("q4_gdn_prep_m4", &LaunchConfig::new([(2 * nk + nv + 1) as u32, 1, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        self.kernels.launch("q4_gdn_state_step_256", &LaunchConfig::new([nv as u32, 16, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        self.kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                    }
                } else {
                    let use_chunk_tc = m >= 16 && ds == 128 && self.sm.has_imma_s8();
                    unsafe {
                        if use_chunk_tc {
                            self.kernels.launch("q4_gdn_conv_silu_par", &LaunchConfig::new([conv_dim.div_ceil(256), (m as u32).div_ceil(16), 1], [256, 1, 1], &self.stream), &mut ga)?;
                            self.kernels.launch("q4_gdn_conv_state_tail", &LaunchConfig::new([conv_dim.div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                        } else {
                            self.kernels.launch("q4_gdn_conv_silu", &LaunchConfig::new([conv_dim.div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                        }
                        self.kernels.launch("q4_gdn_qk_norm_gb", &LaunchConfig::new([(2 * nk + 1) as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        let n_wy_chunks = m.div_ceil(32);
                        let wy_bytes = (nv as usize) * n_wy_chunks * 9408 * 2;
                        // WY32 two-pass scan needs the SMs of a discrete GPU; on 48-SM GB10 the
                        // sequential `chunk16_tc` scan is 3-17% faster at every `m` (measured, Q8_0).
                        let use_wy32 = use_chunk_tc
                            && m >= 32
                            && self.scratch.d_exp_partials.len() >= wy_bytes
                            && self.kernels.sm_count >= 64
                            && std::env::var("LUNATIC_GDN_C16").ok().as_deref() != Some("1");
                        if use_wy32 {
                            let saved_out = ga.out_bf16;
                            ga.out_bf16 = self.scratch.d_exp_partials.ptr();
                            self.kernels.launch("q4_gdn_wy32_prep", &LaunchConfig::new([nv as u32, n_wy_chunks as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            if nv >= 32 {
                                self.kernels.launch("q4_gdn_wy32_scan_ns2", &LaunchConfig::new([nv as u32, 2, 1], [256, 1, 1], &self.stream), &mut ga)?;
                            } else {
                                self.kernels.launch("q4_gdn_wy32_scan_ns4", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &self.stream), &mut ga)?;
                            }
                            ga.out_bf16 = saved_out;
                        } else if use_chunk_tc {
                            self.kernels.launch("q4_gdn_chunk16_tc", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        } else {
                            self.kernels.launch("q4_gdn_state_step", &LaunchConfig::new([nv as u32, 4, 1], [128, 1, 1], &self.stream), &mut ga)?;
                        }
                        self.kernels.launch("q4_gdn_norm_gate_q8", &LaunchConfig::new([nv as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut ga)?;
                    }
                }
                end_mark(&mut prof, "gdn_scan", t_scan)?;
                w_out.launch_prequant_ex(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_attn_bf16.ptr(),
                    self.scratch.d_attn_q8.ptr(),
                    self.scratch.d_attn_ds.ptr(),
                    self.scratch.d_attn_out.ptr(),
                    m,
                    mixer_out_mode,
                    0.0,
                    0,
                    self.splitk_scratch(),
                )?;
            }
            DevMixer::Qsa { qsa_idx, w_q, w_kv, qk_norms, w_idx_q, w_idx_k, idx_norms, w_out } => {
                let t_qproj = mark(&mut prof)?;
                let qsa_aux_stream = if use_mixer_aux {
                    self.ev_fork.record(&self.stream)?;
                    self.ev_fork.wait_on(&self.stream_aux)?;
                    &self.stream_aux
                } else {
                    &self.stream
                };
                let aux_sk = if use_mixer_aux { None } else { self.splitk_scratch() };
                if !kv_only {
                    w_q.launch_prequant_ex(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_bf16.ptr(),
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_q_gate.ptr(),
                        m,
                        1,
                        0.0,
                        0,
                        self.splitk_scratch(),
                    )?;
                }
                let kv_merged = match w_kv {
                    QscPair::Merged(w) => {
                        w.launch_prequant_ex(
                            &self.kernels,
                            qsa_aux_stream,
                            self.scratch.d_cur_bf16.ptr(),
                            self.scratch.d_cur_q8.ptr(),
                            self.scratch.d_cur_ds.ptr(),
                            self.scratch.d_k_in.ptr(),
                            m,
                            1,
                            0.0,
                            0,
                            aux_sk,
                        )?;
                        true
                    }
                    QscPair::Split(w_k, w_v) => {
                        w_k.launch_prequant_ex(
                            &self.kernels,
                            qsa_aux_stream,
                            self.scratch.d_cur_bf16.ptr(),
                            self.scratch.d_cur_q8.ptr(),
                            self.scratch.d_cur_ds.ptr(),
                            self.scratch.d_k_in.ptr(),
                            m,
                            1,
                            0.0,
                            0,
                            aux_sk,
                        )?;
                        w_v.launch_prequant_ex(
                            &self.kernels,
                            qsa_aux_stream,
                            self.scratch.d_cur_bf16.ptr(),
                            self.scratch.d_cur_q8.ptr(),
                            self.scratch.d_cur_ds.ptr(),
                            self.scratch.d_v_in.ptr(),
                            m,
                            1,
                            0.0,
                            0,
                            aux_sk,
                        )?;
                        false
                    }
                };
                w_idx_k.launch_prequant_ex(
                    &self.kernels,
                    qsa_aux_stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_idx_k.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                    aux_sk,
                )?;
                if save_replay && tree.is_some() {
                    // Keep this layer's raw `idx_k` rows for the commit-time indexer repair.
                    if let Some(tr) = self.tree_replay.as_ref() {
                        let idx_hd = self.full_cfg.idx_head_dim as usize;
                        let l = tr.idx_k.len() / (16 * idx_hd * 4);
                        let qi = self.weights_qsa_idx(il);
                        if (qi as usize) < l {
                            if use_mixer_aux {
                                self.ev_join.record(&self.stream_aux)?;
                                self.ev_join.wait_on(&self.stream)?;
                            }
                            copy_dtod_async(tr.idx_k.ptr() + ((qi as usize) * 16 * idx_hd * 4) as u64, self.scratch.d_idx_k.ptr(), m * idx_hd * 4, &self.stream)?;
                        }
                    }
                }
                if !kv_only {
                    w_idx_q.launch_prequant_ex(
                        &self.kernels,
                        qsa_aux_stream,
                        self.scratch.d_cur_bf16.ptr(),
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_idx_q.ptr(),
                        m,
                        1,
                        0.0,
                        0,
                        aux_sk,
                    )?;
                }
                if use_mixer_aux {
                    self.ev_join.record(&self.stream_aux)?;
                    self.ev_join.wait_on(&self.stream)?;
                }

                let nh = b_cfg.head_count as i32;
                let nkv = b_cfg.head_count_kv as i32;
                let hd = b_cfg.head_dim as i32;
                let idx_h = self.full_cfg.idx_n_head as i32;
                let idx_hd = self.full_cfg.idx_head_dim as i32;
                let top_blk = (self.full_cfg.idx_top_k / self.full_cfg.idx_kpool) as i32;
                let use_qsa_red_fast = std::env::var("LUNATIC_QSA_RED_FAST").ok().as_deref() != Some("0");
                let target_sk = if m <= 8 && !kv_only {
                    std::env::var("LUNATIC_QSA_SPLIT_K")
                        .ok()
                        .and_then(|s| s.parse::<usize>().ok())
                        .unwrap_or_else(|| {
                            if (m == 1 && nkv <= 1) || (use_qsa_red_fast && m <= 4 && nkv <= 1) {
                                64
                            } else {
                                self.qsa_split_k.max(32)
                            }
                        })
                } else {
                    self.qsa_split_k
                };
                let max_sk_fit = (self.scratch.d_part_ml.len() / (m * (nh as usize).max(1) * 8).max(1)).max(1);
                let eff_split_k = target_sk.min(max_sk_fit).clamp(1, 64);
                let sk_flags = (eff_split_k as i32)
                    | if self.kv_q8 { 0x10000 } else { 0 }
                    | if kv_only { 0x20000 } else { 0 };

                let mut qa_prep = Q4QsaArgs {
                    q_gate: self.scratch.d_q_gate.ptr(),
                    k_in: self.scratch.d_k_in.ptr(),
                    v_in: if kv_merged { 0 } else { self.scratch.d_v_in.ptr() },
                    qk_norms: qk_norms.ptr(),
                    q_out: self.scratch.d_q_buf.ptr(),
                    gate_out: self.scratch.d_gate_buf.ptr(),
                    kv_cache: kv_cache_ptr,
                    idx_q: self.scratch.d_idx_q.ptr(),
                    idx_k_in: self.scratch.d_idx_k.ptr(),
                    idx_norms: idx_norms.ptr(),
                    idx_raw: sp.idx_raw,
                    idx_pool: sp.idx_pool,
                    idx_scores: self.scratch.d_idx_scores.ptr(),
                    idx_sel: self.scratch.d_idx_sel.ptr(),
                    part_o: self.scratch.d_part_o.ptr(),
                    part_ml: self.scratch.d_part_ml.ptr(),
                    out_bf16: self.scratch.d_attn_bf16.ptr(),
                    out_q8: self.scratch.d_attn_q8.ptr(),
                    out_ds: self.scratch.d_attn_ds.ptr(),
                    frame: frame_ptr,
                    m: m as i32,
                    layer: kv_layer_idx as i32,
                    ctx: self.ctx_cap as i32,
                    n_head: nh,
                    n_kv: nkv,
                    hd,
                    n_rot: self.full_cfg.rope_dims as i32,
                    idx_n_head: idx_h,
                    idx_hd,
                    top_blk,
                    split_k_and_flags: sk_flags,
                    eps,
                    rope_base: self.full_cfg.rope_base,
                    kq_scale: (hd as f32).sqrt().recip(),
                    ..Default::default()
                };
                if let Some(b) = batch {
                    qa_prep.row_slot = b.row_slot;
                    qa_prep.row_pos = b.row_pos;
                    qa_prep.kv_slot_stride = sp.kv_slot_stride;
                }
                // Note: `q4_qsa_idx_*` indexes `d_idx_raw` / `d_idx_pool` by global `*qsa_idx`,
                // whereas `d_kv_cache` vs `d_mtp_kv_cache` uses `kv_layer_idx` (`*qsa_idx` for trunk, `0` for MTP)!
                let max_pool = (self.ctx_cap / 4) as u32;
                let use_idx_fast = std::env::var("LUNATIC_QSA_IDX_FAST").ok().as_deref() != Some("0");
                // Auto-enable 32-CTA parallel FP16 top-K (`use_par_topk`) for `m <= 4` on long contexts
                // (`ctx >= 65536` / `max_pool >= 16384`), eliminating single-CTA top-K serialization (`+13%` @ 250K!).
                let par_topk_env = std::env::var("LUNATIC_QSA_PAR_TOPK").ok();
                let want_par_topk = match par_topk_env.as_deref() {
                    Some("1") => true,
                    Some("0") => false,
                    _ => max_pool >= 16_384,
                };
                let use_par_topk = batch.is_none()
                    && want_par_topk
                    && use_idx_fast
                    && !kv_only
                    && m <= 4
                    && idx_h <= 4
                    && (max_pool as i32) > top_blk
                    && max_pool >= 2048
                    && self.scratch.d_idx_scores.len() >= (m + 1) * (max_pool as usize) * 4;
                let mut qa_idx = qa_prep;
                qa_idx.layer = *qsa_idx as i32;
                if let Some(b) = batch {
                    // Indexer kernels use `kv_slot_stride` as `n_qsa` layers per slot.
                    qa_idx.kv_slot_stride = b.n_qsa;
                }
                if use_par_topk {
                    qa_idx.split_k_and_flags |= 0x40000; // zero multi-CTA histogram scratch in q4_qsa_idx_prep
                }

                unsafe {
                    self.kernels.launch("q4_qsa_prep", &self.lcfg([(nh + nkv) as u32, m as u32, 1], [256, 1, 1], &self.stream, m), &mut qa_prep)?;
                }
                end_mark(&mut prof, "qsa_proj", t_qproj)?;
                if let Some((n_segs, max_seg_len)) = seg_info {
                    if !kv_only {
                        let mut qa_attn = qa_prep;
                        unsafe {
                            self.kernels.launch(
                                "q4_qsa_prefill_tc",
                                &LaunchConfig::new([(max_seg_len as u32).div_ceil(32), nh as u32, n_segs as u32], [128, 1, 1], &self.stream),
                                &mut qa_attn,
                            )?;
                        }
                        w_out.launch_prequant_ex(
                            &self.kernels,
                            &self.stream,
                            self.scratch.d_attn_bf16.ptr(),
                            self.scratch.d_attn_q8.ptr(),
                            self.scratch.d_attn_ds.ptr(),
                            self.scratch.d_attn_out.ptr(),
                            m,
                            mixer_out_mode,
                            0.0,
                            0,
                            self.splitk_scratch(),
                        )?;
                    }
                } else {
                // `q4_qsa_idx_prep_par` only writes the trailing 4 `idx_raw` slots (`m >= a.m - 4`),
                // so speculative verifies (`save_replay` or `m <= 16` MTP/BurstEdit) and batched decode
                // use `q4_qsa_idx_prep` (single `grid.y = B` launch when `batch.is_some()`).
                unsafe {
                    if batch.is_none() && !save_replay && (17..=2048).contains(&m) && idx_hd == 128 && !use_par_topk {
                        self.kernels.launch("q4_qsa_idx_prep_par", &self.lcfg([m as u32, (idx_h + 1) as u32, 1], [128, 1, 1], &self.stream, m), &mut qa_idx)?;
                    } else {
                        let gy = if batch.is_some() { m as u32 } else { 1 };
                        self.kernels.launch("q4_qsa_idx_prep", &self.lcfg([(idx_h + 1) as u32, gy, 1], [128, 1, 1], &self.stream, m), &mut qa_idx)?;
                    }
                }
                if kv_only {
                    return Ok(());
                }
                if max_pool as i32 > top_blk {
                    let use_idx_tc_fp16 = batch.is_none()
                        && !use_par_topk
                        && m > 16
                        && idx_hd == 128
                        && idx_h == 4
                        && self.kernels.sm.has_imma_s8()
                        && std::env::var("LUNATIC_QSA_IDX_TC").ok().as_deref() != Some("0");
                    let use_idx_tc_det = batch.is_none()
                        && !use_par_topk
                        && !use_idx_tc_fp16
                        && m > 16
                        && idx_hd == 128
                        && self.kernels.sm.has_imma_s8()
                        && std::env::var("LUNATIC_QSA_IDX_TC").ok().as_deref() != Some("0");
                    let n_pool_max_host = (sp.hist_len + m) / 4;
                    let t_is = mark(&mut prof)?;
                    unsafe {
                        if use_par_topk {
                            if self.kernels.sm.has_imma_s8()
                                && idx_hd == 128
                                && idx_h <= 4
                                && std::env::var("LUNATIC_QSA_IDX_TC").ok().as_deref() != Some("0")
                            {
                                let cap_ctas = (self.kernels.sm_count as u32 * 4).max(128);
                                let idx_grid = max_pool.div_ceil(32).min(cap_ctas);
                                self.kernels.launch("q4_qsa_idx_score_fast_tc", &LaunchConfig::new([idx_grid, 1, 1], [128, 1, 1], &self.stream), &mut qa_idx)?;
                            } else {
                                let idx_cap = if use_idx_fast { 328u32 } else { u32::MAX };
                                let idx_grid = max_pool.div_ceil(8).min(idx_cap);
                                self.kernels.launch("q4_qsa_idx_score_fast", &LaunchConfig::new([idx_grid, 1, 1], [256, 1, 1], &self.stream), &mut qa_idx)?;
                            }
                        } else if use_idx_tc_fp16 {
                            if n_pool_max_host > top_blk as usize {
                                let gx = (m as u32).div_ceil(16);
                                let gy = (n_pool_max_host as u32).div_ceil(1024);
                                self.kernels.launch("q4_qsa_idx_score_tc_fp16", &LaunchConfig::new([gx, gy, 1], [128, 1, 1], &self.stream), &mut qa_idx)?;
                            }
                        } else if use_idx_tc_det {
                            if n_pool_max_host > top_blk as usize {
                                let gx = (n_pool_max_host as u32).div_ceil(64);
                                let gy = (m as u32).div_ceil(32);
                                self.kernels.launch("q4_qsa_idx_score_tc", &LaunchConfig::new([gx, gy, 1], [128, 1, 1], &self.stream), &mut qa_idx)?;
                            }
                        } else {
                            let idx_cap = if use_idx_fast { 328u32 } else { u32::MAX };
                            let idx_grid = max_pool.div_ceil(8).min(idx_cap);
                            let gy = if batch.is_some() { m as u32 } else { 1 };
                            self.kernels.launch("q4_qsa_idx_score", &self.lcfg([idx_grid, gy, 1], [256, 1, 1], &self.stream, m), &mut qa_idx)?;
                        }
                    }
                    end_mark(&mut prof, "qsa_idx_sc", t_is)?;
                    let t_tk = mark(&mut prof)?;
                    unsafe {
                        if use_par_topk {
                            self.kernels.launch("q4_qsa_idx_topk_stage1", &LaunchConfig::new([32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa_idx)?;
                            self.kernels.launch("q4_qsa_idx_topk_stage2", &LaunchConfig::new([32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa_idx)?;
                        } else if use_idx_tc_fp16 {
                            if n_pool_max_host > top_blk as usize {
                                self.kernels.launch("q4_qsa_idx_topk_fp16", &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &self.stream), &mut qa_idx)?;
                            }
                        } else if !use_idx_tc_det || n_pool_max_host > top_blk as usize {
                            self.kernels.launch("q4_qsa_idx_topk", &self.lcfg([1, m as u32, 1], [256, 1, 1], &self.stream, m), &mut qa_idx)?;
                        }
                    }
                    end_mark(&mut prof, "qsa_idx_tk", t_tk)?;
                }
                let gqa_rep = nh / nkv;
                // Batched rows use the per-row decode kernels (mixed dense/sparse positions in one wave).
                let dense_tc = !batch.is_some() && m > 16 && self.kernels.sm.has_imma_s8() && (sp.hist_len + m) <= (top_blk as usize) * 4;
                let sparse_tc = !dense_tc
                    && batch.is_none()
                    && m > 16
                    && hd == 256
                    && gqa_rep <= 16
                    && self.kernels.sm.has_imma_s8()
                    && std::env::var("LUNATIC_QSA_SPARSE_TC").ok().as_deref() != Some("0");
                let mut qa_attn = qa_prep;
                // During non-graphed prefill (`m > 16`), stage this single layer's `[0..staged_len)` into VRAM
                // to eliminate 6x PCIe read amplification across query rows (zero kernel edits: `layer = 0`).
                if self.host_kv_enabled && !kv_only && m > 16 && (dense_tc || sparse_tc) {
                    let staged_len = sp.hist_len + m;
                    let tok_bytes = 2 * (nkv as usize) * if self.kv_q8 { 68 } else { (hd as usize) / 2 } * 4;
                    if let Some(ref stage) = self.d_kv_stage {
                        if staged_len <= self.kv_stage_tok_cap && staged_len * tok_bytes <= stage.len() {
                            let src_ptr = kv_cache_ptr + (kv_layer_idx * self.ctx_cap * tok_bytes) as u64;
                            copy_uva_async(stage.ptr(), src_ptr, staged_len * tok_bytes, &self.stream)?;
                            qa_attn.kv_cache = stage.ptr();
                            qa_attn.layer = 0;
                        }
                    }
                }
                let t_qa = mark(&mut prof)?;
                unsafe {
                    let red_k = if use_qsa_red_fast && eff_split_k <= 64 {
                        "q4_qsa_attn_reduce_gate_q8_fast"
                    } else {
                        "q4_qsa_attn_reduce_gate_q8"
                    };
                    if dense_tc {
                        self.kernels.launch("q4_qsa_prefill_tc", &LaunchConfig::new([(m as u32).div_ceil(32), nh as u32, 1], [128, 1, 1], &self.stream), &mut qa_attn)?;
                    } else if sparse_tc {
                        let sparse_k = if gqa_rep > 8 {
                            "q4_qsa_prefill_sparse_tc_gqa12"
                        } else if gqa_rep == 8 {
                            "q4_qsa_prefill_sparse_tc"
                        } else {
                            "q4_qsa_sparse_prefill_tc"
                        };
                        self.kernels.launch(sparse_k, &LaunchConfig::new([nkv as u32, m as u32, 1], [128, 1, 1], &self.stream), &mut qa_attn)?;
                    } else if gqa_rep <= 8 {
                        let qsa_k = if batch.is_some() || tree.is_some() || std::env::var("LUNATIC_QSA_ATTN_V3").ok().as_deref() != Some("0") {
                            "q4_qsa_decode_gqa_part_v3"
                        } else {
                            "q4_qsa_decode_gqa_part"
                        };
                        let qsa_cfg = if qsa_k == "q4_qsa_decode_gqa_part" {
                            self.lcfg([nkv as u32, eff_split_k as u32, m as u32], [256, 1, 1], &self.stream, m)
                        } else {
                            LaunchConfig::new([nkv as u32, eff_split_k as u32, m as u32], [256, 1, 1], &self.stream)
                        };
                        let red_cfg = if red_k == "q4_qsa_attn_reduce_gate_q8" {
                            self.lcfg([nh as u32, m as u32, 1], [256, 1, 1], &self.stream, m)
                        } else {
                            LaunchConfig::new([nh as u32, m as u32, 1], [256, 1, 1], &self.stream)
                        };
                        self.kernels.launch(qsa_k, &qsa_cfg, &mut qa_prep)?;
                        self.kernels.launch(red_k, &red_cfg, &mut qa_prep)?;
                    } else if gqa_rep <= 16 {
                        let (qsa_k, tpb) = if gqa_rep <= 12 {
                            ("q4_qsa_decode_gqa12_part_v3", 384u32)
                        } else {
                            ("q4_qsa_decode_gqa16_part_v3", 512u32)
                        };
                        self.kernels.launch(qsa_k, &LaunchConfig::new([nkv as u32, eff_split_k as u32, m as u32], [tpb, 1, 1], &self.stream), &mut qa_prep)?;
                        self.kernels.launch(red_k, &LaunchConfig::new([nh as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa_prep)?;
                    } else {
                        self.kernels.launch("q4_qsa_attn_splitk_part", &self.lcfg([nh as u32, eff_split_k as u32, m as u32], [256, 1, 1], &self.stream, m), &mut qa_prep)?;
                        self.kernels.launch(red_k, &LaunchConfig::new([nh as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut qa_prep)?;
                    }
                }
                end_mark(&mut prof, "qsa_attn", t_qa)?;
                w_out.launch_prequant_ex(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_attn_bf16.ptr(),
                    self.scratch.d_attn_q8.ptr(),
                    self.scratch.d_attn_ds.ptr(),
                    self.scratch.d_attn_out.ptr(),
                    m,
                    mixer_out_mode,
                    0.0,
                    0,
                    self.splitk_scratch(),
                )?;
                }
            }
        }
        end_mark(&mut prof, mixer_lbl, t_mix)?;

        // AllReduce #1 (Mixer output at TP=2/4) + Fused HC Combine (Attn -> res_hc) + FFN HC Norm + Pre-Mix
        let fused_hc_enabled = std::env::var("LUNATIC_FUSED_HC_Q8").ok().as_deref() != Some("0");
        let skip_xn_bf16 = blk.w_hc_ffn_down.canonical == Canonical::Q8
            || (m <= 8
                && fused_hc_enabled
                && self.full_cfg.hc_low_rank == 256
                && matches!(blk.w_hc_ffn_down.canonical, Canonical::Q5K | Canonical::Q4K));
        let hc_v4 = (e & 127) == 0 && e > 0 && e <= 4096 && std::env::var("LUNATIC_HC_FAST").ok().as_deref() != Some("0");
        let t_ar1 = mark(&mut prof)?;
        let mut ar1_fused = false;
        if let Some(ep) = tp_ep {
            if prof.is_none() && hc_v4 && !self.hc_xn_bf16_prefill(m) {
                ar1_fused = ep.launch_allreduce_hc_combine_norm_q8(
                    &self.kernels,
                    &self.stream,
                    (2 + 2 * il) as i32,
                    self.scratch.d_attn_out.ptr(),
                    self.scratch.d_inject_w.ptr(),
                    res_ptr,
                    blk.hc_ffn_norm.ptr(),
                    self.scratch.d_xn_f32.ptr(),
                    if skip_xn_bf16 { 0 } else { self.scratch.d_xn_bf16.ptr() },
                    self.scratch.d_xn_q8.ptr(),
                    self.scratch.d_xn_ds.ptr(),
                    m,
                    e,
                    hc,
                    eps,
                )?;
            }
            if !ar1_fused {
                ep.launch_allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    (2 + 2 * il) as i32,
                    self.scratch.d_attn_out.ptr(),
                    0,
                    0,
                    self.scratch.d_attn_out.ptr(),
                    0,
                    0,
                    0,
                    m,
                    e,
                    eps,
                )?;
            }
        }
        end_mark(&mut prof, "ar1_mixer", t_ar1)?;

        let t_hc2 = mark(&mut prof)?;
        if !ar1_fused {
            let mut cn = Q4HcArgs {
                res_hc: res_ptr,
                sub_in: self.scratch.d_attn_out.ptr(),
                norm_w: blk.hc_ffn_norm.ptr(),
                inject_w: self.scratch.d_inject_w.ptr(),
                out_f32: self.scratch.d_xn_f32.ptr(),
                out_bf16: if skip_xn_bf16 { 0 } else { self.scratch.d_xn_bf16.ptr() },
                out_q8: self.scratch.d_xn_q8.ptr(),
                out_ds: self.scratch.d_xn_ds.ptr(),
                m: m as i32,
                n_embd: e as i32,
                hc: hc as i32,
                flags: i32::from(tp_ep.is_some()) | (if self.hc_xn_bf16_prefill(m) { 2 } else { 0 }),
                eps,
                ..Default::default()
            };
            unsafe {
                if hc_v4 {
                    self.kernels.launch("q4_hc_combine_norm_q8_v4", &self.lcfg([hc as u32, m as u32, 1], [(e / 4) as u32, 1, 1], &self.stream, m), &mut cn)?;
                } else {
                    self.kernels.launch("q4_hc_combine_norm_q8", &self.lcfg([hc as u32, m as u32, 1], [256, 1, 1], &self.stream, m), &mut cn)?;
                }
            }
        }
        let need_moe_bf16 = Self::linear_needs_bf16_x(&blk.w_router)
            || match &blk.w_sh_gu {
                QscPair::Merged(w) => Self::linear_needs_bf16_x(w),
                QscPair::Split(wg, wu) => Self::linear_needs_bf16_x(wg) || Self::linear_needs_bf16_x(wu),
            }
            || matches!(blk.experts.w13_canonical(), Canonical::F32 | Canonical::F16 | Canonical::Bf16 | Canonical::Nvfp4);
        self.launch_hc_mix(
            m,
            res_ptr,
            blk.hc_ffn_norm.ptr(),
            &blk.w_hc_ffn_down,
            &blk.w_hc_ffn_up,
            true,
            true,
            true,
            need_moe_bf16,
        )?;
        end_mark(&mut prof, "hc_mid", t_hc2)?;

        // 5. MoE Router + Experts overlapped with Shared Expert (`stream_aux` parallel DAG inside CUDA Graph!)
        let t_moe = mark(&mut prof)?;
        let use_aux = !env_flag("QWEN4_NO_AUX_STREAM");
        let sh_stream = if use_aux {
            self.ev_fork.record(&self.stream)?;
            self.ev_fork.wait_on(&self.stream_aux)?;
            &self.stream_aux
        } else {
            &self.stream
        };
        blk.w_router.launch_prequant_ex(
            &self.kernels,
            &self.stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            self.scratch.d_router.ptr(),
            m,
            1,
            0.0,
            0,
            self.splitk_scratch(),
        )?;
        let sh_merged = match &blk.w_sh_gu {
            QscPair::Merged(w) => {
                w.launch_prequant(
                    &self.kernels,
                    sh_stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_sh_gate.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                )?;
                true
            }
            QscPair::Split(w_sh_gate, w_sh_up) => {
                w_sh_gate.launch_prequant(
                    &self.kernels,
                    sh_stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_sh_gate.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                )?;
                w_sh_up.launch_prequant(
                    &self.kernels,
                    sh_stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_sh_up.ptr(),
                    m,
                    1,
                    0.0,
                    0,
                )?;
                false
            }
        };

        let sh_inter = b_cfg.n_ff_shexp as usize;
        let mut ma = Q4MoeArgs {
            router_logits: self.scratch.d_router.ptr(),
            out_ids: self.scratch.d_exp_ids.ptr(),
            out_weights: self.scratch.d_exp_wts.ptr(),
            expert_offsets: self.scratch.d_eoff.ptr(),
            dst2src: self.scratch.d_dst2src.ptr(),
            sh_gate: self.scratch.d_sh_gate.ptr(),
            sh_up: if sh_merged { 0 } else { self.scratch.d_sh_up.ptr() },
            sh_bf16: self.scratch.d_sh_bf16.ptr(),
            sh_q8: self.scratch.d_sh_q8.ptr(),
            sh_ds: self.scratch.d_sh_ds.ptr(),
            exp_partials: self.scratch.d_exp_partials.ptr(),
            sh_down: self.scratch.d_sh_down.ptr(),
            cur_f32: self.scratch.d_cur_f32.ptr(),
            shexp_gate_w: blk.shexp_gate_w.ptr(),
            inject_w: self.scratch.d_inject_w.ptr(),
            res_hc_or_bf16: if tp_ep.is_some() { self.scratch.d_moe_bf16_part.ptr() } else { res_ptr },
            m: m as i32,
            n_embd: e as i32,
            n_experts: self.full_cfg.n_expert as i32,
            top_k: self.full_cfg.n_expert_used as i32,
            sh_inter: sh_inter as i32,
            hc: hc as i32,
            write_bf16_partial: i32::from(tp_ep.is_some()),
            route_scale: self.full_cfg.expert_weights_scale,
        };
        unsafe {
            self.kernels.launch("q4_swiglu_q8", &self.lcfg([(sh_inter as u32).div_ceil(256), m as u32, 1], [256, 1, 1], sh_stream, m), &mut ma)?;
        }
        blk.w_sh_down.launch_prequant(
            &self.kernels,
            sh_stream,
            self.scratch.d_sh_bf16.ptr(),
            self.scratch.d_sh_q8.ptr(),
            self.scratch.d_sh_ds.ptr(),
            self.scratch.d_sh_down.ptr(),
            m,
            1,
            0.0,
            0,
        )?;
        if use_aux {
            self.ev_join.record(&self.stream_aux)?;
        }
        let t_rtr = mark(&mut prof)?;
        let use_top16_rtr = self.full_cfg.n_expert > 256 || self.full_cfg.n_expert_used > 8;
        unsafe {
            if m > 8 {
                let (s1, s2) = if use_top16_rtr {
                    ("q4_router_top16_stage1", "q4_router_top16_stage2")
                } else {
                    ("q4_router_top8_stage1", "q4_router_top8_stage2")
                };
                self.kernels.launch(s1, &LaunchConfig::new([(m as u32).div_ceil(8), 1, 1], [256, 1, 1], &self.stream), &mut ma)?;
                self.kernels.launch(s2, &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut ma)?;
            } else {
                let rk = if use_top16_rtr { "q4_router_top16_softmax" } else { "q4_router_top8_softmax" };
                self.kernels.launch(rk, &self.lcfg([1, 1, 1], [256, 1, 1], &self.stream, m), &mut ma)?;
            }
        }
        end_mark(&mut prof, "moe_topk", t_rtr)?;
        let t_exps = mark(&mut prof)?;

        let moe_act_kind = if m == 1 {
            1 | 0x100
        } else if m <= 8 || (m <= 16 && !use_top16_rtr) {
            1 | 0x200
        } else {
            1
        }; // M=1 direct / M=2..16 O(1) active-expert lookup!
        match &blk.experts {
            DevMoeExperts::Resident(experts) => {
                experts.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_dst2src.ptr(),
                    self.scratch.d_eoff.ptr(),
                    self.scratch.d_exp_wts.ptr(),
                    self.scratch.d_mid_q8.ptr(),
                    self.scratch.d_mid_ds.ptr(),
                    self.scratch.d_exp_partials.ptr(),
                    m,
                    self.full_cfg.n_expert_used as usize,
                    moe_act_kind,
                    0.0,
                    0.0,
                )?;
            }
            DevMoeExperts::Streamed {
                layer_idx,
                w13_exp_scale,
                w2_exp_scale,
                ..
            } => {
                let mut ms = self
                    .moe_stream
                    .as_ref()
                    .context("missing CudaMoeStreamer for streamed Qwen4 block")?
                    .lock()
                    .map_err(|_| anyhow!("CudaMoeStreamer lock poisoned"))?;
                ms.launch_layer(
                    *layer_idx,
                    w13_exp_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                    w2_exp_scale.as_ref().map_or(0, DeviceBuffer::ptr),
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_dst2src.ptr(),
                    self.scratch.d_eoff.ptr(),
                    self.scratch.d_exp_wts.ptr(),
                    self.scratch.d_mid_q8.ptr(),
                    self.scratch.d_mid_ds.ptr(),
                    self.scratch.d_exp_partials.ptr(),
                    m,
                    self.full_cfg.n_expert_used as usize,
                    moe_act_kind,
                    0.0,
                    0.0,
                )?;
            }
        }
        end_mark(&mut prof, "moe_exps", t_exps)?;
        if use_aux {
            self.ev_join.wait_on(&self.stream)?;
        }

        unsafe {
            let (comb_gx, comb_tpb): (u32, u32) = if m <= 4 && e >= 2048 {
                (4, 128)
            } else if (e & 127) == 0 && e >= 2048 && e <= 4096 {
                (1, (e / 4) as u32)
            } else if e >= 2048 {
                (1, 512)
            } else {
                (1, 256)
            };
            self.kernels.launch("q4_moe_shexp_combine", &self.lcfg([comb_gx, m as u32, 1], [comb_tpb, 1, 1], &self.stream, m), &mut ma)?;
        }
        end_mark(&mut prof, "moe", t_moe)?;

        // AllReduce #2 (MoE + ShExp combined output at TP=2/4) + HC Combine (+ Next-Layer Norm)
        let t_ar2 = mark(&mut prof)?;
        if let Some(ep) = tp_ep {
            let next_down = self.weights.blocks.get(il + 1).map(|nb| nb.w_hc_attn_down.canonical);
            let skip_next_bf16 = next_norm_w == 0
                || next_down == Some(Canonical::Q8)
                || (m <= 8
                    && fused_hc_enabled
                    && self.full_cfg.hc_low_rank == 256
                    && matches!(next_down, Some(Canonical::Q5K | Canonical::Q4K)));
            let ar2_fused = if prof.is_none() && hc_v4 && !self.hc_xn_bf16_prefill(m) {
                ep.launch_allreduce_hc_combine_norm_q8(
                    &self.kernels,
                    &self.stream,
                    (2 + 2 * il + 1) as i32,
                    self.scratch.d_moe_bf16_part.ptr(),
                    self.scratch.d_inject_w.ptr(),
                    res_ptr,
                    next_norm_w,
                    if next_norm_w != 0 { self.scratch.d_xn_f32.ptr() } else { 0 },
                    if next_norm_w != 0 && !skip_next_bf16 { self.scratch.d_xn_bf16.ptr() } else { 0 },
                    if next_norm_w != 0 { self.scratch.d_xn_q8.ptr() } else { 0 },
                    if next_norm_w != 0 { self.scratch.d_xn_ds.ptr() } else { 0 },
                    m,
                    e,
                    hc,
                    eps,
                )?
            } else {
                false
            };
            if !ar2_fused {
                ep.launch_allreduce_bf16(
                    &self.kernels,
                    &self.stream,
                    (2 + 2 * il + 1) as i32,
                    self.scratch.d_moe_bf16_part.ptr(),
                    0,
                    0,
                    self.scratch.d_moe_bf16_part.ptr(),
                    0,
                    0,
                    0,
                    m,
                    e,
                    eps,
                )?;
                end_mark(&mut prof, "ar2_moe", t_ar2)?;
                let t_hcp = mark(&mut prof)?;
                if next_norm_w != 0 {
                    let mut hcn = Q4HcArgs {
                        res_hc: res_ptr,
                        sub_in: self.scratch.d_moe_bf16_part.ptr(),
                        norm_w: next_norm_w,
                        inject_w: self.scratch.d_inject_w.ptr(),
                        out_f32: self.scratch.d_xn_f32.ptr(),
                        out_bf16: if skip_next_bf16 { 0 } else { self.scratch.d_xn_bf16.ptr() },
                        out_q8: self.scratch.d_xn_q8.ptr(),
                        out_ds: self.scratch.d_xn_ds.ptr(),
                        m: m as i32,
                        n_embd: e as i32,
                        hc: hc as i32,
                        flags: 1 | (if self.hc_xn_bf16_prefill(m) { 2 } else { 0 }), // BF16 sub_in (+ BF16 d_xn in prefill)
                        eps,
                        ..Default::default()
                    };
                    unsafe {
                        if hc_v4 {
                            self.kernels.launch("q4_hc_combine_norm_q8_v4", &self.lcfg([hc as u32, m as u32, 1], [(e / 4) as u32, 1, 1], &self.stream, m), &mut hcn)?;
                        } else {
                            self.kernels.launch("q4_hc_combine_norm_q8", &LaunchConfig::new([hc as u32, m as u32, 1], [256, 1, 1], &self.stream), &mut hcn)?;
                        }
                    }
                } else {
                    let mut hcb = Q4HcArgs {
                        res_hc: res_ptr,
                        sub_in: self.scratch.d_moe_bf16_part.ptr(),
                        inject_w: self.scratch.d_inject_w.ptr(),
                        m: m as i32,
                        n_embd: e as i32,
                        hc: hc as i32,
                        flags: 1, // BF16 sub_in
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch("q4_hc_combine", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), m as u32, 1], [256, 1, 1], &self.stream), &mut hcb)?;
                    }
                }
                end_mark(&mut prof, "hc_post", t_hcp)?;
            } else {
                end_mark(&mut prof, "ar2_moe", t_ar2)?;
            }
        } else {
            end_mark(&mut prof, "ar2_moe", t_ar2)?;
        }
        Ok(())
    }

    fn owns_ple_block(&self) -> bool {
        self.weights.blocks.iter().any(|b| b.ple.is_some())
    }

    /// On non-PLE-owner PP stages with distributed all-GPU `VramSharded` PLE (`PpPleComm`),
    /// pre-enqueue ALL prefill chunks' `q4_ple_gather_vram` + `pp_ple_scatter_bf16` on dedicated
    /// `self.ple_stream` so Stage 0's `blk.ple` NEVER blocks behind downstream transformer blocks!
    fn launch_async_ple_prefill(
        &self,
        prompt: &[u32],
        pos0: usize,
        anchor_targets: &[(usize, prefix_cache::AnchorKind)],
    ) -> Result<Option<DeviceBuffer>> {
        let Some(ref pp_ple) = self.pp.pp_ple else {
            return Ok(None);
        };
        if self.owns_ple_block() || prompt.is_empty() {
            return Ok(None);
        }
        let Some(CudaPleStore::VramSharded {
            codes,
            params,
            fmt,
            scale,
            head_start,
            local_heads,
            row_offset,
            head_dim,
        }) = self.ple.as_ref()
        else {
            return Ok(None);
        };

        let base_len = pos0.min(self.tok_hist.len());
        let prev_need = self.full_cfg.ple_ngram_size.saturating_sub(1) as usize;
        let full_heads = self.full_cfg.ple_n_heads as usize;
        let hist_tail = &self.tok_hist[base_len.saturating_sub(prev_need)..base_len];
        let mut ring = [0u32; 16];
        let mut rlen = hist_tail.len().min(ring.len());
        ring[..rlen].copy_from_slice(&hist_tail[hist_tail.len() - rlen..]);

        let mut tmp_full = vec![0u32; full_heads];
        let mut local_rows = vec![0i32; prompt.len() * *local_heads];
        for (mi, &tok) in prompt.iter().enumerate() {
            self.full_cfg.ple_row_indices_into(tok, &ring[..rlen], &mut tmp_full);
            let dst_base = mi * *local_heads;
            for h_i in 0..*local_heads {
                local_rows[dst_base + h_i] = tmp_full[*head_start + h_i] as i32;
            }
            if prev_need > 0 {
                if rlen < prev_need.min(ring.len()) {
                    ring[rlen] = tok;
                    rlen += 1;
                } else if rlen > 0 {
                    ring.copy_within(1..rlen, 0);
                    ring[rlen - 1] = tok;
                }
            }
        }

        let d_rows_all = DeviceBuffer::alloc(&self.ctx, (local_rows.len() * 4).max(16))?;
        d_rows_all.write(0, bytemuck::cast_slice(&local_rows))?;

        let mut next_anchor_idx = 0usize;
        let mut pos = pos0;
        let mut off = 0usize;
        while off < prompt.len() {
            cancel::check_single_rank(self.tp_ep.is_some() || self.pp.pp_stages > 1)?;
            let take = next_prefill_chunk_take(
                pos,
                prompt.len() - off,
                self.chunk,
                anchor_targets,
                next_anchor_idx,
            );
            let mut ga = Q4QscPleArgs {
                row_indices: d_rows_all.ptr() + (off * *local_heads * 4) as u64,
                ple_codes: codes.ptr(),
                ple_params: params.as_ref().map_or(0, DeviceBuffer::ptr),
                out_bf16: self.scratch.d_ple_emb_bf16.ptr(),
                out_q8: 0,
                out_ds: 0,
                m: take as i32,
                local_heads: *local_heads as i32,
                head_dim: *head_dim as i32,
                row_offset: *row_offset as i32,
                fmt_and_flags: *fmt,
                scale: *scale,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "q4_ple_gather_vram",
                    &LaunchConfig::new([take as u32, 1, 1], [256, 1, 1], &self.ple_stream),
                    &mut ga,
                )?;
            }
            pp_ple.launch_scatter(&self.kernels, &self.ple_stream, self.scratch.d_ple_emb_bf16.ptr(), take)?;
            pos += take;
            off += take;
            while let Some(&(tp, _)) = anchor_targets.get(next_anchor_idx) {
                if pos >= tp {
                    next_anchor_idx += 1;
                } else {
                    break;
                }
            }
        }
        Ok(Some(d_rows_all))
    }

    /// Stage entry: optional distributed all-GPU PLE gather+scatter, then embed (Stage 0) or `pp_in` pull (Stage > 0).
    fn launch_stage_entry(&self, m: usize, allow_dma: bool, skip_ple_scatter: bool) -> Result<()> {
        self.launch_stage_entry_ex(m, allow_dma, skip_ple_scatter, false)
    }

    fn launch_stage_entry_ex(&self, m: usize, allow_dma: bool, skip_ple_scatter: bool, skip_embed: bool) -> Result<()> {
        if !skip_ple_scatter {
            if let Some(ref pp_ple) = self.pp.pp_ple {
                if let Some(CudaPleStore::VramSharded {
                    codes,
                    params,
                    fmt,
                    scale,
                    local_heads,
                    row_offset,
                    head_dim,
                    ..
                }) = self.ple.as_ref()
                {
                    let mut ga = Q4QscPleArgs {
                        row_indices: self.scratch.d_ple_rows.ptr(),
                        ple_codes: codes.ptr(),
                        ple_params: params.as_ref().map_or(0, DeviceBuffer::ptr),
                        out_bf16: self.scratch.d_ple_emb_bf16.ptr(),
                        out_q8: 0,
                        out_ds: 0,
                        m: m as i32,
                        local_heads: *local_heads as i32,
                        head_dim: *head_dim as i32,
                        row_offset: *row_offset as i32,
                        fmt_and_flags: *fmt,
                        scale: *scale,
                        ..Default::default()
                    };
                    unsafe {
                        self.kernels.launch("q4_ple_gather_vram", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut ga)?;
                    }
                    pp_ple.launch_scatter(&self.kernels, &self.stream, self.scratch.d_ple_emb_bf16.ptr(), m)?;
                }
            }
        }
        if self.pp.is_first() {
            if !skip_embed {
                let mut emb = Q4HcArgs {
                    tokens: self.scratch.d_tokens.ptr(),
                    embed_w: self.weights.embed_w.ptr(),
                    res_hc: self.scratch.d_res_hc.ptr(),
                    m: m as i32,
                    n_embd: self.full_cfg.n_embd as i32,
                    hc: self.full_cfg.hc_mult as i32,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("q4_embed_broadcast_hc", &self.lcfg([m as u32, 1, 1], [256, 1, 1], &self.stream, m), &mut emb)?;
                }
            }
        } else if let Some(ref pp_in) = self.pp.pp_in {
            pp_in.launch_pull_f32(
                &self.kernels,
                &self.stream,
                self.scratch.d_res_hc.ptr(),
                m * self.full_cfg.hc_dim() as usize,
                allow_dma,
            )?;
        }
        Ok(())
    }

    fn launch_trunk_body_profiled(
        &self,
        m: usize,
        compute_head_tail_rows: usize,
        allow_dma: bool,
        skip_ple_scatter: bool,
        tag: &str,
    ) -> Result<()> {
        let sp = self.single_slot_ptrs();
        let mut prof: Vec<(&'static str, Event, Event)> = Vec::with_capacity(420);
        let ev_tot0 = Event::new_timed(&self.ctx)?;
        ev_tot0.record(&self.stream)?;
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }
        self.launch_stage_entry(m, allow_dma, skip_ple_scatter)?;
        let chain_hc = self.tp_ep.is_some() && std::env::var("LUNATIC_HC_CHAIN").ok().as_deref() != Some("0");
        let n_blk = self.weights.blocks.len();
        for (il, blk) in self.weights.blocks.iter().enumerate() {
            let kv_layer = match &blk.mixer {
                DevMixer::Qsa { qsa_idx, .. } => *qsa_idx as usize,
                _ => 0,
            };
            let prev_chained = chain_hc && il > 0 && blk.ple.is_none();
            let next_norm = if chain_hc && il + 1 < n_blk && self.weights.blocks[il + 1].ple.is_none() {
                self.weights.blocks[il + 1].hc_attn_norm.ptr()
            } else {
                0
            };
            self.launch_block_timed(
                il,
                blk,
                m,
                self.scratch.d_res_hc.ptr(),
                self.scratch.d_frame.ptr(),
                &self.local_cfg,
                self.d_kv_cache.ptr(),
                kv_layer,
                false,
                true,
                prev_chained,
                next_norm,
                Some(&mut prof),
                self.has_dflash(),
                false,
                &sp,
                None,
                None,
                None,
            )?;
        }
        if let Some(ref pp_out) = self.pp.pp_out {
            pp_out.launch_push_f32(&self.kernels, &self.stream, self.scratch.d_res_hc.ptr(), m * self.full_cfg.hc_dim() as usize, allow_dma)?;
        } else if compute_head_tail_rows > 0 {
            let ev_h0 = Event::new_timed(&self.ctx)?;
            ev_h0.record(&self.stream)?;
            let tail = compute_head_tail_rows.min(m);
            let skip = m - tail;
            let res_tail_ptr = self.scratch.d_res_hc.ptr() + (skip * self.full_cfg.hc_dim() as usize * 4) as u64;
            self.launch_output_head(tail, res_tail_ptr)?;
            let ev_h1 = Event::new_timed(&self.ctx)?;
            ev_h1.record(&self.stream)?;
            prof.push(("lm_head", ev_h0, ev_h1));
        }
        let ev_tot1 = Event::new_timed(&self.ctx)?;
        ev_tot1.record(&self.stream)?;
        self.stream.synchronize()?;
        let tot_ms = ev_tot1.elapsed_ms(&ev_tot0)?;
        let mut sums: std::collections::BTreeMap<&'static str, (usize, f64)> = std::collections::BTreeMap::new();
        for (lbl, a, b) in &prof {
            let ms = b.elapsed_ms(a)? as f64;
            let ent = sums.entry(*lbl).or_insert((0, 0.0));
            ent.0 += 1;
            ent.1 += ms;
        }
        let accounted: f64 = sums.values().map(|v| v.1).sum();
        eprintln!("[STAGE_PROFILE {tag} m={m}] total={tot_ms:.3}ms accounted={accounted:.3}ms:");
        for (lbl, (cnt, ms)) in &sums {
            eprintln!("  {lbl:12}: {ms:7.3}ms ({:5.1}%, n={cnt:2}, avg={:6.1}us)", 100.0 * ms / (tot_ms as f64).max(1e-6), ms * 1000.0 / (*cnt as f64));
        }
        Ok(())
    }

    fn launch_trunk_body(&self, m: usize, compute_head_tail_rows: usize) -> Result<()> {
        self.launch_trunk_body_ex(m, compute_head_tail_rows, false, false)
    }

    fn launch_trunk_body_ex(&self, m: usize, compute_head_tail_rows: usize, allow_dma: bool, skip_ple_scatter: bool) -> Result<()> {
        self.launch_trunk_body_inner(m, compute_head_tail_rows, allow_dma, skip_ple_scatter, false)
    }

    fn launch_trunk_body_inner(&self, m: usize, compute_head_tail_rows: usize, allow_dma: bool, skip_ple_scatter: bool, skip_embed: bool) -> Result<()> {
        self.launch_trunk_body_dflash(m, compute_head_tail_rows, allow_dma, skip_ple_scatter, skip_embed, self.has_dflash(), false, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_trunk_body_dflash(
        &self,
        m: usize,
        compute_head_tail_rows: usize,
        allow_dma: bool,
        skip_ple_scatter: bool,
        skip_embed: bool,
        capture_taps: bool,
        save_replay: bool,
        tree: Option<&TreeFrame>,
    ) -> Result<()> {
        let sp = self.single_slot_ptrs();
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }
        self.launch_stage_entry_ex(m, allow_dma, skip_ple_scatter, skip_embed)?;

        let chain_hc = self.tp_ep.is_some() && std::env::var("LUNATIC_HC_CHAIN").ok().as_deref() != Some("0");
        let n_blk = self.weights.blocks.len();
        for (il, blk) in self.weights.blocks.iter().enumerate() {
            let kv_layer = match &blk.mixer {
                DevMixer::Qsa { qsa_idx, .. } => *qsa_idx as usize,
                _ => 0,
            };
            let prev_chained = chain_hc && il > 0 && blk.ple.is_none();
            let next_norm = if chain_hc && il + 1 < n_blk && self.weights.blocks[il + 1].ple.is_none() {
                self.weights.blocks[il + 1].hc_attn_norm.ptr()
            } else {
                0
            };
            self.launch_block_timed(
                il,
                blk,
                m,
                self.scratch.d_res_hc.ptr(),
                self.scratch.d_frame.ptr(),
                &self.local_cfg,
                sp.kv,
                kv_layer,
                false,
                true,
                prev_chained,
                next_norm,
                None,
                capture_taps,
                save_replay,
                &sp,
                None,
                tree,
                None,
            )?;
        }

        if let Some(ref pp_out) = self.pp.pp_out {
            pp_out.launch_push_f32(&self.kernels, &self.stream, self.scratch.d_res_hc.ptr(), m * self.full_cfg.hc_dim() as usize, allow_dma)?;
        } else if compute_head_tail_rows > 0 {
            let tail = compute_head_tail_rows.min(m);
            let skip = m - tail;
            let res_tail_ptr = self.scratch.d_res_hc.ptr() + (skip * self.full_cfg.hc_dim() as usize * 4) as u64;
            self.launch_output_head(tail, res_tail_ptr)?;
        }
        Ok(())
    }

    fn launch_trunk_body_sampled(&self, m: usize, compute_head: bool) -> Result<()> {
        self.launch_trunk_body_sampled_ex(m, compute_head, false, false)
    }

    fn launch_trunk_body_sampled_ex(&self, m: usize, compute_head: bool, allow_dma: bool, skip_ple_scatter: bool) -> Result<()> {
        let sp = self.single_slot_ptrs();
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }
        self.launch_stage_entry(m, allow_dma, skip_ple_scatter)?;
        let chain_hc = self.tp_ep.is_some() && std::env::var("LUNATIC_HC_CHAIN").ok().as_deref() != Some("0");
        let n_blk = self.weights.blocks.len();
        for (il, blk) in self.weights.blocks.iter().enumerate() {
            let kv_layer = match &blk.mixer {
                DevMixer::Qsa { qsa_idx, .. } => *qsa_idx as usize,
                _ => 0,
            };
            let prev_chained = chain_hc && il > 0 && blk.ple.is_none();
            let next_norm = if chain_hc && il + 1 < n_blk && self.weights.blocks[il + 1].ple.is_none() {
                self.weights.blocks[il + 1].hc_attn_norm.ptr()
            } else {
                0
            };
            self.launch_block_timed(
                il,
                blk,
                m,
                self.scratch.d_res_hc.ptr(),
                self.scratch.d_frame.ptr(),
                &self.local_cfg,
                self.d_kv_cache.ptr(),
                kv_layer,
                false,
                true,
                prev_chained,
                next_norm,
                None,
                false,
                false,
                &sp,
                None,
                None,
                None,
            )?;
        }
        if let Some(ref pp_out) = self.pp.pp_out {
            pp_out.launch_push_f32(&self.kernels, &self.stream, self.scratch.d_res_hc.ptr(), m * self.full_cfg.hc_dim() as usize, allow_dma)?;
        } else if compute_head {
            let skip = m - 1;
            let res_tail_ptr = self.scratch.d_res_hc.ptr() + (skip * self.full_cfg.hc_dim() as usize * 4) as u64;
            self.launch_output_head_sampled(res_tail_ptr)?;
        }
        Ok(())
    }

    fn launch_trunk_body_sample_verify(&self, m: usize) -> Result<()> {
        let sp = self.single_slot_ptrs();
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }
        self.launch_stage_entry(m, false, false)?;
        let chain_hc = self.tp_ep.is_some() && std::env::var("LUNATIC_HC_CHAIN").ok().as_deref() != Some("0");
        let n_blk = self.weights.blocks.len();
        for (il, blk) in self.weights.blocks.iter().enumerate() {
            let kv_layer = match &blk.mixer {
                DevMixer::Qsa { qsa_idx, .. } => *qsa_idx as usize,
                _ => 0,
            };
            let prev_chained = chain_hc && il > 0 && blk.ple.is_none();
            let next_norm = if chain_hc && il + 1 < n_blk && self.weights.blocks[il + 1].ple.is_none() {
                self.weights.blocks[il + 1].hc_attn_norm.ptr()
            } else {
                0
            };
            self.launch_block_timed(
                il,
                blk,
                m,
                self.scratch.d_res_hc.ptr(),
                self.scratch.d_frame.ptr(),
                &self.local_cfg,
                self.d_kv_cache.ptr(),
                kv_layer,
                false,
                true,
                prev_chained,
                next_norm,
                None,
                false,
                false,
                &sp,
                None,
                None,
                None,
            )?;
        }
        if let Some(ref pp_out) = self.pp.pp_out {
            return pp_out.launch_push_f32(&self.kernels, &self.stream, self.scratch.d_res_hc.ptr(), m * self.full_cfg.hc_dim() as usize, false);
        }
        let head = self.weights.head.as_ref().context("output head missing on last stage")?;
        self.launch_hc_mix(
            m,
            self.scratch.d_res_hc.ptr(),
            head.out_hc_norm.ptr(),
            &head.w_out_hc_down,
            &head.w_out_hc_up,
            false,
            false,
            false,
            Self::linear_needs_bf16_x(&head.w_output),
        )?;
        head.w_output.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            self.scratch.d_logits.ptr(),
            m,
            1,
            0.0,
            0,
        )?;
        if let Some(ep) = &self.tp_ep {
            ep.launch_vocab_sample_verify(
                &self.kernels,
                &self.stream,
                (2 + 2 * self.weights.blocks.len()) as i32,
                self.scratch.d_logits.ptr(),
                self.scratch.d_am_vals.ptr(),
                self.scratch.d_sample_cfg.ptr(),
                self.scratch.d_argmax.ptr(),
                m,
                self.weights.local_vocab,
                self.weights.vocab_offset,
                self.full_cfg.vocab_size as usize,
            )
        } else {
            let mut s1 = crate::params::Tp2VocabRedArgs {
                local_logits: self.scratch.d_logits.ptr(),
                out_toks: self.scratch.d_am_vals.ptr(),
                rows: m as i32,
                local_vocab: self.weights.local_vocab as i32,
                vocab_offset: 0,
                unpadded_vocab: self.full_cfg.vocab_size as i32,
                ..Default::default()
            };
            let mut s2 = crate::params::Tp2VocabRedArgs {
                local_logits: self.scratch.d_am_vals.ptr(),
                draft_toks: self.scratch.d_sample_cfg.ptr(),
                out_toks: self.scratch.d_argmax.ptr(),
                rows: m as i32,
                local_vocab: self.weights.local_vocab as i32,
                vocab_offset: 0,
                unpadded_vocab: self.full_cfg.vocab_size as i32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("tp2_sample_topk_stage1", &LaunchConfig::new([64, m as u32, 1], [256, 1, 1], &self.stream), &mut s1)?;
                self.kernels.launch("tp2_sample_verify_reduce", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut s2)
            }
        }
    }

    fn launch_output_logits(&self, res_ptr: u64) -> Result<()> {
        let head = self.weights.head.as_ref().context("output head missing on last stage")?;
        self.launch_hc_mix(
            1,
            res_ptr,
            head.out_hc_norm.ptr(),
            &head.w_out_hc_down,
            &head.w_out_hc_up,
            false,
            false,
            false,
            Self::linear_needs_bf16_x(&head.w_output),
        )?;
        head.w_output.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            self.scratch.d_logits.ptr(),
            1,
            1,
            0.0,
            0,
        )
    }

    fn launch_output_head_sampled(&self, res_ptr: u64) -> Result<()> {
        self.launch_output_logits(res_ptr)?;
        if let Some(ep) = &self.tp_ep {
            ep.launch_vocab_sample(
                &self.kernels,
                &self.stream,
                (2 + 2 * self.weights.blocks.len()) as i32,
                self.scratch.d_logits.ptr(),
                self.scratch.d_am_vals.ptr(),
                self.scratch.d_sample_cfg.ptr(),
                self.scratch.d_argmax.ptr(),
                self.weights.local_vocab,
                self.weights.vocab_offset,
                self.full_cfg.vocab_size as usize,
            )
        } else {
            let mut s1 = crate::params::Tp2VocabRedArgs {
                local_logits: self.scratch.d_logits.ptr(),
                out_toks: self.scratch.d_am_vals.ptr(),
                rows: 1,
                local_vocab: self.weights.local_vocab as i32,
                vocab_offset: 0,
                unpadded_vocab: self.full_cfg.vocab_size as i32,
                ..Default::default()
            };
            let mut s2 = crate::params::Tp2VocabRedArgs {
                local_logits: self.scratch.d_am_vals.ptr(),
                draft_toks: self.scratch.d_sample_cfg.ptr(),
                out_toks: self.scratch.d_argmax.ptr(),
                rows: 1,
                local_vocab: self.weights.local_vocab as i32,
                vocab_offset: 0,
                unpadded_vocab: self.full_cfg.vocab_size as i32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("tp2_sample_topk_stage1", &LaunchConfig::new([64, 1, 1], [256, 1, 1], &self.stream), &mut s1)?;
                self.kernels.launch("tp2_sample_reduce", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut s2)
            }
        }
    }

    fn launch_output_head(&self, tail_rows: usize, res_ptr: u64) -> Result<()> {
        let head = self.weights.head.as_ref().context("output head missing on last stage")?;
        let use_df_head = self.dflash.is_some() && (tail_rows > self.ext_m.max(4) || (tail_rows > 1 && self.batch_m <= 1));
        let (logits_ptr, am_vals_ptr, am_idxs_ptr, argmax_ptr) = if use_df_head {
            let df = self.dflash.as_ref().unwrap();
            (df.d_logits.ptr(), df.d_am_vals.ptr(), df.d_am_idxs.ptr(), df.d_argmax.ptr())
        } else {
            (
                self.scratch.d_logits.ptr(),
                self.scratch.d_am_vals.ptr(),
                self.scratch.d_am_idxs.ptr(),
                self.scratch.d_argmax.ptr(),
            )
        };
        self.launch_hc_mix(
            tail_rows,
            res_ptr,
            head.out_hc_norm.ptr(),
            &head.w_out_hc_down,
            &head.w_out_hc_up,
            false,
            false,
            false,
            Self::linear_needs_bf16_x(&head.w_output),
        )?;
        if head.w_output.is_q6kp() && tail_rows <= 16 {
            if let Some(ep) = &self.tp_ep {
                head.w_output.launch_q6kp_screened_argmax(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_q6kp_xabs.ptr(),
                    logits_ptr,
                    self.scratch.d_q6kp_meta.ptr(),
                    am_vals_ptr,
                    am_idxs_ptr,
                    tail_rows,
                    0,
                )?;
                return ep.launch_vocab_argmax_ex(
                    &self.kernels,
                    &self.stream,
                    (2 + 2 * self.weights.blocks.len()) as i32,
                    am_vals_ptr,
                    am_idxs_ptr,
                    argmax_ptr,
                    tail_rows,
                    1,
                    self.weights.vocab_offset,
                    self.full_cfg.vocab_size as usize,
                    0.0,
                    2,
                );
            } else {
                return head.w_output.launch_q6kp_screened_argmax(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_q6kp_xabs.ptr(),
                    logits_ptr,
                    self.scratch.d_q6kp_meta.ptr(),
                    0,
                    argmax_ptr,
                    tail_rows,
                    0,
                );
            }
        }
        if head.w_output.is_q8p() && tail_rows <= 16 {
            if let Some(ep) = &self.tp_ep {
                let base_sync = (2 + 2 * self.weights.blocks.len()) as i32;
                let sync_thr = tail_rows <= 4
                    && std::env::var("LUNATIC_Q8P_NO_SYNC_THR").ok().as_deref() != Some("1");
                head.w_output.launch_q8p_screened_argmax_tp(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_q6kp_xabs.ptr(),
                    logits_ptr,
                    self.scratch.d_q6kp_meta.ptr(),
                    am_vals_ptr,
                    am_idxs_ptr,
                    tail_rows,
                    0,
                    if sync_thr { Some((ep, base_sync)) } else { None },
                )?;
                let am_sync = if sync_thr { base_sync + 1 } else { base_sync };
                return ep.launch_vocab_argmax_ex(
                    &self.kernels,
                    &self.stream,
                    am_sync,
                    am_vals_ptr,
                    am_idxs_ptr,
                    argmax_ptr,
                    tail_rows,
                    1,
                    self.weights.vocab_offset,
                    self.full_cfg.vocab_size as usize,
                    0.0,
                    2,
                );
            } else {
                return head.w_output.launch_q8p_screened_argmax(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_q6kp_xabs.ptr(),
                    logits_ptr,
                    self.scratch.d_q6kp_meta.ptr(),
                    0,
                    argmax_ptr,
                    tail_rows,
                    0,
                );
            }
        }
        head.w_output.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            logits_ptr,
            tail_rows,
            1,
            0.0,
            0,
        )?;
        if let Some(ep) = &self.tp_ep {
            let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
            let mut aa = Q4ArgmaxArgs {
                logits: logits_ptr,
                part_vals: am_vals_ptr,
                part_idxs: am_idxs_ptr,
                out_toks: argmax_ptr,
                m: tail_rows as i32,
                vocab: self.weights.local_vocab as i32,
                num_parts,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, tail_rows as u32, 1], [256, 1, 1], &self.stream), &mut aa)?;
            }
            ep.launch_vocab_argmax_ex(
                &self.kernels,
                &self.stream,
                (2 + 2 * self.weights.blocks.len()) as i32,
                am_vals_ptr,
                am_idxs_ptr,
                argmax_ptr,
                tail_rows,
                num_parts as usize,
                self.weights.vocab_offset,
                self.full_cfg.vocab_size as usize,
                0.0,
                2,
            )
        } else {
            let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
            let mut aa = Q4ArgmaxArgs {
                logits: logits_ptr,
                part_vals: am_vals_ptr,
                part_idxs: am_idxs_ptr,
                out_toks: argmax_ptr,
                m: tail_rows as i32,
                vocab: self.weights.local_vocab as i32,
                num_parts,
                _pad: 0,
            };
            unsafe {
                self.kernels.launch("q4_argmax_stage1", &self.lcfg([num_parts as u32, tail_rows as u32, 1], [256, 1, 1], &self.stream, tail_rows), &mut aa)?;
                self.kernels.launch("q4_argmax_stage2", &self.lcfg([1, tail_rows as u32, 1], [64, 1, 1], &self.stream, tail_rows), &mut aa)
            }
        }
    }

    fn launch_mtp_body(&self, kv_only: bool) -> Result<()> {
        self.launch_mtp_body_at(
            self.scratch.d_mtp_tok.ptr(),
            self.scratch.d_mtp_frame.ptr(),
            self.scratch.d_mtp_argmax.ptr(),
            kv_only,
        )
    }

    fn launch_mtp_body_at(&self, tok_ptr: u64, frame_ptr: u64, out_argmax_ptr: u64, kv_only: bool) -> Result<()> {
        self.launch_mtp_body_at_timed(tok_ptr, frame_ptr, out_argmax_ptr, kv_only, None)
    }

    fn launch_mtp_body_at_timed(
        &self,
        tok_ptr: u64,
        frame_ptr: u64,
        out_argmax_ptr: u64,
        kv_only: bool,
        mut prof: Option<&mut Vec<(&'static str, Event, Event)>>,
    ) -> Result<()> {
        let sp = self.single_slot_ptrs();
        let mtp = self.weights.mtp.as_ref().context("MTP not loaded")?;
        let mtp_kv = self.d_mtp_kv_cache.as_ref().context("MTP KV missing")?;
        let e = self.full_cfg.n_embd as i32;
        let hc = self.full_cfg.hc_mult as i32;
        let mark = |p: &mut Option<&mut Vec<(&'static str, Event, Event)>>| -> Result<Option<Event>> {
            if p.is_some() {
                let ev = Event::new_timed(&self.ctx)?;
                ev.record(&self.stream)?;
                Ok(Some(ev))
            } else {
                Ok(None)
            }
        };
        let end_mark = |p: &mut Option<&mut Vec<(&'static str, Event, Event)>>, label: &'static str, st: Option<Event>| -> Result<()> {
            if let (Some(vec), Some(ev0)) = (p.as_deref_mut(), st) {
                let ev1 = Event::new_timed(&self.ctx)?;
                ev1.record(&self.stream)?;
                vec.push((label, ev0, ev1));
            }
            Ok(())
        };

        let t_eh = mark(&mut prof)?;
        let mut emb = Q4HcArgs {
            tokens: tok_ptr,
            embed_w: self.weights.embed_w.ptr(),
            out_f32: self.scratch.d_mtp_tok_emb.ptr(),
            m: 1,
            n_embd: e,
            hc,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_embed_broadcast_hc", &LaunchConfig::new([1, 1, 1], [256, 1, 1], &self.stream), &mut emb)?;
        }

        let mut mp = Q4HcArgs {
            res_hc: self.scratch.d_mtp_h_in.ptr(),
            sub_in: self.scratch.d_mtp_tok_emb.ptr(),
            norm_w: mtp.enorm_hnorm.ptr(),
            out_bf16: self.scratch.d_mtp_eh_bf16.ptr(),
            out_q8: self.scratch.d_mtp_eh_q8.ptr(),
            out_ds: self.scratch.d_mtp_eh_ds.ptr(),
            m: 1,
            n_embd: e,
            hc,
            eps: self.full_cfg.rms_eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_mtp_prep_q8", &LaunchConfig::new([hc as u32, 1, 1], [256, 1, 1], &self.stream), &mut mp)?;
        }

        // `eh_proj` batched over `hc = 4` streams -> `d_mtp_hc_out [4, n_embd]`
        mtp.w_eh_proj.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_mtp_eh_bf16.ptr(),
            self.scratch.d_mtp_eh_q8.ptr(),
            self.scratch.d_mtp_eh_ds.ptr(),
            self.scratch.d_mtp_hc_out.ptr(),
            hc as usize,
            1,
            0.0,
            0,
        )?;
        end_mark(&mut prof, "mtp_eh", t_eh)?;

        let tp_mtp = mtp.tp_sharded && self.tp_ep.is_some();
        let b_cfg = if mtp.tp_sharded { &self.local_cfg } else { &self.full_cfg };
        if !kv_only && tp_mtp {
            self.tp_ep.as_ref().unwrap().launch_begin_step(&self.kernels, &self.stream)?;
        }

        self.launch_block_timed(
            self.weights.blocks.len(),
            &mtp.block,
            1,
            self.scratch.d_mtp_hc_out.ptr(),
            frame_ptr,
            b_cfg,
            mtp_kv.ptr(),
            0,
            kv_only,
            !kv_only && tp_mtp,
            false,
            0,
            prof.as_deref_mut(),
            false,
            false,
                &sp,
                None,
                None,
                None,
        )?;

        if !kv_only {
            let t_hd = mark(&mut prof)?;
            self.launch_hc_mix(
                1,
                self.scratch.d_mtp_hc_out.ptr(),
                mtp.hc_head_norm.ptr(),
                &mtp.w_hc_head_down,
                &mtp.w_hc_head_up,
                false,
                false,
                false,
                true,
            )?;
            end_mark(&mut prof, "mtp_hc_head", t_hd)?;
            let t_mo = mark(&mut prof)?;
            let mtp_sync_idx = (2 + 2 * self.weights.blocks.len() + 2) as i32;
            if mtp.w_mtp_output.is_q4kp() {
                if tp_mtp {
                    mtp.w_mtp_output.launch_q4kp_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        0,
                    )?;
                    self.tp_ep.as_ref().unwrap().launch_vocab_argmax_ex(
                        &self.kernels,
                        &self.stream,
                        mtp_sync_idx,
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        out_argmax_ptr,
                        1,
                        1,
                        mtp.vocab_offset,
                        mtp.full_vocab,
                        0.0,
                        2,
                    )?;
                } else {
                    mtp.w_mtp_output.launch_q4kp_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        0,
                        out_argmax_ptr,
                        0,
                    )?;
                }
                end_mark(&mut prof, "mtp_output", t_mo)?;
            } else if mtp.w_mtp_output.is_q6kp() {
                if tp_mtp {
                    mtp.w_mtp_output.launch_q6kp_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        1,
                        0,
                    )?;
                    self.tp_ep.as_ref().unwrap().launch_vocab_argmax_ex(
                        &self.kernels,
                        &self.stream,
                        mtp_sync_idx,
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        out_argmax_ptr,
                        1,
                        1,
                        mtp.vocab_offset,
                        mtp.full_vocab,
                        0.0,
                        2,
                    )?;
                } else {
                    mtp.w_mtp_output.launch_q6kp_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        0,
                        out_argmax_ptr,
                        1,
                        0,
                    )?;
                }
                end_mark(&mut prof, "mtp_output", t_mo)?;
            } else if mtp.w_mtp_output.is_q8p() {
                if tp_mtp {
                    mtp.w_mtp_output.launch_q8p_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        1,
                        0,
                    )?;
                    self.tp_ep.as_ref().unwrap().launch_vocab_argmax_ex(
                        &self.kernels,
                        &self.stream,
                        mtp_sync_idx,
                        self.scratch.d_am_vals.ptr(),
                        self.scratch.d_am_idxs.ptr(),
                        out_argmax_ptr,
                        1,
                        1,
                        mtp.vocab_offset,
                        mtp.full_vocab,
                        0.0,
                        2,
                    )?;
                } else {
                    mtp.w_mtp_output.launch_q8p_screened_argmax(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_q6kp_xabs.ptr(),
                        self.scratch.d_logits.ptr(),
                        self.scratch.d_q6kp_meta.ptr(),
                        0,
                        out_argmax_ptr,
                        1,
                        0,
                    )?;
                }
                end_mark(&mut prof, "mtp_output", t_mo)?;
            } else {
                mtp.w_mtp_output.launch_prequant(
                    &self.kernels,
                    &self.stream,
                    self.scratch.d_cur_bf16.ptr(),
                    self.scratch.d_cur_q8.ptr(),
                    self.scratch.d_cur_ds.ptr(),
                    self.scratch.d_logits.ptr(),
                    1,
                    1,
                    0.0,
                    0,
                )?;
                end_mark(&mut prof, "mtp_output", t_mo)?;
                let t_am = mark(&mut prof)?;
                if tp_mtp {
                    self.tp_ep.as_ref().unwrap().launch_vocab_argmax_ex(
                        &self.kernels,
                        &self.stream,
                        mtp_sync_idx,
                        self.scratch.d_logits.ptr(),
                        0,
                        out_argmax_ptr,
                        1,
                        mtp.w_mtp_output.rows,
                        mtp.vocab_offset,
                        mtp.full_vocab,
                        0.0,
                        0,
                    )?;
                } else {
                    let mv = mtp.w_mtp_output.rows;
                    let num_parts = 64.min(mv.max(1)) as i32;
                    let mut aa = Q4ArgmaxArgs {
                        logits: self.scratch.d_logits.ptr(),
                        part_vals: self.scratch.d_am_vals.ptr(),
                        part_idxs: self.scratch.d_am_idxs.ptr(),
                        out_toks: out_argmax_ptr,
                        m: 1,
                        vocab: mv as i32,
                        num_parts,
                        _pad: 0,
                    };
                    unsafe {
                        self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, 1, 1], [256, 1, 1], &self.stream), &mut aa)?;
                        self.kernels.launch("q4_argmax_stage2", &LaunchConfig::new([1, 1, 1], [64, 1, 1], &self.stream), &mut aa)?;
                    }
                }
                end_mark(&mut prof, "mtp_argmax", t_am)?;
            }
        }
        Ok(())
    }

    /// E6-DRAFT-CHAIN: Run `k_draft` chained `blk.40` draft steps in ONE CUDA Graph with 1 sync!
    fn run_mtp_draft_chain(&mut self, first_tok: u32, pos0: usize, k_draft: usize, out: &mut [u32]) -> Result<()> {
        ensure!(k_draft >= 1 && k_draft <= 4, "invalid k_draft={k_draft}");
        if k_draft == 1 || std::env::var("LUNATIC_FAST_MTP_ROUND").ok().as_deref() == Some("0") {
            let mut d_in = first_tok;
            for d in 0..k_draft {
                self.start_ple_prefetch(d_in, pos0 + d);
                let dt = self.run_mtp_step(d_in, pos0 + d, false)?;
                out[d] = dt;
                d_in = dt;
                if d + 1 < k_draft {
                    self.copy_mtp_out_to_mtp_h()?;
                }
            }
            return Ok(());
        }
        self.ctx.bind()?;
        let tok_i32 = first_tok as i32;
        self.scratch.d_mtp_tok.write_async(0, &tok_i32.to_le_bytes(), &self.stream)?;
        let mut frames = [0u32; 16];
        for d in 0..k_draft {
            frames[d * 4] = (pos0 + d) as u32;
            frames[d * 4 + 2] = 1;
        }
        self.scratch.d_mtp_frame.write_async(0, bytemuck::cast_slice(&frames[..k_draft * 4]), &self.stream)?;

        let launch_chain = |this: &Self| -> Result<()> {
            for d in 0..k_draft {
                if d > 0 {
                    this.copy_mtp_out_to_mtp_h()?;
                }
                let tok_p = if d == 0 {
                    this.scratch.d_mtp_tok.ptr()
                } else {
                    this.scratch.d_mtp_argmax.ptr() + ((d - 1) * 4) as u64
                };
                let frame_p = this.scratch.d_mtp_frame.ptr() + (d * 16) as u64;
                let out_p = this.scratch.d_mtp_argmax.ptr() + (d * 4) as u64;
                this.launch_mtp_body_at(tok_p, frame_p, out_p, false)?;
            }
            Ok(())
        };

        let use_graph = !env_flag("QWEN4_NO_GRAPH");
        if use_graph {
            if let Some((gk, exec)) = self.graph_mtp_draft_k.as_ref() {
                if *gk == k_draft {
                    exec.launch(&self.stream)?;
                } else {
                    launch_chain(self)?;
                }
            } else if self.mtp_draft_k_warmed != k_draft {
                launch_chain(self)?;
                self.mtp_draft_k_warmed = k_draft;
            } else if let Some(exec) = try_capture_graph(&self.stream, || launch_chain(self))? {
                self.graph_mtp_draft_k = Some((k_draft, exec));
            }
        } else {
            launch_chain(self)?;
        }

        self.stream.synchronize()?;
        let mut ids_i32 = [0i32; 4];
        self.scratch.d_mtp_argmax.read(0, bytemuck::cast_slice_mut(&mut ids_i32[..k_draft]))?;
        for d in 0..k_draft {
            out[d] = ids_i32[d] as u32;
        }
        Ok(())
    }

    /// E13-MTP-POST + R4-3A: Batched `kv_only` `blk.40` refresh for `n_kv >= 2` tokens, aliasing idle `d_qkvz`.
    /// When `src_from_h_in == false` (normal): `h_prev[0] = d_res_hc[0]`, `h_prev[1..] = d_res_hc[1..]`.
    /// When `src_from_h_in == true` (after suffix bypass): `h_prev[0] = d_mtp_h_in`, `h_prev[1..] = d_res_hc[0..]`.
    fn launch_mtp_kv_batch(&self, n_kv: usize, tok_ptr: u64, frame_ptr: u64, src_from_h_in: bool) -> Result<()> {
        let mtp = self.weights.mtp.as_ref().context("MTP not loaded")?;
        let mtp_kv = self.d_mtp_kv_cache.as_ref().context("MTP KV missing")?;
        let e = self.full_cfg.n_embd as usize;
        let hc = self.full_cfg.hc_mult as usize;
        let hc_dim = self.full_cfg.hc_dim() as usize;

        let base_ptr = self.scratch.d_qkvz.ptr();
        let p_tok_emb = base_ptr;
        let p_hc_out = p_tok_emb + align256(n_kv * e * 4) as u64;
        let p_eh_bf16 = p_hc_out + align256(n_kv * hc_dim * 4) as u64;
        let p_eh_q8 = p_eh_bf16 + align256(n_kv * hc * 2 * e * 2) as u64;
        let p_eh_ds = p_eh_q8 + align256(n_kv * hc * 2 * e) as u64;

        let mut emb = Q4HcArgs {
            tokens: tok_ptr,
            embed_w: self.weights.embed_w.ptr(),
            out_f32: p_tok_emb,
            m: n_kv as i32,
            n_embd: e as i32,
            hc: hc as i32,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_embed_broadcast_hc", &LaunchConfig::new([n_kv as u32, 1, 1], [256, 1, 1], &self.stream), &mut emb)?;
        }

        let (h0_ptr, hrest_ptr) = if src_from_h_in {
            (self.scratch.d_mtp_h_in.ptr(), self.scratch.d_res_hc.ptr())
        } else {
            (self.scratch.d_res_hc.ptr(), self.scratch.d_res_hc.ptr() + (hc_dim * 4) as u64)
        };
        let mut mp = Q4HcArgs {
            res_hc: hrest_ptr,
            sub_in: p_tok_emb,
            norm_w: mtp.enorm_hnorm.ptr(),
            inject_w: h0_ptr,
            out_bf16: p_eh_bf16,
            out_q8: p_eh_q8,
            out_ds: p_eh_ds,
            m: n_kv as i32,
            n_embd: e as i32,
            hc: hc as i32,
            eps: self.full_cfg.rms_eps,
            ..Default::default()
        };
        unsafe {
            self.kernels.launch("q4_mtp_prep_q8_batch", &LaunchConfig::new([hc as u32, n_kv as u32, 1], [256, 1, 1], &self.stream), &mut mp)?;
        }

        mtp.w_eh_proj.launch_prequant(
            &self.kernels,
            &self.stream,
            p_eh_bf16,
            p_eh_q8,
            p_eh_ds,
            p_hc_out,
            n_kv * hc,
            1,
            0.0,
            0,
        )?;

        let b_cfg = if mtp.tp_sharded { &self.local_cfg } else { &self.full_cfg };
        self.launch_block(
            self.weights.blocks.len(),
            &mtp.block,
            n_kv,
            p_hc_out,
            frame_ptr,
            b_cfg,
            mtp_kv.ptr(),
            0,
            true,
            false,
        )
    }

    /// E13-MTP-POST + R4-3A: Unified post-verify `blk.40` KV refresh + `copy_res_slot_to_mtp_h` + `k_draft` draft steps
    /// in ONE captured CUDA Graph (`graph_mtp_post[src_from_h_in][n_kv][k_draft]`).
    /// When `k_draft == 0` (suffix bypass), skips all `blk.40` draft passes and skips host synchronize completely!
    fn run_mtp_post_and_draft(
        &mut self,
        kv_toks: &[u32],
        bonus: u32,
        kv_pos0: usize,
        pos_next: usize,
        final_res_slot: usize,
        src_from_h_in: bool,
        k_draft: usize,
        out: &mut [u32],
    ) -> Result<()> {
        let n_kv = kv_toks.len();
        ensure!(
            n_kv <= 4 && k_draft <= 3 && (!src_from_h_in || n_kv >= 1),
            "invalid post_and_draft n_kv={n_kv} k_draft={k_draft} src_from_h_in={src_from_h_in}"
        );
        self.ctx.bind()?;

        if n_kv == 0 && k_draft == 0 {
            return self.copy_res_slot_to_mtp_h(final_res_slot);
        }

        let mut toks_i32 = [0i32; 8];
        for (i, &t) in kv_toks.iter().enumerate() {
            toks_i32[i] = t as i32;
        }
        toks_i32[n_kv] = bonus as i32;
        let n_tok_write = n_kv + usize::from(k_draft > 0);
        self.scratch.d_mtp_tok.write_async(0, bytemuck::cast_slice(&toks_i32[..n_tok_write]), &self.stream)?;

        let mut frames = [0u32; 32];
        let frame_base = usize::from(n_kv > 0);
        if n_kv > 0 {
            frames[0] = kv_pos0 as u32;
            frames[2] = 1;
        }
        for d in 0..k_draft {
            let fi = frame_base + d;
            frames[fi * 4] = (pos_next + d) as u32;
            frames[fi * 4 + 2] = 1;
        }
        self.scratch.d_mtp_frame.write_async(0, bytemuck::cast_slice(&frames[..(frame_base + k_draft) * 4]), &self.stream)?;

        let src_i = usize::from(src_from_h_in);
        let launch_post = |this: &Self| -> Result<()> {
            if n_kv == 1 {
                if !src_from_h_in {
                    this.copy_res_slot_to_mtp_h(0)?;
                }
                this.launch_mtp_body_at(
                    this.scratch.d_mtp_tok.ptr(),
                    this.scratch.d_mtp_frame.ptr(),
                    this.scratch.d_mtp_argmax.ptr(),
                    true,
                )?;
            } else if n_kv >= 2 {
                this.launch_mtp_kv_batch(
                    n_kv,
                    this.scratch.d_mtp_tok.ptr(),
                    this.scratch.d_mtp_frame.ptr(),
                    src_from_h_in,
                )?;
            }
            this.copy_res_slot_to_mtp_h(final_res_slot)?;
            for d in 0..k_draft {
                if d > 0 {
                    this.copy_mtp_out_to_mtp_h()?;
                }
                let tok_p = if d == 0 {
                    this.scratch.d_mtp_tok.ptr() + (n_kv * 4) as u64
                } else {
                    this.scratch.d_mtp_argmax.ptr() + ((d - 1) * 4) as u64
                };
                let frame_p = this.scratch.d_mtp_frame.ptr() + ((frame_base + d) * 16) as u64;
                let out_p = this.scratch.d_mtp_argmax.ptr() + (d * 4) as u64;
                this.launch_mtp_body_at(tok_p, frame_p, out_p, false)?;
            }
            Ok(())
        };

        let prof_mtp = env_flag("LUNATIC_MTP_PROFILE") && self.tp_ep.as_ref().map_or(true, |e| e.rank == 0);
        let prof_pos = std::env::var("LUNATIC_STAGE_PROFILE_POS").ok().and_then(|v| v.parse::<usize>().ok()).unwrap_or(60);
        let prof_sub = prof_mtp && kv_pos0 >= prof_pos && kv_pos0 <= prof_pos + 2 && k_draft > 0;
        let use_graph = !env_flag("QWEN4_NO_GRAPH") && !prof_sub;
        let ev_m0 = if prof_mtp { let ev = Event::new_timed(&self.ctx)?; ev.record(&self.stream)?; Some(ev) } else { None };
        if prof_sub {
            let mut prof: Vec<(&'static str, Event, Event)> = Vec::with_capacity(64);
            let ev_tot0 = Event::new_timed(&self.ctx)?;
            ev_tot0.record(&self.stream)?;
            if n_kv == 1 {
                if !src_from_h_in {
                    self.copy_res_slot_to_mtp_h(0)?;
                }
                let e0 = Event::new_timed(&self.ctx)?; e0.record(&self.stream)?;
                self.launch_mtp_body_at(self.scratch.d_mtp_tok.ptr(), self.scratch.d_mtp_frame.ptr(), self.scratch.d_mtp_argmax.ptr(), true)?;
                let e1 = Event::new_timed(&self.ctx)?; e1.record(&self.stream)?;
                prof.push(("mtp_kv1", e0, e1));
            } else if n_kv >= 2 {
                let e0 = Event::new_timed(&self.ctx)?; e0.record(&self.stream)?;
                self.launch_mtp_kv_batch(n_kv, self.scratch.d_mtp_tok.ptr(), self.scratch.d_mtp_frame.ptr(), src_from_h_in)?;
                let e1 = Event::new_timed(&self.ctx)?; e1.record(&self.stream)?;
                prof.push(("mtp_kv_batch", e0, e1));
            }
            self.copy_res_slot_to_mtp_h(final_res_slot)?;
            for d in 0..k_draft {
                if d > 0 {
                    self.copy_mtp_out_to_mtp_h()?;
                }
                let tok_p = if d == 0 {
                    self.scratch.d_mtp_tok.ptr() + (n_kv * 4) as u64
                } else {
                    self.scratch.d_mtp_argmax.ptr() + ((d - 1) * 4) as u64
                };
                let frame_p = self.scratch.d_mtp_frame.ptr() + ((frame_base + d) * 16) as u64;
                let out_p = self.scratch.d_mtp_argmax.ptr() + (d * 4) as u64;
                self.launch_mtp_body_at_timed(tok_p, frame_p, out_p, false, if d == 0 { Some(&mut prof) } else { None })?;
            }
            let ev_tot1 = Event::new_timed(&self.ctx)?;
            ev_tot1.record(&self.stream)?;
            self.stream.synchronize()?;
            let tot_ms = ev_tot1.elapsed_ms(&ev_tot0)?;
            let mut sums: std::collections::BTreeMap<&'static str, (usize, f64)> = std::collections::BTreeMap::new();
            for (lbl, a, b) in &prof {
                let ms = b.elapsed_ms(a)? as f64;
                let ent = sums.entry(*lbl).or_insert((0, 0.0));
                ent.0 += 1;
                ent.1 += ms;
            }
            eprintln!("[MTP_PROFILE pos={kv_pos0} n_kv={n_kv} k={k_draft} src_h={src_i}] ungraphed_total={tot_ms:.3}ms (d=0 sub-stages):");
            for (lbl, (cnt, ms)) in &sums {
                eprintln!("  {lbl:14}: {ms:7.3}ms (n={cnt:2}, avg={:6.1}us)", ms * 1000.0 / (*cnt as f64));
            }
        } else if use_graph {
            if let Some(exec) = self.graph_mtp_post[src_i][n_kv][k_draft].as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.mtp_post_warmed[src_i][n_kv][k_draft] {
                launch_post(self)?;
                self.mtp_post_warmed[src_i][n_kv][k_draft] = true;
            } else if let Some(exec) = try_capture_graph(&self.stream, || launch_post(self))? {
                self.graph_mtp_post[src_i][n_kv][k_draft] = Some(exec);
            }
        } else {
            launch_post(self)?;
        }
        if let Some(ev0) = ev_m0 {
            if !prof_sub && kv_pos0 >= prof_pos + 3 && kv_pos0 <= prof_pos + 24 {
                let ev1 = Event::new_timed(&self.ctx)?;
                ev1.record(&self.stream)?;
                self.stream.synchronize()?;
                let ms = ev1.elapsed_ms(&ev0)?;
                eprintln!("[MTP_GRAPH pos={kv_pos0} n_kv={n_kv} k={k_draft} src_h={src_i}] {ms:.3}ms");
            }
        }

        // Overlap `HostPread` PLE fetch for `bonus` (`block[0]` of next round) while the GPU executes `blk.40` MTP!
        if self.tp_ep.as_ref().map_or(true, |e| e.rank == 0) {
            self.start_ple_prefetch(bonus, pos_next);
        }

        if k_draft > 0 {
            self.stream.synchronize()?;
            let mut ids_i32 = [0i32; 4];
            self.scratch.d_mtp_argmax.read(0, bytemuck::cast_slice_mut(&mut ids_i32[..k_draft]))?;
            for d in 0..k_draft {
                out[d] = ids_i32[d] as u32;
            }
        }
        Ok(())
    }

    // ======================= Host Input Staging =======================

    fn stage_trunk_inputs(&mut self, tokens: &[u32], pos0: usize, ring_commit: bool) -> Result<()> {
        self.stage_trunk_inputs_ex(tokens, pos0, ring_commit, false)
    }

    fn stage_trunk_inputs_ex(&mut self, tokens: &[u32], pos0: usize, ring_commit: bool, skip_ple: bool) -> Result<()> {
        let m = tokens.len();
        // Wait for any prior async pinned DMA from `h_*` to finish before mutating staging buffers!
        // (Cleared after `stream.synchronize()`, so single-token decode incurs zero extra sync.)
        if self.stage_dma_pending {
            self.ev_stage_dma.synchronize()?;
            self.stage_dma_pending = false;
        }
        {
            let dst = bytemuck::cast_slice_mut::<u8, i32>(&mut self.scratch.h_tokens.as_mut_slice()[..m * 4]);
            for (o, &t) in dst.iter_mut().zip(tokens) {
                *o = t as i32;
            }
            unsafe {
                self.scratch.d_tokens.write_from_ptr_async(0, self.scratch.h_tokens.as_ptr(), m * 4, &self.stream)?;
            }
        }
        {
            let frame = if self.mrope_delta == 0 {
                [pos0 as u32, self.live_slot as u32, self.n_state_slots as u32, u32::from(ring_commit), 0u32, 0u32, 0u32, 0u32]
            } else {
                let rpos = (pos0 as i32 - self.mrope_delta).max(0) as u32;
                [
                    pos0 as u32,
                    self.live_slot as u32,
                    self.n_state_slots as u32,
                    u32::from(ring_commit) | 0x8000_0000u32,
                    1u32,
                    rpos,
                    0u32,
                    0u32,
                ]
            };
            self.scratch.h_frame.as_mut_slice()[..32].copy_from_slice(bytemuck::cast_slice(&frame));
            unsafe {
                self.scratch.d_frame.write_from_ptr_async(0, self.scratch.h_frame.as_ptr(), 32, &self.stream)?;
            }
        }

        if !skip_ple {
        if let Some(ref ple) = self.ple {
            let base_len = pos0.min(self.hist().len());
            let prev_need = self.full_cfg.ple_ngram_size.saturating_sub(1) as usize;
            let full_heads = self.full_cfg.ple_n_heads as usize;
            self.scratch.tmp_ple_rows.resize(m * full_heads, 0);

            let hist_tail_vec: Vec<u32> = self.hist()[base_len.saturating_sub(prev_need)..base_len].to_vec();
            if m == 1 {
                self.full_cfg.ple_row_indices_into(tokens[0], &hist_tail_vec, &mut self.scratch.tmp_ple_rows[..full_heads]);
            } else {
                let hist_tail = &hist_tail_vec[..];
                let mut ring = [0u32; 16];
                let mut rlen = hist_tail.len().min(ring.len());
                ring[..rlen].copy_from_slice(&hist_tail[hist_tail.len() - rlen..]);
                for (mi, &tok) in tokens.iter().enumerate() {
                    self.full_cfg.ple_row_indices_into(
                        tok,
                        &ring[..rlen],
                        &mut self.scratch.tmp_ple_rows[mi * full_heads..(mi + 1) * full_heads],
                    );
                    if prev_need > 0 {
                        if rlen < prev_need.min(ring.len()) {
                            ring[rlen] = tok;
                            rlen += 1;
                        } else if rlen > 0 {
                            ring.copy_within(1..rlen, 0);
                            ring[rlen - 1] = tok;
                        }
                    }
                }
            }

            let all_rows = &self.scratch.tmp_ple_rows[..m * full_heads];
            match ple {
                CudaPleStore::VramSharded { head_start, local_heads, .. } => {
                    let n_loc = m * *local_heads;
                    let dst = bytemuck::cast_slice_mut::<u8, i32>(&mut self.scratch.h_ple_rows.as_mut_slice()[..n_loc * 4]);
                    for mi in 0..m {
                        let base = mi * full_heads + *head_start;
                        for h_i in 0..*local_heads {
                            dst[mi * *local_heads + h_i] = all_rows[base + h_i] as i32;
                        }
                    }
                    unsafe {
                        self.scratch.d_ple_rows.write_from_ptr_async(0, self.scratch.h_ple_rows.as_ptr(), n_loc * 4, &self.stream)?;
                    }
                }
                CudaPleStore::HostMmap { table } => {
                    let t_io = std::time::Instant::now();
                    let pe_dim = self.full_cfg.ple_emb_dim() as usize;
                    let n_bytes = m * pe_dim * 2;
                    let dst = bytemuck::cast_slice_mut::<u8, u16>(&mut self.scratch.h_ple_bf16.as_mut_slice()[..n_bytes]);
                    table.gather_into_bf16(all_rows, dst)?;
                    self.ple_io_secs += t_io.elapsed().as_secs_f64();
                    unsafe {
                        self.scratch.d_ple_emb_bf16.write_from_ptr_async(0, self.scratch.h_ple_bf16.as_ptr(), n_bytes, &self.stream)?;
                    }
                }
                CudaPleStore::HostPread { table } => {
                    let t_io = std::time::Instant::now();
                    let pe_dim = self.full_cfg.ple_emb_dim() as usize;
                    let n_bytes = m * pe_dim * 2;
                    let dst = bytemuck::cast_slice_mut::<u8, u16>(&mut self.scratch.h_ple_bf16.as_mut_slice()[..n_bytes]);
                    table.lock().unwrap().gather_into_bf16(all_rows, dst)?;
                    self.ple_io_secs += t_io.elapsed().as_secs_f64();
                    unsafe {
                        self.scratch.d_ple_emb_bf16.write_from_ptr_async(0, self.scratch.h_ple_bf16.as_ptr(), n_bytes, &self.stream)?;
                    }
                }
            }
        }
        }
        self.ev_stage_dma.record(&self.stream)?;
        self.stage_dma_pending = true;
        Ok(())
    }

    fn start_ple_prefetch(&self, tok: u32, pos: usize) {
        if let Some(CudaPleStore::HostPread { table }) = &self.ple {
            let base_len = pos.min(self.tok_hist.len());
            let rows = self.full_cfg.ple_row_indices(tok, &self.tok_hist[base_len.saturating_sub(2)..base_len]);
            table.lock().unwrap().start_prefetch(&rows);
        }
    }

    // ======================= Public Execution Methods =======================

    /// Single-token trunk step at `pos`, returning greedy argmax token ID.
    pub fn step_m1(&mut self, tok: u32, pos: usize) -> Result<u32> {
        ensure!(pos < self.ctx_cap, "pos {pos} exceeds ctx {}", self.ctx_cap);
        self.ctx.bind()?;
        self.stage_trunk_inputs(&[tok], pos, false)?;

        let use_graph = !env_flag("QWEN4_NO_GRAPH") && self.moe_stream.is_none();
        let prof_pos: usize = std::env::var("LUNATIC_STAGE_PROFILE_POS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(60);
        let prof_now = env_flag("LUNATIC_STAGE_PROFILE")
            && pos == prof_pos
            && self.tp_ep.as_ref().map_or(true, |ep| ep.rank == 0);
        if prof_now {
            self.launch_trunk_body_profiled(1, 1, false, false, "step_m1")?;
        } else if use_graph {
            if let Some(exec) = self.graph_m1.as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.m1_warmed {
                self.launch_trunk_body(1, 1)?;
                self.m1_warmed = true;
            } else {
                self.graph_m1 = try_capture_graph(&self.stream, || self.launch_trunk_body(1, 1))?;
            }
        } else {
            self.launch_trunk_body(1, 1)?;
        }

        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        let out_tok = if self.pp.is_last() {
            let mut id_bytes = [0u8; 4];
            self.scratch.d_argmax.read(0, &mut id_bytes)?;
            i32::from_le_bytes(id_bytes) as u32
        } else {
            0
        };
        if self.tok_hist.len() <= pos {
            self.tok_hist.resize(pos + 1, 0);
        }
        self.tok_hist[pos] = tok;
        self.record_kv_written(pos, &[tok], false);
        Ok(out_tok)
    }

    pub fn can_gpu_sample(cfg: &CudaSampleCfg) -> bool {
        // The GPU sampler's candidate set is the union of the top-4 of 64 contiguous vocab
        // chunks (`tp2_sample_topk_stage1`), which provably contains the exact global top-k
        // only for `1 <= top_k <= 4` (with `top_k == 0` the nucleus is truncated to an
        // arbitrary 64/128-candidate subset). Everything else falls back to host sampling.
        std::env::var("LUNATIC_GPU_TP_SAMPLE").ok().as_deref() != Some("0")
            && cfg.temp > 0.0
            && !cfg.has_presence_penalty()
            && cfg.temp <= 1.5
            && (1..=4).contains(&cfg.top_k)
    }

    pub fn can_stochastic_mtp(cfg: &CudaSampleCfg) -> bool {
        Self::can_gpu_sample(cfg)
            && std::env::var("LUNATIC_STOCHASTIC_MTP").ok().as_deref() != Some("0")
    }

    fn write_sample_cfg(&self, cfg: &CudaSampleCfg, rng_seed: u64) -> Result<()> {
        let mut buf = [0u8; 32];
        buf[0..4].copy_from_slice(&(1.0f32 / cfg.temp.max(1e-6)).to_le_bytes());
        buf[4..8].copy_from_slice(&cfg.top_p.to_le_bytes());
        buf[8..12].copy_from_slice(&cfg.min_p.to_le_bytes());
        buf[12..16].copy_from_slice(&(cfg.top_k as i32).to_le_bytes());
        buf[16..24].copy_from_slice(&rng_seed.to_le_bytes());
        self.scratch.d_sample_cfg.write_async(0, &buf, &self.stream)
    }

    fn write_sample_verify_cfg(&self, cfg: &CudaSampleCfg, rng_seed: u64, drafts: &[u32]) -> Result<()> {
        let mut buf = [0u8; 40];
        buf[0..4].copy_from_slice(&(1.0f32 / cfg.temp.max(1e-6)).to_le_bytes());
        buf[4..8].copy_from_slice(&cfg.top_p.to_le_bytes());
        buf[8..12].copy_from_slice(&cfg.min_p.to_le_bytes());
        buf[12..16].copy_from_slice(&(cfg.top_k as i32).to_le_bytes());
        buf[16..24].copy_from_slice(&rng_seed.to_le_bytes());
        for (i, &d) in drafts.iter().enumerate().take(4) {
            buf[24 + i * 4..28 + i * 4].copy_from_slice(&(d as i32).to_le_bytes());
        }
        self.scratch.d_sample_cfg.write_async(0, &buf, &self.stream)
    }

    /// Chunked prefill with optional batched E4 MTP KV prefill, ending with on-GPU sampling (E6).
    pub fn prefill_sampled_with_mtp(&mut self, prompt: &[u32], with_mtp: bool, cfg: &CudaSampleCfg, rng_seed: u64) -> Result<u32> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut pos = self.tok_hist.len();
        ensure!(pos + prompt.len() <= self.ctx_cap, "prompt len {} at pos {pos} exceeds ctx {}", prompt.len(), self.ctx_cap);
        self.ctx.bind()?;
        if with_mtp && self.has_mtp && pos == 0 {
            self.scratch.d_mtp_h_in.zero_async(&self.stream)?;
        }
        self.write_sample_cfg(cfg, rng_seed)?;

        let anchor_targets = self.plan_mid_prefill_anchors(pos, prompt.len());
        let _ple_bulk = self.launch_async_ple_prefill(prompt, pos, &anchor_targets)?;
        let skip_ple = _ple_bulk.is_some();
        let mut next_anchor_idx = 0usize;
        let mut off = 0usize;
        let mut last_tok = 0u32;
        while off < prompt.len() {
            cancel::check_single_rank(self.tp_ep.is_some() || self.pp.pp_stages > 1)?;
            let take = next_prefill_chunk_take(
                pos,
                prompt.len() - off,
                self.chunk,
                &anchor_targets,
                next_anchor_idx,
            );
            let slice = &prompt[off..off + take];
            let is_last = off + take == prompt.len();
            self.stage_trunk_inputs_ex(slice, pos, false, skip_ple)?;
            self.launch_trunk_body_sampled_ex(take, is_last, self.pp.pp_stages > 1, skip_ple)?;
            if with_mtp && self.has_mtp {
                let tp_mtp = self.weights.mtp.as_ref().is_some_and(|m| m.tp_sharded) && self.tp_ep.is_some();
                let skip_r1 = !tp_mtp
                    && self.tp_ep.as_ref().is_some_and(|e| e.rank > 0)
                    && std::env::var("LUNATIC_RANK1_SKIP_MTP").ok().as_deref() != Some("0");
                if !skip_r1 {
                    let batch_mtp = std::env::var("LUNATIC_BATCH_MTP_PREFILL").ok().as_deref() != Some("0");
                    if batch_mtp && take > 1 {
                        self.run_mtp_kv_prefill(slice, pos)?;
                    } else {
                        for (mi, &tok) in slice.iter().enumerate() {
                            if mi > 0 {
                                self.copy_res_slot_to_mtp_h(mi - 1)?;
                            }
                            self.run_mtp_step(tok, pos + mi, true)?;
                        }
                    }
                    self.copy_res_slot_to_mtp_h(take - 1)?;
                }
                self.record_kv_written(pos, slice, true);
            } else {
                self.record_kv_written(pos, slice, false);
            }
            self.tok_hist.extend_from_slice(slice);
            self.suffix.push_tokens(slice);
            pos += take;
            off += take;
            while let Some(&(tp, kind)) = anchor_targets.get(next_anchor_idx) {
                if pos >= tp {
                    if !is_last && pos == tp {
                        if with_mtp && self.has_mtp {
                            self.mtp_kv_len = pos;
                        }
                        let _ = self.save_prefix_ckpt_kind(with_mtp && self.has_mtp, kind, false);
                    }
                    next_anchor_idx += 1;
                } else {
                    break;
                }
            }
            if is_last {
                self.stream.synchronize()?;
                if skip_ple {
                    self.ple_stream.synchronize()?;
                }
                self.stage_dma_pending = false;
                self.mtp_dma_pending = false;
                if self.pp.is_last() {
                    let mut id_bytes = [0u8; 4];
                    self.scratch.d_argmax.read(0, &mut id_bytes)?;
                    last_tok = i32::from_le_bytes(id_bytes) as u32;
                }
            }
        }
        if with_mtp && self.has_mtp {
            self.mtp_kv_len = pos;
        }
        Ok(last_tok)
    }

    /// R2-6 + R4-3B: Unbiased sequential Bernoulli acceptance EMA choosing `k_draft in {1, 2}` (or `{1, 2, 3}` when `allow_k3`).
    #[inline]
    fn update_adaptive_k(ema: &mut f32, cur_k: usize, n_acc: usize, allow_k3: bool) -> usize {
        let d0 = if n_acc >= 1 { 1.0f32 } else { 0.0f32 };
        *ema = 0.875 * *ema + 0.125 * d0;
        if cur_k >= 2 && n_acc >= 1 {
            let d1 = if n_acc >= 2 { 1.0f32 } else { 0.0f32 };
            *ema = 0.875 * *ema + 0.125 * d1;
        }
        if cur_k >= 3 && n_acc >= 2 {
            let d2 = if n_acc >= 3 { 1.0f32 } else { 0.0f32 };
            *ema = 0.875 * *ema + 0.125 * d2;
        }
        if allow_k3 {
            match cur_k {
                1 => if *ema >= 0.84 { 2 } else { 1 },
                2 => if *ema >= 0.88 { 3 } else if *ema <= 0.74 { 1 } else { 2 },
                _ => if *ema <= 0.80 { 2 } else { 3 },
            }
        } else if cur_k <= 1 {
            if *ema >= 0.84 { 2 } else { 1 }
        } else if *ema <= 0.74 {
            1
        } else {
            2
        }
    }

    /// Batched `M`-token lossless stochastic rejection verify (`m == self.batch_m`, `2`, or `4` when `can_m4`) (E6 + R2-6 + R4-3B).
    /// Returns `(n_acc, out_toks[0..=n_acc])`. Caller MUST call `commit_state(n_acc + 1)` afterward!
    pub fn step_batch_sampled(&mut self, tokens: &[u32], pos0: usize, cfg: &CudaSampleCfg, rng_seed: u64) -> Result<(usize, Vec<u32>)> {
        let m = tokens.len();
        ensure!(
            (m == self.batch_m
                || (m == 2 && self.batch_m >= 2)
                || (m == 3 && self.batch_m >= 3)
                || (m == 4 && self.can_m4))
                && m <= 4,
            "step_batch_sampled expected m={}, 2, 3, or 4 (<=4), got {}",
            self.batch_m,
            m
        );
        ensure!(pos0 + m <= self.ctx_cap, "pos0+m {} exceeds ctx {}", pos0 + m, self.ctx_cap);
        self.ctx.bind()?;
        self.stage_trunk_inputs(tokens, pos0, true)?;
        self.write_sample_verify_cfg(cfg, rng_seed, &tokens[1..m])?;

        let use_graph = !env_flag("QWEN4_NO_GRAPH") && self.moe_stream.is_none();
        if use_graph {
            if m == self.batch_m {
                if let Some(exec) = self.graph_batch_sample.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.batch_sample_warmed {
                    self.launch_trunk_body_sample_verify(m)?;
                    self.batch_sample_warmed = true;
                } else {
                    self.graph_batch_sample = try_capture_graph(&self.stream, || self.launch_trunk_body_sample_verify(m))?;
                }
            } else if m == 4 {
                if let Some(exec) = self.graph_batch_sample_m4.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.batch_sample_m4_warmed {
                    self.launch_trunk_body_sample_verify(m)?;
                    self.batch_sample_m4_warmed = true;
                } else {
                    self.graph_batch_sample_m4 = try_capture_graph(&self.stream, || self.launch_trunk_body_sample_verify(m))?;
                }
            } else if m == 3 {
                if let Some(exec) = self.graph_batch_sample_m3.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.batch_sample_m3_warmed {
                    self.launch_trunk_body_sample_verify(m)?;
                    self.batch_sample_m3_warmed = true;
                } else {
                    self.graph_batch_sample_m3 = try_capture_graph(&self.stream, || self.launch_trunk_body_sample_verify(m))?;
                }
            } else if let Some(exec) = self.graph_batch_sample_m2.as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.batch_sample_m2_warmed {
                self.launch_trunk_body_sample_verify(m)?;
                self.batch_sample_m2_warmed = true;
            } else {
                self.graph_batch_sample_m2 = try_capture_graph(&self.stream, || self.launch_trunk_body_sample_verify(m))?;
            }
        } else {
            self.launch_trunk_body_sample_verify(m)?;
        }

        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        if !self.pp.is_last() {
            return Ok((0, vec![0]));
        }
        let mut out_i32 = vec![0i32; m + 1];
        self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        let n_acc = (out_i32[m] as usize).min(m - 1);
        let toks: Vec<u32> = out_i32[..=n_acc].iter().map(|&x| x as u32).collect();
        Ok((n_acc, toks))
    }

    /// Lossless stochastic MTP speculative decoding (`temp > 0`, exact target distribution `P(x)`, TP=1 & TP=2) (E6).
    pub fn generate_stream_mtp_sampled_synced(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        n_draft: usize,
        cfg: &CudaSampleCfg,
        rng: u64,
        draft_sync: Option<(&TpDraftSync, bool)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let k_max = n_draft.min(self.batch_m.saturating_sub(1));
        if draft_sync.is_none()
            && self.has_mtp
            && k_max > 0
            && self.mtp_is_synced()
            && can_gpu_row_sample(self.tp_ep.is_none(), self.pp.pp_stages, cfg)
            && std::env::var("LUNATIC_STOCHASTIC_MTP").ok().as_deref() != Some("0")
        {
            return self.generate_stream_mtp_ex(prompt, max_new, n_draft, None, Some((cfg, rng)), sink);
        }
        if !self.has_mtp || k_max == 0 || !Self::can_stochastic_mtp(cfg) || !self.mtp_is_synced() {
            return self.generate_stream(prompt, max_new, Some((cfg, rng)), sink);
        }

        // Sampling RNG index partition: `tp2_sample_verify_reduce` consumes `fmix(rng + k*G)` for
        // `k = 1..=2*rows` (`u1(r)` at `2r+1`, `u2(r)` at `2r+2`, `rows <= 4`) while every M=1
        // sampler consumes `fmix(rng + G)`. A verify round therefore owns a disjoint `8*G` window
        // and each prefill/tail M=1 draw owns a single `G` stride, so no draw is consumed twice.
        const SEED_STRIDE: u64 = 0x9E37_79B9_7F4A_7C15;
        let mut seed_base = rng;
        let mut take_seed = |width: u64| -> u64 {
            let s = seed_base;
            seed_base = seed_base.wrapping_add(width.wrapping_mul(SEED_STRIDE));
            s
        };

        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let s0 = take_seed(1);
        let mut next_tok = self.prefill_sampled_with_mtp(prompt, true, cfg, s0)?;
        let prompt_end_len = self.tok_hist.len();
        let _ = self.save_prefix_ckpt_kind(true, prefix_cache::AnchorKind::PromptEnd, true);
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        let m_max = self.batch_m;
        let mut stopped = false;
        let mut round_seq = 0u64;

        let tp_mtp = self.weights.mtp.as_ref().is_some_and(|m| m.tp_sharded) && self.tp_ep.is_some();
        let skip_r1 = !tp_mtp
            && draft_sync.is_some_and(|(_, is_r0)| !is_r0)
            && std::env::var("LUNATIC_RANK1_SKIP_MTP").ok().as_deref() != Some("0");
        let use_post_graph = std::env::var("LUNATIC_MTP_POST_GRAPH").ok().as_deref() != Some("0")
            && k_max <= 2;
        let adaptive_k = k_max == 2
            && std::env::var("LUNATIC_ADAPTIVE_DRAFT").ok().as_deref() != Some("0");
        let suffix_bypass_n: usize = match std::env::var("LUNATIC_SUFFIX_BYPASS").ok().as_deref() {
            Some("0") => 0,
            Some("4") => 4,
            Some("5") => 5,
            Some("7") => 7,
            _ => 6,
        };
        let suffix_k3 = self.can_m4
            && suffix_bypass_n >= 4
            && std::env::var("LUNATIC_SUFFIX_K3").ok().as_deref() != Some("0");
        let adaptive_k3 = self.can_m4
            && adaptive_k
            && std::env::var("LUNATIC_ADAPTIVE_K3").ok().as_deref() == Some("1");
        let mut ema_acc = 0.55f32;
        let mut cur_k = if adaptive_k { 1usize } else { k_max };
        let mut pending_drafts = [0u32; 4];
        let mut pending_k = cur_k;
        let mut have_pending = false;
        let mut mtp_kv_has_block0 = true;
        let mut last_was_suffix = false;
        let mut suffix_cooldown = 0usize;
        let mut last_kept = 0usize;

        while emitted < max_new && pos + m_max <= self.ctx_cap {
            let td = std::time::Instant::now();
            let mut block = [0u32; 16];
            block[0] = next_tok;
            let use_k = if have_pending {
                block[1..1 + pending_k].copy_from_slice(&pending_drafts[..pending_k]);
                have_pending = false;
                pending_k
            } else {
                if !skip_r1 {
                    self.run_mtp_draft_chain(next_tok, pos, cur_k, &mut block[1..1 + cur_k])?;
                }
                cur_k
            };
            let mut verify_m = 1 + use_k;
            let mut n_verify_drafts = use_k;
            if let Some((sync, is_rank0)) = draft_sync {
                round_seq += 1;
                if is_rank0 {
                    sync.publish_batch(round_seq, verify_m, n_verify_drafts, &block[..verify_m]);
                } else {
                    let (vm, nd) = sync
                        .wait_batch(round_seq, &mut block)
                        .ok_or_else(|| anyhow!("TP rank 0 aborted MTP draft sync"))?;
                    verify_m = vm;
                    n_verify_drafts = nd;
                }
            }
            stats.draft_secs += td.elapsed().as_secs_f64();
            stats.drafted += n_verify_drafts;

            let tv = std::time::Instant::now();
            let sr = take_seed(8);
            let (n_acc, out_toks) = self.step_batch_sampled(&block[..verify_m], pos, cfg, sr)?;
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            stats.accepted += n_acc;
            let n_kept = n_acc + 1;
            last_kept = n_kept;

            self.commit_state(n_kept)?;
            for j in 0..n_kept {
                let p = pos + j;
                if self.tok_hist.len() <= p {
                    self.tok_hist.resize(p + 1, 0);
                }
                self.tok_hist[p] = block[j];
            }
            self.suffix.push_tokens(&block[..n_kept]);
            self.record_kv_written(pos, &block[..n_kept], false);
            self.record_kv_written(pos, &block[..n_kept], true);
            let pos_prev = pos;
            pos += n_kept;
            self.mtp_kv_len = pos;

            // Emit accepted + bonus tokens immediately to HTTP SSE BEFORE running post-verify `blk.40`!
            for &dt in &out_toks[..n_acc] {
                if emitted >= max_new || !sink(dt) {
                    stopped = true;
                    break;
                }
                emitted += 1;
            }
            let bonus = out_toks[n_acc];
            if !stopped && emitted < max_new {
                if !sink(bonus) {
                    stopped = true;
                } else {
                    emitted += 1;
                    next_tok = bonus;
                }
            }

            if last_was_suffix && n_acc == 0 {
                suffix_cooldown = 2;
            } else {
                suffix_cooldown = suffix_cooldown.saturating_sub(1);
            }
            if adaptive_k && !(last_was_suffix && n_acc == 0) {
                cur_k = Self::update_adaptive_k(&mut ema_acc, n_verify_drafts.min(if adaptive_k3 { 3 } else { 2 }), n_acc, adaptive_k3);
            }

            let will_continue = !stopped && emitted < max_new && pos + m_max <= self.ctx_cap;
            let can_post = will_continue && use_post_graph && n_kept <= 4;
            let choose_next = |suffix: &Q4SuffixTable, drafts: &mut [u32; 4]| -> (bool, usize) {
                let can_try_k3 = suffix_k3 && pos + 4 <= self.ctx_cap && max_new.saturating_sub(emitted) >= 3;
                let on_streak = last_was_suffix && n_acc >= 2;
                if suffix_bypass_n >= 4 && suffix_cooldown == 0 {
                    let mlen3 = if can_try_k3 {
                        suffix.try_draft_exact(bonus, suffix_bypass_n, &mut drafts[..3])
                    } else {
                        0
                    };
                    if mlen3 >= 7 || (mlen3 >= suffix_bypass_n && on_streak) {
                        (true, 3usize)
                    } else if mlen3 >= suffix_bypass_n {
                        (true, cur_k.min(2))
                    } else if suffix.try_draft_exact(bonus, suffix_bypass_n, &mut drafts[..cur_k.min(2)]) >= suffix_bypass_n {
                        (true, cur_k.min(2))
                    } else {
                        let ek = if cur_k == 3 && (pos + 4 > self.ctx_cap || max_new.saturating_sub(emitted) < 3) { 2 } else { cur_k };
                        (false, ek)
                    }
                } else {
                    let ek = if cur_k == 3 && (pos + 4 > self.ctx_cap || max_new.saturating_sub(emitted) < 3) { 2 } else { cur_k };
                    (false, ek)
                }
            };
            let (post_mode, next_k, suffix_hit) = if tp_mtp {
                if let Some((sync, is_rank0)) = draft_sync {
                    if is_rank0 {
                        if can_post {
                            let (sh, nk) = choose_next(&self.suffix, &mut pending_drafts);
                            sync.publish_post(round_seq, 1, nk, sh);
                            (1usize, nk, sh)
                        } else {
                            sync.publish_post(round_seq, 0, 0, false);
                            (0usize, 0usize, false)
                        }
                    } else {
                        sync.wait_post(round_seq)
                            .ok_or_else(|| anyhow!("TP rank 0 aborted MTP draft sync"))?
                    }
                } else if can_post {
                    let (sh, nk) = choose_next(&self.suffix, &mut pending_drafts);
                    (1, nk, sh)
                } else {
                    (0, 0, false)
                }
            } else if can_post {
                if !skip_r1 {
                    let (sh, nk) = choose_next(&self.suffix, &mut pending_drafts);
                    (1, nk, sh)
                } else {
                    (1, cur_k, false)
                }
            } else {
                (0, 0, false)
            };
            if post_mode == 1 {
                if !skip_r1 {
                    let tdp = std::time::Instant::now();
                    let src_from_h_in = !mtp_kv_has_block0;
                    let kv_slice = if src_from_h_in { &block[0..n_kept] } else { &block[1..n_kept] };
                    let kv_pos0 = if src_from_h_in { pos_prev } else { pos_prev + 1 };
                    let k_run = if suffix_hit { 0 } else { next_k };
                    self.run_mtp_post_and_draft(
                        kv_slice,
                        bonus,
                        kv_pos0,
                        pos,
                        n_kept - 1,
                        src_from_h_in,
                        k_run,
                        &mut pending_drafts[..next_k],
                    )?;
                    pending_k = next_k;
                    mtp_kv_has_block0 = !suffix_hit;
                    last_was_suffix = suffix_hit;
                    stats.draft_secs += tdp.elapsed().as_secs_f64();
                }
                have_pending = true;
            } else {
                if !skip_r1 {
                    let start_j = if mtp_kv_has_block0 { 1 } else { 0 };
                    for j in start_j..n_kept {
                        if j > 0 {
                            self.copy_res_slot_to_mtp_h(j - 1)?;
                        }
                        self.run_mtp_step(block[j], pos_prev + j, true)?;
                    }
                    self.copy_res_slot_to_mtp_h(n_kept - 1)?;
                    mtp_kv_has_block0 = true;
                    last_was_suffix = false;
                }
                if stopped || emitted >= max_new || (tp_mtp && !will_continue) {
                    break;
                }
            }
        }

        // M=1 tail: the spec loop only refreshes MTP KV for the tokens of a verified block, so
        // keep the MTP KV and aux shadow in step here too — otherwise `mtp_kv_len` ends short of
        // `tok_hist.len()` and the GenEnd anchor below drops `has_aux`.
        let aux_tail = self.has_mtp && !skip_r1;
        if aux_tail && last_kept > 0 {
            // `run_mtp_step` pairs slot `pos` with `h[pos-1]` from `d_mtp_h_in`; a post-verify
            // draft chain of >= 2 tokens leaves the MTP's own hidden there, so re-stage the
            // trunk residual row of the last kept token.
            self.stage_mtp_prev_h(last_kept - 1)?;
        }
        while !stopped && emitted < max_new && pos < self.ctx_cap {
            let tv = std::time::Instant::now();
            let si = take_seed(1);
            let pred = self.step_m1_sampled(next_tok, pos, cfg, si)?;
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            if aux_tail {
                self.sync_mtp_tail_token(next_tok, pos)?;
            }
            pos += 1;
            if !sink(pred) {
                break;
            }
            emitted += 1;
            next_tok = pred;
        }
        if self.tok_hist.len() > prompt_end_len {
            let _ = self.save_prefix_ckpt_kind(true, prefix_cache::AnchorKind::GenEnd, true);
        }
        Ok(stats)
    }

    /// Single-token trunk step with in-graph GPU `TP=1`/`TP=2` top-k/top-p/min-p sampling (E5).
    pub fn step_m1_sampled(&mut self, tok: u32, pos: usize, cfg: &CudaSampleCfg, rng_seed: u64) -> Result<u32> {
        self.advance_sampled(tok, pos, Some((cfg, rng_seed)))?;
        let out_tok = if self.pp.is_last() {
            let mut id_bytes = [0u8; 4];
            self.scratch.d_argmax.read(0, &mut id_bytes)?;
            i32::from_le_bytes(id_bytes) as u32
        } else {
            0
        };
        Ok(out_tok)
    }

    fn launch_sample_step(&self, on_device: bool) -> Result<()> {
        self.launch_trunk_body_sampled(1, on_device)?;
        if !on_device && self.pp.is_last() {
            self.launch_output_logits(self.scratch.d_res_hc.ptr())?;
        }
        Ok(())
    }

    fn advance_sampled(&mut self, tok: u32, pos: usize, device_sample: Option<(&CudaSampleCfg, u64)>) -> Result<()> {
        ensure!(pos < self.ctx_cap, "pos {pos} exceeds ctx {}", self.ctx_cap);
        self.ctx.bind()?;
        self.stage_trunk_inputs(&[tok], pos, false)?;
        if let Some((cfg, seed)) = device_sample {
            self.write_sample_cfg(cfg, seed)?;
        }
        let slot = usize::from(device_sample.is_some());

        let use_graph = !env_flag("QWEN4_NO_GRAPH") && self.moe_stream.is_none();
        if use_graph {
            if let Some(exec) = self.graph_m1_sample[slot].as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.m1_sample_warmed[slot] {
                self.launch_sample_step(device_sample.is_some())?;
                self.m1_sample_warmed[slot] = true;
            } else {
                self.graph_m1_sample[slot] = try_capture_graph(&self.stream, || self.launch_sample_step(device_sample.is_some()))?;
            }
        } else {
            self.launch_sample_step(device_sample.is_some())?;
        }

        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        if self.tok_hist.len() <= pos {
            self.tok_hist.resize(pos + 1, 0);
        }
        self.tok_hist[pos] = tok;
        self.record_kv_written(pos, &[tok], false);
        Ok(())
    }

    /// Chunked prefill ending with on-GPU `TP=1`/`TP=2` sampling (E5, zero logit DtoH!).
    pub fn prefill_sampled(&mut self, prompt: &[u32], cfg: &CudaSampleCfg, rng_seed: u64) -> Result<u32> {
        self.prefill_sampled_with_mtp(prompt, false, cfg, rng_seed)
    }

    /// Streaming decode using in-graph GPU `TP=1`/`TP=2` sampling (E5).
    pub fn generate_stream_sampled_gpu(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        cfg: &CudaSampleCfg,
        mut rng: u64,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut stats = CudaSpecStats::default();
        let next_seed = |r: &mut u64| -> u64 {
            *r = r.wrapping_add(0x9E37_79B9_7F4A_7C15);
            *r
        };

        let t0 = std::time::Instant::now();
        let s0 = next_seed(&mut rng);
        let with_mtp = self.has_mtp && self.mtp_is_synced();
        let mut next_tok = if with_mtp {
            self.prefill_sampled_with_mtp(prompt, true, cfg, s0)?
        } else {
            self.prefill_sampled(prompt, cfg, s0)?
        };
        let prompt_end_len = self.tok_hist.len();
        let _ = self.save_prefix_ckpt_kind(with_mtp, prefix_cache::AnchorKind::PromptEnd, true);
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.tok_hist.len();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            let si = next_seed(&mut rng);
            next_tok = self.step_m1_sampled(next_tok, pos, cfg, si)?;
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
        }
        if self.tok_hist.len() > prompt_end_len {
            let _ = self.save_prefix_ckpt_kind(false, prefix_cache::AnchorKind::GenEnd, true);
        }
        Ok(stats)
    }

    /// Read back this rank's local logits (`[0..local_vocab]`) from the last executed head step.
    pub fn read_local_logits(&self) -> Result<Vec<f32>> {
        self.ctx.bind()?;
        let Some(ref head) = self.weights.head else {
            return Ok(Vec::new());
        };
        if head.w_output.is_q6kp() || head.w_output.is_q8p() {
            head.w_output.launch_prequant(
                &self.kernels,
                &self.stream,
                self.scratch.d_cur_bf16.ptr(),
                self.scratch.d_cur_q8.ptr(),
                self.scratch.d_cur_ds.ptr(),
                self.scratch.d_logits.ptr(),
                1,
                1,
                0.0,
                0,
            )?;
            self.stream.synchronize()?;
        }
        let mut out = vec![0.0f32; self.weights.local_vocab];
        self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut out))?;
        Ok(out)
    }

    /// Single-token step returning `(global_argmax, local_logits[0..local_vocab])`.
    pub fn step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)> {
        let arg = self.step_m1(tok, pos)?;
        let logits = self.read_local_logits()?;
        Ok((arg, logits))
    }

    /// Batched `M`-token trunk verify (`tokens.len() == self.batch_m`, `2`, or `self.ext_m`) using circular ring snapshots.
    /// Caller MUST call `commit_state(n_kept)` afterward!
    pub fn step_batch(&mut self, tokens: &[u32], pos0: usize) -> Result<Vec<u32>> {
        let m = tokens.len();
        ensure!(
            m == self.batch_m
                || m == self.ext_m
                || (m == 2 && self.batch_m >= 2)
                || (m == 3 && self.batch_m >= 3)
                || (m == 4 && self.can_m4),
            "step_batch expected {}, 2, 3, 4, or {} tokens, got {}",
            self.batch_m,
            self.ext_m,
            m
        );
        ensure!(pos0 + m <= self.ctx_cap, "pos0+m {} exceeds ctx {}", pos0 + m, self.ctx_cap);
        self.ctx.bind()?;
        self.stage_trunk_inputs(tokens, pos0, true)?;

        let use_graph = !env_flag("QWEN4_NO_GRAPH") && self.moe_stream.is_none();
        let prof_pos: usize = std::env::var("LUNATIC_STAGE_PROFILE_POS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(60);
        let prof_now = env_flag("LUNATIC_STAGE_PROFILE")
            && pos0 >= prof_pos
            && pos0 < prof_pos + m
            && self.tp_ep.as_ref().map_or(true, |ep| ep.rank == 0);
        if prof_now {
            self.launch_trunk_body_profiled(m, m, false, false, "step_batch")?;
        } else if use_graph {
            if m == self.batch_m {
                if let Some(exec) = self.graph_batch.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.batch_warmed {
                    self.launch_trunk_body(m, m)?;
                    self.batch_warmed = true;
                } else {
                    self.graph_batch = try_capture_graph(&self.stream, || self.launch_trunk_body(m, m))?;
                }
            } else if m == 2 {
                if let Some(exec) = self.graph_batch_m2.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.batch_m2_warmed {
                    self.launch_trunk_body(m, m)?;
                    self.batch_m2_warmed = true;
                } else {
                    self.graph_batch_m2 = try_capture_graph(&self.stream, || self.launch_trunk_body(m, m))?;
                }
            } else if m == 3 {
                if let Some(exec) = self.graph_batch_m3.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.batch_m3_warmed {
                    self.launch_trunk_body(m, m)?;
                    self.batch_m3_warmed = true;
                } else {
                    self.graph_batch_m3 = try_capture_graph(&self.stream, || self.launch_trunk_body(m, m))?;
                }
            } else if m == 4 {
                if let Some(exec) = self.graph_batch_m4.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.batch_m4_warmed {
                    self.launch_trunk_body(m, m)?;
                    self.batch_m4_warmed = true;
                } else {
                    self.graph_batch_m4 = try_capture_graph(&self.stream, || self.launch_trunk_body(m, m))?;
                }
            } else if let Some(exec) = self.graph_batch_ext.as_ref() {
                exec.launch(&self.stream)?;
            } else if !self.batch_ext_warmed {
                self.launch_trunk_body(m, m)?;
                self.batch_ext_warmed = true;
            } else {
                self.graph_batch_ext = try_capture_graph(&self.stream, || self.launch_trunk_body(m, m))?;
            }
        } else {
            self.launch_trunk_body(m, m)?;
        }

        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        if !self.pp.is_last() {
            return Ok(vec![0u32; m]);
        }
        let mut ids_i32 = vec![0i32; m];
        self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut ids_i32))?;
        Ok(ids_i32.into_iter().map(|x| x as u32).collect())
    }

    pub fn commit_state(&mut self, n_kept: usize) -> Result<()> {
        let max_commit = self.ext_m.max(if self.can_m4 { 4 } else { 1 });
        ensure!(n_kept > 0 && n_kept <= max_commit, "invalid commit n_kept={n_kept}");
        self.live_slot = (self.live_slot + n_kept) % self.n_state_slots;
        Ok(())
    }

    fn copy_res_slot_to_mtp_h(&self, slot: usize) -> Result<()> {
        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        copy_dtod_async(
            self.scratch.d_mtp_h_in.ptr(),
            self.scratch.d_res_hc.ptr() + (slot * hc_bytes) as u64,
            hc_bytes,
            &self.stream,
        )
    }

    fn copy_mtp_out_to_mtp_h(&self) -> Result<()> {
        let hc_bytes = self.full_cfg.hc_dim() as usize * 4;
        copy_dtod_async(self.scratch.d_mtp_h_in.ptr(), self.scratch.d_mtp_hc_out.ptr(), hc_bytes, &self.stream)
    }

    /// Stage the trunk hidden state of residual row `res_slot` as the MTP `h_prev` (`d_mtp_h_in`).
    pub fn stage_mtp_prev_h(&mut self, res_slot: usize) -> Result<()> {
        if self.has_mtp {
            self.copy_res_slot_to_mtp_h(res_slot)?;
        }
        Ok(())
    }

    /// Keep the MTP KV and aux shadow in step with one trunk-only `M=1` tail token at `pos`.
    /// MTP KV slot `pos` pairs `(tok, h[pos-1])` read from `d_mtp_h_in`, then the trunk's residual
    /// row 0 (`h[pos]`) becomes the next `h_prev`. `mtp_kv_len` mirrors the aux shadow rather than
    /// `pos+1`, so a tail that spans `ctx_cap` cannot over-claim aux rows it did not shadow.
    pub fn sync_mtp_tail_token(&mut self, tok: u32, pos: usize) -> Result<()> {
        if !self.has_mtp {
            return Ok(());
        }
        self.run_mtp_step(tok, pos, true)?;
        self.copy_res_slot_to_mtp_h(0)?;
        self.record_kv_written(pos, &[tok], true);
        let aux_len = self.prefix_index.live_aux_kv_tokens().len();
        self.mtp_kv_len = aux_len;
        Ok(())
    }

    fn run_mtp_step(&mut self, tok: u32, pos: usize, kv_only: bool) -> Result<u32> {
        self.ctx.bind()?;
        if self.mtp_dma_pending {
            self.ev_mtp_dma.synchronize()?;
            self.mtp_dma_pending = false;
        }
        let tok_i32 = tok as i32;
        let frame = [pos as u32, 0u32, 1u32, 0u32];
        {
            let st = self.scratch.h_mtp_stage.as_mut_slice();
            st[0..4].copy_from_slice(&tok_i32.to_le_bytes());
            st[16..32].copy_from_slice(bytemuck::cast_slice(&frame));
            unsafe {
                self.scratch.d_mtp_tok.write_from_ptr_async(0, self.scratch.h_mtp_stage.as_ptr(), 4, &self.stream)?;
                self.scratch.d_mtp_frame.write_from_ptr_async(0, self.scratch.h_mtp_stage.as_ptr().add(16), 16, &self.stream)?;
            }
        }
        self.ev_mtp_dma.record(&self.stream)?;
        self.mtp_dma_pending = true;

        let use_graph = !env_flag("QWEN4_NO_GRAPH");
        if kv_only {
            if use_graph {
                if let Some(exec) = self.graph_mtp_kv.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.mtp_kv_warmed {
                    self.launch_mtp_body(true)?;
                    self.mtp_kv_warmed = true;
                } else {
                    self.graph_mtp_kv = try_capture_graph(&self.stream, || self.launch_mtp_body(true))?;
                }
            } else {
                self.launch_mtp_body(true)?;
            }
            Ok(0)
        } else {
            if use_graph {
                if let Some(exec) = self.graph_mtp_draft.as_ref() {
                    exec.launch(&self.stream)?;
                } else if !self.mtp_draft_warmed {
                    self.launch_mtp_body(false)?;
                    self.mtp_draft_warmed = true;
                } else {
                    self.graph_mtp_draft = try_capture_graph(&self.stream, || self.launch_mtp_body(false))?;
                }
            } else {
                self.launch_mtp_body(false)?;
            }
            self.stream.synchronize()?;
            self.stage_dma_pending = false;
            self.mtp_dma_pending = false;
            let mut id_bytes = [0u8; 4];
            self.scratch.d_mtp_argmax.read(0, &mut id_bytes)?;
            Ok(i32::from_le_bytes(id_bytes) as u32)
        }
    }

    /// Batched `blk.40` MTP KV prefill for a trunk chunk `slice[0..take]` at `pos0`, replacing
    /// `take` sequential `M=1` graph launches with sub-batched (`sub_m <= 256`) Tensor-Core passes.
    /// Aliases idle GDN buffers (`d_delta_out` for `mtp_hc_out`, `d_qkvz` for `mtp_eh_{bf16,q8,ds}`)
    /// so zero extra VRAM is allocated and `d_exp_partials` stays conflict-free for Split-K!
    fn run_mtp_kv_prefill(&mut self, slice: &[u32], pos0: usize) -> Result<()> {
        let take = slice.len();
        if take == 0 {
            return Ok(());
        }
        let e = self.full_cfg.n_embd as usize;
        let hc = self.full_cfg.hc_mult as usize;
        let hc_dim = self.full_cfg.hc_dim() as usize;
        let full_nkv = self.full_cfg.head_count_kv as usize;
        let hd = self.full_cfg.head_dim as usize;

        let cap_hc_out = self.scratch.d_delta_out.len() / (hc_dim * 4).max(1);
        let eh_row_bytes = align256(hc * 2 * e * 2) + align256(hc * 2 * e) + align256(hc * (2 * e / 16).max(1) * 8);
        let cap_eh = self.scratch.d_qkvz.len() / eh_row_bytes.max(1);
        let cap_kv = self.scratch.d_k_in.len() / (2 * full_nkv * hd * 4).max(1);
        let sub_m = cap_hc_out.min(cap_eh).min(cap_kv).min(256);

        if sub_m < 2 || take < 2 {
            for (mi, &tok) in slice.iter().enumerate() {
                if mi > 0 {
                    self.copy_res_slot_to_mtp_h(mi - 1)?;
                }
                self.run_mtp_step(tok, pos0 + mi, true)?;
            }
            return Ok(());
        }

        let mut sub_off = 0usize;
        while sub_off < take {
            let cur_m = (take - sub_off).min(sub_m);
            // Synchronize pinned `h_mtp_stage` before updating `d_mtp_frame` (avoids dangling stack-local async DMA!).
            if self.mtp_dma_pending {
                self.ev_mtp_dma.synchronize()?;
                self.mtp_dma_pending = false;
            }
            let frame = [(pos0 + sub_off) as u32, 0u32, 1u32, 0u32];
            {
                let st = self.scratch.h_mtp_stage.as_mut_slice();
                st[16..32].copy_from_slice(bytemuck::cast_slice(&frame));
                unsafe {
                    self.scratch.d_mtp_frame.write_from_ptr_async(0, self.scratch.h_mtp_stage.as_ptr().add(16), 16, &self.stream)?;
                }
            }
            self.ev_mtp_dma.record(&self.stream)?;
            self.mtp_dma_pending = true;

            let eh_bf_bytes = align256(cur_m * hc * 2 * e * 2);
            let eh_q8_bytes = align256(cur_m * hc * 2 * e);
            let eh_bf_ptr = self.scratch.d_qkvz.ptr();
            let eh_q8_ptr = eh_bf_ptr + eh_bf_bytes as u64;
            let eh_ds_ptr = eh_q8_ptr + eh_q8_bytes as u64;
            let hc_out_ptr = self.scratch.d_delta_out.ptr();

            let h_prev_ptr = if sub_off == 0 {
                self.scratch.d_mtp_h_in.ptr()
            } else {
                self.scratch.d_res_hc.ptr() + ((sub_off - 1) * hc_dim * 4) as u64
            };
            let res_slice_ptr = self.scratch.d_res_hc.ptr() + (sub_off * hc_dim * 4) as u64;
            let tok_slice_ptr = self.scratch.d_tokens.ptr() + (sub_off * 4) as u64;

            let mtp = self.weights.mtp.as_ref().context("MTP not loaded")?;
            let mtp_kv = self.d_mtp_kv_cache.as_ref().context("MTP KV missing")?;
            let mut mp = Q4HcArgs {
                tokens: tok_slice_ptr,
                embed_w: self.weights.embed_w.ptr(),
                res_hc: res_slice_ptr,
                sub_in: h_prev_ptr,
                norm_w: mtp.enorm_hnorm.ptr(),
                out_bf16: eh_bf_ptr,
                out_q8: eh_q8_ptr,
                out_ds: eh_ds_ptr,
                m: cur_m as i32,
                n_embd: e as i32,
                hc: hc as i32,
                flags: 2, // batched MTP prep
                eps: self.full_cfg.rms_eps,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "q4_mtp_prep_q8",
                    &LaunchConfig::new([hc as u32, cur_m as u32, 1], [256, 1, 1], &self.stream),
                    &mut mp,
                )?;
            }

            mtp.w_eh_proj.launch_prequant_ex(
                &self.kernels,
                &self.stream,
                eh_bf_ptr,
                eh_q8_ptr,
                eh_ds_ptr,
                hc_out_ptr,
                cur_m * hc,
                1,
                0.0,
                0,
                self.splitk_scratch(),
            )?;

            // CRITICAL: when `mtp.tp_sharded == true` (TP=2), `mtp.block` & `mtp_kv` are sized for `local_cfg` (`nkv_local`),
            // NOT `full_cfg`! Passing `full_cfg` wrote 2x past `mtp_kv` into adjacent `d_idx_raw`/`d_idx_pool`!
            let b_cfg = if mtp.tp_sharded { &self.local_cfg } else { &self.full_cfg };
            self.launch_block(
                self.weights.blocks.len(),
                &mtp.block,
                cur_m,
                hc_out_ptr,
                self.scratch.d_mtp_frame.ptr(),
                b_cfg,
                mtp_kv.ptr(),
                0,
                true,
                false,
            )?;
            sub_off += cur_m;
        }
        Ok(())
    }

    /// Chunked prefill of `prompt` tokens (up to `self.chunk` tokens/pass), returning greedy next token.
    pub fn prefill(&mut self, prompt: &[u32], with_mtp: bool) -> Result<u32> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut pos = self.tok_hist.len();
        ensure!(pos + prompt.len() <= self.ctx_cap, "prompt len {} at pos {pos} exceeds ctx {}", prompt.len(), self.ctx_cap);
        self.ctx.bind()?;
        if with_mtp && self.has_mtp && pos == 0 {
            self.scratch.d_mtp_h_in.zero_async(&self.stream)?;
        }

        let anchor_targets = self.plan_mid_prefill_anchors(pos, prompt.len());
        let _ple_bulk = self.launch_async_ple_prefill(prompt, pos, &anchor_targets)?;
        let skip_ple = _ple_bulk.is_some();
        let mut next_anchor_idx = 0usize;
        let mut off = 0usize;
        let mut last_pred = 0u32;
        while off < prompt.len() {
            cancel::check_single_rank(self.tp_ep.is_some() || self.pp.pp_stages > 1)?;
            let take = next_prefill_chunk_take(
                pos,
                prompt.len() - off,
                self.chunk,
                &anchor_targets,
                next_anchor_idx,
            );
            let slice = &prompt[off..off + take];
            let is_last = off + take == prompt.len();
            self.stage_trunk_inputs_ex(slice, pos, false, skip_ple)?;
            let prof_off: usize = std::env::var("LUNATIC_PREFILL_PROFILE_OFF")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let prof_pf = env_flag("LUNATIC_PREFILL_PROFILE")
                && off == prof_off
                && take >= 64
                && self.tp_ep.as_ref().map_or(true, |e| e.rank == 0);
            if prof_pf {
                self.launch_trunk_body_profiled(take, usize::from(is_last), self.pp.pp_stages > 1, skip_ple, "prefill")?;
            } else {
                self.launch_trunk_body_ex(take, usize::from(is_last), self.pp.pp_stages > 1, skip_ple)?;
            }
            if with_mtp && self.has_mtp {
                let tp_mtp = self.weights.mtp.as_ref().is_some_and(|m| m.tp_sharded) && self.tp_ep.is_some();
                let skip_r1 = !tp_mtp
                    && self.tp_ep.as_ref().is_some_and(|e| e.rank > 0)
                    && std::env::var("LUNATIC_RANK1_SKIP_MTP").ok().as_deref() != Some("0");
                if !skip_r1 {
                    let batch_mtp = std::env::var("LUNATIC_BATCH_MTP_PREFILL").ok().as_deref() != Some("0");
                    if batch_mtp {
                        self.run_mtp_kv_prefill(slice, pos)?;
                    } else {
                        for (mi, &tok) in slice.iter().enumerate() {
                            if mi > 0 {
                                self.copy_res_slot_to_mtp_h(mi - 1)?;
                            }
                            self.run_mtp_step(tok, pos + mi, true)?;
                        }
                    }
                    self.copy_res_slot_to_mtp_h(take - 1)?;
                }
                self.record_kv_written(pos, slice, true);
            } else {
                self.record_kv_written(pos, slice, false);
            }
            if let Some(df) = &mut self.dflash {
                if let Some(ref mut d) = df.dflash {
                    if d.committed_len == pos {
                        let wo = df.dflash_w_out.as_ref().or_else(|| self.weights.head.as_ref().map(|h| &h.w_output));
                        if let Some(w) = wo {
                            d.ensure_shortlist_tokens_async(&self.kernels, &self.stream, w, slice)?;
                        }
                        d.commit_taps_async(&self.kernels, &self.stream, pos, 0, take)?;
                    }
                }
            }
            self.tok_hist.extend_from_slice(slice);
            self.suffix.push_tokens(slice);
            pos += take;
            off += take;
            while let Some(&(tp, kind)) = anchor_targets.get(next_anchor_idx) {
                if pos >= tp {
                    if !is_last && pos == tp {
                        if with_mtp && self.has_mtp {
                            self.mtp_kv_len = pos;
                        }
                        let _ = self.save_prefix_ckpt_kind(with_mtp && self.has_mtp, kind, false);
                    }
                    next_anchor_idx += 1;
                } else {
                    break;
                }
            }
            if is_last {
                self.stream.synchronize()?;
                if skip_ple {
                    self.ple_stream.synchronize()?;
                }
                self.stage_dma_pending = false;
                self.mtp_dma_pending = false;
                if self.pp.is_last() {
                    let mut id_bytes = [0u8; 4];
                    self.scratch.d_argmax.read(0, &mut id_bytes)?;
                    last_pred = i32::from_le_bytes(id_bytes) as u32;
                }
            }
        }
        if with_mtp && self.has_mtp {
            self.mtp_kv_len = pos;
        }
        Ok(last_pred)
    }

    /// Stage `B` batched rows via pinned async DMA (tokens, per-row slot ids / positions, neutral
    /// trunk frame, and per-row PLE indices). Zero synchronous host-to-device copies.
    fn stage_trunk_inputs_batched(&mut self, toks: &[u32], positions: &[usize], slot_ids: &[usize]) -> Result<()> {
        if self.stage_dma_pending {
            self.ev_stage_dma.synchronize()?;
            self.stage_dma_pending = false;
        }
        let b = toks.len();
        {
            let dst = bytemuck::cast_slice_mut::<u8, i32>(&mut self.scratch.h_tokens.as_mut_slice()[..b * 4]);
            for (o, &t) in dst.iter_mut().zip(toks) {
                *o = t as i32;
            }
            let sdst = bytemuck::cast_slice_mut::<u8, i32>(&mut self.scratch.h_row_slot.as_mut_slice()[..b * 4]);
            for (o, &s) in sdst.iter_mut().zip(slot_ids) {
                *o = s as i32;
            }
            let pdst = bytemuck::cast_slice_mut::<u8, i32>(&mut self.scratch.h_row_pos.as_mut_slice()[..b * 4]);
            for (o, &p) in pdst.iter_mut().zip(positions) {
                *o = p as i32;
            }
            let frame = [0u32, 0, 1, 0, 0, 0, 0, 0];
            self.scratch.h_frame.as_mut_slice()[..32].copy_from_slice(bytemuck::cast_slice(&frame));
            unsafe {
                self.scratch.d_tokens.write_from_ptr_async(0, self.scratch.h_tokens.as_ptr(), b * 4, &self.stream)?;
                self.scratch.b_row_slot.write_from_ptr_async(0, self.scratch.h_row_slot.as_ptr(), b * 4, &self.stream)?;
                self.scratch.b_row_pos.write_from_ptr_async(0, self.scratch.h_row_pos.as_ptr(), b * 4, &self.stream)?;
                self.scratch.d_frame.write_from_ptr_async(0, self.scratch.h_frame.as_ptr(), 32, &self.stream)?;
            }
        }
        if let Some(ref ple) = self.ple {
            let prev_need = self.full_cfg.ple_ngram_size.saturating_sub(1) as usize;
            let full_heads = self.full_cfg.ple_n_heads as usize;
            self.scratch.tmp_ple_rows.resize(b * full_heads, 0);
            let b_arena = self.batch.as_ref().unwrap();
            for (bi, &tok) in toks.iter().enumerate() {
                let hist = &b_arena.slots[slot_ids[bi]].tok_hist;
                let base = hist.len();
                let tail = &hist[base.saturating_sub(prev_need)..base];
                self.full_cfg.ple_row_indices_into(
                    tok,
                    tail,
                    &mut self.scratch.tmp_ple_rows[bi * full_heads..(bi + 1) * full_heads],
                );
            }
            if let CudaPleStore::VramSharded { head_start, local_heads, .. } = ple {
                let n_loc = b * *local_heads;
                let dst = bytemuck::cast_slice_mut::<u8, i32>(&mut self.scratch.h_ple_rows.as_mut_slice()[..n_loc * 4]);
                for bi in 0..b {
                    let base = bi * full_heads + *head_start;
                    for h_i in 0..*local_heads {
                        dst[bi * *local_heads + h_i] = self.scratch.tmp_ple_rows[base + h_i] as i32;
                    }
                }
                unsafe {
                    self.scratch.d_ple_rows.write_from_ptr_async(0, self.scratch.h_ple_rows.as_ptr(), n_loc * 4, &self.stream)?;
                }
            }
        }
        self.ev_stage_dma.record(&self.stream)?;
        self.stage_dma_pending = true;
        Ok(())
    }

    /// Batched trunk (`b` independent sequences, 100% device-driven by `b_row_slot`/`b_row_pos`,
    /// CUDA-Graph capturable). When `with_greedy_head` is true, also runs `launch_output_head_scratch`.
    fn launch_trunk_body_batched(
        &self,
        b: usize,
        with_greedy_head: bool,
        mut prof: Option<&mut Vec<(&'static str, Event, Event)>>,
    ) -> Result<()> {
        let arena = self.batch.as_ref().context("batched trunk without a batch arena")?;
        let sp = arena.slot_ptrs(0, 0);
        let rows = crate::qwen4_slots::BatchRows {
            row_slot: self.scratch.b_row_slot.ptr(),
            row_pos: self.scratch.b_row_pos.ptr(),
            n_qsa: arena.n_qsa() as i64,
            b,
        };
        let ev_e0 = if prof.is_some() {
            let e = Event::new_timed(&self.ctx)?;
            e.record(&self.stream)?;
            Some(e)
        } else {
            None
        };
        if let Some(ep) = &self.tp_ep {
            ep.launch_begin_step(&self.kernels, &self.stream)?;
        }
        self.launch_stage_entry_ex(b, false, true, false)?;
        if let (Some(e0), Some(p)) = (ev_e0, prof.as_deref_mut()) {
            let e1 = Event::new_timed(&self.ctx)?;
            e1.record(&self.stream)?;
            p.push(("entry", e0, e1));
        }

        for (il, blk) in self.weights.blocks.iter().enumerate() {
            let kv_layer = match &blk.mixer {
                DevMixer::Qsa { qsa_idx, .. } => *qsa_idx as usize,
                _ => 0,
            };
            self.launch_block_timed(
                il,
                blk,
                b,
                self.scratch.d_res_hc.ptr(),
                self.scratch.d_frame.ptr(),
                &self.local_cfg,
                sp.kv,
                kv_layer,
                false,
                true,
                false,
                0,
                prof.as_deref_mut(),
                false,
                false,
                &sp,
                Some(&rows),
                None,
                None,
            )?;
        }
        if with_greedy_head {
            let ev_h0 = if prof.is_some() {
                let e = Event::new_timed(&self.ctx)?;
                e.record(&self.stream)?;
                Some(e)
            } else {
                None
            };
            self.launch_output_head_scratch(b, self.scratch.d_res_hc.ptr())?;
            if let (Some(e0), Some(p)) = (ev_h0, prof.as_deref_mut()) {
                let e1 = Event::new_timed(&self.ctx)?;
                e1.record(&self.stream)?;
                p.push(("lm_head", e0, e1));
            }
        }
        Ok(())
    }

    /// Full-vocabulary logits of the last `m` rows computed by the plain (non-screened) head path (tests).
    #[doc(hidden)]
    pub fn read_rows_logits(&self, m: usize) -> Result<Vec<Vec<f32>>> {
        let v = self.weights.local_vocab;
        let mut buf = vec![0f32; m * v];
        self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut buf))?;
        Ok((0..m).map(|r| buf[r * v..(r + 1) * v].to_vec()).collect())
    }

    /// [`Self::launch_output_head`] for batched rows: always into the engine's own scratch, never the
    /// DFlash-2 drafter's buffers. Greedy argmax for every row (screened heads in `<= 16`-row slabs).
    fn launch_output_head_scratch(&self, tail_rows: usize, res_ptr: u64) -> Result<()> {
        self.launch_head_batched(tail_rows, res_ptr, &[])
    }

    /// Batched head. `samples` empty = all rows greedy; otherwise one `(cfg, seed)` per row
    /// (`temp <= 0` rows stay greedy). Any sampled row switches its slab to full logits + per-row
    /// sampling (`<= 4` rows on a `Q6KP`-repacked head, `<= 16` otherwise), following `Qwen35Cuda`.
    fn launch_head_batched(&self, rows: usize, res_ptr: u64, samples: &[(CudaSampleCfg, u64)]) -> Result<()> {
        let head = self.weights.head.as_ref().context("output head missing on last stage")?;
        ensure!(rows <= self.max_logit_rows, "batched rows {rows} exceed the head scratch ({})", self.max_logit_rows);
        ensure!(samples.is_empty() || samples.len() == rows, "head samples length mismatch");
        let (q6kp, q8p) = (head.w_output.is_q6kp(), head.w_output.is_q8p());
        let sampled = !samples.is_empty() && samples.iter().any(|(c, _)| c.temp > 0.0);
        if self.tp_ep.is_some() {
            ensure!(!sampled, "TP batched sampled head uses step_batched_slots_local_logits");
        }
        // Screened `Q8P` is a per-row GEMV: faster than full IMMA GEMM for `rows <= 8`, slower for
        // `rows > 8` where `Q8P` still has intact row-major `codes` for a single-pass IMMA GEMM.
        let use_screened = !sampled && (q6kp || (q8p && rows <= 8));
        let slab = if sampled {
            if q6kp {
                4
            } else {
                16.min(self.scratch_row_cap())
            }
        } else if use_screened || self.tp_ep.is_some() {
            16
        } else {
            rows
        };
        let hc_dim = self.full_cfg.hc_dim() as usize;
        let logits_ptr = self.scratch.d_logits.ptr();
        let am_vals_ptr = self.scratch.d_am_vals.ptr();
        let am_idxs_ptr = self.scratch.d_am_idxs.ptr();
        let argmax_ptr = self.scratch.d_argmax.ptr();
        let base_sync = (2 + 2 * self.weights.blocks.len()) as i32;
        let mut off = 0usize;
        let mut slab_idx = 0i32;
        while off < rows {
            let n = slab.min(rows - off);
            self.launch_hc_mix(n, res_ptr + (off * hc_dim * 4) as u64, head.out_hc_norm.ptr(), &head.w_out_hc_down, &head.w_out_hc_up, false, false, false, Self::linear_needs_bf16_x(&head.w_output))?;
            let arg = argmax_ptr + (off * 4) as u64;
            if let Some(ep) = &self.tp_ep {
                if use_screened && q6kp {
                    head.w_output.launch_q6kp_screened_argmax(&self.kernels, &self.stream, self.scratch.d_cur_q8.ptr(), self.scratch.d_cur_ds.ptr(), self.scratch.d_q6kp_xabs.ptr(), logits_ptr, self.scratch.d_q6kp_meta.ptr(), am_vals_ptr, am_idxs_ptr, n, 0)?;
                    ep.launch_vocab_argmax_ex(&self.kernels, &self.stream, base_sync + slab_idx, am_vals_ptr, am_idxs_ptr, arg, n, 1, self.weights.vocab_offset, self.full_cfg.vocab_size as usize, 0.0, 2)?;
                } else if use_screened && q8p {
                    head.w_output.launch_q8p_screened_argmax_tp(&self.kernels, &self.stream, self.scratch.d_cur_q8.ptr(), self.scratch.d_cur_ds.ptr(), self.scratch.d_q6kp_xabs.ptr(), logits_ptr, self.scratch.d_q6kp_meta.ptr(), am_vals_ptr, am_idxs_ptr, n, 0, None)?;
                    ep.launch_vocab_argmax_ex(&self.kernels, &self.stream, base_sync + slab_idx, am_vals_ptr, am_idxs_ptr, arg, n, 1, self.weights.vocab_offset, self.full_cfg.vocab_size as usize, 0.0, 2)?;
                } else {
                    head.w_output.launch_prequant(&self.kernels, &self.stream, self.scratch.d_cur_bf16.ptr(), self.scratch.d_cur_q8.ptr(), self.scratch.d_cur_ds.ptr(), logits_ptr, n, 1, 0.0, 0)?;
                    let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
                    let mut aa = Q4ArgmaxArgs { logits: logits_ptr, part_vals: am_vals_ptr, part_idxs: am_idxs_ptr, out_toks: arg, m: n as i32, vocab: self.weights.local_vocab as i32, num_parts, _pad: 0 };
                    unsafe {
                        self.kernels.launch("q4_argmax_stage1", &LaunchConfig::new([num_parts as u32, n as u32, 1], [256, 1, 1], &self.stream), &mut aa)?;
                    }
                    ep.launch_vocab_argmax_ex(&self.kernels, &self.stream, base_sync + slab_idx, am_vals_ptr, am_idxs_ptr, arg, n, num_parts as usize, self.weights.vocab_offset, self.full_cfg.vocab_size as usize, 0.0, 2)?;
                }
                off += n;
                slab_idx += 1;
                continue;
            }
            if use_screened {
                if q6kp {
                    head.w_output.launch_q6kp_screened_argmax(&self.kernels, &self.stream, self.scratch.d_cur_q8.ptr(), self.scratch.d_cur_ds.ptr(), self.scratch.d_q6kp_xabs.ptr(), logits_ptr, self.scratch.d_q6kp_meta.ptr(), 0, arg, n, 0)?;
                } else {
                    head.w_output.launch_q8p_screened_argmax(&self.kernels, &self.stream, self.scratch.d_cur_q8.ptr(), self.scratch.d_cur_ds.ptr(), self.scratch.d_q6kp_xabs.ptr(), logits_ptr, self.scratch.d_q6kp_meta.ptr(), 0, arg, n, 0)?;
                }
                off += n;
                continue;
            }
            head.w_output.launch_prequant(&self.kernels, &self.stream, self.scratch.d_cur_bf16.ptr(), self.scratch.d_cur_q8.ptr(), self.scratch.d_cur_ds.ptr(), logits_ptr, n, 1, 0.0, 0)?;
            if !sampled {
                let num_parts = 64.min(self.weights.local_vocab.max(1)) as i32;
                let mut aa = Q4ArgmaxArgs { logits: logits_ptr, part_vals: am_vals_ptr, part_idxs: am_idxs_ptr, out_toks: arg, m: n as i32, vocab: self.weights.local_vocab as i32, num_parts, _pad: 0 };
                unsafe {
                    self.kernels.launch("q4_argmax_stage1", &self.lcfg([num_parts as u32, n as u32, 1], [256, 1, 1], &self.stream, n), &mut aa)?;
                    self.kernels.launch("q4_argmax_stage2", &self.lcfg([1, n as u32, 1], [64, 1, 1], &self.stream, n), &mut aa)?;
                }
            } else {
                self.sample_rows_per_row_into(logits_ptr, n, &samples[off..off + n], arg)?;
            }
            off += n;
        }
        Ok(())
    }

    /// Rows of the head / sampling scratch (`max(16, slots)`).
    fn scratch_row_cap(&self) -> usize {
        self.max_logit_rows
    }

    /// Per-row seeded sampling of `m` logits rows (`ink2_sample_rows_f32`): `temp <= 0` rows are greedy.
    /// Writes one `i32` token per row to `out_ptr`.
    fn sample_rows_per_row_into(&self, logits_ptr: u64, m: usize, samples: &[(CudaSampleCfg, u64)], out_ptr: u64) -> Result<()> {
        ensure!((1..=16).contains(&m), "sample_rows_per_row_into m={m} out of 1..=16");
        ensure!(samples.len() >= m, "sample rows {m} > samples {}", samples.len());
        let mut params = [[0.0f32; 4]; 16];
        let mut seeds = [0u64; 16];
        for j in 0..m {
            let (c, seed) = samples[j];
            let temp = if c.temp > 0.0 { c.temp } else { 0.0 };
            params[j] = [temp, c.top_p, c.min_p, crate::host::clamp_gpu_sample_top_k_f32(c.top_k)];
            seeds[j] = seed;
        }
        self.scratch.d_row_sample_temps.write_async(0, bytemuck::cast_slice(&params[..m]), &self.stream)?;
        self.scratch.d_row_sample_seeds.write_async(0, bytemuck::cast_slice(&seeds[..m]), &self.stream)?;
        let mut sa = Ink2VocabRedArgs {
            logits: logits_ptr,
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: out_ptr,
            temp_ptr: self.scratch.d_row_sample_temps.ptr(),
            rng_ptr: self.scratch.d_row_sample_seeds.ptr(),
            rows: m as i32,
            vocab_size: self.weights.local_vocab as i32,
            unpadded_vocab: self.full_cfg.vocab_size as i32,
            num_parts: 0,
        };
        unsafe {
            self.kernels.launch("ink2_sample_rows_f32", &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream), &mut sa)?;
        }
        self.stream.synchronize()?;
        Ok(())
    }

    /// Seeded per-row sampling of host logits through the batched sampler (test oracle).
    #[doc(hidden)]
    pub fn sample_rows_f32_doc_hidden(&self, logits: &[f32], cfg: &CudaSampleCfg, seed: u64) -> Result<u32> {
        self.ctx.bind()?;
        let mut buf = vec![0u8; logits.len() * 4];
        for (o, v) in buf.chunks_exact_mut(4).zip(logits) {
            o.copy_from_slice(&v.to_le_bytes());
        }
        self.scratch.d_logits.write(0, &buf)?;
        self.sample_rows_per_row_into(self.scratch.d_logits.ptr(), 1, &[(*cfg, seed)], self.scratch.d_argmax.ptr())?;
        let mut id_bytes = [0u8; 4];
        self.scratch.d_argmax.read(0, &mut id_bytes)?;
        Ok(i32::from_le_bytes(id_bytes) as u32)
    }

    /// Batched decode step: one token per row. `samples[i]` = `None` / `temp <= 0` → greedy row, `Some((cfg, seed))` → seeded row.
    pub fn step_batched_slots(
        &mut self,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
        samples: &[Option<(CudaSampleCfg, u64)>],
    ) -> Result<Vec<u32>> {
        ensure!(self.batch.is_some(), "step_batched_slots on a single-slot engine");
        let b = slot_ids.len();
        ensure!(b > 0 && b <= self.num_slots(), "invalid batch size {b} (n_slots={})", self.num_slots());
        ensure!(toks.len() == b && positions.len() == b && samples.len() == b, "batched step argument length mismatch");
        ensure!(b <= self.scratch_rows, "batched step of {b} rows exceeds the {max} scratch rows", max = self.scratch_rows);
        for (&slot, &pos) in slot_ids.iter().zip(positions) {
            ensure!(slot < self.num_slots(), "slot {slot} out of range");
            ensure!(pos < self.ctx_cap, "pos {pos} exceeds ctx {}", self.ctx_cap);
        }
        self.ctx.bind()?;
        self.stage_trunk_inputs_batched(toks, positions, slot_ids)?;
        let any_sampled = samples.iter().any(|s| s.as_ref().is_some_and(|(c, _)| c.temp > 0.0));
        let use_graph = !env_flag("QWEN4_NO_GRAPH") && self.moe_stream.is_none() && self.pp.pp_stages == 1 && (1..=64).contains(&b);
        let prof_pos: usize = std::env::var("LUNATIC_STAGE_PROFILE_POS").ok().and_then(|v| v.parse().ok()).unwrap_or(60);
        let prof_now = env_flag("LUNATIC_STAGE_PROFILE") && positions[0] == prof_pos;
        let saved = (self.live_slot, self.n_state_slots, self.mrope_delta);
        self.live_slot = 0;
        self.n_state_slots = 1;
        self.mrope_delta = 0;
        let r = (|| -> Result<()> {
            if prof_now {
                let mut prof = Vec::with_capacity(420);
                let ev_t0 = Event::new_timed(&self.ctx)?;
                ev_t0.record(&self.stream)?;
                self.launch_trunk_body_batched(b, !any_sampled, Some(&mut prof))?;
                if any_sampled {
                    let per_row: Vec<(CudaSampleCfg, u64)> = samples.iter().map(|s| s.unwrap_or((CudaSampleCfg { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 }, 0))).collect();
                    self.launch_head_batched(b, self.scratch.d_res_hc.ptr(), &per_row)?;
                }
                let ev_t1 = Event::new_timed(&self.ctx)?;
                ev_t1.record(&self.stream)?;
                self.stream.synchronize()?;
                let tot_ms = ev_t1.elapsed_ms(&ev_t0)?;
                let mut sums: std::collections::BTreeMap<&'static str, (f64, usize)> = Default::default();
                for (name, e0, e1) in &prof {
                    let dt = e1.elapsed_ms(e0)? as f64;
                    let ent = sums.entry(*name).or_insert((0.0, 0));
                    ent.0 += dt;
                    ent.1 += 1;
                }
                let mut rows_v: Vec<_> = sums.into_iter().collect();
                rows_v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap_or(std::cmp::Ordering::Equal));
                eprintln!("[prof batch_b{b} pos={}] total={tot_ms:.2} ms", positions[0]);
                for (name, (ms, cnt)) in rows_v {
                    eprintln!("  {name:14} {ms:7.2} ms ({:5.1}%, n={cnt})", 100.0 * ms / tot_ms as f64);
                }
            } else if use_graph {
                let bit = 1u64 << (b - 1);
                if any_sampled {
                    if let Some(ge) = self.batch_graphs_trunk.get(&b) {
                        ge.launch(&self.stream)?;
                    } else if (self.batch_warmed_trunk & bit) == 0 {
                        self.launch_trunk_body_batched(b, false, None)?;
                        self.batch_warmed_trunk |= bit;
                    } else if let Some(ge) = try_capture_graph(&self.stream, || self.launch_trunk_body_batched(b, false, None))? {
                        self.batch_graphs_trunk.insert(b, ge);
                    }
                    let per_row: Vec<(CudaSampleCfg, u64)> = samples.iter().map(|s| s.unwrap_or((CudaSampleCfg { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 }, 0))).collect();
                    self.launch_head_batched(b, self.scratch.d_res_hc.ptr(), &per_row)?;
                } else if let Some(ge) = self.batch_graphs_greedy.get(&b) {
                    ge.launch(&self.stream)?;
                } else if (self.batch_warmed_greedy & bit) == 0 {
                    self.launch_trunk_body_batched(b, true, None)?;
                    self.batch_warmed_greedy |= bit;
                } else if let Some(ge) = try_capture_graph(&self.stream, || self.launch_trunk_body_batched(b, true, None))? {
                    self.batch_graphs_greedy.insert(b, ge);
                }
            } else {
                self.launch_trunk_body_batched(b, !any_sampled, None)?;
                if any_sampled {
                    let per_row: Vec<(CudaSampleCfg, u64)> = samples.iter().map(|s| s.unwrap_or((CudaSampleCfg { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 }, 0))).collect();
                    self.launch_head_batched(b, self.scratch.d_res_hc.ptr(), &per_row)?;
                }
            }
            Ok(())
        })();
        self.live_slot = saved.0;
        self.n_state_slots = saved.1;
        self.mrope_delta = saved.2;
        r?;
        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        let mut out = vec![0u8; b * 4];
        self.scratch.d_argmax.read(0, &mut out)?;
        let toks_out: Vec<u32> = out.chunks_exact(4).map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32).collect();
        let arena = self.batch.as_mut().unwrap();
        for (bi, &slot) in slot_ids.iter().enumerate() {
            let st = &mut arena.slots[slot];
            if st.tok_hist.len() <= positions[bi] {
                st.tok_hist.resize(positions[bi] + 1, 0);
            }
            st.tok_hist[positions[bi]] = toks[bi];
            st.pos = positions[bi] + 1;
        }
        Ok(toks_out)
    }

    /// Batched decode step returning each row's local vocab logits `[b * local_vocab]` for TP=2/4 sampling.
    pub fn step_batched_slots_local_logits(
        &mut self,
        slot_ids: &[usize],
        toks: &[u32],
        positions: &[usize],
    ) -> Result<Vec<f32>> {
        ensure!(self.batch.is_some(), "step_batched_slots_local_logits on a single-slot engine");
        let b = slot_ids.len();
        ensure!(b > 0 && b <= self.num_slots(), "invalid batch size {b} (n_slots={})", self.num_slots());
        ensure!(toks.len() == b && positions.len() == b, "batched step argument length mismatch");
        ensure!(b <= self.scratch_rows, "batched step of {b} rows exceeds the {max} scratch rows", max = self.scratch_rows);
        for (&slot, &pos) in slot_ids.iter().zip(positions) {
            ensure!(slot < self.num_slots(), "slot {slot} out of range");
            ensure!(pos < self.ctx_cap, "pos {pos} exceeds ctx {}", self.ctx_cap);
        }
        self.ctx.bind()?;
        self.stage_trunk_inputs_batched(toks, positions, slot_ids)?;
        let saved = (self.live_slot, self.n_state_slots, self.mrope_delta);
        self.live_slot = 0;
        self.n_state_slots = 1;
        self.mrope_delta = 0;
        let trunk_res = self.launch_trunk_body_batched(b, false, None);
        self.live_slot = saved.0;
        self.n_state_slots = saved.1;
        self.mrope_delta = saved.2;
        trunk_res?;

        let head = self.weights.head.as_ref().context("output head missing")?;
        let hc_dim = self.full_cfg.hc_dim() as usize;
        let lv = self.weights.local_vocab;
        let slab = if head.w_output.is_q6kp() {
            4
        } else {
            16.min(self.scratch_row_cap())
        };
        let mut all_logits = vec![0.0f32; b * lv];
        let mut off = 0usize;
        while off < b {
            let n = slab.min(b - off);
            self.launch_hc_mix(
                n,
                self.scratch.d_res_hc.ptr() + (off * hc_dim * 4) as u64,
                head.out_hc_norm.ptr(),
                &head.w_out_hc_down,
                &head.w_out_hc_up,
                false, false, false,
                Self::linear_needs_bf16_x(&head.w_output),
            )?;
            head.w_output.launch_prequant(
                &self.kernels, &self.stream,
                self.scratch.d_cur_bf16.ptr(), self.scratch.d_cur_q8.ptr(), self.scratch.d_cur_ds.ptr(),
                self.scratch.d_logits.ptr(), n, 1, 0.0, 0,
            )?;
            self.stream.synchronize()?;
            self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut all_logits[off * lv..(off + n) * lv]))?;
            off += n;
        }
        self.stage_dma_pending = false;
        let arena = self.batch.as_mut().unwrap();
        for (bi, &slot) in slot_ids.iter().enumerate() {
            let st = &mut arena.slots[slot];
            if st.tok_hist.len() <= positions[bi] {
                st.tok_hist.resize(positions[bi] + 1, 0);
            }
            st.tok_hist[positions[bi]] = toks[bi];
            st.pos = positions[bi] + 1;
        }
        Ok(all_logits)
    }

    /// Context cap of every decode slot (same as the single-slot arena).
    pub fn slot_ctx_cap(&self) -> usize {
        self.ctx_cap
    }

    /// Position (tokens processed so far) of batched request `slot`.
    #[doc(hidden)]
    pub fn slot_pos(&self, slot: usize) -> usize {
        self.batch.as_ref().map_or(0, |b| b.slots[slot].pos)
    }

    /// Tokens reused from a batched slot's prefix snapshot on the most recent `prefill_slot`.
    pub fn last_batch_prefix_hit(&self) -> usize {
        self.last_batch_prefix_hit
    }

    /// Per-slot cached prefix lengths reused by the most recent `prefill_ragged_slots` call.
    pub fn last_batch_prefix_hits(&self) -> &[usize] {
        &self.last_batch_prefix_hits
    }

    pub(crate) fn set_last_batch_prefix_hits(&mut self, hits: Vec<usize>) {
        self.last_batch_prefix_hits = hits;
    }

    /// Free batched slot in `candidates` whose cached prompt is the longest strict proper prefix of `ids`
    /// (`>= Q4_BATCH_PREFIX_MIN` tokens).
    pub fn batched_slot_hint(&self, ids: &[u32], candidates: &[usize]) -> Option<usize> {
        self.batch.as_ref()?.batched_slot_hint(ids, candidates)
    }

    /// Clears batched request `slot`'s live working recurrent state (admission / cancellation).
    /// Leaves KV, indexer pool/raw, and the slot's prefix snapshot intact so a follow-up prefill
    /// extending the cached prompt can reuse it (matching `Qwen35Cuda::reset_seq_slot`).
    pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()> {
        if self.batch.is_none() {
            ensure!(slot == 0, "slot {slot} out of range (1)");
            return self.reset();
        }
        let b = self.batch.as_mut().unwrap();
        ensure!(slot < b.n_slots, "slot {slot} out of range ({})", b.n_slots);
        b.reset_slot_recurrent(slot, &self.stream)?;
        b.slots[slot] = Default::default();
        Ok(())
    }

    /// Serial prefill of `reqs` into their slots, deduplicating identical prompts in the same wave
    /// (prefills the lead slot once and clones its KV/recurrent/indexer state to duplicate slots).
    pub fn prefill_ragged_slots(&mut self, reqs: &[(usize, &[u32], Option<(CudaSampleCfg, u64)>)]) -> Result<Vec<u32>> {
        ensure!(self.batch.is_some(), "prefill_ragged_slots on a single-slot engine");
        ensure!(reqs.len() <= self.num_slots(), "{} requests exceed {} slots", reqs.len(), self.num_slots());
        for &(slot, _, _) in reqs {
            ensure!(slot < self.num_slots(), "slot {slot} out of range");
        }
        let mut first_toks = vec![0u32; reqs.len()];
        let mut hits = vec![0usize; reqs.len()];
        let mut groups: Vec<(&[u32], bool, Vec<usize>)> = Vec::new();
        for (idx, &(slot, ids, _)) in reqs.iter().enumerate() {
            let fresh = self.slot_pos(slot) == 0;
            if fresh {
                if let Some(g) = groups.iter_mut().find(|(p, f, _)| *f && *p == ids) {
                    g.2.push(idx);
                    continue;
                }
            }
            groups.push((ids, fresh, vec![idx]));
        }
        let ctx_cap = self.ctx_cap;
        for (ids, _, idxs) in groups {
            let lead_i = idxs[0];
            let (lead_sl, _, lead_samp) = reqs[lead_i];
            let lead_sampled = lead_samp.is_some_and(|(c, _)| c.temp > 0.0);
            let t0 = match lead_samp {
                Some((c, s)) => self.prefill_slot_sampled(lead_sl, ids, &c, s)?,
                None => self.prefill_slot(lead_sl, ids)?,
            };
            first_toks[lead_i] = t0;
            hits[lead_i] = self.last_batch_prefix_hit;
            if idxs.len() > 1 {
                // Ensure `d_logits` row 0 is populated if any duplicate needs sampling and the lead was greedy
                // (`d_cur_*` still holds the lead's last-row mixed hidden).
                let any_dup_sampled = idxs[1..].iter().any(|&i| reqs[i].2.is_some_and(|(c, _)| c.temp > 0.0));
                if any_dup_sampled && !lead_sampled {
                    let head = self.weights.head.as_ref().context("output head missing")?;
                    head.w_output.launch_prequant(
                        &self.kernels,
                        &self.stream,
                        self.scratch.d_cur_bf16.ptr(),
                        self.scratch.d_cur_q8.ptr(),
                        self.scratch.d_cur_ds.ptr(),
                        self.scratch.d_logits.ptr(),
                        1,
                        1,
                        0.0,
                        0,
                    )?;
                }
                for &dup_i in &idxs[1..] {
                    let (dup_sl, _, dup_samp) = reqs[dup_i];
                    self.batch.as_mut().unwrap().clone_slot(dup_sl, lead_sl, ctx_cap, &self.stream)?;
                    first_toks[dup_i] = if let Some((cfg, seed)) = dup_samp.filter(|(c, _)| c.temp > 0.0) {
                        self.sample_rows_per_row_into(self.scratch.d_logits.ptr(), 1, &[(cfg, seed)], self.scratch.d_argmax.ptr())?;
                        let mut id_bytes = [0u8; 4];
                        self.scratch.d_argmax.read(0, &mut id_bytes)?;
                        i32::from_le_bytes(id_bytes) as u32
                    } else if !lead_sampled {
                        t0
                    } else {
                        // Lead was sampled (`d_logits` row 0 has exact full logits), duplicate is greedy.
                        let greedy_cfg = CudaSampleCfg { temp: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, presence_penalty: 0.0 };
                        self.sample_rows_per_row_into(self.scratch.d_logits.ptr(), 1, &[(greedy_cfg, 0)], self.scratch.d_argmax.ptr())?;
                        let mut id_bytes = [0u8; 4];
                        self.scratch.d_argmax.read(0, &mut id_bytes)?;
                        i32::from_le_bytes(id_bytes) as u32
                    };
                }
            }
        }
        self.last_batch_prefix_hits = hits;
        Ok(first_toks)
    }

    /// Chunked prefill of `ids` into batched request `slot` (plain path: no MTP/DFlash, no prefix
    /// anchors). Returns the greedy next token.
    pub fn prefill_slot(&mut self, slot: usize, ids: &[u32]) -> Result<u32> {
        self.prefill_slot_inner(slot, ids, None)
    }

    /// [`Self::prefill_slot`] with a seeded first sample from the last prompt row (`temp <= 0` → greedy).
    pub fn prefill_slot_sampled(&mut self, slot: usize, ids: &[u32], cfg: &CudaSampleCfg, seed: u64) -> Result<u32> {
        self.prefill_slot_inner(slot, ids, Some((*cfg, seed)))
    }

    /// Prefill `ids` into batched `slot` and return this rank's local logits for the last prompt row (for TP sampling).
    pub fn prefill_slot_local_logits(&mut self, slot: usize, ids: &[u32]) -> Result<Vec<f32>> {
        let _ = self.prefill_slot_inner(slot, ids, None)?;
        let head = self.weights.head.as_ref().context("output head missing")?;
        head.w_output.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            self.scratch.d_logits.ptr(),
            1,
            1,
            0.0,
            0,
        )?;
        self.stream.synchronize()?;
        let mut logits = vec![0.0f32; self.weights.local_vocab];
        self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
        Ok(logits)
    }

    fn prefill_slot_inner(&mut self, slot: usize, ids: &[u32], sample: Option<(CudaSampleCfg, u64)>) -> Result<u32> {
        ensure!(!ids.is_empty(), "empty prompt");
        ensure!(self.pp.pp_stages <= 1, "prefill_slot is PP=1 only");
        if self.tp_ep.is_some() {
            ensure!(sample.is_none(), "TP sampled prefill_slot uses prefill_slot_local_logits");
        }
        ensure!(self.batch.is_some(), "prefill_slot on a single-slot engine");
        ensure!(slot < self.num_slots(), "slot {slot} out of range ({})", self.num_slots());
        let hist_len = self.batch.as_ref().unwrap().slots[slot].pos;
        ensure!(hist_len + ids.len() <= self.ctx_cap, "prompt len {} at pos {hist_len} exceeds ctx {}", ids.len(), self.ctx_cap);
        self.ctx.bind()?;
        // Check per-slot prefix snapshot when starting a fresh prompt on `slot` (`hist_len == 0`).
        // Clear the cached tag before touching the arena so a mid-prefill error never leaves a stale tag.
        let reuse = if hist_len == 0 {
            let b = self.batch.as_mut().unwrap();
            let hit = b.prefix_snaps.get(slot).and_then(|s| {
                (s.tokens.len() >= crate::qwen4_slots::Q4_BATCH_PREFIX_MIN
                    && ids.len() > s.tokens.len()
                    && ids.starts_with(&s.tokens))
                    .then_some(s.tokens.len())
            });
            if let Some(s) = b.prefix_snaps.get_mut(slot) {
                s.tokens.clear();
            }
            if let Some(pos0) = hit {
                b.restore_prefix_snap(slot, pos0, &self.stream)?;
                b.slots[slot].tok_hist.clear();
                b.slots[slot].tok_hist.extend_from_slice(&ids[..pos0]);
                b.slots[slot].pos = pos0;
            } else {
                b.reset_slot_recurrent(slot, &self.stream)?;
            }
            hit.unwrap_or(0)
        } else {
            if let Some(s) = self.batch.as_mut().unwrap().prefix_snaps.get_mut(slot) {
                s.tokens.clear();
            }
            0
        };
        self.last_batch_prefix_hit = reuse;
        let (saved_live, saved_banks, saved_mrope) = (self.live_slot, self.n_state_slots, self.mrope_delta);
        self.active_slot = Some(slot);
        // Slots have no rollback ring: frame[1]/[2] = bank 0 of 1.
        self.live_slot = 0;
        self.n_state_slots = 1;
        self.mrope_delta = 0;
        let mut pos = hist_len + reuse;
        let mut off = reuse;
        let mut last_pred = 0u32;
        let res = (|| -> Result<()> {
            while off < ids.len() {
                cancel::check_single_rank(self.tp_ep.is_some())?;
                let take = next_prefill_chunk_take(pos, ids.len() - off, self.chunk, &[], 0);
                let slice = &ids[off..off + take];
                let is_last = off + take == ids.len();
                self.stage_trunk_inputs_ex(slice, pos, false, false)?;
                self.launch_trunk_body_dflash(take, usize::from(is_last), false, false, false, false, false, None)?;
                // Later chunks' PLE rows need the tokens of earlier chunks in the slot history.
                self.batch.as_mut().unwrap().slots[slot].tok_hist.extend_from_slice(slice);
                pos += take;
                off += take;
                if is_last {
                    self.stream.synchronize()?;
                    self.stage_dma_pending = false;
                    let mut id_bytes = [0u8; 4];
                    self.scratch.d_argmax.read(0, &mut id_bytes)?;
                    last_pred = i32::from_le_bytes(id_bytes) as u32;
                }
            }
            Ok(())
        })();
        self.active_slot = None;
        self.live_slot = saved_live;
        self.n_state_slots = saved_banks;
        self.mrope_delta = saved_mrope;
        if let Err(e) = res {
            // Keep `tok_hist.len() == pos` for the slot if a later chunk failed.
            let b = self.batch.as_mut().unwrap();
            b.slots[slot].tok_hist.truncate(hist_len);
            b.slots[slot].pos = hist_len;
            return Err(e);
        }
        {
            let b = self.batch.as_mut().unwrap();
            b.slots[slot].pos = pos;
            if hist_len == 0 {
                b.save_prefix_snap(slot, ids, &self.stream)?;
            }
        }
        if let Some((cfg, seed)) = sample.filter(|(c, _)| c.temp > 0.0) {
            // The greedy head left the last row's mixed hidden in `d_cur_*`; project it and sample.
            let head = self.weights.head.as_ref().context("output head missing")?;
            head.w_output.launch_prequant(&self.kernels, &self.stream, self.scratch.d_cur_bf16.ptr(), self.scratch.d_cur_q8.ptr(), self.scratch.d_cur_ds.ptr(), self.scratch.d_logits.ptr(), 1, 1, 0.0, 0)?;
            self.sample_rows_per_row_into(self.scratch.d_logits.ptr(), 1, &[(cfg, seed)], self.scratch.d_argmax.ptr())?;
            let mut id_bytes = [0u8; 4];
            self.scratch.d_argmax.read(0, &mut id_bytes)?;
            last_pred = i32::from_le_bytes(id_bytes) as u32;
        }
        Ok(last_pred)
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
        // Populate MTP KV during priming whenever MTP is loaded so `/v1/decisions`
        // shares the exact same cache pool as speculative chat requests (zero mode split!).
        let want_mtp = self.has_mtp;
        let hit = self.restore_prefix_or_reset(prefix, want_mtp)?;
        let suffix = &prefix[hit..];
        let keep_mtp = want_mtp && self.mtp_is_synced();
        if !suffix.is_empty() {
            // Interior (periodic) anchors on a shared decision prefix would only evict chat
            // anchors from the bounded pool.
            let prev = self.suppress_interior_anchors.swap(true, Ordering::Relaxed);
            let res = self.prefill(suffix, keep_mtp);
            self.suppress_interior_anchors.store(prev, Ordering::Relaxed);
            let _ = res?;
            if ephemeral {
                let _ = self.save_prefix_ckpt_ephemeral(keep_mtp);
            } else {
                let _ = self.save_prefix_ckpt_kind(keep_mtp, prefix_cache::AnchorKind::PromptEnd, true);
            }
        }
        Ok(hit)
    }

    pub fn eval_local_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        ensure!(!ids.is_empty(), "empty prompt");
        let want_mtp = self.has_mtp;
        let hit = self.restore_prefix_or_reset(ids, want_mtp)?;
        let suffix = &ids[hit..];
        let keep_mtp = want_mtp && self.mtp_is_synced();
        if !suffix.is_empty() {
            // Suppress mid-prefill anchor creation on ephemeral decision question suffixes: the
            // `prompt_hints` take drops hint-derived targets and the flag drops the periodic
            // interiors that `plan_prefill_anchors` would otherwise still emit.
            let saved_hints = std::mem::take(&mut self.prompt_hints);
            let prev = self.suppress_interior_anchors.swap(true, Ordering::Relaxed);
            let res = self.prefill(suffix, keep_mtp);
            self.suppress_interior_anchors.store(prev, Ordering::Relaxed);
            self.prompt_hints = saved_hints;
            res?;
        }
        let logits = self.read_local_logits()?;
        Ok((logits, hit))
    }

    /// Evaluates `prefix` once, then packs independent `suffixes` into shared trunk passes while
    /// keeping `[0..prefix.len())` KV + GDN + conv + PLE-conv + QSA-indexer state strictly read-only.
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
                let (logits, hit) = this.eval_local_logits(&full)?;
                total_cached += hit;
                out.push(logits);
            }
            Ok((out, total_cached))
        };
        if self.pp.pp_stages > 1
            || self.full_cfg.head_dim != 256
            || self.full_cfg.d_state != 128
            || !self.sm.has_imma_s8()
            || self.mrope_delta != 0
            || prefix.is_empty()
            || suffixes.len() == 1
        {
            return seq_fallback(self);
        }
        let pos0 = prefix.len();
        for suf in suffixes {
            ensure!(
                pos0 + suf.len() <= self.ctx_cap,
                "prompt len {} exceeds ctx {}",
                pos0 + suf.len(),
                self.ctx_cap
            );
        }
        let dense_qsa_lim = ((self.full_cfg.idx_top_k / self.full_cfg.idx_kpool.max(1)) as usize).saturating_mul(4);
        let max_frame_u32 = self.scratch.d_frame.len() / 4;
        let max_segs = 128usize.min(max_frame_u32.saturating_sub(4) / 3).max(1);
        let frame_tok_cap = max_frame_u32.saturating_sub(4 + 2 * max_segs);
        let eff_cap = self.chunk.min(self.ctx_cap.saturating_sub(pos0)).min(frame_tok_cap);
        if eff_cap < 2 || pos0 >= dense_qsa_lim {
            return seq_fallback(self);
        }

        // 1. Prime `prefix` once into `[0..pos0)` (reusing exact live/cached prefix when available).
        let exact_live = self.tok_hist.len() == pos0 && self.tok_hist.as_slice() == prefix;
        let prefix_hit = if exact_live {
            pos0
        } else {
            let hit = self.restore_prefix_or_reset_ex(prefix, false, true)?;
            if hit < pos0 {
                let saved_hints = std::mem::take(&mut self.prompt_hints);
                let prev = self.suppress_interior_anchors.swap(true, Ordering::Relaxed);
                let res = self.prefill(&prefix[hit..], false);
                self.suppress_interior_anchors.store(prev, Ordering::Relaxed);
                self.prompt_hints = saved_hints;
                let _ = res?;
                let _ = self.save_prefix_ckpt_ephemeral(false);
            }
            hit
        };
        self.tok_hist.truncate(pos0);
        self.prefix_index.record_live_written(0, &self.tok_hist, self.mtp_is_synced());

        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut pending: Vec<usize> = Vec::with_capacity(suffixes.len());
        let mut oversized: Vec<usize> = Vec::new();
        for (i, suf) in suffixes.iter().enumerate() {
            if suf.len() > eff_cap || pos0 + suf.len() > dense_qsa_lim {
                oversized.push(i);
            } else {
                pending.push(i);
            }
        }
        let mut total_cached = prefix_hit + pending.len().saturating_sub(1) * pos0;
        let hc_dim = self.full_cfg.hc_dim() as usize;
        let prev_need = self.full_cfg.ple_ngram_size.saturating_sub(1) as usize;
        let full_heads = self.full_cfg.ple_n_heads as usize;
        let prefix_tail: Vec<u32> = prefix[pos0.saturating_sub(prev_need)..pos0].to_vec();

        self.ctx.bind()?;
        let mut cursor = 0usize;
        while cursor < pending.len() {
            let mut batch: Vec<usize> = Vec::new();
            let mut sub_n = 0usize;
            while cursor < pending.len() && batch.len() < max_segs {
                let idx = pending[cursor];
                let len = suffixes[idx].len();
                if sub_n + len > eff_cap {
                    break;
                }
                batch.push(idx);
                sub_n += len;
                cursor += 1;
            }
            if batch.len() == 1 {
                let idx = batch[0];
                let mut full = Vec::with_capacity(pos0 + suffixes[idx].len());
                full.extend_from_slice(prefix);
                full.extend_from_slice(suffixes[idx]);
                let (logits, _) = self.eval_local_logits(&full)?;
                results[idx] = Some(logits);
                continue;
            }
            let mut packed_toks = Vec::with_capacity(sub_n);
            let mut segs: Vec<(usize, usize)> = Vec::with_capacity(batch.len());
            let mut max_seg_len = 0usize;
            for &idx in &batch {
                let off = packed_toks.len();
                let suf = suffixes[idx];
                packed_toks.extend_from_slice(suf);
                segs.push((off, suf.len()));
                max_seg_len = max_seg_len.max(suf.len());
            }

            // Stage token IDs + segmented frame `[pos0, live_slot, stab, 16, rope_pos..., (off, len)...]`
            if self.stage_dma_pending {
                self.ev_stage_dma.synchronize()?;
                self.stage_dma_pending = false;
            }
            {
                let dst = bytemuck::cast_slice_mut::<u8, i32>(&mut self.scratch.h_tokens.as_mut_slice()[..sub_n * 4]);
                for (i, &t) in packed_toks.iter().enumerate() {
                    dst[i] = t as i32;
                }
                unsafe {
                    self.scratch.d_tokens.write_from_ptr_async(0, self.scratch.h_tokens.as_ptr(), sub_n * 4, &self.stream)?;
                }
            }
            {
                let stab = 4 + sub_n;
                let mut fr = Vec::with_capacity(stab + 2 * segs.len());
                fr.push(pos0 as u32);
                fr.push(self.live_slot as u32);
                fr.push(stab as u32);
                fr.push(16u32); // seg_mode bit 4
                for &(_off, len) in &segs {
                    for lt in 0..len {
                        fr.push((pos0 + lt) as u32);
                    }
                }
                for &(off, len) in &segs {
                    fr.push(off as u32);
                    fr.push(len as u32);
                }
                self.scratch.d_frame.write(0, bytemuck::cast_slice(&fr))?;
            }

            // Stage per-segment PLE n-gram rows (each segment restarts from `prefix_tail`!)
            if let Some(ref ple) = self.ple {
                self.scratch.tmp_ple_rows.resize(sub_n * full_heads, 0);
                for &(off, len) in &segs {
                    let mut ring = [0u32; 16];
                    let mut rlen = prefix_tail.len().min(ring.len());
                    ring[..rlen].copy_from_slice(&prefix_tail[prefix_tail.len() - rlen..]);
                    for lt in 0..len {
                        let mi = off + lt;
                        let tok = packed_toks[mi];
                        self.full_cfg.ple_row_indices_into(
                            tok,
                            &ring[..rlen],
                            &mut self.scratch.tmp_ple_rows[mi * full_heads..(mi + 1) * full_heads],
                        );
                        if prev_need > 0 {
                            if rlen < prev_need.min(ring.len()) {
                                ring[rlen] = tok;
                                rlen += 1;
                            } else if rlen > 0 {
                                ring.copy_within(1..rlen, 0);
                                ring[rlen - 1] = tok;
                            }
                        }
                    }
                }
                let all_rows = &self.scratch.tmp_ple_rows[..sub_n * full_heads];
                match ple {
                    CudaPleStore::VramSharded { head_start, local_heads, .. } => {
                        let n_loc = sub_n * *local_heads;
                        let dst = bytemuck::cast_slice_mut::<u8, i32>(&mut self.scratch.h_ple_rows.as_mut_slice()[..n_loc * 4]);
                        for mi in 0..sub_n {
                            let base = mi * full_heads + *head_start;
                            for h_i in 0..*local_heads {
                                dst[mi * *local_heads + h_i] = all_rows[base + h_i] as i32;
                            }
                        }
                        unsafe {
                            self.scratch.d_ple_rows.write_from_ptr_async(0, self.scratch.h_ple_rows.as_ptr(), n_loc * 4, &self.stream)?;
                        }
                    }
                    CudaPleStore::HostMmap { table } => {
                        let pe_dim = self.full_cfg.ple_emb_dim() as usize;
                        let n_bytes = sub_n * pe_dim * 2;
                        let dst = bytemuck::cast_slice_mut::<u8, u16>(&mut self.scratch.h_ple_bf16.as_mut_slice()[..n_bytes]);
                        table.gather_into_bf16(all_rows, dst)?;
                        unsafe {
                            self.scratch.d_ple_emb_bf16.write_from_ptr_async(0, self.scratch.h_ple_bf16.as_ptr(), n_bytes, &self.stream)?;
                        }
                    }
                    CudaPleStore::HostPread { table } => {
                        let pe_dim = self.full_cfg.ple_emb_dim() as usize;
                        let n_bytes = sub_n * pe_dim * 2;
                        let dst = bytemuck::cast_slice_mut::<u8, u16>(&mut self.scratch.h_ple_bf16.as_mut_slice()[..n_bytes]);
                        table.lock().unwrap().gather_into_bf16(all_rows, dst)?;
                        unsafe {
                            self.scratch.d_ple_emb_bf16.write_from_ptr_async(0, self.scratch.h_ple_bf16.as_ptr(), n_bytes, &self.stream)?;
                        }
                    }
                }
            }
            self.ev_stage_dma.record(&self.stream)?;
            self.stage_dma_pending = true;

            // Run trunk in read-only segmented mode
            let sp = self.single_slot_ptrs();
            if let Some(ep) = &self.tp_ep {
                ep.launch_begin_step(&self.kernels, &self.stream)?;
            }
            self.launch_stage_entry(sub_n, false, false)?;
            for (il, blk) in self.weights.blocks.iter().enumerate() {
                let kv_layer = match &blk.mixer {
                    DevMixer::Qsa { qsa_idx, .. } => *qsa_idx as usize,
                    _ => 0,
                };
                self.launch_block_timed(
                    il,
                    blk,
                    sub_n,
                    self.scratch.d_res_hc.ptr(),
                    self.scratch.d_frame.ptr(),
                    &self.local_cfg,
                    sp.kv,
                    kv_layer,
                    false,
                    self.tp_ep.is_some(),
                    false,
                    0,
                    None,
                    false,
                    false,
                    &sp,
                    None,
                    None,
                    Some((segs.len(), max_seg_len)),
                )?;
            }

            // Compute logits for each segment's final token row
            for (s, &idx) in batch.iter().enumerate() {
                let (off, len) = segs[s];
                let tail_row = off + len - 1;
                let res_tail_ptr = self.scratch.d_res_hc.ptr() + (tail_row * hc_dim * 4) as u64;
                self.launch_output_logits(res_tail_ptr)?;
                self.stream.synchronize()?;
                results[idx] = Some(self.read_local_logits()?);
            }
        }
        for idx in oversized {
            let mut full = Vec::with_capacity(pos0 + suffixes[idx].len());
            full.extend_from_slice(prefix);
            full.extend_from_slice(suffixes[idx]);
            let (logits, hit) = self.eval_local_logits(&full)?;
            total_cached += hit;
            results[idx] = Some(logits);
        }
        Ok((results.into_iter().map(|r| r.unwrap()).collect(), total_cached))
    }

    /// Multimodal chunked prefill for Qwen4-35B-A3B / Qwen3.8-Flash-Next with spliced HC embeddings,
    /// `ple_image_token_id` PLE lookups, and exact 3D interleaved M-RoPE (`sections = [11, 11, 10, 0]`).
    pub fn prefill_mm(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<(u32, usize)> {
        let e = self.full_cfg.n_embd as usize;
        let hc = self.full_cfg.hc_mult as i32;
        let img_ple_tok = self.full_cfg.ple_image_token_id;

        let mut all_ple_toks: Vec<u32> = Vec::new();
        let mut all_mrope: Vec<(u32, u32, u32)> = Vec::new();
        let mut img_spans: Vec<(usize, &model::vision::EncodedImage)> = Vec::new();
        let mut rpos = 0u32;
        for seg in segs {
            match seg {
                model::vision::InputSegment::Text(ids) => {
                    for &tok in *ids {
                        all_ple_toks.push(tok);
                        all_mrope.push((rpos, rpos, rpos));
                        rpos += 1;
                    }
                }
                model::vision::InputSegment::Image(img) => {
                    ensure!(
                        img.embds.len() == img.n_tokens * e,
                        "qwen4 image embd dim mismatch: {} vs {}*{e}",
                        img.embds.len(),
                        img.n_tokens
                    );
                    let start = all_ple_toks.len();
                    img_spans.push((start, *img));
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
        ensure!(total > 0, "empty multimodal prompt");
        ensure!(total <= self.ctx_cap, "multimodal prompt len {total} exceeds ctx {}", self.ctx_cap);

        self.reset()?;
        self.ctx.bind()?;
        let _ple_bulk = self.launch_async_ple_prefill(&all_ple_toks, 0, &[])?;
        let skip_ple = _ple_bulk.is_some();

        let mut off = 0usize;
        let mut last_pred = 0u32;
        while off < total {
            let take = (total - off).min(self.chunk);
            let slice = &all_ple_toks[off..off + take];
            let is_last = off + take == total;

            // 1. Stage PLE + tokens (sets d_tokens = slice with ple_image_token_id at image positions)
            self.stage_trunk_inputs_ex(slice, off, false, skip_ple)?;

            // 2. Overwrite d_frame with per-token 3D M-RoPE table `[pos0, live, n_slots, 0x80000000, 2, 0, 0, 0, t0, y0, x0, ...]`
            if self.stage_dma_pending {
                self.ev_stage_dma.synchronize()?;
                self.stage_dma_pending = false;
            }
            let n_u32 = 8 + take * 3;
            {
                let dst = bytemuck::cast_slice_mut::<u8, u32>(&mut self.scratch.h_frame.as_mut_slice()[..n_u32 * 4]);
                dst[0] = off as u32;
                dst[1] = self.live_slot as u32;
                dst[2] = self.n_state_slots as u32;
                dst[3] = 0x8000_0000u32;
                dst[4] = 2u32;
                dst[5] = 0u32;
                dst[6] = 0u32;
                dst[7] = 0u32;
                for mi in 0..take {
                    let (pt, py, px) = all_mrope[off + mi];
                    dst[8 + mi * 3] = pt;
                    dst[8 + mi * 3 + 1] = py;
                    dst[8 + mi * 3 + 2] = px;
                }
                unsafe {
                    self.scratch.d_frame.write_from_ptr_async(0, self.scratch.h_frame.as_ptr(), n_u32 * 4, &self.stream)?;
                }
            }

            // 3. On Stage 0: embed text rows into res_hc, then splice image rows via d_cur_f32 + q4_embed_broadcast_hc(flags=1)!
            if self.pp.is_first() {
                let mut emb = Q4HcArgs {
                    tokens: self.scratch.d_tokens.ptr(),
                    embed_w: self.weights.embed_w.ptr(),
                    res_hc: self.scratch.d_res_hc.ptr(),
                    m: take as i32,
                    n_embd: e as i32,
                    hc,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("q4_embed_broadcast_hc", &self.lcfg([take as u32, 1, 1], [256, 1, 1], &self.stream, take), &mut emb)?;
                }
                for &(s0, img) in &img_spans {
                    let s1 = s0 + img.n_tokens;
                    let lo = s0.max(off);
                    let hi = s1.min(off + take);
                    if lo < hi {
                        let n_img = hi - lo;
                        let src_lo = (lo - s0) * e;
                        let src_hi = (hi - s0) * e;
                        self.stream.synchronize()?;
                        self.scratch.d_cur_f32.write(0, bytemuck::cast_slice(&img.embds[src_lo..src_hi]))?;
                        let mut ov = Q4HcArgs {
                            res_hc: self.scratch.d_res_hc.ptr(),
                            out_f32: self.scratch.d_cur_f32.ptr(),
                            m: n_img as i32,
                            n_embd: e as i32,
                            hc,
                            stride: (lo - off) as i32,
                            flags: 1,
                            ..Default::default()
                        };
                        unsafe {
                            self.kernels.launch("q4_embed_broadcast_hc", &LaunchConfig::new([n_img as u32, 1, 1], [256, 1, 1], &self.stream), &mut ov)?;
                        }
                    }
                }
            }

            // 4. Run full trunk (skipping duplicate embed on Stage 0)
            self.launch_trunk_body_inner(take, usize::from(is_last), self.pp.pp_stages > 1, skip_ple, true)?;
            self.stream.synchronize()?;
            if is_last && skip_ple {
                self.ple_stream.synchronize()?;
            }
            self.stage_dma_pending = false;
            self.tok_hist.extend_from_slice(slice);
            off += take;
            if is_last && self.pp.is_last() {
                let mut id_bytes = [0u8; 4];
                self.scratch.d_argmax.read(0, &mut id_bytes)?;
                last_pred = i32::from_le_bytes(id_bytes) as u32;
            }
        }
        self.prefix_index.on_live_reset();
        self.mrope_delta = total as i32 - rpos as i32;
        Ok((last_pred, total))
    }

    pub fn eval_local_logits_mm(&mut self, segs: &[model::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        let _ = self.prefill_mm(segs)?;
        let logits = self.read_local_logits()?;
        Ok((logits, 0))
    }

    pub fn generate_stream_mm(
        &mut self,
        segs: &[model::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let mut stats = CudaSpecStats::default();
        let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
        let mut rng = sample.map(|(_, seed)| seed).unwrap_or(1);
        let mut pp = model::sample::PresencePenalty::new(
            sample.map_or(0.0, |(sc, _)| sc.presence_penalty),
            self.weights.local_vocab,
        );

        let t0 = std::time::Instant::now();
        let (mut next_tok, _total) = self.prefill_mm(segs)?;
        let mut logits = Vec::new();
        if !greedy {
            logits = self.read_local_logits()?;
            next_tok = crate::runner::sample_host_logits_with_presence(&mut logits, sample.unwrap().0, &mut rng, &pp);
        }
        pp.record(next_tok);
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.tok_hist.len();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            next_tok = if greedy {
                self.step_m1(next_tok, pos)?
            } else {
                self.advance_sampled(next_tok, pos, None)?;
                self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
                crate::runner::sample_host_logits_with_presence(&mut logits, sample.unwrap().0, &mut rng, &pp)
            };
            pp.record(next_tok);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
        }
        Ok(stats)
    }

    /// Position-seeded full-vocabulary on-GPU row sampler (`ink2_sample_rows_f32`) for `TP=1, PP=1`.
    fn sample_logits_rows_gpu(
        &self,
        logits_ptr: u64,
        out_tok_buf: &DeviceBuffer,
        m: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
    ) -> Result<Vec<u32>> {
        ensure!((1..=16).contains(&m), "sample_logits_rows_gpu m={m} out of 1..=16");
        let row = [cfg.temp, cfg.top_p, cfg.min_p, crate::host::clamp_gpu_sample_top_k_f32(cfg.top_k)];
        let mut params = [[0.0f32; 4]; 16];
        let mut seeds = [0u64; 16];
        for j in 0..m {
            params[j] = row;
            seeds[j] = crate::host::inkling_sample_seed(base_seed, start_out_idx + j);
        }
        self.scratch.d_row_sample_temps.write_async(0, bytemuck::cast_slice(&params[..m]), &self.stream)?;
        self.scratch.d_row_sample_seeds.write_async(0, bytemuck::cast_slice(&seeds[..m]), &self.stream)?;
        let mut sa = Ink2VocabRedArgs {
            logits: logits_ptr,
            draft_logits: 0,
            anchor_tok: 0,
            part_vals: 0,
            part_idxs: 0,
            out_tok: out_tok_buf.ptr(),
            temp_ptr: self.scratch.d_row_sample_temps.ptr(),
            rng_ptr: self.scratch.d_row_sample_seeds.ptr(),
            rows: m as i32,
            vocab_size: self.weights.local_vocab as i32,
            unpadded_vocab: self.full_cfg.vocab_size as i32,
            num_parts: 0,
        };
        let compact = self.tp1_sample_compact.as_ref().filter(|_| {
            m <= 8 // M=16 was not performance-validated; keep its original sampler.
                && self.weights.vocab_offset == 0
                && tp1_sample_compact_geometry(
                    self.sm,
                    self.tp_ep.is_none(),
                    self.pp.pp_stages,
                    self.full_cfg.vocab_size as usize,
                    self.weights.local_vocab,
                )
                && tp1_sample_compact_config(cfg)
        });
        let mut sampler = "ink2_sample_rows_f32";
        if let Some(buffers) = compact {
            let mut args = crate::params::AsrOpArgs {
                b0: logits_ptr,
                b1: buffers.partial.ptr(),
                b2: buffers.flags.ptr(),
                a0: self.weights.local_vocab as u32,
                a2: self.full_cfg.vocab_size as u32,
                a4: cfg.top_k as u32,
                ..Default::default()
            };
            unsafe {
                self.kernels.launch(
                    "tp_vocab_top64_warp_checked",
                    &LaunchConfig::new([64, m as u32, 1], [256, 1, 1], &self.stream),
                    &mut args,
                )?;
                args.b0 = buffers.partial.ptr();
                args.b1 = buffers.packet.ptr();
                args.b2 = 0;
                args.a0 = 4096;
                args.a3 = 1;
                self.kernels.launch(
                    "tp_vocab_top64_warp",
                    &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &self.stream),
                    &mut args,
                )?;
            }
            // Compact-entrypoint-only meanings; preserve full logits for fallback.
            sa.part_vals = buffers.packet.ptr();
            sa.part_idxs = buffers.flags.ptr();
            sa.num_parts = cfg.top_k as i32;
            sampler = "ink2_sample_rows_compact_f32";
        }
        unsafe {
            self.kernels.launch(
                sampler,
                &LaunchConfig::new([m as u32, 1, 1], [256, 1, 1], &self.stream),
                &mut sa,
            )?;
        }
        self.stream.synchronize()?;
        let mut out_i32 = vec![0i32; m];
        out_tok_buf.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        Ok(out_i32.into_iter().map(|v| v as u32).collect())
    }

    fn prefill_row_sampled(&mut self, prompt: &[u32], with_mtp: bool, cfg: &CudaSampleCfg, base_seed: u64) -> Result<u32> {
        let _ = self.prefill(prompt, with_mtp)?;
        let head = self.weights.head.as_ref().context("output head missing on last stage")?;
        if head.w_output.is_q6kp() || head.w_output.is_q8p() {
            head.w_output.launch_prequant(
                &self.kernels,
                &self.stream,
                self.scratch.d_cur_bf16.ptr(),
                self.scratch.d_cur_q8.ptr(),
                self.scratch.d_cur_ds.ptr(),
                self.scratch.d_logits.ptr(),
                1,
                1,
                0.0,
                0,
            )?;
        }
        let drawn = self.sample_logits_rows_gpu(
            self.scratch.d_logits.ptr(),
            &self.scratch.d_argmax,
            1,
            cfg,
            base_seed,
            0,
        )?;
        Ok(drawn[0])
    }

    fn step_m1_row_sampled(
        &mut self,
        tok: u32,
        pos: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        out_idx: usize,
    ) -> Result<u32> {
        self.advance_sampled(tok, pos, None)?;
        let drawn = self.sample_logits_rows_gpu(
            self.scratch.d_logits.ptr(),
            &self.scratch.d_argmax,
            1,
            cfg,
            base_seed,
            out_idx,
        )?;
        Ok(drawn[0])
    }

    fn launch_trunk_body_logits_batch(&self, m: usize) -> Result<()> {
        self.launch_trunk_body(m, 0)?;
        let head = self.weights.head.as_ref().context("output head missing on last stage")?;
        self.launch_hc_mix(
            m,
            self.scratch.d_res_hc.ptr(),
            head.out_hc_norm.ptr(),
            &head.w_out_hc_down,
            &head.w_out_hc_up,
            false,
            false,
            false,
            Self::linear_needs_bf16_x(&head.w_output),
        )?;
        head.w_output.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            self.scratch.d_logits.ptr(),
            m,
            1,
            0.0,
            0,
        )
    }

    fn step_batch_row_sampled(
        &mut self,
        tokens: &[u32],
        pos0: usize,
        cfg: &CudaSampleCfg,
        base_seed: u64,
        start_out_idx: usize,
    ) -> Result<Vec<u32>> {
        let m = tokens.len();
        ensure!(
            m == self.batch_m
                || m == self.ext_m
                || (m == 2 && self.batch_m >= 2)
                || (m == 3 && self.batch_m >= 3)
                || (m == 4 && self.can_m4),
            "step_batch_row_sampled expected {}, 2, 3, 4, or {} tokens, got {}",
            self.batch_m,
            self.ext_m,
            m
        );
        ensure!(pos0 + m <= self.ctx_cap, "pos0+m {} exceeds ctx {}", pos0 + m, self.ctx_cap);
        self.ctx.bind()?;
        self.stage_trunk_inputs(tokens, pos0, true)?;
        let use_graph = !env_flag("QWEN4_NO_GRAPH") && self.moe_stream.is_none() && m < self.graph_row_sample_logits.len();
        if use_graph {
            let bit = 1u32 << m;
            if let Some(exec) = self.graph_row_sample_logits[m].as_ref() {
                exec.launch(&self.stream)?;
            } else if (self.row_sample_logits_warmed_mask & bit) == 0 {
                self.launch_trunk_body_logits_batch(m)?;
                self.row_sample_logits_warmed_mask |= bit;
            } else {
                self.graph_row_sample_logits[m] = try_capture_graph(&self.stream, || self.launch_trunk_body_logits_batch(m))?;
            }
        } else {
            self.launch_trunk_body_logits_batch(m)?;
        }
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        self.sample_logits_rows_gpu(
            self.scratch.d_logits.ptr(),
            &self.scratch.d_argmax,
            m,
            cfg,
            base_seed,
            start_out_idx,
        )
    }

    /// Plain autoregressive streaming decode (greedy or sampled on `TP=1`; greedy on `TP=2` or coordinated externally).
    pub fn generate_stream(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let mut stats = CudaSpecStats::default();
        let greedy = sample.map(|(sc, _)| sc.is_greedy()).unwrap_or(true);
        if let Some((sc, seed)) = sample {
            if !greedy && can_gpu_row_sample(self.tp_ep.is_none(), self.pp.pp_stages, sc) {
                let t0 = std::time::Instant::now();
                let with_mtp = self.has_mtp && self.mtp_is_synced();
                let mut next_tok = self.prefill_row_sampled(prompt, with_mtp, sc, seed)?;
                let prompt_end_len = self.tok_hist.len();
                let _ = self.save_prefix_ckpt_kind(with_mtp, prefix_cache::AnchorKind::PromptEnd, true);
                stats.prefill_secs = t0.elapsed().as_secs_f64();

                let mut pos = self.tok_hist.len();
                for i in 0..max_new {
                    if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx_cap {
                        break;
                    }
                    let tv = std::time::Instant::now();
                    next_tok = self.step_m1_row_sampled(next_tok, pos, sc, seed, i + 1)?;
                    stats.verify_secs += tv.elapsed().as_secs_f64();
                    stats.rounds += 1;
                    pos += 1;
                }
                if self.tok_hist.len() > prompt_end_len {
                    let _ = self.save_prefix_ckpt_kind(false, prefix_cache::AnchorKind::GenEnd, true);
                }
                return Ok(stats);
            }
            if !greedy && Self::can_gpu_sample(sc) {
                return self.generate_stream_sampled_gpu(prompt, max_new, sc, seed, sink);
            }
        }
        let mut rng = sample.map(|(_, seed)| seed).unwrap_or(1);
        let mut pp = model::sample::PresencePenalty::new(
            sample.map_or(0.0, |(sc, _)| sc.presence_penalty),
            self.weights.local_vocab,
        );

        let t0 = std::time::Instant::now();
        let with_mtp = self.has_mtp && self.mtp_is_synced();
        let mut next_tok = self.prefill(prompt, with_mtp)?;
        let mut logits = Vec::new();
        if !greedy {
            logits = self.read_local_logits()?;
            next_tok = crate::runner::sample_host_logits_with_presence(&mut logits, sample.unwrap().0, &mut rng, &pp);
        }
        pp.record(next_tok);
        let prompt_end_len = self.tok_hist.len();
        let _ = self.save_prefix_ckpt_kind(with_mtp, prefix_cache::AnchorKind::PromptEnd, true);
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        let mut pos = self.tok_hist.len();
        for i in 0..max_new {
            if !sink(next_tok) || i + 1 >= max_new || pos >= self.ctx_cap {
                break;
            }
            let tv = std::time::Instant::now();
            next_tok = if greedy {
                self.step_m1(next_tok, pos)?
            } else {
                self.advance_sampled(next_tok, pos, None)?;
                self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut logits))?;
                crate::runner::sample_host_logits_with_presence(&mut logits, sample.unwrap().0, &mut rng, &pp)
            };
            pp.record(next_tok);
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            pos += 1;
        }
        if self.tok_hist.len() > prompt_end_len {
            let _ = self.save_prefix_ckpt_kind(false, prefix_cache::AnchorKind::GenEnd, true);
        }
        Ok(stats)
    }

    fn verify_dflash(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>> {
        self.verify_dflash_ex(toks, pos0, None)
    }

    fn launch_output_logits_dflash(&self, m: usize, res_ptr: u64) -> Result<()> {
        let head = self.weights.head.as_ref().context("output head missing on last stage")?;
        let use_df_head = self.dflash.is_some() && (m > self.ext_m.max(4) || (m > 1 && self.batch_m <= 1));
        let logits_ptr = if use_df_head {
            self.dflash.as_ref().unwrap().d_logits.ptr()
        } else {
            self.scratch.d_logits.ptr()
        };
        let w_out = if self.tp_ep.is_some() {
            &head.w_output
        } else {
            self.dflash
                .as_ref()
                .and_then(|df| df.dflash_w_out.as_ref())
                .unwrap_or(&head.w_output)
        };
        self.launch_hc_mix(
            m,
            res_ptr,
            head.out_hc_norm.ptr(),
            &head.w_out_hc_down,
            &head.w_out_hc_up,
            false,
            false,
            false,
            Self::linear_needs_bf16_x(w_out),
        )?;
        w_out.launch_prequant(
            &self.kernels,
            &self.stream,
            self.scratch.d_cur_bf16.ptr(),
            self.scratch.d_cur_q8.ptr(),
            self.scratch.d_cur_ds.ptr(),
            logits_ptr,
            m,
            1,
            0.0,
            0,
        )
    }

    /// Verify a DFlash-2 block and return dense logits or exact local top-k candidates
    /// for the host sampler (local TP=2/4 only; effective top-k is at most 64).
    fn verify_dflash_local_logits(&mut self, toks: &[u32], pos0: usize, sample: &CudaSampleCfg) -> Result<TpSampleLogits> {
        let m = toks.len();
        let max_b = self.dflash.as_ref().context("DFlash not attached")?.max_b;
        ensure!((2..=max_b).contains(&m), "verify_dflash_local_logits m={m} out of 2..={max_b}");
        ensure!(pos0 + m <= self.ctx_cap, "verify_dflash_local_logits exceeds ctx_cap");
        self.ctx.bind()?;
        self.stage_trunk_inputs_ex(toks, pos0, false, false)?;
        {
            let flag = if self.mrope_delta == 0 { 2u32 } else { 2u32 | 0x8000_0000u32 };
            let rpos = (pos0 as i32 - self.mrope_delta).max(0) as u32;
            let frame = if self.mrope_delta == 0 {
                [pos0 as u32, self.live_slot as u32, self.n_state_slots as u32, flag, 0u32, 0u32, 0u32, 0u32]
            } else {
                [pos0 as u32, self.live_slot as u32, self.n_state_slots as u32, flag, 1u32, rpos, 0u32, 0u32]
            };
            self.scratch.h_frame.as_mut_slice()[..32].copy_from_slice(bytemuck::cast_slice(&frame));
            unsafe {
                self.scratch.d_frame.write_from_ptr_async(0, self.scratch.h_frame.as_ptr(), 32, &self.stream)?;
            }
        }
        let cap_taps = self.has_dflash();
        let use_graph = !env_flag("QWEN4_NO_GRAPH") && self.moe_stream.is_none() && self.pp.pp_stages == 1 && m < 32;
        let res_ptr = self.scratch.d_res_hc.ptr();
        if use_graph {
            let bit = 1u32 << m;
            let warmed = (self.dflash.as_ref().unwrap().verify_sample_warmed_mask & bit) != 0;
            if let Some(ge) = self.dflash.as_ref().unwrap().verify_sample_graphs.get(&m) {
                ge.launch(&self.stream)?;
            } else if !warmed {
                self.launch_trunk_body_dflash(m, 0, false, false, false, cap_taps, true, None)?;
                self.launch_output_logits_dflash(m, res_ptr)?;
                self.dflash.as_mut().unwrap().verify_sample_warmed_mask |= bit;
            } else if let Some(ge) = try_capture_graph(&self.stream, || {
                self.launch_trunk_body_dflash(m, 0, false, false, false, cap_taps, true, None)?;
                self.launch_output_logits_dflash(m, res_ptr)
            })? {
                self.dflash.as_mut().unwrap().verify_sample_graphs.insert(m, ge);
            }
        } else {
            self.launch_trunk_body_dflash(m, 0, false, false, false, cap_taps, true, None)?;
            self.launch_output_logits_dflash(m, res_ptr)?;
        }
        let use_df_head = m > self.ext_m.max(4) || (m > 1 && self.batch_m <= 1);
        let lv = self.weights.local_vocab;
        // sm_86 otherwise downloads every vocabulary logit on each sampled TP
        // verification round. Keep other architectures unchanged until measured.
        let compact = self.sm == Sm::Sm86 && crate::runner::env_default_on("LUNATIC_Q4_TP_SAMPLE_TOP64")
            && lv > 128 && lv <= 262144;
        if compact {
            if self.dflash.as_ref().unwrap().sample_candidates.is_none() {
                let partials = DeviceBuffer::alloc(&self.ctx, max_b * 64 * 128 * 4)?;
                let final_rows = DeviceBuffer::alloc(&self.ctx, max_b * 128 * 4)?;
                self.dflash.as_mut().unwrap().sample_candidates = Some((partials, final_rows));
            }
            let df = self.dflash.as_ref().unwrap();
            let (partial, output) = df.sample_candidates.as_ref().unwrap();
            let logits = if use_df_head { df.d_logits.ptr() } else { self.scratch.d_logits.ptr() };
            let mut args = crate::params::AsrOpArgs {
                b0: logits, b1: partial.ptr(), a0: lv as u32,
                a1: self.weights.vocab_offset as u32, a2: self.full_cfg.vocab_size as u32,
                // Every global top-k entry must belong to its rank's top-k.
                // Preserve the fixed packet layout and historical top_k=0 cap.
                a4: if crate::runner::env_default_on("LUNATIC_Q4_TP_SAMPLE_ADAPTIVE_K") {
                    if sample.top_k == 0 { 64 } else { sample.top_k.min(64) as u32 }
                } else { 64 },
                ..Default::default()
            };
            // Small k and tiny shards favor repeated maxima. Use warp queues
            // for the measured Ampere vocabulary regime; 0 disables, 1 forces.
            let warp = match std::env::var("LUNATIC_Q4_TP_SAMPLE_WARP").as_deref() {
                Ok("1") => true,
                Ok(_) => false,
                Err(_) => args.a4 >= 20 && lv >= 65536,
            };
            let kernel = if warp { "tp_vocab_top64_warp" } else { "tp_vocab_top64" };
            unsafe {
                self.kernels.launch(kernel, &LaunchConfig::new([64, m as u32, 1], [256, 1, 1], &self.stream), &mut args)?;
                args.b0 = partial.ptr();
                args.b1 = output.ptr();
                args.a0 = 4096;
                args.a3 = 1;
                self.kernels.launch(kernel, &LaunchConfig::new([1, m as u32, 1], [256, 1, 1], &self.stream), &mut args)?;
            }
        }
        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        if compact {
            let mut values = vec![0.0f32; m * 128];
            self.dflash.as_ref().unwrap().sample_candidates.as_ref().unwrap().1
                .read(0, bytemuck::cast_slice_mut(&mut values))?;
            // The historical CPU sampler uses total_cmp for sorting but `>` for
            // admission. Mixed signed zeros need its original ascending-ID scan.
            if values.chunks_exact(128).all(|row| !row[..64].contains(&0.0)) {
                return Ok(TpSampleLogits { values, compact_vocab: Some(lv) });
            }
        }
        let mut out = vec![0.0f32; m * lv];
        if use_df_head {
            self.dflash.as_ref().unwrap().d_logits.read(0, bytemuck::cast_slice_mut(&mut out))?;
        } else {
            self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut out))?;
        }
        Ok(TpSampleLogits { values: out, compact_vocab: None })
    }

    fn verify_dflash_ex(
        &mut self,
        toks: &[u32],
        pos0: usize,
        row_sample: Option<(&CudaSampleCfg, u64, usize)>,
    ) -> Result<Vec<u32>> {
        let m = toks.len();
        let max_b = self.dflash.as_ref().context("DFlash not attached")?.max_b;
        ensure!((2..=max_b).contains(&m), "verify_dflash m={m} out of 2..={max_b}");
        ensure!(pos0 + m <= self.ctx_cap, "verify_dflash exceeds ctx_cap");
        self.ctx.bind()?;
        self.stage_trunk_inputs_ex(toks, pos0, false, false)?;
        {
            let flag = if self.mrope_delta == 0 { 2u32 } else { 2u32 | 0x8000_0000u32 };
            let rpos = (pos0 as i32 - self.mrope_delta).max(0) as u32;
            let frame = if self.mrope_delta == 0 {
                [pos0 as u32, self.live_slot as u32, self.n_state_slots as u32, flag, 0u32, 0u32, 0u32, 0u32]
            } else {
                [pos0 as u32, self.live_slot as u32, self.n_state_slots as u32, flag, 1u32, rpos, 0u32, 0u32]
            };
            self.scratch.h_frame.as_mut_slice()[..32].copy_from_slice(bytemuck::cast_slice(&frame));
            unsafe {
                self.scratch.d_frame.write_from_ptr_async(0, self.scratch.h_frame.as_ptr(), 32, &self.stream)?;
            }
        }
        let cap_taps = self.has_dflash();
        let need_full_logits = row_sample.is_some()
            && self
                .weights
                .head
                .as_ref()
                .is_some_and(|h| h.w_output.is_q6kp() || h.w_output.is_q8p());
        let use_graph = !env_flag("QWEN4_NO_GRAPH") && self.moe_stream.is_none() && self.pp.pp_stages == 1 && m < 32;
        if need_full_logits {
            let res_ptr = self.scratch.d_res_hc.ptr();
            if use_graph {
                let bit = 1u32 << m;
                let warmed = (self.dflash.as_ref().unwrap().verify_sample_warmed_mask & bit) != 0;
                if let Some(ge) = self.dflash.as_ref().unwrap().verify_sample_graphs.get(&m) {
                    ge.launch(&self.stream)?;
                } else if !warmed {
                    self.launch_trunk_body_dflash(m, 0, false, false, false, cap_taps, true, None)?;
                    self.launch_output_logits_dflash(m, res_ptr)?;
                    self.dflash.as_mut().unwrap().verify_sample_warmed_mask |= bit;
                } else if let Some(ge) = try_capture_graph(&self.stream, || {
                    self.launch_trunk_body_dflash(m, 0, false, false, false, cap_taps, true, None)?;
                    self.launch_output_logits_dflash(m, res_ptr)
                })? {
                    self.dflash.as_mut().unwrap().verify_sample_graphs.insert(m, ge);
                }
            } else {
                self.launch_trunk_body_dflash(m, 0, false, false, false, cap_taps, true, None)?;
                self.launch_output_logits_dflash(m, res_ptr)?;
            }
        } else if use_graph {
            let bit = 1u32 << m;
            let warmed = (self.dflash.as_ref().unwrap().verify_warmed_mask & bit) != 0;
            if let Some(ge) = self.dflash.as_ref().unwrap().verify_graphs.get(&m) {
                ge.launch(&self.stream)?;
            } else if !warmed {
                self.launch_trunk_body_dflash(m, m, false, false, false, cap_taps, true, None)?;
                self.dflash.as_mut().unwrap().verify_warmed_mask |= bit;
            } else if let Some(ge) = try_capture_graph(&self.stream, || {
                self.launch_trunk_body_dflash(m, m, false, false, false, cap_taps, true, None)
            })? {
                self.dflash.as_mut().unwrap().verify_graphs.insert(m, ge);
            }
        } else {
            self.launch_trunk_body_dflash(m, m, false, false, false, cap_taps, true, None)?;
        }
        let use_df_head = m > self.ext_m.max(4) || (m > 1 && self.batch_m <= 1);
        if let Some((cfg, seed, start_out_idx)) = row_sample {
            self.stage_dma_pending = false;
            self.mtp_dma_pending = false;
            return if use_df_head {
                let df = self.dflash.as_ref().unwrap();
                self.sample_logits_rows_gpu(df.d_logits.ptr(), &df.d_argmax, m, cfg, seed, start_out_idx)
            } else {
                self.sample_logits_rows_gpu(self.scratch.d_logits.ptr(), &self.scratch.d_argmax, m, cfg, seed, start_out_idx)
            };
        }
        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        let mut out_i32 = vec![0i32; m];
        if use_df_head {
            let df = self.dflash.as_ref().unwrap();
            df.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        } else {
            self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        }
        Ok(out_i32.into_iter().map(|x| x as u32).collect())
    }

    /// Per-node input staging for tree verification: tokens, the 56-word tree frame, and each node's
    /// PLE n-gram rows computed from its own ancestor token path (not a chain ring).
    fn stage_trunk_inputs_tree(&mut self, tree: &TreeFrame, pos0: usize) -> Result<()> {
        let m = tree.len();
        ensure!((2..=16).contains(&m), "tree verify needs 2..=16 nodes (got {m})");
        self.stage_trunk_inputs_ex(&tree.tokens, pos0, false, true)?;
        if let Some(ref ple) = self.ple {
            let prev_need = self.full_cfg.ple_ngram_size.saturating_sub(1) as usize;
            let full_heads = self.full_cfg.ple_n_heads as usize;
            self.scratch.tmp_ple_rows.resize(m * full_heads, 0);
            let mut ring = [0u32; 16];
            let rlen = self.hist().len().min(prev_need);
            let hist = self.hist();
            ring[..rlen].copy_from_slice(&hist[hist.len() - rlen..]);
            for mi in 0..m {
                // Chronological (oldest first): prompt tail, then the node's ancestors nearest-last.
                let mut anc: Vec<u32> = Vec::with_capacity(prev_need);
                let mut cur = tree.parent[mi];
                while cur >= 0 && anc.len() < prev_need {
                    anc.push(tree.tokens[cur as usize]);
                    cur = tree.parent[cur as usize];
                }
                anc.reverse();
                let mut tail: Vec<u32> = Vec::with_capacity(prev_need);
                let need_hist = prev_need.saturating_sub(anc.len()).min(rlen);
                tail.extend_from_slice(&ring[rlen - need_hist..rlen]);
                tail.extend_from_slice(&anc);
                self.full_cfg.ple_row_indices_into(
                    tree.tokens[mi],
                    &tail,
                    &mut self.scratch.tmp_ple_rows[mi * full_heads..(mi + 1) * full_heads],
                );
            }
            let all_rows = &self.scratch.tmp_ple_rows[..m * full_heads];
            match ple {
                CudaPleStore::VramSharded { head_start, local_heads, .. } => {
                    let n_loc = m * *local_heads;
                    let dst = bytemuck::cast_slice_mut::<u8, i32>(&mut self.scratch.h_ple_rows.as_mut_slice()[..n_loc * 4]);
                    for mi in 0..m {
                        let base = mi * full_heads + *head_start;
                        for h_i in 0..*local_heads {
                            dst[mi * *local_heads + h_i] = all_rows[base + h_i] as i32;
                        }
                    }
                    unsafe {
                        self.scratch.d_ple_rows.write_from_ptr_async(0, self.scratch.h_ple_rows.as_ptr(), n_loc * 4, &self.stream)?;
                    }
                }
                CudaPleStore::HostMmap { table } => {
                    let t_io = std::time::Instant::now();
                    let pe_dim = self.full_cfg.ple_emb_dim() as usize;
                    let n_bytes = m * pe_dim * 2;
                    let dst = bytemuck::cast_slice_mut::<u8, u16>(&mut self.scratch.h_ple_bf16.as_mut_slice()[..n_bytes]);
                    table.gather_into_bf16(all_rows, dst)?;
                    self.ple_io_secs += t_io.elapsed().as_secs_f64();
                    unsafe {
                        self.scratch.d_ple_emb_bf16.write_from_ptr_async(0, self.scratch.h_ple_bf16.as_ptr(), n_bytes, &self.stream)?;
                    }
                }
                CudaPleStore::HostPread { table } => {
                    let t_io = std::time::Instant::now();
                    let pe_dim = self.full_cfg.ple_emb_dim() as usize;
                    let n_bytes = m * pe_dim * 2;
                    let dst = bytemuck::cast_slice_mut::<u8, u16>(&mut self.scratch.h_ple_bf16.as_mut_slice()[..n_bytes]);
                    table.lock().unwrap().gather_into_bf16(all_rows, dst)?;
                    self.ple_io_secs += t_io.elapsed().as_secs_f64();
                    unsafe {
                        self.scratch.d_ple_emb_bf16.write_from_ptr_async(0, self.scratch.h_ple_bf16.as_ptr(), n_bytes, &self.stream)?;
                    }
                }
            }
        }
        let mut fr = [0u32; 56];
        fr[0] = pos0 as u32;
        fr[1] = self.live_slot as u32;
        fr[2] = self.n_state_slots as u32;
        fr[3] = 2 | 8; // commit-ring bit kept for K/V staging parity; bit 3 = tree mode
        for i in 0..16 {
            fr[4 + i] = tree.parent[i] as u32;
            fr[20 + i] = if i < m { tree.depth[i] } else { 0 };
            fr[36 + i] = if i < m { tree.anc_mask[i] } else { 0 };
        }
        fr[52] = tree.save_mask;
        self.scratch.h_frame.as_mut_slice()[..224].copy_from_slice(bytemuck::cast_slice(&fr));
        unsafe {
            self.scratch.d_frame.write_from_ptr_async(0, self.scratch.h_frame.as_ptr(), 224, &self.stream)?;
        }
        self.ev_stage_dma.record(&self.stream)?;
        self.stage_dma_pending = true;
        Ok(())
    }

    fn ensure_tree_scratch(&mut self) -> Result<()> {
        if self.tree_scratch.is_none() {
            let nv = self.local_cfg.dt_rank as usize;
            let bytes = 16 * nv * 128 * 128 * 4;
            self.tree_scratch = Some(DeviceBuffer::alloc(&self.ctx, bytes)?);
        }
        if self.tree_replay.is_none() {
            let nv = self.local_cfg.dt_rank as usize;
            let ds = self.local_cfg.d_state as usize;
            let qkvz_row_bytes = (self.local_cfg.conv_dim() as usize + nv * ds) * 4;
            let ba_row_bytes = 2 * nv * 4;
            let n_gdn = self.n_gdn_local;
            let n_qsa = self.weights.blocks.iter().filter(|b| matches!(b.mixer, DevMixer::Qsa { .. })).count().max(1);
            let idx_hd = self.full_cfg.idx_head_dim as usize;
            let hc_dim = self.full_cfg.hc_dim() as usize;
            self.tree_replay = Some(TreeReplay {
                qkvz: DeviceBuffer::alloc(&self.ctx, n_gdn * 16 * qkvz_row_bytes)?,
                ba: DeviceBuffer::alloc(&self.ctx, n_gdn * 16 * ba_row_bytes)?,
                ple_norm: DeviceBuffer::alloc(&self.ctx, 16 * hc_dim * 4)?,
                idx_k: DeviceBuffer::alloc(&self.ctx, n_qsa * 16 * idx_hd * 4)?,
                path: DeviceBuffer::alloc(&self.ctx, 256)?,
                qkvz_row_bytes,
                ba_row_bytes,
            });
        }
        Ok(())
    }

    /// Number of QSA (full-attention) layers.
    pub fn num_qsa_layers(&self) -> usize {
        self.weights.blocks.iter().filter(|b| matches!(b.mixer, DevMixer::Qsa { .. })).count()
    }

    #[doc(hidden)]
    pub fn debug_live_slot(&self) -> usize {
        self.live_slot
    }

    /// Raw KV bytes of `layer` for positions `[0, n_pos)` of the live slot (tests).
    #[doc(hidden)]
    pub fn debug_read_kv_layer(&self, layer: usize, n_pos: usize) -> Result<Vec<u8>> {
        self.ctx.bind()?;
        let head_u32 = if self.kv_q8 { 68 } else { self.full_cfg.head_dim as usize / 2 };
        let tok_bytes = 2 * self.full_cfg.head_count_kv as usize * head_u32 * 4;
        let mut buf = vec![0u8; n_pos * tok_bytes];
        unsafe {
            crate::runtime::copy_dtoh_raw_async(buf.as_mut_ptr(), self.d_kv_cache.ptr() + (layer * self.ctx_cap * tok_bytes) as u64, buf.len(), &self.stream)?;
        }
        self.stream.synchronize()?;
        Ok(buf)
    }

    /// Commit an accepted tree path: compact KV, replay GDN/conv/PLE state in place along the path
    /// (`live_slot` is never advanced), repair the indexer raw keys / pool blocks, commit DFlash taps.
    pub fn commit_dflash_tree_path(&mut self, pos0: usize, path: &[usize], accepted_toks: &[u32]) -> Result<()> {
        let k = path.len();
        ensure!(k >= 1 && path[0] == 0, "invalid tree commit path");
        ensure!(path.windows(2).all(|w| w[0] < w[1]), "tree commit path must strictly increase");
        ensure!(accepted_toks.len() == k + 1 || (k == 1 && accepted_toks.len() == 2), "accepted tokens must be path + bonus");
        ensure!(pos0 + k <= self.ctx_cap, "tree commit exceeds ctx_cap");
        self.ctx.bind()?;
        self.ensure_tree_scratch()?;
        let e = self.full_cfg.n_embd as usize;
        let hc = self.full_cfg.hc_mult as usize;
        let hc_dim = self.full_cfg.hc_dim() as usize;
        let idx_hd = self.full_cfg.idx_head_dim as usize;
        let eps = self.full_cfg.rms_eps;
        let fp16_flag = if self.gdn_fp16 { 0x20000 } else { 0 };
        let mut path_i32 = [0i32; 16];
        for (r, &n) in path.iter().enumerate() {
            path_i32[r] = n as i32;
        }
        {
            let tr = self.tree_replay.as_ref().unwrap();
            tr.path.write(0, bytemuck::cast_slice(&path_i32))?;
        }
        let frame = [pos0 as u32, self.live_slot as u32, self.n_state_slots as u32, 0u32, 0u32, 0u32, 0u32, 0u32];
        self.scratch.h_frame.as_mut_slice()[..32].copy_from_slice(bytemuck::cast_slice(&frame));
        unsafe {
            self.scratch.d_frame.write_from_ptr_async(0, self.scratch.h_frame.as_ptr(), 32, &self.stream)?;
        }
        let need_compact = k > 1 && path.iter().enumerate().any(|(r, &n)| r != n);
        let n_qsa = self.num_qsa_layers() as i32;
        if need_compact {
            let tr = self.tree_replay.as_ref().unwrap();
            let mut qa = Q4QsaArgs {
                kv_cache: self.d_kv_cache.ptr(),
                frame: self.scratch.d_frame.ptr(),
                m: k as i32,
                layer: n_qsa,
                ctx: self.ctx_cap as i32,
                n_kv: self.full_cfg.head_count_kv as i32,
                split_k_and_flags: if self.kv_q8 { 0x10000 } else { 0 },
                row_slot: tr.path.ptr(),
                ..Default::default()
            };
            unsafe {
                self.kernels.launch("q4_qsa_commit_tree_kv", &LaunchConfig::new([n_qsa as u32, 1, 1], [256, 1, 1], &self.stream), &mut qa)?;
            }
        }
        // Indexer repair: re-store the kept nodes' raw keys at `pos0 + r` and rebuild completed pool blocks.
        if n_qsa > 0 && need_compact {
            let tr = self.tree_replay.as_ref().unwrap();
            let row = idx_hd * 4;
            for qi in 0..n_qsa as usize {
                for (r, &node) in path.iter().enumerate() {
                    copy_dtod_async(self.scratch.d_idx_k.ptr() + (r * row) as u64, tr.idx_k.ptr() + ((qi * 16 + node) * row) as u64, row, &self.stream)?;
                }
                let mut qa = Q4QsaArgs {
                    idx_k_in: self.scratch.d_idx_k.ptr(),
                    idx_raw: self.d_idx_raw.ptr(),
                    idx_pool: self.d_idx_pool.ptr(),
                    frame: self.scratch.d_frame.ptr(),
                    m: k as i32,
                    layer: qi as i32,
                    ctx: self.ctx_cap as i32,
                    split_k_and_flags: 0x20000,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("q4_qsa_idx_prep", &LaunchConfig::new([(self.full_cfg.idx_n_head + 1) as u32, 1, 1], [128, 1, 1], &self.stream), &mut qa)?;
                }
            }
        }
        // GDN + conv + PLE replay along the path, in place in the live ring bank.
        let tr = self.tree_replay.as_ref().unwrap();
        for blk in &self.weights.blocks {
            if let Some(ple_w) = &blk.ple {
                let row = hc_dim * 4;
                for (r, &node) in path.iter().enumerate() {
                    copy_dtod_async(self.scratch.d_ple_normed.ptr() + (r * row) as u64, tr.ple_norm.ptr() + (node * row) as u64, row, &self.stream)?;
                }
                let mut pa = Q4QscPleArgs {
                    ple_key: 0,
                    ple_val: 0,
                    res_hc: 0,
                    norms_cat: ple_w.norms_cat.ptr(),
                    conv_w: ple_w.conv_w.ptr(),
                    conv_state: self.d_ple_conv.ptr(),
                    gated: 0,
                    normed: self.scratch.d_ple_normed.ptr(),
                    frame: self.scratch.d_frame.ptr(),
                    m: k as i32,
                    n_embd: e as i32,
                    hc: hc as i32,
                    fmt_and_flags: 0,
                    eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("q4_qsc_ple_conv_add", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut pa)?;
                }
            }
            if let DevMixer::Gdn { gdn_idx, conv_w, ssm_dt, ssm_a, ssm_norm, .. } = &blk.mixer {
                let gi = *gdn_idx as usize;
                let nk = self.local_cfg.n_group as i32;
                let nv = self.local_cfg.dt_rank as i32;
                let ds = self.local_cfg.d_state as i32;
                let qkvz_src = tr.qkvz.ptr() + (gi * 16 * tr.qkvz_row_bytes) as u64;
                let ba_src = tr.ba.ptr() + (gi * 16 * tr.ba_row_bytes) as u64;
                let mut gath = Q4GdnArgs {
                    qkvz: qkvz_src,
                    qkv_silu: self.scratch.d_qkvz.ptr(),
                    ba: ba_src,
                    gb: self.scratch.d_ba.ptr(),
                    m: k as i32,
                    gdn_idx: 16,
                    n_v_heads: nv,
                    d_state: (tr.qkvz_row_bytes / 4) as i32,
                    row_slot: tr.path.ptr(),
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("q4_gdn_gather_replay_path", &LaunchConfig::new([k as u32, 1, 1], [256, 1, 1], &self.stream), &mut gath)?;
                }
                let mut ga = Q4GdnArgs {
                    qkvz: self.scratch.d_qkvz.ptr(),
                    ba: self.scratch.d_ba.ptr(),
                    conv_w: conv_w.ptr(),
                    conv_state: self.d_gdn_conv.ptr(),
                    ssm_dt: ssm_dt.ptr(),
                    ssm_a: ssm_a.ptr(),
                    ssm_norm: ssm_norm.ptr(),
                    qkv_silu: self.scratch.d_qkv_silu.ptr(),
                    gb: self.scratch.d_gb.ptr(),
                    gdn_state: self.d_gdn_state.ptr(),
                    delta_out: self.scratch.d_delta_out.ptr(),
                    out_bf16: self.scratch.d_attn_bf16.ptr(),
                    out_q8: self.scratch.d_attn_q8.ptr(),
                    out_ds: self.scratch.d_attn_ds.ptr(),
                    frame: self.scratch.d_frame.ptr(),
                    m: k as i32,
                    gdn_idx: *gdn_idx as i32,
                    n_gdn: self.n_gdn_local as i32,
                    n_k_heads: nk,
                    n_v_heads: nv,
                    d_state: ds | fp16_flag,
                    flags: 1,
                    eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("q4_gdn_prep_m4", &LaunchConfig::new([(2 * nk + nv + 1) as u32, 1, 1], [128, 1, 1], &self.stream), &mut ga)?;
                    self.kernels.launch("q4_gdn_state_step_256", &LaunchConfig::new([nv as u32, 16, 1], [128, 1, 1], &self.stream), &mut ga)?;
                }
            }
        }
        // DFlash taps / shortlist for the accepted tokens (drafter present).
        if let Some(df) = &mut self.dflash {
            if let Some(d) = &mut df.dflash {
                let w_out = df.dflash_w_out.as_ref().or_else(|| self.weights.head.as_ref().map(|h| &h.w_output));
                if let Some(w) = w_out {
                    d.ensure_shortlist_tokens_async(&self.kernels, &self.stream, w, accepted_toks)?;
                }
                if need_compact {
                    for (r, &node) in path.iter().enumerate() {
                        d.commit_taps_async(&self.kernels, &self.stream, pos0 + r, node, 1)?;
                    }
                } else {
                    d.commit_taps_async(&self.kernels, &self.stream, pos0, 0, k)?;
                }
            }
        }
        self.record_kv_written(pos0, &accepted_toks[..k], false);
        for (j, &t) in accepted_toks[..k].iter().enumerate() {
            let p = pos0 + j;
            if self.tok_hist.len() <= p {
                self.tok_hist.resize(p + 1, 0);
            }
            self.tok_hist[p] = t;
        }
        self.suffix.push_tokens(&accepted_toks[..k]);
        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        Ok(())
    }

    /// Whether a tree round may run at `pos0` with `rows` nodes: single-slot TP=1/PP=1, plain RoPE,
    /// `d_state == 128`, `gqa_rep <= 16`, and the dense attention range (`pos0 + max_depth <= top_blk * 4`).
    pub fn tree_round_allowed(&self, pos0: usize, max_depth: usize, burst_round: bool) -> bool {
        let top_blk = (self.full_cfg.idx_top_k / self.full_cfg.idx_kpool) as usize;
        self.tp_ep.is_none()
            && self.pp.pp_stages <= 1
            && self.mrope_delta == 0
            && self.local_cfg.d_state == 128
            && self.local_cfg.dt_rank <= 128
            && (self.local_cfg.head_count / self.local_cfg.head_count_kv.max(1)) <= 16
            && !burst_round
            && pos0 + max_depth <= top_blk * 4
    }

    /// Per-node full logits of the last tree verify (plain head path; tests).
    #[doc(hidden)]
    pub fn tree_logits(&self, m: usize) -> Result<Vec<Vec<f32>>> {
        let v = self.weights.local_vocab;
        let mut buf = vec![0f32; m * v];
        self.scratch.d_logits.read(0, bytemuck::cast_slice_mut(&mut buf))?;
        Ok((0..m).map(|r| buf[r * v..(r + 1) * v].to_vec()).collect())
    }

    /// Read-only greedy verification of a draft tree: returns the target's greedy argmax for every node
    /// (exact per-ancestor GDN + conv1d + RoPE + KV masks; dense-range attention). Never touches live
    /// state; the frame is fully re-staged, so later chain/plain steps are unaffected.
    pub fn verify_dflash_tree(&mut self, tree: &TreeFrame, pos0: usize) -> Result<Vec<u32>> {
        let m = tree.len();
        ensure!((2..=16).contains(&m), "verify_dflash_tree m={m} out of 2..=16");
        ensure!(pos0 + m <= self.ctx_cap, "verify_dflash_tree exceeds ctx_cap");
        ensure!(self.tree_round_allowed(pos0, tree.max_depth(), false), "tree verify outside the dense range or on a TP/PP/multimodal path");
        for i in 0..m {
            ensure!(tree.parent[i] < i as i32, "tree node {i} must follow its parent (DFS order)");
            ensure!(tree.anc_mask[i] & (1 << i) != 0, "tree node {i} must attend itself");
        }
        self.ctx.bind()?;
        self.ensure_tree_scratch()?;
        self.stage_trunk_inputs_tree(tree, pos0)?;
        let cap_taps = self.has_dflash();
        let use_graph = self.dflash.is_some()
            && !env_flag("QWEN4_NO_GRAPH")
            && self.moe_stream.is_none()
            && self.pp.pp_stages == 1;
        if use_graph {
            let bit = 1u32 << m;
            let warmed = (self.dflash.as_ref().unwrap().verify_tree_warmed_mask & bit) != 0;
            if let Some(ge) = self.dflash.as_ref().unwrap().verify_tree_graphs.get(&m) {
                ge.launch(&self.stream)?;
            } else if !warmed {
                self.launch_trunk_body_dflash(m, m, false, false, false, cap_taps, true, Some(tree))?;
                self.dflash.as_mut().unwrap().verify_tree_warmed_mask |= bit;
            } else if let Some(ge) = try_capture_graph(&self.stream, || {
                self.launch_trunk_body_dflash(m, m, false, false, false, cap_taps, true, Some(tree))
            })? {
                self.dflash.as_mut().unwrap().verify_tree_graphs.insert(m, ge);
            }
        } else {
            self.launch_trunk_body_dflash(m, m, false, false, false, cap_taps, true, Some(tree))?;
        }
        self.stream.synchronize()?;
        self.stage_dma_pending = false;
        self.mtp_dma_pending = false;
        // Same buffer choice as `launch_output_head` (which never redirects without a drafter).
        let use_df_head = self.dflash.is_some() && (m > self.ext_m.max(4) || (m > 1 && self.batch_m <= 1));
        let mut out_i32 = vec![0i32; m];
        if let Some(df) = self.dflash.as_ref().filter(|_| use_df_head) {
            df.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        } else {
            self.scratch.d_argmax.read(0, bytemuck::cast_slice_mut(&mut out_i32))?;
        }
        Ok(out_i32.into_iter().map(|x| x as u32).collect())
    }

    fn replay_state_accepted(&mut self, pos0: usize, n_keep: usize) -> Result<()> {
        if n_keep == 0 {
            return Ok(());
        }
        let df = self.dflash.as_ref().context("DFlash not attached")?;
        let max_b = df.max_b;
        let qkvz_rb = df.qkvz_row_bytes;
        let ba_rb = df.ba_row_bytes;
        let rqkvz_ptr = df.d_replay_qkvz.ptr();
        let rba_ptr = df.d_replay_ba.ptr();
        let rple_ptr = df.d_replay_ple_norm.ptr();
        let e = self.full_cfg.n_embd as usize;
        let hc = self.full_cfg.hc_mult as usize;
        let hc_dim = self.full_cfg.hc_dim() as usize;
        let eps = self.full_cfg.rms_eps;
        let fp16_flag = if self.gdn_fp16 { 0x20000 } else { 0 };
        let frame = [pos0 as u32, self.live_slot as u32, self.n_state_slots as u32, 0u32, 0u32, 0u32, 0u32, 0u32];
        self.scratch.d_frame.write_async(0, bytemuck::cast_slice(&frame), &self.stream)?;

        for blk in &self.weights.blocks {
            if let Some(ple_w) = &blk.ple {
                let mut pa = Q4QscPleArgs {
                    ple_key: 0,
                    ple_val: 0,
                    res_hc: 0,
                    norms_cat: ple_w.norms_cat.ptr(),
                    conv_w: ple_w.conv_w.ptr(),
                    conv_state: self.d_ple_conv.ptr(),
                    gated: 0,
                    normed: rple_ptr,
                    frame: self.scratch.d_frame.ptr(),
                    m: n_keep as i32,
                    n_embd: e as i32,
                    hc: hc as i32,
                    fmt_and_flags: 0,
                    eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("q4_qsc_ple_conv_add", &LaunchConfig::new([(hc_dim as u32).div_ceil(256), 1, 1], [256, 1, 1], &self.stream), &mut pa)?;
                }
            }
            if let DevMixer::Gdn { gdn_idx, conv_w, ssm_dt, ssm_a, ssm_norm, .. } = &blk.mixer {
                let gi = *gdn_idx as usize;
                let nk = self.local_cfg.n_group as i32;
                let nv = self.local_cfg.dt_rank as i32;
                let ds = self.local_cfg.d_state as i32;
                let mut ga = Q4GdnArgs {
                    qkvz: rqkvz_ptr + (gi * max_b * qkvz_rb) as u64,
                    ba: rba_ptr + (gi * max_b * ba_rb) as u64,
                    conv_w: conv_w.ptr(),
                    conv_state: self.d_gdn_conv.ptr(),
                    ssm_dt: ssm_dt.ptr(),
                    ssm_a: ssm_a.ptr(),
                    ssm_norm: ssm_norm.ptr(),
                    qkv_silu: self.scratch.d_qkv_silu.ptr(),
                    gb: self.scratch.d_gb.ptr(),
                    gdn_state: self.d_gdn_state.ptr(),
                    delta_out: self.scratch.d_delta_out.ptr(),
                    out_bf16: self.scratch.d_attn_bf16.ptr(),
                    out_q8: self.scratch.d_attn_q8.ptr(),
                    out_ds: self.scratch.d_attn_ds.ptr(),
                    frame: self.scratch.d_frame.ptr(),
                    m: n_keep as i32,
                    gdn_idx: *gdn_idx as i32,
                    n_gdn: self.n_gdn_local as i32,
                    n_k_heads: nk,
                    n_v_heads: nv,
                    d_state: ds | fp16_flag,
                    flags: 1,
                    eps,
                    ..Default::default()
                };
                unsafe {
                    self.kernels.launch("q4_gdn_prep_m4", &LaunchConfig::new([(2 * nk + nv + 1) as u32, 1, 1], [128, 1, 1], &self.stream), &mut ga)?;
                    self.kernels.launch("q4_gdn_state_step_256", &LaunchConfig::new([nv as u32, 16, 1], [128, 1, 1], &self.stream), &mut ga)?;
                }
            }
        }
        Ok(())
    }

    pub fn generate_stream_dflash(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate_stream_dflash_ex(prompt, max_new, None, None, sink)
    }

    pub fn generate_stream_dflash_sampled(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let row_sample = sample.filter(|(sc, _)| sc.temp > 0.0);
        if let Some((sc, _)) = row_sample {
            if !can_gpu_row_sample(self.tp_ep.is_none(), self.pp.pp_stages, sc) {
                return self.generate_stream(prompt, max_new, sample, sink);
            }
        }
        self.generate_stream_dflash_ex(prompt, max_new, None, row_sample, sink)
    }

    pub fn generate_stream_dflash_synced(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        draft_sync: Option<(&TpDraftSync, bool)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate_stream_dflash_ex(prompt, max_new, draft_sync, None, sink)
    }

    pub fn generate_stream_dflash_synced_sampled(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&CudaSampleCfg, u64)>,
        draft_sync: Option<(&TpDraftSync, bool)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        let row_sample = sample.filter(|(sc, _)| sc.temp > 0.0 && !sc.has_presence_penalty());
        self.generate_stream_dflash_ex(prompt, max_new, draft_sync, row_sample, sink)
    }

    fn generate_stream_dflash_ex(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        draft_sync: Option<(&TpDraftSync, bool)>,
        row_sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let is_worker = matches!(draft_sync, Some((_, false)));
        if self.dflash.is_none() || (!is_worker && (!self.has_dflash() || !self.dflash_is_synced())) {
            return self.generate_stream(prompt, max_new, row_sample, sink);
        }
        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let tp_sampled = row_sample.is_some() && self.tp_ep.is_some();
        let mut sync_round = 0u64;
        let mut next_tok = if let Some((sc, seed)) = row_sample {
            if tp_sampled {
                sync_round += 1;
                let _ = self.prefill(prompt, false)?;
                let local_logits = self.read_local_logits()?;
                let (sync, is_rank0) = draft_sync.unwrap();
                if is_rank0 {
                    let world = self.tp_ep.as_ref().map_or(2, |ep| ep.n_ranks);
                    let full_v = self.full_cfg.vocab_size as usize;
                    let mut row_buf = vec![0.0f32; full_v];
                    let take0 = local_logits.len().min(full_v);
                    row_buf[..take0].copy_from_slice(&local_logits[..take0]);
                    let mut off = take0;
                    for r in 1..world {
                        let Some(p) = sync.wait_peer_logits_rank(r, sync_round) else {
                            return Ok(stats);
                        };
                        let take = p.len().min(full_v.saturating_sub(off));
                        if take > 0 {
                            row_buf[off..off + take].copy_from_slice(&p[..take]);
                            off += take;
                        }
                    }
                    let pp_zero = model::sample::PresencePenalty::new(0.0, full_v);
                    let mut rng = crate::runner::inkling_sample_seed(seed, 0);
                    let tok = crate::runner::sample_host_logits_with_presence(&mut row_buf, sc, &mut rng, &pp_zero);
                    sync.publish_post(sync_round, 0, tok as usize, false);
                    tok
                } else {
                    let rank = self.tp_ep.as_ref().map_or(1, |ep| ep.rank);
                    sync.publish_peer_logits_rank(rank, sync_round, local_logits);
                    let Some((_, tok, _)) = sync.wait_post(sync_round) else {
                        return Ok(stats);
                    };
                    tok as u32
                }
            } else {
                self.prefill_row_sampled(prompt, false, sc, seed)?
            }
        } else {
            self.prefill(prompt, false)?
        };
        let prompt_end_len = self.tok_hist.len();
        let _ = self.save_prefix_ckpt_kind(false, prefix_cache::AnchorKind::PromptEnd, true);
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        let cfg_bs = self
            .dflash
            .as_ref()
            .and_then(|d| d.dflash.as_ref().map(|df| df.cfg.block_size))
            .unwrap_or_else(|| self.dflash.as_ref().unwrap().max_b);
        let req_bs: usize = std::env::var("LUNATIC_DFLASH_BLOCK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(cfg_bs)
            .clamp(2, cfg_bs);
        let burst_ok = !env_flag("LUNATIC_NO_BURST");
        let mut burst_cooldown = 0usize;

        while emitted < max_new && pos < self.ctx_cap {
            sync_round += 1;
            if let Some((sync, false)) = draft_sync {
                let mut recv_blk = [0u32; 16];
                let Some((verify_m, d_use)) = sync.wait_batch(sync_round, &mut recv_blk) else {
                    break;
                };
                if verify_m == 0 {
                    break;
                }
                if verify_m == 1 {
                    let tv = std::time::Instant::now();
                    let pred = if tp_sampled {
                        let _ = self.step_m1(recv_blk[0], pos)?;
                        let local_logits = self.read_local_logits()?;
                        let rank = self.tp_ep.as_ref().map_or(1, |ep| ep.rank);
                        sync.publish_peer_logits_rank(rank, sync_round, local_logits);
                        let Some((_, tok, _)) = sync.wait_post(sync_round) else {
                            break;
                        };
                        tok as u32
                    } else {
                        self.step_m1(recv_blk[0], pos)?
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
                let batch = &recv_blk[..verify_m];
                let tv = std::time::Instant::now();
                let (n_acc, bonus) = if tp_sampled {
                    let local_logits = self.verify_dflash_local_logits(batch, pos, row_sample.unwrap().0)?;
                    let rank = self.tp_ep.as_ref().map_or(1, |ep| ep.rank);
                    sync.publish_peer_sample_rank(rank, sync_round, local_logits);
                    let Some((na, b_tok, _)) = sync.wait_post(sync_round) else {
                        break;
                    };
                    (na, b_tok as u32)
                } else {
                    let preds = self.verify_dflash(batch, pos)?;
                    let na = (0..d_use).take_while(|&j| preds[j] == batch[j + 1]).count();
                    (na, preds[na])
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
                if eff_keep == batch.len() {
                    self.live_slot = (self.live_slot + 1) % self.n_state_slots;
                } else {
                    self.replay_state_accepted(pos, eff_keep)?;
                }
                self.record_kv_written(pos, &batch[..eff_keep], false);
                for (j, &t) in batch[..eff_keep].iter().enumerate() {
                    let p = pos + j;
                    if self.tok_hist.len() <= p {
                        self.tok_hist.resize(p + 1, 0);
                    }
                    self.tok_hist[p] = t;
                }
                self.suffix.push_tokens(&batch[..eff_keep]);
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
                continue;
            }

            let rem_ctx = self.ctx_cap - pos;
            let rem_gen = max_new - emitted;
            let block_len = req_bs.min(rem_ctx).min(rem_gen + 1);
            if block_len < 2 {
                if let Some((sync, true)) = draft_sync {
                    sync.publish_batch(sync_round, 1, 0, &[next_tok]);
                }
                let tv = std::time::Instant::now();
                let pred = if let Some((sc, seed)) = row_sample {
                    if tp_sampled {
                        let _ = self.step_m1(next_tok, pos)?;
                        let local_logits = self.read_local_logits()?;
                        let sync = draft_sync.unwrap().0;
                        let world = self.tp_ep.as_ref().map_or(2, |ep| ep.n_ranks);
                        let full_v = self.full_cfg.vocab_size as usize;
                        let mut row_buf = vec![0.0f32; full_v];
                        let take0 = local_logits.len().min(full_v);
                        row_buf[..take0].copy_from_slice(&local_logits[..take0]);
                        let mut off = take0;
                        let mut aborted = false;
                        for r in 1..world {
                            match sync.wait_peer_logits_rank(r, sync_round) {
                                Some(p) => {
                                    let take = p.len().min(full_v.saturating_sub(off));
                                    if take > 0 {
                                        row_buf[off..off + take].copy_from_slice(&p[..take]);
                                        off += take;
                                    }
                                }
                                None => {
                                    aborted = true;
                                    break;
                                }
                            }
                        }
                        if aborted {
                            break;
                        }
                        let pp_zero = model::sample::PresencePenalty::new(0.0, full_v);
                        let mut rng = crate::runner::inkling_sample_seed(seed, emitted);
                        let tok = crate::runner::sample_host_logits_with_presence(&mut row_buf, sc, &mut rng, &pp_zero);
                        sync.publish_post(sync_round, 0, tok as usize, false);
                        tok
                    } else {
                        self.step_m1_row_sampled(next_tok, pos, sc, seed, emitted)?
                    }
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

            let wide_cap = 16usize.min(self.dflash_max_b()).min(rem_ctx).min(rem_gen + 1);
            let mut suf_bypass = false;
            let mut suf_wide = false;
            let use_pred_burst = burst_ok && self.suffix.has_prediction_seed && burst_cooldown == 0 && block_len >= 4;
            // Best-first tree round: greedy, TP=1, no BurstEdit round, drafter returns >= 2 nodes, dense range.
            let block_size = self.dflash.as_ref().and_then(|d| d.dflash.as_ref().map(|x| x.cfg.block_size)).unwrap_or(8);
            let req_tree_nodes = crate::draft_tree::tree_max_nodes().min(rem_ctx).min(rem_gen + 1);
            if row_sample.is_none()
                && draft_sync.is_none()
                && !use_pred_burst
                && req_tree_nodes >= 2
                && crate::draft_tree::tree_enabled()
                && self.tree_round_allowed(pos, block_size.saturating_sub(1), false)
            {
                let td = std::time::Instant::now();
                let e_embd = self.full_cfg.n_embd as u64;
                let anc_ptr = self.weights.embed_w.ptr() + (next_tok as u64) * e_embd * 2;
                let head_wo = &self.weights.head.as_ref().context("missing head")?.w_output;
                let df_state = self.dflash.as_mut().unwrap();
                let w_out = df_state.dflash_w_out.as_ref().unwrap_or(head_wo);
                let (prop, parents) = df_state.dflash.as_mut().unwrap().propose_block_tree(
                    &self.kernels, &self.stream, None, w_out, next_tok, Some((anc_ptr, true)), pos, req_tree_nodes,
                )?;
                stats.draft_secs += td.elapsed().as_secs_f64();
                let tree = parents.filter(|p| !prop.tokens.is_empty() && p[1] != u32::MAX).map(|p| {
                    let d = crate::draft_tree::build_q35_tree_from_selector_parents(next_tok, &prop.tokens, &p, req_tree_nodes);
                    TreeFrame::from_draft_tree(&d)
                });
                if let Some(tree) = tree.filter(|t| t.len() >= 2) {
                    let tv = std::time::Instant::now();
                    let is_linear = tree.save_mask == 0;
                    let preds = if is_linear {
                        self.verify_dflash(&tree.tokens, pos)?
                    } else {
                        self.verify_dflash_tree(&tree, pos)?
                    };
                    let (path, acc) = accept_tree_path(&tree, &preds);
                    let n_acc = path.len() - 1;
                    let bonus = acc[path.len()];
                    let mut stopped_at: Option<usize> = None;
                    for (j, &dt) in acc[1..1 + n_acc].iter().enumerate() {
                        emitted += 1;
                        if !sink(dt) || emitted >= max_new {
                            stopped_at = Some(j + 1);
                            break;
                        }
                    }
                    let eff_keep = stopped_at.unwrap_or(path.len());
                    if is_linear {
                        if eff_keep == tree.len() {
                            self.live_slot = (self.live_slot + 1) % self.n_state_slots;
                        } else {
                            self.replay_state_accepted(pos, eff_keep)?;
                        }
                        if let Some(df) = &mut self.dflash {
                            if let Some(ref mut d) = df.dflash {
                                let wo = df.dflash_w_out.as_ref().or_else(|| self.weights.head.as_ref().map(|h| &h.w_output));
                                if let Some(w) = wo {
                                    d.ensure_shortlist_tokens_async(&self.kernels, &self.stream, w, &acc[..eff_keep])?;
                                }
                                d.commit_taps_async(&self.kernels, &self.stream, pos, 0, eff_keep)?;
                            }
                        }
                        self.record_kv_written(pos, &acc[..eff_keep], false);
                        for (j, &t) in acc[..eff_keep].iter().enumerate() {
                            let p = pos + j;
                            if self.tok_hist.len() <= p {
                                self.tok_hist.resize(p + 1, 0);
                            }
                            self.tok_hist[p] = t;
                        }
                        self.suffix.push_tokens(&acc[..eff_keep]);
                    } else {
                        self.commit_dflash_tree_path(pos, &path[..eff_keep], &acc[..=eff_keep])?;
                    }
                    stats.verify_secs += tv.elapsed().as_secs_f64();
                    stats.rounds += 1;
                    stats.drafted += tree.len() - 1;
                    stats.accepted += eff_keep - 1;
                    pos += eff_keep;
                    if stopped_at.is_some() || emitted >= max_new {
                        break;
                    }
                    emitted += 1;
                    next_tok = bonus;
                    if !sink(bonus) {
                        break;
                    }
                    continue;
                }
            }
            let (batch, d_use) = if use_pred_burst {
                let mut suf_out = [0u32; 15];
                let want_wide = wide_cap == 16;
                let probe_len = if want_wide { 15 } else { block_len - 1 };
                let (mlen, nd) = self.suffix.try_draft_upto(next_tok, 6, &mut suf_out[..probe_len]);
                if want_wide && mlen >= 8 && nd == 15 {
                    suf_bypass = true;
                    suf_wide = true;
                    let mut b = Vec::with_capacity(16);
                    b.push(next_tok);
                    b.extend_from_slice(&suf_out[..15]);
                    (b, 15)
                } else if mlen >= 6 && nd >= block_len - 1 {
                    suf_bypass = true;
                    let du = block_len - 1;
                    let mut b = Vec::with_capacity(block_len);
                    b.push(next_tok);
                    b.extend_from_slice(&suf_out[..du]);
                    (b, du)
                } else {
                    let td = std::time::Instant::now();
                    let emb_base = self.weights.embed_w.ptr();
                    let head_wo = &self.weights.head.as_ref().context("missing head")?.w_output;
                    let df_state = self.dflash.as_mut().unwrap();
                    let w_out = df_state.dflash_w_out.as_ref().unwrap_or(head_wo);
                    let prop = df_state.dflash.as_mut().unwrap().propose_block_table_emb(
                        &self.kernels,
                        &self.stream,
                        w_out,
                        next_tok,
                        (emb_base, true),
                        pos,
                        block_len,
                    )?;
                    let du = prop.tokens.len();
                    stats.draft_secs += td.elapsed().as_secs_f64();
                    let mut b = Vec::with_capacity(1 + du);
                    b.push(next_tok);
                    b.extend_from_slice(&prop.tokens[..du]);
                    (b, du)
                }
            } else {
                if burst_cooldown > 0 {
                    burst_cooldown -= 1;
                }
                let td = std::time::Instant::now();
                let emb_base = self.weights.embed_w.ptr();
                let head_wo = &self.weights.head.as_ref().context("missing head")?.w_output;
                let df_state = self.dflash.as_mut().unwrap();
                let w_out = df_state.dflash_w_out.as_ref().unwrap_or(head_wo);
                let prop = df_state.dflash.as_mut().unwrap().propose_block_table_emb(
                    &self.kernels,
                    &self.stream,
                    w_out,
                    next_tok,
                    (emb_base, true),
                    pos,
                    block_len,
                )?;
                let du = prop.tokens.len();
                stats.draft_secs += td.elapsed().as_secs_f64();
                let mut b = Vec::with_capacity(1 + du);
                b.push(next_tok);
                b.extend_from_slice(&prop.tokens[..du]);
                (b, du)
            };
            if let Some((sync, true)) = draft_sync {
                sync.publish_batch(sync_round, batch.len(), d_use, &batch);
            }

            let tv = std::time::Instant::now();
            let (n_acc, bonus) = if tp_sampled {
                let (sc, seed) = row_sample.unwrap();
                let sync = draft_sync.unwrap().0;
                let local_logits = self.verify_dflash_local_logits(&batch, pos, sc)?;
                let world = self.tp_ep.as_ref().map_or(2, |ep| ep.n_ranks);
                let mut peer_bufs = Vec::with_capacity(world - 1);
                let mut aborted = false;
                for r in 1..world {
                    match sync.wait_peer_sample_rank(r, sync_round) {
                        Some(v) => peer_bufs.push(v),
                        None => {
                            aborted = true;
                            break;
                        }
                    }
                }
                if aborted {
                    break;
                }
                let m = batch.len();
                let full_v = self.full_cfg.vocab_size as usize;
                let lv0 = self.weights.local_vocab;
                let compact_rows = local_logits.compact_vocab.is_some()
                    || peer_bufs.iter().any(|p| p.compact_vocab.is_some());
                let mut row_buf = if compact_rows { Vec::new() } else { vec![0.0f32; full_v] };
                let mut candidates = Vec::with_capacity(world * 64);
                let pp_zero = model::sample::PresencePenalty::new(0.0, full_v);
                let mut na = 0usize;
                let mut bonus_tok = 0u32;
                for j in 0..m {
                    let mut rng = crate::runner::inkling_sample_seed(seed, emitted + j);
                    let pred = if compact_rows {
                        candidates.clear();
                        let mut off = local_logits.append_row(j, m, 0, full_v, &mut candidates);
                        for p in &peer_bufs {
                            off += p.append_row(j, m, off, full_v, &mut candidates);
                        }
                        // Match the original ascending-vocabulary scan, including equal-logit ties.
                        candidates.sort_unstable_by_key(|&(id, _)| id);
                        crate::runner::sample_host_indexed_logits(candidates.iter().copied(), sc, &mut rng)
                    } else {
                        let mut off = 0usize;
                        let s0 = &local_logits.values[j * lv0..(j + 1) * lv0];
                        let take0 = s0.len().min(full_v - off);
                        row_buf[off..off + take0].copy_from_slice(&s0[..take0]);
                        off += take0;
                        for p in &peer_bufs {
                            let plv = p.values.len() / m;
                            let sp = &p.values[j * plv..(j + 1) * plv];
                            let take = sp.len().min(full_v.saturating_sub(off));
                            if take > 0 {
                                row_buf[off..off + take].copy_from_slice(&sp[..take]);
                                off += take;
                            }
                        }
                        crate::runner::sample_host_logits_with_presence(&mut row_buf, sc, &mut rng, &pp_zero)
                    };
                    if j < d_use && pred == batch[j + 1] {
                        na += 1;
                    } else {
                        bonus_tok = pred;
                        break;
                    }
                }
                sync.publish_post(sync_round, na, bonus_tok as usize, false);
                (na, bonus_tok)
            } else {
                let preds = self.verify_dflash_ex(
                    &batch,
                    pos,
                    row_sample.map(|(sc, seed)| (sc, seed, emitted)),
                )?;
                let na = (0..d_use).take_while(|&j| preds[j] == batch[j + 1]).count();
                (na, preds[na])
            };
            if suf_bypass && ((suf_wide && n_acc < 12) || (!suf_wide && n_acc * 2 < d_use)) {
                burst_cooldown = 4;
            }

            let mut stopped_at: Option<usize> = None;
            for (j, &dt) in batch[1..1 + n_acc].iter().enumerate() {
                emitted += 1;
                if !sink(dt) || emitted >= max_new {
                    stopped_at = Some(j + 1);
                    break;
                }
            }
            let eff_keep = stopped_at.unwrap_or(n_acc + 1);
            if eff_keep == batch.len() {
                self.live_slot = (self.live_slot + 1) % self.n_state_slots;
            } else {
                self.replay_state_accepted(pos, eff_keep)?;
            }
            if let Some(df) = &mut self.dflash {
                if let Some(ref mut d) = df.dflash {
                    let wo = df.dflash_w_out.as_ref().or_else(|| self.weights.head.as_ref().map(|h| &h.w_output));
                    if let Some(w) = wo {
                        d.ensure_shortlist_tokens_async(
                            &self.kernels,
                            &self.stream,
                            w,
                            &batch[..eff_keep],
                        )?;
                    }
                    d.commit_taps_async(&self.kernels, &self.stream, pos, 0, eff_keep)?;
                }
            }
            self.record_kv_written(pos, &batch[..eff_keep], false);
            for (j, &t) in batch[..eff_keep].iter().enumerate() {
                let p = pos + j;
                if self.tok_hist.len() <= p {
                    self.tok_hist.resize(p + 1, 0);
                }
                self.tok_hist[p] = t;
            }
            self.suffix.push_tokens(&batch[..eff_keep]);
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
        if let Some((sync, true)) = draft_sync {
            sync.publish_batch(sync_round + 1, 0, 0, &[]);
        }
        if self.tok_hist.len() > prompt_end_len {
            let _ = self.save_prefix_ckpt_kind(false, prefix_cache::AnchorKind::GenEnd, true);
        }
        Ok(stats)
    }

    /// Lossless greedy MTP speculative decoding (`k_draft = 1..=batch_m-1`, bit-exact with `generate_stream`!).
    pub fn generate_stream_mtp(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        n_draft: usize,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate_stream_mtp_synced(prompt, max_new, n_draft, None, sink)
    }

    /// TP=2-safe MTP decode: when `draft_sync = Some((sync, is_rank0))` is provided, Rank 0
    /// publishes its drafted tokens and Rank 1 adopts them before `step_batch` so both ranks
    /// verify the exact same `batch_toks` and stay lockstep on `n_acc`/`pos`/`emitted`.
    pub fn generate_stream_mtp_synced(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        n_draft: usize,
        draft_sync: Option<(&TpDraftSync, bool)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        self.generate_stream_mtp_ex(prompt, max_new, n_draft, draft_sync, None, sink)
    }

    fn generate_stream_mtp_ex(
        &mut self,
        prompt: &[u32],
        max_new: usize,
        n_draft: usize,
        draft_sync: Option<(&TpDraftSync, bool)>,
        row_sample: Option<(&CudaSampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<CudaSpecStats> {
        ensure!(!prompt.is_empty(), "empty prompt");
        let k_max = n_draft.min(self.batch_m.saturating_sub(1));
        if !self.has_mtp || k_max == 0 || !self.mtp_is_synced() {
            return self.generate_stream(prompt, max_new, row_sample, sink);
        }

        let mut stats = CudaSpecStats::default();
        let t0 = std::time::Instant::now();
        let mut next_tok = if let Some((sc, seed)) = row_sample {
            self.prefill_row_sampled(prompt, true, sc, seed)?
        } else {
            self.prefill(prompt, true)?
        };
        let prompt_end_len = self.tok_hist.len();
        let _ = self.save_prefix_ckpt_kind(true, prefix_cache::AnchorKind::PromptEnd, true);
        stats.prefill_secs = t0.elapsed().as_secs_f64();

        if max_new == 0 || !sink(next_tok) {
            return Ok(stats);
        }
        let mut emitted = 1usize;
        let mut pos = self.tok_hist.len();
        let m_max = self.batch_m;
        let mut stopped = false;
        let mut round_seq = 0u64;

        let tp_mtp = self.weights.mtp.as_ref().is_some_and(|m| m.tp_sharded) && self.tp_ep.is_some();
        let skip_r1 = !tp_mtp
            && draft_sync.is_some_and(|(_, is_r0)| !is_r0)
            && std::env::var("LUNATIC_RANK1_SKIP_MTP").ok().as_deref() != Some("0");
        let use_post_graph = std::env::var("LUNATIC_MTP_POST_GRAPH").ok().as_deref() != Some("0")
            && k_max <= 2;
        let adaptive_k = k_max == 2
            && std::env::var("LUNATIC_ADAPTIVE_DRAFT").ok().as_deref() != Some("0");
        let suffix_bypass_n: usize = match std::env::var("LUNATIC_SUFFIX_BYPASS").ok().as_deref() {
            Some("0") => 0,
            Some("4") => 4,
            Some("5") => 5,
            Some("7") => 7,
            _ => 6,
        };
        let suffix_k3 = self.can_m4
            && suffix_bypass_n >= 4
            && std::env::var("LUNATIC_SUFFIX_K3").ok().as_deref() != Some("0");
        let adaptive_k3 = self.can_m4
            && adaptive_k
            && std::env::var("LUNATIC_ADAPTIVE_K3").ok().as_deref() == Some("1");
        let mut ema_acc = 0.55f32;
        let mut cur_k = if adaptive_k { 1usize } else { k_max };
        let mut pending_drafts = [0u32; 4];
        let mut pending_k = cur_k;
        let mut have_pending = false;
        let mut mtp_kv_has_block0 = true;
        let mut last_was_suffix = false;
        let mut suffix_cooldown = 0usize;
        let mut last_kept = 0usize;

        while emitted < max_new && pos + m_max <= self.ctx_cap {
            // 1. Draft tokens on Rank 0 (round 0 uses `run_mtp_draft_chain`; steady-state rounds
            //    already drafted inside `run_mtp_post_and_draft` right after the previous verify!).
            let td = std::time::Instant::now();
            let mut block = [0u32; 16];
            block[0] = next_tok;
            let use_k = if have_pending {
                block[1..1 + pending_k].copy_from_slice(&pending_drafts[..pending_k]);
                have_pending = false;
                pending_k
            } else {
                if !skip_r1 {
                    self.run_mtp_draft_chain(next_tok, pos, cur_k, &mut block[1..1 + cur_k])?;
                }
                cur_k
            };

            // 1b. E7-SUFFIX (opt-in): Try O(1) 4-gram/3-gram extension past `blk.40` drafts up to `ext_m` (`8`)
            let is_leader = draft_sync.map_or(true, |(_, is_r0)| is_r0);
            let mut verify_m = 1 + use_k;
            let mut n_verify_drafts = use_k;
            if is_leader && self.ext_m > m_max && pos + self.ext_m <= self.ctx_cap {
                let rem_budget = max_new.saturating_sub(emitted);
                if rem_budget >= m_max + 2 {
                    let max_ext = self.ext_m.min(rem_budget + 1);
                    let ext_len = self.suffix.try_extend(&mut block, 1 + use_k, max_ext);
                    if ext_len >= 1 + use_k + 2 {
                        verify_m = self.ext_m;
                        n_verify_drafts = ext_len - 1;
                    }
                }
            }
            if let Some((sync, is_rank0)) = draft_sync {
                round_seq += 1;
                if is_rank0 {
                    sync.publish_batch(round_seq, verify_m, n_verify_drafts, &block[..verify_m]);
                } else {
                    let (vm, nd) = sync
                        .wait_batch(round_seq, &mut block)
                        .ok_or_else(|| anyhow!("TP rank 0 aborted MTP draft sync"))?;
                    verify_m = vm;
                    n_verify_drafts = nd;
                }
            }
            stats.draft_secs += td.elapsed().as_secs_f64();
            stats.drafted += n_verify_drafts;

            // 2. Verify `[next_tok, drafts...]` in ONE batched `verify_m`-token trunk pass (`2`, `3`, or `8`)
            let tv = std::time::Instant::now();
            let preds = if let Some((sc, seed)) = row_sample {
                self.step_batch_row_sampled(&block[..verify_m], pos, sc, seed, emitted)?
            } else {
                self.step_batch(&block[..verify_m], pos)?
            };
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;

            // 3. Exact greedy / position-seeded verification
            let mut n_acc = 0usize;
            while n_acc < n_verify_drafts && preds[n_acc] == block[1 + n_acc] {
                n_acc += 1;
            }
            stats.accepted += n_acc;

            // 4. Emit accepted drafts first so `n_kept` never commits past `max_new` or an early stop sink
            let mut stopped_at: Option<usize> = None;
            for (j, &dt) in block[1..1 + n_acc].iter().enumerate() {
                emitted += 1;
                if !sink(dt) || emitted >= max_new {
                    stopped = true;
                    stopped_at = Some(j + 1);
                    break;
                }
            }
            let n_kept = stopped_at.unwrap_or(n_acc + 1);
            last_kept = n_kept;

            // 5. Zero-copy circular commit of GDN / conv / PLE state + suffix table update
            self.commit_state(n_kept)?;
            for j in 0..n_kept {
                let p = pos + j;
                if self.tok_hist.len() <= p {
                    self.tok_hist.resize(p + 1, 0);
                }
                self.tok_hist[p] = block[j];
            }
            self.suffix.push_tokens(&block[..n_kept]);
            self.record_kv_written(pos, &block[..n_kept], false);
            self.record_kv_written(pos, &block[..n_kept], true);
            let pos_prev = pos;
            pos += n_kept;
            self.mtp_kv_len = pos;

            let bonus = preds[n_acc];
            if !stopped && emitted < max_new {
                emitted += 1;
                next_tok = bonus;
                if !sink(bonus) {
                    stopped = true;
                }
            }

            if last_was_suffix && n_acc == 0 {
                suffix_cooldown = 2;
            } else {
                suffix_cooldown = suffix_cooldown.saturating_sub(1);
            }
            if adaptive_k && !(last_was_suffix && n_acc == 0) {
                cur_k = Self::update_adaptive_k(&mut ema_acc, n_verify_drafts.min(if adaptive_k3 { 3 } else { 2 }), n_acc, adaptive_k3);
            }

            // 6. Unified post-verify `blk.40` KV refresh (batched when `n_kv >= 2`) + next-round draft (or R4-3 5-gram suffix bypass / k=3 burst, R4-5 TP=2 lockstep)!
            let will_continue = !stopped && emitted < max_new && pos + m_max <= self.ctx_cap;
            let can_post = will_continue && use_post_graph && n_kept <= 4;
            let choose_next = |suffix: &Q4SuffixTable, drafts: &mut [u32; 4]| -> (bool, usize) {
                let can_try_k3 = suffix_k3 && pos + 4 <= self.ctx_cap && max_new.saturating_sub(emitted) >= 3;
                let on_streak = last_was_suffix && n_acc >= 2;
                if suffix_bypass_n >= 4 && suffix_cooldown == 0 {
                    let mlen3 = if can_try_k3 {
                        suffix.try_draft_exact(bonus, suffix_bypass_n, &mut drafts[..3])
                    } else {
                        0
                    };
                    if mlen3 >= 7 || (mlen3 >= suffix_bypass_n && on_streak) {
                        (true, 3usize)
                    } else if mlen3 >= suffix_bypass_n {
                        (true, cur_k.min(2))
                    } else if suffix.try_draft_exact(bonus, suffix_bypass_n, &mut drafts[..cur_k.min(2)]) >= suffix_bypass_n {
                        (true, cur_k.min(2))
                    } else {
                        let ek = if cur_k == 3 && (pos + 4 > self.ctx_cap || max_new.saturating_sub(emitted) < 3) { 2 } else { cur_k };
                        (false, ek)
                    }
                } else {
                    let ek = if cur_k == 3 && (pos + 4 > self.ctx_cap || max_new.saturating_sub(emitted) < 3) { 2 } else { cur_k };
                    (false, ek)
                }
            };
            let (post_mode, next_k, suffix_hit) = if tp_mtp {
                if let Some((sync, is_rank0)) = draft_sync {
                    if is_rank0 {
                        if can_post {
                            let (sh, nk) = choose_next(&self.suffix, &mut pending_drafts);
                            sync.publish_post(round_seq, 1, nk, sh);
                            (1usize, nk, sh)
                        } else {
                            sync.publish_post(round_seq, 0, 0, false);
                            (0usize, 0usize, false)
                        }
                    } else {
                        sync.wait_post(round_seq)
                            .ok_or_else(|| anyhow!("TP rank 0 aborted MTP draft sync"))?
                    }
                } else if can_post {
                    let (sh, nk) = choose_next(&self.suffix, &mut pending_drafts);
                    (1, nk, sh)
                } else {
                    (0, 0, false)
                }
            } else if can_post {
                if !skip_r1 {
                    let (sh, nk) = choose_next(&self.suffix, &mut pending_drafts);
                    (1, nk, sh)
                } else {
                    (1, cur_k, false)
                }
            } else {
                (0, 0, false)
            };
            if post_mode == 1 {
                if !skip_r1 {
                    let tdp = std::time::Instant::now();
                    let src_from_h_in = !mtp_kv_has_block0;
                    let kv_slice = if src_from_h_in { &block[0..n_kept] } else { &block[1..n_kept] };
                    let kv_pos0 = if src_from_h_in { pos_prev } else { pos_prev + 1 };
                    let k_run = if suffix_hit { 0 } else { next_k };
                    self.run_mtp_post_and_draft(
                        kv_slice,
                        bonus,
                        kv_pos0,
                        pos,
                        n_kept - 1,
                        src_from_h_in,
                        k_run,
                        &mut pending_drafts[..next_k],
                    )?;
                    pending_k = next_k;
                    mtp_kv_has_block0 = !suffix_hit;
                    last_was_suffix = suffix_hit;
                    stats.draft_secs += tdp.elapsed().as_secs_f64();
                }
                have_pending = true;
            } else {
                if !skip_r1 {
                    let start_j = if mtp_kv_has_block0 { 1 } else { 0 };
                    for j in start_j..n_kept {
                        if j > 0 {
                            self.copy_res_slot_to_mtp_h(j - 1)?;
                        }
                        self.run_mtp_step(block[j], pos_prev + j, true)?;
                    }
                    self.copy_res_slot_to_mtp_h(n_kept - 1)?;
                    mtp_kv_has_block0 = true;
                    last_was_suffix = false;
                }
                if stopped || emitted >= max_new || (tp_mtp && !will_continue) {
                    break;
                }
            }
        }

        // Fallback M=1 tail if within `m` tokens of `ctx_cap`: the spec loop only refreshes MTP KV
        // for the tokens of a verified block, so keep the MTP KV and aux shadow in step here too —
        // otherwise `mtp_kv_len` ends short of `tok_hist.len()` and the GenEnd anchor drops `has_aux`.
        let aux_tail = self.has_mtp && !skip_r1;
        if aux_tail && last_kept > 0 {
            // `run_mtp_step` pairs slot `pos` with `h[pos-1]` from `d_mtp_h_in`; a post-verify
            // draft chain of >= 2 tokens leaves the MTP's own hidden there, so re-stage the
            // trunk residual row of the last kept token.
            self.stage_mtp_prev_h(last_kept - 1)?;
        }
        while !stopped && emitted < max_new && pos < self.ctx_cap {
            let tv = std::time::Instant::now();
            let pred = if let Some((sc, seed)) = row_sample {
                self.step_m1_row_sampled(next_tok, pos, sc, seed, emitted)?
            } else {
                self.step_m1(next_tok, pos)?
            };
            stats.verify_secs += tv.elapsed().as_secs_f64();
            stats.rounds += 1;
            if aux_tail {
                self.sync_mtp_tail_token(next_tok, pos)?;
            }
            pos += 1;
            if !sink(pred) {
                break;
            }
            emitted += 1;
            next_tok = pred;
        }
        if self.tok_hist.len() > prompt_end_len {
            let _ = self.save_prefix_ckpt_kind(true, prefix_cache::AnchorKind::GenEnd, true);
        }
        Ok(stats)
    }

    /// True if MTP is loaded AND TP-sharded across the last stage's `TP=2` pair.
    pub fn mtp_is_tp_sharded(&self) -> bool {
        self.weights.mtp.as_ref().is_some_and(|m| m.tp_sharded) && self.tp_ep.is_some()
    }

    pub fn can_m4(&self) -> bool {
        self.can_m4
    }

    /// Commit verified tokens on a non-last PP stage (advances GDN ring slot + `tok_hist` + `suffix` + prefix KV mask).
    pub fn pp_commit_non_last(&mut self, toks: &[u32], pos: usize) -> Result<()> {
        let n_kept = toks.len();
        self.commit_state(n_kept)?;
        for (j, &t) in toks.iter().enumerate() {
            let p = pos + j;
            if self.tok_hist.len() <= p {
                self.tok_hist.resize(p + 1, 0);
            }
            self.tok_hist[p] = t;
        }
        self.suffix.push_tokens(toks);
        self.record_kv_written(pos, toks, false);
        self.record_kv_written(pos, toks, true);
        self.mtp_kv_len = pos + n_kept;
        Ok(())
    }

    /// Look up up to `max_k` suffix-automaton continuation tokens after `next_tok`.
    pub fn pp_suffix_match(&self, next_tok: u32, max_k: usize) -> Vec<u32> {
        let min_len = std::env::var("LUNATIC_SUFFIX_MIN_LEN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(5);
        let mut out = [0u32; 4];
        let k = max_k.min(3);
        let match_len = self.suffix.try_draft_exact(next_tok, min_len, &mut out[..k]);
        if match_len > 0 { out[..k].to_vec() } else { Vec::new() }
    }

    /// Run initial MTP drafting (`k_draft` tokens) on the last PP stage after prefill.
    pub fn pp_draft_initial(&mut self, next_tok: u32, pos: usize, k_draft: usize) -> Result<Vec<u32>> {
        let mut out = vec![0u32; k_draft];
        if k_draft > 0 && self.has_mtp {
            self.run_mtp_draft_chain(next_tok, pos, k_draft, &mut out)?;
        }
        Ok(out)
    }

    /// Commit verified tokens on the last PP stage AND run fused post-verify `blk.mtp` KV refresh + next-round drafting!
    #[allow(clippy::too_many_arguments)]
    pub fn pp_post_commit_and_draft(
        &mut self,
        kept_toks: &[u32],
        bonus: u32,
        pos_prev: usize,
        mtp_kv_has_block0: bool,
        k_run: usize,
    ) -> Result<Vec<u32>> {
        let n_kept = kept_toks.len();
        self.commit_state(n_kept)?;
        for (j, &t) in kept_toks.iter().enumerate() {
            let p = pos_prev + j;
            if self.tok_hist.len() <= p {
                self.tok_hist.resize(p + 1, 0);
            }
            self.tok_hist[p] = t;
        }
        self.suffix.push_tokens(kept_toks);
        self.record_kv_written(pos_prev, kept_toks, false);
        self.record_kv_written(pos_prev, kept_toks, true);
        let pos = pos_prev + n_kept;
        self.mtp_kv_len = pos;

        let mut out = vec![0u32; k_run];
        if !self.has_mtp {
            return Ok(out);
        }
        let src_from_h_in = !mtp_kv_has_block0;
        let kv_slice = if src_from_h_in { kept_toks } else { &kept_toks[1..] };
        let kv_pos0 = if src_from_h_in { pos_prev } else { pos_prev + 1 };
        let use_post_graph = std::env::var("LUNATIC_MTP_POST_GRAPH").ok().as_deref() != Some("0") && n_kept <= 4 && k_run <= 3;
        if use_post_graph && (!src_from_h_in || !kv_slice.is_empty()) {
            self.run_mtp_post_and_draft(kv_slice, bonus, kv_pos0, pos, n_kept - 1, src_from_h_in, k_run, &mut out)?;
        } else {
            let start_j = if mtp_kv_has_block0 { 1 } else { 0 };
            for j in start_j..n_kept {
                if j > 0 {
                    self.copy_res_slot_to_mtp_h(j - 1)?;
                }
                self.run_mtp_step(kept_toks[j], pos_prev + j, true)?;
            }
            self.copy_res_slot_to_mtp_h(n_kept - 1)?;
            if k_run > 0 {
                self.run_mtp_draft_chain(bonus, pos, k_run, &mut out)?;
            }
        }
        Ok(out)
    }
}

#[inline]
fn is_dflash_len_synced(has_drafter: bool, tok_hist_len: usize, committed_len: usize) -> bool {
    has_drafter && (tok_hist_len == 0 || committed_len == tok_hist_len)
}

fn sum_unique_host_mapped_bytes<'a>(bufs: impl IntoIterator<Item = &'a MemBuffer>) -> usize {
    let mut seen = std::collections::HashSet::new();
    let mut total = 0usize;
    for b in bufs {
        if let MemBuffer::HostMapped(hm, _) = b {
            if seen.insert(Arc::as_ptr(hm) as usize) {
                total = total.saturating_add(hm.len());
            }
        }
    }
    total
}

fn plan_q4_host_prefix_tier(
    per_rank_host_budget: usize,
    anchor_host_bytes: usize,
    page_bytes: usize,
    ctx_aligned: usize,
    host_slots_override: Option<usize>,
) -> (usize, usize, bool, usize) {
    let n_host_slots = if let Some(ov) = host_slots_override {
        ov.min(32)
    } else if per_rank_host_budget > 0 && anchor_host_bytes > 0 {
        ((per_rank_host_budget * 2 / 5) / anchor_host_bytes).min(12)
    } else {
        0
    };
    let kv_budget = per_rank_host_budget.saturating_sub(n_host_slots * anchor_host_bytes);
    let max_kv_pages = if page_bytes > 0 { kv_budget / page_bytes } else { 0 };
    let (n_conv_banks, has_base_bank, host_bank_max_tokens) = if max_kv_pages >= 4 {
        let n_cb = if max_kv_pages >= 48 { 3 } else { 2 };
        let per_bank_pages = (max_kv_pages / (n_cb + 1)).max(1);
        (n_cb, true, (per_bank_pages * Q4_HOST_KV_PAGE_TOKS).min(ctx_aligned))
    } else {
        (0, false, 0)
    };
    (n_host_slots, n_conv_banks, has_base_bank, host_bank_max_tokens)
}

#[inline]
fn next_prefill_chunk_take(
    pos: usize,
    rem: usize,
    chunk: usize,
    anchor_targets: &[(usize, prefix_cache::AnchorKind)],
    next_anchor_idx: usize,
) -> usize {
    let mut take = rem.min(chunk);
    if let Some(&(tp, _)) = anchor_targets.get(next_anchor_idx) {
        let d = tp.saturating_sub(pos);
        if d > 0 && d < take {
            take = d;
        }
    }
    take
}

#[cfg(test)]
fn plan_q4_prefill_chunk_takes(
    pos0: usize,
    prompt_len: usize,
    chunk: usize,
    anchor_targets: &[(usize, prefix_cache::AnchorKind)],
) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut next_anchor_idx = 0usize;
    let mut pos = pos0;
    let mut off = 0usize;
    while off < prompt_len {
        let take = next_prefill_chunk_take(
            pos,
            prompt_len - off,
            chunk,
            anchor_targets,
            next_anchor_idx,
        );
        out.push((off, take));
        pos += take;
        off += take;
        while let Some(&(tp, _)) = anchor_targets.get(next_anchor_idx) {
            if pos >= tp {
                next_anchor_idx += 1;
            } else {
                break;
            }
        }
    }
    out
}

#[inline]
fn q4_qsa_layer_ranges(
    n_qsa_trunk: usize,
    n_qsa_total: usize,
    do_trunk: bool,
    do_aux: bool,
) -> (std::ops::Range<usize>, std::ops::Range<usize>) {
    (
        if do_trunk { 0..n_qsa_trunk } else { 0..0 },
        if do_aux { n_qsa_trunk..n_qsa_total } else { 0..0 },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tp_sample_logits_mixed_compact_dense_rows_preserve_ids_and_padding() {
        let mut values = vec![0.0f32; 2 * 128];
        for (row, packet) in values.chunks_exact_mut(128).enumerate() {
            packet[..64].fill(f32::NEG_INFINITY);
            packet[64..].fill(f32::from_bits(u32::MAX));
            for (i, id) in [4u32, 127, 159].into_iter().enumerate() {
                packet[i] = (row + i + 1) as f32;
                packet[64 + i] = f32::from_bits(id);
            }
        }
        let compact = TpSampleLogits { values, compact_vocab: Some(160) };
        let dense = TpSampleLogits {
            values: (0..128).map(|i| (i % 17) as f32 * 0.25).collect(),
            compact_vocab: None,
        };
        let cfg = CudaSampleCfg { temp: 0.6, top_k: 40, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        for row in 0..2 {
            let mut candidates = Vec::new();
            let offset = compact.append_row(row, 2, 0, 190, &mut candidates);
            assert_eq!(offset, 160);
            assert_eq!(dense.append_row(row, 2, offset, 190, &mut candidates), 64);
            candidates.sort_unstable_by_key(|&(id, _)| id);
            assert_eq!(candidates.len(), 33);
            assert_eq!(candidates.last().unwrap().0, 189);
            let mut full = vec![f32::NEG_INFINITY; 190];
            for &(id, value) in &candidates { full[id as usize] = value; }
            for seed in 1..128 {
                let (mut a, mut b) = (seed, seed);
                assert_eq!(crate::runner::sample_host_logits(&full, &cfg, &mut a),
                    crate::runner::sample_host_indexed_logits(candidates.iter().copied(), &cfg, &mut b));
                assert_eq!(a, b);
            }
        }
    }

    #[test]
    fn tp1_sample_compact_gates_are_narrow() {
        use super::{tp1_sample_compact_config as config, tp1_sample_compact_geometry as geometry};
        use crate::host::Sm;
        assert!(geometry(Sm::Sm86, true, 1, 248320, 248320));
        for vocab in [65536, 131072, 262144] {
            assert!(!geometry(Sm::Sm86, true, 1, vocab, vocab));
        }
        assert!(!geometry(Sm::Sm86, true, 1, 248320, 248321));
        assert!(super::tp1_exact_geometry(Sm::Sm86, true, 1, 2048));
        assert!(!super::tp1_exact_geometry(Sm::Sm89, true, 1, 2048));
        assert!(!super::tp1_exact_geometry(Sm::Sm86, false, 1, 2048));
        assert!(!super::tp1_exact_geometry(Sm::Sm86, true, 2, 2048));
        assert!(!super::tp1_exact_geometry(Sm::Sm86, true, 1, 4096));
        for (sm, single, pp, vocab, width) in [
            (Sm::Sm121a, true, 1, 248320, 248320),
            (Sm::Sm86, false, 1, 248320, 248320),
            (Sm::Sm86, true, 2, 248320, 248320),
            (Sm::Sm86, true, 1, 65535, 65536),
            (Sm::Sm86, true, 1, 262145, 262145),
            (Sm::Sm86, true, 1, 248320, 262145),
            (Sm::Sm86, true, 1, 248320, 248319),
        ] {
            assert!(!geometry(sm, single, pp, vocab, width));
        }
        let base = CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        for k in 2..=64 {
            assert!(config(&CudaSampleCfg { top_k: k, ..base }));
        }
        for k in [0, 1, 65, 256, usize::MAX] {
            assert!(!config(&CudaSampleCfg { top_k: k, ..base }));
        }
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1] {
            assert!(!config(&CudaSampleCfg { temp: bad, ..base }));
            assert!(!config(&CudaSampleCfg { top_p: bad, ..base }));
            assert!(!config(&CudaSampleCfg { min_p: bad, ..base }));
            assert!(!config(&CudaSampleCfg { presence_penalty: bad, ..base }));
        }
        for temp in [0.0, 1e-6, 1e-5] {
            assert!(!config(&CudaSampleCfg { temp, ..base }));
        }
        assert!(!config(&CudaSampleCfg { top_p: 0.0, ..base }));
        assert!(!config(&CudaSampleCfg { top_p: 1.01, ..base }));
        assert!(!config(&CudaSampleCfg { min_p: 1.01, ..base }));
        assert!(!config(&CudaSampleCfg { presence_penalty: 1.0, ..base }));
    }

    #[test]
    fn qwen4_gpu_row_sample_accepts_default_qwen4_and_openai_sampling_on_tp1() {
        let qwen_def = CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        let oai_def = CudaSampleCfg { temp: 0.7, top_k: 0, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        let greedy = CudaSampleCfg { temp: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0, presence_penalty: 0.0 };
        assert!(super::can_gpu_row_sample(true, 1, &qwen_def));
        assert!(super::can_gpu_row_sample(true, 1, &oai_def));
        assert!(!super::can_gpu_row_sample(true, 1, &greedy));
        assert!(!super::can_gpu_row_sample(false, 1, &qwen_def)); // TP=2 uses tp2_sample_topk
        assert!(!super::can_gpu_row_sample(true, 2, &qwen_def));  // PP>1 excluded
    }

    #[test]
    fn qwen4_dflash_unpacked_lm_head_guard_covers_q6kp_and_nvfp4_rep_not_q8p() {
        assert!(!super::dflash_needs_unpacked_lm_head(false, false)); // plain or Q8P (codes untouched)
        assert!(super::dflash_needs_unpacked_lm_head(true, false));   // Q6KP splits hi4/lo2
        assert!(super::dflash_needs_unpacked_lm_head(false, true));   // NVFP4 MMA tile repack
    }

    #[test]
    fn qwen4_dflash_verify_warm_mask_and_q6kp_shard_slice() {
        assert_eq!(dflash_head_slice_range(0, 124160, 248320, true), (0, 124160));
        assert_eq!(dflash_head_slice_range(124160, 124160, 248320, true), (124160, 124160));
        assert_eq!(dflash_head_slice_range(0, 248320, 248320, false), (0, 248320));

        let sync = TpDraftSync::new();
        let blk = [101u32, 202, 303, 404, 505, 606, 707, 808];
        sync.publish_batch(1, 8, 7, &blk);
        let mut recv = [0u32; 16];
        let got = sync.wait_batch(1, &mut recv);
        assert_eq!(got, Some((8, 7)));
        assert_eq!(&recv[..8], &blk);
    }

    #[test]
    fn qwen4_dflash_sync_and_degraded_restore_invariants() {
        // Cold start (`tok_hist` empty, `committed_len == 0` after `reset` / `reset_live`) is synced on Rank 0.
        assert!(is_dflash_len_synced(true, 0, 0));
        // Warm restore with valid DFlash KV snapshot (`committed_len == l`) stays synced.
        assert!(is_dflash_len_synced(true, 64, 64));
        // Trunk-only anchor restore resets DFlash (`committed_len = 0`) while keeping trunk length `l = 64`
        // across TP ranks, marking DFlash unsynced so decode degrades cleanly without TP=2 deadlock.
        assert!(!is_dflash_len_synced(true, 64, 0));
        // Plain/sampled fallback steps advance `tok_hist` past `committed_len` -> unsynced.
        assert!(!is_dflash_len_synced(true, 80, 64));
        // Without a loaded DFlash drafter (or on TP=2 Rank 1 worker), `dflash_is_synced` is false.
        assert!(!is_dflash_len_synced(false, 0, 0));
        assert!(!is_dflash_len_synced(false, 64, 64));
    }

    #[test]
    fn qwen4_host_prefix_tier_is_identical_across_tp_and_middle_pp_stages() {
        // PP=4 x TP=2 (world_size=8): Stage 0 and Stage 3 pin 300 MiB `embed_w` each (600 MiB total unique),
        // while middle Stages 1 & 2 hold no `embed_w`. Sampling net per-rank budget once gives every rank
        // the exact same `CacheConfig` and `host_bank_max_tokens`.
        let unique_pinned = 600 << 20;
        let per_rank_budget = crate::runtime::compute_host_prefix_cache_budget_from_envelope(
            Some(24 << 30),
            None,
            8,
            unique_pinned,
        );
        let anchor_bytes = 24 << 20;
        let page_bytes = 8 << 20;
        let ctx_aligned = 32768;
        let tier_stage0 = plan_q4_host_prefix_tier(per_rank_budget, anchor_bytes, page_bytes, ctx_aligned, None);
        let tier_middle = plan_q4_host_prefix_tier(per_rank_budget, anchor_bytes, page_bytes, ctx_aligned, None);
        assert_eq!(tier_stage0, tier_middle);
        assert!(tier_stage0.0 > 0, "expected host anchor slots from net budget");
        assert!(tier_stage0.1 >= 2 && tier_stage0.2 && tier_stage0.3 >= Q4_HOST_KV_PAGE_TOKS);
    }

    #[test]
    fn qwen4_async_ple_prefill_splits_chunks_at_mid_prefill_anchors() {
        let anchors = vec![
            (512, prefix_cache::AnchorKind::Structural),
            (1600, prefix_cache::AnchorKind::Periodic),
        ];
        // Starting at `pos0 = 128`, `prompt_len = 2000`, `chunk = 1024`:
        // - chunk 0 at pos 128 splits at anchor 512 -> take = 384 (off 0..384, pos -> 512)
        // - chunk 1 at pos 512 takes full 1024 (< 1600 - 512 = 1088) -> take = 1024 (off 384..1408, pos -> 1536)
        // - chunk 2 at pos 1536 splits at anchor 1600 -> take = 64 (off 1408..1472, pos -> 1600)
        // - chunk 3 at pos 1600 finishes remainder -> take = 528 (off 1472..2000, pos -> 2128)
        let splits = plan_q4_prefill_chunk_takes(128, 2000, 1024, &anchors);
        assert_eq!(splits, vec![(0, 384), (384, 1024), (1408, 64), (1472, 528)]);
    }

    #[test]
    fn qwen4_qsa_indexer_layer_ranges_split_trunk_and_mtp_aux() {
        // Trunk-only save/restore touches `0..n_qsa_trunk` and leaves MTP indexer layer `n_qsa_trunk` untouched.
        assert_eq!(q4_qsa_layer_ranges(10, 11, true, false), (0..10, 0..0));
        // Aux-only upgrade touches ONLY MTP indexer layer `10..11`.
        assert_eq!(q4_qsa_layer_ranges(10, 11, false, true), (0..0, 10..11));
        // Combined trunk + aux touches both disjoint ranges.
        assert_eq!(q4_qsa_layer_ranges(10, 11, true, true), (0..10, 10..11));
        // Model without MTP (`n_qsa_total == n_qsa_trunk`) has empty aux range.
        assert_eq!(q4_qsa_layer_ranges(10, 10, true, true), (0..10, 10..10));
    }

    #[test]
    fn qwen4_dflash_suffix_extension_and_prediction_reset_isolation() {
        let mut st = Q4SuffixTable::new();
        let pred: Vec<u32> = (1..=16).map(|x| x * 10).collect(); // [10, 20, ..., 160]
        let shadow: Vec<u32> = vec![500, 501, 502, 503, 504, 505];
        st.push_seed_view(&pred);
        st.push_seed_view(&shadow);
        // Live prompt ends with 5-token match `[10, 20, 30, 40, 50]`, cur_tok = `60` (`6`-token match -> [70..=160])
        st.push_tokens(&[999, 998, 10, 20, 30, 40, 50]);

        let mut drafts = [0u32; 15];
        let (mlen, nd) = st.try_draft_upto(60, 6, &mut drafts);
        assert_eq!(mlen, 6);
        // Must copy `[70..=160]` (10 tokens) and STOP before the `u32::MAX` sentinel!
        assert_eq!(nd, 10);
        assert_eq!(&drafts[..nd], &[70, 80, 90, 100, 110, 120, 130, 140, 150, 160]);
        assert!(drafts[..nd].iter().all(|&t| t != u32::MAX));

        // Extending an 8-token DFlash block ending in `[20, 30, 40, 50]` out to `max_len = 16`
        let mut blk = [0u32; 16];
        blk[..8].copy_from_slice(&[777, 778, 779, 780, 20, 30, 40, 50]);
        let ext_len = st.try_extend(&mut blk, 8, 16);
        assert_eq!(ext_len, 16);
        assert_eq!(&blk[8..16], &[60, 70, 80, 90, 100, 110, 120, 130]);

        // Extending near the end of `shadow` (`[500, 501, 502, 503]` -> only `[504, 505]` before sentinel!)
        let mut blk_tail = [0u32; 16];
        blk_tail[..8].copy_from_slice(&[1, 2, 3, 4, 500, 501, 502, 503]);
        let ext_tail = st.try_extend(&mut blk_tail, 8, 16);
        assert_eq!(ext_tail, 10);
        assert_eq!(&blk_tail[8..10], &[504, 505]);

        // Subsequent request without `prediction` must leave zero stale prediction/shadow matches
        st.clear();
        st.push_tokens(&[1, 2, 3, 10, 20, 30, 40, 50]);
        let (mlen2, nd2) = st.try_draft_upto(60, 6, &mut drafts);
        assert_eq!((mlen2, nd2), (0, 0));
    }

    #[test]
    fn gguf_kv_plan_stays_in_vram_when_kv_fits() {
        const GIB: usize = 1usize << 30;
        let use_host = plan_gguf_kv_tier(HostKvMode::Auto, false, 2 * GIB, 4 * GIB, 32 * GIB).unwrap();
        assert!(!use_host);
    }

    #[test]
    fn gguf_kv_plan_auto_spills_when_vram_tight_and_host_fits() {
        const GIB: usize = 1usize << 30;
        let use_host = plan_gguf_kv_tier(HostKvMode::Auto, false, 11 * GIB, 2 * GIB, 32 * GIB).unwrap();
        assert!(use_host);
    }

    #[test]
    fn gguf_kv_plan_never_auto_spills_on_integrated_uma() {
        const GIB: usize = 1usize << 30;
        let auto_use = plan_gguf_kv_tier(HostKvMode::Auto, true, 11 * GIB, 2 * GIB, 64 * GIB).unwrap();
        assert!(!auto_use);
        let forced_use = plan_gguf_kv_tier(HostKvMode::ForceOn, true, 11 * GIB, 2 * GIB, 64 * GIB).unwrap();
        assert!(forced_use);
    }

    #[test]
    fn gguf_kv_plan_errors_cleanly_when_exceeds_both_vram_and_host_budget() {
        const GIB: usize = 1usize << 30;
        let auto_err = plan_gguf_kv_tier(HostKvMode::Auto, false, 11 * GIB, 1 * GIB, 4 * GIB).unwrap_err();
        let auto_msg = format!("{auto_err:#}");
        assert!(auto_msg.contains("11.00") && auto_msg.contains("4.00"), "unexpected err: {auto_msg}");

        let forced_err = plan_gguf_kv_tier(HostKvMode::ForceOn, false, 11 * GIB, 20 * GIB, 4 * GIB).unwrap_err();
        assert!(format!("{forced_err:#}").to_ascii_lowercase().contains("host kv"));
    }

    #[test]
    fn gguf_host_kv_reduces_prefix_cache_host_budget() {
        const GIB: usize = 1usize << 30;
        // 24 GiB host: prefix cache budget = 4 GiB, host KV budget = 12 GiB.
        // With 11 GiB live host KV, remaining host headroom is 1 GiB -> prefix cache shrinks to 1 GiB
        // so live host KV + prefix cache never exceeds 12 GiB.
        assert_eq!(
            effective_prefix_host_budget_after_host_kv(4 * GIB, 12 * GIB, true, 11 * GIB),
            1 * GIB
        );
        // On a 128 GiB host (prefix=8 GiB, host_kv_budget=64 GiB), 11 GiB live KV leaves 53 GiB -> prefix keeps 8 GiB.
        assert_eq!(
            effective_prefix_host_budget_after_host_kv(8 * GIB, 64 * GIB, true, 11 * GIB),
            8 * GIB
        );
        // When live KV stays in VRAM, prefix cache budget is untouched.
        assert_eq!(
            effective_prefix_host_budget_after_host_kv(4 * GIB, 12 * GIB, false, 11 * GIB),
            4 * GIB
        );
    }

    #[test]
    fn gguf_prefill_stage_cap_fits_256k_on_16gb_card_and_disables_when_vram_kv() {
        const MIB: usize = 1usize << 20;
        let kv_tok_bytes = 2 * 2 * 68 * 4; // 1,088 B/tok Q8_0
        assert_eq!(choose_gguf_prefill_stage_tok_cap(false, 262_144, kv_tok_bytes, 2048 * MIB), 0);
        // 1x 5060 Ti @ 256K has ~1,100 MiB free -> 272 MiB 1-layer staging covers full 262,144 tokens!
        assert_eq!(
            choose_gguf_prefill_stage_tok_cap(true, 262_144, kv_tok_bytes, 1100 * MIB),
            262_144
        );
        // Very tight card (200 MiB free) -> 0 (falls back cleanly to direct UVA)
        assert_eq!(choose_gguf_prefill_stage_tok_cap(true, 262_144, kv_tok_bytes, 200 * MIB), 0);
    }

    #[test]
    fn tp_draft_sync_remote_round_trip_and_abort() -> Result<()> {
        if !crate::runtime::has_cuda_gpu()
            || crate::rdma::IbvLib::load().is_err()
            || crate::rdma::discover_roce_rails(None).map_or(true, |r| r.is_empty())
        {
            eprintln!("[skip] tp_draft_sync_remote_round_trip_and_abort: no CUDA/RoCEv2");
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
                Tp2Comm::open_rdma(&ctx1, 1, 2048, 8, |hs1| {
                    tx10.send(hs1).map_err(|e| anyhow::anyhow!("{e}"))?;
                    rx01.recv().map_err(|e| anyhow::anyhow!("{e}"))
                })
            });
            let (c0, mb0) = Tp2Comm::open_rdma(&ctx0, 0, 2048, 8, |hs0| {
                tx01.send(hs0).map_err(|e| anyhow::anyhow!("{e}"))?;
                rx10.recv().map_err(|e| anyhow::anyhow!("{e}"))
            })?;
            let (c1, mb1) = h1.join().expect("rank1 open_rdma")?;
            Ok((c0, mb0, c1, mb1))
        })?;

        let sync0 = TpDraftSync::new_remote(Arc::clone(&mb0), true, 1);
        let sync1 = TpDraftSync::new_remote(Arc::clone(&mb1), false, 1);

        // 1. Round-trip publish_batch / wait_batch and publish_post / wait_post across 3 rounds
        for r in 1u64..=3 {
            let blk = [
                100 + r as u32,
                200 + r as u32,
                300 + r as u32,
                400 + r as u32,
                500 + r as u32,
                600 + r as u32,
                700 + r as u32,
                800 + r as u32,
            ];
            sync0.publish_batch(r, 8, 7, &blk);
            let mut recv = [0u32; 16];
            assert_eq!(sync1.wait_batch(r, &mut recv), Some((8, 7)));
            assert_eq!(&recv[..8], &blk);

            sync0.publish_post(r, 1, (r as usize).min(3), r % 2 == 1);
            assert_eq!(sync1.wait_post(r), Some((1, (r as usize).min(3), r % 2 == 1)));
        }

        // 2. Per-epoch remote abort unblocks a waiting Rank 1 without poisoning subsequent epochs
        let sync0_ref = &sync0;
        let sync1_ref = &sync1;
        std::thread::scope(|s| {
            let waiter = s.spawn(move || {
                let mut recv = [0u32; 16];
                sync1_ref.wait_batch(4, &mut recv)
            });
            std::thread::sleep(std::time::Duration::from_millis(5));
            sync0_ref.abort();
            assert_eq!(waiter.join().expect("waiter"), None);
        });

        // 3. After reset() (next epoch), round-trip works again cleanly
        sync0.reset();
        sync1.reset();
        let blk2 = [42u32, 43, 44];
        sync0.publish_batch(1, 3, 2, &blk2);
        let mut recv2 = [0u32; 16];
        assert_eq!(sync1.wait_batch(1, &mut recv2), Some((3, 2)));
        assert_eq!(&recv2[..3], &blk2);

        // 3b. Round mismatch (e.g. peer published round 3 while waiter expects round 2) is rejected
        sync0.publish_batch(3, 3, 2, &blk2);
        let mut recv_bad = [0u32; 16];
        assert_eq!(sync1.wait_batch(2, &mut recv_bad), None);
        sync0.publish_post(3, 1, 2, true);
        assert_eq!(sync1.wait_post(2), None);

        // 4. Local-side abort on Rank 1 poisons mailbox and unblocks wait_post immediately
        let sync1_b = Arc::new(TpDraftSync::new_remote(Arc::clone(&mb1), false, 3));
        let sync1_b_cl = Arc::clone(&sync1_b);
        let waiter2 = std::thread::spawn(move || sync1_b_cl.wait_post(1));
        std::thread::sleep(std::time::Duration::from_millis(5));
        sync1_b.abort();
        assert_eq!(waiter2.join().expect("waiter2"), None);
        Ok(())
    }
}
