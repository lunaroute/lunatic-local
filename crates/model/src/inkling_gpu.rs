//! Full GPU decode graph for Inkling 2 Mini (`inkling2_loop`).
//!
//! Architecture:
//! - 24 physical layers uploaded ONCE from the faithful `.qsc` sidecar (~14.2 GiB),
//!   reused across 48 logical visits (prelude 0..6, 3-pass core 6..18, epilogue 18..24).
//! - 40 SWA f16-KV ring slots (fixed 160 MiB) + 8 full-attn f16-KV slots (64 MiB @ ctx 2048).
//! - All matvecs via dp4a (`gemv_q8`, `gemv_kq`, `gemv_nvfp4_id` with folded scales +
//!   routing weights, `gemv_id_misc` for the 8 non-NVFP4 expert tensors) + fast F32 matvec.
//! - All Inkling-2 chains fused in `ink_ops` + on-the-fly relative-bias zero-sink `ink_attn`.
//! - Single Vulkan submission per token, zero CPU splits.

use crate::dspark_gpu::DsparkGpu;
use crate::inkling::InklingConfig;
use crate::sample::{accept_or_resample_f32, sample as sample_logits, sample_penalized, PresencePenalty, Rng, SampleCfg};

#[derive(Debug, Default, Clone, Copy)]
pub struct SpecStats {
    pub drafted: usize,
    pub accepted: usize,
    pub rounds: usize,
    pub prefill_secs: f64,
    pub draft_secs: f64,
    pub inject_secs: f64,
    pub verify_secs: f64,
    /// Filled by the Qwen4 decode loop only.
    pub log: crate::qwen4_spec::DecodeLog,
}
use anyhow::{bail, ensure, Context, Result};
use gguf::Gguf;
use kernels::inkling::*;
use std::io::Write as _;
use std::path::{Path, PathBuf};
use quant::{dequant_row, Canonical};
use sidecar::Sidecar;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::OnceLock;
use vk::{Buf, Gpu, Item, Pipe, RecordedCmd};

/// Vulkan batches match the decode arithmetic but still process one row per warp.
fn nvfp4_rows_per_group(m: u32, two_rows: bool) -> u32 {
    if two_rows && (m == 1 || cfg!(target_os = "macos")) { 16 } else { 8 }
}

fn nvfp4_two_rows() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("LUNATIC_NVFP4_TWO_ROWS").map(|v| v != "0").unwrap_or(true))
}

pub(crate) fn q8_two_rows(gpu: &Gpu) -> bool {
    static ON: OnceLock<Option<bool>> = OnceLock::new();
    // Two-row Q8 breaks batched greedy parity on Xe.
    ON.get_or_init(|| std::env::var("LUNATIC_Q8_TWO_ROWS").ok().map(|v| v != "0"))
        .unwrap_or(!(cfg!(target_os = "linux") && gpu.coopmat.f16_m == 8))
}

/// `LUNATIC_PREFIX_CACHE` (default ON): snapshot the prefill-written target (+ draft)
/// state at the end of prefill so multi-turn chats restore the shared prefix instead of
/// re-prefilling it. `=0` reverts to always-cold prefill.
fn prefix_cache_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LUNATIC_PREFIX_CACHE")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true)
    })
}

const PREFIX_CACHE_MIN_BYTES: usize = 1536 * 1024 * 1024; // 1.5 GiB floor
const PREFIX_CACHE_MAX_CAP_BYTES: usize = 8192 * 1024 * 1024; // 8 GiB ceiling
// Raised from 3: the anchor plan (`base_end` / `pre_gen_end` structural anchors plus one
// interior chunk-grid entry) fills a 3-entry cache by itself and would evict them under itself.
const PREFIX_CACHE_MAX_ENTRIES: usize = 6;

/// Compute the byte budget for `InklingPrefixCache` from `LUNATIC_PREFIX_CACHE_MB`
/// or `max_mem_alloc_size / 12`, clamped to `[1.5 GiB, 8 GiB]`.
fn compute_prefix_cache_max_bytes(max_mem_alloc_size: u64, env_mb: Option<&str>) -> usize {
    if let Some(raw) = env_mb {
        if let Ok(mb) = raw.trim().parse::<usize>() {
            return mb.saturating_mul(1024 * 1024);
        }
    }
    let scaled = usize::try_from(max_mem_alloc_size / 12).unwrap_or(usize::MAX);
    scaled.clamp(PREFIX_CACHE_MIN_BYTES, PREFIX_CACHE_MAX_CAP_BYTES)
}

fn prefix_cache_max_bytes(gpu: &Gpu) -> usize {
    let env_val = std::env::var("LUNATIC_PREFIX_CACHE_MB").ok();
    compute_prefix_cache_max_bytes(gpu.max_mem_alloc_size, env_val.as_deref())
}

/// Prefill-written state at a prefix boundary: conv planes, the SWA KV ring (whole,
/// it wraps), full-attn KV rows `[0, p)` per visit, and the draft snapshot.
/// Restoring this and prefilling the suffix is bit-identical to a cold full prefill
/// (same kernels, same chunking, same reduction order for the restored rows).
fn draft_snapshot_bytes(d: &crate::dspark_gpu::DraftPrefixSnapshot) -> usize {
    d.k_rows.iter().map(Vec::len).sum::<usize>()
        + d.v_rows.iter().map(Vec::len).sum::<usize>()
        + d.f_rnn.len()
        + d.state_w1.len()
}

struct InklingPrefixEntry {
    tokens: Vec<u32>,
    conv: Vec<u8>,
    swa_k: Vec<u8>,
    swa_v: Vec<u8>,
    full_k: Vec<Vec<u8>>,
    full_v: Vec<Vec<u8>>,
    draft: Option<crate::dspark_gpu::DraftPrefixSnapshot>,
    kind: prefix_cache::AnchorKind,
    approx_bytes: usize,
    last_used_tick: u64,
}

struct InklingPrefixCache {
    entries: Vec<InklingPrefixEntry>,
    total_bytes: usize,
    max_bytes: usize,
    tick: u64,
}

impl InklingPrefixCache {
    fn new(max_bytes: usize) -> Self {
        Self { entries: Vec::new(), total_bytes: 0, max_bytes, tick: 0 }
    }

    #[cfg(test)]
    fn find_best(&mut self, ids: &[u32]) -> Option<usize> {
        self.find_best_ex(ids, false, false).0
    }

    /// Longest cached strict prefix of `ids` (or exact match when `allow_exact` is true).
    /// An entry equal to `ids` is unusable (no suffix to prefill, hence no logits for token 0).
    /// When `require_draft` is true, entries without a `DsparkGpu` snapshot are skipped so a
    /// draft-less cache entry (e.g. from `eval_logits_batch`) never leaves stale draft state.
    ///
    /// Returns the miss-attribution report alongside the index, so a caller can publish what the
    /// restore actually reused.
    fn find_best_ex(
        &mut self,
        ids: &[u32],
        allow_exact: bool,
        require_draft: bool,
    ) -> (Option<usize>, prefix_cache::PrefixReport) {
        let mut best: Option<(usize, usize)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            let l = e.tokens.len();
            if l == 0 || if allow_exact { l > ids.len() } else { l >= ids.len() } {
                continue;
            }
            if require_draft && e.draft.is_none() {
                continue;
            }
            if ids[..l] != e.tokens[..] {
                continue;
            }
            if best.map_or(true, |(_, bl)| l > bl) {
                best = Some((i, l));
            }
        }
        let restored = best.map(|(_, l)| l).unwrap_or(0);
        let report = self.report_for(ids, restored, require_draft);
        let idx = best.map(|(i, _)| {
            self.tick += 1;
            self.entries[i].last_used_tick = self.tick;
            i
        });
        (idx, report)
    }

    /// Attributed report for a restore of `restored` tokens. `restored == 0` after a failed
    /// restore, so a published report never claims tokens the request did not get.
    fn report_for(&self, ids: &[u32], restored: usize, need_draft: bool) -> prefix_cache::PrefixReport {
        let had_mode_mismatch = need_draft
            && self.entries.iter().any(|e| {
                let l = e.tokens.len();
                l > 0 && l < ids.len() && ids[..l] == e.tokens[..] && e.draft.is_none()
            });
        prefix_cache::build_simple_report(
            ids,
            restored,
            self.entries.iter().map(|e| e.tokens.as_slice()),
            had_mode_mismatch && restored == 0,
            false,
            false,
        )
    }

    fn reusable_len(&self, ids: &[u32], need_draft: bool) -> usize {
        self.entries
            .iter()
            .filter(|e| {
                let l = e.tokens.len();
                l > 0 && l < ids.len() && (!need_draft || e.draft.is_some()) && ids[..l] == e.tokens[..]
            })
            .map(|e| e.tokens.len())
            .max()
            .unwrap_or(0)
    }

    fn insert(&mut self, mut e: InklingPrefixEntry) {
        if self.max_bytes == 0 || e.tokens.is_empty() || e.approx_bytes > self.max_bytes {
            return;
        }
        self.tick += 1;
        e.last_used_tick = self.tick;
        if let Some(pos) = self.entries.iter().position(|x| x.tokens == e.tokens) {
            // A draft-less re-insert (e.g. a decision or non-draft call) keeps the existing draft
            // snapshot: same tokens => same prefill-written draft state.
            if e.draft.is_none() {
                if let Some(d) = self.entries[pos].draft.take() {
                    e.approx_bytes = e.approx_bytes.saturating_add(draft_snapshot_bytes(&d));
                    e.draft = Some(d);
                }
            }
            let remaining = self.total_bytes.saturating_sub(self.entries[pos].approx_bytes);
            // A re-insert of the same tokens never downgrades the anchor's eviction priority.
            e.kind = e.kind.max(self.entries[pos].kind);
            if e.approx_bytes <= self.max_bytes && remaining.saturating_add(e.approx_bytes) <= self.max_bytes {
                self.total_bytes = remaining.saturating_add(e.approx_bytes);
                self.entries[pos] = e;
                return;
            }
            let removed = self.entries.swap_remove(pos);
            self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes);
            if e.approx_bytes > self.max_bytes {
                return;
            }
        }
        if e.kind != prefix_cache::AnchorKind::PinnedBase {
            let pinned_count = self
                .entries
                .iter()
                .filter(|x| x.kind == prefix_cache::AnchorKind::PinnedBase)
                .count();
            let pinned_bytes: usize = self
                .entries
                .iter()
                .filter(|x| x.kind == prefix_cache::AnchorKind::PinnedBase)
                .map(|x| x.approx_bytes)
                .sum();
            if pinned_count >= PREFIX_CACHE_MAX_ENTRIES
                || pinned_bytes.saturating_add(e.approx_bytes) > self.max_bytes
            {
                return;
            }
        }
        while !self.entries.is_empty()
            && (self.entries.len() >= PREFIX_CACHE_MAX_ENTRIES
                || self.total_bytes.saturating_add(e.approx_bytes) > self.max_bytes)
        {
            let Some(victim) = self
                .entries
                .iter()
                .enumerate()
                .filter(|(_, x)| {
                    x.kind != prefix_cache::AnchorKind::PinnedBase
                        || e.kind == prefix_cache::AnchorKind::PinnedBase
                })
                .min_by_key(|(_, x)| (x.kind, x.last_used_tick))
                .map(|(i, _)| i)
            else {
                return;
            };
            let removed = self.entries.swap_remove(victim);
            self.total_bytes = self.total_bytes.saturating_sub(removed.approx_bytes);
        }
        self.total_bytes = self.total_bytes.saturating_add(e.approx_bytes);
        self.entries.push(e);
    }
}


/// Static step: (pipe_idx, push_bytes, gx, gy, barrier_before)
struct InkStep(usize, Vec<u8>, u32, u32, bool);

enum PrefillOp {
    PerTok { pi: usize, push: Vec<u8>, gx: u32, mul8: bool, bar: bool },
    Gemm { pi: usize, n_rows: u32, n_blocks: u32, tile_n: u32, bar: bool },
    F32Gemv { pi: usize, rows: u32, k: u32, x_off: u32, x_stride: u32, bar: bool },
    GateQ8 { pi: usize, rows: u32, k: u32 },
    LoopUp { pi: usize, e: u32, c_off: u32, m_off: u32, d_off: u32, up_strides: u32, bar: bool },
    KvPrep { pi: usize, pc_base: PcInkKvPrep, seq_kv_pages: u32, gx: u32, bar: bool },
    ShortConv { pi: usize, pi_seg: usize, e: u32, st_off: u32, flags: u32, sc: f32, bar: bool },
    MoeGroup { pi: usize, bar: bool },
    MoeGemm { pi: usize, push: Vec<u8>, gx: u32, nvfp4: bool, bar: bool },
    MiscDense { pi: usize, push: Vec<u8>, gx: u32, mul8: bool, bar: bool },
    AttnPrefill { pi: usize, pi_ragged: usize, pc_base: PcInkAttn, seq_kv_pages: u32, gx: u32, bar: bool },
    FillZero { bi: usize, words_per_tok: u32, bar: bool },
}

struct VerifyOutHead {
    p_mnq: usize,
    p_lm: usize,
    lm_tile_n: u32,
    lm_blocks: u32,
    lm_is_misc: bool,
    lm_push_fixed: Vec<u8>,
    p_sc: usize,
    p_red: usize,
    i_argmax: usize,
    n_blocks_end: u32,
}

struct PrefillPlan {
    t_cap: usize,
    moe_tile_m: u32,
    attn_br: u32,
    bufs: Vec<Buf>,
    pipes: Vec<Pipe>,
    ops: Vec<PrefillOp>,
    v_head: Option<VerifyOutHead>,
    /// Pre-recorded full-chunk command buffers split across submissions to stay well under AMDGPU's 2s TDR timeout.
    cmd_full: Vec<RecordedCmd>,
    i_cur: usize,
    i_frame: usize,
    i_blocks: usize,
    i_taps: usize,
}

#[derive(Clone, Copy)]
enum PrefillBatchMode {
    Standard { snap_floats: u32 },
    MultiSeq { snap_floats: u32, ms_conv_f1: f32 },
    Segmented { meta_u32_off: u32, n_segs: u32, max_seg_len: u32 },
}

impl PrefillPlan {
    fn max_tiles(t: usize, tile_m: u32) -> u32 {
        let slots = t * 8;
        slots.min(128 + slots / (tile_m as usize) + 1) as u32
    }

    fn build_pushes(&self, t: usize) -> Vec<Vec<u8>> {
        self.build_pushes_ex(t, PrefillBatchMode::Standard { snap_floats: 0 })
    }

    fn build_pushes_mode(&self, t: usize, snap_floats: u32, ms_conv_f1: Option<f32>) -> Vec<Vec<u8>> {
        let mode = match ms_conv_f1 {
            Some(f1) => PrefillBatchMode::MultiSeq { snap_floats, ms_conv_f1: f1 },
            None => PrefillBatchMode::Standard { snap_floats },
        };
        self.build_pushes_ex(t, mode)
    }

    fn build_pushes_segmented(&self, t: usize, n_segs: u32, meta_u32_off: u32) -> Vec<Vec<u8>> {
        self.build_pushes_ex(
            t,
            PrefillBatchMode::Segmented { meta_u32_off, n_segs, max_seg_len: t as u32 },
        )
    }

    fn build_pushes_ex(&self, t: usize, mode: PrefillBatchMode) -> Vec<Vec<u8>> {
        let t_u32 = t as u32;
        let snap_floats = match mode {
            PrefillBatchMode::Standard { snap_floats } | PrefillBatchMode::MultiSeq { snap_floats, .. } => snap_floats,
            PrefillBatchMode::Segmented { .. } => 0,
        };
        let kv_snap_hi = (snap_floats / 64) << 16;
        self.ops
            .iter()
            .map(|op| match op {
                PrefillOp::PerTok { push, .. } | PrefillOp::MoeGemm { push, .. } | PrefillOp::MiscDense { push, .. } => push.clone(),
                PrefillOp::Gemm { n_rows, n_blocks, .. } => bytemuck::bytes_of(&PcGemm {
                    n_rows: *n_rows,
                    n_blocks: *n_blocks,
                    n_tok: t_u32,
                    pad: 0,
                })
                .to_vec(),
                PrefillOp::F32Gemv { rows, k, x_off, x_stride, .. } => bytemuck::bytes_of(&PcGemmF32 {
                    n_rows: *rows,
                    k: *k,
                    x_off: *x_off,
                    n_tok: t_u32,
                    x_stride: *x_stride,
                })
                .to_vec(),
                PrefillOp::GateQ8 { rows, k, .. } => ink_op_push(OP_GATE_Q8_F32, *rows, *k, 0, t_u32 << 1, *k, 0.0, 0.0),
                PrefillOp::LoopUp { e, c_off, m_off, d_off, up_strides, .. } => ink_op_push(
                    OP_LOOP_CTRL_UP,
                    *e,
                    *c_off,
                    *m_off,
                    *d_off,
                    *up_strides,
                    t_u32 as f32,
                    0.0,
                ),
                PrefillOp::KvPrep { pc_base, seq_kv_pages, .. } => {
                    let mut pc = *pc_base;
                    match mode {
                        PrefillBatchMode::MultiSeq { .. } => {
                            pc.has_dyn |= 2;
                            pc.n_kv |= *seq_kv_pages << 8;
                        }
                        PrefillBatchMode::Segmented { n_segs, .. } if n_segs > 1 => {
                            pc.has_dyn |= 4;
                        }
                        PrefillBatchMode::Standard { .. } | PrefillBatchMode::Segmented { .. } => {}
                    }
                    pc.snap_stride = t_u32 | kv_snap_hi;
                    bytemuck::bytes_of(&pc).to_vec()
                }
                PrefillOp::ShortConv { e, st_off, flags, sc, .. } => match mode {
                    PrefillBatchMode::MultiSeq { ms_conv_f1, .. } => {
                        ink_op_push(OP_SHORT_CONV, *e, *st_off, 0, *flags | 16, t_u32, *sc, ms_conv_f1)
                    }
                    PrefillBatchMode::Segmented { meta_u32_off, .. } => {
                        ink_op_push(OP_SHORT_CONV, *e, *st_off, meta_u32_off, *flags | 32, t_u32, *sc, 0.0)
                    }
                    PrefillBatchMode::Standard { .. } => {
                        let a2 = if (*flags & 8) != 0 { snap_floats } else { 0 };
                        ink_op_push(OP_SHORT_CONV, *e, *st_off, a2, *flags, t_u32, *sc, 0.0)
                    }
                },
                PrefillOp::MoeGroup { .. } => ink_op_push(OP_MOE_GROUP, t_u32 * 8, self.moe_tile_m, 0, 0, 0, 0.0, 0.0),
                PrefillOp::AttnPrefill { pc_base, seq_kv_pages, .. } => {
                    let mut pc = *pc_base;
                    match mode {
                        PrefillBatchMode::MultiSeq { .. } => {
                            pc.use_frame = 3;
                            pc.pos = *seq_kv_pages;
                        }
                        PrefillBatchMode::Segmented { n_segs, .. } if n_segs > 1 => {
                            pc.use_frame = 4;
                            pc.pos = t_u32;
                        }
                        PrefillBatchMode::Standard { .. } | PrefillBatchMode::Segmented { .. } => {
                            pc.pos = t_u32;
                        }
                    }
                    bytemuck::bytes_of(&pc).to_vec()
                }
                PrefillOp::FillZero { .. } => Vec::new(),
            })
            .collect()
    }

    fn build_items<'a>(&'a self, pushes: &'a [Vec<u8>], t: usize) -> Vec<Item<'a>> {
        self.build_items_ex(pushes, t, PrefillBatchMode::Standard { snap_floats: 0 })
    }

    fn build_items_mode<'a>(&'a self, pushes: &'a [Vec<u8>], t: usize, multi_seq: bool) -> Vec<Item<'a>> {
        let mode = if multi_seq {
            PrefillBatchMode::MultiSeq { snap_floats: 0, ms_conv_f1: 0.0 }
        } else {
            PrefillBatchMode::Standard { snap_floats: 0 }
        };
        self.build_items_ex(pushes, t, mode)
    }

    fn build_items_segmented<'a>(
        &'a self,
        pushes: &'a [Vec<u8>],
        t: usize,
        n_segs: u32,
        max_seg_len: u32,
    ) -> Vec<Item<'a>> {
        self.build_items_ex(
            pushes,
            t,
            PrefillBatchMode::Segmented { meta_u32_off: 0, n_segs, max_seg_len },
        )
    }

    fn build_items_ex<'a>(&'a self, pushes: &'a [Vec<u8>], t: usize, mode: PrefillBatchMode) -> Vec<Item<'a>> {
        let t_u32 = t as u32;
        let gy_64 = t_u32.div_ceil(64);
        let gy_32 = t_u32.div_ceil(32);
        let mt = Self::max_tiles(t, self.moe_tile_m);
        let ro_conv = !matches!(mode, PrefillBatchMode::Standard { .. });
        let mut items = Vec::with_capacity(self.ops.len());
        for (op, push) in self.ops.iter().zip(pushes) {
            let item = match op {
                PrefillOp::PerTok { pi, gx, mul8, bar, .. } => {
                    Item::Dispatch2(&self.pipes[*pi], push, *gx, if *mul8 { t_u32 * 8 } else { t_u32 }, *bar)
                }
                PrefillOp::Gemm { pi, n_rows, tile_n, bar, .. } => {
                    Item::Dispatch2(&self.pipes[*pi], push, n_rows.div_ceil(*tile_n), gy_64, *bar)
                }
                PrefillOp::F32Gemv { pi, rows, bar, .. } => {
                    Item::Dispatch2(&self.pipes[*pi], push, rows.div_ceil(32), gy_64, *bar)
                }
                PrefillOp::GateQ8 { pi, rows, .. } => Item::Dispatch2(&self.pipes[*pi], push, rows.div_ceil(64), gy_64, false),
                PrefillOp::LoopUp { pi, e, bar, .. } => {
                    Item::Dispatch2(&self.pipes[*pi], push, e.div_ceil(64), gy_64, *bar)
                }
                PrefillOp::KvPrep { pi, gx, bar, .. } => Item::Dispatch2(&self.pipes[*pi], push, *gx, 1, *bar),
                PrefillOp::ShortConv { pi, pi_seg, e, flags, bar, .. } => {
                    if ro_conv && (*flags & 8) != 0 {
                        continue;
                    }
                    let gy = if ro_conv || (*flags & 8) != 0 { 1 } else { gy_32 };
                    let p_use = if matches!(mode, PrefillBatchMode::Segmented { .. }) { *pi_seg } else { *pi };
                    Item::Dispatch2(&self.pipes[p_use], push, e.div_ceil(256), gy, *bar)
                }
                PrefillOp::MoeGroup { pi, bar } => Item::Dispatch2(&self.pipes[*pi], push, 1, 1, *bar),
                PrefillOp::MoeGemm { pi, gx, bar, .. } => Item::Dispatch2(&self.pipes[*pi], push, *gx, mt, *bar),
                PrefillOp::MiscDense { pi, gx, mul8, bar, .. } => {
                    Item::Dispatch2(&self.pipes[*pi], push, *gx, if *mul8 { t_u32 * 8 } else { t_u32 }, *bar)
                }
                PrefillOp::AttnPrefill { pi, pi_ragged, gx, bar, .. } => match mode {
                    PrefillBatchMode::MultiSeq { .. } => {
                        Item::Dispatch2(&self.pipes[*pi_ragged], push, *gx, t_u32, *bar)
                    }
                    PrefillBatchMode::Segmented { n_segs, max_seg_len, .. } if n_segs > 1 => {
                        Item::Dispatch3(&self.pipes[*pi], push, *gx, max_seg_len.div_ceil(self.attn_br), n_segs, *bar)
                    }
                    PrefillBatchMode::Standard { .. } | PrefillBatchMode::Segmented { .. } => {
                        Item::Dispatch2(&self.pipes[*pi], push, *gx, t_u32.div_ceil(self.attn_br), *bar)
                    }
                },
                PrefillOp::FillZero { bi, words_per_tok, bar } => {
                    Item::Fill(&self.bufs[*bi], 0, (t_u32 as u64) * (*words_per_tok as u64) * 4, 0, *bar)
                }
            };
            items.push(item);
        }
        items
    }
}

/// Minimum prompt length cached in a batched slot's per-slot prefix snapshot (`--slots > 1`).
const INK_BATCH_PREFIX_MIN: usize = 16;

struct InkBatchSlotSnap {
    i_conv: usize,
    i_swa_k: usize,
    i_swa_v: usize,
}

pub struct InklingGpu {
    pub cfg: InklingConfig,
    pub ctx: u32,
    pub batch_m: usize,
    pub n_seq_slots: usize,
    pipes: Vec<Pipe>,
    keep: Vec<Buf>,
    steps: Vec<InkStep>,
    steps_batch: Option<Vec<InkStep>>,
    /// Pre-recorded reusable Vulkan command buffers (M=1 and M=2..=batch_m, zero per-token recording!)
    cmd_elided: RecordedCmd,
    cmd_full: RecordedCmd,
    cmd_batches: Vec<RecordedCmd>,
    /// Pre-recorded multi-sequence lockstep decode command buffers for B = 1..=8 independent slots!
    cmd_ms_batches: Vec<RecordedCmd>,
    conv_meta_slot: u32,
    swa_per_seq_pages: u32,
    swa_per_seq_bytes: u64,
    full_per_seq_pages: u32,
    msg_model_tok_id: Option<u32>,
    /// Per-slot frozen post-prefill conv/SWA snapshots (`--slots > 1`; empty when `LUNATIC_NO_BATCH_PREFIX=1`).
    slot_prefix_snaps: Vec<InkBatchSlotSnap>,
    slot_prefix_tokens: RefCell<Vec<Vec<u32>>>,
    last_batch_prefix_hits: RefCell<Vec<usize>>,
    /// Pre-recorded 4-step M=1 output head (DEPTH_MIX_NORM_Q -> lm_head -> softcap -> argmax)
    cmd_out_head_m1: RecordedCmd,
    /// Pre-recorded 1-copy command buffers committing conv_snap[0..batch_m] -> live conv_state (~36 us)
    cmd_commit_conv: Vec<RecordedCmd>,
    // key buffer indices in `keep`
    i_dummy: usize,
    i_tab: usize,
    i_ones_ws: usize,
    i_cur: usize,
    i_blocks: usize,
    i_frame: usize, // [pos0: u32, tau(pos0): f32, tau(pos0+1): f32, ...] (16 u32s)
    i_taps: usize,  // [m_cap][4][n_embd] f32 target taps at visits [5, 23, 41, 48]
    i_conv_state: usize,
    conv_state_bytes: usize,
    slot_conv_floats: usize,
    swa_ring: u32,
    swa_slot_idx: HashMap<usize, usize>,
    full_slot_idx: HashMap<usize, usize>,
    phys_layers: Vec<PhysLayer>,
    prefill_plan: OnceLock<PrefillPlan>,
    i_k_swa: usize,
    i_v_swa: usize,
    i_k_full: usize,
    i_v_full: usize,
    i_logits: usize,
    i_argmax: usize,
    i_out_rq_norm: usize,
    p_softcap: usize,
    lm_head_ci: usize,
    lm_head_pi: usize,
    lm_head_canon: Canonical,
    emb_row_bytes: usize,
    emb_canon: Canonical,
    /// Resident copy of `token_embd.weight` (~469 MB) so per-token lookups never hit SSD page faults
    emb_bytes: Vec<u8>,
    emb_norm_w: Vec<f32>,
    pub elide_barriers: bool,
    /// Prefill-boundary prefix cache (target + draft state); see `restore_prefix_or_reset`.
    prefix_cache: RefCell<InklingPrefixCache>,
    /// Prefix length restored by the last `restore_prefix_or_reset` (0 = cold start).
    last_prefix_len: Cell<usize>,
    prompt_hints: RefCell<prefix_cache::PromptHints>,
    last_prefix_report: RefCell<prefix_cache::PrefixReport>,
    kv_snapshot: Option<(PathBuf, [u64; 3])>,
}

fn ink_kv_snapshot_ident(path: &Path) -> [u64; 3] {
    let md = std::fs::metadata(path).ok();
    let name = path.file_name().map_or(&b""[..], |n| n.as_encoded_bytes());
    let mtime = md
        .as_ref()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    [prefix_cache::fnv1a64(name), md.as_ref().map_or(0, |m| m.len()), mtime]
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

fn upload_f32(keep: &mut Vec<Buf>, gpu: &Gpu, data: &[f32]) -> Result<usize> {
    let b = gpu.alloc((data.len().max(1) * 4) as u64)?;
    if !data.is_empty() {
        gpu.write_buf(&b, bytemuck::cast_slice(data))?;
    }
    keep.push(b);
    Ok(keep.len() - 1)
}

fn dequant_gguf_f32(g: &Gguf, name: &str) -> Result<Vec<f32>> {
    let t = g.tensors.iter().find(|t| t.name == name).with_context(|| format!("missing {name}"))?;
    let ne: usize = t.dims.iter().product::<u64>() as usize;
    let canon = Canonical::from_ggml(t.ty.context("unknown ggml type")?).context("unmapped type")?;
    let mut out = vec![0.0f32; ne];
    dequant_row(canon, g.tensor_bytes(name)?, &mut out);
    Ok(out)
}

/// Upload sidecar tensor (codes + params) once into `keep` (sharing `i_dummy` when params_len == 0).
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

    Ok((ci, pi, e.canonical, e.dims.clone()))
}

struct DenseW {
    ci: usize,
    pi: usize,
    canon: Canonical,
    k: u32,
    rows: u32,
}

#[derive(Clone, Copy)]
struct InkDecAux {
    i_dummy: usize,
    i_tab: usize,
    i_zero_ids: usize,
    i_ones_rw: usize,
    i_ones_ws: usize,
}

impl DenseW {
    /// Build a matvec pipe for batch size `m` reading `(q8, sa)` (or `x_f32` for F32) -> contiguous `[m][rows]` in `out`.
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
        x_off: u32,
        x_stride: u32,
        q8_mode: u32,
        aux: InkDecAux,
    ) -> Result<(usize, Vec<u8>, u32, u32)> {
        match self.canon {
            Canonical::Q8 => {
                let two_rows = m > 1 && q8_two_rows(gpu);
                let p = pipe_q8_m_rows(gpu, m, two_rows, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?;
                let pc = PcQ8 { n_rows: self.rows, n_blocks: self.k / 32, mode: q8_mode };
                let gx = if two_rows { self.rows.div_ceil(16) } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), gx, 1))
            }
            Canonical::Q2K | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                let p = if m == 1 {
                    kernels::inkling::pipe_kq_single(gpu, self.canon, self.k,
                        [&keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out]])?
                } else {
                    pipe_kq_contig_m(gpu, self.canon, m, &keep[self.ci], &keep[self.pi], &keep[q8], &keep[sa], &keep[out])?
                };
                let pc = kernels::PcL4t { n_rows: self.rows, n_blocks: self.k / 256 };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), 1))
            }
            Canonical::F32 if x_f32 != aux.i_dummy => {
                let d = &keep[self.pi];
                let p = pipe_ink_op_m(gpu, OP_GEMV_F32, m, &keep[self.ci], &keep[x_f32], &keep[out], d, d, d)?;
                let one_row = self.rows <= 128;
                let push = ink_op_push(OP_GEMV_F32, self.rows, self.k, x_off, one_row as u32, x_stride, 0.0, 0.0);
                let gx = if one_row { self.rows } else { self.rows.div_ceil(8) };
                Ok((push_pipe(pipes, p), push, gx, 1))
            }
            Canonical::Nvfp4 => {
                let p = pipe_nvfp4_id_m(
                    gpu,
                    1,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[aux.i_zero_ids],
                    &keep[aux.i_ones_ws],
                    &keep[aux.i_ones_rw],
                    &keep[out],
                )?;
                let pc = PcNvfp4Id {
                    n_rows: self.rows,
                    n_blocks64: self.k / 64,
                    act_stride_u32: self.k / 4,
                    sa_stride: self.k / 32,
                    apply_rw: 1,
                };
                Ok((push_pipe(pipes, p), bytemuck::bytes_of(&pc).to_vec(), self.rows.div_ceil(8), m))
            }
            other if kernels::qwen4::canonical_misc_fmt(other).is_some() || other == Canonical::F32 => {
                let fmt = kernels::qwen4::canonical_misc_fmt(other).unwrap_or(MISC_F32);
                let nb = if matches!(other, Canonical::Bf16 | Canonical::F16 | Canonical::F32) {
                    self.k / 32
                } else {
                    self.k / other.block_elems() as u32
                };
                let p = pipe_id_misc_m_tab(
                    gpu,
                    fmt,
                    1,
                    &keep[self.ci],
                    &keep[self.pi],
                    &keep[q8],
                    &keep[sa],
                    &keep[aux.i_zero_ids],
                    &keep[aux.i_ones_rw],
                    &keep[out],
                    &keep[aux.i_tab],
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
            other => bail!("unsupported dense weight format {other:?} in InklingGpu"),
        }
    }
}

struct PhysLayer {
    is_swa: bool,
    // norms & queries & clips & conv weights (f32 bufs in `keep`)
    i_res_q: Option<usize>,
    /// Packed [attn_res_query | attn_norm] for non-loop SWA fused DEPTH_MIX_NORM_Q
    i_res_q_norm: Option<usize>,
    i_ffn_res_q: usize,
    /// Packed [ffn_res_query | ffn_norm] for non-loop FFN fused DEPTH_MIX_NORM_Q
    i_ffn_res_q_norm: usize,
    i_attn_norm: Option<usize>,
    i_q_norm: Option<usize>,
    i_k_norm: Option<usize>,
    i_v_norm: Option<usize>,
    i_ffn_norm: usize,
    i_q_clip: usize,
    i_r_clip: usize,
    i_rel_bias: usize,
    i_k_conv: usize,
    i_v_conv: usize,
    i_attn_post_conv: usize,
    i_ffn_post_conv: usize,
    i_exp_bias: Option<usize>,
    // dense projections
    wq: DenseW,
    wk: DenseW,
    wv: DenseW,
    wo: DenseW,
    wgate: DenseW,
    wrel: DenseW,
    wsink: DenseW,
    wk_conv_proj: Option<DenseW>,
    wv_conv_proj: Option<DenseW>,
    wrouter: DenseW,
    // MoE expert weights (ci, pi, canon, optional scale buf)
    gu_exps: (usize, usize, Canonical, Option<usize>),
    dn_exps: (usize, usize, Canonical, Option<usize>),
    // loop weights (only for core_start..core_end)
    loop_msg_q: Option<usize>,
    loop_down: Option<[DenseW; 4]>,
    loop_gain: Option<[usize; 4]>,
    loop_forget: Option<[usize; 4]>,
}

impl PhysLayer {
    // Match the gate to the attention sink's input precision. When the
    // sink uses packed activations keep the gate on that same path.
    fn use_f32_gate(&self, gpu: &Gpu) -> bool {
        kernels::qwen4::use_qsa_wave32(gpu)
            && self.wgate.canon == Canonical::Q8 && self.wsink.canon == Canonical::F32
    }
}

impl InklingGpu {
    pub fn new(g: &Gguf, cfg: &InklingConfig, sc: &Sidecar, gpu: &Gpu, ctx: u32) -> Result<Self> {
        Self::new_with_batch(g, cfg, sc, gpu, ctx, 4)
    }

    pub fn new_with_batch(
        g: &Gguf,
        cfg: &InklingConfig,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        batch_m: usize,
    ) -> Result<Self> {
        let env_slots = std::env::var("LUNATIC_SLOTS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(1);
        Self::new_with_slots(g, cfg, sc, gpu, ctx, batch_m, env_slots)
    }

    pub fn new_with_slots(
        g: &Gguf,
        cfg: &InklingConfig,
        sc: &Sidecar,
        gpu: &Gpu,
        ctx: u32,
        batch_m: usize,
        req_slots: usize,
    ) -> Result<Self> {
        if batch_m > 8 {
            bail!("InklingGpu supports batch_m <= 8 (n_draft <= 7), got {batch_m}");
        }
        let e = cfg.n_embd;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let n_rel = cfg.n_relative;
        let n_ff = cfg.n_ff_exp;
        let n_exp = cfg.n_expert;
        let k_exp = cfg.n_expert_used;
        let ctx_pow2 = ctx.max(64).next_power_of_two();
        // Size SWA ring & cap n_seq_slots so no single KV storage buffer ever exceeds Vulkan's 4.00 GiB maxStorageBufferRange!
        let swa_extra = if req_slots > 24 {
            0
        } else if req_slots > 1 {
            512
        } else if gpu.device_local_heap_bytes() >= (24u64 << 30) && gpu.coop_mat_i8_rdna3 {
            2048
        } else {
            256
        };
        let swa_ring = if req_slots > 24 {
            cfg.n_swa.max(64).next_power_of_two() as u32
        } else {
            (cfg.n_swa + swa_extra.max(batch_m)).next_power_of_two() as u32
        };
        let kv_dim = nkv * hd;
        let kvw2 = (kv_dim / 2) as u64;
        let n_swa_layers = cfg.schedule().iter().filter(|&&(_, phys, _)| cfg.is_swa[phys]).count().max(1) as u64;
        let n_full_layers = (cfg.n_slots() as u64).saturating_sub(n_swa_layers).max(1);
        let swa_per_seq_bytes = n_swa_layers * swa_ring as u64 * kvw2 * 4;
        let full_per_seq_bytes = n_full_layers * ctx_pow2 as u64 * kvw2 * 4;
        let max_buf_bytes: u64 = 3840 << 20; // 3.75 GiB (< 4095 MiB maxStorageBufferRange)
        let max_by_swa = (max_buf_bytes / swa_per_seq_bytes.max(1)).max(1) as usize;
        let max_by_full = (max_buf_bytes / full_per_seq_bytes.max(1)).max(1) as usize;
        let n_seq_slots = req_slots.clamp(1, 64).min(max_by_swa).min(max_by_full);
        let m_cap = if n_seq_slots > 1 { batch_m.max(8) } else { batch_m.max(1) };

        if hd != 128 || n_rel != 16 || cfg.n_conv != 4 || cfg.gate_rank != 64 || k_exp != 8 {
            bail!(
                "InklingGpu specializes hd=128, n_rel=16, n_conv=4, gate_rank=64, k_exp=8; got {hd}/{n_rel}/{}/{}/{k_exp}",
                cfg.n_conv, cfg.gate_rank
            );
        }

        let mut keep: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();

        let i_dummy = alloc_f32(&mut keep, gpu, 4)?;
        let i_tab = {
            let tv = kernels::tables_u32();
            let b = gpu.alloc((tv.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&tv))?;
            keep.push(b);
            keep.len() - 1
        };
        let i_zero_ids = {
            let z = vec![0u32; m_cap.max(16)];
            let b = gpu.alloc((z.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&z))?;
            keep.push(b);
            keep.len() - 1
        };
        let i_ones_rw = upload_f32(&mut keep, gpu, &vec![1.0f32; m_cap.max(16)])?;
        let i_ones_ws = upload_f32(&mut keep, gpu, &vec![1.0f32; n_exp.max(1)])?;
        let dec_aux = InkDecAux { i_dummy, i_tab, i_zero_ids, i_ones_rw, i_ones_ws };
        let i_frame = alloc_f32(&mut keep, gpu, 6144)?; // [0..2048): pos0+taus, [2048..4096): pos[m], [4096..6144): seq_id[m]
        // Scratch / activation planes sized for m_cap (only ~21 MB total at m_cap=4!)
        let i_cur = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_ffn_inp = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_prelude = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_bank_out = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_blocks = alloc_f32(&mut keep, gpu, m_cap * 6 * e)?; // per tok: 0..3 = blocks, 4 = saved bank
        let i_mix_out = alloc_f32(&mut keep, gpu, m_cap * 3 * e)?; // Q, K, V inputs
        let i_ctrl_out = alloc_f32(&mut keep, gpu, m_cap * 3 * e)?; // Q, K, V post-loop-ctrl outputs
        let i_msg_out = alloc_f32(&mut keep, gpu, m_cap * 4 * e)?; // Q, K, V, FFN loop messages
        let i_ctrl_in = alloc_f32(&mut keep, gpu, m_cap * 4 * 2 * e)?; // [0..6*E] attn ctrls 0..2, [6*E..8*E] ffn ctrl 3
        let i_ctrl_h0 = alloc_f32(&mut keep, gpu, m_cap * cfg.gate_rank)?;
        let i_ctrl_h1 = alloc_f32(&mut keep, gpu, m_cap * cfg.gate_rank)?;
        let i_ctrl_h2 = alloc_f32(&mut keep, gpu, m_cap * cfg.gate_rank)?;
        let i_ctrl_h = [i_ctrl_h0, i_ctrl_h1, i_ctrl_h2];
        let i_ffn_mix = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_taps = alloc_f32(&mut keep, gpu, m_cap * 4 * e)?; // [m][4][E] target taps [5, 23, 41, 48]

        // Normed f32 + Q8/SA planes (up to 3 distinct attn inputs: 0=Q, 1=K, 2=V)
        let i_x0 = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_x1 = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_x2 = alloc_f32(&mut keep, gpu, m_cap * e)?;
        let i_q8_0 = alloc_f32(&mut keep, gpu, m_cap * (e / 4))?;
        let i_sa_0 = alloc_f32(&mut keep, gpu, m_cap * (e / 32))?;
        let i_q8_1 = alloc_f32(&mut keep, gpu, m_cap * (e / 4))?;
        let i_sa_1 = alloc_f32(&mut keep, gpu, m_cap * (e / 32))?;
        let i_q8_2 = alloc_f32(&mut keep, gpu, m_cap * (e / 4))?;
        let i_sa_2 = alloc_f32(&mut keep, gpu, m_cap * (e / 32))?;

        let i_q = alloc_f32(&mut keep, gpu, m_cap * nh * hd)?;
        let i_k_raw = alloc_f32(&mut keep, gpu, m_cap * nkv * hd)?;
        let i_v_raw = alloc_f32(&mut keep, gpu, m_cap * nkv * hd)?;
        let _i_k = alloc_f32(&mut keep, gpu, 4)?;
        let _i_v = alloc_f32(&mut keep, gpu, 4)?;
        let i_r = alloc_f32(&mut keep, gpu, m_cap * nh * n_rel)?;
        let i_sinks = alloc_f32(&mut keep, gpu, m_cap * nh)?;
        let i_k_dyn = alloc_f32(&mut keep, gpu, m_cap * nkv * 4)?;
        let i_v_dyn = alloc_f32(&mut keep, gpu, m_cap * nkv * 4)?;
        let i_gate = alloc_f32(&mut keep, gpu, m_cap * nh * hd)?;
        let i_attn_out = alloc_f32(&mut keep, gpu, m_cap * nh * hd)?;
        let i_q8_attn = alloc_f32(&mut keep, gpu, m_cap * (nh * hd) / 4)?;
        let i_sa_attn = alloc_f32(&mut keep, gpu, m_cap * (nh * hd) / 32)?;
        let i_wo_out = alloc_f32(&mut keep, gpu, m_cap * e)?;

        // MoE scratch + static-grid deduplication table
        let i_router = alloc_f32(&mut keep, gpu, m_cap * n_exp)?;
        let i_exp_ids = alloc_f32(&mut keep, gpu, m_cap * k_exp)?; // u32
        let i_exp_w = alloc_f32(&mut keep, gpu, m_cap * k_exp)?;
        let i_dedup = alloc_f32(&mut keep, gpu, 1 + m_cap * k_exp * (2 + m_cap))?;
        let i_gu_out = alloc_f32(&mut keep, gpu, m_cap * k_exp * 2 * n_ff)?;
        let i_q8_mid = alloc_f32(&mut keep, gpu, m_cap * k_exp * (n_ff / 4))?;
        let i_sa_mid = alloc_f32(&mut keep, gpu, m_cap * k_exp * (n_ff / 32))?;
        let i_dn_out = alloc_f32(&mut keep, gpu, m_cap * k_exp * e)?;

        // Output scratch
        let i_logits = keep.len();
        keep.push(gpu.alloc_readback(((m_cap * cfg.vocab_padded).max(1) * 4) as u64)?);
        let i_am_val = alloc_f32(&mut keep, gpu, m_cap * 64)?;
        let i_am_idx = alloc_f32(&mut keep, gpu, m_cap * 64)?;
        let i_argmax = alloc_f32(&mut keep, gpu, m_cap)?;

        // Conv state across all 48 slots: slot 0 = live state (3.66 MiB), slots 1..=snap_or_slots = rollback snapshots / multi-seq states
        let slot_conv_floats = (kv_dim + kv_dim + e + e) * 3;
        let conv_state_floats = cfg.n_slots() * slot_conv_floats;
        let snap_max = if batch_m > 1 && gpu.device_local_heap_bytes() >= (24u64 << 30) && gpu.coop_mat_i8_rdna3 {
            64
        } else if batch_m > 1 {
            batch_m
        } else {
            0
        };
        let conv_planes = 1 + snap_max.max(if n_seq_slots > 1 { n_seq_slots } else { 0 });
        let conv_meta_slot = conv_planes as u32;
        let i_conv_state = alloc_f32(&mut keep, gpu, conv_planes * conv_state_floats + 2048)?;
        let conv_state_bytes = conv_state_floats * 4;
        gpu.write_buf(&keep[i_conv_state], &vec![0u8; conv_state_bytes])?;

        // KV caches (f16 packed pairs = u32): separate SWA ring pool and full-attn pool (scaled by n_seq_slots)
        let sched = cfg.schedule();
        let mut swa_slot_idx: HashMap<usize, usize> = HashMap::new();
        let mut full_slot_idx: HashMap<usize, usize> = HashMap::new();
        for &(slot, phys, _) in &sched {
            if cfg.is_swa[phys] {
                let idx = swa_slot_idx.len();
                swa_slot_idx.insert(slot, idx);
            } else {
                let idx = full_slot_idx.len();
                full_slot_idx.insert(slot, idx);
            }
        }
        let swa_per_seq_u32 = swa_slot_idx.len() as u64 * swa_ring as u64 * kvw2;
        let full_per_seq_u32 = full_slot_idx.len() as u64 * ctx_pow2 as u64 * kvw2;
        let swa_per_seq_pages = (swa_per_seq_u32 >> 16) as u32;
        let full_per_seq_pages = (full_per_seq_u32 >> 16) as u32;
        let swa_u32s = n_seq_slots as u64 * swa_per_seq_u32;
        let full_u32s = n_seq_slots as u64 * full_per_seq_u32;
        let swa_per_seq_bytes = swa_per_seq_u32 * 4;
        let i_k_swa = alloc_f32(&mut keep, gpu, swa_u32s.max(1) as usize)?;
        let i_v_swa = alloc_f32(&mut keep, gpu, swa_u32s.max(1) as usize)?;
        let i_k_full = alloc_f32(&mut keep, gpu, full_u32s.max(1) as usize)?;
        let i_v_full = alloc_f32(&mut keep, gpu, full_u32s.max(1) as usize)?;

        let no_batch_prefix = matches!(
            std::env::var("LUNATIC_NO_BATCH_PREFIX").ok().as_deref(),
            Some("1" | "true")
        );
        let mut slot_prefix_snaps = Vec::new();
        if n_seq_slots > 1 && !no_batch_prefix {
            slot_prefix_snaps.reserve(n_seq_slots);
            for _ in 0..n_seq_slots {
                let i_conv = alloc_f32(&mut keep, gpu, conv_state_floats)?;
                let i_swa_k = alloc_f32(&mut keep, gpu, swa_per_seq_u32.max(1) as usize)?;
                let i_swa_v = alloc_f32(&mut keep, gpu, swa_per_seq_u32.max(1) as usize)?;
                slot_prefix_snaps.push(InkBatchSlotSnap { i_conv, i_swa_k, i_swa_v });
            }
        }
        let msg_model_tok_id = g
            .vocab
            .tokens
            .iter()
            .position(|t| t == "<|message_model|>")
            .map(|i| i as u32);

        // ---- Upload the 24 physical layers ONCE ----
        let load_dense = |keep: &mut Vec<Buf>, name: &str| -> Result<DenseW> {
            let e_sc = sc.tensor(name).with_context(|| format!("missing {name}"))?;
            if matches!(e_sc.canonical, Canonical::Bf16 | Canonical::F16) && !name.ends_with("attn_output.weight") {
                // Lossless bf16/f16 -> f32 for small projections (e.g. sinks/conv/router)
                let v = dequant_gguf_f32(g, name)?;
                let ci = upload_f32(keep, gpu, &v)?;
                return Ok(DenseW {
                    ci,
                    pi: i_dummy,
                    canon: Canonical::F32,
                    k: e_sc.dims[0] as u32,
                    rows: e_sc.dims[1] as u32,
                });
            }
            let (ci, pi, canon, dims) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
            Ok(DenseW { ci, pi, canon, k: dims[0] as u32, rows: dims[1] as u32 })
        };

        let load_dense_f32 = |keep: &mut Vec<Buf>, name: &str| -> Result<DenseW> {
            let e_sc = sc.tensor(name).with_context(|| format!("missing {name}"))?;
            let v = dequant_gguf_f32(g, name)?;
            let ci = upload_f32(keep, gpu, &v)?;
            Ok(DenseW {
                ci,
                pi: i_dummy,
                canon: Canonical::F32,
                k: e_sc.dims[0] as u32,
                rows: e_sc.dims[1] as u32,
            })
        };
        let upload_exps = |keep: &mut Vec<Buf>, name: &str| -> Result<(usize, usize, Canonical)> {
            let (ci, pi, canon, _) = upload_sidecar_tensor(gpu, sc, keep, i_dummy, name)?;
            if canon == Canonical::F32 {
                // Convert rare F32 MoE experts to BF16 so `gemv_id_misc` handles decode & prefill natively!
                let e_sc = sc.tensor(name).with_context(|| format!("missing {name}"))?;
                let raw = sc.codes(e_sc);
                let mut bf = Vec::with_capacity(raw.len() / 2);
                for ch in raw.chunks_exact(4) {
                    let v = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    let bits = ((v.to_bits().wrapping_add(0x7FFF + ((v.to_bits() >> 16) & 1))) >> 16) as u16;
                    bf.extend_from_slice(&bits.to_le_bytes());
                }
                let b = gpu.alloc(bf.len().max(4) as u64)?;
                gpu.write_buf(&b, &bf)?;
                keep[ci] = b;
                return Ok((ci, i_dummy, Canonical::Bf16));
            }
            Ok((ci, pi, canon))
        };

        let mut phys_layers: Vec<PhysLayer> = Vec::with_capacity(cfg.n_phys);
        for ip in 0..cfg.n_phys {
            let is_swa = cfg.is_swa[ip];
            let res_q_vec = if ip > 0 {
                Some(dequant_gguf_f32(g, &format!("blk.{ip}.attn_res_query.weight"))?)
            } else {
                None
            };
            let i_res_q = res_q_vec.as_ref().map(|v| upload_f32(&mut keep, gpu, v)).transpose()?;
            let ffn_res_q_vec = dequant_gguf_f32(g, &format!("blk.{ip}.ffn_res_query.weight"))?;
            let i_ffn_res_q = upload_f32(&mut keep, gpu, &ffn_res_q_vec)?;
            let (i_attn_norm, i_q_norm, i_k_norm, i_v_norm, i_res_q_norm) = if is_swa {
                let an_vec = dequant_gguf_f32(g, &format!("blk.{ip}.attn_norm.weight"))?;
                let i_an = upload_f32(&mut keep, gpu, &an_vec)?;
                let i_rqn = if let Some(ref rq) = res_q_vec {
                    let mut packed = rq.clone();
                    packed.extend_from_slice(&an_vec);
                    Some(upload_f32(&mut keep, gpu, &packed)?)
                } else {
                    None
                };
                (Some(i_an), None, None, None, i_rqn)
            } else {
                (
                    None,
                    Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_q_inp_norm.weight"))?)?),
                    Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_k_inp_norm.weight"))?)?),
                    Some(upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_v_inp_norm.weight"))?)?),
                    None,
                )
            };
            let ffn_norm_vec = dequant_gguf_f32(g, &format!("blk.{ip}.ffn_norm.weight"))?;
            let i_ffn_norm = upload_f32(&mut keep, gpu, &ffn_norm_vec)?;
            let mut ffn_rqn = ffn_res_q_vec;
            ffn_rqn.extend_from_slice(&ffn_norm_vec);
            let i_ffn_res_q_norm = upload_f32(&mut keep, gpu, &ffn_rqn)?;
            let i_q_clip = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_q_clip.weight"))?)?;
            let i_r_clip = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_rel_clip.weight"))?)?;
            let i_rel_bias = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_rel_bias.weight"))?)?;
            let i_k_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_k_conv.weight"))?)?;
            let i_v_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_v_conv.weight"))?)?;
            let i_attn_post_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.attn_post_conv.weight"))?)?;
            let i_ffn_post_conv = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.ffn_post_conv.weight"))?)?;
            let i_exp_bias = dequant_gguf_f32(g, &format!("blk.{ip}.exp_probs_b.bias"))
                .ok()
                .map(|v| upload_f32(&mut keep, gpu, &v))
                .transpose()?;

            let wq = load_dense(&mut keep, &format!("blk.{ip}.attn_q.weight"))?;
            let wk = load_dense(&mut keep, &format!("blk.{ip}.attn_k.weight"))?;
            let wv = load_dense(&mut keep, &format!("blk.{ip}.attn_v.weight"))?;
            let wo = load_dense(&mut keep, &format!("blk.{ip}.attn_output.weight"))?;
            let wgate = load_dense(&mut keep, &format!("blk.{ip}.attn_gate.weight"))?;
            let wrel = load_dense(&mut keep, &format!("blk.{ip}.attn_rel.weight"))?;
            let wsink = load_dense(&mut keep, &format!("blk.{ip}.attn_sink_proj.weight"))?;
            let (wk_conv_proj, wv_conv_proj) = if !is_swa {
                (
                    Some(load_dense(&mut keep, &format!("blk.{ip}.attn_k_conv_proj.weight"))?),
                    Some(load_dense(&mut keep, &format!("blk.{ip}.attn_v_conv_proj.weight"))?),
                )
            } else {
                (None, None)
            };
            let wrouter = load_dense(&mut keep, &format!("blk.{ip}.ffn_gate_inp.weight"))?;

            let (gu_ci, gu_pi, gu_c) = upload_exps(&mut keep, &format!("blk.{ip}.ffn_gate_up_exps.weight"))?;
            let gu_sc = dequant_gguf_f32(g, &format!("blk.{ip}.ffn_gate_up_exps.scale"))
                .ok()
                .map(|v| upload_f32(&mut keep, gpu, &v))
                .transpose()?;
            let (dn_ci, dn_pi, dn_c) = upload_exps(&mut keep, &format!("blk.{ip}.ffn_down_exps.weight"))?;
            let dn_sc = dequant_gguf_f32(g, &format!("blk.{ip}.ffn_down_exps.scale"))
                .ok()
                .map(|v| upload_f32(&mut keep, gpu, &v))
                .transpose()?;

            let (loop_msg_q, loop_down, loop_gain, loop_forget) = if ip >= cfg.core_start && ip < cfg.core_end {
                let mq = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.loop_msg_query.weight"))?)?;
                let names = ["q", "k", "v", "ffn"];
                let mut downs = Vec::with_capacity(4);
                let mut gains = [0usize; 4];
                let mut forgets = [0usize; 4];
                for (c, cname) in names.iter().enumerate() {
                    // Always load tiny 64-row loop controller projections as F32 (`OP_GEMV_F32` / `pipe_gemm_f32` support `x_off` / `x_stride`)!
                    downs.push(load_dense_f32(&mut keep, &format!("blk.{ip}.loop_{cname}_ctrl_down.weight"))?);
                    gains[c] = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.loop_{cname}_ctrl_gain.weight"))?)?;
                    forgets[c] = upload_f32(&mut keep, gpu, &dequant_gguf_f32(g, &format!("blk.{ip}.loop_{cname}_ctrl_forget.weight"))?)?;
                }
                let downs: [DenseW; 4] = downs.try_into().ok().unwrap();
                (Some(mq), Some(downs), Some(gains), Some(forgets))
            } else {
                (None, None, None, None)
            };

            phys_layers.push(PhysLayer {
                is_swa, i_res_q, i_res_q_norm, i_ffn_res_q, i_ffn_res_q_norm, i_attn_norm, i_q_norm, i_k_norm, i_v_norm,
                i_ffn_norm, i_q_clip, i_r_clip, i_rel_bias, i_k_conv, i_v_conv,
                i_attn_post_conv, i_ffn_post_conv, i_exp_bias,
                wq, wk, wv, wo, wgate, wrel, wsink, wk_conv_proj, wv_conv_proj, wrouter,
                gu_exps: (gu_ci, gu_pi, gu_c, gu_sc),
                dn_exps: (dn_ci, dn_pi, dn_c, dn_sc),
                loop_msg_q, loop_down, loop_gain, loop_forget,
            });
        }

        // Output head weights (packed [output_res_query | output_norm] for fused DEPTH_MIX_NORM_Q!)
        let mut out_rqn = dequant_gguf_f32(g, "output_res_query.weight")?;
        out_rqn.extend_from_slice(&dequant_gguf_f32(g, "output_norm.weight")?);
        let i_out_rq_norm = upload_f32(&mut keep, gpu, &out_rqn)?;
        let w_output = load_dense(&mut keep, "output.weight")?;

        // ---- Shared reusable pipes ----
        let p_push_cur_to_blocks = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_PUSH_NORM, &keep[i_cur], &keep[i_blocks], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_cur_to_prelude = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &keep[i_cur], &keep[i_prelude], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_cur_to_bank_out = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &keep[i_cur], &keep[i_bank_out], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_prelude_to_cur = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &keep[i_prelude], &keep[i_cur], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_blocks = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &keep[i_blocks], &keep[i_blocks], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_copy_cur_to_taps = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &keep[i_cur], &keep[i_taps], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?);
        let p_softcap = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &keep[i_logits], &keep[i_am_val], &keep[i_dummy], &keep[i_am_idx], &keep[i_dummy], &keep[i_dummy])?);
        let p_am_red = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &keep[i_am_val], &keep[i_dummy], &keep[i_dummy], &keep[i_am_idx], &keep[i_argmax], &keep[i_dummy])?);

        // ---- Build static 48-visit schedule for batch size m (reused for m=1 AND m=batch_m!) ----
        let eps = cfg.rms_eps;
        let inv_sqrt_e = 1.0 / (e as f32).sqrt();
        let kq_scale = 1.0 / (hd as f32).sqrt();
        let sc_stat = 1.0 / 5.0f32.sqrt();
        let sc_dyn = 1.0 / 9.0f32.sqrt();

        let misc_fmt = |c: Canonical| -> Result<u32> {
            kernels::qwen4::canonical_misc_fmt(c).ok_or_else(|| anyhow::anyhow!("unexpected non-NVFP4 expert format {c:?}"))
        };

        let tap_visits = |n_s: usize| -> [usize; 3] {
            if n_s == 48 {
                [5, 23, 41]
            } else {
                [5.min(n_s.saturating_sub(1)), (n_s * 23) / 48, n_s.saturating_sub(7)]
            }
        };

        let ms_conv_f1 = f32::from_bits(((conv_state_floats as u32) / 64) | (conv_meta_slot << 16));
        let build_schedule = |m: u32, multi_seq: bool, pipes: &mut Vec<Pipe>| -> Result<Vec<InkStep>> {
            let taps_v = tap_visits(sched.len());
            let mut steps: Vec<InkStep> = Vec::with_capacity(1600);
            let snap_stride = if multi_seq || m > 1 { conv_state_floats as u32 } else { 0 };
            let p_dedup = if m > 1 {
                Some(push_pipe(pipes, pipe_ink_op_m(gpu, OP_ROUTER_DEDUP, m, &keep[i_exp_ids], &keep[i_dedup], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy], &keep[i_dummy])?))
            } else {
                None
            };

            let mut prev_pass: Option<usize> = None;
            let mut entered_loop = false;
            let mut n_blocks_cur: u32 = 0;

            for (visit, &(slot, ip, pass_opt)) in sched.iter().enumerate() {
                // Prelude -> Loop pass 0 boundary: save prelude
                if !entered_loop && ip == cfg.core_start {
                    entered_loop = true;
                    steps.push(InkStep(
                        p_copy_cur_to_prelude,
                        ink_op_push(OP_COPY_F32, e as u32, 0, 0, e as u32, e as u32, 0.0, 0.0),
                        (e as u32).div_ceil(256),
                        m,
                        true,
                    ));
                }
                // Start of loop pass 1 or 2: save bank (blocks[2] -> blocks[4]), save cur -> bank_out, restore prelude -> cur
                if pass_opt.is_some() && pass_opt != prev_pass {
                    steps.push(InkStep(
                        p_copy_blocks,
                        ink_op_push(OP_COPY_F32, e as u32, (2 * e) as u32, (4 * e) as u32, (6 * e) as u32, (6 * e) as u32, 0.0, 0.0),
                        (e as u32).div_ceil(256),
                        m,
                        true,
                    ));
                    steps.push(InkStep(
                        p_copy_cur_to_bank_out,
                        ink_op_push(OP_COPY_F32, e as u32, 0, 0, e as u32, e as u32, 0.0, 0.0),
                        (e as u32).div_ceil(256),
                        m,
                        false,
                    ));
                    steps.push(InkStep(
                        p_copy_prelude_to_cur,
                        ink_op_push(OP_COPY_F32, e as u32, 0, 0, e as u32, e as u32, 0.0, 0.0),
                        (e as u32).div_ceil(256),
                        m,
                        true,
                    ));
                    n_blocks_cur = 1; // reset to prelude_blocks ([b0])
                }
                prev_pass = pass_opt;

                // Capture DSpark target feature taps at visits [5, 23, 41] (scaled to sched.len())
                if let Some(ti) = taps_v.iter().position(|&v| v == visit) {
                    steps.push(InkStep(
                        p_copy_cur_to_taps,
                        ink_op_push(OP_COPY_F32, e as u32, 0, (ti * e) as u32, e as u32, (4 * e) as u32, 0.0, 0.0),
                        (e as u32).div_ceil(256),
                        m,
                        true,
                    ));
                }

                let pl = &phys_layers[ip];
                let has_loop = pass_opt.is_some();
                let starts_block = ip % cfg.attn_res_block_size == 0;
                let push_slot = if starts_block { n_blocks_cur } else { 99 };

                // A. If loop pass > 0: compute 4 cross-pass messages from bank (blocks[4]) + bank_out
                //    AND fuse OP_LOOP_PRE mode 1: write RMS-normalized msg_out[0..4] -> ctrl_in[(q*2+1)*E]!
                if has_loop {
                    let mq = pl.loop_msg_q.unwrap();
                    let p_msg = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX, &keep[i_blocks], &keep[i_bank_out], &keep[mq], &keep[i_msg_out], &keep[i_dummy], &keep[i_ctrl_in])?);
                    steps.push(InkStep(p_msg, ink_op_push(OP_DEPTH_MIX, e as u32, 1, 4, 99, 1, 1e-6, inv_sqrt_e), 4, m, true));
                }

                // B+C+D. Attention depth mix + optional loop ctrl + RMSNorm + Q8 quantize
                let three_inputs = !pl.is_swa || has_loop;
                let (in_x1, in_q8_1, in_sa_1, in_x2, in_q8_2, in_sa_2) = if !three_inputs && pl.i_res_q_norm.is_some() {
                    let rqn = pl.i_res_q_norm.unwrap();
                    let p_mnq = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX_NORM_Q, &keep[i_blocks], &keep[i_cur], &keep[rqn], &keep[i_q8_0], &keep[i_sa_0], &keep[i_x0])?);
                    steps.push(InkStep(p_mnq, ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, n_blocks_cur, 0, push_slot, e as u32, eps, inv_sqrt_e), 1, m, true));
                    if starts_block { n_blocks_cur += 1; }
                    (i_x0, i_q8_0, i_sa_0, i_x0, i_q8_0, i_sa_0)
                } else {
                    let (attn_in_buf, attn_in_stride) = if let Some(rq) = pl.i_res_q {
                        let n_q: u32 = if pl.is_swa { 1 } else { 3 };
                        let pre_mode: u32 = if !has_loop { 0 } else if pl.is_swa { 2 } else { 3 };
                        let p_mix = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX, &keep[i_blocks], &keep[i_cur], &keep[rq], &keep[i_mix_out], &keep[i_blocks], &keep[i_ctrl_in])?);
                        steps.push(InkStep(p_mix, ink_op_push(OP_DEPTH_MIX, e as u32, n_blocks_cur, 0, push_slot, pre_mode, 1e-6, inv_sqrt_e), n_q, m, !has_loop));
                        if starts_block { n_blocks_cur += 1; }
                        (i_mix_out, n_q * e as u32)
                    } else {
                        steps.push(InkStep(p_push_cur_to_blocks, ink_op_push(OP_PUSH_NORM, e as u32, 0, 0, 0, 0, 1e-6, 0.0), 1, m, true));
                        n_blocks_cur = 1;
                        (i_cur, e as u32)
                    };

                    let (attn_in_buf, attn_in_stride) = if has_loop {
                        let downs = pl.loop_down.as_ref().unwrap();
                        let gains = pl.loop_gain.unwrap();
                        let forgets = pl.loop_forget.unwrap();
                        let cur_slots: u32 = if pl.is_swa { 1 } else { 3 };
                        let up_strides: u32 = cur_slots | (3u32 << 16);
                        for j in 0..3usize {
                            let x_off = (j * 2 * e) as u32;
                            let (pd, pushd, gd, gyd) = downs[j].pipe_m(gpu, &keep, pipes, m, i_ctrl_in, i_dummy, i_dummy, i_ctrl_h[j], x_off, (8 * e) as u32, 0, dec_aux)?;
                            steps.push(InkStep(pd, pushd, gd, gyd, j == 0));
                        }
                        for j in 0..3usize {
                            let c_off = if pl.is_swa { 0 } else { (j * e) as u32 };
                            let m_off = (j * e) as u32;
                            let d_off = (j * e) as u32;
                            let p_up = push_pipe(pipes, pipe_ink_op_m(gpu, OP_LOOP_CTRL_UP, m, &keep[gains[j]], &keep[forgets[j]], &keep[i_ctrl_h[j]], &keep[i_mix_out], &keep[i_msg_out], &keep[i_ctrl_out])?);
                            steps.push(InkStep(p_up, ink_op_push(OP_LOOP_CTRL_UP, e as u32, c_off, m_off, d_off, up_strides, 0.0, 0.0), (e as u32).div_ceil(16), 1, j == 0));
                        }
                        (i_ctrl_out, (3 * e) as u32)
                    } else {
                        (attn_in_buf, attn_in_stride)
                    };

                    if !three_inputs {
                        let nw = pl.i_attn_norm.unwrap();
                        let pn = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &keep[attn_in_buf], &keep[nw], &keep[i_x0], &keep[i_q8_0], &keep[i_sa_0], &keep[i_dummy])?);
                        steps.push(InkStep(pn, ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, attn_in_stride, 0, eps, 0.0), 1, m, true));
                        (i_x0, i_q8_0, i_sa_0, i_x0, i_q8_0, i_sa_0)
                    } else {
                        let (nq, nk, nv) = if pl.is_swa {
                            let nw = pl.i_attn_norm.unwrap();
                            (nw, nw, nw)
                        } else {
                            (pl.i_q_norm.unwrap(), pl.i_k_norm.unwrap(), pl.i_v_norm.unwrap())
                        };
                        let pn0 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &keep[attn_in_buf], &keep[nq], &keep[i_x0], &keep[i_q8_0], &keep[i_sa_0], &keep[i_dummy])?);
                        let pn1 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &keep[attn_in_buf], &keep[nk], &keep[i_x1], &keep[i_q8_1], &keep[i_sa_1], &keep[i_dummy])?);
                        let pn2 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &keep[attn_in_buf], &keep[nv], &keep[i_x2], &keep[i_q8_2], &keep[i_sa_2], &keep[i_dummy])?);
                        steps.push(InkStep(pn0, ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, attn_in_stride, 0, eps, 0.0), 1, m, true));
                        steps.push(InkStep(pn1, ink_op_push(OP_RMS_NORM_W_QUANT, e as u32, e as u32, if pl.is_swa { 0 } else { 1 }, attn_in_stride, 0, eps, 0.0), 1, m, false));
                        steps.push(InkStep(pn2, ink_op_push(OP_RMS_NORM_W_QUANT, (2 * e) as u32, e as u32, if pl.is_swa { 0 } else { 1 }, attn_in_stride, 0, eps, 0.0), 1, m, false));
                        (i_x1, i_q8_1, i_sa_1, i_x2, i_q8_2, i_sa_2)
                    }
                };

                // E. All attention input projections grouped by pipeline
                let (pq, pushq, gq, gyq) = pl.wq.pipe_m(gpu, &keep, pipes, m, i_x0, i_q8_0, i_sa_0, i_q, 0, e as u32, 0, dec_aux)?;
                let (pk, pushk, gk, gyk) = pl.wk.pipe_m(gpu, &keep, pipes, m, in_x1, in_q8_1, in_sa_1, i_k_raw, 0, e as u32, 0, dec_aux)?;
                let (pv, pushv, gv, gyv) = pl.wv.pipe_m(gpu, &keep, pipes, m, in_x2, in_q8_2, in_sa_2, i_v_raw, 0, e as u32, 0, dec_aux)?;
                let (pr, pushr, gr, gyr) = pl.wrel.pipe_m(gpu, &keep, pipes, m, i_x0, i_q8_0, i_sa_0, i_r, 0, e as u32, 0, dec_aux)?;
                let (pg, pushg, gg, gyg) = if pl.use_f32_gate(gpu) {
                    let w = &pl.wgate;
                    let d = &keep[i_dummy];
                    let pi = push_pipe(pipes, pipe_ink_op_m(gpu, OP_GATE_Q8_F32, m, &keep[w.ci], &keep[i_x0], &keep[i_gate], &keep[w.pi], d, d)?);
                    (pi, ink_op_push(OP_GATE_Q8_F32, w.rows, w.k, 0, 0, w.k, 0.0, 0.0), w.rows.div_ceil(8), 1)
                } else {
                    pl.wgate.pipe_m(gpu, &keep, pipes, m, i_x0, i_q8_0, i_sa_0, i_gate, 0, e as u32, 0, dec_aux)?
                };
                let (ps, pushs, gs, gys) = pl.wsink.pipe_m(gpu, &keep, pipes, m, i_x0, i_q8_0, i_sa_0, i_sinks, 0, e as u32, 0, dec_aux)?;
                steps.push(InkStep(pq, pushq, gq, gyq, true));
                steps.push(InkStep(pk, pushk, gk, gyk, false));
                steps.push(InkStep(pv, pushv, gv, gyv, false));
                steps.push(InkStep(pr, pushr, gr, gyr, false));
                steps.push(InkStep(pg, pushg, gg, gyg, false));
                steps.push(InkStep(ps, pushs, gs, gys, false));
                if !pl.is_swa {
                    let (pkd, pushkd, gkd, gykd) = pl.wk_conv_proj.as_ref().unwrap().pipe_m(gpu, &keep, pipes, m, in_x1, in_q8_1, in_sa_1, i_k_dyn, 0, e as u32, 0, dec_aux)?;
                    let (pvd, pushvd, gvd, gyvd) = pl.wv_conv_proj.as_ref().unwrap().pipe_m(gpu, &keep, pipes, m, in_x2, in_q8_2, in_sa_2, i_v_dyn, 0, e as u32, 0, dec_aux)?;
                    steps.push(InkStep(pkd, pushkd, gkd, gykd, false));
                    steps.push(InkStep(pvd, pushvd, gvd, gyvd, false));
                }

                // F+G. Fused K/V conv (+ rollback snapshots when m>1) + K clip + V norm + f16 KV append
                let slot_conv_base = (slot * slot_conv_floats) as u32;
                let k_st_off = slot_conv_base;
                let v_st_off = slot_conv_base + (kv_dim * 3) as u32;
                let attn_st_off = v_st_off + (kv_dim * 3) as u32;
                let ffn_st_off = attn_st_off + (e * 3) as u32;

                let (i_kc, i_vc, ring_mask, window, slot_base, seq_kv_pages) = if pl.is_swa {
                    let sidx = swa_slot_idx[&slot];
                    (i_k_swa, i_v_swa, swa_ring - 1, cfg.n_swa as u32, (sidx as u64 * swa_ring as u64 * kvw2) as u32, swa_per_seq_pages)
                } else {
                    let sidx = full_slot_idx[&slot];
                    (i_k_full, i_v_full, ctx_pow2 - 1, u32::MAX, (sidx as u64 * ctx_pow2 as u64 * kvw2) as u32, full_per_seq_pages)
                };

                let p_kvp = push_pipe(
                    pipes,
                    pipe_ink_kv_prep_m(
                        gpu,
                        m,
                        &keep[i_k_raw],
                        &keep[i_v_raw],
                        &keep[pl.i_k_conv],
                        &keep[pl.i_v_conv],
                        &keep[i_k_dyn],
                        &keep[i_v_dyn],
                        &keep[i_conv_state],
                        &keep[i_kc],
                        &keep[i_vc],
                        &keep[i_frame],
                    )?,
                );
                let pc_kvp = PcInkKvPrep {
                    k_st_off,
                    v_st_off,
                    has_dyn: ((!pl.is_swa) as u32) | (if multi_seq { 2 } else { 0 }),
                    ring_mask,
                    slot_base,
                    n_kv: (nkv as u32) | (if multi_seq { seq_kv_pages << 8 } else { 0 }),
                    conv_sc: if pl.is_swa { sc_stat } else { sc_dyn },
                    qk_clip: cfg.qk_clip,
                    eps,
                    snap_stride,
                };
                steps.push(InkStep(p_kvp, bytemuck::bytes_of(&pc_kvp).to_vec(), (2 * nkv) as u32, 1, true));

                let p_clip_q = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_L2_CLIP, &keep[i_q], &keep[pl.i_q_clip], &keep[i_q], &keep[i_dummy], &keep[i_dummy], &keep[i_frame])?);
                let p_clip_r = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_L2_CLIP, &keep[i_r], &keep[pl.i_r_clip], &keep[i_r], &keep[i_dummy], &keep[i_dummy], &keep[i_frame])?);
                let use_tau = (!pl.is_swa) as u32;
                steps.push(InkStep(p_clip_q, ink_op_push(OP_L2_CLIP, hd as u32, 1, use_tau, 0, 0, cfg.qk_clip, 1.0), nh as u32, m, false));
                steps.push(InkStep(p_clip_r, ink_op_push(OP_L2_CLIP, n_rel as u32, 1, use_tau, 0, 0, cfg.relative_clip, 1.0), nh as u32, m, false));

                let p_att = push_pipe(
                    pipes,
                    pipe_ink_attn_spec(
                        gpu,
                        2,
                        &keep[i_q],
                        &keep[i_r],
                        &keep[i_kc],
                        &keep[i_vc],
                        &keep[pl.i_rel_bias],
                        &keep[i_sinks],
                        &keep[i_attn_out],
                        &keep[i_frame],
                        &keep[i_gate],
                        &keep[i_q8_attn],
                        &keep[i_sa_attn],
                    )?,
                );
                let extent = if pl.is_swa { cfg.n_swa } else { cfg.n_relative_extent } as u32;
                let pc_att = PcInkAttn {
                    op: 2,
                    use_frame: if multi_seq { 3 } else { 1 },
                    pos: if multi_seq { seq_kv_pages } else { 0 },
                    ring_mask,
                    window,
                    extent,
                    slot_base,
                    n_kv: nkv as u32,
                    gqa_rep: (nh / nkv) as u32,
                    kq_scale,
                };
                steps.push(InkStep(p_att, bytemuck::bytes_of(&pc_att).to_vec(), nh as u32, m, true));

                // H. wo -> attn_post_conv (+ optional outer res -> ffn_inp)
                let (pwo, pushwo, gwo, gywo) = pl.wo.pipe_m(gpu, &keep, pipes, m, i_dummy, i_q8_attn, i_sa_attn, i_wo_out, 0, 0, 0, dec_aux)?;
                steps.push(InkStep(pwo, pushwo, gwo, gywo, true));
                let p_ac = push_pipe(pipes, pipe_ink_op_m(gpu, OP_SHORT_CONV, m, &keep[i_wo_out], &keep[pl.i_attn_post_conv], &keep[i_dummy], &keep[i_conv_state], &keep[i_cur], &keep[i_ffn_inp])?);
                let ac_flags = (if starts_block { 0u32 } else { 2u32 }) | (if multi_seq { 16 } else { 0 });
                let conv_f1 = if multi_seq { ms_conv_f1 } else { 0.0 };
                steps.push(InkStep(p_ac, ink_op_push(OP_SHORT_CONV, e as u32, attn_st_off, 0, ac_flags, snap_stride, sc_stat, conv_f1), (e as u32).div_ceil(256), 1, true));

                // I. FFN depth mix + optional loop control (ctrl 3 = FFN) + RMSNorm + quantize
                if !has_loop {
                    let p_fmnq = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX_NORM_Q, &keep[i_blocks], &keep[i_ffn_inp], &keep[pl.i_ffn_res_q_norm], &keep[i_q8_0], &keep[i_sa_0], &keep[i_x0])?);
                    steps.push(InkStep(p_fmnq, ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, n_blocks_cur, 0, 99, e as u32, eps, inv_sqrt_e), 1, m, true));
                } else {
                    let p_fmix = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX, &keep[i_blocks], &keep[i_ffn_inp], &keep[pl.i_ffn_res_q], &keep[i_ffn_mix], &keep[i_dummy], &keep[i_ctrl_in])?);
                    steps.push(InkStep(p_fmix, ink_op_push(OP_DEPTH_MIX, e as u32, n_blocks_cur, 0, 99, 4, 1e-6, inv_sqrt_e), 1, m, true));
                    let downs = pl.loop_down.as_ref().unwrap();
                    let gains = pl.loop_gain.unwrap();
                    let forgets = pl.loop_forget.unwrap();
                    let m_off = (3 * e) as u32;
                    let (pd, pushd, gd, gyd) = downs[3].pipe_m(gpu, &keep, pipes, m, i_ctrl_in, i_dummy, i_dummy, i_ctrl_h[0], (6 * e) as u32, (8 * e) as u32, 0, dec_aux)?;
                    steps.push(InkStep(pd, pushd, gd, gyd, true));
                    let p_up = push_pipe(pipes, pipe_ink_op_m(gpu, OP_LOOP_CTRL_UP, m, &keep[gains[3]], &keep[forgets[3]], &keep[i_ctrl_h[0]], &keep[i_ffn_mix], &keep[i_msg_out], &keep[i_ffn_mix])?);
                    steps.push(InkStep(p_up, ink_op_push(OP_LOOP_CTRL_UP, e as u32, 0, m_off, 0, 1 | (1u32 << 16), 0.0, 0.0), (e as u32).div_ceil(16), 1, true));
                    let p_fn = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &keep[i_ffn_mix], &keep[pl.i_ffn_norm], &keep[i_x0], &keep[i_q8_0], &keep[i_sa_0], &keep[i_dummy])?);
                    steps.push(InkStep(p_fn, ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, e as u32, 0, eps, 0.0), 1, m, true));
                }

                // J. Router matvec + top-8 select (+ static-grid OP_ROUTER_DEDUP when m > 1!)
                let (prt, pushrt, grt, gyrt) = pl.wrouter.pipe_m(gpu, &keep, pipes, m, i_x0, i_q8_0, i_sa_0, i_router, 0, e as u32, 0, dec_aux)?;
                steps.push(InkStep(prt, pushrt, grt, gyrt, true));
                let b_eb = pl.i_exp_bias.unwrap_or(i_dummy);
                let p_top8 = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_ROUTER_TOP8, &keep[i_router], &keep[b_eb], &keep[i_dummy], &keep[i_exp_ids], &keep[i_exp_w], &keep[i_dummy])?);
                steps.push(InkStep(p_top8, ink_op_push(OP_ROUTER_TOP8, n_exp as u32, pl.i_exp_bias.is_some() as u32, k_exp as u32, 0, 0, cfg.expert_weights_scale, 0.0), 1, m, true));
                if let Some(pd) = p_dedup {
                    steps.push(InkStep(pd, ink_op_push(OP_ROUTER_DEDUP, m * k_exp as u32, 0, 0, 0, 0, 0.0, 0.0), 1, 1, true));
                }

                // K. Experts: gate_up -> fused SiTU+quant -> down -> fused sum8+short_conv+add -> cur
                let total_slots = m * k_exp as u32;
                let (gu_ci, gu_pi, gu_c, gu_sc) = pl.gu_exps;
                if gu_c == Canonical::Nvfp4 {
                    let ws = gu_sc.unwrap_or(i_ones_ws);
                    let id_buf = if m > 1 { i_dedup } else { i_exp_ids };
                    let two_rows = nvfp4_two_rows();
                    let p_gu = push_pipe(pipes, pipe_nvfp4_id_m_opt(gpu, m, false, two_rows, &keep[gu_ci], &keep[gu_pi], &keep[i_q8_0], &keep[i_sa_0], &keep[id_buf], &keep[ws], &keep[i_exp_w], &keep[i_gu_out])?);
                    let pc = PcNvfp4Id {
                        n_rows: (2 * n_ff) as u32,
                        n_blocks64: (e / 64) as u32,
                        act_stride_u32: if m > 1 { (e / 4) as u32 } else { 0 },
                        sa_stride: if m > 1 { (e / 32) as u32 } else { 0 },
                        apply_rw: 0,
                    };
                    let gx = ((2 * n_ff) as u32).div_ceil(nvfp4_rows_per_group(m, two_rows));
                    steps.push(InkStep(p_gu, bytemuck::bytes_of(&pc).to_vec(), gx, total_slots, true));
                } else {
                    let fmt = misc_fmt(gu_c)?;
                    let nb = if matches!(gu_c, Canonical::Bf16 | Canonical::F16) {
                        (e / 32) as u32
                    } else {
                        (e / gu_c.block_elems() as usize) as u32
                    };
                    let id_buf = if m > 1 { i_dedup } else { i_exp_ids };
                    let p_gu = push_pipe(pipes, pipe_id_misc_m_tab(gpu, fmt, m, &keep[gu_ci], &keep[gu_pi], &keep[i_q8_0], &keep[i_sa_0], &keep[id_buf], &keep[i_exp_w], &keep[i_gu_out], &keep[i_tab])?);
                    let pc = PcIdMisc {
                        n_rows: (2 * n_ff) as u32,
                        n_blocks: nb,
                        act_stride_u32: if m > 1 { (e / 4) as u32 } else { 0 },
                        sa_stride: if m > 1 { (e / 32) as u32 } else { 0 },
                        apply_rw: 0,
                    };
                    steps.push(InkStep(p_gu, bytemuck::bytes_of(&pc).to_vec(), ((2 * n_ff) as u32).div_ceil(8), total_slots, true));
                }

                let n_grp = (n_ff / 32) as u32;
                let (situ_scale, has_expert_scale) = if gu_c != Canonical::Nvfp4 {
                    match gu_sc {
                        Some(idx) => (&keep[idx], 1u32),
                        None => (&keep[i_ones_ws], 0u32),
                    }
                } else {
                    (&keep[i_ones_ws], 0u32) // NVFP4 gate_up applied its scale already.
                };
                let p_situ_q = push_pipe(
                    pipes,
                    pipe_ink_op_spec(
                        gpu,
                        OP_SITU_QUANT,
                        &keep[i_gu_out],
                        situ_scale,
                        &keep[i_exp_ids],
                        &keep[i_q8_mid],
                        &keep[i_sa_mid],
                        &keep[i_dummy],
                    )?,
                );
                steps.push(InkStep(
                    p_situ_q,
                    ink_op_push(OP_SITU_QUANT, n_ff as u32, n_grp, has_expert_scale, 0, 0, cfg.situ_beta, cfg.situ_linear_beta),
                    n_grp.div_ceil(8),
                    total_slots,
                    true,
                ));

                let (dn_ci, dn_pi, dn_c, dn_sc) = pl.dn_exps;
                if dn_c == Canonical::Nvfp4 {
                    let ws = dn_sc.unwrap_or(i_ones_ws);
                    let id_buf = if m > 1 { i_dedup } else { i_exp_ids };
                    let two_rows = nvfp4_two_rows();
                    let p_dn = push_pipe(pipes, pipe_nvfp4_id_m_opt(gpu, m, false, two_rows, &keep[dn_ci], &keep[dn_pi], &keep[i_q8_mid], &keep[i_sa_mid], &keep[id_buf], &keep[ws], &keep[i_exp_w], &keep[i_dn_out])?);
                    let pc = PcNvfp4Id { n_rows: e as u32, n_blocks64: (n_ff / 64) as u32, act_stride_u32: (n_ff / 4) as u32, sa_stride: (n_ff / 32) as u32, apply_rw: 1 };
                    let gx = (e as u32).div_ceil(nvfp4_rows_per_group(m, two_rows));
                    steps.push(InkStep(p_dn, bytemuck::bytes_of(&pc).to_vec(), gx, total_slots, true));
                } else {
                    let fmt = misc_fmt(dn_c)?;
                    let nb = if matches!(dn_c, Canonical::Bf16 | Canonical::F16) {
                        (n_ff / 32) as u32
                    } else {
                        (n_ff / dn_c.block_elems() as usize) as u32
                    };
                    let id_buf = if m > 1 { i_dedup } else { i_exp_ids };
                    let p_dn = push_pipe(pipes, pipe_id_misc_m_tab(gpu, fmt, m, &keep[dn_ci], &keep[dn_pi], &keep[i_q8_mid], &keep[i_sa_mid], &keep[id_buf], &keep[i_exp_w], &keep[i_dn_out], &keep[i_tab])?);
                    let pc = PcIdMisc { n_rows: e as u32, n_blocks: nb, act_stride_u32: (n_ff / 4) as u32, sa_stride: (n_ff / 32) as u32, apply_rw: 1 };
                    steps.push(InkStep(p_dn, bytemuck::bytes_of(&pc).to_vec(), (e as u32).div_ceil(8), total_slots, true));
                }

                // Fused sum8_experts + ffn_post_conv (+ rollback snapshots when m>1) + residual add (ffn_inp) -> cur
                let p_fc = push_pipe(pipes, pipe_ink_op_m(gpu, OP_SHORT_CONV, m, &keep[i_dn_out], &keep[pl.i_ffn_post_conv], &keep[i_dummy], &keep[i_conv_state], &keep[i_ffn_inp], &keep[i_cur])?);
                let fc_flags = (2 | 4) | (if multi_seq { 16 } else { 0 });
                steps.push(InkStep(
                    p_fc,
                    ink_op_push(OP_SHORT_CONV, e as u32, ffn_st_off, 0, fc_flags, snap_stride, sc_stat, conv_f1),
                    (e as u32).div_ceil(256),
                    1,
                    true,
                ));
            }

            // Capture final DSpark target tap (visit 48 = cur immediately before output head)
            steps.push(InkStep(
                p_copy_cur_to_taps,
                ink_op_push(OP_COPY_F32, e as u32, 0, (3 * e) as u32, e as u32, (4 * e) as u32, 0.0, 0.0),
                (e as u32).div_ceil(256),
                m,
                true,
            ));

            // ---- Output head: fused DEPTH_MIX_NORM_Q -> lm_head -> 2-stage argmax ----
            let p_omnq = push_pipe(pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX_NORM_Q, &keep[i_blocks], &keep[i_cur], &keep[i_out_rq_norm], &keep[i_q8_0], &keep[i_sa_0], &keep[i_x0])?);
            steps.push(InkStep(p_omnq, ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, n_blocks_cur, 0, 99, e as u32, eps, inv_sqrt_e), 1, m, true));
            let (plm, pushlm, glm, gylm) = w_output.pipe_m(gpu, &keep, pipes, m, i_x0, i_q8_0, i_sa_0, i_logits, 0, e as u32, 0, dec_aux)?;
            steps.push(InkStep(plm, pushlm, glm, gylm, true));
            steps.push(InkStep(
                p_softcap,
                ink_op_push(OP_SOFTCAP_ARGMAX, cfg.vocab_unpadded as u32, 0, cfg.vocab_padded as u32, 0, 0, cfg.final_logit_softcap, 0.0),
                64,
                m,
                true,
            ));
            steps.push(InkStep(
                p_am_red,
                ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0),
                1,
                m,
                true,
            ));
            Ok(steps)
        };

        let steps = build_schedule(1, false, &mut pipes)?;
        let mut steps_batch = None;
        let mut cmd_batches = Vec::new();
        if batch_m > 1 {
            for m_sub in 2..=batch_m {
                let sb = build_schedule(m_sub as u32, false, &mut pipes)?;
                let items_b: Vec<Item> = sb
                    .iter()
                    .map(|InkStep(pi, push, gx, gy, bar)| Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar))
                    .collect();
                cmd_batches.push(gpu.record_items(&items_b)?);
                if m_sub == batch_m {
                    steps_batch = Some(sb);
                }
            }
        }
        let mut cmd_ms_batches = Vec::new();
        if n_seq_slots > 1 {
            for b_sub in 1..=8usize.min(m_cap) {
                let sb = build_schedule(b_sub as u32, true, &mut pipes)?;
                let items_b: Vec<Item> = sb
                    .iter()
                    .map(|InkStep(pi, push, gx, gy, bar)| Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar))
                    .collect();
                cmd_ms_batches.push(gpu.record_items(&items_b)?);
            }
        }

        // Pre-record static reusable command buffers ONCE
        let items_elided: Vec<Item> = steps
            .iter()
            .map(|InkStep(pi, push, gx, gy, bar)| Item::Dispatch2(&pipes[*pi], push, *gx, *gy, *bar))
            .collect();
        let cmd_elided = gpu.record_items(&items_elided)?;
        let cmd_out_head_m1 = gpu.record_items(&items_elided[items_elided.len() - 4..])?;
        let items_full: Vec<Item> = steps
            .iter()
            .map(|InkStep(pi, push, gx, gy, _)| Item::Dispatch2(&pipes[*pi], push, *gx, *gy, true))
            .collect();
        let cmd_full = gpu.record_items(&items_full)?;
        let mut cmd_commit_conv = Vec::new();
        for k in 1..=snap_max {
            let off = (k * conv_state_bytes) as u64;
            cmd_commit_conv.push(gpu.record_items(&[Item::Copy(
                &keep[i_conv_state],
                off,
                &keep[i_conv_state],
                0,
                conv_state_bytes as u64,
            )])?);
        }

        // Host embedding bytes pinned in RAM (~469 MB, prevents 2 ms SSD page faults per token!)
        let te = g.tensors.iter().find(|t| t.name == "token_embd.weight").context("missing token_embd")?;
        let emb_canon = Canonical::from_ggml(te.ty.context("unknown emb type")?).context("unmapped emb type")?;
        let emb_row_bytes = (e / emb_canon.block_elems() as usize) * emb_canon.block_bytes() as usize;
        let emb_bytes = g.tensor_bytes("token_embd.weight")?.to_vec();
        let emb_norm_w = dequant_gguf_f32(g, "token_embd_norm.weight")?;
        gpu.ensure_imports_resident("Inkling")?;

        Ok(Self {
            cfg: cfg.clone(),
            ctx: ctx_pow2,
            batch_m,
            n_seq_slots,
            pipes,
            keep,
            steps,
            steps_batch,
            cmd_elided,
            cmd_full,
            cmd_batches,
            cmd_ms_batches,
            conv_meta_slot,
            swa_per_seq_pages,
            swa_per_seq_bytes,
            full_per_seq_pages,
            msg_model_tok_id,
            slot_prefix_snaps,
            slot_prefix_tokens: RefCell::new(vec![Vec::new(); n_seq_slots]),
            last_batch_prefix_hits: RefCell::new(Vec::new()),
            cmd_out_head_m1,
            cmd_commit_conv,
            i_dummy,
            i_tab,
            i_ones_ws,
            i_cur,
            i_blocks,
            i_frame,
            i_taps,
            i_conv_state,
            conv_state_bytes,
            slot_conv_floats,
            swa_ring,
            swa_slot_idx,
            full_slot_idx,
            phys_layers,
            prefill_plan: OnceLock::new(),
            i_k_swa,
            i_v_swa,
            i_k_full,
            i_v_full,
            i_logits,
            i_argmax,
            i_out_rq_norm,
            p_softcap,
            lm_head_ci: w_output.ci,
            lm_head_pi: w_output.pi,
            lm_head_canon: w_output.canon,
            emb_row_bytes,
            emb_canon,
            emb_bytes,
            emb_norm_w,
            elide_barriers: true,
            prefix_cache: RefCell::new(InklingPrefixCache::new(prefix_cache_max_bytes(gpu))),
            last_prefix_len: Cell::new(0),
            prompt_hints: RefCell::new(prefix_cache::PromptHints::default()),
            last_prefix_report: RefCell::new(prefix_cache::PrefixReport::default()),
            kv_snapshot: std::env::var("LUNATIC_KV_SNAPSHOT")
                .ok()
                .filter(|s| !s.is_empty())
                .map(|s| (PathBuf::from(s), ink_kv_snapshot_ident(&g.path))),
        })
    }

    pub fn set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path) {
        self.kv_snapshot = path.map(|p| (p, ink_kv_snapshot_ident(gguf_path)));
    }

    fn kv_snapshot_header(&self, ident: [u64; 3], has_draft: bool) -> Vec<u8> {
        const MAGIC: u32 = u32::from_le_bytes(*b"INKS");
        const VERSION: u32 = 1;
        let full_row = self.kvw2_u64() * 4;
        let mut w = Vec::with_capacity(8 * 12);
        let mut put = |v: u64| w.extend_from_slice(&v.to_le_bytes());
        put(MAGIC as u64 | ((VERSION as u64) << 32));
        for v in ident.into_iter().chain([
            self.ctx as u64,
            self.n_seq_slots as u64,
            self.conv_state_bytes as u64,
            self.swa_per_seq_bytes,
            self.full_slot_idx.len() as u64,
            full_row,
            has_draft as u64,
        ]) {
            put(v);
        }
        w
    }

    /// Persist prefix cache entries (`--slots 1`, including optional `DsparkGpu` draft snapshot,
    /// zero GPU copies) or populated batched slots (`--slots > 1`) atomically to `<path>`.
    pub fn save_kv_snapshot(&self, gpu: &Gpu, has_draft: bool) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        if self.n_seq_slots > 1 {
            return self.save_kv_snapshot_batched(gpu, &path, ident, has_draft);
        }
        let t0 = std::time::Instant::now();
        let cache = self.prefix_cache.borrow();
        let mut candidates: Vec<usize> = cache
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.tokens.len() >= prefix_cache::MIN_ANCHOR_LEN && (!has_draft || e.draft.is_some())
            })
            .map(|(i, _)| i)
            .collect();
        if candidates.is_empty() {
            eprintln!("Inkling: kv snapshot skipped: no prefix cache entries are populated");
            return Ok(false);
        }
        // Keep up to 2 entries (longest + second-longest or PinnedBase) so both thinking-on and
        // reasoning_effort=none follow-ups hit without bloating /dev/shm on FP16 Inkling KV.
        let mut picked: Vec<usize> = Vec::with_capacity(2);
        candidates.sort_by(|&a, &b| {
            cache.entries[b]
                .tokens
                .len()
                .cmp(&cache.entries[a].tokens.len())
                .then_with(|| cache.entries[b].last_used_tick.cmp(&cache.entries[a].last_used_tick))
        });
        for idx in candidates {
            if picked.len() >= 2 {
                break;
            }
            if !picked.contains(&idx) {
                picked.push(idx);
            }
        }

        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        let write_u64 = |out: &mut std::io::BufWriter<std::fs::File>, v: u64| -> Result<()> {
            out.write_all(&v.to_le_bytes())?;
            Ok(())
        };
        let write_blob = |out: &mut std::io::BufWriter<std::fs::File>, b: &[u8]| -> Result<()> {
            out.write_all(&(b.len() as u64).to_le_bytes())?;
            out.write_all(b)?;
            Ok(())
        };

        out.write_all(&self.kv_snapshot_header(ident, has_draft))?;
        write_u64(&mut out, cache.tick)?;
        write_u64(&mut out, picked.len() as u64)?;
        let mut max_toks = 0usize;
        for &idx in &picked {
            let e = &cache.entries[idx];
            max_toks = max_toks.max(e.tokens.len());
            write_u64(&mut out, e.kind as u64)?;
            write_u64(&mut out, e.last_used_tick)?;
            write_u64(&mut out, e.tokens.len() as u64)?;
            out.write_all(bytemuck::cast_slice(&e.tokens))?;
            out.write_all(&e.conv)?;
            out.write_all(&e.swa_k)?;
            out.write_all(&e.swa_v)?;
            for (kb, vb) in e.full_k.iter().zip(&e.full_v) {
                out.write_all(kb)?;
                out.write_all(vb)?;
            }
            match &e.draft {
                Some(ds) => {
                    write_u64(&mut out, 1)?;
                    write_u64(&mut out, ds.k_rows.len() as u64)?;
                    for (kr, vr) in ds.k_rows.iter().zip(&ds.v_rows) {
                        write_blob(&mut out, kr)?;
                        write_blob(&mut out, vr)?;
                    }
                    write_blob(&mut out, &ds.f_rnn)?;
                    write_blob(&mut out, &ds.state_w1)?;
                }
                None => write_u64(&mut out, 0)?,
            }
        }
        out.flush()?;
        drop(out);
        let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)?;
        eprintln!(
            "Inkling: wrote kv snapshot {} ({} entries, max {} tokens, draft={}, {:.1} MiB) in {:.1} ms",
            path.display(),
            picked.len(),
            max_toks,
            has_draft,
            size as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    fn save_kv_snapshot_batched(&self, gpu: &Gpu, path: &Path, ident: [u64; 3], has_draft: bool) -> Result<bool> {
        let t0 = std::time::Instant::now();
        let toks_guard = self.slot_prefix_tokens.borrow();
        let populated: Vec<usize> = toks_guard
            .iter()
            .enumerate()
            .filter(|(s, t)| *s < self.slot_prefix_snaps.len() && t.len() >= INK_BATCH_PREFIX_MIN)
            .map(|(i, _)| i)
            .collect();
        if populated.is_empty() {
            eprintln!("Inkling: kv snapshot skipped: no batched slot snapshot is populated");
            return Ok(false);
        }
        let n_full = self.full_slot_idx.len();
        let full_row = self.kvw2_u64() * 4;
        let full_stride = self.ctx as u64 * full_row;
        let full_per_seq_bytes = n_full as u64 * full_stride;
        let max_len = populated.iter().map(|&s| toks_guard[s].len()).max().unwrap_or(0);
        let stage_bytes = (self.conv_state_bytes as u64)
            .max(self.swa_per_seq_bytes)
            .max(max_len as u64 * full_row)
            .max(16);
        let stage = gpu.alloc_readback(stage_bytes)?;
        let mut buf = vec![0u8; stage.size as usize];

        let tmp = path.with_extension("tmp");
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir).with_context(|| format!("create {}", dir.display()))?;
        }
        let file = std::fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        let mut out = std::io::BufWriter::new(file);
        out.write_all(&self.kv_snapshot_header(ident, has_draft))?;
        out.write_all(&(populated.len() as u64).to_le_bytes())?;

        let mut total_toks = 0usize;
        for &s in &populated {
            let toks = &toks_guard[s];
            let len = toks.len();
            total_toks += len;
            let snap = &self.slot_prefix_snaps[s];
            out.write_all(&(s as u64).to_le_bytes())?;
            out.write_all(&(len as u64).to_le_bytes())?;
            out.write_all(bytemuck::cast_slice(toks))?;

            for (src, nbytes) in [
                (&self.keep[snap.i_conv], self.conv_state_bytes as u64),
                (&self.keep[snap.i_swa_k], self.swa_per_seq_bytes),
                (&self.keep[snap.i_swa_v], self.swa_per_seq_bytes),
            ] {
                gpu.run_items(&[Item::Copy(src, 0, &stage, 0, nbytes)], 1)?;
                gpu.read_buf_at(&stage, 0, &mut buf[..nbytes as usize])?;
                out.write_all(&buf[..nbytes as usize])?;
            }
            let kv_bytes = len as u64 * full_row;
            let seq_base = s as u64 * full_per_seq_bytes;
            for visit in 0..n_full as u64 {
                let off = seq_base + visit * full_stride;
                for src in [&self.keep[self.i_k_full], &self.keep[self.i_v_full]] {
                    gpu.run_items(&[Item::Copy(src, off, &stage, 0, kv_bytes)], 1)?;
                    gpu.read_buf_at(&stage, 0, &mut buf[..kv_bytes as usize])?;
                    out.write_all(&buf[..kv_bytes as usize])?;
                }
            }
        }
        out.flush()?;
        drop(out);
        let size = std::fs::metadata(&tmp).map(|m| m.len()).unwrap_or(0);
        std::fs::rename(&tmp, &path)?;
        drop(stage);
        drop(buf);
        gpu.allocated.fetch_sub(stage_bytes, std::sync::atomic::Ordering::Relaxed);
        eprintln!(
            "Inkling: wrote batched kv snapshot {} ({} slots, {total_toks} tokens, {:.1} MiB) in {:.1} ms",
            path.display(),
            populated.len(),
            size as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    /// Reload prefix cache entries (`--slots 1`) or batched slot snapshots (`--slots > 1`) saved
    /// by the previous process. Missing/mismatched/corrupt files log and start cold cleanly.
    pub fn restore_kv_snapshot(&self, gpu: &Gpu, has_draft: bool) -> Result<bool> {
        let Some((path, ident)) = self.kv_snapshot.clone() else {
            return Ok(false);
        };
        let t0 = std::time::Instant::now();
        let Ok(bytes) = std::fs::read(&path) else {
            return Ok(false);
        };
        let header = self.kv_snapshot_header(ident, has_draft);
        let mut pos = 0usize;
        if bytes.get(0..header.len()) != Some(header.as_slice()) {
            eprintln!(
                "Inkling: kv snapshot {} ignored: written for a different model, context, slots, drafter or KV geometry",
                path.display()
            );
            return Ok(false);
        }
        pos += header.len();
        let res = if self.n_seq_slots > 1 {
            self.apply_kv_snapshot_batched(gpu, &bytes, pos, &path, t0)
        } else {
            self.apply_kv_snapshot_single(&bytes, pos, &path, t0)
        };
        match res {
            Ok(ok) => Ok(ok),
            Err(e) => {
                eprintln!("Inkling: kv snapshot {} ignored: {e:#}", path.display());
                Ok(false)
            }
        }
    }

    fn apply_kv_snapshot_single(
        &self,
        bytes: &[u8],
        mut pos: usize,
        path: &Path,
        t0: std::time::Instant,
    ) -> Result<bool> {
        use prefix_cache::AnchorKind;
        let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
            let s = bytes.get(*pos..pos.saturating_add(n)).context("truncated snapshot")?;
            *pos += n;
            Ok(s)
        };
        let read_u64 = |pos: &mut usize| -> Result<u64> {
            Ok(u64::from_le_bytes(take(pos, 8)?.try_into()?))
        };
        let read_blob = |pos: &mut usize| -> Result<Vec<u8>> {
            let n = read_u64(pos)? as usize;
            Ok(take(pos, n)?.to_vec())
        };
        let tick = read_u64(&mut pos)?;
        let n_entries = read_u64(&mut pos)? as usize;
        ensure!(n_entries >= 1 && n_entries <= 3, "{n_entries} entries");
        let n_full = self.full_slot_idx.len();
        let full_row = (self.kvw2_u64() * 4) as usize;
        let swa_bytes = self.swa_per_seq_bytes as usize;
        let mut parsed = Vec::with_capacity(n_entries);
        let mut max_toks = 0usize;
        for _ in 0..n_entries {
            let kind = match read_u64(&mut pos)? {
                0 => AnchorKind::GenEnd,
                1 => AnchorKind::Periodic,
                2 => AnchorKind::Structural,
                3 => AnchorKind::PromptEnd,
                4 => AnchorKind::PinnedBase,
                k => bail!("anchor kind {k}"),
            };
            let entry_tick = read_u64(&mut pos)?;
            let tok_len = read_u64(&mut pos)? as usize;
            ensure!(
                tok_len >= prefix_cache::MIN_ANCHOR_LEN && tok_len <= self.ctx as usize,
                "entry holds {tok_len} tokens (ctx {})",
                self.ctx
            );
            max_toks = max_toks.max(tok_len);
            let tokens: Vec<u32> = take(&mut pos, tok_len * 4)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let conv = take(&mut pos, self.conv_state_bytes)?.to_vec();
            let swa_k = take(&mut pos, swa_bytes)?.to_vec();
            let swa_v = take(&mut pos, swa_bytes)?.to_vec();
            let mut full_k = Vec::with_capacity(n_full);
            let mut full_v = Vec::with_capacity(n_full);
            for _ in 0..n_full {
                full_k.push(take(&mut pos, tok_len * full_row)?.to_vec());
                full_v.push(take(&mut pos, tok_len * full_row)?.to_vec());
            }
            let draft = match read_u64(&mut pos)? {
                0 => None,
                1 => {
                    let n_layers = read_u64(&mut pos)? as usize;
                    ensure!(n_layers <= 64, "too many draft layers {n_layers}");
                    let mut k_rows = Vec::with_capacity(n_layers);
                    let mut v_rows = Vec::with_capacity(n_layers);
                    for _ in 0..n_layers {
                        k_rows.push(read_blob(&mut pos)?);
                        v_rows.push(read_blob(&mut pos)?);
                    }
                    let f_rnn = read_blob(&mut pos)?;
                    let state_w1 = read_blob(&mut pos)?;
                    Some(crate::dspark_gpu::DraftPrefixSnapshot { k_rows, v_rows, f_rnn, state_w1 })
                }
                v => bail!("invalid draft flag {v}"),
            };
            let approx_bytes = tokens.len() * 4
                + conv.len()
                + swa_k.len()
                + swa_v.len()
                + full_k.iter().map(Vec::len).sum::<usize>()
                + full_v.iter().map(Vec::len).sum::<usize>()
                + draft.as_ref().map_or(0, draft_snapshot_bytes);
            parsed.push(InklingPrefixEntry {
                tokens,
                conv,
                swa_k,
                swa_v,
                full_k,
                full_v,
                draft,
                kind,
                approx_bytes,
                last_used_tick: entry_tick,
            });
        }
        ensure!(pos == bytes.len(), "{} trailing bytes", bytes.len() - pos);

        let mut cache = self.prefix_cache.borrow_mut();
        let total: usize = parsed.iter().map(|e| e.approx_bytes).sum();
        ensure!(
            total <= cache.max_bytes,
            "snapshot needs {} MiB > prefix cache budget {} MiB",
            total >> 20,
            cache.max_bytes >> 20
        );
        cache.entries = parsed;
        cache.total_bytes = total;
        cache.tick = tick;
        eprintln!(
            "Inkling: restored kv snapshot {} ({n_entries} entries, max {max_toks} tokens, {:.1} MiB) in {:.1} ms",
            path.display(),
            bytes.len() as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    fn apply_kv_snapshot_batched(
        &self,
        gpu: &Gpu,
        bytes: &[u8],
        mut pos: usize,
        path: &Path,
        t0: std::time::Instant,
    ) -> Result<bool> {
        ensure!(!self.slot_prefix_snaps.is_empty(), "batched prefix snapshots are disabled");
        let take = |pos: &mut usize, n: usize| -> Result<&[u8]> {
            let s = bytes.get(*pos..pos.saturating_add(n)).context("truncated snapshot")?;
            *pos += n;
            Ok(s)
        };
        let read_u64 = |pos: &mut usize| -> Result<u64> {
            Ok(u64::from_le_bytes(take(pos, 8)?.try_into()?))
        };
        let n_saved = read_u64(&mut pos)? as usize;
        ensure!(n_saved >= 1 && n_saved <= self.slot_prefix_snaps.len(), "{n_saved} slots");
        let n_full = self.full_slot_idx.len();
        let full_row = (self.kvw2_u64() * 4) as usize;
        let swa_bytes = self.swa_per_seq_bytes as usize;
        struct ParsedSlot<'a> {
            slot: usize,
            tokens: Vec<u32>,
            conv: &'a [u8],
            swa_k: &'a [u8],
            swa_v: &'a [u8],
            full_kv: Vec<(&'a [u8], &'a [u8])>,
        }
        let mut parsed = Vec::with_capacity(n_saved);
        let mut seen = vec![false; self.slot_prefix_snaps.len()];
        for _ in 0..n_saved {
            let slot = read_u64(&mut pos)? as usize;
            let len = read_u64(&mut pos)? as usize;
            ensure!(slot < self.slot_prefix_snaps.len() && !seen[slot], "invalid or duplicate slot {slot}");
            seen[slot] = true;
            ensure!(
                len >= INK_BATCH_PREFIX_MIN && len <= self.ctx as usize,
                "slot {slot} holds {len} tokens (ctx {})",
                self.ctx
            );
            let tokens: Vec<u32> = take(&mut pos, len * 4)?
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let conv = take(&mut pos, self.conv_state_bytes)?;
            let swa_k = take(&mut pos, swa_bytes)?;
            let swa_v = take(&mut pos, swa_bytes)?;
            let mut full_kv = Vec::with_capacity(n_full);
            for _ in 0..n_full {
                let kb = take(&mut pos, len * full_row)?;
                let vb = take(&mut pos, len * full_row)?;
                full_kv.push((kb, vb));
            }
            parsed.push(ParsedSlot { slot, tokens, conv, swa_k, swa_v, full_kv });
        }
        ensure!(pos == bytes.len(), "{} trailing bytes", bytes.len() - pos);

        let full_stride = self.ctx as u64 * full_row as u64;
        let full_per_seq_bytes = n_full as u64 * full_stride;
        let mut toks_guard = self.slot_prefix_tokens.borrow_mut();
        let mut total_toks = 0usize;
        for ps in parsed {
            let snap = &self.slot_prefix_snaps[ps.slot];
            gpu.write_buf_at(&self.keep[snap.i_conv], 0, ps.conv)?;
            gpu.write_buf_at(&self.keep[snap.i_swa_k], 0, ps.swa_k)?;
            gpu.write_buf_at(&self.keep[snap.i_swa_v], 0, ps.swa_v)?;
            let seq_base = ps.slot as u64 * full_per_seq_bytes;
            for (visit, (kb, vb)) in ps.full_kv.iter().enumerate() {
                let off = seq_base + visit as u64 * full_stride;
                gpu.write_buf_at(&self.keep[self.i_k_full], off, kb)?;
                gpu.write_buf_at(&self.keep[self.i_v_full], off, vb)?;
            }
            total_toks += ps.tokens.len();
            toks_guard[ps.slot] = ps.tokens;
        }
        eprintln!(
            "Inkling: restored batched kv snapshot {} ({n_saved} slots, {total_toks} tokens, {:.1} MiB) in {:.1} ms",
            path.display(),
            bytes.len() as f64 / (1u64 << 20) as f64,
            t0.elapsed().as_secs_f64() * 1e3
        );
        Ok(true)
    }

    pub fn num_steps(&self) -> usize {
        self.steps.len()
    }

    /// Profile isolated execution of each kernel category (pre-recorded, 4x avg).
    pub fn profile_categories(&self, gpu: &Gpu, g: &Gguf, tok: u32, pos: u32) -> Result<()> {
        self.profile_steps(gpu, g, tok, pos, &self.steps, "M=1")
    }

    pub fn profile_batch_categories(&self, gpu: &Gpu, g: &Gguf, tok: u32, pos: u32) -> Result<()> {
        if let Some(ref sb) = self.steps_batch {
            self.profile_steps(gpu, g, tok, pos, sb, &format!("M={}", self.batch_m))
        } else {
            Ok(())
        }
    }

    fn profile_steps(&self, gpu: &Gpu, g: &Gguf, tok: u32, pos: u32, steps: &[InkStep], label: &str) -> Result<()> {
        let mut base = 0.0f64;
        for _ in 0..6 {
            let s = if label == "M=1" {
                self.step(gpu, g, tok, pos)?.1
            } else {
                self.step_batch(gpu, &vec![tok; self.batch_m], pos)?.1
            };
            base += s;
        }
        base /= 6.0;
        let mut cats: std::collections::BTreeMap<&'static str, Vec<Item>> = Default::default();
        for InkStep(pi, push, gx, gy, bar) in steps {
            let b = !self.elide_barriers || *bar;
            let tag = if push.len() == 40 {
                if self.pipes[*pi].n_bufs == 10 {
                    "kv_prep_app"
                } else {
                    let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                    if op == 0 { "attn_append" } else { "attn_attend_q" }
                }
            } else if push.len() == 20 {
                let apply_rw = u32::from_le_bytes(push[16..20].try_into().unwrap());
                if self.pipes[*pi].n_bufs == 8 {
                    if apply_rw == 0 { "nvfp4_gate_up" } else { "nvfp4_down" }
                } else if apply_rw == 0 { "misc_exps_gu" } else { "misc_exps_dn" }
            } else if push.len() == 12 {
                "q8_attn"
            } else if push.len() == 8 {
                if *gx > 10000 { "kq_lm_head" } else { "kq_attn" }
            } else if push.len() == 32 {
                let op = u32::from_le_bytes(push[0..4].try_into().unwrap());
                match op {
                    OP_RMS_NORM_W_QUANT => "op_rmsnorm_q",
                    OP_DEPTH_MIX | OP_DEPTH_MIX_NORM_Q => "op_depth_mix",
                    OP_LOOP_PRE => "op_loop_pre",
                    OP_GEMV_F32 => "op_gemv_f32",
                    OP_LOOP_CTRL_UP => "op_loop_up",
                    OP_SHORT_CONV => "op_short_conv",
                    OP_L2_CLIP | OP_HEAD_RMS_UNIT => "op_clip_norm",
                    OP_SIGMOID_MUL_QUANT => "op_sig_mul_q",
                    OP_ROUTER_TOP8 => "op_router",
                    OP_SITU_QUANT => "op_situ_q",
                    OP_PUSH_NORM | OP_COPY_F32 => "op_copy_push",
                    OP_SOFTCAP_ARGMAX | OP_ARGMAX_REDUCE => "op_argmax",
                    _ => "op_other",
                }
            } else {
                "other"
            };
            cats.entry(tag).or_default().push(Item::Dispatch2(&self.pipes[*pi], push, *gx, *gy, b));
        }

        let mut rows: Vec<(f64, usize, &'static str)> = Vec::new();
        for (name, items) in &cats {
            let n = items.len();
            let rec = gpu.record_items(items)?;
            let _ = gpu.submit_recorded(&rec)?;
            let mut sum = 0.0;
            for _ in 0..4 { sum += gpu.submit_recorded(&rec)?; }
            rows.push((sum / 4.0 * 1000.0, n, *name));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum_ms: f64 = rows.iter().map(|r| r.0).sum();
        println!("=== Per-category isolated GPU time ({label}, base full step = {:.2} ms, sum = {:.2} ms) ===", base * 1000.0, sum_ms);
        for (ms, cnt, name) in rows {
            println!("  {:16}: {:6.2} ms ({:4.1}%) | {:4} dispatches ({:6.1} us/ea)", name, ms, 100.0 * ms / sum_ms, cnt, ms * 1000.0 / cnt as f64);
        }
        Ok(())
    }

    pub fn reset_state(&self, gpu: &Gpu) -> Result<()> {
        gpu.write_buf(&self.keep[self.i_conv_state], &vec![0u8; self.conv_state_bytes])?;
        for t in self.slot_prefix_tokens.borrow_mut().iter_mut() {
            t.clear();
        }
        self.last_batch_prefix_hits.borrow_mut().clear();
        Ok(())
    }

    /// Prefix length restored by the last `restore_prefix_or_reset` (0 = cold start).
    pub fn last_prefix_len(&self) -> usize {
        self.last_prefix_len.get()
    }

    pub fn set_prompt_hints(&self, hints: prefix_cache::PromptHints) {
        *self.prompt_hints.borrow_mut() = hints;
    }

    pub fn last_prefix_report(&self) -> prefix_cache::PrefixReport {
        self.last_prefix_report.borrow().clone()
    }

    pub fn reusable_prefix_len(&self, ids: &[u32], has_draft: bool) -> usize {
        if !prefix_cache_enabled() || self.n_seq_slots != 1 {
            return 0;
        }
        self.prefix_cache.borrow().reusable_len(ids, has_draft)
    }

    fn kvw2_u64(&self) -> u64 {
        (self.cfg.n_head_kv * self.cfg.head_dim / 2) as u64
    }

    /// Structural anchor targets strictly inside `(restored, prompt_len)` from the current
    /// request's `PromptHints`: `base_end` (PinnedBase, survives compaction) and `pre_gen_end`
    /// (PromptEnd, the last position that re-renders identically on the next chat turn).
    /// Empty when the cache is disabled or multi-slot (snapshots would never be restored).
    fn anchor_targets(&self, prompt_len: usize, restored: usize) -> (Option<usize>, Option<usize>) {
        if !prefix_cache_enabled() || self.n_seq_slots != 1 {
            return (None, None);
        }
        let hints = self.prompt_hints.borrow();
        let fit = |p: Option<usize>| {
            p.filter(|&p| p >= prefix_cache::MIN_ANCHOR_LEN && p > restored && p < prompt_len)
        };
        let base = fit(hints.base_end);
        // A coincident target is saved once as PinnedBase (higher eviction priority).
        let gen_end = fit(hints.pre_gen_end).filter(|&g| Some(g) != base);
        (base, gen_end)
    }

    fn estimate_prefix_bytes(&self, p: usize, _has_draft: bool) -> usize {
        let kvw2 = self.kvw2_u64() as usize;
        let swa_bytes = self
            .swa_slot_idx
            .len()
            .saturating_mul(self.swa_ring as usize)
            .saturating_mul(kvw2)
            .saturating_mul(4);
        let full_row = kvw2.saturating_mul(4);
        let full_kv_bytes = self
            .full_slot_idx
            .len()
            .saturating_mul(p)
            .saturating_mul(full_row)
            .saturating_mul(2);
        // Conservative lower bound when `has_draft` is true (draft snapshot adds >= 0 bytes).
        p.saturating_mul(4)
            .saturating_add(self.conv_state_bytes)
            .saturating_add(swa_bytes.saturating_mul(2))
            .saturating_add(full_kv_bytes)
    }

    /// Snapshot the prefill-written state (conv, SWA ring, full-attn rows `[0, p)`, draft).
    fn snapshot_prefix(&self, gpu: &Gpu, draft: Option<&DsparkGpu>, tokens: &[u32]) -> Result<InklingPrefixEntry> {
        self.snapshot_prefix_with_kind(gpu, draft, tokens, prefix_cache::AnchorKind::PromptEnd)
    }

    fn snapshot_prefix_with_kind(
        &self,
        gpu: &Gpu,
        draft: Option<&DsparkGpu>,
        tokens: &[u32],
        kind: prefix_cache::AnchorKind,
    ) -> Result<InklingPrefixEntry> {
        let p = tokens.len();
        anyhow::ensure!(
            p <= self.ctx as usize,
            "prefix snapshot length {p} exceeds ctx {}",
            self.ctx
        );
        let kvw2 = self.kvw2_u64();
        let mut conv = vec![0u8; self.conv_state_bytes];
        gpu.read_buf(&self.keep[self.i_conv_state], &mut conv)?;
        let swa_bytes = (self.swa_slot_idx.len() as u64 * self.swa_ring as u64 * kvw2 * 4) as usize;
        let mut swa_k = vec![0u8; swa_bytes];
        let mut swa_v = vec![0u8; swa_bytes];
        gpu.read_buf(&self.keep[self.i_k_swa], &mut swa_k)?;
        gpu.read_buf(&self.keep[self.i_v_swa], &mut swa_v)?;
        let full_row = (kvw2 * 4) as usize;
        let full_stride = self.ctx as u64 * kvw2 * 4;
        let n_full = self.full_slot_idx.len();
        let mut full_k = Vec::with_capacity(n_full);
        let mut full_v = Vec::with_capacity(n_full);
        for visit in 0..n_full {
            let off = visit as u64 * full_stride;
            let mut kb = vec![0u8; p * full_row];
            let mut vb = vec![0u8; p * full_row];
            if p > 0 {
                gpu.read_buf_at(&self.keep[self.i_k_full], off, &mut kb)?;
                gpu.read_buf_at(&self.keep[self.i_v_full], off, &mut vb)?;
            }
            full_k.push(kb);
            full_v.push(vb);
        }
        let draft_snap = match draft {
            Some(ds) => Some(ds.snapshot_prefix(gpu, p)?),
            None => None,
        };
        let approx_bytes = tokens.len() * 4
            + conv.len()
            + swa_k.len()
            + swa_v.len()
            + full_k.iter().map(Vec::len).sum::<usize>()
            + full_v.iter().map(Vec::len).sum::<usize>()
            + draft_snap.as_ref().map_or(0, draft_snapshot_bytes);
        Ok(InklingPrefixEntry {
            tokens: tokens.to_vec(),
            conv,
            swa_k,
            swa_v,
            full_k,
            full_v,
            draft: draft_snap,
            kind,
            approx_bytes,
            last_used_tick: 0,
        })
    }

    fn restore_prefix_entry(&self, gpu: &Gpu, draft: Option<&mut DsparkGpu>, e: &InklingPrefixEntry) -> Result<()> {
        let p = e.tokens.len();
        let kvw2 = self.kvw2_u64();
        gpu.write_buf(&self.keep[self.i_conv_state], &e.conv)?;
        gpu.write_buf(&self.keep[self.i_k_swa], &e.swa_k)?;
        gpu.write_buf(&self.keep[self.i_v_swa], &e.swa_v)?;
        let full_stride = self.ctx as u64 * kvw2 * 4;
        for (visit, (kb, vb)) in e.full_k.iter().zip(&e.full_v).enumerate() {
            let off = visit as u64 * full_stride;
            gpu.write_buf_at(&self.keep[self.i_k_full], off, kb)?;
            gpu.write_buf_at(&self.keep[self.i_v_full], off, vb)?;
        }
        if let (Some(ds), Some(snap)) = (draft, e.draft.as_ref()) {
            ds.restore_prefix(gpu, p, snap)?;
        }
        Ok(())
    }

    /// Restore the longest cached strict prefix of `ids` (target + draft state),
    /// or reset to a cold start. Returns the number of prefix tokens restored.
    /// Falls back to a cold start (never a half-restored state) if a restore fails.
    pub fn restore_prefix_or_reset(&self, gpu: &Gpu, draft: Option<&mut DsparkGpu>, ids: &[u32]) -> Result<usize> {
        self.restore_prefix_or_reset_ex(gpu, draft, ids, false)
    }

    pub fn restore_prefix_or_reset_ex(&self, gpu: &Gpu, mut draft: Option<&mut DsparkGpu>, ids: &[u32], allow_exact: bool) -> Result<usize> {
        if !prefix_cache_enabled() || self.n_seq_slots != 1 {
            self.reset_state(gpu)?;
            if let Some(ds) = draft {
                ds.reset(gpu)?;
            }
            self.last_prefix_len.set(0);
            *self.last_prefix_report.borrow_mut() = prefix_cache::PrefixReport::disabled(ids.len());
            return Ok(0);
        }
        let need_draft = draft.is_some();
        let (best, report) = self.prefix_cache.borrow_mut().find_best_ex(ids, allow_exact, need_draft);
        *self.last_prefix_report.borrow_mut() = report;
        if let Some(idx) = best {
            let p = {
                let cache = self.prefix_cache.borrow();
                cache.entries[idx].tokens.len()
            };
            let result = {
                let cache = self.prefix_cache.borrow();
                self.restore_prefix_entry(gpu, draft.as_deref_mut(), &cache.entries[idx])
            };
            match result {
                Ok(()) => {
                    self.last_prefix_len.set(p);
                    return Ok(p);
                }
                Err(e) => {
                    eprintln!("inkling prefix cache restore failed ({e:#}); falling back to cold start");
                    self.reset_state(gpu)?;
                    if let Some(ds) = draft {
                        ds.reset(gpu)?;
                    }
                    self.last_prefix_len.set(0);
                    // Republish for the cold state this request actually got: the lookup report was
                    // frozen before the restore attempt and would otherwise claim the lost anchor.
                    *self.last_prefix_report.borrow_mut() =
                        self.prefix_cache.borrow().report_for(ids, 0, need_draft);
                    return Ok(0);
                }
            }
        }
        self.reset_state(gpu)?;
        if let Some(ds) = draft {
            ds.reset(gpu)?;
        }
        self.last_prefix_len.set(0);
        Ok(0)
    }

    /// Pre-warm the prefix cache for `prefix` (used by the decisions endpoint):
    /// restore-or-prefill the prefix, then snapshot it. Returns the prefix length.
    pub fn prime_prefix(&self, gpu: &Gpu, g: &Gguf, prefix: &[u32], draft: Option<&mut DsparkGpu>) -> Result<usize> {
        let _ = g;
        if prefix.is_empty() {
            return Ok(0);
        }
        anyhow::ensure!(
            prefix.len() <= self.ctx as usize,
            "prefix length {} exceeds ctx {}",
            prefix.len(),
            self.ctx
        );
        let mut ds = draft;
        let restored = self.restore_prefix_or_reset_ex(gpu, ds.as_deref_mut(), prefix, true)?;
        if restored == prefix.len() {
            return Ok(restored);
        }
        let suffix = &prefix[restored..];
        let pos0 = restored as u32;
        let p_len = prefix.len();
        // The shared prefix is re-rendered verbatim ahead of every question suffix, so `prefix`
        // itself (its tip) is the anchor to save: the snapshot below runs once the prefill has
        // left the state at exactly that position, gated on the byte budget it has to fit in.
        let cache_max_bytes = if prefix_cache_enabled() && self.n_seq_slots == 1 {
            self.prefix_cache.borrow().max_bytes
        } else {
            0
        };
        if let Some(d) = ds.as_deref_mut() {
            let mut inj = 0.0f64;
            self.prefill_with_hook(gpu, suffix, pos0, false, Some(|taps: &Buf, cpos: u32, n: usize| {
                inj += d.inject_from_taps(gpu, taps, cpos, n)?;
                Ok(())
            }))?;
            if cache_max_bytes > 0 && self.estimate_prefix_bytes(p_len, true) <= cache_max_bytes {
                if let Ok(snap) = self.snapshot_prefix(gpu, Some(&*d), prefix) {
                    self.prefix_cache.borrow_mut().insert(snap);
                }
            }
        } else {
            self.prefill(gpu, suffix, pos0, false)?;
            if cache_max_bytes > 0 && self.estimate_prefix_bytes(p_len, false) <= cache_max_bytes {
                if let Ok(snap) = self.snapshot_prefix(gpu, None, prefix) {
                    self.prefix_cache.borrow_mut().insert(snap);
                }
            }
        }
        Ok(restored)
    }

    /// Raw un-normed embedding lookup from resident pinned `token_embd.weight` (shared with DSpark).
    pub fn embed_token_raw(&self, tok: u32, out: &mut [f32]) {
        let row_slice = &self.emb_bytes[tok as usize * self.emb_row_bytes..(tok as usize + 1) * self.emb_row_bytes];
        dequant_row(self.emb_canon, row_slice, out);
    }

    /// Normed embedding lookup for Inkling (`rms_norm(tok_embd[tok]) * token_embd_norm`).
    pub fn embed_token_f32(&self, tok: u32, out: &mut [f32]) {
        let e = self.cfg.n_embd;
        self.embed_token_raw(tok, out);
        let ss: f32 = out.iter().map(|v| v * v).sum();
        let sc = 1.0 / (ss / e as f32 + self.cfg.rms_eps).sqrt();
        for (v, &w) in out.iter_mut().zip(&self.emb_norm_w) {
            *v = *v * sc * w;
        }
    }

    /// GPU buffer `[m_cap][4][n_embd]` f32 containing target taps `[5, 23, 41, 48]` from the last `step` / `step_batch`.
    pub fn taps_buf(&self) -> &Buf {
        &self.keep[self.i_taps]
    }

    /// Shared GPU `output.weight` (`lm_head`) codes/params buffers + canonical format (borrowed by DSpark).
    pub fn lm_head_bufs(&self) -> (&Buf, &Buf, Canonical) {
        (&self.keep[self.lm_head_ci], &self.keep[self.lm_head_pi], self.lm_head_canon)
    }

    /// Run one decode step for `tok` at `pos` via the pre-recorded command buffer.
    /// Zero per-token Vulkan recording, zero heap allocations on the dispatch path.
    pub fn step(&self, gpu: &Gpu, _g: &Gguf, tok: u32, pos: u32) -> Result<(u32, f64)> {
        let e = self.cfg.n_embd;
        let mut emb = vec![0.0f32; e];
        self.embed_token_f32(tok, &mut emb);
        gpu.write_buf(&self.keep[self.i_cur], bytemuck::cast_slice(&emb))?;
        let frame = [pos, self.cfg.tau(pos as usize).to_bits(), 0u32, 0u32];
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;

        let cmd = if self.elide_barriers { &self.cmd_elided } else { &self.cmd_full };
        let secs = gpu.submit_recorded(cmd)?;
        let mut tok_out = [0u32; 1];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut tok_out))?;
        Ok((tok_out[0], secs))
    }

    /// Run a batched `M`-token forward pass (`tokens.len() == self.batch_m`) at positions `pos0..pos0+M`.
    /// Does NOT overwrite live `conv_state` — caller MUST call `commit_conv(gpu, n_accepted)` afterwards!
    pub fn step_batch(&self, gpu: &Gpu, tokens: &[u32], pos0: u32) -> Result<(Vec<u32>, f64)> {
        if tokens.len() != self.batch_m {
            bail!("step_batch expected {} tokens, got {}", self.batch_m, tokens.len());
        }
        self.step_batch_m(gpu, tokens, pos0)
    }

    /// Run a batched `m`-token forward pass for ANY `2 <= m <= self.batch_m` using pre-recorded command buffers.
    pub fn step_batch_m(&self, gpu: &Gpu, tokens: &[u32], pos0: u32) -> Result<(Vec<u32>, f64)> {
        let m = tokens.len();
        if m < 2 || m > self.batch_m {
            bail!("step_batch_m expected 2..={} tokens, got {}", self.batch_m, m);
        }
        let cmd = &self.cmd_batches[m - 2];
        let e = self.cfg.n_embd;
        let mut emb = vec![0.0f32; m * e];
        for (i, &tok) in tokens.iter().enumerate() {
            self.embed_token_f32(tok, &mut emb[i * e..(i + 1) * e]);
        }
        gpu.write_buf(&self.keep[self.i_cur], bytemuck::cast_slice(&emb))?;
        let mut frame = [0u32; 16];
        frame[0] = pos0;
        for i in 0..m {
            frame[1 + i] = self.cfg.tau(pos0 as usize + i).to_bits();
        }
        gpu.write_buf(&self.keep[self.i_frame], bytemuck::cast_slice(&frame))?;
        let secs = gpu.submit_recorded(cmd)?;
        let mut out = vec![0u32; m];
        gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut out))?;
        Ok((out, secs))
    }

    /// Commit post-token-(n_accepted-1) conv state snapshot to live `conv_state` (`1 <= n_accepted <= batch_m`, ~36 us).
    pub fn commit_conv(&self, gpu: &Gpu, n_accepted: usize) -> Result<()> {
        if n_accepted == 0 || n_accepted > self.cmd_commit_conv.len() {
            bail!("commit_conv n_accepted={n_accepted} out of 1..={}", self.cmd_commit_conv.len());
        }
        let _ = gpu.submit_recorded(&self.cmd_commit_conv[n_accepted - 1])?;
        Ok(())
    }

    /// Read softcapped logits `[0..vocab_unpadded]` for slot `slot` (`0` after `step()`, `0..batch_m` after `step_batch()`).
    pub fn read_softcapped_logits_slot(&self, gpu: &Gpu, slot: usize) -> Result<Vec<f32>> {
        if slot >= self.batch_m.max(1) || self.cfg.vocab_unpadded > self.cfg.vocab_padded {
            bail!("invalid Inkling logit slot {slot} or vocabulary size");
        }
        let offset = slot.checked_mul(self.cfg.vocab_padded).and_then(|n| n.checked_mul(4))
            .context("Inkling logit offset overflow")?;
        let mut logits = vec![0.0f32; self.cfg.vocab_unpadded];
        gpu.read_buf_at(&self.keep[self.i_logits], offset as u64, bytemuck::cast_slice_mut(&mut logits))?;
        if self.cfg.final_logit_softcap > 0.0 {
            let cap = self.cfg.final_logit_softcap;
            for v in &mut logits {
                *v = cap * (*v / cap).tanh();
            }
        }
        Ok(logits)
    }

    /// Read softcapped logits `[0..vocab_unpadded]` after `step()` (for temperature/top-p sampling).
    pub fn read_softcapped_logits(&self, gpu: &Gpu) -> Result<Vec<f32>> {
        self.read_softcapped_logits_slot(gpu, 0)
    }

    /// Lazily build the chunked tiled-GEMM prefill plan (~80-160 MB scratch, shares all 14.2 GiB weights/KV/conv).
    fn ensure_prefill_plan(&self, gpu: &Gpu) -> Result<&PrefillPlan> {
        if let Some(p) = self.prefill_plan.get() {
            return Ok(p);
        }
        let default_cap: usize = if gpu.device_local_heap_bytes() >= (24u64 << 30) && gpu.coop_mat_i8_rdna3 {
            2048
        } else if gpu.device_local_heap_bytes() >= (20u64 << 30) {
            if gpu.coop_mat_i8_rdna3 { 1024 } else { 512 }
        } else {
            128
        };
        let max_safe_cap = (self.swa_ring as usize)
            .saturating_sub(self.cfg.n_swa)
            .max(if self.n_seq_slots > 1 { 512 } else { 1 });
        let t_cap: usize = std::env::var("LUNATIC_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|v| v.clamp(1, max_safe_cap))
            .unwrap_or(default_cap.min(max_safe_cap));
        let moe_tile_m: u32 = if gpu.coop_mat_i8_rdna3 { 128 } else { 32 };
        let attn_br: u32 = if gpu.coop_mat_f16 && gpu.coop_mat_i8_rdna3 { 64 } else { 16 };
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let nh = cfg.n_head;
        let nkv = cfg.n_head_kv;
        let hd = cfg.head_dim;
        let n_rel = cfg.n_relative;
        let n_ff = cfg.n_ff_exp;
        let n_exp = cfg.n_expert;
        let k_exp = cfg.n_expert_used;
        let kv_dim = nkv * hd;
        let kvw2 = (kv_dim / 2) as u64;
        let max_tiles = PrefillPlan::max_tiles(t_cap, moe_tile_m) as usize;

        let mut bufs: Vec<Buf> = Vec::new();
        let mut pipes: Vec<Pipe> = Vec::new();
        let mut ops: Vec<PrefillOp> = Vec::with_capacity(1400);

        let i_frame = alloc_f32(&mut bufs, gpu, 6144.max(1 + t_cap))?;
        let i_cur = alloc_f32(&mut bufs, gpu, t_cap * e)?;
        let i_ffn_inp = alloc_f32(&mut bufs, gpu, t_cap * e)?;
        let i_prelude = alloc_f32(&mut bufs, gpu, t_cap * e)?;
        let i_bank_out = alloc_f32(&mut bufs, gpu, t_cap * e)?;
        let i_blocks = alloc_f32(&mut bufs, gpu, t_cap * 6 * e)?;
        let i_mix_out = alloc_f32(&mut bufs, gpu, t_cap * 3 * e)?;
        let i_ctrl_out = alloc_f32(&mut bufs, gpu, t_cap * 3 * e)?;
        let i_msg_out = alloc_f32(&mut bufs, gpu, t_cap * 4 * e)?;
        let i_ctrl_in = alloc_f32(&mut bufs, gpu, t_cap * 8 * e)?;
        let i_ctrl_h0 = alloc_f32(&mut bufs, gpu, t_cap * cfg.gate_rank)?;
        let i_ctrl_h1 = alloc_f32(&mut bufs, gpu, t_cap * cfg.gate_rank)?;
        let i_ctrl_h2 = alloc_f32(&mut bufs, gpu, t_cap * cfg.gate_rank)?;
        let i_ctrl_h = [i_ctrl_h0, i_ctrl_h1, i_ctrl_h2];
        let i_ffn_mix = alloc_f32(&mut bufs, gpu, t_cap * e)?;
        let i_taps = alloc_f32(&mut bufs, gpu, t_cap * 4 * e)?;

        let i_x0 = alloc_f32(&mut bufs, gpu, t_cap * e)?;
        let i_x1 = alloc_f32(&mut bufs, gpu, t_cap * e)?;
        let i_x2 = alloc_f32(&mut bufs, gpu, t_cap * e)?;
        let i_q8_0 = alloc_f32(&mut bufs, gpu, t_cap * (e / 4))?;
        let i_sa_0 = alloc_f32(&mut bufs, gpu, t_cap * (e / 32))?;
        let i_q8_1 = alloc_f32(&mut bufs, gpu, t_cap * (e / 4))?;
        let i_sa_1 = alloc_f32(&mut bufs, gpu, t_cap * (e / 32))?;
        let i_q8_2 = alloc_f32(&mut bufs, gpu, t_cap * (e / 4))?;
        let i_sa_2 = alloc_f32(&mut bufs, gpu, t_cap * (e / 32))?;

        let i_q = alloc_f32(&mut bufs, gpu, t_cap * nh * hd)?;
        let i_k_raw = alloc_f32(&mut bufs, gpu, t_cap * kv_dim)?;
        let i_v_raw = alloc_f32(&mut bufs, gpu, t_cap * kv_dim)?;
        let i_r = alloc_f32(&mut bufs, gpu, t_cap * nh * n_rel)?;
        let i_sinks = alloc_f32(&mut bufs, gpu, t_cap * nh)?;
        let i_k_dyn = alloc_f32(&mut bufs, gpu, t_cap * nkv * 4)?;
        let i_v_dyn = alloc_f32(&mut bufs, gpu, t_cap * nkv * 4)?;
        let i_gate = alloc_f32(&mut bufs, gpu, t_cap * nh * hd)?;
        let i_attn_out = alloc_f32(&mut bufs, gpu, t_cap * nh * hd)?;
        let i_q8_attn = alloc_f32(&mut bufs, gpu, t_cap * (nh * hd) / 4)?;
        let i_sa_attn = alloc_f32(&mut bufs, gpu, t_cap * (nh * hd) / 32)?;
        let i_wo_out = alloc_f32(&mut bufs, gpu, t_cap * e)?;

        let i_router = alloc_f32(&mut bufs, gpu, t_cap * n_exp)?;
        let i_exp_ids = alloc_f32(&mut bufs, gpu, t_cap * k_exp)?;
        let i_exp_w = alloc_f32(&mut bufs, gpu, t_cap * k_exp)?;
        let i_tiles = alloc_f32(&mut bufs, gpu, 1 + max_tiles * 3)?;
        let i_sorted = alloc_f32(&mut bufs, gpu, t_cap * k_exp)?;
        let is_gemm_moe_fmt = |c: Canonical| -> bool {
            // Every integer/misc expert format handled by the batched MoE GEMM (`gemm_misc_moe`).
            // BF16/F16 stay on the `gemv_id_misc` fallback (they need float weights).
            matches!(
                c,
                Canonical::Nvfp4
                    | Canonical::Q5_0
                    | Canonical::Iq4Nl
                    | Canonical::Iq4Xs
                    | Canonical::Q4K
                    | Canonical::Q5K
                    | Canonical::Q8
                    | Canonical::Q6K
                    | Canonical::Q2K
                    | Canonical::Iq3S
                    | Canonical::Q3K
                    | Canonical::Q4_0
                    | Canonical::Q4_1
                    | Canonical::Q5_1
                    | Canonical::Iq3Xxs
                    | Canonical::Iq2S
                    | Canonical::Iq2Xs
                    | Canonical::Iq2Xxs
                    | Canonical::Iq1S
                    | Canonical::Iq1M
            )
        };
        // RDNA3 WMMA (`gemm_misc_moe_wmma`) + fused SiTU / atomic down only cover FMT 0..=7.
        let is_wmma_gemm_fmt = |c: Canonical| -> bool {
            matches!(
                c,
                Canonical::Nvfp4
                    | Canonical::Q5_0
                    | Canonical::Iq4Nl
                    | Canonical::Iq4Xs
                    | Canonical::Q4K
                    | Canonical::Q5K
                    | Canonical::Q8
                    | Canonical::Q6K
                    | Canonical::Q2K
            )
        };
        let has_ext_gu = self.phys_layers.iter().any(|pl| !is_wmma_gemm_fmt(pl.gu_exps.2));
        let has_ext_dn = self.phys_layers.iter().any(|pl| !is_wmma_gemm_fmt(pl.dn_exps.2));
        let fuse_gu_situ = gpu.coop_mat_i8_rdna3 && !has_ext_gu;
        let i_gu_out = alloc_f32(&mut bufs, gpu, if fuse_gu_situ { 1 } else { t_cap * k_exp * 2 * n_ff })?;
        let i_q8_mid = alloc_f32(&mut bufs, gpu, t_cap * k_exp * (n_ff / 4))?;
        let i_sa_mid = alloc_f32(&mut bufs, gpu, t_cap * k_exp * (n_ff / 32))?;
        let use_atomic_dn = gpu.coop_mat_i8_rdna3
            && gpu.atomic_f32_add
            && !has_ext_dn
            && std::env::var("LUNATIC_ATOMIC_F32").ok().as_deref() == Some("1");
        let i_dn_out = alloc_f32(&mut bufs, gpu, t_cap * (if use_atomic_dn { 1 } else { k_exp }) * e)?;
        let i_pf_zero_ids = {
            let z = vec![0u32; t_cap.max(64)];
            let b = gpu.alloc((z.len() * 4) as u64)?;
            gpu.write_buf(&b, bytemuck::cast_slice(&z))?;
            bufs.push(b);
            bufs.len() - 1
        };
        let i_pf_ones_rw = upload_f32(&mut bufs, gpu, &vec![1.0f32; t_cap.max(64)])?;

        let dummy = &self.keep[self.i_dummy];
        let tab = &self.keep[self.i_tab];
        let ones_ws = &self.keep[self.i_ones_ws];
        let p_push_cur = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_PUSH_NORM, &bufs[i_cur], &bufs[i_blocks], dummy, dummy, dummy, dummy)?);
        let p_copy_cur_to_pre = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &bufs[i_cur], &bufs[i_prelude], dummy, dummy, dummy, dummy)?);
        let p_copy_cur_to_bank = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &bufs[i_cur], &bufs[i_bank_out], dummy, dummy, dummy, dummy)?);
        let p_copy_pre_to_cur = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &bufs[i_prelude], &bufs[i_cur], dummy, dummy, dummy, dummy)?);
        let p_copy_blocks = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &bufs[i_blocks], &bufs[i_blocks], dummy, dummy, dummy, dummy)?);
        let p_copy_taps = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_COPY_F32, &bufs[i_cur], &bufs[i_taps], dummy, dummy, dummy, dummy)?);
        let p_moe_grp = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_MOE_GROUP, &bufs[i_exp_ids], &bufs[i_tiles], dummy, &bufs[i_sorted], dummy, dummy)?);

        let tn_q8 = gemm_q8_tile_n(gpu);
        let tn_nv = gemm_nvfp4_tile_n(gpu);
        let add_dense = |w: &DenseW,
                         pipes: &mut Vec<Pipe>,
                         ops: &mut Vec<PrefillOp>,
                         x_f32: usize,
                         q8: usize,
                         sa: usize,
                         out: usize,
                         x_off: u32,
                         x_stride: u32,
                         bar: bool|
         -> Result<()> {
            match w.canon {
                Canonical::Q8 => {
                    let pi = push_pipe(pipes, pipe_gemm_q8(gpu, &self.keep[w.ci], &self.keep[w.pi], &bufs[q8], &bufs[sa], &bufs[out])?);
                    ops.push(PrefillOp::Gemm { pi, n_rows: w.rows, n_blocks: w.k / 32, tile_n: tn_q8, bar });
                }
                Canonical::Q2K | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => {
                    let pi = push_pipe(pipes, pipe_gemm_kq(gpu, w.canon, &self.keep[w.ci], &self.keep[w.pi], &bufs[q8], &bufs[sa], &bufs[out])?);
                    ops.push(PrefillOp::Gemm { pi, n_rows: w.rows, n_blocks: w.k / 256, tile_n: 64, bar });
                }
                Canonical::F32 => {
                    let pi = push_pipe(pipes, pipe_gemm_f32(gpu, &self.keep[w.ci], &bufs[x_f32], &bufs[out])?);
                    ops.push(PrefillOp::F32Gemv { pi, rows: w.rows, k: w.k, x_off, x_stride, bar });
                }
                Canonical::Nvfp4 => {
                    let pi = push_pipe(
                        pipes,
                        pipe_nvfp4_id_m(gpu, 1, &self.keep[w.ci], &self.keep[w.pi], &bufs[q8], &bufs[sa], &bufs[i_pf_zero_ids], ones_ws, &bufs[i_pf_ones_rw], &bufs[out])?,
                    );
                    let pc = PcNvfp4Id {
                        n_rows: w.rows,
                        n_blocks64: w.k / 64,
                        act_stride_u32: w.k / 4,
                        sa_stride: w.k / 32,
                        apply_rw: 1,
                    };
                    ops.push(PrefillOp::MiscDense { pi, push: bytemuck::bytes_of(&pc).to_vec(), gx: w.rows.div_ceil(8), mul8: false, bar });
                }
                other if kernels::qwen4::canonical_misc_fmt(other).is_some() => {
                    let fmt = kernels::qwen4::canonical_misc_fmt(other).unwrap();
                    let nb = if matches!(other, Canonical::Bf16 | Canonical::F16) {
                        w.k / 32
                    } else {
                        w.k / other.block_elems() as u32
                    };
                    let pi = push_pipe(
                        pipes,
                        pipe_id_misc_m_tab(gpu, fmt, 1, &self.keep[w.ci], &self.keep[w.pi], &bufs[q8], &bufs[sa], &bufs[i_pf_zero_ids], &bufs[i_pf_ones_rw], &bufs[out], tab)?,
                    );
                    let pc = PcIdMisc {
                        n_rows: w.rows,
                        n_blocks: nb,
                        act_stride_u32: w.k / 4,
                        sa_stride: w.k / 32,
                        apply_rw: 1,
                    };
                    ops.push(PrefillOp::MiscDense { pi, push: bytemuck::bytes_of(&pc).to_vec(), gx: w.rows.div_ceil(8), mul8: false, bar });
                }
                other => bail!("unsupported dense format {other:?} in prefill"),
            }
            Ok(())
        };

        let misc_fmt = |c: Canonical| -> Result<u32> {
            kernels::qwen4::canonical_misc_fmt(c).ok_or_else(|| anyhow::anyhow!("unexpected non-NVFP4 expert format {c:?}"))
        };

        let eps = cfg.rms_eps;
        let inv_sqrt_e = 1.0 / (e as f32).sqrt();
        let kq_scale = 1.0 / (hd as f32).sqrt();
        let sc_stat = 1.0 / 5.0f32.sqrt();
        let sc_dyn = 1.0 / 9.0f32.sqrt();
        let sched = cfg.schedule();
        let taps_pre = if sched.len() == 48 {
            [5, 23, 41]
        } else {
            let n_s = sched.len();
            [5.min(n_s.saturating_sub(1)), (n_s * 23) / 48, n_s.saturating_sub(7)]
        };
        let mut prev_pass: Option<usize> = None;
        let mut entered_loop = false;
        let mut n_blocks_cur: u32 = 0;

        for (visit, &(slot, ip, pass_opt)) in sched.iter().enumerate() {
            if !entered_loop && ip == cfg.core_start {
                entered_loop = true;
                ops.push(PrefillOp::PerTok {
                    pi: p_copy_cur_to_pre,
                    push: ink_op_push(OP_COPY_F32, e as u32, 0, 0, e as u32, e as u32, 0.0, 0.0),
                    gx: (e as u32).div_ceil(256),
                    mul8: false,
                    bar: true,
                });
            }
            if pass_opt.is_some() && pass_opt != prev_pass {
                ops.push(PrefillOp::PerTok {
                    pi: p_copy_blocks,
                    push: ink_op_push(OP_COPY_F32, e as u32, (2 * e) as u32, (4 * e) as u32, (6 * e) as u32, (6 * e) as u32, 0.0, 0.0),
                    gx: (e as u32).div_ceil(256),
                    mul8: false,
                    bar: true,
                });
                ops.push(PrefillOp::PerTok {
                    pi: p_copy_cur_to_bank,
                    push: ink_op_push(OP_COPY_F32, e as u32, 0, 0, e as u32, e as u32, 0.0, 0.0),
                    gx: (e as u32).div_ceil(256),
                    mul8: false,
                    bar: false,
                });
                ops.push(PrefillOp::PerTok {
                    pi: p_copy_pre_to_cur,
                    push: ink_op_push(OP_COPY_F32, e as u32, 0, 0, e as u32, e as u32, 0.0, 0.0),
                    gx: (e as u32).div_ceil(256),
                    mul8: false,
                    bar: true,
                });
                n_blocks_cur = 1;
            }
            prev_pass = pass_opt;

            if let Some(ti) = taps_pre.iter().position(|&v| v == visit) {
                ops.push(PrefillOp::PerTok {
                    pi: p_copy_taps,
                    push: ink_op_push(OP_COPY_F32, e as u32, 0, (ti * e) as u32, e as u32, (4 * e) as u32, 0.0, 0.0),
                    gx: (e as u32).div_ceil(256),
                    mul8: false,
                    bar: true,
                });
            }

            let pl = &self.phys_layers[ip];
            let has_loop = pass_opt.is_some();
            let starts_block = ip % cfg.attn_res_block_size == 0;
            let push_slot = if starts_block { n_blocks_cur } else { 99 };

            if has_loop {
                let mq = pl.loop_msg_q.unwrap();
                let p_msg = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX, &bufs[i_blocks], &bufs[i_bank_out], &self.keep[mq], &bufs[i_msg_out], dummy, &bufs[i_ctrl_in])?);
                ops.push(PrefillOp::PerTok {
                    pi: p_msg,
                    push: ink_op_push(OP_DEPTH_MIX, e as u32, 1, 4, 99, 1, 1e-6, inv_sqrt_e),
                    gx: 4,
                    mul8: false,
                    bar: true,
                });
            }

            let three_inputs = !pl.is_swa || has_loop;
            let (in_x1, in_q8_1, in_sa_1, in_x2, in_q8_2, in_sa_2) = if !three_inputs && pl.i_res_q_norm.is_some() {
                let rqn = pl.i_res_q_norm.unwrap();
                let p_mnq = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX_NORM_Q, &bufs[i_blocks], &bufs[i_cur], &self.keep[rqn], &bufs[i_q8_0], &bufs[i_sa_0], &bufs[i_x0])?);
                ops.push(PrefillOp::PerTok {
                    pi: p_mnq,
                    push: ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, n_blocks_cur, 0, push_slot, e as u32, eps, inv_sqrt_e),
                    gx: 1,
                    mul8: false,
                    bar: true,
                });
                if starts_block { n_blocks_cur += 1; }
                (i_x0, i_q8_0, i_sa_0, i_x0, i_q8_0, i_sa_0)
            } else {
                let (attn_in_buf, attn_in_stride) = if let Some(rq) = pl.i_res_q {
                    let n_q: u32 = if pl.is_swa { 1 } else { 3 };
                    let pre_mode: u32 = if !has_loop { 0 } else if pl.is_swa { 2 } else { 3 };
                    let p_mix = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX, &bufs[i_blocks], &bufs[i_cur], &self.keep[rq], &bufs[i_mix_out], &bufs[i_blocks], &bufs[i_ctrl_in])?);
                    ops.push(PrefillOp::PerTok {
                        pi: p_mix,
                        push: ink_op_push(OP_DEPTH_MIX, e as u32, n_blocks_cur, 0, push_slot, pre_mode, 1e-6, inv_sqrt_e),
                        gx: n_q,
                        mul8: false,
                        bar: !has_loop,
                    });
                    if starts_block { n_blocks_cur += 1; }
                    (i_mix_out, n_q * e as u32)
                } else {
                    ops.push(PrefillOp::PerTok {
                        pi: p_push_cur,
                        push: ink_op_push(OP_PUSH_NORM, e as u32, 0, 0, 0, 0, 1e-6, 0.0),
                        gx: 1,
                        mul8: false,
                        bar: true,
                    });
                    n_blocks_cur = 1;
                    (i_cur, e as u32)
                };

                let (attn_in_buf, attn_in_stride) = if has_loop {
                    let downs = pl.loop_down.as_ref().unwrap();
                    let gains = pl.loop_gain.unwrap();
                    let forgets = pl.loop_forget.unwrap();
                    let cur_slots: u32 = if pl.is_swa { 1 } else { 3 };
                    let up_strides: u32 = cur_slots | (3u32 << 16);
                    for j in 0..3usize {
                        add_dense(&downs[j], &mut pipes, &mut ops, i_ctrl_in, 0, 0, i_ctrl_h[j], (j * 2 * e) as u32, (8 * e) as u32, j == 0)?;
                    }
                    for j in 0..3usize {
                        let c_off = if pl.is_swa { 0 } else { (j * e) as u32 };
                        let p_up = push_pipe(&mut pipes, pipe_ink_op_m(gpu, OP_LOOP_CTRL_UP, 0, &self.keep[gains[j]], &self.keep[forgets[j]], &bufs[i_ctrl_h[j]], &bufs[i_mix_out], &bufs[i_msg_out], &bufs[i_ctrl_out])?);
                        ops.push(PrefillOp::LoopUp { pi: p_up, e: e as u32, c_off, m_off: (j * e) as u32, d_off: (j * e) as u32, up_strides, bar: j == 0 });
                    }
                    (i_ctrl_out, (3 * e) as u32)
                } else {
                    (attn_in_buf, attn_in_stride)
                };

                if !three_inputs {
                    let nw = pl.i_attn_norm.unwrap();
                    let pn = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &bufs[attn_in_buf], &self.keep[nw], &bufs[i_x0], &bufs[i_q8_0], &bufs[i_sa_0], dummy)?);
                    ops.push(PrefillOp::PerTok {
                        pi: pn,
                        push: ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, attn_in_stride, 0, eps, 0.0),
                        gx: 1,
                        mul8: false,
                        bar: true,
                    });
                    (i_x0, i_q8_0, i_sa_0, i_x0, i_q8_0, i_sa_0)
                } else {
                    let (nq, nk, nv) = if pl.is_swa {
                        let nw = pl.i_attn_norm.unwrap();
                        (nw, nw, nw)
                    } else {
                        (pl.i_q_norm.unwrap(), pl.i_k_norm.unwrap(), pl.i_v_norm.unwrap())
                    };
                    let pn0 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &bufs[attn_in_buf], &self.keep[nq], &bufs[i_x0], &bufs[i_q8_0], &bufs[i_sa_0], dummy)?);
                    let pn1 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &bufs[attn_in_buf], &self.keep[nk], &bufs[i_x1], &bufs[i_q8_1], &bufs[i_sa_1], dummy)?);
                    let pn2 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &bufs[attn_in_buf], &self.keep[nv], &bufs[i_x2], &bufs[i_q8_2], &bufs[i_sa_2], dummy)?);
                    ops.push(PrefillOp::PerTok { pi: pn0, push: ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, attn_in_stride, 0, eps, 0.0), gx: 1, mul8: false, bar: true });
                    ops.push(PrefillOp::PerTok { pi: pn1, push: ink_op_push(OP_RMS_NORM_W_QUANT, e as u32, e as u32, if pl.is_swa { 0 } else { 1 }, attn_in_stride, 0, eps, 0.0), gx: 1, mul8: false, bar: false });
                    ops.push(PrefillOp::PerTok { pi: pn2, push: ink_op_push(OP_RMS_NORM_W_QUANT, (2 * e) as u32, e as u32, if pl.is_swa { 0 } else { 1 }, attn_in_stride, 0, eps, 0.0), gx: 1, mul8: false, bar: false });
                    (i_x1, i_q8_1, i_sa_1, i_x2, i_q8_2, i_sa_2)
                }
            };

            add_dense(&pl.wq, &mut pipes, &mut ops, i_x0, i_q8_0, i_sa_0, i_q, 0, e as u32, true)?;
            add_dense(&pl.wk, &mut pipes, &mut ops, in_x1, in_q8_1, in_sa_1, i_k_raw, 0, e as u32, false)?;
            add_dense(&pl.wv, &mut pipes, &mut ops, in_x2, in_q8_2, in_sa_2, i_v_raw, 0, e as u32, false)?;
            add_dense(&pl.wrel, &mut pipes, &mut ops, i_x0, i_q8_0, i_sa_0, i_r, 0, e as u32, false)?;
            if pl.use_f32_gate(gpu) {
                let w = &pl.wgate;
                let pi = push_pipe(&mut pipes, pipe_ink_op_m(gpu, OP_GATE_Q8_F32, 0, &self.keep[w.ci], &bufs[i_x0], &bufs[i_gate], &self.keep[w.pi], dummy, dummy)?);
                ops.push(PrefillOp::GateQ8 { pi, rows: w.rows, k: w.k });
            } else {
                add_dense(&pl.wgate, &mut pipes, &mut ops, i_x0, i_q8_0, i_sa_0, i_gate, 0, e as u32, false)?;
            }
            add_dense(&pl.wsink, &mut pipes, &mut ops, i_x0, i_q8_0, i_sa_0, i_sinks, 0, e as u32, false)?;
            if !pl.is_swa {
                add_dense(pl.wk_conv_proj.as_ref().unwrap(), &mut pipes, &mut ops, in_x1, in_q8_1, in_sa_1, i_k_dyn, 0, e as u32, false)?;
                add_dense(pl.wv_conv_proj.as_ref().unwrap(), &mut pipes, &mut ops, in_x2, in_q8_2, in_sa_2, i_v_dyn, 0, e as u32, false)?;
            }

            let slot_conv_base = (slot * self.slot_conv_floats) as u32;
            let k_st_off = slot_conv_base;
            let v_st_off = slot_conv_base + (kv_dim * 3) as u32;
            let attn_st_off = v_st_off + (kv_dim * 3) as u32;
            let ffn_st_off = attn_st_off + (e * 3) as u32;

            let (i_kc, i_vc, ring_mask, window, slot_base, seq_kv_pages) = if pl.is_swa {
                let sidx = self.swa_slot_idx[&slot];
                (self.i_k_swa, self.i_v_swa, self.swa_ring - 1, cfg.n_swa as u32, (sidx as u64 * self.swa_ring as u64 * kvw2) as u32, self.swa_per_seq_pages)
            } else {
                let sidx = self.full_slot_idx[&slot];
                (self.i_k_full, self.i_v_full, self.ctx - 1, u32::MAX, (sidx as u64 * self.ctx as u64 * kvw2) as u32, self.full_per_seq_pages)
            };

            let p_kvp = push_pipe(
                &mut pipes,
                pipe_ink_kv_prep_m(
                    gpu, 0,
                    &bufs[i_k_raw], &bufs[i_v_raw],
                    &self.keep[pl.i_k_conv], &self.keep[pl.i_v_conv],
                    &bufs[i_k_dyn], &bufs[i_v_dyn],
                    &self.keep[self.i_conv_state], &self.keep[i_kc], &self.keep[i_vc], &bufs[i_frame],
                )?,
            );
            ops.push(PrefillOp::KvPrep {
                pi: p_kvp,
                pc_base: PcInkKvPrep {
                    k_st_off, v_st_off, has_dyn: (!pl.is_swa) as u32, ring_mask, slot_base,
                    n_kv: nkv as u32, conv_sc: if pl.is_swa { sc_stat } else { sc_dyn },
                    qk_clip: cfg.qk_clip, eps, snap_stride: 0,
                },
                seq_kv_pages,
                gx: (2 * nkv) as u32,
                bar: true,
            });

            let p_clip_q = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_L2_CLIP, &bufs[i_q], &self.keep[pl.i_q_clip], &bufs[i_q], dummy, dummy, &bufs[i_frame])?);
            let p_clip_r = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_L2_CLIP, &bufs[i_r], &self.keep[pl.i_r_clip], &bufs[i_r], dummy, dummy, &bufs[i_frame])?);
            let use_tau = (!pl.is_swa) as u32;
            ops.push(PrefillOp::PerTok { pi: p_clip_q, push: ink_op_push(OP_L2_CLIP, hd as u32, 1, use_tau, 0, 0, cfg.qk_clip, 1.0), gx: nh as u32, mul8: false, bar: false });
            ops.push(PrefillOp::PerTok { pi: p_clip_r, push: ink_op_push(OP_L2_CLIP, n_rel as u32, 1, use_tau, 0, 0, cfg.relative_clip, 1.0), gx: nh as u32, mul8: false, bar: false });

            let p_att = push_pipe(
                &mut pipes,
                pipe_ink_attn_prefill(
                    gpu, &bufs[i_q], &bufs[i_r], &self.keep[i_kc], &self.keep[i_vc],
                    &self.keep[pl.i_rel_bias], &bufs[i_sinks], &bufs[i_attn_out], &bufs[i_frame],
                    &bufs[i_gate], &bufs[i_q8_attn], &bufs[i_sa_attn],
                )?,
            );
            let p_att_ragged = push_pipe(
                &mut pipes,
                pipe_ink_attn_spec(
                    gpu, 2, &bufs[i_q], &bufs[i_r], &self.keep[i_kc], &self.keep[i_vc],
                    &self.keep[pl.i_rel_bias], &bufs[i_sinks], &bufs[i_attn_out], &bufs[i_frame],
                    &bufs[i_gate], &bufs[i_q8_attn], &bufs[i_sa_attn],
                )?,
            );
            let extent = if pl.is_swa { cfg.n_swa } else { cfg.n_relative_extent } as u32;
            let pc_att = PcInkAttn { op: 2, use_frame: 1, pos: 0, ring_mask, window, extent, slot_base, n_kv: nkv as u32, gqa_rep: (nh / nkv) as u32, kq_scale };
            ops.push(PrefillOp::AttnPrefill { pi: p_att, pi_ragged: p_att_ragged, pc_base: pc_att, seq_kv_pages, gx: nh as u32, bar: true });

            add_dense(&pl.wo, &mut pipes, &mut ops, 0, i_q8_attn, i_sa_attn, i_wo_out, 0, 0, true)?;
            let p_ac = push_pipe(&mut pipes, pipe_ink_op_m(gpu, OP_SHORT_CONV, 0, &bufs[i_wo_out], &self.keep[pl.i_attn_post_conv], dummy, &self.keep[self.i_conv_state], &bufs[i_cur], &bufs[i_ffn_inp])?);
            let p_ac_seg = push_pipe(&mut pipes, pipe_ink_op_m_ex(gpu, OP_SHORT_CONV, 0, 1, &bufs[i_wo_out], &self.keep[pl.i_attn_post_conv], dummy, &self.keep[self.i_conv_state], &bufs[i_cur], &bufs[i_ffn_inp])?);
            let ac_flags = if starts_block { 0u32 } else { 2u32 };
            ops.push(PrefillOp::ShortConv { pi: p_ac, pi_seg: p_ac_seg, e: e as u32, st_off: attn_st_off, flags: ac_flags, sc: sc_stat, bar: true });
            ops.push(PrefillOp::ShortConv { pi: p_ac, pi_seg: p_ac_seg, e: e as u32, st_off: attn_st_off, flags: ac_flags | 8, sc: sc_stat, bar: true });

            if !has_loop {
                let p_fmnq = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX_NORM_Q, &bufs[i_blocks], &bufs[i_ffn_inp], &self.keep[pl.i_ffn_res_q_norm], &bufs[i_q8_0], &bufs[i_sa_0], &bufs[i_x0])?);
                ops.push(PrefillOp::PerTok { pi: p_fmnq, push: ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, n_blocks_cur, 0, 99, e as u32, eps, inv_sqrt_e), gx: 1, mul8: false, bar: true });
            } else {
                let p_fmix = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_DEPTH_MIX, &bufs[i_blocks], &bufs[i_ffn_inp], &self.keep[pl.i_ffn_res_q], &bufs[i_ffn_mix], dummy, &bufs[i_ctrl_in])?);
                ops.push(PrefillOp::PerTok { pi: p_fmix, push: ink_op_push(OP_DEPTH_MIX, e as u32, n_blocks_cur, 0, 99, 4, 1e-6, inv_sqrt_e), gx: 1, mul8: false, bar: true });
                let downs = pl.loop_down.as_ref().unwrap();
                let gains = pl.loop_gain.unwrap();
                let forgets = pl.loop_forget.unwrap();
                add_dense(&downs[3], &mut pipes, &mut ops, i_ctrl_in, 0, 0, i_ctrl_h[0], (6 * e) as u32, (8 * e) as u32, true)?;
                let p_up = push_pipe(&mut pipes, pipe_ink_op_m(gpu, OP_LOOP_CTRL_UP, 0, &self.keep[gains[3]], &self.keep[forgets[3]], &bufs[i_ctrl_h[0]], &bufs[i_ffn_mix], &bufs[i_msg_out], &bufs[i_ffn_mix])?);
                ops.push(PrefillOp::LoopUp { pi: p_up, e: e as u32, c_off: 0, m_off: (3 * e) as u32, d_off: 0, up_strides: 1 | (1u32 << 16), bar: true });
                let p_fn = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_RMS_NORM_W_QUANT, &bufs[i_ffn_mix], &self.keep[pl.i_ffn_norm], &bufs[i_x0], &bufs[i_q8_0], &bufs[i_sa_0], dummy)?);
                ops.push(PrefillOp::PerTok { pi: p_fn, push: ink_op_push(OP_RMS_NORM_W_QUANT, 0, e as u32, 1, e as u32, 0, eps, 0.0), gx: 1, mul8: false, bar: true });
            }

            add_dense(&pl.wrouter, &mut pipes, &mut ops, i_x0, i_q8_0, i_sa_0, i_router, 0, e as u32, true)?;
            let b_eb = pl.i_exp_bias.map(|idx| &self.keep[idx]).unwrap_or(dummy);
            let p_top8 = push_pipe(&mut pipes, pipe_ink_op_spec(gpu, OP_ROUTER_TOP8, &bufs[i_router], b_eb, dummy, &bufs[i_exp_ids], &bufs[i_exp_w], dummy)?);
            ops.push(PrefillOp::PerTok { pi: p_top8, push: ink_op_push(OP_ROUTER_TOP8, n_exp as u32, pl.i_exp_bias.is_some() as u32, k_exp as u32, 0, 0, cfg.expert_weights_scale, 0.0), gx: 1, mul8: false, bar: true });
            ops.push(PrefillOp::MoeGroup { pi: p_moe_grp, bar: true });

            let (gu_ci, gu_pi, gu_c, gu_sc) = pl.gu_exps;
            if gu_c == Canonical::Nvfp4 {
                let ws_buf = gu_sc.map(|idx| &self.keep[idx]).unwrap_or(ones_ws);
                let (rw_buf, out_buf, gu_pc) = if fuse_gu_situ {
                    (
                        &bufs[i_sa_mid],
                        &bufs[i_q8_mid],
                        PcNvfp4Id {
                            n_rows: (2 * n_ff) as u32,
                            n_blocks64: (e / 64) as u32,
                            act_stride_u32: cfg.situ_beta.to_bits(),
                            sa_stride: cfg.situ_linear_beta.to_bits(),
                            apply_rw: 3,
                        },
                    )
                } else {
                    (
                        &bufs[i_exp_w],
                        &bufs[i_gu_out],
                        PcNvfp4Id {
                            n_rows: (2 * n_ff) as u32,
                            n_blocks64: (e / 64) as u32,
                            act_stride_u32: (e / 4) as u32,
                            sa_stride: (e / 32) as u32,
                            apply_rw: 0,
                        },
                    )
                };
                let p_gu = push_pipe(&mut pipes, pipe_gemm_nvfp4_moe(gpu, &self.keep[gu_ci], &self.keep[gu_pi], &bufs[i_q8_0], &bufs[i_sa_0], &bufs[i_tiles], &bufs[i_sorted], ws_buf, rw_buf, out_buf)?);
                ops.push(PrefillOp::MoeGemm { pi: p_gu, push: bytemuck::bytes_of(&gu_pc).to_vec(), gx: ((2 * n_ff) as u32).div_ceil(tn_nv), nvfp4: true, bar: true });
            } else if is_gemm_moe_fmt(gu_c) {
                let fmt = misc_fmt(gu_c)?;
                let nb = (e / gu_c.block_elems() as usize) as u32;
                let (rw_buf, out_buf, gu_pc) = if fuse_gu_situ {
                    (
                        &bufs[i_sa_mid],
                        &bufs[i_q8_mid],
                        PcIdMisc {
                            n_rows: (2 * n_ff) as u32,
                            n_blocks: nb,
                            act_stride_u32: cfg.situ_beta.to_bits(),
                            sa_stride: cfg.situ_linear_beta.to_bits(),
                            apply_rw: 3,
                        },
                    )
                } else {
                    (
                        &bufs[i_exp_w],
                        &bufs[i_gu_out],
                        PcIdMisc {
                            n_rows: (2 * n_ff) as u32,
                            n_blocks: nb,
                            act_stride_u32: (e / 4) as u32,
                            sa_stride: (e / 32) as u32,
                            apply_rw: 0,
                        },
                    )
                };
                let p_gu = push_pipe(&mut pipes, pipe_gemm_misc_moe(gpu, fmt, &self.keep[gu_ci], &self.keep[gu_pi], &bufs[i_q8_0], &bufs[i_sa_0], &bufs[i_tiles], &bufs[i_sorted], rw_buf, out_buf, gu_pc.apply_rw, tab)?);
                ops.push(PrefillOp::MoeGemm { pi: p_gu, push: bytemuck::bytes_of(&gu_pc).to_vec(), gx: ((2 * n_ff) as u32).div_ceil(64), nvfp4: false, bar: true });
            } else {
                // Extended expert formats (`BF16`, `F16`) stay on the decode kernel: `gemv_id_misc`
                // (`apply_rw == 0` -> `act_slot = slot >> 3 = tok`) handles `T * 8` slots natively.
                let fmt = misc_fmt(gu_c)?;
                let nb = if matches!(gu_c, Canonical::Bf16 | Canonical::F16) {
                    (e / 32) as u32
                } else {
                    (e / gu_c.block_elems() as usize) as u32
                };
                let p_gu = push_pipe(&mut pipes, pipe_id_misc_m_tab(gpu, fmt, 1, &self.keep[gu_ci], &self.keep[gu_pi], &bufs[i_q8_0], &bufs[i_sa_0], &bufs[i_exp_ids], &bufs[i_exp_w], &bufs[i_gu_out], tab)?);
                let gu_pc = PcIdMisc {
                    n_rows: (2 * n_ff) as u32,
                    n_blocks: nb,
                    act_stride_u32: (e / 4) as u32,
                    sa_stride: (e / 32) as u32,
                    apply_rw: 0,
                };
                ops.push(PrefillOp::MiscDense { pi: p_gu, push: bytemuck::bytes_of(&gu_pc).to_vec(), gx: ((2 * n_ff) as u32).div_ceil(8), mul8: true, bar: true });
            }

            if !fuse_gu_situ {
                let n_grp = (n_ff / 32) as u32;
                let (situ_scale, has_expert_scale) = if gu_c != Canonical::Nvfp4 {
                    match gu_sc {
                        Some(idx) => (&self.keep[idx], 1u32),
                        None => (ones_ws, 0u32),
                    }
                } else {
                    (ones_ws, 0u32)
                };
                let p_situ_layer = push_pipe(
                    &mut pipes,
                    pipe_ink_op_spec(
                        gpu,
                        OP_SITU_QUANT,
                        &bufs[i_gu_out],
                        situ_scale,
                        &bufs[i_exp_ids],
                        &bufs[i_q8_mid],
                        &bufs[i_sa_mid],
                        dummy,
                    )?,
                );
                ops.push(PrefillOp::PerTok {
                    pi: p_situ_layer,
                    push: ink_op_push(OP_SITU_QUANT, n_ff as u32, n_grp, has_expert_scale, 0, 0, cfg.situ_beta, cfg.situ_linear_beta),
                    gx: n_grp.div_ceil(8),
                    mul8: true,
                    bar: true,
                });
            }
            if use_atomic_dn {
                ops.push(PrefillOp::FillZero { bi: i_dn_out, words_per_tok: e as u32, bar: false });
            }

            let dn_rw_mode = if use_atomic_dn { 2u32 } else { 1u32 };
            let (dn_ci, dn_pi, dn_c, dn_sc) = pl.dn_exps;
            if dn_c == Canonical::Nvfp4 {
                let ws_buf = dn_sc.map(|idx| &self.keep[idx]).unwrap_or(ones_ws);
                let p_dn = push_pipe(&mut pipes, pipe_gemm_nvfp4_moe(gpu, &self.keep[dn_ci], &self.keep[dn_pi], &bufs[i_q8_mid], &bufs[i_sa_mid], &bufs[i_tiles], &bufs[i_sorted], ws_buf, &bufs[i_exp_w], &bufs[i_dn_out])?);
                let pc = PcNvfp4Id { n_rows: e as u32, n_blocks64: (n_ff / 64) as u32, act_stride_u32: (n_ff / 4) as u32, sa_stride: (n_ff / 32) as u32, apply_rw: dn_rw_mode };
                ops.push(PrefillOp::MoeGemm { pi: p_dn, push: bytemuck::bytes_of(&pc).to_vec(), gx: (e as u32).div_ceil(tn_nv), nvfp4: true, bar: true });
            } else if is_gemm_moe_fmt(dn_c) {
                let fmt = misc_fmt(dn_c)?;
                let nb = (n_ff / dn_c.block_elems() as usize) as u32;
                let p_dn = push_pipe(&mut pipes, pipe_gemm_misc_moe(gpu, fmt, &self.keep[dn_ci], &self.keep[dn_pi], &bufs[i_q8_mid], &bufs[i_sa_mid], &bufs[i_tiles], &bufs[i_sorted], &bufs[i_exp_w], &bufs[i_dn_out], dn_rw_mode, tab)?);
                let pc = PcIdMisc { n_rows: e as u32, n_blocks: nb, act_stride_u32: (n_ff / 4) as u32, sa_stride: (n_ff / 32) as u32, apply_rw: dn_rw_mode };
                ops.push(PrefillOp::MoeGemm { pi: p_dn, push: bytemuck::bytes_of(&pc).to_vec(), gx: (e as u32).div_ceil(64), nvfp4: false, bar: true });
            } else {
                let fmt = misc_fmt(dn_c)?;
                let nb = if matches!(dn_c, Canonical::Bf16 | Canonical::F16) {
                    (n_ff / 32) as u32
                } else {
                    (n_ff / dn_c.block_elems() as usize) as u32
                };
                let p_dn = push_pipe(&mut pipes, pipe_id_misc_m_tab(gpu, fmt, 1, &self.keep[dn_ci], &self.keep[dn_pi], &bufs[i_q8_mid], &bufs[i_sa_mid], &bufs[i_exp_ids], &bufs[i_exp_w], &bufs[i_dn_out], tab)?);
                let pc = PcIdMisc { n_rows: e as u32, n_blocks: nb, act_stride_u32: (n_ff / 4) as u32, sa_stride: (n_ff / 32) as u32, apply_rw: 1 };
                ops.push(PrefillOp::MiscDense { pi: p_dn, push: bytemuck::bytes_of(&pc).to_vec(), gx: (e as u32).div_ceil(8), mul8: true, bar: true });
            }

            let fc_base_flags = if use_atomic_dn { 2u32 } else { 2 | 4 };
            let p_fc = push_pipe(&mut pipes, pipe_ink_op_m(gpu, OP_SHORT_CONV, 0, &bufs[i_dn_out], &self.keep[pl.i_ffn_post_conv], dummy, &self.keep[self.i_conv_state], &bufs[i_ffn_inp], &bufs[i_cur])?);
            let p_fc_seg = push_pipe(&mut pipes, pipe_ink_op_m_ex(gpu, OP_SHORT_CONV, 0, 1, &bufs[i_dn_out], &self.keep[pl.i_ffn_post_conv], dummy, &self.keep[self.i_conv_state], &bufs[i_ffn_inp], &bufs[i_cur])?);
            ops.push(PrefillOp::ShortConv { pi: p_fc, pi_seg: p_fc_seg, e: e as u32, st_off: ffn_st_off, flags: fc_base_flags, sc: sc_stat, bar: true });
            ops.push(PrefillOp::ShortConv { pi: p_fc, pi_seg: p_fc_seg, e: e as u32, st_off: ffn_st_off, flags: fc_base_flags | 8, sc: sc_stat, bar: true });
        }

        // Capture final DSpark target tap (visit 48)
        ops.push(PrefillOp::PerTok {
            pi: p_copy_taps,
            push: ink_op_push(OP_COPY_F32, e as u32, 0, (3 * e) as u32, e as u32, (4 * e) as u32, 0.0, 0.0),
            gx: (e as u32).div_ceil(256),
            mul8: false,
            bar: true,
        });

        let v_head = if self.cmd_commit_conv.len() >= 64 || self.n_seq_slots > 1 {
            let v_cap = 64usize;
            let i_v_logits = alloc_f32(&mut bufs, gpu, v_cap * cfg.vocab_padded)?;
            let i_v_am_val = alloc_f32(&mut bufs, gpu, v_cap * 64)?;
            let i_v_am_idx = alloc_f32(&mut bufs, gpu, v_cap * 64)?;
            let i_v_argmax = alloc_f32(&mut bufs, gpu, v_cap)?;
            let p_mnq = push_pipe(
                &mut pipes,
                pipe_ink_op_spec(
                    gpu,
                    OP_DEPTH_MIX_NORM_Q,
                    &bufs[i_blocks],
                    &bufs[i_cur],
                    &self.keep[self.i_out_rq_norm],
                    &bufs[i_q8_0],
                    &bufs[i_sa_0],
                    &bufs[i_x0],
                )?,
            );
            let (p_lm_pipe, lm_tile_n, lm_blocks, lm_is_misc, lm_push_fixed) = match self.lm_head_canon {
                Canonical::Q8 => (
                    pipe_gemm_q8(gpu, &self.keep[self.lm_head_ci], &self.keep[self.lm_head_pi], &bufs[i_q8_0], &bufs[i_sa_0], &bufs[i_v_logits])?,
                    gemm_q8_tile_n(gpu),
                    (e / 32) as u32,
                    false,
                    Vec::new(),
                ),
                Canonical::Q2K | Canonical::Q3K | Canonical::Q4K | Canonical::Q5K | Canonical::Q6K => (
                    pipe_gemm_kq_dp4a(gpu, self.lm_head_canon, &self.keep[self.lm_head_ci], &self.keep[self.lm_head_pi], &bufs[i_q8_0], &bufs[i_sa_0], &bufs[i_v_logits])?,
                    64,
                    (e / 256) as u32,
                    false,
                    Vec::new(),
                ),
                Canonical::F32 => (
                    pipe_gemm_f32(gpu, &self.keep[self.lm_head_ci], &bufs[i_x0], &bufs[i_v_logits])?,
                    32,
                    e as u32,
                    false,
                    Vec::new(),
                ),
                Canonical::Nvfp4 => {
                    let p = pipe_nvfp4_id_m(gpu, 1, &self.keep[self.lm_head_ci], &self.keep[self.lm_head_pi], &bufs[i_q8_0], &bufs[i_sa_0], &bufs[i_pf_zero_ids], ones_ws, &bufs[i_pf_ones_rw], &bufs[i_v_logits])?;
                    let pc = PcNvfp4Id { n_rows: cfg.vocab_padded as u32, n_blocks64: (e / 64) as u32, act_stride_u32: (e / 4) as u32, sa_stride: (e / 32) as u32, apply_rw: 1 };
                    (p, 8, (e / 64) as u32, true, bytemuck::bytes_of(&pc).to_vec())
                }
                other if kernels::qwen4::canonical_misc_fmt(other).is_some() => {
                    let fmt = kernels::qwen4::canonical_misc_fmt(other).unwrap();
                    let nb = if matches!(other, Canonical::Bf16 | Canonical::F16) { (e / 32) as u32 } else { (e / other.block_elems() as usize) as u32 };
                    let p = pipe_id_misc_m_tab(gpu, fmt, 1, &self.keep[self.lm_head_ci], &self.keep[self.lm_head_pi], &bufs[i_q8_0], &bufs[i_sa_0], &bufs[i_pf_zero_ids], &bufs[i_pf_ones_rw], &bufs[i_v_logits], tab)?;
                    let pc = PcIdMisc { n_rows: cfg.vocab_padded as u32, n_blocks: nb, act_stride_u32: (e / 4) as u32, sa_stride: (e / 32) as u32, apply_rw: 1 };
                    (p, 8, nb, true, bytemuck::bytes_of(&pc).to_vec())
                }
                other => bail!("unsupported lm_head format {other:?} for WMMA verify"),
            };
            let p_lm = push_pipe(&mut pipes, p_lm_pipe);
            let p_sc = push_pipe(
                &mut pipes,
                pipe_ink_op_spec(gpu, OP_SOFTCAP_ARGMAX, &bufs[i_v_logits], &bufs[i_v_am_val], dummy, &bufs[i_v_am_idx], dummy, dummy)?,
            );
            let p_red = push_pipe(
                &mut pipes,
                pipe_ink_op_spec(gpu, OP_ARGMAX_REDUCE, &bufs[i_v_am_val], dummy, dummy, &bufs[i_v_am_idx], &bufs[i_v_argmax], dummy)?,
            );
            Some(VerifyOutHead { p_mnq, p_lm, lm_tile_n, lm_blocks, lm_is_misc, lm_push_fixed, p_sc, p_red, i_argmax: i_v_argmax, n_blocks_end: n_blocks_cur })
        } else {
            None
        };

        let mut plan = PrefillPlan {
            t_cap,
            moe_tile_m,
            attn_br,
            bufs,
            pipes,
            ops,
            v_head,
            cmd_full: Vec::new(),
            i_cur,
            i_frame,
            i_blocks,
            i_taps,
        };
        let pushes_full = plan.build_pushes(t_cap);
        let items_full = plan.build_items(&pushes_full, t_cap);
        let n_splits = if t_cap > 1024 { 8 } else if t_cap > 512 { 4 } else { 2 };
        let step_sz = items_full.len().div_ceil(n_splits);
        let mut cmds = Vec::with_capacity(n_splits);
        for chunk_items in items_full.chunks(step_sz) {
            cmds.push(gpu.record_items(chunk_items)?);
        }
        plan.cmd_full = cmds;
        gpu.ensure_imports_resident("Inkling")?;

        let _ = self.prefill_plan.set(plan);
        Ok(self.prefill_plan.get().unwrap())
    }

    /// Chunked tiled-GEMM prefill of `tokens` starting at `pos0`.
    /// Updates KV cache & live conv state in-place; when `need_logits` is true, computes logits &
    /// greedy next-token ONLY on the final token (`read_softcapped_logits` returns its logits).
    /// When `on_chunk_taps` is provided, calls it with `(taps_buf, chunk_pos0, chunk_len)` after each chunk.
    pub fn prefill_with_hook<F>(
        &self,
        gpu: &Gpu,
        tokens: &[u32],
        pos0: u32,
        need_logits: bool,
        on_chunk_taps: Option<F>,
    ) -> Result<(Option<u32>, f64)>
    where
        F: FnMut(&Buf, u32, usize) -> Result<()>,
    {
        self.prefill_with_hook_splits(gpu, tokens, pos0, need_logits, &[], on_chunk_taps)
    }

    /// [`Self::prefill_with_hook`], plus ascending absolute-position `splits` that each force a
    /// chunk to end exactly there. The hook then observes `cpos + t == split`, so a snapshot's
    /// KV/conv state matches `tokens[..split]` at anchor positions off the `t_cap` grid.
    fn prefill_with_hook_splits<F>(
        &self,
        gpu: &Gpu,
        tokens: &[u32],
        pos0: u32,
        need_logits: bool,
        splits: &[usize],
        mut on_chunk_taps: Option<F>,
    ) -> Result<(Option<u32>, f64)>
    where
        F: FnMut(&Buf, u32, usize) -> Result<()>,
    {
        if tokens.is_empty() {
            return Ok((None, 0.0));
        }
        anyhow::ensure!(
            (pos0 as usize)
                .checked_add(tokens.len())
                .is_some_and(|end| end <= self.ctx as usize),
            "prefill length {} at pos {pos0} exceeds ctx {}",
            tokens.len(),
            self.ctx
        );
        let p = self.ensure_prefill_plan(gpu)?;
        let e = self.cfg.n_embd;
        let mut total_secs = 0.0f64;
        let mut offset = 0usize;
        let mut emb = Vec::new();
        let mut frame = Vec::new();

        while offset < tokens.len() {
            cancel::check()?;
            let abs_start = pos0 as usize + offset;
            let mut t = (tokens.len() - offset).min(p.t_cap);
            if let Some(&sp) = splits.iter().find(|&&sp| sp > abs_start && sp < abs_start + t) {
                t = sp - abs_start;
            }
            let chunk = &tokens[offset..offset + t];
            let cpos = pos0 + offset as u32;

            emb.resize(t * e, 0.0);
            for (i, &tok) in chunk.iter().enumerate() {
                self.embed_token_f32(tok, &mut emb[i * e..(i + 1) * e]);
            }
            gpu.write_buf(&p.bufs[p.i_cur], bytemuck::cast_slice(&emb))?;

            frame.clear();
            frame.push(cpos);
            for i in 0..t {
                frame.push(self.cfg.tau(cpos as usize + i).to_bits());
            }
            gpu.write_buf(&p.bufs[p.i_frame], bytemuck::cast_slice(&frame))?;

            if t == p.t_cap {
                for cmd in &p.cmd_full {
                    total_secs += gpu.submit_recorded(cmd)?;
                }
            } else {
                let pushes = p.build_pushes(t);
                let items = p.build_items(&pushes, t);
                let n_splits = if t > 1024 { 8 } else if t > 512 { 4 } else { 2 };
                let step_sz = items.len().div_ceil(n_splits);
                for chunk_items in items.chunks(step_sz) {
                    total_secs += gpu.run_items(chunk_items, 1)?;
                }
            }

            if let Some(ref mut cb) = on_chunk_taps {
                cb(&p.bufs[p.i_taps], cpos, t)?;
            }

            let is_last = offset + t == tokens.len();
            if is_last && need_logits {
                let cur_off = ((t - 1) * e * 4) as u64;
                let blk_off = ((t - 1) * 6 * e * 4) as u64;
                total_secs += gpu.run_items(
                    &[
                        Item::Copy(&p.bufs[p.i_cur], cur_off, &self.keep[self.i_cur], 0, (e * 4) as u64),
                        Item::Copy(&p.bufs[p.i_blocks], blk_off, &self.keep[self.i_blocks], 0, (6 * e * 4) as u64),
                    ],
                    1,
                )?;
                total_secs += gpu.submit_recorded(&self.cmd_out_head_m1)?;
            }
            offset += t;
        }

        if need_logits {
            let mut tok_out = [0u32; 1];
            gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut tok_out))?;
            Ok((Some(tok_out[0]), total_secs))
        } else {
            Ok((None, total_secs))
        }
    }

    /// Speculative INT8-WMMA batch verification for `2 <= tokens.len() <= 64`!
    /// Populates `conv_state[1..=t]` rollback snapshots without clobbering `conv_state[0]`
    /// and leaves `p.bufs[p.i_taps]` ready for `DsparkGpu::inject_from_taps`.
    pub fn step_verify_wmma(&self, gpu: &Gpu, tokens: &[u32], pos0: u32) -> Result<(Vec<u32>, f64)> {
        let t = tokens.len();
        if t < 2 || t > 64 {
            bail!("step_verify_wmma expected 2..=64 tokens, got {t}");
        }
        let p = self.ensure_prefill_plan(gpu)?;
        let vh = p.v_head.as_ref().context("WMMA verify head unavailable on this GPU")?;
        let e = self.cfg.n_embd;

        let mut emb = vec![0.0f32; t * e];
        for (i, &tok) in tokens.iter().enumerate() {
            self.embed_token_f32(tok, &mut emb[i * e..(i + 1) * e]);
        }
        gpu.write_buf(&p.bufs[p.i_cur], bytemuck::cast_slice(&emb))?;

        let mut frame = Vec::with_capacity(1 + t);
        frame.push(pos0);
        for i in 0..t {
            frame.push(self.cfg.tau(pos0 as usize + i).to_bits());
        }
        gpu.write_buf(&p.bufs[p.i_frame], bytemuck::cast_slice(&frame))?;

        let snap_floats = (self.conv_state_bytes / 4) as u32;
        let pushes = p.build_pushes_mode(t, snap_floats, None);
        let mut items = p.build_items(&pushes, t);

        let t_u32 = t as u32;
        let inv_sqrt_e = 1.0 / (e as f32).sqrt();
        let push_mnq = ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, vh.n_blocks_end, 0, 99, e as u32, self.cfg.rms_eps, inv_sqrt_e);
        let push_lm = if vh.lm_is_misc {
            vh.lm_push_fixed.clone()
        } else if self.lm_head_canon == Canonical::F32 {
            bytemuck::bytes_of(&PcGemmF32 {
                n_rows: self.cfg.vocab_padded as u32,
                k: e as u32,
                x_off: 0,
                n_tok: t_u32,
                x_stride: e as u32,
            })
            .to_vec()
        } else {
            bytemuck::bytes_of(&PcGemm {
                n_rows: self.cfg.vocab_padded as u32,
                n_blocks: vh.lm_blocks,
                n_tok: t_u32,
                pad: 0,
            })
            .to_vec()
        };
        let push_sc = ink_op_push(
            OP_SOFTCAP_ARGMAX,
            self.cfg.vocab_unpadded as u32,
            0,
            self.cfg.vocab_padded as u32,
            0,
            0,
            self.cfg.final_logit_softcap,
            0.0,
        );
        let push_red = ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0);

        items.push(Item::Dispatch2(&p.pipes[vh.p_mnq], &push_mnq, 1, t_u32, true));
        let lm_gy = if vh.lm_is_misc { t_u32 } else { t_u32.div_ceil(64) };
        items.push(Item::Dispatch2(&p.pipes[vh.p_lm], &push_lm, (self.cfg.vocab_padded as u32).div_ceil(vh.lm_tile_n), lm_gy, true));
        items.push(Item::Dispatch2(&p.pipes[vh.p_sc], &push_sc, 64, t_u32, true));
        items.push(Item::Dispatch2(&p.pipes[vh.p_red], &push_red, 1, t_u32, true));

        let mid = items.len() / 2;
        let mut secs = gpu.run_items(&items[..mid], 1)?;
        secs += gpu.run_items(&items[mid..], 1)?;

        let mut preds = vec![0u32; t];
        gpu.read_buf(&p.bufs[vh.i_argmax], bytemuck::cast_slice_mut(&mut preds))?;
        Ok((preds, secs))
    }

    /// Zero sequence `slot`'s private `conv_state[1 + slot]` (`0 <= slot < self.n_seq_slots`).
    pub fn reset_seq_slot(&self, gpu: &Gpu, slot: usize) -> Result<()> {
        if slot >= self.n_seq_slots {
            bail!("reset_seq_slot slot={slot} >= n_seq_slots={}", self.n_seq_slots);
        }
        let zeros = vec![0u8; self.conv_state_bytes];
        let off = ((1 + slot) * self.conv_state_bytes) as u64;
        gpu.write_buf_at(&self.keep[self.i_conv_state], off, &zeros)
    }

    fn write_ms_meta(&self, gpu: &Gpu, frame_buf: &Buf, positions: &[u32], seq_slots: &[u32]) -> Result<()> {
        let t = positions.len();
        let mut frame = vec![0u32; 4096 + t];
        frame[0] = positions[0];
        for i in 0..t {
            frame[1 + i] = self.cfg.tau(positions[i] as usize).to_bits();
            frame[2048 + i] = positions[i];
            frame[4096 + i] = seq_slots[i];
        }
        gpu.write_buf(frame_buf, bytemuck::cast_slice(&frame))?;
        let conv_floats = self.conv_state_bytes / 4;
        let meta_byte_off = (self.conv_meta_slot as usize * conv_floats * 4) as u64;
        gpu.write_buf_at(&self.keep[self.i_conv_state], meta_byte_off, bytemuck::cast_slice(seq_slots))
    }

    /// Return the candidate slot holding the longest strict proper cached prefix of `ids`
    /// (`>= INK_BATCH_PREFIX_MIN` tokens), or `None` when no candidate matches.
    pub fn batched_slot_hint(&self, ids: &[u32], candidates: &[usize]) -> Option<usize> {
        if self.slot_prefix_snaps.is_empty() || ids.len() <= INK_BATCH_PREFIX_MIN {
            return None;
        }
        let toks = self.slot_prefix_tokens.borrow();
        candidates
            .iter()
            .copied()
            .filter_map(|sl| {
                let cached = toks.get(sl)?;
                if cached.len() >= INK_BATCH_PREFIX_MIN && ids.len() > cached.len() && ids.starts_with(cached) {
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
        self.last_batch_prefix_hits.borrow().last().copied().unwrap_or(0)
    }

    /// Per-slot cached prefix lengths reused by the most recent `prefill_ragged_slots` call.
    pub fn last_batch_prefix_hits(&self) -> Vec<usize> {
        self.last_batch_prefix_hits.borrow().clone()
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ragged_chunks(
        &self,
        gpu: &Gpu,
        p: &PrefillPlan,
        vh: &VerifyOutHead,
        conv_floats: u32,
        ms_f1: f32,
        flat_tok: &[u32],
        flat_pos: &[u32],
        flat_seq: &[u32],
        final_rows: &[(usize, usize)], // (prompt_idx, global_tok_idx)
        out_first: &mut [u32],
    ) -> Result<f64> {
        let e = self.cfg.n_embd;
        let total_toks = flat_tok.len();
        let mut total_secs = 0.0f64;
        let mut offset = 0usize;
        let mut emb = Vec::new();

        while offset < total_toks {
            cancel::check()?;
            let t = (total_toks - offset).min(p.t_cap);
            emb.resize(t * e, 0.0);
            for i in 0..t {
                self.embed_token_f32(flat_tok[offset + i], &mut emb[i * e..(i + 1) * e]);
            }
            gpu.write_buf(&p.bufs[p.i_cur], bytemuck::cast_slice(&emb))?;
            self.write_ms_meta(gpu, &p.bufs[p.i_frame], &flat_pos[offset..offset + t], &flat_seq[offset..offset + t])?;

            let pushes = p.build_pushes_mode(t, conv_floats, Some(ms_f1));
            let items = p.build_items_mode(&pushes, t, true);
            let n_splits = if t > 1024 { 8 } else if t > 512 { 4 } else { 2 };
            let step_sz = items.len().div_ceil(n_splits);
            for chunk_items in items.chunks(step_sz) {
                total_secs += gpu.run_items(chunk_items, 1)?;
            }

            let mut finals_in_chunk: Vec<(usize, usize)> = Vec::new();
            for &(bi, gidx) in final_rows {
                if gidx >= offset && gidx < offset + t {
                    finals_in_chunk.push((bi, gidx - offset));
                }
            }
            if !finals_in_chunk.is_empty() {
                let nb = finals_in_chunk.len();
                let cur_row_b = (e * 4) as u64;
                let blk_row_b = (6 * e * 4) as u64;
                let mut stage1 = Vec::with_capacity(nb * 2);
                let mut stage2 = Vec::with_capacity(nb * 2);
                for (dst_i, &(_, src_i)) in finals_in_chunk.iter().enumerate() {
                    stage1.push(Item::Copy(&p.bufs[p.i_cur], src_i as u64 * cur_row_b, &p.bufs[p.i_cur + 1], dst_i as u64 * cur_row_b, cur_row_b));
                    stage1.push(Item::Copy(&p.bufs[p.i_blocks], src_i as u64 * blk_row_b, &p.bufs[p.i_blocks + 4], dst_i as u64 * blk_row_b, blk_row_b));
                    stage2.push(Item::Copy(&p.bufs[p.i_cur + 1], dst_i as u64 * cur_row_b, &p.bufs[p.i_cur], dst_i as u64 * cur_row_b, cur_row_b));
                    stage2.push(Item::Copy(&p.bufs[p.i_blocks + 4], dst_i as u64 * blk_row_b, &p.bufs[p.i_blocks], dst_i as u64 * blk_row_b, blk_row_b));
                }
                total_secs += gpu.run_items(&stage1, 1)?;
                total_secs += gpu.run_items(&stage2, 1)?;

                let nb_u32 = nb as u32;
                let inv_sqrt_e = 1.0 / (e as f32).sqrt();
                let push_mnq = ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, vh.n_blocks_end, 0, 99, e as u32, self.cfg.rms_eps, inv_sqrt_e);
                let push_lm = bytemuck::bytes_of(&PcGemm {
                    n_rows: self.cfg.vocab_padded as u32,
                    n_blocks: vh.lm_blocks,
                    n_tok: nb_u32,
                    pad: 0,
                })
                .to_vec();
                let push_sc = ink_op_push(
                    OP_SOFTCAP_ARGMAX,
                    self.cfg.vocab_unpadded as u32,
                    0,
                    self.cfg.vocab_padded as u32,
                    0,
                    0,
                    self.cfg.final_logit_softcap,
                    0.0,
                );
                let push_red = ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0);
                let head_items = [
                    Item::Dispatch2(&p.pipes[vh.p_mnq], &push_mnq, 1, nb_u32, true),
                    Item::Dispatch2(&p.pipes[vh.p_lm], &push_lm, (self.cfg.vocab_padded as u32).div_ceil(vh.lm_tile_n), nb_u32.div_ceil(64), true),
                    Item::Dispatch2(&p.pipes[vh.p_sc], &push_sc, 64, nb_u32, true),
                    Item::Dispatch2(&p.pipes[vh.p_red], &push_red, 1, nb_u32, true),
                ];
                total_secs += gpu.run_items(&head_items, 1)?;
                let mut preds = vec![0u32; nb];
                gpu.read_buf(&p.bufs[vh.i_argmax], bytemuck::cast_slice_mut(&mut preds))?;
                for ((bi, _), pred) in finals_in_chunk.into_iter().zip(preds) {
                    out_first[bi] = pred;
                }
            }
            offset += t;
        }
        Ok(total_secs)
    }

    /// Ragged INT8-WMMA multi-prompt prefill across `prompts = &[(seq_slot, prompt_ids), ...]`.
    /// Reuses each slot's frozen post-prefill conv/SWA snapshot when `prompt_ids` strictly extends
    /// the slot's cached prefix, packs all remaining suffix tokens together in `t_cap`-token WMMA
    /// chunks (zero padding!), and computes `lm_head` argmax ONLY on each prompt's final token.
    pub fn prefill_ragged_slots(&self, gpu: &Gpu, prompts: &[(usize, &[u32])]) -> Result<(Vec<u32>, f64)> {
        if prompts.is_empty() {
            return Ok((Vec::new(), 0.0));
        }
        if prompts.len() > 64 {
            bail!("prefill_ragged_slots supports up to 64 prompts per call, got {}", prompts.len());
        }
        let p = self.ensure_prefill_plan(gpu)?;
        let vh = p.v_head.as_ref().context("WMMA verify head unavailable")?;
        let conv_floats = (self.conv_state_bytes / 4) as u32;
        let ms_f1 = f32::from_bits((conv_floats / 64) | (self.conv_meta_slot << 16));
        let snaps_enabled = !self.slot_prefix_snaps.is_empty();

        // Validate inputs and reject duplicate slots within a single ragged batch.
        let mut seen_slot_mask = 0u64;
        for &(slot, ids) in prompts {
            if ids.is_empty() {
                bail!("empty prompt in prefill_ragged_slots");
            }
            anyhow::ensure!(
                ids.len() <= self.ctx as usize,
                "prompt length {} exceeds ctx {}",
                ids.len(),
                self.ctx
            );
            if slot >= self.n_seq_slots {
                bail!("slot {slot} >= n_seq_slots {}", self.n_seq_slots);
            }
            let bit = 1u64 << slot;
            anyhow::ensure!((seen_slot_mask & bit) == 0, "duplicate slot {slot} in prefill_ragged_slots");
            seen_slot_mask |= bit;
        }

        // Clear snapshot tags BEFORE modifying GPU buffers so an error/cancel mid-prefill never
        // leaves a stale tag pointing to overwritten KV/conv state.
        let mut slot_plan: Vec<(usize, usize, usize)> = Vec::with_capacity(prompts.len()); // (slot, pos0, snap_end)
        let mut restore_items: Vec<Item<'_>> = Vec::with_capacity(prompts.len() * 3);
        {
            let mut toks = self.slot_prefix_tokens.borrow_mut();
            for &(slot, ids) in prompts {
                let prev = if snaps_enabled {
                    std::mem::take(&mut toks[slot])
                } else {
                    Vec::new()
                };
                let pos0 = if snaps_enabled
                    && prev.len() >= INK_BATCH_PREFIX_MIN
                    && ids.len() > prev.len()
                    && ids.starts_with(&prev)
                {
                    let snap = &self.slot_prefix_snaps[slot];
                    restore_items.push(Item::Copy(
                        &self.keep[snap.i_conv],
                        0,
                        &self.keep[self.i_conv_state],
                        ((1 + slot) * self.conv_state_bytes) as u64,
                        self.conv_state_bytes as u64,
                    ));
                    if self.swa_per_seq_bytes > 0 {
                        let dst_swa = slot as u64 * self.swa_per_seq_bytes;
                        restore_items.push(Item::Copy(
                            &self.keep[snap.i_swa_k],
                            0,
                            &self.keep[self.i_k_swa],
                            dst_swa,
                            self.swa_per_seq_bytes,
                        ));
                        restore_items.push(Item::Copy(
                            &self.keep[snap.i_swa_v],
                            0,
                            &self.keep[self.i_v_swa],
                            dst_swa,
                            self.swa_per_seq_bytes,
                        ));
                    }
                    prev.len()
                } else {
                    restore_items.push(Item::Fill(
                        &self.keep[self.i_conv_state],
                        ((1 + slot) * self.conv_state_bytes) as u64,
                        self.conv_state_bytes as u64,
                        0,
                        false,
                    ));
                    0
                };
                // Inkling chat prompts append `<|message_model|><|content_thinking|>Respond directly.<|end_message|><|message_model|><|content_text|>`
                // which is stripped when the turn moves into history; snapshot right before the first
                // `<|message_model|>` in the last 16 tokens so Turn N+1 strictly extends the prefix.
                let snap_end = if snaps_enabled {
                    self.msg_model_tok_id
                        .and_then(|tid| {
                            let tail_lo = ids.len().saturating_sub(16);
                            ids[tail_lo..]
                                .iter()
                                .position(|&t| t == tid)
                                .map(|rel| tail_lo + rel)
                                .filter(|&sp| sp >= pos0 && sp < ids.len() && sp >= INK_BATCH_PREFIX_MIN)
                        })
                        .unwrap_or(ids.len())
                } else {
                    ids.len()
                };
                slot_plan.push((slot, pos0, snap_end));
            }
        }

        let mut total_secs = 0.0f64;
        if !restore_items.is_empty() {
            total_secs += gpu.run_items(&restore_items, 1)?;
        }

        let mut out_first = vec![0u32; prompts.len()];

        // Phase 1: prefill each slot's `[pos0..snap_end)` suffix; score final rows for slots where `snap_end == ids.len()`.
        let mut flat_tok = Vec::new();
        let mut flat_pos = Vec::new();
        let mut flat_seq = Vec::new();
        let mut final_rows_p1 = Vec::new();
        for (bi, (&(slot, ids), &(_, pos0, snap_end))) in prompts.iter().zip(&slot_plan).enumerate() {
            for pi in pos0..snap_end {
                flat_tok.push(ids[pi]);
                flat_pos.push(pi as u32);
                flat_seq.push(slot as u32);
            }
            if snap_end == ids.len() {
                final_rows_p1.push((bi, flat_tok.len() - 1));
            }
        }
        if !flat_tok.is_empty() {
            total_secs += self.run_ragged_chunks(
                gpu,
                p,
                vh,
                conv_floats,
                ms_f1,
                &flat_tok,
                &flat_pos,
                &flat_seq,
                &final_rows_p1,
                &mut out_first,
            )?;
        }

        // Snapshot each slot's live conv + SWA ring right at `snap_end` (before Phase-2 generation scaffold).
        if snaps_enabled {
            let mut save_items: Vec<Item<'_>> = Vec::with_capacity(prompts.len() * 3);
            for &(slot, _, snap_end) in &slot_plan {
                if snap_end >= INK_BATCH_PREFIX_MIN {
                    let snap = &self.slot_prefix_snaps[slot];
                    save_items.push(Item::Copy(
                        &self.keep[self.i_conv_state],
                        ((1 + slot) * self.conv_state_bytes) as u64,
                        &self.keep[snap.i_conv],
                        0,
                        self.conv_state_bytes as u64,
                    ));
                    if self.swa_per_seq_bytes > 0 {
                        let src_swa = slot as u64 * self.swa_per_seq_bytes;
                        save_items.push(Item::Copy(
                            &self.keep[self.i_k_swa],
                            src_swa,
                            &self.keep[snap.i_swa_k],
                            0,
                            self.swa_per_seq_bytes,
                        ));
                        save_items.push(Item::Copy(
                            &self.keep[self.i_v_swa],
                            src_swa,
                            &self.keep[snap.i_swa_v],
                            0,
                            self.swa_per_seq_bytes,
                        ));
                    }
                }
            }
            if !save_items.is_empty() {
                total_secs += gpu.run_items(&save_items, 1)?;
            }
        }

        // Phase 2: prefill tiny `[snap_end..ids.len())` generation-prompt tails and score their final rows.
        flat_tok.clear();
        flat_pos.clear();
        flat_seq.clear();
        let mut final_rows_p2 = Vec::new();
        for (bi, (&(slot, ids), &(_, _, snap_end))) in prompts.iter().zip(&slot_plan).enumerate() {
            if snap_end < ids.len() {
                for pi in snap_end..ids.len() {
                    flat_tok.push(ids[pi]);
                    flat_pos.push(pi as u32);
                    flat_seq.push(slot as u32);
                }
                final_rows_p2.push((bi, flat_tok.len() - 1));
            }
        }
        if !flat_tok.is_empty() {
            total_secs += self.run_ragged_chunks(
                gpu,
                p,
                vh,
                conv_floats,
                ms_f1,
                &flat_tok,
                &flat_pos,
                &flat_seq,
                &final_rows_p2,
                &mut out_first,
            )?;
        }

        if snaps_enabled {
            let mut toks = self.slot_prefix_tokens.borrow_mut();
            for (&(slot, ids), &(_, _, snap_end)) in prompts.iter().zip(&slot_plan) {
                if snap_end >= INK_BATCH_PREFIX_MIN {
                    toks[slot] = ids[..snap_end].to_vec();
                }
            }
        }
        *self.last_batch_prefix_hits.borrow_mut() = slot_plan.iter().map(|&(_, pos0, _)| pos0).collect();
        Ok((out_first, total_secs))
    }

    /// Lockstep multi-sequence decode step across `active = &[(seq_slot, tok, pos), ...]`:
    /// - `1 <= B <= 8`: uses pre-recorded `cmd_ms_batches[B - 1]` (`gemv_nvfp4_id_m` + `OP_ROUTER_DEDUP`, ~82-105 ms!)
    /// - `9 <= B <= 64`: uses INT8-WMMA `PrefillPlan` ragged multi-seq (~275-386 ms -> up to 165 tok/s aggregate!)
    pub fn step_decode_slots(&self, gpu: &Gpu, active: &[(usize, u32, u32)]) -> Result<(Vec<u32>, f64)> {
        let b = active.len();
        if b == 0 || b > 64 {
            bail!("step_decode_slots expected 1..=64 active slots, got {b}");
        }
        let e = self.cfg.n_embd;
        let mut emb = vec![0.0f32; b * e];
        let mut positions = Vec::with_capacity(b);
        let mut seq_slots = Vec::with_capacity(b);
        for (i, &(slot, tok, pos)) in active.iter().enumerate() {
            if slot >= self.n_seq_slots {
                bail!("slot {slot} >= n_seq_slots {}", self.n_seq_slots);
            }
            self.embed_token_f32(tok, &mut emb[i * e..(i + 1) * e]);
            positions.push(pos);
            seq_slots.push(slot as u32);
        }

        if b <= self.cmd_ms_batches.len() {
            gpu.write_buf(&self.keep[self.i_cur], bytemuck::cast_slice(&emb))?;
            self.write_ms_meta(gpu, &self.keep[self.i_frame], &positions, &seq_slots)?;
            let secs = gpu.submit_recorded(&self.cmd_ms_batches[b - 1])?;
            let mut preds = vec![0u32; b];
            gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut preds))?;
            return Ok((preds, secs));
        }

        let p = self.ensure_prefill_plan(gpu)?;
        let vh = p.v_head.as_ref().context("WMMA verify head unavailable")?;
        gpu.write_buf(&p.bufs[p.i_cur], bytemuck::cast_slice(&emb))?;
        self.write_ms_meta(gpu, &p.bufs[p.i_frame], &positions, &seq_slots)?;

        let conv_floats = (self.conv_state_bytes / 4) as u32;
        let ms_f1 = f32::from_bits((conv_floats / 64) | (self.conv_meta_slot << 16));
        let pushes = p.build_pushes_mode(b, conv_floats, Some(ms_f1));
        let mut items = p.build_items_mode(&pushes, b, true);

        let b_u32 = b as u32;
        let inv_sqrt_e = 1.0 / (e as f32).sqrt();
        let push_mnq = ink_op_push(OP_DEPTH_MIX_NORM_Q, e as u32, vh.n_blocks_end, 0, 99, e as u32, self.cfg.rms_eps, inv_sqrt_e);
        let push_lm = bytemuck::bytes_of(&PcGemm {
            n_rows: self.cfg.vocab_padded as u32,
            n_blocks: vh.lm_blocks,
            n_tok: b_u32,
            pad: 0,
        })
        .to_vec();
        let push_sc = ink_op_push(
            OP_SOFTCAP_ARGMAX,
            self.cfg.vocab_unpadded as u32,
            0,
            self.cfg.vocab_padded as u32,
            0,
            0,
            self.cfg.final_logit_softcap,
            0.0,
        );
        let push_red = ink_op_push(OP_ARGMAX_REDUCE, 64, 0, 0, 0, 0, 0.0, 0.0);
        items.push(Item::Dispatch2(&p.pipes[vh.p_mnq], &push_mnq, 1, b_u32, true));
        items.push(Item::Dispatch2(&p.pipes[vh.p_lm], &push_lm, (self.cfg.vocab_padded as u32).div_ceil(vh.lm_tile_n), b_u32.div_ceil(64), true));
        items.push(Item::Dispatch2(&p.pipes[vh.p_sc], &push_sc, 64, b_u32, true));
        items.push(Item::Dispatch2(&p.pipes[vh.p_red], &push_red, 1, b_u32, true));

        let mid = items.len() / 2;
        let mut secs = gpu.run_items(&items[..mid], 1)?;
        secs += gpu.run_items(&items[mid..], 1)?;

        let mut preds = vec![0u32; b];
        gpu.read_buf(&p.bufs[vh.i_argmax], bytemuck::cast_slice_mut(&mut preds))?;
        Ok((preds, secs))
    }

    /// Profile isolated GPU time per kernel category for one `t_cap`-token prefill chunk.
    pub fn profile_prefill(&self, gpu: &Gpu, tokens: &[u32]) -> Result<()> {
        let p = self.ensure_prefill_plan(gpu)?;
        let t = tokens.len().min(p.t_cap);
        let (_, full_secs) = self.prefill(gpu, &tokens[..t], 0, false)?;
        let pushes = p.build_pushes(t);
        let items = p.build_items(&pushes, t);
        let mut cats: std::collections::BTreeMap<&'static str, Vec<usize>> = Default::default();
        for (idx, op) in p.ops.iter().enumerate() {
            let tag = match op {
                PrefillOp::Gemm { n_blocks, .. } => if *n_blocks >= 32 { "gemm_q8" } else { "gemm_kq" },
                PrefillOp::MoeGemm { push, nvfp4, .. } => {
                    let apply_rw = u32::from_le_bytes(push[16..20].try_into().unwrap());
                    let is_gu = apply_rw == 0 || apply_rw == 3;
                    if *nvfp4 {
                        if is_gu { "moe_nvfp4_gu" } else { "moe_nvfp4_dn" }
                    } else if is_gu {
                        "moe_misc_gu"
                    } else {
                        "moe_misc_dn"
                    }
                }
                PrefillOp::F32Gemv { .. } => "op_gemv_f32",
                PrefillOp::GateQ8 { .. } => "gate_q8_f32",
                PrefillOp::MiscDense { mul8, .. } => if *mul8 { "moe_misc_ext" } else { "gemm_misc_ext" },
                PrefillOp::LoopUp { .. } => "op_loop_up",
                PrefillOp::KvPrep { .. } => "kv_prep",
                PrefillOp::ShortConv { .. } => "op_short_conv",
                PrefillOp::MoeGroup { .. } => "op_moe_group",
                PrefillOp::AttnPrefill { .. } => "ink_attn",
                PrefillOp::FillZero { .. } => "fill_zero",
                PrefillOp::PerTok { push, .. } => {
                    if push.len() == 40 {
                        "ink_attn"
                    } else {
                        match u32::from_le_bytes(push[0..4].try_into().unwrap()) {
                            OP_DEPTH_MIX | OP_DEPTH_MIX_NORM_Q => "op_depth_mix",
                            OP_RMS_NORM_W_QUANT => "op_rmsnorm_q",
                            OP_L2_CLIP => "op_clip",
                            OP_ROUTER_TOP8 => "op_router",
                            OP_SITU_QUANT => "op_situ_q",
                            _ => "op_copy_push",
                        }
                    }
                }
            };
            cats.entry(tag).or_default().push(idx);
        }
        let mut rows: Vec<(f64, usize, &'static str)> = Vec::new();
        for (name, idxs) in &cats {
            let sub: Vec<Item> = idxs.iter().map(|&i| match &items[i] {
                Item::Dispatch2(pipe, push, gx, gy, bar) => Item::Dispatch2(pipe, push, *gx, *gy, *bar),
                Item::Fill(b, o, s, d, bar) => Item::Fill(b, *o, *s, *d, *bar),
                _ => unreachable!(),
            }).collect();
            let rec = gpu.record_items(&sub)?;
            let _ = gpu.submit_recorded(&rec)?;
            let mut sum = 0.0;
            for _ in 0..3 { sum += gpu.submit_recorded(&rec)?; }
            rows.push((sum / 3.0 * 1000.0, idxs.len(), *name));
        }
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum_ms: f64 = rows.iter().map(|r| r.0).sum();
        println!(
            "=== Prefill profile (T={t}, full chunk = {:.1} ms = {:.1} tok/s, sum = {:.1} ms) ===",
            full_secs * 1000.0, t as f64 / full_secs, sum_ms
        );
        for (ms, cnt, name) in rows {
            println!("  {:16}: {:7.2} ms ({:4.1}%) | {:4} dispatches", name, ms, 100.0 * ms / sum_ms, cnt);
        }
        Ok(())
    }

    /// Convenience wrapper for chunked tiled-GEMM prefill without a tap hook.
    pub fn prefill(&self, gpu: &Gpu, tokens: &[u32], pos0: u32, need_logits: bool) -> Result<(Option<u32>, f64)> {
        self.prefill_with_hook::<fn(&Buf, u32, usize) -> Result<()>>(gpu, tokens, pos0, need_logits, None)
    }

    /// Chunked tiled-GEMM prefill directly from precomputed `[n_tokens, n_embd]` embeddings
    /// (used for multimodal input where text tokens are `embed_token_f32` normed while
    /// projected `inkling2v` image embeddings bypass `token_embd_norm`).
    pub fn prefill_embds(&self, gpu: &Gpu, embds: &[f32], pos0: u32, need_logits: bool) -> Result<(Option<u32>, f64)> {
        let e = self.cfg.n_embd;
        let n_tok = embds.len() / e;
        if n_tok == 0 || embds.len() != n_tok * e {
            return Ok((None, 0.0));
        }
        anyhow::ensure!(
            (pos0 as usize)
                .checked_add(n_tok)
                .is_some_and(|end| end <= self.ctx as usize),
            "multimodal prefill length {n_tok} at pos {pos0} exceeds ctx {}",
            self.ctx
        );
        let p = self.ensure_prefill_plan(gpu)?;
        let mut total_secs = 0.0f64;
        let mut offset = 0usize;
        let mut frame = Vec::new();
        while offset < n_tok {
            cancel::check()?;
            let t = (n_tok - offset).min(p.t_cap);
            let cpos = pos0 + offset as u32;
            let slice = &embds[offset * e..(offset + t) * e];
            gpu.write_buf(&p.bufs[p.i_cur], bytemuck::cast_slice(slice))?;
            frame.clear();
            frame.push(cpos);
            for i in 0..t {
                frame.push(self.cfg.tau(cpos as usize + i).to_bits());
            }
            gpu.write_buf(&p.bufs[p.i_frame], bytemuck::cast_slice(&frame))?;
            if t == p.t_cap {
                for cmd in &p.cmd_full {
                    total_secs += gpu.submit_recorded(cmd)?;
                }
            } else {
                let pushes = p.build_pushes(t);
                let items = p.build_items(&pushes, t);
                let n_splits = if t > 1024 { 8 } else if t > 512 { 4 } else { 2 };
                let step_sz = items.len().div_ceil(n_splits);
                for chunk_items in items.chunks(step_sz) {
                    total_secs += gpu.run_items(chunk_items, 1)?;
                }
            }
            if offset + t == n_tok && need_logits {
                let cur_off = ((t - 1) * e * 4) as u64;
                let blk_off = ((t - 1) * 6 * e * 4) as u64;
                total_secs += gpu.run_items(
                    &[
                        Item::Copy(&p.bufs[p.i_cur], cur_off, &self.keep[self.i_cur], 0, (e * 4) as u64),
                        Item::Copy(&p.bufs[p.i_blocks], blk_off, &self.keep[self.i_blocks], 0, (6 * e * 4) as u64),
                    ],
                    1,
                )?;
                total_secs += gpu.submit_recorded(&self.cmd_out_head_m1)?;
            }
            offset += t;
        }
        if need_logits {
            let mut tok_out = [0u32; 1];
            gpu.read_buf(&self.keep[self.i_argmax], bytemuck::cast_slice_mut(&mut tok_out))?;
            Ok((Some(tok_out[0]), total_secs))
        } else {
            Ok((None, total_secs))
        }
    }

    fn build_mm_embds(&self, segs: &[crate::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        let e = self.cfg.n_embd;
        let total: usize = segs
            .iter()
            .map(|s| match s {
                crate::vision::InputSegment::Text(ids) => ids.len(),
                crate::vision::InputSegment::Image(img) => img.n_tokens,
            })
            .sum();
        anyhow::ensure!(
            total <= self.ctx as usize,
            "multimodal prompt length {total} exceeds ctx {}",
            self.ctx
        );
        let mut out = vec![0.0f32; total * e];
        let mut cur = 0usize;
        for seg in segs {
            match seg {
                crate::vision::InputSegment::Text(ids) => {
                    for &tok in *ids {
                        self.embed_token_f32(tok, &mut out[cur * e..(cur + 1) * e]);
                        cur += 1;
                    }
                }
                crate::vision::InputSegment::Image(img) => {
                    if img.embds.len() != img.n_tokens * e {
                        bail!("image embedding dim mismatch: got {} for {}x{e}", img.embds.len(), img.n_tokens);
                    }
                    // Inkling2v projected embeddings bypass `token_embd_norm`!
                    out[cur * e..(cur + img.n_tokens) * e].copy_from_slice(&img.embds);
                    cur += img.n_tokens;
                }
            }
        }
        Ok((out, total))
    }

    /// Multimodal single-pass logits evaluation for Inkling-2-Mini.
    pub fn eval_logits_mm(&self, gpu: &Gpu, segs: &[crate::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)> {
        let (embds, total) = self.build_mm_embds(segs)?;
        if total == 0 {
            bail!("empty multimodal prompt");
        }
        self.reset_state(gpu)?;
        let _ = self.prefill_embds(gpu, &embds, 0, true)?;
        Ok((self.read_softcapped_logits(gpu)?, 0))
    }

    /// Multimodal streaming generation for Inkling-2-Mini (image+text prefill + autoregressive decode).
    pub fn generate_stream_mm(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        segs: &[crate::vision::InputSegment<'_>],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        let (embds, total) = self.build_mm_embds(segs)?;
        if total == 0 {
            return Ok(Vec::new());
        }
        self.reset_state(gpu)?;
        let mut rng = Rng::new(sample.map(|(_, s)| s).unwrap_or(1));
        let mut presence = PresencePenalty::from_sample(sample, self.cfg.vocab_unpadded as usize);
        let (tok_opt, _) = self.prefill_embds(gpu, &embds, 0, true)?;
        let mut next = tok_opt.unwrap();
        if let Some((sc, _)) = sample {
            if !sc.is_greedy_plain() {
                let logits = self.read_softcapped_logits(gpu)?;
                next = sample_penalized(&logits, sc, &mut rng, &presence);
            }
        }
        let mut out = Vec::with_capacity(max_new);
        let mut pos = total as u32;
        for _ in 0..max_new {
            out.push(next);
            presence.record(next);
            if !sink(next) {
                break;
            }
            if out.len() == max_new || pos >= self.ctx {
                break;
            }
            let (tok, _) = self.step(gpu, g, next, pos)?;
            next = if let Some((sc, _)) = sample.filter(|(s, _)| !s.is_greedy_plain()) {
                let logits = self.read_softcapped_logits(gpu)?;
                sample_penalized(&logits, sc, &mut rng, &presence)
            } else {
                tok
            };
            pos += 1;
        }
        Ok(out)
    }

    /// Single-pass evaluation returning `(softcapped_final_logits[..vocab_unpadded], cached_prefix_tokens)`.
    /// Restores the longest cached strict prefix first, so `/v1/decisions` and `/v1/systemone`
    /// report the same `cached_tokens` as the CUDA Inkling port (`prefill_ex` + `last_prefix_hit`).
    pub fn eval_logits(&self, gpu: &Gpu, g: &Gguf, ids: &[u32]) -> Result<(Vec<f32>, usize)> {
        if ids.is_empty() {
            bail!("empty prompt");
        }
        anyhow::ensure!(
            ids.len() <= self.ctx as usize,
            "prompt length {} exceeds ctx {}",
            ids.len(),
            self.ctx
        );
        let hit = self.restore_prefix_or_reset(gpu, None, ids)?;
        let suffix = &ids[hit..];
        let mut last_slot = 0usize;
        // A restored prefix forces the GEMM prefill path even for a tiny suffix: the restored KV
        // rows were written by a GEMM prefill, and GEMV-stepped KV is not bit-identical to it.
        if hit > 0 || suffix.len() >= 16 {
            let _ = self.prefill(gpu, suffix, hit as u32, true)?;
        } else {
            let mut pos = hit;
            if self.batch_m > 1 {
                while pos - hit + self.batch_m <= suffix.len() {
                    let s_off = pos - hit;
                    let _ = self.step_batch(gpu, &suffix[s_off..s_off + self.batch_m], pos as u32)?;
                    self.commit_conv(gpu, self.batch_m)?;
                    last_slot = self.batch_m - 1;
                    pos += self.batch_m;
                }
            }
            while pos - hit < suffix.len() {
                let _ = self.step(gpu, g, suffix[pos - hit], pos as u32)?;
                last_slot = 0;
                pos += 1;
            }
        }
        Ok((self.read_softcapped_logits_slot(gpu, last_slot)?, hit))
    }

    /// Evaluate all `suffixes` sharing `prefix` in packed read-only segmented GPU prefill sub-batches.
    /// Leaves prefix `conv_state` and SWA/full KV prefix slots `[0..prefix.len())` intact across sub-batches.
    pub fn eval_logits_batch(&self, gpu: &Gpu, g: &Gguf, prefix: &[u32], suffixes: &[&[u32]]) -> Result<(Vec<Vec<f32>>, usize)> {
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
        let swa_free = (self.swa_ring as usize).saturating_sub(self.cfg.n_swa as usize);
        if prefix.is_empty() || self.n_seq_slots != 1 || swa_free == 0 {
            let mut out = Vec::with_capacity(suffixes.len());
            let mut total_hit = 0usize;
            for suf in suffixes {
                let mut ids = Vec::with_capacity(prefix.len() + suf.len());
                ids.extend_from_slice(prefix);
                ids.extend_from_slice(suf);
                let (logits, h) = self.eval_logits(gpu, g, &ids)?;
                total_hit += h;
                out.push(logits);
            }
            return Ok((out, total_hit));
        }

        let p = self.ensure_prefill_plan(gpu)?;
        let e = self.cfg.n_embd;
        // Keep `1 + sub_n <= 2048` (below `i_frame[2048..4096]` `local_t` region) and SWA suffix span disjoint from prefix window.
        let eff_cap = p.t_cap.min(2047).min(swa_free).min((self.ctx as usize).saturating_sub(pos0));
        let mut results: Vec<Option<Vec<f32>>> = vec![None; suffixes.len()];
        let mut cur_sub: Vec<usize> = Vec::new();
        let mut cur_toks = 0usize;
        let mut batches: Vec<Vec<usize>> = Vec::new();
        let mut seq_indices: Vec<usize> = Vec::new();
        for (i, suf) in suffixes.iter().enumerate() {
            if eff_cap == 0 || suf.len() > eff_cap {
                seq_indices.push(i);
                continue;
            }
            if !cur_sub.is_empty() && (cur_toks + suf.len() > eff_cap || cur_sub.len() >= 256) {
                batches.push(std::mem::take(&mut cur_sub));
                cur_toks = 0;
            }
            cur_toks += suf.len();
            cur_sub.push(i);
        }
        if !cur_sub.is_empty() {
            batches.push(cur_sub);
        }

        let multi_batches: Vec<Vec<usize>> = batches
            .into_iter()
            .filter_map(|b| {
                if b.len() == 1 {
                    seq_indices.push(b[0]);
                    None
                } else {
                    Some(b)
                }
            })
            .collect();

        let mut total_cached = 0usize;
        if !multi_batches.is_empty() {
            let hit = self.restore_prefix_or_reset_ex(gpu, None, prefix, true)?;
            if hit < pos0 {
                self.prefill(gpu, &prefix[hit..], hit as u32, false)?;
                let cache_max_bytes = if prefix_cache_enabled() {
                    self.prefix_cache.borrow().max_bytes
                } else {
                    0
                };
                if cache_max_bytes > 0 && self.estimate_prefix_bytes(pos0, false) <= cache_max_bytes {
                    if let Ok(snap) = self.snapshot_prefix(gpu, None, prefix) {
                        self.prefix_cache.borrow_mut().insert(snap);
                    }
                }
            }

            let conv_floats = self.conv_state_bytes / 4;
            let meta_u32_off = (self.conv_meta_slot as usize * conv_floats) as u32;
            let meta_byte_off = (meta_u32_off as usize * 4) as u64;
            let mut emb = Vec::new();

            for batch in multi_batches {
                let sub_n: usize = batch.iter().map(|&qi| suffixes[qi].len()).sum();
                emb.resize(sub_n * e, 0.0);
                let mut frame = vec![0u32; 4097 + batch.len() * 2];
                frame[0] = pos0 as u32;
                let n_segs = batch.len() as u32;
                frame[4096] = n_segs;

                let mut cur_off = 0usize;
                let mut max_seg_len = 0u32;
                let mut seg_last_tok = Vec::with_capacity(batch.len());
                for (si, &qi) in batch.iter().enumerate() {
                    let suf = suffixes[qi];
                    for (ti, &tok) in suf.iter().enumerate() {
                        let g_tok = cur_off + ti;
                        self.embed_token_f32(tok, &mut emb[g_tok * e..(g_tok + 1) * e]);
                        frame[1 + g_tok] = self.cfg.tau(pos0 + ti).to_bits();
                        frame[2048 + g_tok] = ti as u32;
                    }
                    frame[4097 + si * 2] = cur_off as u32;
                    frame[4097 + si * 2 + 1] = suf.len() as u32;
                    max_seg_len = max_seg_len.max(suf.len() as u32);
                    seg_last_tok.push((qi, cur_off + suf.len() - 1));
                    cur_off += suf.len();
                }

                gpu.write_buf(&p.bufs[p.i_cur], bytemuck::cast_slice(&emb))?;
                gpu.write_buf(&p.bufs[p.i_frame], bytemuck::cast_slice(&frame))?;
                gpu.write_buf_at(&self.keep[self.i_conv_state], meta_byte_off, bytemuck::cast_slice(&frame[2048..2048 + sub_n]))?;

                let pushes = p.build_pushes_segmented(sub_n, n_segs, meta_u32_off);
                let items = p.build_items_segmented(&pushes, sub_n, n_segs, max_seg_len);
                let n_splits = if sub_n > 1024 { 8 } else if sub_n > 512 { 4 } else { 2 };
                let step_sz = items.len().div_ceil(n_splits);
                for chunk_items in items.chunks(step_sz) {
                    let _ = gpu.run_items(chunk_items, 1)?;
                }

                for (qi, last_tok) in seg_last_tok {
                    let cur_off = (last_tok * e * 4) as u64;
                    let blk_off = (last_tok * 6 * e * 4) as u64;
                    let _ = gpu.run_items(
                        &[
                            Item::Copy(&p.bufs[p.i_cur], cur_off, &self.keep[self.i_cur], 0, (e * 4) as u64),
                            Item::Copy(&p.bufs[p.i_blocks], blk_off, &self.keep[self.i_blocks], 0, (6 * e * 4) as u64),
                        ],
                        1,
                    )?;
                    let _ = gpu.submit_recorded(&self.cmd_out_head_m1)?;
                    results[qi] = Some(self.read_softcapped_logits_slot(gpu, 0)?);
                    total_cached += pos0;
                }
            }
        }

        for qi in seq_indices {
            let suf = suffixes[qi];
            let mut ids = Vec::with_capacity(prefix.len() + suf.len());
            ids.extend_from_slice(prefix);
            ids.extend_from_slice(suf);
            let (logits, h) = self.eval_logits(gpu, g, &ids)?;
            total_cached += h;
            results[qi] = Some(logits);
        }

        Ok((results.into_iter().map(|r| r.unwrap()).collect(), total_cached))
    }

    /// Streaming generation (chunked GEMM prefill + decode) matching `GpuDecode`'s sink interface for `crates/serve`.
    pub fn generate_stream(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Ok(Vec::new());
        }
        anyhow::ensure!(
            prompt.len() <= self.ctx as usize,
            "prompt length {} exceeds ctx {}",
            prompt.len(),
            self.ctx
        );
        let prefix = self.restore_prefix_or_reset(gpu, None, prompt)?;
        let suffix = &prompt[prefix..];
        let mut rng = Rng::new(sample.map(|(_, s)| s).unwrap_or(1));
        let mut next = 0u32;
        let mut last_slot = 0usize;
        // A restored prefix forces the GEMM prefill path even for tiny suffixes:
        // GEMV-stepped KV is not bit-identical to a cold prefill's GEMM-written KV.
        // Snapshots land on exact anchor boundaries (`base_end` / `pre_gen_end` from
        // PromptHints, trimmed chunk ends) plus the last interior chunk-grid boundary for long
        // prompts; never on prompt.len(), whose tail is non-echoed generation scaffolding.
        let p_len = prompt.len();
        let (base_target, gen_target) = self.anchor_targets(p_len, prefix);
        let mut splits: Vec<usize> = [base_target, gen_target].into_iter().flatten().collect();
        splits.sort_unstable();
        splits.dedup();
        let mut snaps: Vec<InklingPrefixEntry> = Vec::new();
        // At most one interior chunk-grid snapshot (the last boundary < p_len), overwritten in
        // place: extra grid entries would evict the structural base_end / pre_gen_end anchors
        // under the 6-entry LRU.
        let mut grid_snap: Option<InklingPrefixEntry> = None;
        // Upstream's budget gate: a snapshot larger than the whole cache can never be admitted.
        let cache_max_bytes = if prefix_cache_enabled() {
            self.prefix_cache.borrow().max_bytes
        } else {
            0
        };
        if suffix.len() >= 16 || prefix > 0 {
            let (tok, _) = self.prefill_with_hook_splits(
                gpu,
                suffix,
                prefix as u32,
                true,
                &splits,
                Some(|_taps: &Buf, cpos: u32, t: usize| -> Result<()> {
                    let boundary = cpos as usize + t;
                    let fits = cache_max_bytes > 0
                        && self.estimate_prefix_bytes(boundary, false) <= cache_max_bytes;
                    if Some(boundary) == base_target && fits {
                        snaps.push(self.snapshot_prefix_with_kind(
                            gpu,
                            None,
                            &prompt[..boundary],
                            prefix_cache::AnchorKind::PinnedBase,
                        )?);
                    } else if Some(boundary) == gen_target && fits {
                        snaps.push(self.snapshot_prefix(gpu, None, &prompt[..boundary])?);
                    } else if boundary < p_len && fits {
                        grid_snap = Some(self.snapshot_prefix_with_kind(
                            gpu,
                            None,
                            &prompt[..boundary],
                            prefix_cache::AnchorKind::Periodic,
                        )?);
                    }
                    Ok(())
                }),
            )?;
            next = tok.unwrap();
        } else {
            let mut pos = prefix;
            if self.batch_m > 1 {
                while pos + self.batch_m <= prompt.len() {
                    let (preds, _) = self.step_batch(gpu, &prompt[pos..pos + self.batch_m], pos as u32)?;
                    self.commit_conv(gpu, self.batch_m)?;
                    next = preds[self.batch_m - 1];
                    last_slot = self.batch_m - 1;
                    pos += self.batch_m;
                }
            }
            while pos < prompt.len() {
                let (tok, _) = self.step(gpu, g, prompt[pos], pos as u32)?;
                next = tok;
                last_slot = 0;
                pos += 1;
            }
        }
        // Insert the anchor snapshots (skipped on the GEMV step path, whose GEMV-written KV
        // is not bit-identical to a cold prefill's GEMM-written KV). Grid entry first so the
        // structural targets carry the newer tick.
        if let Some(snap) = grid_snap {
            self.prefix_cache.borrow_mut().insert(snap);
        }
        for snap in snaps {
            self.prefix_cache.borrow_mut().insert(snap);
        }
        let mut presence = PresencePenalty::from_sample(sample, self.cfg.vocab_unpadded as usize);
        if let Some((sc, _)) = sample {
            if !sc.is_greedy_plain() {
                let logits = self.read_softcapped_logits_slot(gpu, last_slot)?;
                next = sample_penalized(&logits, sc, &mut rng, &presence);
            }
        }
        let mut out = Vec::with_capacity(max_new);
        let mut pos = prompt.len() as u32;
        for _ in 0..max_new {
            out.push(next);
            presence.record(next);
            if !sink(next) {
                break;
            }
            if out.len() == max_new || pos + 1 >= self.ctx {
                break;
            }
            let (tok, _) = self.step(gpu, g, next, pos)?;
            next = if let Some((sc, _)) = sample {
                if !sc.is_greedy_plain() {
                    let logits = self.read_softcapped_logits(gpu)?;
                    sample_penalized(&logits, sc, &mut rng, &presence)
                } else {
                    tok
                }
            } else {
                tok
            };
            pos += 1;
        }
        let _ = (&self.i_k_swa, &self.i_v_swa, &self.i_k_full, &self.i_v_full, &self.p_softcap);
        Ok(out)
    }

    /// Lossless speculative streaming generation with DSpark + chunked GEMM prefill.
    /// With `sample = None` or `temp <= 0`: bit-identical output to greedy `generate_stream`.
    /// With `temp > 0`: exact Leviathan/Chen rejection sampling (`accept_or_resample_f32`) over the
    /// softcapped verify logits — the marginal distribution is algebraically identical to
    /// `generate_stream` with the same `SampleCfg`. `max_new`, `max_ctx`, and mid-block
    /// EOS/disconnect boundaries are honored the same way.
    pub fn generate_stream_spec(
        &self,
        gpu: &Gpu,
        g: &Gguf,
        draft: &mut DsparkGpu,
        prompt: &[u32],
        max_new: usize,
        sample: Option<(&SampleCfg, u64)>,
        sink: &mut dyn FnMut(u32) -> bool,
    ) -> Result<(Vec<u32>, SpecStats)> {
        let mut stats = SpecStats::default();
        anyhow::ensure!(
            prompt.len() <= self.ctx as usize,
            "prompt length {} exceeds ctx {}",
            prompt.len(),
            self.ctx
        );
        if prompt.is_empty() || max_new == 0 {
            return Ok((Vec::new(), stats));
        }
        if sample.is_some_and(|(sc, _)| sc.has_presence_penalty()) {
            let out = self.generate_stream(gpu, g, prompt, max_new, sample, sink)?;
            return Ok((out, stats));
        }
        let sample_cfg = sample.map(|(sc, _)| sc).filter(|sc| sc.temp > 0.0);
        let mut rng = sample.map(|(_, seed)| Rng::new(seed));
        let n_draft = draft.n_draft;
        let verify_m = n_draft + 1;

        // 1. Restore the longest cached prefix (target + draft), then prefill the suffix
        //    + inject target taps into DSpark KV/f_rnn. A restored prefix forces the GEMM
        //    prefill path even for tiny suffixes (GEMV-stepped KV is not bit-identical).
        let prefix = self.restore_prefix_or_reset(gpu, Some(&mut *draft), prompt)?;
        let suffix = &prompt[prefix..];
        let mut pos = prefix;
        let mut anchor = 0u32;
        let mut last_slot = 0usize;
        // Snapshot targets match generate_stream (see there).
        let p_len = prompt.len();
        let (base_target, gen_target) = self.anchor_targets(p_len, prefix);
        let mut splits: Vec<usize> = [base_target, gen_target].into_iter().flatten().collect();
        splits.sort_unstable();
        splits.dedup();
        let mut snaps: Vec<InklingPrefixEntry> = Vec::new();
        // At most one interior chunk-grid snapshot (see generate_stream).
        let mut grid_snap: Option<InklingPrefixEntry> = None;
        // Upstream's budget gate: a snapshot larger than the whole cache can never be admitted.
        let cache_max_bytes = if prefix_cache_enabled() {
            self.prefix_cache.borrow().max_bytes
        } else {
            0
        };
        if suffix.len() >= 16 || prefix > 0 {
            let mut inj_secs = 0.0f64;
            let (tok, pre_secs) = self.prefill_with_hook_splits(
                gpu,
                suffix,
                prefix as u32,
                true,
                &splits,
                Some(|taps_buf: &Buf, cpos: u32, n_tok: usize| -> Result<()> {
                    inj_secs += draft.inject_from_taps(gpu, taps_buf, cpos, n_tok)?;
                    let boundary = cpos as usize + n_tok;
                    let fits = cache_max_bytes > 0
                        && self.estimate_prefix_bytes(boundary, true) <= cache_max_bytes;
                    if Some(boundary) == base_target && fits {
                        snaps.push(self.snapshot_prefix_with_kind(
                            gpu,
                            Some(&*draft),
                            &prompt[..boundary],
                            prefix_cache::AnchorKind::PinnedBase,
                        )?);
                    } else if Some(boundary) == gen_target && fits {
                        snaps.push(self.snapshot_prefix(gpu, Some(&*draft), &prompt[..boundary])?);
                    } else if boundary < p_len && fits {
                        grid_snap = Some(self.snapshot_prefix_with_kind(
                            gpu,
                            Some(&*draft),
                            &prompt[..boundary],
                            prefix_cache::AnchorKind::Periodic,
                        )?);
                    }
                    Ok(())
                }),
            )?;
            stats.prefill_secs += pre_secs;
            stats.inject_secs += inj_secs;
            anchor = tok.unwrap();
            pos = prompt.len();
        } else {
            if self.batch_m > 1 {
                while pos + self.batch_m <= prompt.len() {
                    let (preds, s) = self.step_batch(gpu, &prompt[pos..pos + self.batch_m], pos as u32)?;
                    self.commit_conv(gpu, self.batch_m)?;
                    stats.prefill_secs += s;
                    stats.inject_secs += draft.inject(gpu, pos as u32, self.batch_m)?;
                    anchor = preds[self.batch_m - 1];
                    last_slot = self.batch_m - 1;
                    pos += self.batch_m;
                }
            }
            while pos < prompt.len() {
                let (tok, s) = self.step(gpu, g, prompt[pos], pos as u32)?;
                stats.prefill_secs += s;
                stats.inject_secs += draft.inject(gpu, pos as u32, 1)?;
                anchor = tok;
                last_slot = 0;
                pos += 1;
            }
        }
        // Insert the anchor snapshots (skipped on the GEMV step path); grid entry first so the
        // structural targets carry the newer tick.
        if let Some(snap) = grid_snap {
            self.prefix_cache.borrow_mut().insert(snap);
        }
        for snap in snaps {
            self.prefix_cache.borrow_mut().insert(snap);
        }
        // Sampled path: re-draw the anchor from the target distribution (the prefill only
        // produced the greedy argmax). The verify loop then starts from the sampled anchor.
        if let Some(sc) = sample_cfg {
            let logits = self.read_softcapped_logits_slot(gpu, last_slot)?;
            anchor = sample_logits(&logits, sc, rng.as_mut().unwrap());
        }

        // 2. Emit anchor token (first generated token from prompt's last position)
        let mut out = Vec::with_capacity(max_new);
        out.push(anchor);
        if !sink(anchor) || out.len() == max_new || pos + 1 >= self.ctx as usize {
            return Ok((out, stats));
        }

        // 2b. Rolling 4-gram suffix index over [prompt..., out...] for zero-cost 32..63-token WMMA lookup bursts!
        let pld_enabled = self.cmd_commit_conv.len() >= 64
            && sample_cfg.is_none()
            && std::env::var("LUNATIC_PLD")
                .ok()
                .map(|v| v != "0" && v.to_lowercase() != "false")
                .unwrap_or(true);
        let mut seq: Vec<u32> = Vec::new();
        let mut idx4: HashMap<[u32; 4], Vec<usize>> = HashMap::new();
        let mut pld_indexed = 0usize;
        let mut pld_cooldown = 0usize;
        let mut pld_streak = false;
        if pld_enabled {
            seq.reserve(prompt.len() + max_new + 1);
            seq.extend_from_slice(prompt);
            seq.push(anchor);
        }

        // 3. Speculative loop (falls back cleanly to M=1 when remaining tokens <= 1, near ctx end, or anchor >= draft vocab)
        // Adaptive probability-gated drafting: default enabled when n_draft >= 2 (override with LUNATIC_ADAPTIVE_DRAFT=0).
        let adaptive = std::env::var("LUNATIC_ADAPTIVE_DRAFT")
            .ok()
            .map(|v| v != "0" && v.to_lowercase() != "false")
            .unwrap_or(true);
        let log_cal = std::env::var_os("LUNATIC_LOG_DSPARK_CAL").is_some();
        // Default thresholds: keep[i] = min cumulative prob to include slot i in verify;
        // cont[i] = min cumulative prob to run Markov slot i+1.
        let (p_keep, p_cont): (Vec<f32>, Vec<f32>) = if let Ok(spec) = std::env::var("LUNATIC_ADAPTIVE_THRESH") {
            // Format: "keep0,keep1,keep2|cont0,cont1"
            let mut parts = spec.split('|');
            let ks: Vec<f32> = parts.next().unwrap_or("").split(',').filter_map(|s| s.parse().ok()).collect();
            let cs: Vec<f32> = parts.next().unwrap_or("").split(',').filter_map(|s| s.parse().ok()).collect();
            (ks, cs)
        } else {
            (vec![0.40, 0.38, 0.35, 0.32, 0.30, 0.28, 0.28], vec![0.65, 0.62, 0.58, 0.55, 0.52, 0.50])
        };

        let mut batch = Vec::with_capacity(64);
        while out.len() < max_new && pos + 1 < self.ctx as usize {
            let rem_toks = max_new - out.len();
            let rem_ctx = self.ctx as usize - pos;

            // Update incremental 4-gram index up to seq.len() - 1 (excluding the live query suffix)
            if pld_enabled && seq.len() >= 5 {
                let end_excl = seq.len() - 1;
                while pld_indexed + 3 < end_excl {
                    let epos = pld_indexed + 3;
                    let key = [seq[epos - 3], seq[epos - 2], seq[epos - 1], seq[epos]];
                    let bucket = idx4.entry(key).or_default();
                    if bucket.len() >= 8 {
                        bucket.remove(0);
                    }
                    bucket.push(epos);
                    pld_indexed += 1;
                }
            }

            // Try zero-cost Suffix/Prompt Lookup + INT8-WMMA M=64 verify ONLY when a high-certainty >=8-token suffix matches!
            let mut pld_cands: Option<(usize, usize)> = None;
            if pld_enabled && seq.len() >= 32 && rem_toks >= 14 && rem_ctx > 16 {
                let n = seq.len();
                let key = [seq[n - 4], seq[n - 3], seq[n - 2], seq[n - 1]];
                if let Some(hits) = idx4.get(&key) {
                    let min_l = if pld_cooldown > 0 { 14usize } else if pld_streak { 6usize } else { 10usize };
                    let mut best = (0usize, 0usize); // (match_len, end_pos)
                    for &epos in hits.iter().rev() {
                        if epos + 12 >= n - 1 {
                            continue;
                        }
                        let mut l = 4usize;
                        let max_l = (epos + 1).min(n).min(64);
                        while l < max_l && seq[epos - l] == seq[n - 1 - l] {
                            l += 1;
                        }
                        if l >= best.0 {
                            best = (l, epos);
                        }
                    }
                    if best.0 >= min_l {
                        let avail = (n - 1) - (best.1 + 1);
                        let k_pld = 63usize.min(avail).min(rem_toks).min(rem_ctx - 1);
                        if k_pld >= 12 {
                            pld_cands = Some((best.1 + 1, k_pld));
                        }
                    }
                }
            }

            if let Some((src_start, k_pld)) = pld_cands {
                batch.clear();
                batch.push(anchor);
                batch.extend_from_slice(&seq[src_start..src_start + k_pld]);
                let (preds, vs) = self.step_verify_wmma(gpu, &batch, pos as u32)?;
                stats.verify_secs += vs;
                stats.drafted += k_pld;
                stats.rounds += 1;

                let mut n_acc = 0usize;
                for i in 0..k_pld {
                    if preds[i] == batch[1 + i] {
                        n_acc += 1;
                    } else {
                        break;
                    }
                }
                stats.accepted += n_acc;
                pld_streak = n_acc >= 18;
                if n_acc < 12 {
                    pld_cooldown = 24;
                } else {
                    pld_cooldown = 0;
                }
                let n_commit = n_acc + 1;
                self.commit_conv(gpu, n_commit)?;
                let p_plan = self.prefill_plan.get().unwrap();
                stats.inject_secs += draft.inject_from_taps(gpu, &p_plan.bufs[p_plan.i_taps], pos as u32, n_commit)?;

                let mut stopped = false;
                for &d in &batch[1..1 + n_acc] {
                    if out.len() >= max_new {
                        stopped = true;
                        break;
                    }
                    out.push(d);
                    seq.push(d);
                    if !sink(d) {
                        stopped = true;
                        break;
                    }
                }
                if stopped || out.len() >= max_new {
                    break;
                }
                let bonus = preds[n_acc];
                out.push(bonus);
                seq.push(bonus);
                if !sink(bonus) {
                    break;
                }
                anchor = bonus;
                pos += n_commit;
                continue;
            }
            pld_cooldown = pld_cooldown.saturating_sub(1);

            if self.batch_m < verify_m
                || rem_toks <= 1
                || rem_ctx <= verify_m
                || (anchor as usize) >= draft.cfg.vocab_unpadded
            {
                let (tok, s) = self.step(gpu, g, anchor, pos as u32)?;
                stats.verify_secs += s;
                stats.inject_secs += draft.inject(gpu, pos as u32, 1)?;
                let tok = if let Some(sc) = sample_cfg {
                    let logits = self.read_softcapped_logits(gpu)?;
                    sample_logits(&logits, sc, rng.as_mut().unwrap())
                } else {
                    tok
                };
                out.push(tok);
                if pld_enabled {
                    seq.push(tok);
                }
                if !sink(tok) {
                    break;
                }
                anchor = tok;
                pos += 1;
                continue;
            }

            let (drafts, probs, ds) = if adaptive {
                draft.draft_adaptive(gpu, self, anchor, pos, &p_keep, &p_cont)?
            } else {
                draft.draft_with_probs(gpu, self, anchor, pos)?
            };
            let k = drafts.len();
            stats.draft_secs += ds;
            stats.drafted += k;
            stats.rounds += 1;

            if k == 0 {
                let (tok, s) = self.step(gpu, g, anchor, pos as u32)?;
                stats.verify_secs += s;
                stats.inject_secs += draft.inject(gpu, pos as u32, 1)?;
                let tok = if let Some(sc) = sample_cfg {
                    let logits = self.read_softcapped_logits(gpu)?;
                    sample_logits(&logits, sc, rng.as_mut().unwrap())
                } else {
                    tok
                };
                out.push(tok);
                if pld_enabled {
                    seq.push(tok);
                }
                if !sink(tok) {
                    break;
                }
                anchor = tok;
                pos += 1;
                continue;
            }

            batch.clear();
            batch.push(anchor);
            batch.extend_from_slice(&drafts);
            let (preds, vs) = self.step_batch_m(gpu, &batch, pos as u32)?;
            stats.verify_secs += vs;

            let mut n_acc = 0usize;
            let bonus_tok: u32;
            if let Some(sc) = sample_cfg {
                // Sampled path: exact Leviathan/Chen rejection sampling (`accept_or_resample_f32`)
                // over the softcapped verify logits. The marginal distribution is algebraically
                // identical to plain sampling with the same `SampleCfg`.
                let r = rng.as_mut().unwrap();
                let mut bonus: Option<u32> = None;
                for j in 0..k {
                    let row = self.read_softcapped_logits_slot(gpu, j)?;
                    let (ok, tok) = accept_or_resample_f32(&row, drafts[j], sc, r);
                    if ok {
                        n_acc += 1;
                    } else {
                        bonus = Some(tok);
                        break;
                    }
                }
                bonus_tok = match bonus {
                    Some(t) => t,
                    None => sample_logits(&self.read_softcapped_logits_slot(gpu, k)?, sc, r),
                };
            } else {
                // Greedy path: exact argmax comparison (bit-identical to the pre-sampled behavior).
                for i in 0..k {
                    if preds[i] == drafts[i] {
                        n_acc += 1;
                    } else {
                        break;
                    }
                }
                bonus_tok = preds[n_acc];
            }
            if log_cal {
                let mut cum = 1.0f32;
                for i in 0..k {
                    cum *= probs.get(i).copied().unwrap_or(0.0);
                    let hit = usize::from(i < n_acc);
                    eprintln!("CAL slot={i} p={:.4} cum={:.4} hit={hit}", probs.get(i).copied().unwrap_or(0.0), cum);
                }
            }
            stats.accepted += n_acc;
            let n_commit = n_acc + 1;
            self.commit_conv(gpu, n_commit)?;
            stats.inject_secs += draft.inject(gpu, pos as u32, n_commit)?;

            let mut stopped = false;
            for &d in &drafts[..n_acc] {
                if out.len() >= max_new {
                    stopped = true;
                    break;
                }
                out.push(d);
                if pld_enabled {
                    seq.push(d);
                }
                if !sink(d) {
                    stopped = true;
                    break;
                }
            }
            if stopped || out.len() >= max_new {
                break;
            }
            let bonus = bonus_tok;
            out.push(bonus);
            if pld_enabled {
                seq.push(bonus);
            }
            if !sink(bonus) {
                break;
            }
            anchor = bonus;
            pos += n_commit;
        }
        Ok((out, stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires Inkling-2-Mini GGUF, sidecar and GPU"]
    fn inkling_logit_slots_match_padded_read() -> Result<()> {
        let path = std::path::Path::new("../../models/Inkling-2-Mini-UD-IQ4_XS.gguf");
        let g = Gguf::open(path)?;
        let sc = Sidecar::open(&path.with_extension("qsc"))?;
        let cfg = InklingConfig::from_gguf(&g)?;
        let gpu = Gpu::new()?;
        let graph = InklingGpu::new_with_batch(&g, &cfg, &sc, &gpu, 512, 4)?;
        graph.reset_state(&gpu)?;
        for (pos, ids) in [(0, &[100, 101, 102, 103][..]), (4, &[104, 105][..])] {
            graph.step_batch_m(&gpu, ids, pos)?;
            let mut all = vec![0.0f32; ids.len() * cfg.vocab_padded];
            gpu.read_buf(&graph.keep[graph.i_logits], bytemuck::cast_slice_mut(&mut all))?;
            for slot in [0, ids.len() - 1] {
                let got = graph.read_softcapped_logits_slot(&gpu, slot)?;
                assert_eq!(got.len(), cfg.vocab_unpadded);
                let cap = cfg.final_logit_softcap;
                for (i, x) in got.iter().enumerate() {
                    let raw = all[slot * cfg.vocab_padded + i];
                    let expected = if cap > 0.0 { cap * (raw / cap).tanh() } else { raw };
                    assert_eq!(x.to_bits(), expected.to_bits(), "slot {slot}, score {i}");
                }
            }
            graph.commit_conv(&gpu, ids.len())?;
        }
        assert!(graph.read_softcapped_logits_slot(&gpu, 4).is_err());
        assert!(graph.read_softcapped_logits_slot(&gpu, usize::MAX).is_err());
        Ok(())
    }

    fn dummy_entry(tokens: &[u32], approx_bytes: usize) -> InklingPrefixEntry {
        InklingPrefixEntry {
            tokens: tokens.to_vec(),
            conv: Vec::new(),
            swa_k: Vec::new(),
            swa_v: Vec::new(),
            full_k: Vec::new(),
            full_v: Vec::new(),
            draft: None,
            kind: prefix_cache::AnchorKind::PromptEnd,
            approx_bytes,
            last_used_tick: 0,
        }
    }

    #[test]
    fn prefix_cache_budget_clamping_and_env_override() {
        let gib: u64 = 1024 * 1024 * 1024;
        // 8 GiB max_mem_alloc -> scaled 682 MiB -> clamped to 1.5 GiB floor
        assert_eq!(compute_prefix_cache_max_bytes(8 * gib, None), PREFIX_CACHE_MIN_BYTES);
        // 80 GiB max_mem_alloc -> ~6.67 GiB within [1.5 GiB, 8 GiB]
        let scaled_80g = compute_prefix_cache_max_bytes(80 * gib, None);
        assert_eq!(scaled_80g, (80 * gib / 12) as usize);
        // 256 GiB max_mem_alloc -> clamped to 8 GiB cap
        assert_eq!(compute_prefix_cache_max_bytes(256 * gib, None), PREFIX_CACHE_MAX_CAP_BYTES);
        // Env override takes precedence (including 0 to disable)
        assert_eq!(compute_prefix_cache_max_bytes(80 * gib, Some("4096")), 4096 * 1024 * 1024);
        assert_eq!(compute_prefix_cache_max_bytes(80 * gib, Some("0")), 0);
        // Invalid env falls back to automatic clamping
        assert_eq!(compute_prefix_cache_max_bytes(80 * gib, Some("invalid")), scaled_80g);
    }

    #[test]
    fn prefix_cache_insert_eviction_and_bounds() {
        let mut cache = InklingPrefixCache::new(1000);
        cache.insert(dummy_entry(&[1, 2], 1200));
        assert!(cache.entries.is_empty());

        cache.insert(dummy_entry(&[1, 2], 600));
        cache.insert(dummy_entry(&[3, 4], 400));
        assert_eq!(cache.total_bytes, 1000);
        // Touch [1, 2] so [3, 4] becomes LRU
        assert_eq!(cache.find_best(&[1, 2, 9]), Some(0));
        cache.insert(dummy_entry(&[5, 6], 400));
        assert_eq!(cache.total_bytes, 1000);
        assert_eq!(cache.entries.len(), 2);
        assert!(cache.find_best(&[3, 4, 9]).is_none());
        assert!(cache.find_best(&[1, 2, 9]).is_some());
        assert!(cache.find_best(&[5, 6, 9]).is_some());

        // Zero budget rejects all inserts safely
        let mut zero_cache = InklingPrefixCache::new(0);
        zero_cache.insert(dummy_entry(&[1], 16));
        assert!(zero_cache.entries.is_empty());
    }

    fn dummy_entry_with_kind(
        tokens: &[u32],
        approx_bytes: usize,
        kind: prefix_cache::AnchorKind,
    ) -> InklingPrefixEntry {
        let mut e = dummy_entry(tokens, approx_bytes);
        e.kind = kind;
        e
    }

    #[test]
    fn pinned_base_is_not_evicted_by_lower_kind_entries() {
        let mut cache = InklingPrefixCache::new(1000);
        cache.insert(dummy_entry_with_kind(&[1, 2], 600, prefix_cache::AnchorKind::PinnedBase));
        cache.insert(dummy_entry_with_kind(&[3, 4], 400, prefix_cache::AnchorKind::PinnedBase));
        assert_eq!(cache.total_bytes, 1000);

        // Cache is full of PinnedBase: lower-kind inserts must be dropped rather than evicting PinnedBase.
        cache.insert(dummy_entry_with_kind(&[5, 6], 400, prefix_cache::AnchorKind::PromptEnd));
        cache.insert(dummy_entry_with_kind(&[7, 8], 200, prefix_cache::AnchorKind::Periodic));
        assert_eq!(cache.entries.len(), 2);
        assert_eq!(cache.total_bytes, 1000);
        assert!(cache.find_best(&[1, 2, 9]).is_some());
        assert!(cache.find_best(&[3, 4, 9]).is_some());
        assert!(cache.find_best(&[5, 6, 9]).is_none());
        assert!(cache.find_best(&[7, 8, 9]).is_none());

        // Even when a Periodic entry exists alongside PinnedBase, an oversized PromptEnd that
        // cannot fit without evicting PinnedBase must leave PinnedBase intact.
        let mut mixed = InklingPrefixCache::new(1000);
        mixed.insert(dummy_entry_with_kind(&[1, 2], 800, prefix_cache::AnchorKind::PinnedBase));
        mixed.insert(dummy_entry_with_kind(&[3, 4], 200, prefix_cache::AnchorKind::Periodic));
        mixed.insert(dummy_entry_with_kind(&[5, 6], 500, prefix_cache::AnchorKind::PromptEnd));
        assert!(mixed.find_best(&[1, 2, 9]).is_some());
        assert!(mixed.find_best(&[5, 6, 9]).is_none());
    }
}
