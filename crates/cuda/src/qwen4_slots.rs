//! Batched (`--slots N`) decode arena for the Qwen4 GGUF CUDA engine.
//!
//! One `[slots]`-strided arena per per-sequence structure (KV, GDN state, GDN conv, indexer
//! raw ring + pool, PLE conv history). The GGUF decode kernels address row `m`'s state through
//! `row_slot[m]` times a fixed stride into one contiguous buffer (`cu/qwen4_ops.cu`:
//! `q4_gdn_prep_m1`, `q4_gdn_state_norm_gate_m1`, `q4_qsa_prep`, `q4_qsa_decode_gqa*_v3`), so
//! a batched row's slot id is simply its request slot. Design:
//! `docs/superpowers/specs/2026-12-28-qwen4-gguf-cuda-multislot-design.md`.

use anyhow::{bail, ensure, Result};
use crate::runtime::{Context, DeviceBuffer, Stream};

/// Raw indexer ring length (tokens) per QSA layer; `d_idx_raw` is `[n_qsa * IDX_RAW_RING * idx_hd/2]` u32.
pub const IDX_RAW_RING: usize = 4096;

pub const MAX_BATCH_SLOTS: usize = 64;

/// Host-side per-slot bookkeeping (device state lives in [`BatchArena`]).
#[derive(Default)]
pub struct SlotState {
    /// Tokens decoded so far in this slot (next position).
    pub pos: usize,
    pub tok_hist: Vec<u32>,
}

/// Per-sequence state pointers handed to the layer launch. The single-slot arena builds one from
/// its own buffers; the batched arena builds one per request slot.
#[derive(Clone, Copy, Debug)]
pub struct SlotPtrs {
    pub kv: u64,
    /// u32 words per slot in `kv` (`Q4QsaArgs.kv_slot_stride` is `i64`); `0` for the single-slot arena.
    pub kv_slot_stride: i64,
    pub gdn_state: u64,
    pub gdn_conv: u64,
    pub ple_hist: u64,
    pub idx_raw: u64,
    pub idx_pool: u64,
    pub gdn_fp16: bool,
    /// Tokens already in the sequence before this launch (`self.tok_hist.len()` for the single slot).
    pub hist_len: usize,
}

/// Which `--slots N` configurations the GGUF engine accepts on CUDA.
///
/// Returns the slot count to use. `slots == 1` is always accepted (the single-slot arena needs none of
/// the inputs). Every rejection names the offending flag so the load error is actionable.
pub fn batch_slots_policy(
    slots: usize,
    tp_size: usize,
    pp_stages: usize,
    moe_stream: bool,
    use_host_kv: bool,
    ple_cpu: bool,
    d_state: usize,
) -> Result<usize> {
    ensure!(slots >= 1, "--slots must be at least 1");
    if slots == 1 {
        return Ok(1);
    }
    ensure!(slots <= MAX_BATCH_SLOTS, "--slots {slots} exceeds the {MAX_BATCH_SLOTS} batched decode slots supported on CUDA TP=1");
    ensure!(tp_size == 1, "--slots {slots} requires --tp 1 (batched decode is TP=1 only; got --tp {tp_size})");
    ensure!(pp_stages <= 1, "--slots {slots} requires --pp 1 (batched decode is single-stage only)");
    ensure!(!moe_stream, "--slots {slots} cannot be combined with NVMe MoE expert streaming (--moe-stream)");
    ensure!(!use_host_kv, "--slots {slots} cannot be combined with host-RAM KV spill (--host-kv)");
    ensure!(!ple_cpu, "--slots {slots} requires a GPU-resident PLE table (remove --ple-cpu / LUNATIC_PLE_MMAP)");
    ensure!(d_state == 128, "--slots {slots} requires d_state 128 (the per-row GDN decode kernels are d_state == 128 only; got {d_state})");
    Ok(slots)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchArenaBytes {
    pub kv: u64,
    pub gdn_state: u64,
    pub gdn_conv: u64,
    pub idx_raw: u64,
    pub idx_pool: u64,
    pub ple_hist: u64,
    pub total: u64,
}

/// Exact byte sizes of the batched arena (`slots` request slots, each `[n_qsa]` QSA layers of KV
/// and indexer state, `[n_gdn]` GDN layers of state/conv, one PLE conv history).
/// Mirrored in pure Rust by `crates/cli/src/budget.rs` (`qwen4_batched_arena_bytes`); keep both in lockstep.
pub fn batched_arena_bytes(
    n_qsa: usize,
    n_kv: usize,
    head_dim: usize,
    n_gdn: usize,
    n_v_heads: usize,
    d_state: usize,
    conv_dim: usize,
    hc_dim: usize,
    idx_head_dim: usize,
    ple_hist: usize,
    ctx: usize,
    slots: usize,
    kv_q8: bool,
    gdn_fp16: bool,
) -> BatchArenaBytes {
    let ctx_aligned = ctx.next_multiple_of(32).max(64) as u64;
    let head_u32 = if kv_q8 { 68u64 } else { (head_dim as u64) / 2 };
    let s = slots as u64;
    let kv = s * n_qsa as u64 * ctx_aligned * 2 * n_kv as u64 * head_u32 * 4;
    let gdn_state = s * n_gdn as u64 * n_v_heads as u64 * d_state as u64 * d_state as u64 * if gdn_fp16 { 2 } else { 4 };
    let gdn_conv = s * n_gdn as u64 * conv_dim as u64 * 3 * 4;
    let idx_pool = s * n_qsa as u64 * (ctx_aligned / 4) * (idx_head_dim as u64 / 2) * 4;
    let idx_raw = s * n_qsa as u64 * IDX_RAW_RING as u64 * (idx_head_dim as u64 / 2) * 4;
    let ple_hist = s * hc_dim as u64 * ple_hist as u64 * 4;
    let total = kv + gdn_state + gdn_conv + idx_raw + idx_pool + ple_hist;
    BatchArenaBytes { kv, gdn_state, gdn_conv, idx_raw, idx_pool, ple_hist, total }
}

/// Per-layer dimensions the arena needs from `Qwen4CudaConfig`.
#[derive(Clone, Copy, Debug)]
pub struct BatchArenaDims {
    pub n_qsa: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub n_gdn: usize,
    pub n_v_heads: usize,
    pub d_state: usize,
    pub conv_dim: usize,
    pub hc_dim: usize,
    pub idx_head_dim: usize,
    pub ple_hist: usize,
}

impl BatchArenaDims {
    pub fn bytes(&self, ctx: usize, slots: usize, kv_q8: bool, gdn_fp16: bool) -> BatchArenaBytes {
        batched_arena_bytes(
            self.n_qsa,
            self.n_kv,
            self.head_dim,
            self.n_gdn,
            self.n_v_heads,
            self.d_state,
            self.conv_dim,
            self.hc_dim,
            self.idx_head_dim,
            self.ple_hist,
            ctx,
            slots,
            kv_q8,
            gdn_fp16,
        )
    }
}

/// The batched decode arena: `[slots]`-strided device buffers plus per-slot host state.
pub struct BatchArena {
    pub n_slots: usize,
    pub kv_q8: bool,
    pub gdn_fp16: bool,
    pub kv: DeviceBuffer,
    pub gdn_state: DeviceBuffer,
    pub gdn_conv: DeviceBuffer,
    pub idx_raw: DeviceBuffer,
    pub idx_pool: DeviceBuffer,
    pub ple_hist: DeviceBuffer,
    pub slots: Vec<SlotState>,
    kv_slot_stride: i64,
}

impl BatchArena {
    /// Allocates and zeroes every slot's state.
    pub fn allocate(
        ctx: &Context,
        dims: &BatchArenaDims,
        ctx_aligned: usize,
        slots: usize,
        kv_q8: bool,
        gdn_fp16: bool,
    ) -> Result<Self> {
        ensure!(slots >= 2, "BatchArena needs at least 2 slots (got {slots})");
        let b = dims.bytes(ctx_aligned, slots, kv_q8, gdn_fp16);
        let head_u32 = if kv_q8 { 68usize } else { dims.head_dim / 2 };
        let kv_slot_stride = (dims.n_qsa * ctx_aligned * 2 * dims.n_kv * head_u32) as i64;
        let a = BatchArena {
            n_slots: slots,
            kv_q8,
            gdn_fp16,
            kv: DeviceBuffer::alloc(ctx, b.kv as usize)?,
            gdn_state: DeviceBuffer::alloc(ctx, b.gdn_state as usize)?,
            gdn_conv: DeviceBuffer::alloc(ctx, b.gdn_conv as usize)?,
            idx_raw: DeviceBuffer::alloc(ctx, b.idx_raw as usize)?,
            idx_pool: DeviceBuffer::alloc(ctx, b.idx_pool as usize)?,
            ple_hist: DeviceBuffer::alloc(ctx, b.ple_hist as usize)?,
            slots: (0..slots).map(|_| SlotState::default()).collect(),
            kv_slot_stride,
        };
        a.kv.zero()?;
        a.gdn_state.zero()?;
        a.gdn_conv.zero()?;
        a.idx_raw.zero()?;
        a.idx_pool.zero()?;
        a.ple_hist.zero()?;
        Ok(a)
    }

    fn per_slot(buf: &DeviceBuffer, slots: usize) -> usize {
        buf.len() / slots.max(1)
    }

    /// Pointers for `slot`'s state. Batched kernels get the arena base and add `row_slot[m] * stride`
    /// themselves, so `slot == 0` is what the batched layer launch passes; per-slot kernels (indexer,
    /// PLE conv add) get the real slot.
    pub fn slot_ptrs(&self, slot: usize, hist_len: usize) -> SlotPtrs {
        let off = |buf: &DeviceBuffer, n: usize| buf.ptr() + (per_slot(buf, n) * slot) as u64;
        SlotPtrs {
            kv: self.kv.ptr(),
            kv_slot_stride: self.kv_slot_stride,
            gdn_state: off(&self.gdn_state, self.n_slots),
            gdn_conv: off(&self.gdn_conv, self.n_slots),
            ple_hist: off(&self.ple_hist, self.n_slots),
            idx_raw: off(&self.idx_raw, self.n_slots),
            idx_pool: off(&self.idx_pool, self.n_slots),
            gdn_fp16: self.gdn_fp16,
            hist_len,
        }
    }

    /// Pointers for a single-sequence launch (prefill) that addresses `slot` directly: KV at the
    /// slot's base (`kv_slot_stride = 0`, no `row_slot`), other state at the slot's offsets.
    pub fn slot_ptrs_seq(&self, slot: usize, hist_len: usize) -> SlotPtrs {
        let mut sp = self.slot_ptrs(slot, hist_len);
        sp.kv = self.kv.ptr() + (self.kv_slot_stride.max(0) as usize * 4 * slot) as u64;
        sp.kv_slot_stride = 0;
        sp
    }

    /// Zeroes `slot`'s device state (other slots untouched).
    pub fn reset_slot(&self, slot: usize, stream: &Stream) -> Result<()> {
        ensure!(slot < self.n_slots, "slot {slot} out of range ({})", self.n_slots);
        for buf in [&self.gdn_state, &self.gdn_conv, &self.idx_raw, &self.idx_pool, &self.ple_hist] {
            let per = per_slot(buf, self.n_slots);
            crate::runtime::memset_zero_async(buf.ptr() + (per * slot) as u64, per, stream)?;
        }
        Ok(())
    }

}

/// Zeroes `slot`'s KV (all QSA layers); other slots untouched.
pub fn reset_slot_kv(arena: &BatchArena, slot: usize, stream: &Stream) -> Result<()> {
    ensure!(slot < arena.n_slots, "slot {slot} out of range ({})", arena.n_slots);
    let per = arena.kv.len() / arena.n_slots;
    crate::runtime::memset_zero_async(arena.kv.ptr() + (per * slot) as u64, per, stream)?;
    Ok(())
}

pub fn reset_slot_all(arena: &BatchArena, slot: usize, stream: &Stream) -> Result<()> {
    ensure!(slot < arena.n_slots, "slot {slot} out of range ({})", arena.n_slots);
    arena.reset_slot(slot, stream)?;
    reset_slot_kv(arena, slot, stream)?;
    Ok(())
}

fn per_slot(buf: &DeviceBuffer, slots: usize) -> usize {
    buf.len() / slots.max(1)
}

/// Per-launch batched row addressing for the GGUF decode kernels (`launch_block_timed` in batched mode).
pub struct BatchRows<'a> {
    /// Request slot of each row (host side, for the per-slot indexer / PLE-conv loops).
    pub slot_ids: &'a [usize],
    /// `i32[B]` device rows → `row_slot[m]`.
    pub row_slot: u64,
    /// `i32[B]` device rows → `row_pos[m]`.
    pub row_pos: u64,
    /// `u32[B * 8]` per-row frames `[pos, 0, 1, 0, 0, 0, 0, 0]`.
    pub slot_frame: u64,
    pub b: usize,
}
