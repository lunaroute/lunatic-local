//! Batched (`--slots N`) decode arena for the Qwen4 GGUF CUDA engine.
//!
//! One `[slots]`-strided arena per per-sequence structure (KV, GDN state, GDN conv, indexer
//! raw ring + pool, PLE conv history). The GGUF decode kernels address row `m`'s state through
//! `row_slot[m]` times a fixed stride into one contiguous buffer (`cu/qwen4_ops.cu`:
//! `q4_gdn_prep_m1`, `q4_gdn_state_norm_gate_m1`, `q4_qsa_prep`, `q4_qsa_decode_gqa*_v3`), so
//! a batched row's slot id is simply its request slot. Design:
//! `docs/superpowers/specs/2026-12-28-qwen4-gguf-cuda-multislot-design.md`.

use anyhow::{ensure, Result};
use crate::runtime::{copy_dtod_async, Context, DeviceBuffer, Stream};

/// Raw indexer ring length (tokens) per QSA layer; `d_idx_raw` is `[n_qsa * IDX_RAW_RING * idx_hd/2]` u32.
pub const IDX_RAW_RING: usize = 4096;

pub const MAX_BATCH_SLOTS: usize = 64;

/// Minimum cached prompt length to save/reuse a per-slot batched prefix snapshot (matches Qwen3.5).
pub const Q4_BATCH_PREFIX_MIN: usize = 16;

/// Post-prefill recurrent + partial-pool snapshot for one batched slot (`~63 MiB` on Qwen4-35B FP16 state).
pub struct SlotPrefixSnap {
    pub gdn_state: DeviceBuffer,
    pub gdn_conv: DeviceBuffer,
    pub ple_hist: DeviceBuffer,
    /// Trailing `<= 3` raw indexer rows `[(len & !3)..len)` per QSA layer (`n_qsa * 3 * (idx_hd/2) * 4` B),
    /// protecting the incomplete 4-token pool block if a long decode wraps the 4096-entry `idx_raw` ring.
    pub idx_raw_tail: DeviceBuffer,
    pub tokens: Vec<u32>,
}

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
    ensure!(slots <= MAX_BATCH_SLOTS, "--slots {slots} exceeds the {MAX_BATCH_SLOTS} batched decode slots supported on CUDA");
    ensure!(
        tp_size == 1 || tp_size == 2 || tp_size == 4,
        "--slots {slots} requires --tp 1, --tp 2, or --tp 4 (got --tp {tp_size})"
    );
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

/// Total bytes of the per-slot batched prefix snapshots (`slots` copies of GDN state, GDN conv,
/// PLE conv history, and the `3`-row `idx_raw` tail per QSA layer).
pub fn batch_prefix_snap_bytes(
    n_qsa: usize,
    n_gdn: usize,
    n_v_heads: usize,
    d_state: usize,
    conv_dim: usize,
    hc_dim: usize,
    idx_head_dim: usize,
    ple_hist: usize,
    slots: usize,
    gdn_fp16: bool,
) -> u64 {
    let s = slots as u64;
    let gdn_state = s * n_gdn as u64 * n_v_heads as u64 * d_state as u64 * d_state as u64 * if gdn_fp16 { 2 } else { 4 };
    let gdn_conv = s * n_gdn as u64 * conv_dim as u64 * 3 * 4;
    let ple = s * hc_dim as u64 * ple_hist as u64 * 4;
    let idx_tail = s * n_qsa as u64 * 3 * (idx_head_dim as u64 / 2) * 4;
    gdn_state + gdn_conv + ple + idx_tail
}

/// The batched decode arena: `[slots]`-strided device buffers plus per-slot host state and optional prefix snapshots.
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
    /// Empty when `LUNATIC_NO_BATCH_PREFIX=1`; otherwise one snapshot per slot.
    pub prefix_snaps: Vec<SlotPrefixSnap>,
    n_qsa: usize,
    idx_row_bytes: usize,
    kv_slot_stride: i64,
}

impl BatchArena {
    /// Allocates and zeroes every slot's state (and optional per-slot prefix snapshots).
    pub fn allocate(
        ctx: &Context,
        dims: &BatchArenaDims,
        ctx_aligned: usize,
        slots: usize,
        kv_q8: bool,
        gdn_fp16: bool,
        prefix_cache: bool,
    ) -> Result<Self> {
        ensure!(slots >= 2, "BatchArena needs at least 2 slots (got {slots})");
        let b = dims.bytes(ctx_aligned, slots, kv_q8, gdn_fp16);
        let head_u32 = if kv_q8 { 68usize } else { dims.head_dim / 2 };
        let kv_slot_stride = (dims.n_qsa * ctx_aligned * 2 * dims.n_kv * head_u32) as i64;
        let idx_row_bytes = (dims.idx_head_dim / 2) * 4;
        let mut prefix_snaps = Vec::new();
        if prefix_cache {
            let gdn_per = (b.gdn_state as usize) / slots;
            let conv_per = (b.gdn_conv as usize) / slots;
            let ple_per = (b.ple_hist as usize) / slots;
            let tail_per = (dims.n_qsa * 3 * idx_row_bytes).max(16);
            prefix_snaps.reserve(slots);
            for _ in 0..slots {
                prefix_snaps.push(SlotPrefixSnap {
                    gdn_state: DeviceBuffer::alloc(ctx, gdn_per)?,
                    gdn_conv: DeviceBuffer::alloc(ctx, conv_per)?,
                    ple_hist: DeviceBuffer::alloc(ctx, ple_per)?,
                    idx_raw_tail: DeviceBuffer::alloc(ctx, tail_per)?,
                    tokens: Vec::new(),
                });
            }
        }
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
            prefix_snaps,
            n_qsa: dims.n_qsa,
            idx_row_bytes,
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

    /// Free slot in `candidates` whose cached prompt is the longest strict proper prefix of `ids`
    /// (`>= Q4_BATCH_PREFIX_MIN` tokens).
    pub fn batched_slot_hint(&self, ids: &[u32], candidates: &[usize]) -> Option<usize> {
        candidates
            .iter()
            .filter_map(|&slot| {
                let cached = &self.prefix_snaps.get(slot)?.tokens;
                (cached.len() >= Q4_BATCH_PREFIX_MIN && ids.len() > cached.len() && ids.starts_with(cached))
                    .then_some((slot, cached.len()))
            })
            .max_by_key(|&(_, len)| len)
            .map(|(slot, _)| slot)
    }

    /// Snapshot `slot`'s post-prefill recurrent state and partial-pool `idx_raw` tail.
    pub fn save_prefix_snap(&mut self, slot: usize, ids: &[u32], stream: &Stream) -> Result<()> {
        if ids.len() < Q4_BATCH_PREFIX_MIN || slot >= self.prefix_snaps.len() {
            return Ok(());
        }
        let gdn_per = per_slot(&self.gdn_state, self.n_slots);
        let conv_per = per_slot(&self.gdn_conv, self.n_slots);
        let ple_per = per_slot(&self.ple_hist, self.n_slots);
        let idx_per = per_slot(&self.idx_raw, self.n_slots);
        let snap = &self.prefix_snaps[slot];
        copy_dtod_async(snap.gdn_state.ptr(), self.gdn_state.ptr() + (gdn_per * slot) as u64, gdn_per, stream)?;
        copy_dtod_async(snap.gdn_conv.ptr(), self.gdn_conv.ptr() + (conv_per * slot) as u64, conv_per, stream)?;
        copy_dtod_async(snap.ple_hist.ptr(), self.ple_hist.ptr() + (ple_per * slot) as u64, ple_per, stream)?;
        let tail_len = ids.len() & 3;
        if tail_len > 0 {
            let pos_tail = (ids.len() & !3) & (IDX_RAW_RING - 1);
            let ring_layer_bytes = IDX_RAW_RING * self.idx_row_bytes;
            let copy_bytes = tail_len * self.idx_row_bytes;
            let raw_slot_base = self.idx_raw.ptr() + (idx_per * slot) as u64;
            for qi in 0..self.n_qsa {
                let src = raw_slot_base + (qi * ring_layer_bytes + pos_tail * self.idx_row_bytes) as u64;
                let dst = snap.idx_raw_tail.ptr() + (qi * 3 * self.idx_row_bytes) as u64;
                copy_dtod_async(dst, src, copy_bytes, stream)?;
            }
        }
        stream.synchronize()?;
        self.prefix_snaps[slot].tokens = ids.to_vec();
        Ok(())
    }

    /// Restore `slot`'s cached recurrent state and `idx_raw` tail for a prefix hit of length `pos0`.
    pub fn restore_prefix_snap(&self, slot: usize, pos0: usize, stream: &Stream) -> Result<()> {
        ensure!(slot < self.prefix_snaps.len(), "prefix snapshot missing for slot {slot}");
        let gdn_per = per_slot(&self.gdn_state, self.n_slots);
        let conv_per = per_slot(&self.gdn_conv, self.n_slots);
        let ple_per = per_slot(&self.ple_hist, self.n_slots);
        let idx_per = per_slot(&self.idx_raw, self.n_slots);
        let snap = &self.prefix_snaps[slot];
        copy_dtod_async(self.gdn_state.ptr() + (gdn_per * slot) as u64, snap.gdn_state.ptr(), gdn_per, stream)?;
        copy_dtod_async(self.gdn_conv.ptr() + (conv_per * slot) as u64, snap.gdn_conv.ptr(), conv_per, stream)?;
        copy_dtod_async(self.ple_hist.ptr() + (ple_per * slot) as u64, snap.ple_hist.ptr(), ple_per, stream)?;
        let tail_len = pos0 & 3;
        if tail_len > 0 {
            let pos_tail = (pos0 & !3) & (IDX_RAW_RING - 1);
            let ring_layer_bytes = IDX_RAW_RING * self.idx_row_bytes;
            let copy_bytes = tail_len * self.idx_row_bytes;
            let raw_slot_base = self.idx_raw.ptr() + (idx_per * slot) as u64;
            for qi in 0..self.n_qsa {
                let src = snap.idx_raw_tail.ptr() + (qi * 3 * self.idx_row_bytes) as u64;
                let dst = raw_slot_base + (qi * ring_layer_bytes + pos_tail * self.idx_row_bytes) as u64;
                copy_dtod_async(dst, src, copy_bytes, stream)?;
            }
        }
        Ok(())
    }

    /// Zeroes only `slot`'s live working recurrent state (`gdn_state`, `gdn_conv`, `ple_hist`),
    /// leaving KV, indexer pool/raw, and `prefix_snaps` intact so a follow-up prefill can reuse them.
    pub fn reset_slot_recurrent(&self, slot: usize, stream: &Stream) -> Result<()> {
        ensure!(slot < self.n_slots, "slot {slot} out of range ({})", self.n_slots);
        for buf in [&self.gdn_state, &self.gdn_conv, &self.ple_hist] {
            let per = per_slot(buf, self.n_slots);
            crate::runtime::memset_zero_async(buf.ptr() + (per * slot) as u64, per, stream)?;
        }
        Ok(())
    }

    pub fn n_qsa(&self) -> usize {
        self.n_qsa
    }

    /// Clone a freshly prefilled slot (`src`, length `pos`) into `dst` (for duplicate prompts in
    /// `prefill_ragged_slots`): copies live recurrent state, `[0..pos)` KV, `[0..pos/4)` indexer
    /// pool, and the `pos & 3` trailing `idx_raw` rows, plus host state and prefix snapshot.
    pub fn clone_slot(&mut self, dst: usize, src: usize, ctx_aligned: usize, stream: &Stream) -> Result<()> {
        ensure!(dst < self.n_slots && src < self.n_slots, "clone_slot {src} -> {dst} out of range");
        if dst == src {
            return Ok(());
        }
        let pos = self.slots[src].pos;
        if let Some(s) = self.prefix_snaps.get_mut(dst) {
            s.tokens.clear();
        }
        for buf in [&self.gdn_state, &self.gdn_conv, &self.ple_hist] {
            let per = per_slot(buf, self.n_slots);
            copy_dtod_async(
                buf.ptr() + (per * dst) as u64,
                buf.ptr() + (per * src) as u64,
                per,
                stream,
            )?;
        }
        if pos > 0 {
            let kv_slot_bytes = per_slot(&self.kv, self.n_slots);
            let kv_layer_bytes = kv_slot_bytes / self.n_qsa;
            let kv_tok_bytes = kv_layer_bytes / ctx_aligned;
            let kv_copy = pos * kv_tok_bytes;
            let kv_src_base = self.kv.ptr() + (kv_slot_bytes * src) as u64;
            let kv_dst_base = self.kv.ptr() + (kv_slot_bytes * dst) as u64;
            for qi in 0..self.n_qsa {
                let off = (qi * kv_layer_bytes) as u64;
                copy_dtod_async(kv_dst_base + off, kv_src_base + off, kv_copy, stream)?;
            }
            let n_pool = pos / 4;
            if n_pool > 0 {
                let pool_slot_bytes = per_slot(&self.idx_pool, self.n_slots);
                let pool_layer_bytes = pool_slot_bytes / self.n_qsa;
                let pool_copy = n_pool * self.idx_row_bytes;
                let p_src = self.idx_pool.ptr() + (pool_slot_bytes * src) as u64;
                let p_dst = self.idx_pool.ptr() + (pool_slot_bytes * dst) as u64;
                for qi in 0..self.n_qsa {
                    let off = (qi * pool_layer_bytes) as u64;
                    copy_dtod_async(p_dst + off, p_src + off, pool_copy, stream)?;
                }
            }
            let tail_len = pos & 3;
            if tail_len > 0 {
                let pos_tail = (pos & !3) & (IDX_RAW_RING - 1);
                let raw_slot_bytes = per_slot(&self.idx_raw, self.n_slots);
                let ring_layer_bytes = IDX_RAW_RING * self.idx_row_bytes;
                let copy_bytes = tail_len * self.idx_row_bytes;
                let r_src = self.idx_raw.ptr() + (raw_slot_bytes * src) as u64;
                let r_dst = self.idx_raw.ptr() + (raw_slot_bytes * dst) as u64;
                for qi in 0..self.n_qsa {
                    let off = (qi * ring_layer_bytes + pos_tail * self.idx_row_bytes) as u64;
                    copy_dtod_async(r_dst + off, r_src + off, copy_bytes, stream)?;
                }
            }
        }
        let cloned_hist = self.slots[src].tok_hist.clone();
        self.slots[dst].pos = pos;
        self.slots[dst].tok_hist = cloned_hist.clone();
        if !cloned_hist.is_empty() {
            self.save_prefix_snap(dst, &cloned_hist, stream)?;
        }
        Ok(())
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
/// All fields are fixed device pointers / constants so the entire batched trunk + head is CUDA-Graph capturable.
#[derive(Clone, Copy)]
pub struct BatchRows {
    /// `i32[B]` device rows → `row_slot[m]`.
    pub row_slot: u64,
    /// `i32[B]` device rows → `row_pos[m]`.
    pub row_pos: u64,
    /// QSA layers per slot in `idx_raw`/`idx_pool` (passed via `Q4QsaArgs.kv_slot_stride` to indexer kernels).
    pub n_qsa: i64,
    pub b: usize,
}
