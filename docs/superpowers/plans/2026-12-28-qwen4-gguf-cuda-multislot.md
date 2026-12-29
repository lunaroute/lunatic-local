# Qwen4 GGUF CUDA `--slots N` Batched Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `lunatic-local serve <qwen4 gguf> --slots N` decodes up to `N` concurrent requests in one batched trunk pass on CUDA `TP=1`, reusing the GGUF kernels' existing per-row `row_slot`/`row_pos` addressing, with no kernel changes.

**Architecture:** A batched arena (`[slots]`-strided KV, GDN state, conv, indexer, PLE history) is allocated next to the untouched single-slot arena inside `finish_open`. `prefill_slot` runs the existing prefill through per-slot pointers; `step_batched_slots` stages `B` rows with `row_slot`/`row_pos` and runs the trunk in a new `BatchRows` mode of `launch_block_timed` that forces the per-row GDN/QSA kernels, loops the sparse-indexer and PLE-conv kernels per slot, and slabs the LM head. `serve` routes `Qwen4Tp1` to the new methods; its scheduler is unchanged.

**Tech Stack:** Rust (`crates/cuda`, `crates/serve`, `crates/cli` = package `lunatic-local`), CUDA kernels already compiled for `sm_121a` (`crates/cuda/cu/qwen4_ops.cu`, `inkling2_mtp.cu::ink2_sample_rows_f32`), `anyhow::Result`, `cargo test --no-default-features --features cuda`.

**Spec:** `docs/superpowers/specs/2026-12-28-qwen4-gguf-cuda-multislot-design.md`

## Global Constraints

- Single-slot (`--slots 1`) behaviour, numerics and speed must be unchanged: every existing test that passes before must pass after, and `perf_qwen4 --parity` / `--long-test 12000` / `--ppl README.md --max-tokens 600` outputs on `UD-IQ4_XS` must match pre-change (PPL identical to 4 decimals).
- No CUDA kernel (`.cu`) changes in this plan.
- `row_slot[m] = slot` (no rollback ring for batched slots); GDN state, conv state and KV arenas all use the `[slots]` stride; KV covers `n_qsa_layers()` (trunk) layers only.
- Batched GDN state is FP16 unless `LUNATIC_GDN_FP16_STATE=0`; the flag travels with the arena in `SlotPtrs.gdn_fp16`, not read from `self.gdn_fp16` inside the layer launch.
- Batched steps force `q4_gdn_prep_m1` + `q4_gdn_state_norm_gate_m1` (`grid.y = B`), `q4_qsa_decode_gqa*_v3` / `q4_qsa_attn_splitk_part`, never `q4_gdn_state_step_256`, `dense_tc`/`sparse_tc`, `LUNATIC_QSA_ATTN_V3=0`, or any `_tree`/`replay` kernel; they call `launch_block_timed` with `capture_taps = false, save_replay = false`; the frame is staged fresh per step as `[0, 0, 1, 0, 0, 0, 0, 0]`.
- Load errors (not clamps; `batch_slots_policy` returns `Err`) for `slots > 1` with `tp_size > 1`, `pp_stages > 1`, active MoE streaming, `use_host_kv` (explicit **or** auto-enabled), a `HostPread`/`HostMmap` PLE store (`None` is fine), `d_state != 128`, or `slots > 64`. `serve` reads `LUNATIC_SLOTS` as a raw `usize` (error on `0`) and never clamps it.
- Every GPU test skips with `eprintln!("skipping …: no CUDA GPU")` when `cuda::runtime::has_cuda_gpu()` is false (pattern: `crates/cuda/tests/qsc_parity.rs:336`) and opens the toy checkpoint with `PleModePref::GpuVram`. GPU tests need a CUDA GPU to actually run; CI does not have one.
- Head slabs follow `Qwen35Cuda` (`crates/cuda/src/qwen35.rs:4425–4465`): the batched head writes only to `self.scratch.*` (never `self.dflash.*`), runs `launch_hc_mix` per contiguous slab, all-greedy waves use `<= 16`-row screened-argmax slabs (`is_q6kp` → `launch_q6kp_screened_argmax`, `is_q8p` → `launch_q8p_screened_argmax`, otherwise `launch_prequant` + `q4_argmax_stage1/2`); any wave with a sampled row uses `<= 4`-row slabs (`<= 16` when `!is_q6kp()`) via `launch_prequant` + `ink2_sample_rows_f32` (greedy rows ride along with `temp = 0`, no row gathering).
- Scratch: `max_rows = eff_chunk.max(ring_m).max(slots)`; `max_logit_rows = max_rows.min(16).max(4).max(slots)`; `part_rows` keeps its `if/else` (`qwen4.rs:2965–2970`) with the `then`-branch becoming `decode_rows.max(16)` where `decode_rows = m_cap.max(8).max(slots)`; `d_logits`, `d_am_vals`, `d_am_idxs`, `d_argmax` use `max_logit_rows`; `d_row_sample_temps`/`d_row_sample_seeds` use `max_logit_rows * 16` / `max_logit_rows * 8` (today `16 * 16` / `16 * 8`, `qwen4.rs:3129–3130`). With `slots = 1` every value is exactly today's.
- `crates/cli` must keep building without the `cuda` feature: the arena byte formula is duplicated in pure Rust in `budget.rs` with a `#[cfg(feature = "cuda")]` test asserting equality with `cuda::qwen4_slots::batched_arena_bytes`.
- Each task ends with a commit on the feature branch `feat/qwen4-gguf-cuda-slots`.

## Review Focus

- `--slots 64` with `--chunk 16` (small chunk, many slots): must load and batch; every `[max_m, …]` scratch buffer must use `max_rows = max(chunk, ring_m, slots)` — tested in Task 2 (`scratch_row_caps_cover_slots`).
- A batch where one slot's position is already at `ctx - 1`: the step must `ensure!`-fail before launching anything, not wrap or write past the KV arena — tested in Task 5 (`step_batched_slots_position_at_ctx_cap_errs`).
- Two slots at very different positions in one batch (one with `n_pool <= top_blk`, one sparse): the per-row attention kernels must handle the mix — tested in Task 5 (`batched_mixed_dense_sparse_positions_match_single_slot`; dense slot starts at `pos = 5` because the toy has `top_blk * 4 = 16`).
- `reset_seq_slot(1)` while slots 0 and 2 keep decoding: slots 0 and 2 must be bit-identical to an uninterrupted run — tested in Task 4 (`reset_seq_slot_leaves_other_slots_untouched`).
- Greedy and seeded-sampled rows in the same batch, and a DFlash-2 drafter loaded beside the model: each row's token must equal the single-slot result for its own config, and the drafter's `c = 1` buffers must be untouched by batched waves — tested in Task 6 (`batched_mixed_greedy_sampled_rows_match_single_slot`, `batched_head_never_writes_dflash_buffers`).

---

### Task 1: Slot policy, `SlotPtrs`, `BatchArena`, `SlotState`

**Files:**
- Create: `crates/cuda/src/qwen4_slots.rs`
- Modify: `crates/cuda/src/qwen4.rs` (`pub(crate) const IDX_RAW_RING` moves to `qwen4_slots.rs` and is imported here; field `batch: Option<BatchArena>` on `Qwen4Cuda`; `pub fn num_slots(&self) -> usize`)
- Modify: `crates/cuda/src/lib.rs` (`pub mod qwen4_slots;`)
- Test: `crates/cuda/tests/qwen4_kernels.rs`

**Interfaces:**
- Produces in `qwen4_slots.rs`:
  - `pub const IDX_RAW_RING: usize = 4096;`
  - `pub struct SlotState { pub pos: usize, pub tok_hist: Vec<u32> }`
  - `pub struct SlotPtrs { pub kv: u64, pub kv_slot_stride: i64, pub gdn_state: u64, pub gdn_conv: u64, pub ple_hist: u64, pub idx_raw: u64, pub idx_pool: u64, pub gdn_fp16: bool, pub hist_len: usize }` (`kv_slot_stride` is `i64` because `Q4QsaArgs.kv_slot_stride` is `i64`, `params.rs:1333`)
  - `pub fn batch_slots_policy(slots: usize, tp_size: usize, pp_stages: usize, moe_stream: bool, use_host_kv: bool, ple_cpu: bool, d_state: usize) -> Result<usize>` (`ple_cpu = matches!(ple, Some(HostPread|HostMmap))`; returns the accepted slot count; errors name the offending flag: `--tp`, `--pp`, `--moe-stream`, `--host-kv`, `--ple-cpu`/`LUNATIC_PLE_MMAP`, `d_state`, `--slots N`)
  - `pub struct BatchArenaBytes { pub kv: u64, pub gdn_state: u64, pub gdn_conv: u64, pub idx_raw: u64, pub idx_pool: u64, pub ple_hist: u64, pub total: u64 }`
  - `pub fn batched_arena_bytes(n_qsa: usize, n_kv: usize, head_dim: usize, n_gdn: usize, n_v_heads: usize, d_state: usize, conv_dim: usize, hc_dim: usize, idx_head_dim: usize, ple_hist: usize, ctx: usize, slots: usize, kv_q8: bool, gdn_fp16: bool) -> BatchArenaBytes` with `ctx_aligned = ctx.next_multiple_of(32).max(64)`, `head_u32 = if kv_q8 { 68 } else { head_dim / 2 }`, `kv = slots * n_qsa * ctx_aligned * 2 * n_kv * head_u32 * 4`, `gdn_state = slots * n_gdn * n_v_heads * d_state * d_state * (2 if gdn_fp16 else 4)`, `gdn_conv = slots * n_gdn * conv_dim * 3 * 4`, `idx_pool = slots * n_qsa * (ctx_aligned / 4) * (idx_head_dim / 2) * 4`, `idx_raw = slots * n_qsa * IDX_RAW_RING * (idx_head_dim / 2) * 4`, `ple_hist = slots * hc_dim * ple_hist * 4`
  - `pub struct BatchArena { pub n_slots: usize, pub kv: DeviceBuffer, pub gdn_state: DeviceBuffer, pub gdn_conv: DeviceBuffer, pub idx_raw: DeviceBuffer, pub idx_pool: DeviceBuffer, pub ple_hist: DeviceBuffer, pub slots: Vec<SlotState>, pub gdn_fp16: bool, pub kv_slot_stride: i64 }` with `pub fn allocate(ctx: &Context, cfg: &Qwen4CudaConfig, ctx_aligned: usize, slots: usize, kv_q8: bool, gdn_fp16: bool) -> Result<Self>`, `pub fn slot_ptrs(&self, slot: usize, hist_len: usize) -> SlotPtrs` (arena base + `slot * <bytes per slot>` for each buffer), `pub fn reset_slot(&self, slot: usize, stream: &Stream) -> Result<()>` (zeroes only that slot's byte range of each buffer), `pub fn reset_slot_state(&mut self, slot: usize)`.
- `Qwen4Cuda::fn single_slot_ptrs(&self) -> SlotPtrs` (private; `kv = self.d_kv_cache.ptr()`, `kv_slot_stride = 0`, `gdn_fp16 = self.gdn_fp16`, `hist_len = self.tok_hist.len()`, others from the single-slot buffers).
- `Qwen4Cuda::pub fn num_slots(&self) -> usize { self.batch.as_ref().map_or(1, |b| b.n_slots) }`.

- [ ] **Step 1: Write the failing tests** in `crates/cuda/tests/qwen4_kernels.rs` (add `fn toy_cfg() -> cuda::qwen4::Qwen4CudaConfig` near the chunk-policy tests at ~line 1705 with `is_recr: (0..40).map(|i| (i + 1) % 4 != 0).collect()` → 30 GDN / 10 QSA, `head_count_kv: 2`, `head_dim: 256`, `dt_rank: 32`, `d_state: 128`, `conv_dim: 8192`, `hc_mult: 4` (`hc_dim() == 8192`), `idx_head_dim: 128`, real-checkpoint `ple_conv_hist() == 9`):

```rust
#[test]
fn batch_slots_policy_accepts_and_rejects() {
    use cuda::qwen4_slots::batch_slots_policy;
    assert_eq!(batch_slots_policy(8, 1, 1, false, false, false, 128).unwrap(), 8);
    assert_eq!(batch_slots_policy(1, 1, 1, false, true, true, 64).unwrap(), 1, "slots=1 never needs the batched arena");
    for (args, needle) in [((8, 2, 1, false, false, false, 128), "--tp"), ((8, 1, 2, false, false, false, 128), "--pp"),
        ((8, 1, 1, true, false, false, 128), "--moe-stream"), ((8, 1, 1, false, true, false, 128), "--host-kv"),
        ((8, 1, 1, false, false, true, 128), "--ple"), ((8, 1, 1, false, false, false, 64), "d_state"),
        ((65, 1, 1, false, false, false, 128), "--slots 65")] {
        assert!(batch_slots_policy(args.0, args.1, args.2, args.3, args.4, args.5, args.6).unwrap_err().to_string().contains(needle), "{needle}");
    }
}

#[test]
fn batched_arena_bytes_matches_kernel_strides() {
    use cuda::qwen4_slots::batched_arena_bytes;
    let b = batched_arena_bytes(10, 2, 256, 30, 32, 128, 8192, 8192, 128, 9, 1024, 4, false, true);
    assert_eq!(b.kv, 4 * 10 * 1024 * 2 * 2 * 128 * 4);
    assert_eq!(b.gdn_state, 4 * 30 * 32 * 128 * 128 * 2);
    assert_eq!(b.idx_pool, 4 * 10 * 256 * 64 * 4);
    assert_eq!(b.idx_raw, 4 * 10 * 4096 * 64 * 4);
    let q8 = batched_arena_bytes(10, 2, 256, 30, 32, 128, 8192, 8192, 128, 9, 1000, 1, true, false);
    assert_eq!(q8.kv, 10 * 1024 * 2 * 2 * 68 * 4, "ctx rounds up to a multiple of 32; Q8_0 rows are 68 u32");
}
```
- [ ] **Step 2: Run** `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_kernels batch_slots_policy` → compile error (`unresolved import qwen4_slots`).
- [ ] **Step 3: Implement** `qwen4_slots.rs`, `single_slot_ptrs`, `num_slots`, and the `batch` field (allocation happens in Task 2 inside `finish_open`).
- [ ] **Step 4: Run** both tests and the whole `qwen4_kernels` binary → PASS (no GPU needed).
- [ ] **Step 5: Commit** `feat(cuda,qwen4): slot policy, SlotPtrs and batched arena for GGUF --slots`

### Task 2: Wire the arena and scratch caps into `finish_open`

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`finish_open` (~4450–4800): `slots` parameter threaded from `open_on_device`/`open_tp2`/`open_tp4`/PP entry points as `1`; policy check after `use_host_kv` is resolved; `max_rows`, `max_logit_rows`, `decode_rows`; allocate `BatchArena` when `num_slots > 1`), `pub fn scratch_row_caps(max_rows: usize, slots: usize) -> (usize, usize)`
- Test: `crates/cuda/tests/qwen4_kernels.rs`

**Interfaces:**
- Produces `pub fn scratch_row_caps(max_rows: usize, slots: usize) -> (usize /*max_logit_rows*/, usize /*decode_rows*/) = (max_rows.min(16).max(4).max(slots), 16.max(slots))`; `Qwen4Cuda::open_on_device_with_slots(dev, g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp, slots) -> Result<Self>` (existing `open_on_device` calls it with `1`).

- [ ] **Step 1: Write the failing test:**

```rust
#[test]
fn scratch_row_caps_cover_slots() {
    assert_eq!(cuda::qwen4::scratch_row_caps(2048, 1), (16, 16));
    assert_eq!(cuda::qwen4::scratch_row_caps(4096, 64), (64, 64));
    assert_eq!(cuda::qwen4::scratch_row_caps(16, 32), (32, 32));
}
```
- [ ] **Step 2: Run** → fails (function missing).
- [ ] **Step 3: Implement.** In `finish_open` (note: `Q4Scratch::allocate` at `qwen4.rs:4606` runs *before* `plan_gguf_kv_tier` decides `use_host_kv` at ~4697): validate every non-`use_host_kv` policy flag before `Q4Scratch::allocate`, and re-check `use_host_kv` against the policy right after `plan_gguf_kv_tier`. Then `let n_slots = batch_slots_policy(slots, tp_size, pp_stages, self.moe_stream.is_some() [or the streaming flag used there], use_host_kv, ple_cpu, d_state)?;` then `max_rows = eff_chunk.max(ring_m).max(n_slots)` (replacing `eff_chunk.max(ring_m)`, `qwen4.rs:4551`), `decode_rows = m_cap.max(8).max(n_slots)` passed to `Q4Scratch::allocate`, and inside `Q4Scratch::allocate` `max_logit_rows = max_rows.min(16).max(4).max(slots)` (`2975`), `part_rows` `then`-branch `decode_rows.max(16)` (`2965–2970`, `if/else` kept), `d_row_sample_temps`/`d_row_sample_seeds` = `max_logit_rows * 16` / `max_logit_rows * 8` (`3129–3130`). Allocate `BatchArena` with `gdn_fp16 = env LUNATIC_GDN_FP16_STATE != "0"` after the single-slot arena.
- [ ] **Step 4: Run** `qwen4_kernels` → PASS. On the GB10 host, `perf_qwen4 --pp 4096` with the default `--slots 1` must report the same `VRAM=` GiB as before this task (two-decimal equality).
- [ ] **Step 5: Commit** `feat(cuda,qwen4): allocate the batched arena in finish_open and size scratch for B rows`

### Task 3: `SlotPtrs` plumbing through the layer launch (single-slot behaviour unchanged)

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`launch_block_timed` gains `sp: &SlotPtrs`; replace direct `self.d_gdn_state.ptr()`, `self.d_gdn_conv.ptr()`, `self.d_ple_conv.ptr()`, `self.d_idx_raw.ptr()`, `self.d_idx_pool.ptr()` reads inside it with `sp.*`; the `kv_cache_ptr` parameter stays (callers pass `sp.kv`); replace the three `self.tok_hist.len()` reads at `qwen4.rs:7211, 7264, 7275` with `sp.hist_len`; `launch_trunk_body_dflash` builds `single_slot_ptrs()` once; `launch_mtp_body_at_timed` (`qwen4.rs:8504`) passes `SlotPtrs { kv: mtp_kv.ptr(), ..self.single_slot_ptrs() }`)
- Test: existing `crates/cuda/tests/qsc_parity.rs` (CPU-only parts), `crates/cuda/tests/tp2_qwen4_parity.rs` (GPU)

- [ ] **Step 1: Run** `cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity` → 35 passed (baseline).
- [ ] **Step 2: Implement** the plumbing. Rule: for `slots = 1` every kernel argument is the value it was before (`single_slot_ptrs()` returns today's pointers; `hist_len == self.tok_hist.len()`).
- [ ] **Step 3: Verify** on GB10 with `UD-IQ4_XS`: `perf_qwen4 --gen 256 --parity` reproduces the `24-tok parity` count and text; `--ppl README.md --max-tokens 600` PPL identical to 4 decimals. `qsc_parity` → 35 passed; `tp2_qwen4_parity` TP=1 test passes when a GPU is present.
- [ ] **Step 4: Commit** `refactor(cuda,qwen4): route per-sequence state pointers and history length through SlotPtrs`

### Task 4: `prefill_slot`, `reset_seq_slot`, `prefill_ragged_slots` (greedy)

**Files:**
- Modify: `crates/cuda/src/qwen4.rs`, `crates/cuda/src/qwen4_slots.rs`
- Create: `crates/cuda/tests/common/mod.rs` additions: move `build_toy_qwen4` (and its helpers `put_*`, `pack_q8_0`, `write_gguf`, `TensorDef`) from `tests/tp2_qwen4_parity.rs` into `tests/common/mod.rs` as `pub fn build_toy_qwen4(dir: &Path) -> Result<(PathBuf, PathBuf)>`; `tp2_qwen4_parity.rs` imports it
- Create: `crates/cuda/tests/qwen4_slots_parity.rs`

**Interfaces:**
- Consumes `BatchArena::slot_ptrs/reset_slot/reset_slot_state` (Task 1), `SlotPtrs` (Task 3).
- Produces on `Qwen4Cuda`: `pub fn prefill_slot(&mut self, slot: usize, ids: &[u32]) -> Result<u32>`; `pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()>`; `pub fn prefill_ragged_slots(&mut self, reqs: &[(usize, &[u32], Option<(CudaSampleCfg, u64)>)]) -> Result<Vec<u32>>` (this task: `ensure!` that every sample is `None` or `temp <= 0`; serial; `ensure!(reqs.len() <= n_slots)`); `pub fn slot_ctx_cap(&self) -> usize { self.ctx_cap }`.

- [ ] **Step 1: Write the failing GPU tests** (`qwen4_slots_parity.rs`; open with `open_on_device_with_slots(…, slots = 3, PleModePref::GpuVram, load_mtp = false)`):

```rust
#[test]
fn prefill_slot_matches_single_slot_prefill() -> Result<()> {
    // A = 24 tokens, B = 9 tokens: prefill_slot(0, A) first token == single-slot prefill(A) first token;
    // prefill_slot(2, B) then 4 batched-free single steps on slot 0 via prefill_slot's returned argmax path
    // (use step_m1 on a slots=1 engine as the oracle; here assert only the prefill first tokens and that
    // slot 0's stored hist_len == 24 and slot 2's == 9 through num_slots()/a #[doc(hidden)] slot_pos(slot) accessor).
}

#[test]
fn reset_seq_slot_leaves_other_slots_untouched() -> Result<()> {
    // Prefill A/B/C into slots 0/1/2; reset_seq_slot(1); assert slot_pos(1) == 0 and tok_hist empty;
    // prefill_slot(1, D) first token == single-slot prefill(D) first token.
    // (Decode continuity across slots is asserted in Task 5 once step_batched_slots exists.)
}
```
- [ ] **Step 2: Run** → fails (methods missing).
- [ ] **Step 3: Implement.** `prefill_slot` = the chunked prefill body of `prefill_fast` parameterised by `sp = batch.slot_ptrs(slot, slot_state.pos)` with `row_slot` null, frame `[pos0, 0, 1, 0, 0, 0, 0, 0]` per chunk, `live_slot = 0`, `mrope_delta = 0`, the slot's `tok_hist`, `capture_taps = false, save_replay = false`, MTP/DFlash/BurstEdit/anchor hooks skipped, greedy head on the last row; records `tok_hist` and `pos += ids.len()` for that slot. `reset_seq_slot` = `reset_slot_state` + `reset_slot`. `prefill_ragged_slots` loops. `#[doc(hidden)] pub fn slot_pos(&self, slot: usize) -> usize`.
- [ ] **Step 4: Run** new tests + Task 1/2 unit tests + `qsc_parity` → PASS.
- [ ] **Step 5: Commit** `feat(cuda,qwen4): per-slot prefill, ragged prefill and slot reset`

### Task 5: `BatchRows` mode — `step_batched_slots` (greedy)

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`BatchRows` mode in `launch_block_timed`; `stage_trunk_inputs_batched`; `launch_trunk_body_batched`; `step_batched_slots`; `launch_head_batched` greedy-only for now)
- Modify: `crates/cuda/src/qwen4_slots.rs` (`pub struct BatchRows<'a> { pub slot_ids: &'a [usize], pub row_slot: u64, pub row_pos: u64, pub slot_frame: u64, pub b: usize }`)
- Test: `crates/cuda/tests/qwen4_slots_parity.rs`

**Interfaces:**
- Consumes `prefill_slot` (Task 4), `scratch_row_caps` (Task 2).
- Produces `pub fn step_batched_slots(&mut self, slot_ids: &[usize], toks: &[u32], positions: &[usize], samples: &[Option<(CudaSampleCfg, u64)>]) -> Result<Vec<u32>>` (this task: `ensure!(samples.iter().all(|s| s.is_none() || s.as_ref().unwrap().0.temp <= 0.0))`).
- Scratch additions in `Q4Scratch`: `b_row_slot: DeviceBuffer /*i32[max_m]*/`, `b_row_pos: DeviceBuffer /*i32[max_m]*/`, `b_slot_frame: DeviceBuffer /*u32[max_m * 4]*/ (16 bytes per row: [pos, 0, 1, 0])`.

- [ ] **Step 1: Write the failing GPU tests:**

```rust
#[test]
fn batched_b3_step_matches_three_single_slot_steps() -> Result<()> {
    // Prefill A/B/C (positions 23, 8, 33) into slots 0/1/2 of a slots=3 engine; oracle: three slots=1 engines.
    // 12 steps: got = step_batched_slots([0,1,2], toks, poss, &[None; 3]).
    // Per step: tokens equal unless the oracle's top-2 margin (step_logits) < 1e-2; record flips.
    // Last step: max |logit diff| over the 3 rows < 1e-3 via a #[doc(hidden)] read_rows_logits(m) helper.
}

#[test]
fn batched_mixed_dense_sparse_positions_match_single_slot() -> Result<()> {
    // Toy: top_blk = 4 so dense needs pos <= 18. Slot 0 at pos 5 (dense), slot 1 at pos 900 (sparse), slot 2 at pos 40.
    // Same oracle comparison for 8 steps (slot 0 stays <= 12, n_pool <= 3 <= 4).
}

#[test]
fn step_batched_slots_position_at_ctx_cap_errs() -> Result<()> {
    // positions = [ctx_cap - 1, 3] -> Err containing "ctx"; d_argmax bytes unchanged (read before/after).
}
```
- [ ] **Step 2: Run** → fails (methods missing).
- [ ] **Step 3: Implement.** `stage_trunk_inputs_batched(toks, positions, slot_ids)`: write `tok_ids`, `b_row_slot = slot_ids`, `b_row_pos = positions`, `b_slot_frame` rows, frame `[0,0,1,0,0,0,0,0]`, `d_ple_rows[B * ple_n_heads]` from each slot's `tok_hist` via `full_cfg.ple_row_indices_into`. `launch_trunk_body_batched(b, slot_ids)`: `launch_stage_entry_ex(b, false, true, false)`; per layer `launch_block_timed(.., kv_cache_ptr = arena.kv.ptr(), kv_layer_idx, capture_taps=false, save_replay=false, batch = Some(BatchRows { slot_ids, row_slot: b_row_slot.ptr(), row_pos: b_row_pos.ptr(), slot_frame: b_slot_frame.ptr(), b }), sp = arena.slot_ptrs(0, 0))`. In batched mode inside `launch_block_timed`: GDN → always `q4_gdn_prep_m1` + `q4_gdn_state_norm_gate_m1` with `grid.y = b`, `row_slot`/`row_pos` set, `d_state | 0x20000` iff `sp.gdn_fp16`; QSA → `q4_qsa_prep` with `row_slot`/`row_pos`/`kv_slot_stride = arena.kv_slot_stride`, then for `bi in 0..b`: indexer chain at `m = 1` with frame `slot_frame + bi * 16` bytes, `idx_q + bi * idx_n_head * idx_hd * 4`, `idx_k_in + bi * idx_hd * 4`, `idx_raw`/`idx_pool` from `arena.slot_ptrs(slot_ids[bi], hist)`, `idx_sel + bi * top_blk * 4`, `idx_scores = d_idx_scores`; attention `q4_qsa_decode_gqa*_v3` (or `q4_qsa_attn_splitk_part` + reduce when `gqa_rep > 16`) with `row_slot`/`row_pos`; `w_out`. PLE inside `blk.ple`: gather/`w_key`/`w_val`/`q4_qsc_ple_gate_norm` at `m = b`, then `q4_qsc_ple_conv_add` per row `bi` at `m = 1` with `res_hc`/`gated`/`normed + bi * hc_dim * 4`, `conv_state` from `arena.ple_hist + slot_ids[bi] * hc_dim * ple_hist * 4`, frame `[0, 0, 1, 0]`. Head: `launch_head_batched` (greedy: `launch_hc_mix` per `<= 16`-row slab, then screened argmax per slab into `self.scratch.d_argmax`), never reading `self.dflash`. Then per slot `tok_hist[pos] = tok; pos += 1`; read `d_argmax` rows.
- [ ] **Step 4: Run** the three new tests, `batched_*` from earlier tasks, `qwen4_kernels`, `qsc_parity` → PASS.
- [ ] **Step 5: Commit** `feat(cuda,qwen4): batched B-row trunk step (BatchRows) with per-slot indexer/PLE-conv loops`

### Task 6: Per-row greedy/sampled head slabs; sampled prefill

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`launch_head_batched(b, samples)`; `sample_rows_f32(&self, logits_ptr, rows, cfgs: &[(CudaSampleCfg, u64)]) -> Result<Vec<u32>>` extracted from `sample_logits_rows_gpu` (`qwen4.rs:10660`) — same `ink2_sample_rows_f32` launch, per-row temps/seeds buffers)
- Modify: `crates/cuda/src/qwen4_slots.rs` (shared sampler helper if it needs state)
- Test: `crates/cuda/tests/qwen4_slots_parity.rs`

**Interfaces:**
- Consumes `step_batched_slots` (Task 5), `prefill_slot` (Task 4).
- Produces: `step_batched_slots` honours `samples` (`None`/`temp <= 0` → greedy, else seeded per-row); `prefill_slot(slot, ids, sample: Option<(CudaSampleCfg, u64)>) -> Result<u32>` and `prefill_ragged_slots` honour `Some(cfg)` with `temp > 0` (sample the final prompt row with `sample_rows_f32` after the head projection in `<= 4`-row slabs).

- [ ] **Step 1: Write the failing GPU tests:**

```rust
#[test]
fn batched_mixed_greedy_sampled_rows_match_single_slot() -> Result<()> {
    // B = 3, rows [greedy, T=0.6 seeded 7 (top_k 20, top_p 0.95), greedy], 16 steps.
    // Oracle for the sampled row: a slots=1 engine's per-row sampler on the same logits
    // (sample_rows_f32), not step_m1_sampled (different top-k kernel: 128 vs 256 candidates).
    // Greedy rows: step_m1. Exact match expected when the oracle top-2 margin >= 1e-2.
}

#[test]
fn batched_head_never_writes_dflash_buffers() -> Result<()> {
    // Open with the toy DFlash-2 drafter attached (as tp2_qwen4_parity does when attaching a draft);
    // poison df.d_argmax with 0xA5 via a #[doc(hidden)] accessor, run one B=4 greedy step,
    // assert the drafter buffer is unchanged and the 4 tokens come from self.scratch.d_argmax.
}

#[test]
fn batched_head_slabs_b17_greedy() -> Result<()> {
    // slots = 18 toy engine (ctx 1024): B = 17 greedy rows returns 17 tokens (16 + 1 slab split).
}
```
- [ ] **Step 2: Run** → fails.
- [ ] **Step 3: Implement** per the Global Constraints head-slab rule (all-greedy waves `<= 16`; any sampled row → `<= 4`-row slabs, `<= 16` when `!is_q6kp()`; non-Q6KP/Q8P head → `launch_prequant` + `q4_argmax_stage1/2`); sampled prefill in `prefill_slot`/`prefill_ragged_slots`; drop the Task 5 `ensure!` on samples.
- [ ] **Step 4: Run** new tests + all earlier slot tests + `qsc_parity` → PASS.
- [ ] **Step 5: Commit** `feat(cuda,qwen4): per-row greedy/sampled head slabs and sampled slot prefill`

### Task 7: Engine and `serve` routing

**Files:**
- Modify: `crates/cuda/src/engine.rs` (`open_qwen4_pp_tp_with_slots(…, slots: usize)`; `open_qwen4_pp_tp` keeps its signature and calls it with `1`; `open_qwen4_pp_tp_from_loaded_with_slots` runs `batch_slots_policy` before the TP/PP dispatch so `--tp 2 --slots 4` errors; `CudaEngine` arms for `Qwen4Tp1` on the five methods that lack one: `num_slots` (3132), `batched_sampling_with_draft` (3075 → `runner.num_slots() > 1`), `reset_seq_slot` (4609), `prefill_ragged_slots` (4623), `step_batched_slots` (4645); `slot_ctx_cap` already has an arm (3145); `can_batched_spec*`/`step_batched_spec_slots*` stay on `serve::CudaGraph` where `Self::Engine(_)` already returns `false`/`bail!`)
- Modify: `crates/serve/src/lib.rs` (Qwen4 GGUF open site ~2379: read `LUNATIC_SLOTS` as raw `usize`, error on `0`, pass to `open_qwen4_pp_tp_with_slots`)
- Test: `crates/cuda/tests/qwen4_slots_parity.rs`

- [ ] **Step 1: Write the failing GPU test:**

```rust
#[test]
fn qwen4_tp1_engine_exposes_slots() -> Result<()> {
    // CudaEngine::open_qwen4_pp_tp_with_slots(toy, …, slots = 4): num_slots() == 4, slot_ctx_cap() == ctx;
    // open_qwen4_pp_tp(toy) (default): num_slots() == 1;
    // open_qwen4_pp_tp_with_slots(toy, …, tp_size = 2, slots = 4) when >= 2 GPUs, else assert the
    // policy error directly via batch_slots_policy(4, 2, 1, …).
    // prefill_ragged_slots(&[(0, A, None), (1, B, None)]) returns two tokens equal to two slots=1 engine prefills.
}
```
- [ ] **Step 2: Run** → fails.
- [ ] **Step 3: Implement**; `cargo check --locked --no-default-features --features cuda --workspace` and the macOS/Metal check `cargo check --locked --features metal --workspace` must pass.
- [ ] **Step 4: Run** the test → PASS. Serve smoke on GB10: `serve <UD-IQ4_XS> --slots 4 --ctx 8192` + 4 concurrent `/v1/completions` (`temperature: 0`, `max_tokens: 128`) → 4 streams, batched responses carry `x-lunatic-prefix-reason: disabled`.
- [ ] **Step 5: Commit** `feat(serve,cuda): route Qwen4 GGUF --slots N to the batched engine`

### Task 8: `info` / `probe` / `catalog` / budget lockstep (CUDA targets only)

**Files:**
- Modify: `crates/cli/src/budget.rs` (pure-Rust `qwen4_batched_arena_bytes` mirroring Task 1's formula; Qwen4 GGUF CUDA estimate adds it for `slots > 1`; fix `kv_q8` at ~444 to mirror `default_qwen4_kv_q8` (`ctx > 131_072`-style rule for `>= 80 GiB` cards) so `--ctx 32768 --slots 8` on GB10 is not underestimated ~2.6 GiB)
- Modify: `crates/cli/src/catalog.rs` (`estimate_mem_gib` two-arena branch for `qwen4exp` CUDA `TP=1` rows, `batches_slots_on` includes the CUDA targets, `state_bytes_per_slot` for `qwen4-35b-a3b`)
- Modify: `crates/cli/src/probe.rs` (`evaluate_fit` skips CUDA `qwen4exp` rows with `slots > 64` or `tp > 1` or `StreamingMoe` via the existing `continue` pattern at ~284–292)
- Modify: `crates/cli/src/main.rs` (`info` path at ~650–770 passes `--slots` into the estimate)
- Test: unit tests inside `budget.rs`, `catalog.rs`, `probe.rs`

- [ ] **Step 1: Write the failing tests** (CPU-only; package name is `lunatic-local`): `budget`: `estimate(qwen4 gguf, ctx 32768, slots 8) - estimate(slots 1) == qwen4_batched_arena_bytes(..).total`, plus `#[cfg(feature = "cuda")] fn budget_arena_matches_cuda() { assert_eq!(qwen4_batched_arena_bytes(..), cuda::qwen4_slots::batched_arena_bytes(..) field-wise) }`; `catalog`: the `qwen4-35b-a3b` CUDA rows include the slot cap and two-arena estimate; `probe`: CUDA `qwen4exp` with `--slots 65` yields no `Fits` row (asserted by omission, like `probe.rs:2138`).
- [ ] **Step 2: Run** `cargo test --locked -p lunatic-local` → new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `cargo test --locked -p lunatic-local` (default features, no `cuda`) → PASS; `cargo test --locked --no-default-features --features cuda -p lunatic-local budget_arena` → PASS. On GB10: `lunatic-local info <UD-IQ4_XS> --ctx 32768 --slots 8` total within 10% of the `serve --slots 8` VRAM line.
- [ ] **Step 5: Commit** `feat(cli): budget/catalog/probe awareness of Qwen4 GGUF CUDA --slots`

### Task 9: On-hardware verification and docs

**Files:**
- Modify: `recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md` (new §4c "GGUF `--slots`"), `docs/BENCHMARKS.md` (GB10 Qwen4 section), `AGENTS.md` (`--slots 1..=64` on Qwen4 GGUF CUDA `TP=1`, limits, FP16 batched state, sampled-without-drafter batching rule)

- [ ] **Step 1:** On `sparky2` with `UD-IQ4_XS` (decode check also on `Q8_0`), run spec Verification 1–7b and record: two identical prompts match count over 256 tokens (`--slots 2`; default FP16 state and `LUNATIC_GDN_FP16_STATE=0`), interleaved-prompt isolation (4K vs 20 tokens), cancellation of one slot mid-stream, `--slots 1` regression (`perf_qwen4 --parity`, `--long-test 12000`, PPL identical), aggregate throughput at `C = 1, 2, 4, 8, 16` (128-token greedy requests, 3 interleaved rounds), `info` vs `serve` VRAM, sampled-only `--no-draft --slots 4` check.
- [ ] **Step 2:** Write the numbers and policy notes into the three docs.
- [ ] **Step 3: Commit** `docs(qwen4): GGUF --slots batched decode on DGX Spark GB10`
- [ ] **Step 4:** `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_kernels --test qsc_parity --test qwen4_slots_parity --test tp2_qwen4_parity -- --test-threads=1` → all PASS; push the branch and open the PR.
