# Qwen4 GGUF CUDA `--slots N` Batched Decode Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `lunatic-local serve <qwen4 gguf> --slots N` decodes up to `N` concurrent requests in one batched trunk pass on CUDA `TP=1`, reusing the GGUF kernels' existing per-row `row_slot`/`row_pos` addressing, with no kernel changes.

**Architecture:** A batched arena (`[slots]`-strided KV, GDN state, conv, indexer, PLE history) is allocated next to the untouched single-slot arena. `prefill_slot` runs the existing prefill through per-slot pointers; `step_batched_slots` stages `B` rows with `row_slot`/`row_pos` and runs the trunk in a new `BatchRows` mode of `launch_block_timed` that forces the per-row GDN/QSA kernels, loops the sparse-indexer and PLE-conv kernels per slot, and slabs the LM head. `serve` routes `Qwen4Tp1` to the new methods; its scheduler is unchanged.

**Tech Stack:** Rust (`crates/cuda`, `crates/serve`, `crates/cli`), CUDA kernels already compiled for `sm_121a` (`crates/cuda/cu/qwen4_ops.cu`), `anyhow::Result`, `cargo test --no-default-features --features cuda`.

**Spec:** `docs/superpowers/specs/2026-12-28-qwen4-gguf-cuda-multislot-design.md`

## Global Constraints

- Single-slot (`--slots 1`) behaviour, numerics and speed must be unchanged: every existing test that passes before must pass after, and `perf_qwen4 --parity` / `--long-test 12000` / `--ppl README.md --max-tokens 600` outputs on `UD-IQ4_XS` must match pre-change (PPL identical to 4 decimals).
- No CUDA kernel (`.cu`) changes in this plan.
- `row_slot[m] = slot` (no rollback ring for batched slots); GDN state, conv state and KV arenas all use the `[slots]` stride; KV covers `n_qsa_trunk` layers only.
- Batched GDN state is FP16 unless `LUNATIC_GDN_FP16_STATE=0`; the flag travels with the arena in `SlotPtrs.gdn_fp16`, not read from `self.gdn_fp16` inside the layer launch.
- Batched steps force `q4_gdn_prep_m1` + `q4_gdn_state_norm_gate_m1` (`grid.y = B`), `q4_qsa_decode_gqa*_v3` / `q4_qsa_attn_splitk_part`, never `q4_gdn_state_step_256`, `dense_tc`/`sparse_tc`, `LUNATIC_QSA_ATTN_V3=0`, or any `_tree`/`replay` kernel; the frame is staged fresh per step as `[0, 0, 1, 0, 0, 0, 0, 0]`.
- Load errors (not clamps) for `slots > 1` with `tp_size > 1`, `pp_stages > 1`, active MoE streaming, `--host-kv`, a non-`VramSharded` PLE store, `d_state != 128`, or `slots > 64`.
- Every GPU test skips with `eprintln!("skipping …: no CUDA GPU")` when `cuda::runtime::has_cuda_gpu()` is false (pattern: `crates/cuda/tests/qsc_parity.rs:336`). GPU tests need a CUDA GPU to actually run; CI does not have one.
- Head/sampling slabs: greedy `Q6KP`/`Q8P` screened argmax in `<= 16`-row slabs; sampled full-logit projection in `<= 4`-row slabs; `d_logits`, `d_am_vals`, `d_am_idxs`, `d_argmax`, `d_row_sample_temps`, `d_row_sample_seeds` sized for `max(16, slots)` rows; `d_part_o`/`d_part_ml` sized with `decode_rows = max(16, slots)`.
- Batched rows report `x-lunatic-prefix-reason: disabled` and `cached_tokens = 0` (existing scheduler behaviour for batched rows; no new code).
- Each task ends with a commit on the feature branch `feat/qwen4-gguf-cuda-slots`.

## Review Focus

- `--slots 64` with `--chunk 16` (small chunk, many slots): must load and batch; `max_rows = max(chunk, slots)` must be used for every `[max_m, …]` scratch buffer — tested in Task 2 (`scratch_row_caps`).
- A batch where one slot's position is already at `ctx - 1`: the step must `ensure!`-fail before launching anything, not wrap or write past the KV arena — tested in Task 4 (`step_batched_slots_position_at_ctx_cap_errs`).
- Two slots at very different positions (one in dense-attention range `< top_blk * 4`, one sparse) in one batch: the per-row attention kernels must handle the mix (`n_pool` per row) — tested in Task 4 (`batched_mixed_dense_sparse_positions_match_single_slot`).
- `reset_seq_slot(1)` while slots 0 and 2 keep decoding: slots 0 and 2 must be bit-identical to an uninterrupted run — tested in Task 5 (`reset_seq_slot_leaves_other_slots_untouched`).
- Greedy and seeded-sampled rows in the same batch: each row's token must equal the single-slot result for its own config — tested in Task 6 (`batched_mixed_greedy_sampled_rows_match_single_slot`).

---

### Task 1: Slot policy, `SlotPtrs`, batched arena allocation

**Files:**
- Create: `crates/cuda/src/qwen4_slots.rs` (batched arena, `SlotPtrs`, policy)
- Modify: `crates/cuda/src/qwen4.rs` (field `batch: Option<BatchArena>` on `Qwen4Cuda`, `pub fn num_slots(&self) -> usize`, `open_on_device_with_slots`)
- Modify: `crates/cuda/src/lib.rs` (`pub mod qwen4_slots;`)
- Test: `crates/cuda/tests/qwen4_kernels.rs`

**Interfaces:**
- Produces in `qwen4_slots.rs`:
  - `pub struct SlotPtrs { pub kv: u64, pub kv_slot_stride: u32, pub gdn_state: u64, pub gdn_conv: u64, pub ple_hist: u64, pub idx_raw: u64, pub idx_pool: u64, pub gdn_fp16: bool }`
  - `pub fn batch_slots_policy(slots: usize, tp_size: usize, pp_stages: usize, moe_stream: bool, host_kv: bool, ple_vram: bool, d_state: usize) -> Result<usize>` (returns the accepted slot count; errors name the offending flag)
  - `pub fn batched_arena_bytes(cfg: &Qwen4CudaConfig, ctx: usize, slots: usize, kv_q8: bool, gdn_fp16: bool) -> BatchArenaBytes { kv, gdn_state, gdn_conv, idx_raw, idx_pool, ple_hist, total }` (all `usize` bytes; `kv = slots * n_qsa_trunk * ctx * 2 * n_kv * head_u32 * 4`, `head_u32 = 68 if kv_q8 else 128`; GDN state `slots * n_gdn * n_v_heads * 128 * 128 * (2 if gdn_fp16 else 4)`; conv `slots * n_gdn * conv_dim * 3 * 4`; indexer pool `slots * n_qsa_trunk * (ctx / 4) * (idx_hd / 2) * 4`; raw ring `slots * n_qsa_trunk * IDX_RAW_RING * (idx_hd / 2) * 4`; PLE `slots * hc_dim * ple_hist * 4`)
  - `pub struct BatchArena { pub n_slots: usize, pub kv: DeviceBuffer, pub gdn_state: DeviceBuffer, pub gdn_conv: DeviceBuffer, pub idx_raw: DeviceBuffer, pub idx_pool: DeviceBuffer, pub ple_hist: DeviceBuffer, pub slots: Vec<SlotState>, pub gdn_fp16: bool }` with `pub fn slot_ptrs(&self, slot: usize, cfg: &Qwen4CudaConfig) -> SlotPtrs` and `pub fn reset_slot(&self, slot: usize, stream: &Stream) -> Result<()>` (zeroes that slot's bytes only: `cuda::runtime::memset` on each arena's slot range).
  - `Qwen4Cuda::pub fn open_on_device_with_slots(dev, g, sc, ctx_len, chunk, batch_m, ple_path, ple_pref, load_mtp, slots) -> Result<Self>`; existing `open_on_device` calls it with `slots = 1`.

- [ ] **Step 1: Write the failing tests** in `crates/cuda/tests/qwen4_kernels.rs`:

```rust
#[test]
fn batch_slots_policy_accepts_and_rejects() {
    use cuda::qwen4_slots::batch_slots_policy;
    assert_eq!(batch_slots_policy(8, 1, 1, false, false, true, 128).unwrap(), 8);
    assert_eq!(batch_slots_policy(1, 1, 1, false, false, false, 128).unwrap(), 1, "slots=1 never needs the batched arena");
    let e = batch_slots_policy(8, 2, 1, false, false, true, 128).unwrap_err().to_string();
    assert!(e.contains("--tp"), "{e}");
    assert!(batch_slots_policy(8, 1, 2, false, false, true, 128).unwrap_err().to_string().contains("--pp"));
    assert!(batch_slots_policy(8, 1, 1, true, false, true, 128).unwrap_err().to_string().contains("moe-stream"));
    assert!(batch_slots_policy(8, 1, 1, false, true, true, 128).unwrap_err().to_string().contains("--host-kv"));
    assert!(batch_slots_policy(8, 1, 1, false, false, false, 128).unwrap_err().to_string().contains("PLE"));
    assert!(batch_slots_policy(8, 1, 1, false, false, true, 64).unwrap_err().to_string().contains("d_state"));
    assert!(batch_slots_policy(65, 1, 1, false, false, true, 128).unwrap_err().to_string().contains("--slots 65"));
}

#[test]
fn batched_arena_bytes_matches_kernel_strides() {
    use cuda::qwen4_slots::batched_arena_bytes;
    // Shapes from the real checkpoint: 10 QSA layers, 2 KV heads, hd 256, 30 GDN layers,
    // 32 v-heads, d_state 128, conv_dim 8192, hc_dim 8192, idx_hd 128, ple_hist 3.
    let b = batched_arena_bytes(&toy_cfg(), 1024, 4, false, true);
    assert_eq!(b.kv, 4 * 10 * 1024 * 2 * 2 * 128 * 4);
    assert_eq!(b.gdn_state, 4 * 30 * 32 * 128 * 128 * 2);
    assert_eq!(b.idx_pool, 4 * 10 * 256 * 64 * 4);
}
```
  (`toy_cfg()` is the `Qwen4CudaConfig` builder already used by the chunk-policy tests in this file; if none exists, add `fn toy_cfg() -> Qwen4CudaConfig` next to them with those values.)

- [ ] **Step 2: Run** `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_kernels batch_slots_policy` → compile error (`unresolved import qwen4_slots`).
- [ ] **Step 3: Implement** `qwen4_slots.rs` (policy, `batched_arena_bytes`, `BatchArena::allocate(ctx, cfg, ctx_len, slots, kv_q8, gdn_fp16) -> Result<Self>`, `slot_ptrs`, `reset_slot`) and `open_on_device_with_slots` in `qwen4.rs`: when the policy returns `> 1`, allocate `BatchArena` after the existing arena, `gdn_fp16 = env LUNATIC_GDN_FP16_STATE != "0"`; `pub fn num_slots(&self) -> usize { self.batch.as_ref().map_or(1, |b| b.n_slots) }`; `pub fn slot_ctx_cap(&self) -> usize { self.ctx_cap }`. `IDX_RAW_RING` is the kernel constant already imported by `qwen4.rs` for `d_idx_raw` sizing (`qwen4.rs:~4600`); export it from `qwen4_slots.rs` as a `pub const` with the same value and a `const` assertion in `Q4Scratch::allocate` that both agree.
- [ ] **Step 4: Run** the two tests → PASS. Run `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_kernels` → all PASS (no GPU needed for these).
- [ ] **Step 5: Commit** `feat(cuda,qwen4): slot policy and batched arena for GGUF --slots`

### Task 2: Scratch row caps for `B`

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`Q4Scratch::allocate` call in `open_on_device_with_slots`; `pub fn scratch_row_caps(max_rows: usize, slots: usize) -> (usize /*max_logit_rows*/, usize /*decode_rows*/)` free function near `default_qsa_split_k`)
- Test: `crates/cuda/tests/qwen4_kernels.rs`

**Interfaces:**
- Produces `pub fn scratch_row_caps(max_rows: usize, slots: usize) -> (usize, usize)` = `(max_rows.min(16).max(4).max(slots), 16.max(slots))`.

- [ ] **Step 1: Write the failing test:**

```rust
#[test]
fn scratch_row_caps_cover_slots() {
    assert_eq!(cuda::qwen4::scratch_row_caps(2048, 1), (16, 16));
    assert_eq!(cuda::qwen4::scratch_row_caps(4096, 64), (64, 64));
    assert_eq!(cuda::qwen4::scratch_row_caps(16, 32), (32, 32), "slots above chunk still get B rows");
}
```
- [ ] **Step 2: Run** → fails (`scratch_row_caps` not found).
- [ ] **Step 3: Implement**: add the function; in `open_on_device_with_slots` compute `max_rows = eff_chunk.max(batch_m).max(slots)` and pass `(max_logit_rows, decode_rows) = scratch_row_caps(max_rows, slots)` so `d_logits`, `d_am_vals`, `d_am_idxs`, `d_argmax`, `d_row_sample_temps`, `d_row_sample_seeds` use `max_logit_rows` (replacing the inline `max_rows.min(16).max(4)` at `qwen4.rs:2975`) and `part_rows = decode_rows` (replacing `decode_rows.max(16)` at `qwen4.rs:2964–2970`). With `slots = 1` both expressions must evaluate exactly as today.
- [ ] **Step 4: Run** the test and `cargo test … --test qwen4_kernels` → PASS. `vram_used_bytes()` for `slots = 1` unchanged (assert in the existing `tp1_and_tp4_qwen4_vramsharded…` test still passes when a GPU is present).
- [ ] **Step 5: Commit** `feat(cuda,qwen4): size head/sampling and split-K scratch for B batched rows`

### Task 3: `SlotPtrs` plumbing through the layer launch (single-slot behaviour unchanged)

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`launch_block_timed` and `launch_trunk_body_dflash`: take `sp: &SlotPtrs`; replace direct `self.d_gdn_state.ptr()`, `self.d_gdn_conv.ptr()`, `self.d_ple_conv.ptr()`, `self.d_kv_cache.ptr()`, `self.d_idx_raw.ptr()`, `self.d_idx_pool.ptr()` reads inside the layer launch with `sp.*`; the single-slot path builds `SlotPtrs` once in `launch_trunk_body_dflash` from its own buffers)
- Test: existing `crates/cuda/tests/tp2_qwen4_parity.rs::tp1_and_tp4_qwen4_vramsharded_mtp_prefix_cache_and_sampling_match` (GPU), `crates/cuda/tests/qsc_parity.rs` (no GPU needed)

**Interfaces:**
- Consumes `qwen4_slots::SlotPtrs` (Task 1).
- Produces `Qwen4Cuda::fn single_slot_ptrs(&self) -> SlotPtrs` (private) used by every existing caller of `launch_block_timed`.

- [ ] **Step 1: Run** the existing suites to record the baseline: `cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity` → 35 passed.
- [ ] **Step 2: Implement** the plumbing. Rule: no kernel argument value changes for `slots = 1`; every pointer the single-slot path passes today is what `single_slot_ptrs()` returns.
- [ ] **Step 3: Build + run**: `cargo build --release --locked --no-default-features --features cuda --bin perf_qwen4` then on the GB10 host `perf_qwen4 --model <UD-IQ4_XS> --ctx 32768 --gen 256 --parity` and `--ppl README.md --max-tokens 600` must reproduce the pre-change outputs (same `24-tok parity` count and text; PPL 4 digits identical). Run `--test qsc_parity` → 35 passed; run `tp2_qwen4_parity` TP=1/TP=4 test when GPUs allow.
- [ ] **Step 4: Commit** `refactor(cuda,qwen4): route per-sequence state pointers through SlotPtrs`

### Task 4: `BatchRows` mode — batched trunk step on pre-filled slots

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`launch_block_timed` gains `batch: Option<BatchRows>`; new `fn stage_trunk_inputs_batched(&mut self, toks: &[u32], positions: &[usize], slots: &[usize]) -> Result<()>`; new `fn launch_trunk_body_batched(&self, b: usize) -> Result<()>`; `pub fn step_batched_slots(&mut self, slot_ids, toks, positions, samples: &[Option<(CudaSampleCfg, u64)>]) -> Result<Vec<u32>>` — sampling deferred to Task 6, this task returns greedy argmax for all rows)
- Modify: `crates/cuda/src/qwen4_slots.rs` (`pub struct BatchRows { pub row_slot: u64, pub row_pos: u64, pub b: usize }`)
- Test: `crates/cuda/tests/qwen4_slots_parity.rs` (new; reuses `build_toy_qwen4` — move it to `crates/cuda/tests/common/mod.rs` as `pub fn build_toy_qwen4` so both test binaries share it)

**Interfaces:**
- Consumes `SlotPtrs`, `BatchArena::slot_ptrs`, `reset_slot` (Task 1).
- Produces `step_batched_slots(&mut self, slot_ids: &[usize], toks: &[u32], positions: &[usize], samples: &[Option<(CudaSampleCfg, u64)>]) -> Result<Vec<u32>>` (this task: `ensure!(samples.iter().all(Option::is_none))`); `pub fn reset_seq_slot(&mut self, slot: usize) -> Result<()>`.
- Scratch additions in `Q4Scratch`: `b_row_slot: DeviceBuffer /*i32[max_m]*/`, `b_row_pos: DeviceBuffer /*i32[max_m]*/`, `b_slot_frame: DeviceBuffer /*u32[max_m * 16]*/`.

- [ ] **Step 1: Write the failing GPU tests** (`qwen4_slots_parity.rs`), each opening the toy checkpoint with `open_on_device_with_slots(..., slots = 3)`, no MTP:

```rust
#[test]
fn batched_b3_step_matches_three_single_slot_steps() -> Result<()> {
    // Prefill prompt A into slot 0, B into slot 1, C into slot 2 (positions 20, 7, 33).
    // For 12 decode steps: got = step_batched_slots([0,1,2], toks, poss, &[None;3]);
    // want: three separate Qwen4Cuda::open_on_device (slots=1) runs of step_m1 on the same prompts.
    // Assert per step: greedy tokens equal unless the single-slot run's top-2 logit margin < 1e-2
    // (read via step_logits); max |logit diff| < 1e-3 on the final-step rows.
}

#[test]
fn batched_mixed_dense_sparse_positions_match_single_slot() -> Result<()> {
    // Toy ctx 1024, top_blk * 4 < 1024: slot 0 at pos 900 (sparse), slot 1 at pos 30 (dense).
    // Same comparison as above for 8 steps.
}

#[test]
fn step_batched_slots_position_at_ctx_cap_errs() -> Result<()> {
    // positions = [ctx_cap - 1, 3] -> Err containing "ctx"; nothing launched (argmax scratch unchanged).
}
```
- [ ] **Step 2: Run** `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_slots_parity` on the GB10 host → compile errors (`step_batched_slots` not found).
- [ ] **Step 3: Implement.** `stage_trunk_inputs_batched`: write `tok_ids`, `b_row_slot = slot_ids`, `b_row_pos = positions`, `b_slot_frame = [positions[i], 0, 1, 0]` per row, frame `[0,0,1,0,0,0,0,0]`; `launch_trunk_body_batched(b)`: `launch_stage_entry_ex(b, false, true, false)` for embeddings, then per layer `launch_block_timed(.., batch: Some(BatchRows { row_slot: b_row_slot.ptr(), row_pos: b_row_pos.ptr(), b }), sp: batch.slot_ptrs(..) — in batched mode: GDN always `q4_gdn_prep_m1` + `q4_gdn_state_norm_gate_m1` with `[.., b, 1]` grids and `row_slot`/`row_pos` set and `d_state | 0x20000` iff `sp.gdn_fp16`; QSA: `q4_qsa_prep` with `row_slot`/`row_pos`/`kv_slot_stride`, then for `bi in 0..b` the indexer chain at `m = 1` with frame `b_slot_frame + bi * 16`, `idx_q + bi * idx_n_head * idx_hd`, `idx_k_in + bi * idx_hd`, `idx_raw`/`idx_pool` at `sp`, `idx_sel + bi * top_blk`, then `q4_qsa_decode_gqa*_v3` (or `q4_qsa_attn_splitk_part` + reduce when `gqa_rep > 16`), `w_out`; PLE inside `blk.ple`: gather/`w_key`/`w_val`/`q4_qsc_ple_gate_norm` at `m = b`, `q4_qsc_ple_conv_add` per row `bi` at `m = 1` with `bi * hc_dim` offsets and frame `[0, 0, 1, 0]`; `d_ple_rows` from each slot's `tok_hist` via `full_cfg.ple_row_indices_into`; head: `launch_output_head(b, …)` with greedy argmax for all rows this task. Then `tok_hist[slot][pos] = tok`, `pos += 1`, read `d_argmax` rows.
- [ ] **Step 4: Run** the three new tests on the GB10 host → PASS. Re-run `qwen4_kernels` and `qsc_parity` → PASS.
- [ ] **Step 5: Commit** `feat(cuda,qwen4): batched B-row trunk step (BatchRows) with per-slot indexer/PLE-conv launches`

### Task 5: `prefill_slot` and `reset_seq_slot`

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`pub fn prefill_slot(&mut self, slot: usize, ids: &[u32]) -> Result<u32>`; `pub fn prefill_ragged_slots(&mut self, reqs: &[(usize, &[u32], Option<(CudaSampleCfg, u64)>)]) -> Result<Vec<u32>>` — greedy `Some(cfg)` with `temp <= 0` or `None` accepted this task; sampling in Task 6; `reset_seq_slot` zeroes `SlotState { pos, tok_hist }` and calls `BatchArena::reset_slot`)
- Test: `crates/cuda/tests/qwen4_slots_parity.rs`

**Interfaces:**
- Consumes `BatchArena::slot_ptrs/reset_slot`, `SlotPtrs` plumbing (Tasks 1, 3).
- Produces: `prefill_slot`, `prefill_ragged_slots(reqs) -> Result<Vec<u32>>` (serial, one `prefill_slot` per request; `ensure!(reqs.len() <= n_slots)`), `reset_seq_slot(slot)`.

- [ ] **Step 1: Write the failing GPU tests:**

```rust
#[test]
fn prefill_slot_matches_single_slot_prefill() -> Result<()> {
    // slots=3 engine: prefill_slot(0, A) first token == single-slot prefill(A) first token,
    // and prefill_slot(2, B) does not change slot 0's next 4 decode tokens vs the single-slot run.
}

#[test]
fn reset_seq_slot_leaves_other_slots_untouched() -> Result<()> {
    // Three slots mid-decode; reset_seq_slot(1); slots 0 and 2 continue 6 steps identical to
    // an uninterrupted run; slot 1 after reset + prefill_slot(1, D) equals a fresh single-slot run of D.
}
```
- [ ] **Step 2: Run** → fails (methods missing).
- [ ] **Step 3: Implement.** `prefill_slot` = the existing chunked prefill (`prefill_fast` body) with `sp = batch.slot_ptrs(slot)`, `row_slot` null, frame `[pos0, 0, 1, 0, 0, 0, 0, 0]` per chunk, `live_slot = 0`, `mrope_delta = 0`, the slot's `tok_hist`, MTP/DFlash/BurstEdit/anchor hooks skipped, head greedy argmax on the last row.
- [ ] **Step 4: Run** new + earlier slot tests → PASS; `qsc_parity` → PASS.
- [ ] **Step 5: Commit** `feat(cuda,qwen4): per-slot prefill and slot reset`

### Task 6: Per-row head and sampling slabs

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`fn launch_head_batched(&self, b: usize, samples: &[Option<(CudaSampleCfg, u64)>]) -> Result<Vec<u32>>`; lift the row-independent sampler pieces of `sample_logits_rows_gpu`/`sample_logits_rows_per_row` (Qwen35 pattern, `crates/cuda/src/qwen35.rs:4442`) into a `fn sample_rows_f32(&self, logits_ptr, rows, cfgs) -> Result<Vec<u32>>` shared helper in `qwen4_slots.rs`)
- Test: `crates/cuda/tests/qwen4_slots_parity.rs`

**Interfaces:**
- Consumes `step_batched_slots` (Task 4), `scratch_row_caps` (Task 2).
- Produces: `step_batched_slots` honours `samples`: `None` or `temp <= 0` → greedy; `Some(cfg)` with `temp > 0` → seeded per-row sampling.

- [ ] **Step 1: Write the failing GPU test:**

```rust
#[test]
fn batched_mixed_greedy_sampled_rows_match_single_slot() -> Result<()> {
    // B = 3: rows [greedy, T=0.6 seeded 7 with top_k 20 top_p 0.95, greedy].
    // Compare each row's 16 tokens against single-slot runs: step_m1 for greedy,
    // step_m1_sampled(.., cfg, seed) for the sampled row (exact match expected for the same seed
    // when the top-2 margin >= 1e-2; otherwise record and allow the flip).
}

#[test]
fn batched_head_slabs_b17_greedy() -> Result<()> {
    // slots = 18 toy engine (small ctx): B = 17 greedy rows still returns 17 tokens (exercises
    // the <= 16-row screened-argmax slab split).
}
```
- [ ] **Step 2: Run** → fails (`samples` not honoured / slab missing).
- [ ] **Step 3: Implement** `launch_head_batched`: greedy rows through `launch_q6kp_screened_argmax`/`launch_q8p_screened_argmax` in `<= 16`-row slabs (`m` = rows in the slab, rows gathered contiguously), sampled rows through the head projection in `<= 4`-row slabs and the shared `sample_rows_f32` with per-row `CudaSampleCfg` + seed; remove the `ensure!(samples.iter().all(Option::is_none))` from Task 4.
- [ ] **Step 4: Run** → PASS; `qsc_parity` → PASS.
- [ ] **Step 5: Commit** `feat(cuda,qwen4): per-row greedy/sampled head slabs for batched steps`

### Task 7: Engine and `serve` routing

**Files:**
- Modify: `crates/cuda/src/engine.rs` (`open_qwen4_pp_tp_with_slots(…, slots: usize)`; `open_qwen4_pp_tp` delegates with `1`; `CudaEngine` arms for `Qwen4Tp1`: `num_slots`, `slot_ctx_cap`, `reset_seq_slot`, `prefill_ragged_slots`, `step_batched_slots`, `can_batched_spec`/`can_batched_spec_with_samples` → `false`, `step_batched_spec_slots*` → `bail!`, `batched_sampling_with_draft()` → `true`)
- Modify: `crates/serve/src/lib.rs` (`is_qwen4` open site ~2379 reads `LUNATIC_SLOTS` like `hf_num_slots()` and passes it)
- Test: `crates/cuda/tests/qwen4_slots_parity.rs` (engine-level), `cargo check` of the workspace with `--features cuda`

**Interfaces:**
- Consumes all engine methods from Tasks 4–6.
- Produces: `CudaEngine::Qwen4Tp1 { runner }` advertising `num_slots() == LUNATIC_SLOTS` (clamped `1..=64` by `batch_slots_policy`), with the same `CudaEngine` method surface the HF variant has.

- [ ] **Step 1: Write the failing GPU test:**

```rust
#[test]
fn qwen4_tp1_engine_exposes_slots() -> Result<()> {
    // LUNATIC_SLOTS=4 (set via std::env::set_var in the test before opening; restore after):
    // CudaEngine::open_qwen4_pp_tp(toy) .num_slots() == 4 and slot_ctx_cap() == ctx;
    // reset_seq_slot(3) and prefill_ragged_slots(&[(0, A, None), (1, B, None)]) return two tokens
    // equal to two single-slot engine prefills.
}
```
- [ ] **Step 2: Run** → fails (arms missing / `num_slots() == 1`).
- [ ] **Step 3: Implement** the arms and the `LUNATIC_SLOTS` read. `cargo check --locked --no-default-features --features cuda --workspace` must pass; `cargo check --locked --features metal --workspace` (or the repo's macOS check) must still pass since `serve` compiles on all targets.
- [ ] **Step 4: Run** the test → PASS. Serve smoke on GB10: `serve <UD-IQ4_XS> --slots 4 --ctx 8192` + 4 concurrent `/v1/completions` (`temperature: 0`, `max_tokens: 128`) → 4 streams, response headers `x-lunatic-prefix-reason: disabled`.
- [ ] **Step 5: Commit** `feat(serve,cuda): route Qwen4 GGUF --slots N to the batched engine`

### Task 8: `info` / `probe` / `catalog` / budget lockstep

**Files:**
- Modify: `crates/cli/src/budget.rs` (Qwen4 GGUF CUDA estimate adds `batched_arena_bytes` for `slots > 1`), `crates/cli/src/catalog.rs` (`batches_slots_on` for `qwen4exp` CUDA targets, `state_bytes_per_slot`, `--slots 1..=64`), `crates/cli/src/probe.rs` (slot cap for `qwen4exp`), `crates/cli/src/lib.rs` (`info <gguf> --slots N` path)
- Test: existing unit tests in `budget.rs`/`catalog.rs`/`probe.rs` (extend)

**Interfaces:**
- Consumes `cuda::qwen4_slots::batched_arena_bytes` and `batch_slots_policy` (Task 1).

- [ ] **Step 1: Write failing unit tests** in each file's test module: `budget`: `estimate(qwen4 gguf, ctx 32768, slots 8) - estimate(slots 1) == batched_arena_bytes(..).total` (± 0); `catalog`: the `qwen4exp` CUDA row lists `slots: "1..=64"`; `probe`: `--slots 65` on `qwen4exp` is `Fits: false` with a reason mentioning `--slots 65`.
- [ ] **Step 2: Run** `cargo test --locked -p cli` → the new tests fail.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** `cargo test --locked -p cli` → PASS. On GB10: `lunatic-local info <UD-IQ4_XS> --ctx 32768 --slots 8` total within 10% of the `serve --slots 8` VRAM line (Verification #7 of the spec).
- [ ] **Step 5: Commit** `feat(cli): budget/catalog/probe awareness of Qwen4 GGUF CUDA --slots`

### Task 9: On-hardware verification and docs

**Files:**
- Modify: `recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md` (new §4c "GGUF `--slots`"), `docs/BENCHMARKS.md` (GB10 Qwen4 section), `AGENTS.md` (`--slots 1..=64` on Qwen4 GGUF CUDA `TP=1`, limits, FP16 batched state, sampled-without-drafter batching rule)

- [ ] **Step 1:** On `sparky2` with `UD-IQ4_XS` (and `Q8_0` decode check), run spec Verification 1–7b and record: two identical prompts match count (`--slots 2`, 256 tokens, default FP16 state and with `LUNATIC_GDN_FP16_STATE=0`), interleaved-prompt isolation, cancellation of one slot mid-stream, `--slots 1` regression (`perf_qwen4 --parity`, `--long-test 12000`, PPL identical), aggregate throughput at `C = 1, 2, 4, 8, 16` (128-token greedy requests, 3 interleaved rounds), `info` vs `serve` VRAM, sampled-only `--no-draft` check.
- [ ] **Step 2:** Write the numbers and the policy notes into the three docs.
- [ ] **Step 3: Commit** `docs(qwen4): GGUF --slots batched decode on DGX Spark GB10`
- [ ] **Step 4:** `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_kernels --test qsc_parity --test qwen4_slots_parity --test tp2_qwen4_parity -- --test-threads=1` → all PASS; push the branch and open the PR.
