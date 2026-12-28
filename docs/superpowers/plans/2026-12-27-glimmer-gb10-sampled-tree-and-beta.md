# Glimmer GB10 Sampled Tree & Calibrated Edge Scoring Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable zero-sync depth-seeded `T > 0` DFlash-2 tree verification (single-slot and multi-slot) and configurable `beta0`/`beta_deep`/`gamma` edge calibration for `GlimmerCuda` on GB10 (`sm_121a`).

**Architecture:** Extend `gl_df2_transitions` and `gl_df2_selector_tree*` in `crates/cuda/cu/glimmer_ops.cu` with `beta0`/`beta_deep`/`log_gamma` without changing `GlimmerDf2Args` size, add a 1-CTA `gl_fill_tree_sample_seeds` kernel that maps `d_frame` / `d_row_tree_masks` ancestor bitmasks to logical-depth RNG seeds on GPU, and wire single-slot and multi-slot `T > 0` tree verification in `crates/cuda/src/glimmer.rs` onto the existing `AllLogitsScaled` + `ink2_sample_rows_f32` + tree KV compaction pipeline.

**Tech Stack:** Rust (`crates/cuda`), CUDA C++ (`sm_121a`/`sm_120a`/`sm_86`, zero `cuBLAS`).

**Spec:** `docs/superpowers/specs/2026-12-27-glimmer-gb10-sampled-tree-and-beta-design.md`

## Global Constraints
- `static_assert(sizeof(GlimmerDf2Args) == 112)` must remain unchanged.
- Zero `ptxas` stack spills across all `crates/cuda/cu/*.cu` on `-arch=sm_121a`.
- Run all GPU tests on GB10 with `-- --test-threads=1`.
- Preserve `T = 0` greedy bit-exact parity and `TP = 2` linear-chain fallback.

## Review Focus
1. **Explicit `beta0 = 0.0` or `beta_deep = 0.0`:** must NOT fall back to `1.0`; gated by magic sentinel `frame[7] == 0x54524545u` (single-slot) and `i4 != 0` (batched).
2. **64-node `uint64_t` tree mask (`frame[2] == 2`):** `gl_fill_tree_sample_seeds` must use `__popcll` on `(const uint64_t*)(frame + 4)` (not `uint32_t` `frame + 3`) when `frame[2] == 2`.
3. **Seeded replay across multiple tree rounds:** `start_out_idx` is `emitted.len()`; depth `0` uses `start_out_idx`, depth `d` uses `start_out_idx + d`, matching `step_sampled_gpu` token-for-token across multi-round generations.
4. **Mixed greedy + sampled multi-slot batches:** `temp <= 0.0` rows in `ink2_sample_rows_f32` must still produce exact greedy tokens while `temp > 0.0` rows match single-slot seeded `step_sampled_gpu` / linear sampled parity.
5. **Single-slot `T > 0` `d_frame` preservation:** `enqueue_verify_tree_logits_scaled_tp1` must NOT overwrite `d_frame` with `[pos0, m, 0, 0]`, and `enqueue_verify_logits_scaled_tp1` must keep zeroing `frame[2] = 0` for linear chains.

---

### Task 1: Calibrated Edge Scaling (`beta0`, `beta_deep`, `gamma`) in CUDA Kernels & `GlimmerDFlash2Cuda`

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/glimmer_dflash2.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces: `LUNATIC_GLIMMER_TREE_BETA0`, `LUNATIC_GLIMMER_TREE_BETA_DEEP`, `LUNATIC_GLIMMER_TREE_GAMMA` read by `GlimmerDFlash2Cuda` and passed to `gl_df2_transitions` / `gl_df2_selector_tree` / `gl_df2_selector_tree_batched`; new `gl_fill_tree_sample_seeds` kernel exported in `glimmer_ops.cu`.

- [ ] **Step 1: Update `gl_df2_transitions`, `gl_df2_selector_tree`, `gl_df2_selector_tree_batched`, and add `gl_fill_tree_sample_seeds` in `crates/cuda/cu/glimmer_ops.cu`**
  - `gl_df2_transitions`: read `beta0`/`beta_deep` from `frame[4..6]` when `block_w == 0 && frame[7] == 0x54524545u`, or from `a.f0`/`a.f1` when `block_w > 0 && a.i4 != 0`, else `1.0f`; scale `dot *= (step == 0) ? beta0 : beta_deep`.
  - `gl_df2_selector_tree`: read `log_gamma = (frame[7] == 0x54524545u) ? __uint_as_float(frame[6]) : a.f1` (`0.0f` when unset); `s_cutoff = path_score[node] - __logf(mass) + log_gamma`.
  - `gl_df2_selector_tree_batched`: read `log_gamma = a.f1`; `s_cutoff = path_score[node] - __logf(mass) + log_gamma`.
  - `gl_fill_tree_sample_seeds`: `p0 = frame_or_masks`, `p1 = depth_seeds (const uint64_t*)`, `p2 = out_seeds (uint64_t*)`, `i0 = m_or_b`, `i1 = verify_w (0 for single-slot d_frame, >0 for batched u32 masks)`.
- [ ] **Step 2: Wire `tree_calibration_params()` in `crates/cuda/src/glimmer_dflash2.rs`**
  - Parse `LUNATIC_GLIMMER_TREE_BETA0` (default `1.0`, clamp `0.0..=10.0`), `LUNATIC_GLIMMER_TREE_BETA_DEEP` (default `1.0`, clamp `0.0..=10.0`), `LUNATIC_GLIMMER_TREE_GAMMA` (default `1.0`, clamp `0.1..=1.0`).
  - Write `[cur_pos, anchor, cur_pos, tree_temp.to_bits(), beta0.to_bits(), beta_deep.to_bits(), gamma.ln().to_bits(), 0x54524545u32]` to `d_frame` in `enqueue_propose_tree_block_with_temp` and `propose_tree_block`; pass `f0/f1/i4` to `gl_df2_transitions` and `f1` to `gl_df2_selector_tree_batched` in `enqueue_propose_tree_batch`.
  - Ensure non-tree `enqueue_propose_block` / `propose_block` writes `0u32` at `d_frame[7]` so Viterbi never picks up stale tree beta values!
- [ ] **Step 3: Check `0` `ptxas` spills on `-arch=sm_121a` and compile**
  - Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity --no-run` + `nvcc -arch=sm_121a ... -Xptxas=-v` spill check on `glimmer_ops.cu`.

---

### Task 2: Single-Slot `T > 0` Depth-Seeded Tree Verification in `GlimmerCuda`

**Files:**
- Modify: `crates/cuda/src/glimmer.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Consumes: `gl_fill_tree_sample_seeds` from Task 1.
- Produces: `GlimmerCuda::enqueue_verify_tree_logits_scaled_tp1`, `GlimmerCuda::enqueue_sample_tree_logits_rows_gpu`, `d_tree_depth_seeds` in `GlimmerScratch`, `graph_verify32_logits` & `graph_verify64_logits` in `GlimmerCuda`.

- [ ] **Step 1: Add `glimmer_tree16_tree32_tree64_sampled_and_beta_parity` test in `crates/cuda/tests/glimmer_cuda_parity.rs`**
  - Verify `T = 0.6` seeded (`seed = 42`) Tree-16, Tree-32, and Tree-64 match plain non-spec `step_sampled_gpu` token-for-token across 24 tokens (on Blackwell `cross_m_bit_exact()`), and verify `LUNATIC_GLIMMER_TREE_BETA0=0.5`, `LUNATIC_GLIMMER_TREE_BETA_DEEP=0.5`, `LUNATIC_GLIMMER_TREE_GAMMA=0.9`, and `BETA0=0.0` all preserve exact seeded parity (and `BETA0=0.0` does not degenerate to `1.0`).
- [ ] **Step 2: Run the new test to confirm failure before implementation**
  - Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity glimmer_tree16_tree32_tree64_sampled_and_beta_parity -- --test-threads=1`
- [ ] **Step 3: Implement single-slot `T > 0` tree verification in `crates/cuda/src/glimmer.rs`**
  - Allocate `d_tree_depth_seeds` (`GLIMMER_MAX_SLOTS * 16 * 8` bytes) in `GlimmerScratch`.
  - Add `graph_verify32_logits`, `graph_verify64_logits`, `verify32_logits_warmed`, `verify64_logits_warmed` and `enqueue_verify_tree_logits_scaled_tp1(pos0, tree_m)` (does NOT overwrite `d_frame`).
  - Add `enqueue_sample_tree_logits_rows_gpu(m, cfg, base_seed, start_out_idx)`: uploads `params[0..m]` + `depth_seeds[0..16]`, launches `gl_fill_tree_sample_seeds` reading `self.scratch.d_frame.ptr()`, then launches `ink2_sample_rows_f32`.
  - Update `use_tree` in `generate_stream` to `(greedy || self.tp.is_none()) && want_nd == 15 && rem_ctx >= 16 && want_tree > 0`.
  - In the `!greedy && self.tp.is_none()` verification branch, when `tree_round` is true, run `enqueue_verify_tree_logits_scaled_tp1` + `enqueue_sample_tree_logits_rows_gpu` + `read_sampled_ids_gpu` + `df2.read_proposed_tree`, walk `tree_parents` identically to greedy tree walk, set `tree_path = Some((path, n))`, and reuse `compact_tree_path` + `df2.commit_taps`.
- [ ] **Step 4: Run `glimmer_cuda_parity` to verify PASS**
  - Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity -- --test-threads=1`

---

### Task 3: Multi-Slot `T > 0` Batched Tree Verification & Parity Tests

**Files:**
- Modify: `crates/cuda/src/glimmer.rs`
- Test: `crates/cuda/tests/glimmer_multislot_parity.rs`

**Interfaces:**
- Consumes: `gl_fill_tree_sample_seeds` (batched mode `i1 = verify_w > 0`) and `d_tree_depth_seeds`.

- [ ] **Step 1: Update & extend `crates/cuda/tests/glimmer_multislot_parity.rs`**
  - Update `glimmer_multislot_batched_tree_mixed_greedy_and_sampled_falls_back_cleanly` -> `glimmer_multislot_batched_tree_sampled_and_mixed_parity` checking that both pure-sampled (`T = 0.7`) and mixed greedy+sampled multi-slot batches use batched tree (`last_batch_spec_used_tree() == true`) and match single-slot greedy/seeded outputs token-for-token on Blackwell across multiple rounds (including KV compaction).
- [ ] **Step 2: Run the updated test to confirm failure before implementation**
  - Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_multislot_parity glimmer_multislot_batched_tree -- --test-threads=1`
- [ ] **Step 3: Enable multi-slot `T > 0` batched trees in `crates/cuda/src/glimmer.rs`**
  - Lift `|| !all_greedy` from `select_batched_tree_v`; when `!all_greedy`, cap `cap_v = cap_v.min(16)` (keeping `[B * verify_w, vocab]` `d_logits` within `head_rows_cap` and GB10 memory bandwidth).
  - Add `sample_batched_tree_rows_gpu(b, verify_w, samples, row_tree_masks_ptr)` that uploads `params[0..b*verify_w]` and `depth_seeds[0..b*16]` (using `inkling_sample_seed(base_seed.wrapping_add((d as u64).wrapping_mul(SPEC_SEED_STEP)), 0)`), runs `gl_fill_tree_sample_seeds` (`i0 = b, i1 = verify_w`), runs `ink2_sample_rows_f32`, and reads `total_m` sampled token IDs.
  - Call `sample_batched_tree_rows_gpu` in `step_batched_spec_slots_with_samples` when `!all_greedy && use_batch_tree`.
- [ ] **Step 4: Run full verification suite & GB10 synthetic micro-benchmark**
  - Run `glimmer_multislot_parity`, `glimmer_cuda_parity`, `0` `ptxas` spills check across `crates/cuda/cu/*.cu`, and a micro-benchmark comparing `T > 0` linear vs tree throughput & round time on GB10.
  - Commit cleanly.
