# Muse Glimmer 1.5 Physical-Ceiling Round 2 (`8`-Warp SMEM `W4A4`, Coalesced `M <= 64`, `64`-Node `uint64_t` Tree, Slim `DFlash-2`, `M = 33..255` TTFT & `.qsc` `_m32_tc`) on NVIDIA DGX Spark (`GB10`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate the remaining `~11 ms/round` kernel overhead and `33..255` short-prompt TTFT cliff on Muse Glimmer 1.5 30B (`muse-glimmer`) on NVIDIA DGX Spark (`GB10`, `sm_121a`) while pushing candidate branch coverage to `64`-node `uint64_t` GPU trees (`64`-token `BurstEdit`) on `NVFP4` and `32`-node Swap-AB `_m32_tc` trees on `.qsc` quantizations.

**Architecture:** Add an 8-warp (`BN = 128`) SMEM-staged + `q_nxt`-pipelined `W4A4` kernel (`qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120`) and two-pass coalesced `float4` SMEM epilogues across `1 <= M <= 127` for `Sm::Sm121a` (paired with `QscLinear::nvfp4_rep_needs_q8` and `MXFP8` at `M >= 128`, plus `.qsc` `qsc_gemm_imma32_*_m32_tc`), fuse per-CTA two-stage greedy argmax onto `NVFP4` `w_output` (`0` `[M, 202048]` `d_logits` DRAM write/re-read), extend `gl_df2_selector_tree` + target tree attention (`frame[2] == 2` `uint64_t` ancestor bitmasks) to `64` zero-sync GPU nodes, and pack `DFlash-2`'s `225 MB` BF16 conv/selector helper projections to `Q8_0` with fused `gl_df2_dyn_conv2_nvfp4_sm120` on `Sm::Sm121a`.

**Tech Stack:** Rust (`edition = 2021`), zero-`cuBLAS`/zero-`NCCL` CUDA Driver API (`dlopen("libcuda.so.1")`), `nvcc` `sm_121a` / `sm_120a` / `sm_86` cubins (`crates/cuda`).

**Spec:** `docs/superpowers/specs/2026-12-23-gb10-glimmer-round2-design.md`

## Global Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` linkage (`dlopen("libcuda.so.1")` only).
- `0` `ptxas` stack spills (`0 bytes stack frame, 0 spill stores, 0 spill loads`) across **all** compiled `.cu` entry kernels on `-arch=sm_121a`.
- `PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` must pass cleanly.
- All GPU unit and integration tests on integrated `GB10` (`sparky1`, 2 hardware compute queues) must run with `-- --test-threads=1`.
- Target `GlimmerCuda` verification math must remain 100% lossless relative to Round 1 (`W4A16` on target attention & `w_output`, `W4A4` on QAT-trained target FFN, exact monotonic argmax tie-breaking by lowest token ID).
- Do not modify Metal (`.metal`) or Vulkan (`.comp`) shaders, and keep discrete `Sm::Sm120a` / `Sm::Sm86` GEMM crossovers and drafter defaults strictly isolated so RTX 5090 / RTX PRO 6000 / RTX 3090 behavior cannot regress.
- Every speculative sub-lever (`64`-node vs `32`-node tree, `.qsc` `32`-node vs `16`-node tree, `Q8_0` draft conv/selector, `W4A4` draft shortlist head) must prove a net wall-clock `tok/s` gain in 3-trial fresh-process A/B runs on `sparky1` while passing `16/16`, `32/32` & `64/64` `--gpu-parity` and `24/24` `scripts/glimmer_quality.py`.

## Review Focus

1. **`Sm::Sm120a` vs `Sm::Sm121a` `need_q8` mismatch reading uninitialized `d_xn_q8` on `33 <= M <= 255`:** Both `GlimmerCuda::launch_trunk_body_ex` and `GlimmerDFlash2Cuda::launch_commit_body` must compute `need_q8` through `QscLinear::nvfp4_rep_needs_q8(kernels.sm, m)` (`false` for all `m` on `Sm::Sm121a`; `(33..256).contains(&m)` on `Sm::Sm120a`) **and** pass `0` (not `d_xn_q8.ptr()`) for `x_q8` / `x_ds` whenever `!need_q8` (pinned in Task 1 & Task 2).
2. **SMEM aliasing / race between `s_x` K-loop double buffer and two-pass `16`-row `float4` epilogue (`17 <= m_tile <= 32`):** Reinterpreting `s_x_fp4` / `s_x_f16` as `float s_ep[16][132]` requires a `__syncthreads()` **before** pass 0 writes, a `__syncthreads()` between pass 0 reads and pass 1 writes (`m_tile > 16`), and tail-column guarding when `cta_n128 + 128 > a.n` or `(a.n & 3) != 0` (pinned in Task 1).
3. **8-byte alignment & shift UB on `64`-bit tree ancestor masks (`frame[2] == 2`, `tree_nodes = 33..=64`):** `frame + 4` (`16`-byte offset from 256-byte-aligned `d_frame` slot) must be 8-byte aligned before casting to `const uint64_t*`, `1ULL << child` must use `64`-bit `1ULL` (never `1u << child`, which is UB for `child >= 32`!), and `d_part_o` / `d_part_ml` must accommodate `64 * GLIMMER_MAX_SPLIT_K = 6,144` partial rows (pinned in Task 2).
4. **Fused two-stage greedy `w_output` argmax tie-breaking & `unpadded_n` / `Split-K > 1` safety:** Padded rows (`col >= a.unpadded_n` when `a.unpadded_n > 0`, or `col >= a.n`) must never win argmax (even when all valid logits are negative!), ties must pick the **lowest** vocab token ID (`val > best_val || (val == best_val && idx < best_idx)`), and `sk > 1` or non-`NVFP4` heads must fall back cleanly to `Q6KP`/`Q8P` or `gl_logit_softcap_argmax` (pinned in Task 2).
5. **`Q6KP` vs `Q8P` `df2_w_output` skip when `TP = 2` shards vocab:** Skipping duplicate `df2_w_output` for `Q8P` (`-1.34 GiB` on `Q8_0`) is only valid when `local.n == 1` (`!local.can_shard_vocab(cfg)`); when `local.can_shard_vocab(cfg) && want_df2_unpacked`, rank 0's `w_output` only holds `vocab / 2` rows so full `df2_w_output` is still required (pinned in Task 2).

---

### File Map

- `crates/cuda/cu/qsc_gemm_imma.cu` — Add 8-warp SMEM-staged + `q_nxt`-pipelined `qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120`, extend `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` & `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` coalesced `float4` epilogues to `m_tile <= 32`, add fused per-CTA greedy argmax mode (`qsc_gemm_nvfp4_w4a16_argmax_part_sm120` or `base_mode == 5`), and instantiate `qsc_gemm_imma32_coal_m_impl<FMT, 32>` (`_m32_tc`, `0` spills on `sm_121a`).
- `crates/cuda/src/qsc_cuda.rs` — Add `QscLinear::nvfp4_rep_needs_q8(sm: Sm, m: usize) -> bool`, dispatch `qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120` & `M < 128` `W4A16` / `M >= 128` `MXFP8`+`128×128` `W4A4` on `Sm::Sm121a` ( ensuring `d_splitk` check handles `m < 128`), add `QscLinear::launch_nvfp4_w4a16_greedy_argmax`, and dispatch `_m32_tc` for `17 <= m <= 32` across `.qsc` formats.
- `crates/cuda/cu/glimmer_ops.cu` — Support `frame[2] == 2` (`uint64_t` ancestor masks at `frame + 4`, `tree_nodes <= 64`, `4`-edge/thread `1,024`-edge frontier in `gl_df2_selector_tree`, `__popcll` in `gl_qk_norm_rope_kv`, `64`-bit mask check across `gx <= 4` in `gl_attn_gqa16_tc_part_m16` & `gl_attn_gqa16_tc_part`), add `gl_argmax_stage2` (`<= 2048` parts -> `out_ids[m]`), and add fused `gl_df2_dyn_conv2_nvfp4_sm120`.
- `crates/cuda/src/glimmer.rs` — Raise `GLIMMER_MAX_VERIFY_M` / `GLIMMER_MAX_BURST_M` to `64` (`GLIMMER_FRAME_SLOT_BYTES = 1024`, `runtime_burst_cap()`), wire `QscLinear::nvfp4_rep_needs_q8` (passing `0` when `!need_q8`), wire fused `NVFP4` `w_output` greedy argmax, add `graph_verify64` & `64`-node zero-sync tree support (`LUNATIC_GLIMMER_TREE=0|16|32|48|64`), and drop `|| w_output.is_q8p()` from single-GPU `df2_w_output`.
- `crates/cuda/src/glimmer_dflash2.rs` — Wire `nvfp4_rep_needs_q8`, support `propose64_tree_graph` & `tree_nodes <= 64` (`[u32; 64]` parents), pack `BF16` `conv_proj`/`selector_hidden` to `Q8_0` on `Sm::Sm121a` (`!LUNATIC_DF2_BF16_CONV`), fuse `gl_df2_dyn_conv2_nvfp4_sm120`, and add `Sm::Sm121a` `W4A4` shortlist head dispatch (`!LUNATIC_DF2_HEAD_W4A16`).
- `crates/serve/src/lib.rs` & `crates/serve/src/decisions.rs` — Route `Q = 1` `/v1/decisions` & `/v1/systemone` through `eval_logits_batch` on `CudaGraph::Glimmer` so single-question decisions preserve warm chat Global KV.
- `crates/cli/src/bin/perf_glimmer.rs` — Add `64/64` `verify_block_check_n` check to `--gpu-parity`.
- `crates/cuda/tests/qsc_parity.rs` & `crates/cuda/tests/glimmer_cuda_parity.rs` — Add GPU parity tests for Tasks 1–3.
- `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`, `README.md` — Update with Round-2 live `sparky1` A/B & benchmark results and fix the `.lunatic-glimmer-dflash2-v1` / `162.1` doc nits.

---

### Task 1: 8-Warp SMEM-Staged `W4A4` (`smallm128`), Coalesced `float4` `M <= 64` `W4A4`/`W4A16`, `Sm::Sm121a` `M = 128` Crossover & `.qsc` `BM = 32` Swap-AB (`_m32_tc`)

**Files:**
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu`
- Modify: `crates/cuda/src/qsc_cuda.rs`
- Test: `crates/cuda/tests/qsc_parity.rs`

**Interfaces:**
- Produces:
  - `QscLinear::nvfp4_rep_needs_q8(sm: Sm, m: usize) -> bool`
  - CUDA entry kernels: `qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120` and `qsc_gemm_imma32_{iq4xs,q4k,q5k,q6k,q8,iq4nl,q5_0,q4_0,q5_1,iq1s,iq1m,iq2xxs,iq2xs,iq2s,iq3xxs,iq3s,q2k,q3k}_m32_tc`

- [ ] **Step 1: Write failing GPU parity tests in `crates/cuda/tests/qsc_parity.rs`**

Add two GPU tests to `crates/cuda/tests/qsc_parity.rs`:
1. `qsc_nvfp4_smallm128_w4a4_and_w4a16_m1_to_192_parity`:
   - Test repacked `Canonical::Nvfp4` `QscLinear` (`rows = 384` and non-multiple-of-128 `rows = 320`, `cols = 256`, `tensor_scale = Some(0.03125)`) across `m in [1, 7, 16, 17, 24, 32, 48, 64, 96, 128, 192]` for both `allow_w4a4_sm120 = true` (`W4A4`) and `allow_w4a4_sm120 = false` (`W4A16` / `MXFP8`), passing `x_q8_ptr = 0, x_ds_ptr = 0` when `!QscLinear::nvfp4_rep_needs_q8(sm, m)` (proving zero stale `x_q8` read across `m = 33..255` on `Sm::Sm121a`!), asserting cosine similarity `>= 0.995` (`W4A4`) and `>= 0.9999` (`W4A16` / `MXFP8`) against CPU dequantized reference, plus checking `nvfp4_rep_needs_q8(Sm::Sm121a, 68) == false` and `nvfp4_rep_needs_q8(Sm::Sm120a, 68) == true`.
2. `qsc_imma32_m32_tc_swap_ab_matches_m1_across_quants`:
   - Test `m in [17, 24, 32]` on `Canonical::{Q4K, Iq4Xs, Q8, Iq2Xxs, Iq2S, Q6K}` (`rows = 256`, `cols = 256`), asserting max abs diff `< 1e-3` between `_m32_tc` (`m = 17..32`) and sequential `M = 1` `launch_prequant_ex` row-by-row outputs.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity qsc_nvfp4_smallm128 -- --test-threads=1`
Expected: FAIL (`QscLinear::nvfp4_rep_needs_q8` does not exist).

- [ ] **Step 3: Implement `qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120`, coalesced `m_tile <= 32` `W4A4`/`W4A16` epilogues, `Sm::Sm121a` `M = 128` crossover & `_m32_tc`**

1. **`crates/cuda/cu/qsc_gemm_imma.cu`:**
   - Implement `qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120` (`__launch_bounds__(256, 2)`, `grid = [ceil(N / 128), ceil(M / 32), split_k]`): `8` warps (`128` N-rows/CTA), double-buffered `s_x_fp4[2][32][32]` (`uint2`) + `s_x_sf[2][32][8]` (`uint32_t`), `q_cur`/`q_nxt` + `sfa_cur`/`sfa_nxt` prefetching, up to `4` `OMMA.SF.16864` per `K=64`, and a two-pass `16`-row SMEM coalesced `float4` epilogue (`__syncthreads()` before pass 0 and between pass 0 and pass 1, reinterpreting `s_x_fp4` as `float (*s_ep)[132]` when `base_mode == 1 && (a.n & 3) == 0 && cta_n128 + 128 <= a.n`, else scalar tail store).
   - Also extend `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` (`s_ep4` two `16`-row passes) and `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` (reinterpreting `s_x_f16` as `float (*s_ep16)[132]` across two `16`-row passes `r0 = 0, 16`) so `m_tile = 17..=32` always uses coalesced `float4` writes.
   - Instantiate `qsc_gemm_imma32_coal_m_impl<FMT, 32>` (`qsc_gemm_imma32_{iq4xs,q4k,q5k,q6k,q8,iq4nl,q5_0,q4_0,q5_1,iq1s,iq1m,iq2xxs,iq2xs,iq2s,iq3xxs,iq3s,q2k,q3k}_m32_tc`, using `LF_LB_SM121(128, 4, 2)` or register-safe bounds so `ptxas -v` on `-arch=sm_121a` has `0` spills!).
2. **`crates/cuda/src/qsc_cuda.rs`:**
   - Add `pub fn nvfp4_rep_needs_q8(sm: Sm, m: usize) -> bool` returning `false` when `sm == Sm::Sm121a` and `(33..256).contains(&m)` when `sm != Sm::Sm121a` (assuming `sm.has_nvfp4_hw()`; `true` if `!sm.has_nvfp4_hw()` or `LUNATIC_NO_W4A16_SM120` / `LUNATIC_NO_MXFP8_SM120` / `LUNATIC_NO_SM120_NVFP4`).
   - On `Sm::Sm121a` (`w4a16_max_m = 127`, `mxfp8_min_m = 128`, `w4a4_small_max_m = 127`):
     - In `nvfp4_w4a4_prequant_layout` & `launch_prequant_w4a4`: dispatch `qsc_gemm_nvfp4_w4a4_rep_smallm128_sm120` (`grid = [gn128, gm32, sk]`, wave-aware `gn128` Split-K) for `1 <= m <= w4a4_small_max_m` on `Sm::Sm121a` (retaining `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` for `m <= 16` on `>= 128`-SM `Sm::Sm120a`, and `smallm128` for `17 <= m <= 32`), and `qsc_gemm_imma32_nvfp4_w4a4_rep_128x128_sm120` for `m > w4a4_small_max_m`.
     - Dispatch `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` with `grid = [gn128, (m as u32).div_ceil(32), sk]` for `1 <= m <= w4a16_max_m`, and `MXFP8` for `m >= mxfp8_min_m`.
   - In `.qsc` coalesced small-M dispatch (`17 <= m <= 32`, `LUNATIC_COAL_TC_M16 != 0`): dispatch `qsc_gemm_imma32_*_m32_tc`.

- [ ] **Step 4: Verify `0` `ptxas` spills on `sm_121a` and run `qsc_parity`**

Run:
```bash
nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I target/release/build/cuda*/out -Xptxas=-v crates/cuda/cu/qsc_gemm_imma.cu -o /tmp/qsc_gemm_imma.cubin 2>&1 | grep -E "spill stores" | grep -v "0 bytes spill stores" || echo "ZERO_SPILLS_OK"
cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity -- --test-threads=1
```
Expected: `ZERO_SPILLS_OK` and all `qsc_parity` tests PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/qsc_gemm_imma.cu crates/cuda/src/qsc_cuda.rs crates/cuda/tests/qsc_parity.rs
git commit -m "perf(cuda,qsc): 8-warp SMEM W4A4 smallm128, coalesced M<=32 float4, Sm121a M=128 TTFT & .qsc _m32_tc"
```

---

### Task 2: Fused Two-Stage `NVFP4` `w_output` Greedy Argmax, Zero-Sync `64`-Node `uint64_t` GPU Tree (`frame[2] == 2`), `64`-Token `BurstEdit` & Round-1 Polish

**Files:**
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu`, `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/qsc_cuda.rs`, `crates/cuda/src/glimmer.rs`, `crates/cuda/src/glimmer_dflash2.rs`
- Modify: `crates/serve/src/lib.rs`, `crates/serve/src/decisions.rs`
- Modify: `crates/cli/src/bin/perf_glimmer.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Consumes: `QscLinear::nvfp4_rep_needs_q8` from Task 1.
- Produces:
  - `QscLinear::launch_nvfp4_w4a16_greedy_argmax(&self, kernels: &Kernels, stream: &Stream, x_bf16_ptr: u64, m: usize, part_vals_ptr: u64, part_idxs_ptr: u64, out_ids_ptr: u64) -> Result<bool>`
  - `GLIMMER_MAX_VERIFY_M = 64`, `GLIMMER_MAX_BURST_M = 64`, `GlimmerCuda::runtime_burst_cap(&self) -> usize`
  - `LUNATIC_GLIMMER_TREE=0|1|16|32|48|64` (`frame[2] == 2` `uint64_t` ancestor masks for `tree_nodes > 32`)
  - `Engine::prefers_ephemeral_single_decision_batch(&self) -> bool` (`crates/serve/src/lib.rs`)

- [ ] **Step 1: Write failing GPU tests in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add two GPU tests to `crates/cuda/tests/glimmer_cuda_parity.rs`:
1. `glimmer_tree64_uint64_bitmask_fused_nvfp4_argmax_and_short_pf_parity`:
   - On a synthetic `NVFP4` `muse-glimmer` + `dflash` model (`vocab = 2048`), test:
     - `verify_block_check_n` at **`64` tokens** (`64/64` exact match vs `64` sequential `step_m1` calls, exercising fused per-CTA `NVFP4` `w_output` greedy argmax with all-negative logits & tie-breaking!).
     - Short-prompt `eval_logits` at `m = 68` and `m = 140` tokens (`33..255` `Sm::Sm121a` `need_q8 == false` path!) matching sequential `step_logits` within `< 5e-2` (`argmax` identical).
     - `LUNATIC_GLIMMER_TREE=64` 24-token greedy generation (constructing a synthetic decoy frontier placing the accepted branch at physical tree indices **`>= 33`** so `1ULL << child` bits `32..63` and `__popcll` are exercised!) matching `M = 1` `24/24` + post-compaction follow-up `step_m1`.
2. `glimmer_q8p_skips_duplicate_df2_w_output_and_single_q_decision_preserves_chat_kv`:
   - Assert that on a `TP = 1` `Canonical::Q8` (`Q8P`) `output.weight` model with `DFlash-2` attached, `eng.lm_head_is_q8p() == true`, `eng.shortlist_len() == Some(512)`, and `eng.has_duplicate_df2_w_output() == false` (whereas `Canonical::Q6K` `Q6KP` has `has_duplicate_df2_w_output() == true`).
   - Assert that priming a warm `32`-token chat prefix (`ephemeral = false`), calling `eval_logits_batch(&decision_pfx, &[&[11, 12]])` (`Q = 1` single-question path!), and then calling `restore_prefix_or_reset(&chat_follow)` preserves the full `32`-token warm chat hit (`hit == 32`).

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity glimmer_tree64 -- --test-threads=1`
Expected: FAIL (`verify_block_check_n` rejects `64 > 32` and `has_duplicate_df2_w_output` missing).

- [ ] **Step 3: Implement fused two-stage `NVFP4` `w_output` greedy argmax, `64`-node `uint64_t` GPU tree (`frame[2] == 2`), `runtime_burst_cap`, `need_q8` zero-ptr safety & Round-1 polish**

1. **Fused Two-Stage `NVFP4` Greedy Argmax (`qsc_gemm_imma.cu`, `glimmer_ops.cu`, `qsc_cuda.rs`, `glimmer.rs`):**
   - In `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` (when `base_mode == 5 && split_k == 1`, where `a.out` points to `part_vals [m, gn128]` and `a.bias` / `a.x_q8_ds` points to `part_idxs [m, gn128]`): reduce each row `mr in 0..m_tile` across the CTA's `128` columns in SMEM (`val = acc * tsc` for `col < valid_n`, `-FLT_MAX` out-of-bounds, lowest `col` wins ties!) and write `1` `(float, uint32_t)` pair per `(m_base + mr, blockIdx.x)`.
   - Add `gl_argmax_stage2` in `glimmer_ops.cu` (`grid = [m, 1, 1], block = [256, 1, 1]`): reduces `num_parts` (`gn128 <= 4096`) `(part_vals, part_idxs)` pairs into `out_ids[m]` (lowest ID wins ties; `LastArgmax` passes `m_rows = 1` at row `m - 1`).
   - Size `d_arg_vals` and `d_arg_idxs` in `GlimmerScratch` for `burst_cap * vocab.div_ceil(128).max(GLIMMER_HEAD_PARTS) * 4` (`~512 KiB` at `M = 64, vocab = 202,048`), and dispatch `launch_nvfp4_w4a16_greedy_argmax` for `LastArgmax` (`1` row) and `VerifyArgmaxAll` (`m <= 64` rows) whenever `self.tp.is_none() && self.weights.w_output.nvfp4_rep_sm120 && self.cfg.logit_scale > 0.0 && self.cfg.final_logit_softcapping >= 0.0 && !env_flag("LUNATIC_NO_FUSED_NVFP4_ARGMAX")`.
2. **`64`-Node `uint64_t` Zero-Sync GPU Tree & `M <= 64` Scratch/Burst (`glimmer_ops.cu`, `glimmer.rs`, `glimmer_dflash2.rs`, `perf_glimmer.rs`):**
   - Set `GLIMMER_MAX_VERIFY_M = 64`, `GLIMMER_MAX_BURST_M = 64`, `GLIMMER_FRAME_SLOT_BYTES = 1024`, `GLIMMER_PART_ROWS_CAP = 6144` (`>= 64 * 96`); chunk `Q6KP`/`Q8P` screened argmax in `<= 16`-row slices up to `64` rows; extend `d_sample_*` arrays in `GlimmerScratch` to `64`.
   - Add `GlimmerCuda::runtime_burst_cap(&self) -> usize` returning `64` on `Sm::Sm121a` when `trunk_nvfp4_rep && self.tp.is_none()`, else `32` (`LUNATIC_GLIMMER_BURST_M` override clamped `2..=64`).
   - Update `need_q8` in `GlimmerCuda::launch_trunk_body_ex` and `GlimmerDFlash2Cuda::launch_commit_body` to call `QscLinear::nvfp4_rep_needs_q8(self.kernels.sm, m)` and pass `0` (not `self.scratch.d_*_q8.ptr()`) into every `launch_prequant_w4a4` call whenever `!need_q8`.
   - In `glimmer_ops.cu`:
     - `gl_df2_selector_tree`: hold `float frontier0, frontier1, frontier2, frontier3` (`1,024` edges = `64` parents × `16` children), `__shared__ uint64_t anc_mask[64]`, `__shared__ uint32_t depth[64]`, `__shared__ float path_score[64]`, `__shared__ uint8_t pred_col[64]`; when `tree_nodes <= 32`, write `out_frame = [pos0, tree_nodes, 1, (uint32_t)anc_mask[0..tree_nodes]]`; when `tree_nodes > 32` (`33..=64`), write `out_frame[0] = pos0, out_frame[1] = tree_nodes, out_frame[2] = 2, out_frame[3] = 0` and `((uint64_t*)(out_frame + 4))[i] = anc_mask[i]` using `1ULL << child`!
     - `gl_qk_norm_rope_kv`, `gl_attn_gqa16_tc_part_m16`, and `gl_attn_gqa16_tc_part`: handle `a.frame[2] == 2` (`const uint64_t* masks64 = (const uint64_t*)(a.frame + 4);`, `__popcll(masks64[tok]) - 1`, `((q_mask64 >> (uint32_t)rel) & 1ULL) != 0` across `gx = 1..=4`).
   - Add `propose64_tree_graph` (`[u32; 64]` parents), `graph_verify64`, `LUNATIC_GLIMMER_TREE=0|1|16|32|48|64`, and `64/64` check in `perf_glimmer --gpu-parity`.
3. **Round-1 Polish (`glimmer.rs`, `serve/src/{lib.rs, decisions.rs}`):**
   - In `GlimmerWeights::load` (`glimmer.rs:604`), change `(w_output.is_q6kp() || w_output.is_q8p())` to `w_output.is_q6kp()` on `local.n == 1` (keeping `local.can_shard_vocab(cfg) && want_df2_unpacked` intact for `TP = 2`), and expose `pub fn has_duplicate_df2_w_output(&self) -> bool`.
   - Add `Engine::prefers_ephemeral_single_decision_batch(&self) -> bool` returning `true` for `Backend::Cuda { graph: CudaGraph::Glimmer(_), .. }`, and in `crates/serve/src/decisions.rs:1861` route single-question (`eval_items.len() == 1`) requests with `!shared_prefix_ids.is_empty() && !suffix_ids.is_empty() && eng.prefers_ephemeral_single_decision_batch()` through `eng.eval_logits_batch(&shared_prefix_ids, &[suffix_ids.as_slice()])`.

- [ ] **Step 4: Verify `0` `ptxas` spills on `sm_121a` and run GPU & `serve` tests**

Run:
```bash
for f in glimmer_ops qsc_gemm_imma; do
  nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I target/release/build/cuda*/out -Xptxas=-v crates/cuda/cu/$f.cu -o /tmp/$f.cubin
done 2>&1 | grep "spill stores" | grep -v "0 bytes spill stores" || echo "ZERO_SPILLS_OK"
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity -- --test-threads=1
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
```
Expected: `ZERO_SPILLS_OK`, all `glimmer_cuda_parity` tests PASS, and 3-arch workspace check succeeds.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/qsc_gemm_imma.cu crates/cuda/cu/glimmer_ops.cu crates/cuda/src/qsc_cuda.rs crates/cuda/src/glimmer.rs crates/cuda/src/glimmer_dflash2.rs crates/serve/src/lib.rs crates/serve/src/decisions.rs crates/cli/src/bin/perf_glimmer.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "perf(cuda,glimmer): fused NVFP4 argmax, zero-sync 64-node uint64 tree, 64-tok BurstEdit & Q=1 KV stash"
```

---

### Task 3: Slim & Fused `DFlash-2` Drafter on `Sm::Sm121a` (`Q8_0` Conv/Selector Packing, Fused `gl_df2_dyn_conv2_nvfp4_sm120` & `W4A4` Shortlist Option)

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/glimmer_dflash2.rs`, `crates/cuda/src/glimmer.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces:
  - `GlimmerDFlash2Cuda::conv_proj_canonical(&self) -> Canonical` and `GlimmerCuda::draft_conv_canonical(&self) -> Option<Canonical>`
  - CUDA kernel: `gl_df2_dyn_conv2_nvfp4_sm120`
  - Env controls: `LUNATIC_DF2_BF16_CONV=1` / `LUNATIC_DF2_Q8_CONV=1`, `LUNATIC_DF2_HEAD_W4A4=1` / `LUNATIC_DF2_HEAD_W4A16=1`

- [ ] **Step 1: Write failing GPU test in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add `glimmer_dflash2_slim_q8_conv_and_fused_dyn_conv_nvfp4_parity` in `crates/cuda/tests/glimmer_cuda_parity.rs`:
- Build a synthetic `NVFP4` `muse-glimmer` + `NVFP4` `dflash` checkpoint whose `blk.{l}.{attn,ffn}_conv_proj.weight` and `selector_hidden.weight` are stored as `GgufType::Bf16` (matching `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`!).
- Assert:
  1. On `Sm::Sm121a` (or with `LUNATIC_DF2_Q8_CONV=1`), `eng.draft_conv_canonical() == Some(Canonical::Q8)`, while `LUNATIC_DF2_BF16_CONV=1` keeps `Some(Canonical::Bf16)`.
  2. Greedy (`TREE=0`, `TREE=32`, `TREE=64`) and `T = 0.6` sampled 24-token generations with fused `gl_df2_dyn_conv2_nvfp4_sm120` + `Q8_0` conv/selector (+ `LUNATIC_DF2_HEAD_W4A4=1`) produce `24/24` exact target-verified parity against `--no-draft` `M = 1`!

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity glimmer_dflash2_slim_q8_conv -- --test-threads=1`
Expected: FAIL (`draft_conv_canonical` missing and `conv_proj` stays `Canonical::Bf16`).

- [ ] **Step 3: Implement `Sm::Sm121a` `Q8_0` conv/selector packing, fused `gl_df2_dyn_conv2_nvfp4_sm120`, and `W4A4` shortlist head support**

1. **`crates/cuda/src/glimmer_dflash2.rs` (`upload_small_proj_fast`):**
   - Pass `sm: Sm` and `quant_trunk: bool` (`!matches!(w_fc.canonical, Canonical::Bf16 | Canonical::F16 | Canonical::F32)`): when `(sm == Sm::Sm121a || env_flag("LUNATIC_DF2_Q8_CONV")) && quant_trunk && !env_flag("LUNATIC_DF2_BF16_CONV")` and the tensor is `Canonical::Bf16 | Canonical::F16 | Canonical::F32` with `(cols & 63) == 0`, dequantize rows to F32, pack into `Canonical::Q8` (`quant::pack_f32_to_q8_0_row` -> `32 B` codes + `2 B` F16 scale per 32 elems), and upload via `QscLinear::from_host_streams(ctx, Canonical::Q8, &codes, &params, rows, cols, sc_opt)`.
   - Ensure `need_q8` in `enqueue_propose_ops` provides `d_blk_xn_q8`/`ds` before `w_attn_conv_proj` / `w_ffn_conv_proj` / `w_sel_hidden` when `conv_is_q8 == true` (fusing `Q8_1_16` emission into `gl_df2_init_block` and side-1 `gl_df2_dyn_conv2_q8` which **already** accept `out_q8`/`out_ds` at `0` extra kernel launches!).
2. **`crates/cuda/cu/glimmer_ops.cu` & `crates/cuda/src/glimmer_dflash2.rs` (`gl_df2_dyn_conv2_nvfp4_sm120` & `W4A4` shortlist head):**
   - Add `gl_df2_dyn_conv2_nvfp4_sm120` (`#if LF_ARCH >= 1200`, `0` spills on `sm_121a`): computes side-0 2-tap grouped dynamic conv on `d_blk_xn_bf16` and directly quantizes each row into `x_fp4` + `x_sf` + `x_outer` in `d_splitk` (`nvfp4_w4a4_prequant_layout`), eliminating the separate `qsc_quant_x_nvfp4_sm120` launch before `w_ffn_gu` across all 5 drafter layers!
   - Support `allow_w4a4_head = (kernels.sm == Sm::Sm121a || env_flag("LUNATIC_DF2_HEAD_W4A4")) && !env_flag("LUNATIC_DF2_HEAD_W4A16")` on `lm_head.launch_prequant_w4a4(..., allow_w4a4_head, sk_scratch)` in `enqueue_propose_ops`.

- [ ] **Step 4: Verify `0` `ptxas` spills on `sm_121a` and run `glimmer_cuda_parity`**

Run:
```bash
nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I target/release/build/cuda*/out -Xptxas=-v crates/cuda/cu/glimmer_ops.cu -o /tmp/glimmer_ops.cubin 2>&1 | grep "spill stores" | grep -v "0 bytes spill stores" || echo "ZERO_SPILLS_OK"
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity -- --test-threads=1
```
Expected: `ZERO_SPILLS_OK` and all `glimmer_cuda_parity` tests PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/src/glimmer_dflash2.rs crates/cuda/src/glimmer.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "perf(cuda,dflash2): Sm121a Q8_0 conv/selector packing, fused dyn_conv2_nvfp4 & W4A4 shortlist option"
```

---

### Task 4: Live `sparky1` (`NVIDIA GB10`) Round-2 A/B Silicon Sweep, Optimal Default Pinning & Recipe / `BENCHMARKS.md` Update

**Files:**
- Modify (pin winning measured `Sm::Sm121a` defaults): `crates/cuda/src/{glimmer.rs, glimmer_dflash2.rs}`
- Modify: `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`, `README.md`

**Interfaces:**
- Consumes: Release `lunatic-local` and `perf_glimmer` built natively on `sparky1` (`sm_121a`) + checkpoints in `/home/eran/models/glimmer-gb10`.

- [ ] **Step 1: Build release binaries, verify `0` `ptxas` spills across ALL `.cu` files on `sm_121a`, and run `--gpu-parity` (`16/16`, `32/32`, `64/64`)**

Run:
```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_glimmer
for f in crates/cuda/cu/*.cu; do
  nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I target/release/build/cuda*/out -Xptxas=-v "$f" -o /tmp/check.cubin
done 2>&1 | grep "spill stores" | grep -v "0 bytes spill stores" || echo "ALL_CUBINS_ZERO_SPILLS"
./target/release/perf_glimmer --model /home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 8192 --n-gen 0 --gpu-parity
```
Expected: `ALL_CUBINS_ZERO_SPILLS`, `max_abs = 0.00000`, `16/16`, `32/32`, and `64/64` exact argmax matches.

- [ ] **Step 2: Controlled `sparky1` A/B Matrix & Pinning Winning `Sm::Sm121a` Defaults**

Run 3-trial fresh-process A/Bs (`GLIMMER_PROFILE=1` once for `propose/verify/commit` ms breakdown, then 3 unprofiled `--n-gen 512` trials + `--verify-spec-parity`):
1. **Drafter sub-levers (`NVFP4`):** `(BF16 conv + W4A16 head)` vs `(Q8_0 conv + W4A16 head)` vs `(Q8_0 conv + W4A4 head)` — keep each sub-lever enabled by default on `Sm::Sm121a` **only** if it lowers `t_prop` AND raises net `tok/s`!
2. **Tree width & `tree_temp` (`NVFP4`):** `LUNATIC_GLIMMER_TREE=16` vs `32` vs `48` vs `64` (sweeping `LUNATIC_GLIMMER_TREE_TEMP` around `0.55..0.85` on `64`-node tree) — pin the winning `Sm::Sm121a` `NVFP4` default tree width & `tree_temp`.
3. **`.qsc` multi-quant tree width (`_m32_tc`):** `LUNATIC_GLIMMER_TREE=16` vs `32` on `INT4-Q4_K`, `UD-IQ4_XS`, and `UD-IQ2_M` — enable `32`-node tree on `Sm::Sm121a` `.qsc` formats where it beats `16`-node!
4. **Short-prompt TTFT sweep:** `PP16, PP32, PP64, PP128, PP256, PP512, PP2048, PP4096` + `68`-token prompt TTFT (`110.7 ms` Round-1 baseline vs Round 2).

- [ ] **Step 3: Full End-to-End Verification (`glimmer_quality.py`, `compare_glimmer.py`, `T = 0.6`, `64`-tok `BurstEdit`, `32K` Multi-Turn + `Q = 1` & `Q = 4` `/v1/decisions`, `1M` Context)**

Re-run the live HTTP & CLI benchmark suite on the pinned Round-2 build (one server/process at a time; kill background `serve` cleanly when done):
- `scripts/glimmer_quality.py` (`24/24` parity check vs `--no-draft`)
- `scripts/compare_glimmer.py` (`512` tok, 5 trials: `code`, `prose`, `copy`)
- `T = 0.6` sampled (`perf_glimmer --verify-spec-parity --sampled` + HTTP SSE)
- `64`-token `BurstEdit` (`"prediction"` HTTP benchmark)
- Warm `32K` chat interleaved with **both `Q = 1` and `Q = 4`** `/v1/decisions` (confirming `Q = 1` also preserves warm `32K` chat Global KV!)
- `1M` (`1,048,576`) active `FP16` context with the winning tree active.

- [ ] **Step 4: Update `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md` & `README.md` (including `.lunatic-glimmer-dflash2-v1` fix), run final tests, and commit**

```bash
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
cargo test --release --locked --no-default-features --features cuda -p lunatic-local -p cuda --test qsc_parity --test glimmer_cuda_parity -- --test-threads=1
git add crates/ recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md docs/BENCHMARKS.md AGENTS.md README.md
git commit -m "perf,docs(glimmer,dgx-spark): Round 2 GB10 physical-ceiling kernels, 64-node tree & updated benchmarks"
```
