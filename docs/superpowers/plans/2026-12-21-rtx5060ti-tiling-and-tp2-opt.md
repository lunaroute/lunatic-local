# RTX 5060 Ti 16GB Silicon-Edge Tiling, PCIe AllReduce & `NVFP4` `TP=2` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Eliminate the 5 profiler-verified tiling, `sm_86`-gate, PCIe AllReduce, and `NVFP4` `TP=2` bottlenecks on `1×` and `2×` NVIDIA GeForce RTX 5060 Ti 16GB (`sm_120a`, 36 SMs, 448 GB/s GDDR7/card).

**Architecture:** Add `BM=8/16, BN=64` (`_m8_tc`/`_m16_tc`) coalesced `IMMA32` small-M tiles for all 1–3 bit, K-quant, and `Q4_0`/`Q5_1` formats plus `BM=64, BN=128` dense prefill tiles (`17 <= M <= 64`) in `qsc_gemm_imma.cu`/`qsc_cuda.rs`; unlock `gl_prefill_q4k_[compact_]64x128` and 102,400-row DFlash-2 tree verification on `sm_120a` in `glimmer_q4k.rs`; upgrade `NemotronHCuda` `TP=2` to `allreduce_bf16` (BF16 small-M + FP8 Copy-Engine DMA prefill), `IMMA32` grouped MoE (`Q4_0`/`Q5_0`/`Q5_1`, `inter % 32 == 0`), specialized `M=1..4` `up_relu2`, and vocab-sharded `w_output`; and add native `TP=2` sharding (`Tp2GlimmerNvfp4`) to `GlimmerCuda` so `Muse-Glimmer-1.5-30B-NVFP4` + `NVFP4 DFlash-2` runs with 16-node tree verification on `2× 16 GB`.

**Tech Stack:** Rust (`crates/cuda`, `crates/serve`, `crates/cli`), CUDA C++17 (`CUDA_ARCHS=sm_120a,sm_86`, zero `cuBLAS`/`NCCL`), `ptxas -v`, `compute-sanitizer --tool racecheck`, live Vast.ai `2× RTX 5060 Ti 16GB` (`67006332`).

**Spec:** `docs/superpowers/specs/2026-12-21-rtx5060ti-tiling-and-tp2-opt-design.md`

## Global Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` (`dlopen("libcuda.so.1")` only, dual-arch `sm_120a + sm_86`).
- Zero `ptxas` register spills (`STACK:0, LOCAL:0`) on all new/modified hot kernels and `0` `compute-sanitizer --tool racecheck` hazards.
- Exact `perf_nemotron --verify-mtp-parity` (`plain == mtp+burst`) across all tested `Nemotron-3.5-Lightning` quantizations (`Q4_0`, `UD-Q4_K_M`, `UD-Q5_K_M`).
- Revert any kernel/heuristic tweak that regresses live A/B throughput or parity on `2× RTX 5060 Ti`.
- **Keep Vast.ai instance `67006332` running** (do NOT destroy or shut down).

## Review Focus

- **16-elem `SUB16` scale + min handling in `qsc_gemm_imma32_coal_m_impl`:** `IQ2_S`, `IQ2_XS`, `IQ1_M`, `Q3_K`, `Q6_K`, and `Q2_K` (`HAS_MIN`) have two distinct 16-element scales per 32-element subblock (`m16n8k16_seed`), whereas `Q4_0` (`m = 8*d`) and `Q5_1` (`m = -min`) have per-32-element scale+min; verify exact CPU-oracle parity on non-aligned `N` and non-unit `.scale` in Task 1.
- **`BM=64` vs `BM=128` Split-K reduction invariance:** `BM=64, BN=128` prefill tiles (`17 <= M <= 64`) must keep the exact `BK=128` Split-K partition formula so `eval_logits_batch` calibration (`BAT`) does not drift across `M` boundaries (Task 2).
- **Non-64-multiple `inter = 928` (`928 % 64 == 32`) in `IMMA32` MoE `up_relu2` & `w2`:** On `b128 = 7` (`896..928`), only the first 32 elements exist; `tk64 == 0` must zero columns `[32..64)` of `s_w` and `s_x` without reading OOB weight/activation memory (Task 4).
- **Exact `M=1` vs `M=2..4` `ReLU^2` MoE `mid_q8` / `mid_ds` scale agreement:** Specialized `Q4_0`/`Q5_0` `nh_moe_up_relu2_*_m1` and `nt_moe_up_relu2_*_batch` must produce identical 32-element `amax * (1.f / 127.f)` scales so `--verify-mtp-parity` stays `128/128` bit-exact (Task 4).
- **Rank-0 `GlimmerDFlash2Cuda` shortlist build before sharding `w_output` in `GlimmerCuda` `TP=2`:** `GlimmerDFlash2Cuda::open` reads all `202,048` rows of `output.weight` to build its shortlist; build DFlash-2 on Rank 0 from temporary full `output.weight` (or `.qsc` streams) before uploading Rank 0's `[0..101024)` shard and running `enable_nvfp4_rep_sm120` (Task 5).

---

### Task 1: `BM=8/16, BN=64` (`_m8_tc` / `_m16_tc`) Coalesced `IMMA32` Verify Tiles for All 1–3 Bit, K-Quant, and `Q4_0`/`Q5_1` Formats

**Files:**
- Modify: `crates/cuda/cu/qsc_common.cuh`
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu`
- Modify: `crates/cuda/src/qsc_cuda.rs`
- Test: `crates/cuda/tests/qsc_parity.rs`

**Interfaces:**
- Produces CUDA kernels (`block = [128, 1, 1]`, `grid = [ceil(n / 64), 1, 1]`):
  - `qsc_gemm_imma32_{iq1s,iq1m,iq2xxs,iq2xs,iq2s,iq3xxs,iq3s,q2k,q3k,q6k,q4_0,q5_1}_{m8,m16}_tc`
- Consumed by `QscLinear::launch_prequant_w4a4` for `5 <= m <= 8` (`_m8_tc` when `rows >= 1024`, live A/B gated) and `9 <= m <= 16` (`_m16_tc` when `rows >= 512`).

- [ ] **Step 1: Add GPU parity test `qsc_smallm_tc_all_formats_parity` in `crates/cuda/tests/qsc_parity.rs`** testing `m ∈ {6, 8, 9, 15, 16}`, `n = 1040` (unaligned tail), `k = 512`, `scale = 0.75` against `quant::dequant_row` across all 12 new formats.
- [ ] **Step 2: Run `cargo test` on `67006332` (or check missing kernel error) to observe RED.**
- [ ] **Step 3: Implement `qsc_q4_0_sub32` / `qsc_q5_1_sub32` in `qsc_common.cuh`, extend `qsc_unpack32_s8` + `qsc_gemm_imma32_coal_m_impl` (`SUB16`, `Q2_K`, `Q4_0`, `Q5_1`, SMEM `s_grid` for `IQ3_S`/`IQ3_XXS`) in `qsc_gemm_imma.cu`, and wire `qsc_cuda.rs` dispatch.**
- [ ] **Step 4: Verify `qsc_smallm_tc_all_formats_parity` PASS, `ptxas -v` `STACK:0, LOCAL:0`, and live `1× 5060 Ti` `perf_glimmer` `UD-IQ2_XS + DFlash-2` A/B speedup vs `51.3 tok/s`.**
- [ ] **Step 5: Commit Task 1.**

---

### Task 2: `BM=64, BN=128` Dense `IMMA32` Prefill Tiles (`17 <= M <= 64`) for 36-SM Wave Saturation

**Files:**
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu`
- Modify: `crates/cuda/src/qsc_cuda.rs`
- Test: `crates/cuda/tests/qsc_parity.rs`

**Interfaces:**
- Produces CUDA kernels (`block = [256, 1, 1]`, `grid = [ceil(m / 64), ceil(n / 128), split_k]`):
  - `qsc_gemm_imma32_{iq4xs,q4k,q5k,q6k,q8,iq3s,iq3xxs,iq4nl,q5_0,q4_0,q5_1,iq2xxs,iq2s,iq2xs,iq1s,iq1m,q3k,q2k}_64x128`
- Dispatched in `QscLinear::try_launch_hmma_prefill` when `17 <= m <= 64` (keeping identical `compute_prefill_split_k` with `gm128 = m.div_ceil(128)` so Split-K accumulation trees match `128×128`).

- [ ] **Step 1: Add GPU parity + `M=32` vs `M=128` Split-K equivalence test `qsc_64x128_short_prefill_parity` in `crates/cuda/tests/qsc_parity.rs`.**
- [ ] **Step 2: Run test to verify RED.**
- [ ] **Step 3: Parameterize `qsc_gemm_imma32_128x128_impl<FMT, TILED, BM>` and `qsc_gemm_imma32_sub16_128x128_impl<FMT, BM>` for `BM = 64` (`wm = 0..1 -> 32 M-rows/warp = 4 × 8`, half `acc` registers, half `s_x` SMEM -> higher occupancy!), add `Q4_0`/`Q5_1` `128x128` + `64x128` exports, and wire `17 <= m <= 64` dispatch in `qsc_cuda.rs`.**
- [ ] **Step 4: Run `qsc_64x128_short_prefill_parity` PASS, check `STACK:0`, and A/B `pp32`/`pp48`/`M=32` burst verify on `2× 5060 Ti`.**
- [ ] **Step 5: Commit Task 2.**

---

### Task 3: Unlock `sm_120a` `64×128` Compact Q4_K Prefill & DFlash-2 Tree Verification in `glimmer_q4k.rs`

**Files:**
- Modify: `crates/cuda/src/glimmer_q4k.rs`
- Test: `crates/cuda/tests/glimmer_smoke.rs`

**Interfaces:**
- Updates `GlimmerRank::tree_inv_temp` and `GlimmerRank::launch_tiled_prefill` from `sm.cc_num() == 86` to `sm.has_imma_s8()` (`cc_num() >= 80`), and optionally enables `prefer_q4k` on `TP=1` when `q4k && !q8` if live A/B on `sm_120a` wins.

- [ ] **Step 1: Add unit/GPU test in `crates/cuda/tests/glimmer_smoke.rs` asserting `gl_prefill_q4k_compact_64x128` and DFlash-2 tree verification activate on `sm_120a` (`cc >= 80`) and match sequential decode.**
- [ ] **Step 2: Run test on `67006332` to verify RED before edit.**
- [ ] **Step 3: Update `tree_inv_temp` and `launch_tiled_prefill` in `crates/cuda/src/glimmer_q4k.rs`.**
- [ ] **Step 4: Run `glimmer_smoke` + `perf_glimmer --tp 2 --gpu-parity --bench-verify --pp 512` + 3-trial `n-gen=512` DFlash-2 A/B on `2× 5060 Ti` (`256.6 tok/s` baseline).**
- [ ] **Step 5: Commit Task 3.**

---

### Task 4: Nemotron-3.5-Lightning `TP=2` Silicon-Edge Optimization (BF16/FP8-DMA AllReduce, `IMMA32` MoE, Specialized `M=1..4` `ReLU²`, Vocab-Sharded `lm_head`)

**Files:**
- Modify: `crates/cuda/cu/nemotron_h.cu`
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu`
- Modify: `crates/cuda/src/nemotron_h.rs`
- Modify: `crates/cuda/src/nemotron_h_runner.rs`
- Test: `crates/cuda/tests/kernels_smoke.rs`

**Interfaces:**
- Produces CUDA kernels:
  - `nh_moe_up_relu2_{q4_0,q5_0}_m1`, `nt_moe_up_relu2_{q4_0,q5_0}_batch`
  - `nh_moe_up_relu2_{q4_0,q5_0,iq4nl,q8}_imma32` (`BN=32, BM=32, BK=128`)
  - `qsc_moe_w2_{q4_0,q5_0,q5_1}_imma32` + 32-elem-tail guard in `qsc_moe_w2_imma32_impl` (`(a.inter & 31) == 0`)
  - `nh_moe_reduce_bf16` (writes `BF16` partial directly when `TP=2` so `GlimmerTpEndpoints::allreduce_bf16` sums `BF16` / `FP8-DMA` into `d_sub` F32 with zero extra copy!)
- Shards `w_output` (`[vocab / 2, E]` per rank) with `GlimmerTpEndpoints::vocab_argmax_parts` + full-logit gather across ranks in `NemotronHRunner`.

- [ ] **Step 1: Add host unit test for vocab-shard / 32-elem-tail MoE geometry and live GPU `TP=1` vs `TP=2` + `--verify-mtp-parity` check.**
- [ ] **Step 2: Run test to verify RED.**
- [ ] **Step 3: Implement `allreduce_bf16` integration, `nh_moe_up_relu2_*_{m1,batch,imma32}`, 32-elem-tail `qsc_moe_w2_*_imma32`, and vocab-sharded `w_output` in `nemotron_h.{cu,rs}` + `nemotron_h_runner.rs`.**
- [ ] **Step 4: Verify `STACK:0, LOCAL:0`, `compute-sanitizer --tool racecheck` (`0` hazards), `128/128 × 3` `--verify-mtp-parity` on `Q4_0` & `UD-Q4_K_M` & `UD-Q5_K_M`, and A/B `pp512` (`1,911 tok/s` baseline) + plain (`183.3` baseline) + MTP (`212–249` baseline) on `2× 5060 Ti`.**
- [ ] **Step 5: Commit Task 4.**

---

### Task 5: Native Blackwell `NVFP4` (+ `.qsc`) `TP=2` in `GlimmerCuda` (`Tp2Glimmer`) + Docs & Final Verification

**Files:**
- Modify: `crates/cuda/src/glimmer.rs`
- Modify: `crates/cuda/src/glimmer_q4k.rs`
- Modify: `crates/cuda/src/lib.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/bin/perf_glimmer.rs`
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`
- Modify: `recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5060ti.md`
- Modify: `recipes/nemotron-3.5/nemotron-3.5-rtx5060ti.md`
- Modify: `docs/BENCHMARKS.md`
- Modify: `docs/superpowers/specs/2026-12-21-rtx5060ti-glimmer-nemotron-benchmarks.md`
- Modify: `README.md`

**Interfaces:**
- Produces `cuda::glimmer::Tp2GlimmerCuda` (and `GlimmerCuda::open_tp2`), routed automatically by `serve` and `perf_glimmer` when `--tp 2` is passed with an `NVFP4` (or non-`Q4_K` `.qsc`) Glimmer checkpoint, updating `probe.rs` so `Muse Glimmer 1.5 NVFP4` reports `TP=2` runnable on `2× RTX 5060 Ti 16GB`.

- [ ] **Step 1: Add failing `probe::tests` assertion that `2× 16 GB RTX 5060 Ti` marks `muse-glimmer` `NVFP4` runnable at `TP=2`, plus toy/live `GlimmerCuda` `TP=2` parity test.**
- [ ] **Step 2: Run `cargo test -p lunatic-local --no-default-features --features cuda --lib probe::tests` to observe RED.**
- [ ] **Step 3: Implement `GlimmerShard` (`nh=16, nkv=1`, `n_ff=9984`, `vocab/2=101024`), `allreduce_bf16` after `w_o` and `w_ffn_down`, `vocab_argmax_parts`, and `Tp2GlimmerCuda` lockstep Rank-1 worker (supporting prefill, `M=1` decode, `BurstEdit`, 16-node `NVFP4` `DFlash-2` tree verify + `gl_commit_path`, and `eval_logits`) in `glimmer.rs`, and wire into `serve`, `perf_glimmer`, `catalog.rs`, and `probe.rs`.**
- [ ] **Step 4: Download/verify `Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` on `67006332`, run `--gpu-parity`, `pp512..32K` sweep, 3-trial `n-gen=512` tree decode, HTTP `/v1/chat/completions` smoke, `compute-sanitizer --tool racecheck`, and update recipes/benchmarks/README.**
- [ ] **Step 5: Commit Task 5 and confirm Vast.ai instance `67006332` is STILL RUNNING and idle (no background servers left open).**
