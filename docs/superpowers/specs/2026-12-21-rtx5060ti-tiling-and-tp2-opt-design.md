# RTX 5060 Ti 16GB (`1×` & `2×` `sm_120a`) Silicon-Edge Tiling, PCIe AllReduce & `NVFP4` `TP=2` Optimization Design

**Date:** 2026-12-21  
**Target Hardware:** `1×` (`16 GiB`, `36 SMs`, `32 MiB` L2, `448 GB/s` GDDR7) and `2×` (`32 GiB` PCIe x8 `TP=2`, `72 SMs`, `896 GB/s` aggregate, zero NVLink/cuBLAS/NCCL) NVIDIA GeForce RTX 5060 Ti 16GB (`sm_120a`, Blackwell GB206).  
**Live Testbed:** Running Vast.ai instance `67006332` (`2× RTX 5060 Ti 16GB`, driver `615.71.09`, CUDA `13.2` — **must remain running at end of session**).

---

## 1. Intent & Why

Live `nsys` profiling on `2× RTX 5060 Ti 16GB` showed that `M=1` dense GEMVs already reach **92–100% of the 448 GB/s GDDR7 ceiling**, while five structural tiling, dispatch, and PCIe bottlenecks leave **1.5×–3×** performance on the table for speculative verification (`M=2..16`), short/medium-M prefill (`M=17..64`), multi-GPU PCIe AllReduce, and `2× 16 GB` Blackwell `NVFP4` Glimmer:

1. **87.5% wasted M-padding on 1–3 bit & K-quant `M=5..16` DFlash verification (`1× 16 GB`):** `qsc_cuda.rs` only instantiates `BM=16, BN=64` (`_m16_tc`) / `BM=8, BN=64` (`_m8_tc`) `IMMA32` tiles for `{IQ4_XS, Q4_K, Q5_K, Q8, IQ4_NL, Q5_0}`. On `1×` Glimmer `UD-IQ2_XS + DFlash-2`, **79.4% of total GPU time** goes to `128×128` prefill kernels computing 112 dummy rows per 16-token verify batch on 36 SMs.
2. **`sm_86`-only gates disabling `64×128` tiled prefill & DFlash-2 tree verification on `sm_120a` (`glimmer_q4k.rs`):** Both `gl_prefill_q4k_compact_64x128` (`line 1548`) and `tree_inv_temp()` (`line 1211`, 102,400-row shortlist + best-first tree verification) check `cc_num() == 86` instead of `has_imma_s8()`, leaving `sm_120a` on `128×128` prefill tiles and linear 65K chain verification.
3. **36-SM wave quantization & M-padding on `17 <= M <= 64` dense prefill (`.qsc` engines):** `128×128` `IMMA32` prefill tiles waste 50–87% of M-rows for `17 <= M <= 64` (chat turns, tool calls, burst verify, tail chunks) and launch too few CTAs to fill 36 SMs when `TP=2` halves `N`. Adding `BM=64, BN=128` `IMMA32` tiles doubles CTA occupancy and halves M-padding.
4. **Nemotron-3.5-Lightning `TP=2` PCIe & MoE bottlenecks:** `nsys` on `2× 5060 Ti` attributed **35.4%** of prefill to scalar `nt_moe_up_relu2_generic_batch`, **33.1%** to raw 4 B/elem `tpn_push_sum_f32`, and **15.7%** to generic `qsc_moe_w2_imma`; decode/verify still pushes 4 B/elem FP32 (instead of 2 B/elem BF16), uses generic `Q4_0`/`Q5_0` `up_relu2` at `M=1..4`, and replicates the 374 MiB `Q8_0` `w_output` LM head across both cards.
5. **No native Blackwell `NVFP4` (`W4A4` `OMMA.SF.16864`) `TP=2` for Muse Glimmer 1.5 30B (`2× 16 GB`):** `RTX 5060 Ti` delivers `~380 TFLOPS` FP4 vs `~190 TOPS` INT8 (`2×` rate), and `Muse-Glimmer-1.5-30B-NVFP4` + `NVFP4 DFlash-2` fits comfortably across `2× 16 GB` (`~10.3 / 8.5 GiB` @ 32K, `~10.9 / 9.1 GiB` @ 128K FP16 KV) once `GlimmerCuda` (`glimmer.rs`) supports `TP=2`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **`BM=8/16, BN=64` (`_m8_tc` / `_m16_tc`) coalesced `IMMA32` small-M tiles for all remaining `.qsc` formats:** Extend `qsc_gemm_imma32_coal_m_impl` in `qsc_gemm_imma.cu` + `qsc_cuda.rs` to cover `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ1_S`, `IQ1_M`, `Q2_K`, `Q3_K`, `Q6_K`, `Q4_0`, `Q5_1` (supporting both 32-elem and 16-elem `SUB16` scales + SMEM grids).
2. **Unlock `gl_prefill_q4k_[compact_]64x128` + DFlash-2 tree verification on `sm_120a` (`glimmer_q4k.rs`):** Replace `cc_num() == 86` gates with `has_imma_s8()` (`cc_num() >= 80`), verify `--gpu-parity` and A/B throughput on `2× 5060 Ti`.
3. **`BM=64, BN=128` dense `IMMA32` prefill tiles for `17 <= M <= 64`:** Parameterize `qsc_gemm_imma32_128x128_impl` (and `sub16`) for `BM=64` when `17 <= M <= 64` so all `.qsc` engines (`Qwen4`, `Flint`, `Inkling`, `Qwen3.5`, `Glimmer`, `Nemotron`) eliminate 50% M-padding and double CTA count on 36-SM GPUs without altering Split-K reduction trees where calibration parity matters.
4. **Nemotron-3.5-Lightning `TP=2` silicon-edge optimization:**
   - Switch `NemotronHCuda` `TP=2` layer AllReduce from 4 B/elem `allreduce_f32` to `GlimmerTpEndpoints::allreduce_bf16` (2 B/elem `tpn_push_sum_bf16` for `M <= 16` decode/verify + 1.0625 B/elem Copy-Engine `FP8` DMA for `M >= 18` prefill).
   - Add `IMMA32` grouped-MoE `nh_moe_up_relu2_{q4_0,q5_0,iq4nl,q8}_imma32` (`BN=32, BM=32, BK=128`) and 32-elem-tail-safe `qsc_moe_w2_{q4_0,q5_0,q5_1,iq4nl,q8}_imma32` (handling `inter = 928`, `928 % 64 == 32` cleanly!), plus specialized `nh_moe_up_relu2_{q4_0,q5_0}_m1` and bit-identical `M=2..4` `nt_moe_up_relu2_{q4_0,q5_0}_batch`.
   - Shard `w_output` (`[vocab/2, E]` per rank, `w_head_own` if present) with `vocab_argmax_parts` + full-logit gather for `read_logits`/`eval_logits_batch`.
5. **Native `GlimmerCuda` `NVFP4` (+ `.qsc`) `TP=2` (`glimmer.rs`, `engine.rs`, `serve`, `perf_glimmer`):**
   - Shard `GlimmerWeights` across `TP=2` (`nh=16, nkv=1` preserving `16:1` GQA, `n_ff=9984` exact multiple of 128, vocab-sharded `w_output` `[101024, 6656]` after Rank-0 `GlimmerDFlash2Cuda` shortlist build), run in-graph `allreduce_bf16` after `w_o` and `w_ffn_down` + `vocab_argmax_parts`, and drive Rank 1 in lockstep with Rank 0's 16-node `NVFP4` `DFlash-2` tree verifier (`Tp2GlimmerNvfp4`).

### Non-Goals & Anti-Goals
- Do **not** shut down Vast.ai instance `67006332` at the end of the session (explicit user instruction).
- Do **not** introduce `cuBLAS`, `NCCL`, register spills (`STACK:0, LOCAL:0` required on hot kernels), or regress `sm_86` / `RTX 5090` (`170 SMs`) / exact `perf_nemotron --verify-mtp-parity`.
- Any tweak that loses live A/B speed or breaks parity on `2× RTX 5060 Ti` is reverted immediately.

---

## 3. Approaches Considered

1. **Incremental flags & `sm_86` gate fixes only (Item #2 + minor Split-K tweaks):** Tiny diff, but leaves `1×` low-bit DFlash stuck at `51 tok/s` (`87.5%` M-padding), Nemotron `TP=2` prefill stuck on scalar MoE + FP32 PCIe pushes, and `NVFP4` Glimmer unrunnable on `2× 16 GB`.
2. **Full 5-Workstream Tiling + PCIe DMA/BF16 + `GlimmerCuda NVFP4 TP=2` Pass *(Approved)***: Solves every profiler-identified bottleneck across `1×` and `2×` RTX 5060 Ti while reusing existing `qsc_unpack32_s8*` and `GlimmerTpComm` (`allreduce_bf16` / `try_dma_allreduce` / `vocab_argmax_parts`) primitives.
3. **Rewrite `TpNGlimmer` (`glimmer_q4k.rs`) to also host `NVFP4` `W4A4`:** Rejected — `GlimmerCuda` (`glimmer.rs`) already has battle-tested repacked `sm_120a` `NVFP4` `W4A4`/`W4A16`, fused SwiGLU/PostNorm quant, `GlimmerDFlash2Cuda` 16-node tree verify, and `16:1` GQA kernels that preserve `16:1` GQA at `TP=2` (`16Q / 1KV`) with zero kernel rewrites.
