# Qwen4 Round-2 Lossless GGUF & Speculative Speedup on NVIDIA DGX Spark (`GB10`, `sm_121a`) — Short Design

**Date:** 2026-12-22  
**Target Hardware:** NVIDIA DGX Spark (`sparky1`, `GB10`, `sm_121a`, 48 SMs, 20 ARM64 cores, 121.7 GiB unified LPDDR5x @ `233.5 GB/s` measured 48-SM streaming read, CUDA 13.0)

## Intent & Why

Close the remaining lossless efficiency gap between Qwen4 GGUF decode/verify and GB10's `233.5 GB/s` physical LPDDR5x streaming-read ceiling — targeting the four concrete waste points exposed by live `STAGE_PROFILE` measurements (`2.88 ms` unfused `Q8_0 + Q6_K` Hyper-Connections, unscreened `420–540 MB` `M = 2..16` `DFlash-2` verify LM heads, ungraphed ~65-kernel `DFlashCuda` drafting, and unused `Q4SuffixTable` / `prediction_tokens` inside GGUF `DFlash-2`) — and benchmark Unsloth's imatrix-calibrated `UD-IQ2_M` + `dflash-Q4_K_M.gguf` (`240 MB`) alongside our existing quantization matrix.

## Goals, Non-Goals & Anti-Goals

- **Goals:**
  1. **Fused `Q8_0 + Q6_K` Hyper-Connections (`q4_hc_up_mix_q6k_m1..m16`):** Fuse `SiLU + Q8_1 + w_hc_up (Q6_K) + gate_mix + BF16/Q8_1_16` (`low_rank = 256` = 1 `Q6_K` superblock) in `crates/cuda/cu/qwen4_ops.cu` and wire mixed `(w_down = Q8_0, w_up = Q6_K)` (and `Q8_0` up to `m <= 16`) in `Qwen4Cuda::launch_hc_mix`, eliminating 240 kernel launches and 3× `res_hc`/`d_xn` DRAM round-trips per step across `UD-IQ2_M`, `UD-IQ3_XXS`, `UD-IQ4_XS`, and `UD-Q6_K`.
  2. **Multi-Row `M = 1..16` `Q6KP` & `Q8P` Screened LM Head for `DFlash-2` Verify:** Extend `Q6KP` (`69.5%` bytes) and `Q8P` (`53.1%` bytes) exact upper-bound screening to `1 <= m <= 16`, and keep `Q6KP`/`Q8P` active on `head.w_output` when `DFlash-2` is attached (using unpacked `df.dflash_w_out` for `DFlashCuda` shortlist row gathering and `T > 0` `Q6KP` full-logit sampling when `free_now >= 1 GiB`).
  3. **CUDA-Graphed `DFlashCuda::propose_block`:** Move per-round `(anchor_tok, pos0)` into an 8-byte device `d_round_args` buffer read by `df_init_block_f32`, `df_attn_qk_prep_f16`, `df_attn_attend_d128_q8`, and `df_selector_walk` / `df_argmax_stage2`, capturing the ~65-kernel `DFlash-2` draft pass into a single `GraphExec` per `block_len`.
  4. **GGUF `DFlash-2` + `Q4SuffixTable` & `"prediction"` `BurstEdit` Extension (`M <= 16`):** Raise `Q4DFlashState::max_b` to `16`, seed `Q4SuffixTable` with `prediction_tokens` / `shadow_views` in `CudaEngine::chat_stream_with_prediction`, bypass `DFlash-2` drafting on high-confidence exact suffix matches (`>= 6` tokens, `0 ms` draft), and extend `DFlash-2` 8-token proposals up to `m = 16` via `Q4SuffixTable::try_extend`.
  5. **Live GB10 Round-2 Sweep (`UD-IQ2_M`, `UD-IQ3_XXS`, `UD-IQ4_XS`, `UD-Q4_K_M`, `UD-Q6_K`, `Q8_0` + `dflash-Q4_K_M` vs `dflash-Q8_0`):** Benchmark all optimizations + `UD-IQ2_M` on `sparky1`, update `crates/cli/src/catalog.rs` (adding `UD-IQ2_M` if runnable/verified) and `recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md`.
- **Non-Goals:** 16-node `DFlash-2` tree verification across 30 recurrent `GDN` layers (Lever 3), uncalibrated `--nvfp4-dense` RTN on HF checkpoints, or Vulkan/Metal shader changes.
- **Anti-Goals:** Approximate/lossy argmax screening (`Q6KP` and `Q8P` bounds must remain 100% mathematically sound and bit-exact with unscreened greedy argmax), `ptxas` register spills on hot kernels, or regressing tight-VRAM (`16–24 GiB`) discrete GPUs.

## Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` linkage (`dlopen("libcuda.so.1")` only).
- `0` `ptxas` stack spills on new hot decode/verify kernels (`-arch=sm_121a`) and `100%` exact screened-vs-unscreened greedy argmax parity across `m = 1..16`.
- Guard retaining duplicate unpacked `dflash_w_out` alongside `Q6KP` `head.w_output` on `TP=1` behind `>= 1 GiB` free memory so tight 16–24 GiB discrete cards safely fall back to unloading `Q6KP` instead of OOMing.
- Keep `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` in parity (`AGENTS.md`).

## Approaches

1. **Selected — Lossless Levers 1 + 2 (`q4_hc_up_mix_q6k`, `M <= 16` `Q6KP`/`Q8P` verify screen, CUDA-graphed `DFlashCuda`, `Q4SuffixTable` + `BurstEdit` `M <= 16`) + imatrix `UD-IQ2_M` / `dflash-Q4_K_M` sweep:** Targets every measured sub-roofline bottleneck directly with mathematically exact kernels and high ROI per line of CUDA.
2. **Rejected — 16-node `DFlash-2` tree verification on Qwen4:** Requires branching/compacting 30 recurrent `[16, 128, 128]` `GDN` state-space tensors plus 10 Sparse-QSA indexer pools for modest prose-only gain.
3. **Rejected — Uncalibrated runtime `NVFP4` RTN on HF dense / `lm_head` layers:** Degrades `GDN` gate stability and 248k-vocab calibration relative to imatrix-calibrated `UD-IQ2_M` / `UD-IQ3_XXS`.
