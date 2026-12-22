# Qwen4 Multi-Quantization Optimization on NVIDIA DGX Spark (`GB10`, `sm_121a`) — Short Design

**Date:** 2026-12-21  
**Target Hardware:** NVIDIA DGX Spark (`sparky1`, `GB10`, `sm_121a`, 48 SMs, 20 ARM64 cores, 121.7 GiB unified LPDDR5x @ ~273 GB/s, CUDA 13.0)

## Intent & Why

Make **Qwen4 (`Qwen4-35B-A3B`)** reach its unified-memory bandwidth ceiling out-of-the-box across both native Hugging Face (`NVFP4`, `FP8/MXFP8`) and GGUF `.qsc` (`UD-IQ3_XXS`, `UD-IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0`, `NVFP4`) quantizations on DGX Spark (`GB10`), without hidden environment flags or `T > 0` speculative fallbacks, and publish a verified GB10 quantization benchmark recipe.

## Goals, Non-Goals & Anti-Goals

- **Goals:**
  1. **Out-of-the-box UMA GPU-resident 20.5B Engram PLE on GB10:** Enable automatic device-resident PLE on integrated `Sm121a` for both HF Qwen4 (`host::device_ple_enabled`) and GGUF Qwen4 (`Qwen4Cuda::open_on_device` using cgroup/page-cache-aware `ctx.memory_for_slots()` instead of raw `cuMemGetInfo`), preserving `LUNATIC_NO_DEVICE_PLE=1` and `--ple-cpu` opt-outs and safe fallback when reclaimable headroom is tight.
  2. **GGUF Qwen4 Multi-Quant Kernel Optimizations (`Q8P` LM Head + `NVFP4` MMA Repack):** Enable `Q8P` 4-bit nibble-screened greedy argmax (`enable_q8p_screen` / `launch_q8p_screened_argmax`) on 248,320-row `Q8_0` `output.weight` (~340 MB DRAM saved per `M=1` step) and Blackwell `sm_120a`/`sm_121a` `NVFP4` linear tile repacking (`enable_nvfp4_rep_sm120`) in `Qwen4Cuda`, keeping `DFlashCuda` dynamic shortlist row copies safe.
  3. **GGUF Qwen4 `T > 0` On-GPU Sampling & `DFlash-2` / `MTP` Speculative Verification:** Replace `TP=1` host logits readback (`top_k > 4` fallback) with on-GPU `ink2_sample_rows_f32` (`inkling_sample_seed(seed, out_idx)`) across `M=1`, `MTP` (`m <= 4`), and `DFlash-2` (`m <= 8`), giving 100% seeded parity vs `M=1` across any `temp > 0, top_k, top_p, min_p` (`perf_qwen4 --sampled`).
  4. **HF Qwen4 `FP8` (`MXFP8`) & 48-SM Integrated Overlap Tuning:** Wire persistent/fused `MXFP8` MoE dispatch and benchmark/gate 2-queue integrated `shexp_stream` fork/join on `Sm121a` so `Qwen/Qwen4-35B-A3B-FP8` and `RadixArk/Qwen4-35B-A3B-NVFP4` both run at peak speed on 121 GiB GB10.
  5. **Live GB10 Multi-Quant Benchmark Sweep, Catalog Parity & Recipe:** Download and benchmark the representative HF (`NVFP4`, `FP8` + `DFlash2`) and GGUF (`UD-IQ3_XXS`, `UD-IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0` + `dflash-Qwen4-35B-A3B-Q8_0.gguf`) tiers on `sparky1` (`c=1` `T=0` & `T=0.6`, `pp4096`, `c=8..16` batching), update `crates/cli/src/catalog.rs`, and write `recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md`.
- **Non-Goals:** Multi-GPU `TP=2` changes (DGX Spark is single-SoC `TP=1`), non-Qwen4 architectures, or Vulkan/Metal shader changes.
- **Anti-Goals:** Lossy/approximate kernels by default, regressing discrete `sm_120a`/`sm_86` throughput, or adding external runtime dependencies.

## Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` linkage (`dlopen("libcuda.so.1")` only).
- `0` `ptxas` stack spills on hot decode/verify kernels (`-arch=sm_121a`) and `100%` greedy + seeded (`T=0.6, top_k=20, top_p=0.95`) speculative parity vs `M=1`.
- Update `crates/cli/src/catalog.rs` notes alongside runtime capability changes (`AGENTS.md` Catalog & Probe Parity rule).

## Approaches

1. **Selected — Unified HF + GGUF Qwen4 GB10 optimization using existing Blackwell/QSC primitives (`memory_for_slots`, `Q8P`, `enable_nvfp4_rep_sm120`, `ink2_sample_rows_f32`, `MXFP8` MoE tuning):** Solves every measured CPU/DRAM bottleneck across 3-bit to 8-bit HF & GGUF checkpoints with small, exact, composable changes and zero new dependencies.
2. **Rejected — HF-only (`NVFP4`/`FP8`) tuning:** Leaves GGUF quantizations (`IQ3_XXS`..`Q8_0`) dropping out of `DFlash-2` at `T > 0`, falling back to CPU PLE after page-cache fill, and reading unscreened 675 MiB `Q8_0` LM heads.
3. **Rejected — GGUF-only tuning:** Misses native `NVFP4` and 1-chip `Qwen4-35B-A3B-FP8` (`MXFP8`) + 64-slot continuous batching on GB10's 121 GiB UMA.
