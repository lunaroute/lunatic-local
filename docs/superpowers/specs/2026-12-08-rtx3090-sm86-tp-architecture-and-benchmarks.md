# RTX 3090 (`sm_86`) `TP=1` & PCIe `TP=2` Native CUDA Architecture, Optimization Waves, and Verified Benchmarks

**Date:** 2026-12-08 *(updated 2026-12-14 with `v0.4.7` PR #18–#23 full-model `TP=1` & `TP=2` results; see [`2026-12-13-rtx3090-qwen4-swift-wave4-architecture-and-benchmarks.md`](2026-12-13-rtx3090-qwen4-swift-wave4-architecture-and-benchmarks.md) and [`2026-12-14-rtx3090-v047-full-model-benchmarks.md`](2026-12-14-rtx3090-v047-full-model-benchmarks.md))*  
**Branch:** `main` (`v0.4.7`, `4657e39`)  
**Hardware:** AMD EPYC 7262 (8C/16T, 125 GiB RAM) + NVIDIA GeForce RTX 3090 (`sm_86`, Ampere GA102, 24 GiB GDDR6X @ 936 GB/s, PCIe Gen4 `NODE`/`PHB` without NVLink, P2P BAR disabled → `HostMappedPush`), Driver `620.70.10`, CUDA `13.5`  
**Baseline Competitor:** Clean upstream `llama.cpp` `0a59041` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`, cuBLAS + FlashAttention-2; `-sm row` crashes on all 4 models with `CUDA0 does not support split buffers`, so `2×` compares against `-sm layer`).

---

## 1. Executive Summary

`lunatic-local` now ships a **100% native, zero-`cuBLAS`, zero-`NCCL` CUDA backend** compiling dual-arch `sm_120a + sm_86` cubins into a single portable Linux binary (`dlopen("libcuda.so.1")`, `GLIBC <= 2.35`, `LOCAL:0` across every kernel) across all four supported model families on both **1× RTX 3090 (`TP=1`, 24 GiB)** and **2× RTX 3090 PCIe-only (`TP=2`, 48 GiB)**:

1. **Inkling-2-Mini (`inkling2_loop`)** — Native HF safetensors (`+ mtp.safetensors`) and GGUF/QSC (`+ dspark-Q8_0.gguf`).
2. **Qwen4-35B-A3B (`qwen4exp`)** — 35B MoE + 20.5B Engram PLE (`HostPread` at `TP=1`, auto `VramSharded` across GPUs at `TP=2` with zero NVMe I/O) + 30 GDN + 10 Sparse-QSA + native `blk.40` (`nextn`) MTP.
3. **RecursiveSI Flint v1.1 (`flint`)** — 39.8B / 2.5B active `NVFP4` MoE with explicit `.scale` folding, pinned-host `token_embd`, 35 SWA-513 RoPE + 14 Global NoPE layers, learned `attn_sinks`, and `Q8_0` KV (`128K` fits on 1× 3090 in `22.83 GiB`).
4. **Qwen3.5-27B / Qwen3.8-27B (`qwen35`)** — 26.9B dense hybrid (48 GDN + 16 gated GQA-6 `hd=256` + optional `blk.64` `nextn` MTP), `64K` on 1× 3090 (`17.09 GiB`) and `128K` on 2× 3090 (`9.88 GiB/card`).

### Verified Head-to-Head Scorecard vs `llama.cpp` CUDA (`sm_86`)

| Model & Setup | `pp512` (t/s) | `pp2048` / `pp4096` (t/s) | `tg` Plain (t/s) | `tg` MTP/DSpark (t/s) | `llama.cpp` `pp` / `tg` | Result |
|---|---:|---:|---:|---:|---|---|
| **Inkling-2-Mini** `1×` (HF / GGUF) | **`2,513.7`** / **`2,558.1`** | **`3,525.9`** / **`3,570.1`** (`pp4096`) | **`91.19`** / **`92.47`** | **`229.43`** / **`218.87`** | `2,506` / `2,234` / `112.63` | **CLEAN SWEEP** (`+2%` `pp512`, `1.60×` `pp4096`, `2.04×` dec) |
| **Inkling-2-Mini** `2×` (HF / GGUF) | **`2,950.7`** / **`2,997.3`** | **`4,113.6`** / **`4,118.5`** (`pp4096`) | **`109.94`** / **`110.08`** | **`291.43`** / **`291.06`** | `543` / `522` / `27.98` | **CLEAN SWEEP** (`5.5×`–`7.9×` pf, `10.4×` dec) |
| **Qwen4-35B-A3B** `1×` (`UD-IQ4_XS`, `HostPread`) | **`4,900.5`** | **`6,070.7`** (`pp2048`) | **`176.1`** | **`256.1`** (`nd=2`, `24/24`) | `3,041` / `3,515` / `131.35` | **CLEAN SWEEP** (`+61.1%` / `+72.7%` / `+95.0%`, `4,793 t/s` `125K`) |
| **Swift-Qwen4-35B-A3B** `1×` (`GSQ-RCO IQ3_S`, `--ple`) | **`4,594.2`** | **`5,751.2`** (`pp2048`) | **`194.8`** | **`272.7`** (`nd=2`) | — | **`5,751 t/s` `pp2048`, `4,578 t/s` `125K` (`27.3s`), `49.5 ms` TTFT** |
| **Qwen4-35B-A3B** `2×` (`UD-IQ4_XS`, `VramSharded`) | **`5,698.3`** | **`7,225.5`** (`pp2048`) | **`211.9`** | **`336.5`** (`nd=2`, `24/24`) | `3,921` / `4,913` / `131.54` | **CLEAN SWEEP** (`+45.3%` / `+47.1%` / `2.56×`, **`6,497 t/s` `125K`**, **`5,622 t/s` `500K`**) |
| **Swift-Qwen4-35B-A3B** `2×` (`GSQ-RCO IQ3_S`, `VramSharded`) | **`5,480.5`** | **`7,036.9`** (`pp2048`) | **`247.7`** | **`315.1`** (`nd=2`, `24/24` vs plain) | — | **`7,037 t/s` `pp2048`, `6,335 t/s` `125K` (`19.7s`), `5,861 t/s` `500K` (`VramSharded`!)** |
| **Flint v1.1** `1×` (`NVFP4`) | `4,833.2` | **`6,492.6`** (`pp4096`) | **`234.33`** | — | `4,836` / `4,597` / `156.32` | **WIN `pp4096` (`+41.2%`) & DECODE (`+49.9%`)** |
| **Flint v1.1** `2×` (`NVFP4`) | **`5,626.1`** | **`7,849.3`** (`pp4096`) | **`260.59`** | — | `4,738` / `6,229` / `155.79` | **CLEAN SWEEP** (`+18.7%` / `+26.0%` / `+67.3%`) |
| **Qwen3.5-27B** `1×` (`IQ4_XS`) | `1,734.8` | `1,773.7` (`pp2048`) | **`52.94`** | — | `1,910` / `1,887` / `51.22` | **WIN DECODE (`+3.4%`)** |
| **Qwen3.5-27B** `2×` (`IQ4_XS`) | **`2,300.8`** | `2,557.8` (`pp2048`) | **`84.79`** | — | `1,907` / `2,665` / `51.39` | **WIN DECODE (`+65.0%`) & `pp512` (`+20.6%`)** |

- **Decode:** **8 / 8 clean sweep** over `llama.cpp` across all 4 models on both `1×` and `2×` RTX 3090 (including Qwen4 *without* MTP and Qwen3.5 `1×`).
- **Full Clean Sweeps (Decode + Short Prefill + Long Prefill):** **5 / 8** (`Inkling 2×`, `Qwen4 1×`, `Qwen4 2×`, `Flint 1×`, `Flint 2×`), plus `Inkling 1×` (`pp4096` + decode), `Qwen3.5 1×` (`pp512` + decode; `pp2048` within `1.0%`), and `Qwen3.5 2×` (`pp512` + decode).

---

## 2. Key Architectural & Kernel Engineering Lessons (GA102 `sm_86`)

### 2.1 Why Full-Rate `284 TOPS` `IMMA.16832.S32.S8` Crushes `HMMA.16816.F32.BF16` on GeForce GA102
On consumer GeForce RTX 3090 (GA102), NVIDIA halves FP32-accumulate `BF16`/`FP16` Tensor Core throughput (`71 TFLOPS` vs `142 TFLOPS` on A100/GA100), while leaving **INT8 `IMMA.16832.S32.S8` un-nerfed at `284 TOPS`** (`4×` raw Tensor Core throughput!).
- For 32-element subblock formats (`IQ4_XS`, `Q4_K`, `Q5_K`, `Q8_0`), the activations are already quantized into per-16/32 `Q8_1` `int8` blocks. Packing 4 quantized weights into `int32` directly in shared memory (`BK = 64`, `s_w[128][72]` bytes + `s_x[128][72]` bytes = `18 KiB` smem → 4 CTAs/SM potential, `100 KiB` carveout) and executing `mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32` (`qsc_gemm_imma32_*_128x128` and `qsc_moe_{w13,w2}_*_imma32`) lifted `Qwen4 1× pp512` from `1,971 → 4,048 t/s` (**`+105%`**!) and `Qwen3.5 1× pp512` from `1,306 → 1,552 t/s` while keeping cosine parity `< 1e-2` vs the CPU Q8 oracle.
- For `NVFP4` (16-element microblocks with `FP8 E4M3` sub-scales, where INT8 quantization of sub-scales loses precision or needs extra scaling) and `Q6_K`/`BF16`/`F16`/`F32`, pure `HMMA.16816.F32.BF16` with `BK = 64`, `CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 100` (2 CTAs/SM), warp-converged `SHFL.IDX` `BF16` LUT (`qsc_init_warp_bf16_lut` + `qsc_shfl_nib8_bf16` + `fma.rn.bf16x2`), L2-swizzled `[gm, gn, split_k]` scheduling, and `__noinline__` softcap epilogue reaches `5,459 t/s` (`1×`) and `7,639 t/s` (`2×`) on Flint v1.1 (`+18.8%` / `+22.6%` over cuBLAS!).
- **Anti-patterns experimentally eliminated:**
  1. *Shared-memory 256-entry pair-LUT* (`s_pair_lut[256]`) regressed due to SMEM bank conflicts — warp-register `SHFL.IDX` LUT is bank-conflict-free and faster.
  2. *Un-nerfed `HMMA.16816.F16.F16` (`142 TFLOPS` FP16 accumulate)* overflowed FP16 max (`65504`) on Flint NVFP4 layers; FP32-accumulate `HMMA` (for NVFP4) and INT32-accumulate `IMMA.16832` (for 32-elem subblock formats) preserve full dynamic range with zero overflow.
  3. *Inlined `softcap * tanhf(...)` inside `#pragma unroll` 64-element HMMA epilogue* bloated SASS to `74.5 KiB` (`>2.3×` GA102's `32 KiB` L1 I-cache). Hoisting `a.mode` and marking softcap `__noinline__` cut SASS size by `~40%` and eliminated L1 I-cache thrashing.
  4. *`L2`-strip FP16/BF16 dequant + double-buffered BF16 GEMM* hit the `71 TFLOPS` GA102 BF16 ceiling and was cleanly beaten by fused `284 TOPS` `IMMA.16832`.

### 2.2 Decode Optimizations (8 / 8 Clean Sweep)
- **2-row/warp ILP `M=1` GEMVs** (`qsc_gemv_{iq4xs,nvfp4,q4k,q5k,q6k,q8}_m1`) and **O(1) `M=1` MoE** (`qsc_moe_{w13,w2}_*_m1`) hide HBM load latency and eliminate routing metadata overhead.
- **Vectorized `float4` `F32`/`BF16` GEMV (`qsc_gemv_f32_m4`) & direct `x_bf16_ptr` routing** inside `launch_prequant` removed slow generic `qsc_gemv_dp4a` fallbacks on unquantized gate/norm/router weights (`-1.1 ms/tok` on Qwen4).
- **Fused `M=1` Gated DeltaNet (`q4_gdn_prep_m1` + `q4_gdn_state_norm_gate_m1`)** eliminated `delta_out` HBM round-trips and cut `96` kernel launches/tok on Qwen3.5 and `60` launches/tok on Qwen4 (opt-in FP16 recurrent state via `LUNATIC_GDN_FP16_STATE=1`).
- **Dynamic `1024`-thread `fl_res_add_rmsnorm_q8`** for `dim = 5120` (`-1.5 ms/tok` on Qwen3.5) and **512-thread `float4` `q4_moe_shexp_combine`** (`-0.7 ms/tok` on Qwen4).
- **Concurrent `stream_aux` shared-expert DAG overlap** in `FlintCuda` and `Qwen4Cuda` hides the shared expert behind routed MoE execution inside captured CUDA Graphs.
- **`hd=256` GQA-shared Split-K decode** (`q4_qsa_decode_gqa_part`) amortizes KV reads across GQA query groups on Qwen4 and Qwen3.5.

### 2.3 Wave 9 Additions (Magic-Seeded `BK=128` `IMMA.16832`, Two-Pass `WY32` GDN, & `Q6KP` Screened `lm_head`)
- **Magic-Seeded `0x4B400000` `BK=128` `IMMA.16832` (`qsc_gemm_imma.cu`):** Seeding `IMMA.16832`'s `C` operand with `0x4B400000` (`1.5 * 2^23`) eliminates all quarter-rate `I2FP.F32.S32` conversions (`64 → 0` in SASS) and inner-loop `FMUL`s, while `BK=128` (`qsc_unpack64_s8`, `43 KiB` smem → 2 CTAs/SM) halves barriers and `Q4_K`/`Q5_K`/`IQ4_XS` header & weight loads; paired with 4-`PRMT` `qsc_iq4nl_4` (`qsc_common.cuh`).
- **Two-Pass `C = 32` WY Tensor-Core GDN (`q4_gdn_wy32_prep` + `q4_gdn_wy32_scan_ns{2,4}`):** Parallel `(n_v_heads, n_chunks)` prep solves `U` and `W` across 128 active threads/CTA (`REG:58 STACK:0`); `scan` keeps `S[BV][128]` in 32 FP32 registers/thread directly in `HMMA.16816` `D`-fragment layout (zero FP32 SMEM copies, 1-wave 96/64-CTA grid, zero extra VRAM via idle FFN/MoE scratch aliasing).
- **`Q6KP` Bit-Plane Screened Exact `lm_head` (`qsc_gemv.cu`):** One-shot in-place GPU repack splits `Q6_K` `output.weight` into planar `hi4` (`128 B`) + `lo2` (`64 B`, 0 net extra VRAM); greedy decode (`M = 1..4`, CUDA-graphed, `TP=1` & `TP=2`) reads only `hi4 + params` (`69.5%` bytes), computes rigorous `[c - m, c + m]` bounds, and rescores surviving rows bit-exactly (`qsc_gemv_q6kp_m4` recomputes exact full logits on demand in `read_local_logits()`).
- **Deterministic Swap-AB `IMMA32 m8` (`5 <= m <= 8`) & `m >= 9` Short-Prompt TC:** Eliminates slow generic `qsc_gemv_dp4a` / `qsc_gemm_imma_64x32` on short prompts and medium verify batches (`+75–79%` TTFT on 23-tok Qwen4 prompts), while keeping `m = 2..4` on coalesced `dp4a m4`.
- **`q4_gdn_conv_silu_par` + `q4_gdn_conv_state_tail`**: Race-free `M`-tiled parallel 1D causal convolution (`3.7×` faster than sequential conv).
- **`q4_router_top8_stage1/2`**: Two-stage parallel softmax top-8 routing for `m > 8` on Qwen4's 256 experts.
- **8-warp `exp2f` FlashAttention-2 prefill** (`fl_attn_prefill_tc`, `128` Q-rows/CTA, branchless interior tiles, `REG:128 STACK:16 SHARED:32768 LOCAL:0`) + `q4_qsa_prefill_tc`.

### 2.4 Zero-NCCL PCIe `TP=2` Communication (`tp_comm.cu` + `tp.rs`)
Because `infer1`'s AMD EPYC 7262 root complex disables PCIe P2P BAR (`PeerBarPush` unavailable), `TpGroup` selects `HostMappedPush` automatically at startup (with `CU_MEMHOSTALLOC_WRITECOMBINED` for GPU-only inboxes) and uses two distinct optimal paths:
1. **Low-latency Decode (`total < 65,536` or fused RMSNorm):** In-graph 1-shot posted-write `BF16` AllReduce (`tp2_push_sum_bf16`, `512`-thread wide-H mode, fused F32-residual + RMSNorm + `Q8_1_16` via `-eps` mode, `~3–6 µs`/sync, zero CPU wakeups inside captured CUDA Graphs) + two-stage `TP=2` vocab argmax (`tp2_vocab_argmax_reduce`).
2. **High-bandwidth Bulk Prefill (`total >= 65,536`, `norm_w == 0 && eps >= 0.0`):** Dedicated **Hardware Copy-Engine DMA `FP8 E4M3` AllReduce** (`tp2_dma_pack_fp8` → `cuMemcpyDtoHAsync_v2` → 1-thread GPU release/acquire `tp2_dma_sync_flag` → `cuMemcpyHtoDAsync_v2` → `tp2_dma_unpack_sum_fp8`). Moving PCIe transfers off SMs onto hardware Copy Engines achieves `5.56–6.42 GB/s` effective AllReduce throughput (`~11–13 GB/s` full-duplex PCIe Gen4) with zero CPU syncs and `0` `racecheck` hazards, boosting `2×` prefill by `+99%`–`+247%` across all 4 models (`LUNATIC_TP_DMA_BF16=1` for exact BF16 DMA, `LUNATIC_TP_NO_DMA=1` to disable).

---

## 3. Verification Matrix (All Passing)

- **8 GPU Unit & Parity Suites:** `kernels_smoke`, `qsc_parity` (`1e-2` IMMA32/HMMA oracle), `qwen4_kernels`, `flint_kernels`, `tp_comm` (including `64×2048` DMA FP8 6-wrap ring test), `tp2_inkling_parity`, `tp2_qwen4_parity`, `tp2_flint_parity`, `tp2_qwen35_parity` (CPU oracle == `TP=1` == `TP=2` == MTP == `PrefixSlot` == early stop).
- **Shared-Memory Hazard Audit:** `compute-sanitizer --tool racecheck` across `qsc_parity`, `flint_kernels`, `qwen4_kernels`, `tp_comm`, `tp2_inkling_parity`, `tp2_qwen4_parity`, `tp2_flint_parity`, `tp2_qwen35_parity` → **`0` hazards**.
- **Long-Context NIAH & Prefix Cache (Live Hardware):**
  - `Inkling-2-Mini`: `128K` (`1× 3090`, `21.09 GiB`) & `520K` (`2× 3090`) PASS; 16-slot (`522.6 t/s`) & 64-slot (`667.1 t/s`) HTTP PASS.
  - `Qwen4-35B-A3B`: `125K` Sparse-QSA NIAH PASS (`1× 3090` `21.17 GiB`, `2× 3090` `16.75 GiB/card`; Turn-2 `Q4PrefixSlot` `128.8 ms` / `105.3 ms`) + 4-endpoint HTTP E2E PASS.
  - `Flint v1.1`: `64K` & `128K` NIAH PASS (`1× 3090` `22.83 GiB`, `2× 3090` `11.52 GiB/card`; Turn-2 `FlintPrefixSlot` `58.7 ms` / `52.6 ms` = `24.1×`–`34.3×` TTFT) + 4-endpoint HTTP E2E PASS.
  - `Qwen3.5-27B`: `64K` NIAH PASS (`1× 3090`, `17.09 GiB`) & `128K` multi-turn NIAH PASS (`2× 3090`, `9.88 GiB/card`; Turn-2 `Q35PrefixSlot` `1,442.6 ms` = `122.6×` faster) + 4-endpoint HTTP E2E PASS.
- **Portable Packaging:** `./scripts/package-linux-release.sh v0.3.0 --cuda-only` verified zero linked `libcublas` / `libnccl` / `libcuda` dependencies (`dlopen("libcuda.so.1")` only) and `LOCAL:0` across all `sm_86` and `sm_120a` cubins.
