# NVIDIA RTX 5060 Ti 16GB (`sm_120a`) `1×` & `2×` PCIe Optimization Design (`lunatic-local`)

**Date:** 2026-12-13  
**Target Hardware:** `1×` (`TP=1`, 16 GiB GDDR7 @ 448 GB/s, 36 SMs, 32 MiB L2, 180 W) and `2×` (`TP=2`, 32 GiB GDDR7 @ 896 GB/s aggregate, 72 SMs, PCIe Gen5/Gen4 x8, no NVLink) NVIDIA GeForce RTX 5060 Ti 16GB (Blackwell GB206, Compute Capability `12.0` / `sm_120a`)  
**Test Host:** Verified Vast.ai `2× RTX 5060 Ti 16GB` (`gpu_ram >= 15 GiB`, CUDA `13.0+`) instance, destroyed immediately after verification and benchmark collection.  
**Scope:** All 4 existing CUDA model families (`Inkling-2-Mini` HF + GGUF, `Qwen4 / Swift-Qwen4` GGUF, `Flint v1.1` GGUF, `Qwen3.5/3.8` dense 4B/9B/27B GGUF) **plus** PCIe `TP=2` for native HF `Qwen4-35B-A3B-NVFP4` + DFlash2 (`qwen4_runner.rs`), across all relevant `1×` and `2×` quantizations.

---

## 1. Intent & Why

`lunatic-local`'s native CUDA backend (`sm_120a + sm_86`, zero `cuBLAS`, zero `NCCL`) was tuned on three higher-VRAM / higher-SM tiers: RTX 5090 (`170 SMs`, `32 GiB`, `96 MiB` L2, `1,792 GB/s`), RTX 3090 (`82 SMs`, `24 GiB`, `6 MiB` L2, `936 GB/s`), and RTX A6000 (`84 SMs`, `48 GiB`). The **RTX 5060 Ti 16GB** is an affordable, widely available Blackwell (`sm_120a`) consumer card with **four distinct constraints and opportunities** that current defaults handle poorly:

| Hardware Parameter | **1× RTX 5060 Ti 16GB** | **2× RTX 5060 Ti 16GB (`TP=2`)** | RTX 3090 (`sm_86`) | RTX 5090 (`sm_120a`) | Impact on `lunatic-local` |
|---|---:|---:|---:|---:|---|
| **ISA / CC** | `sm_120a` (`12.0`) | `2 × sm_120a` | `sm_86` (`8.6`) | `sm_120a` (`12.0`) | Native Blackwell `FP4` (`m16n8k64`), `FP8` (`m16n8k32`), `INT8 IMMA`, `PDL` |
| **SM Count** | **`36 SMs`** | **`72 SMs`** | `82 SMs` | `170 SMs` | 4.7× fewer SMs than 5090; 170-SM grids, `max(32)` Split-K floors, and 8-CTA L2 prefetchers oversubscribe or waste SMs |
| **VRAM (Total / Usable)** | **`16.0 / ~15.4 GiB`** | **`32.0 / ~30.8 GiB`** | `24.0 / ~23.6 GiB` | `32.0 / ~31.4 GiB` | Tight 15.4 GiB ceiling on `1×` demands aggressive KV/state compaction & 1–3 bit quants (`IQ1`–`IQ3`, `Q2_K`/`Q3_K`); `2×` matches 5090's 32 GiB capacity |
| **DRAM Bandwidth** | **`448 GB/s`** | **`896 GB/s`** | `936 GB/s` | `1,792 GB/s` | Decode is strictly bandwidth-bound on `1×` (making low-bit quants + PDL + zero-overhead GEMVs decisive) and scales cleanly on `2×` |
| **L2 Cache** | **`32 MiB`** | `2 × 32 MiB` | `6 MiB` | `96 MiB` | 3× smaller than 5090; Inkling's `>= 32 MiB` L2 prefetch gate fires aggressively on 5060 Ti |
| **Tensor Core Rates** | `~380 T` FP4 / `~190 T` FP8/INT8 / `~47 T` BF16→F32 | `2×` | `284 T` INT8 / `71 T` BF16 | `~1,676 T` FP4 / `~838 T` FP8/INT8 / `~209 T` BF16 | `.qsc` `NVFP4` currently hits quarter-rate `47 T` BF16 `HMMA` instead of native `~380 T` Blackwell `FP4` MMA |

We want `1×` and `2×` RTX 5060 Ti 16GB to be a first-class, tuned, verified `lunatic-local` target across all models and quantizations that fit `16 GiB` and `32 GiB`, with documented recipes and benchmark results.

---

## 2. Per-Model & Quantization Matrix (`1× 16 GiB` vs. `2× 16 GiB`)

| Model Family | **`1× RTX 5060 Ti 16GB` (`~15.4 GiB` usable)** | **`2× RTX 5060 Ti 16GB` (`~30.8 GiB` usable, `TP=2`)** |
|---|---|---|
| **Qwen4-35B-A3B & Swift-Qwen4-35B-A3B (`qwen4exp`, GGUF)** | `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS` (+ `IQ1_S`/`IQ1_M` extreme low-bit) with `Q8_0` KV, compact chunk/prefix, host PLE | `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q4_K_M`, `Q5_K_M` (+ auto `VramSharded` `IQ4_NL` PLE on compact trunks where `trunk/2 + 5.76 GiB` fits `< 15.4 GiB/card`!) |
| **Qwen4-35B-A3B-NVFP4 + DFlash2 (`qwen4`, HF safetensors)** | *Does not fit (`~21.1 GiB`)* | **Fits cleanly (`~11 GiB/card` at `TP=2`)** with native `m16n8k64` `NVFP4` + block-8 DFlash2 speculative decoding |
| **Flint v1.1 (39.8B / 2.5B active, `flint`, GGUF)** | `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S` (`~10–14 GiB`) with `Q8_0` KV | **Native `NVFP4`** (`~11.6 GiB/card` @ 32K, `~12.5 GiB/card` @ 128K), `IQ3_S`, `IQ4_XS`, `Q4_K_M` |
| **Inkling-2-Mini (`inkling2_loop`, GGUF & HF)** | GGUF `IQ2_S`, `IQ3_XXS`, `IQ3_S`, tight `IQ4_XS` (`FP8` KV auto-enabled on `< 20 GiB`) + `dspark` | **HF native safetensors (`NVFP4`+`MXFP8`, `~9.9 GiB/card` @ 32K + `mtp.safetensors`)**, GGUF `NVFP4` / `IQ4_XS` / `Q4_K_M` / `Q6_K` + `dspark` |
| **Qwen3.5 / Qwen3.8 Dense (`qwen35`: 4B, 9B, 27B GGUF)** | **4B/9B:** `Q4_K_M`, `IQ4_XS`, `Q5_K_M`, `Q6_K`, `Q8_0`. **27B:** `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, `Q3_K` (`Q8_0` KV + compact GDN) | **27B:** `IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q6_K` (`~1.8×` bandwidth scaling + MTP). **9B:** `Q8_0` / `BF16` long-ctx |

---

## 3. Goals, Non-Goals, and Anti-Goals

### Goals
1. **16 GiB & 36-SM Blackwell policies (`1×` & `2×`):**
   - Add `< 20 GiB` auto-policies across `runtime.rs`, `qwen4.rs`, `qwen35.rs`, `flint.rs`, `runner.rs`, `serve/src/lib.rs`, and `cli/src/budget.rs`: early `Q8_0`/`FP8` KV, compact prefix-slot counts (`1` when tight on `< 20 GiB`), optional `FP16` GDN state when tight, and accurate `lunatic-local info` reporting.
   - Lower `should_auto_vram_ple_tp2`'s hardcoded `17 GiB` floor to dynamic free-VRAM math so `2× 16 GiB` automatically promotes `IQ4_NL` PLE into VRAM whenever `trunk_per_card + ple_per_card + kv + margin <= free_min_bytes` (e.g. `Swift-Qwen4 IQ2_S` / `IQ3_XXS`), while staying OOM-safe for larger trunks (`IQ4_XS`, `Q4_K_M`).
   - Fix 36-SM heuristics: `compute_prefill_split_k` (`(sm_count / 2).max(32)` → proportional to `sm_count`), `Inkling` L2 prefetcher gate (`l2_bytes >= 32 MiB` → profile & gate for 36-SM / 32 MiB L2), `qsc_q6kp_rescore` grid, and `PDL` enablement across `FlintCuda` and `Qwen35Cuda`.
2. **Full quantization kernel coverage for `1×` and `2×`:**
   - **Dense (`QscLinear`):** Add specialized `M=1` 2-row GEMV, `M=2..4` verify GEMV, and `BK=128` `IMMA32` dense prefill kernels for `IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q2_K`, `Q3_K` (closing the gap that currently leaves 1–3 bit dense models on slow generic fallback).
   - **MoE (`QscMoeExperts`):** Add missing `Q2_K`, `Q3_K`, and `Q6_K` specialized MoE `M=1` / `M=2..4` / `IMMA32` kernels where needed for 1×/2× quants, and ensure `PDL` is wired cleanly on `sm_120a`.
   - **Native Blackwell `NVFP4` `.qsc` prefill:** Add `sm_120a`-gated native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` (`OMMA.SF`) dense & grouped MoE prefill kernels (with `sm_86` keeping existing `IMMA`/`HMMA` intact), moving `Flint v1.1` `NVFP4` (`2× 16 GiB`) and `Inkling` GGUF `NVFP4` off quarter-rate `47 TFLOPS` BF16 `HMMA` onto full-rate Blackwell FP4 Tensor Cores.
3. **HF `Qwen4-35B-A3B-NVFP4` + DFlash2 PCIe `TP=2` (`qwen4_runner.rs`):**
   - Shard `Qwen4Weights` across `TP=2` (column-parallel QKV/GDN/gate-up, row-parallel O/SSM-out/down, vocab-parallel `lm_head`, replicated norms/routers/DFlash2 drafter) reusing `Tp2Comm` (`tp_comm.cu` / `tp.rs`) inside captured CUDA Graphs (`m=1` & `w=8` DFlash2 verify).
   - Replace hardcoded `170` persistent grid floor and 170-SM Split-K assumptions in `qwen4_runner.rs` with `kernels.sm_count`-aware sizing so both `1× 5090` (`170 SMs`) and `2× 5060 Ti` (`2 × 36 SMs`) run optimally.
4. **Live verification, parity, and recipes:**
   - Rent a verified `2× RTX 5060 Ti 16GB` Vast.ai host, run baseline vs optimized profiles across `1×` and `2×` for all 5 engines and key quants, benchmark against clean upstream `llama.cpp` CUDA `sm_120`, pass all CUDA unit/parity tests + `compute-sanitizer --tool racecheck` (`0` hazards) + long-context NIAH, publish `recipes/*/*-rtx5060ti.md` and `docs/superpowers/specs/2026-12-13-rtx5060ti-16gb-benchmarks.md`, and destroy the instance.

### Non-Goals
- Porting `qwen35moe` (`Qwen3.5/3.6-35B-A3B`) to `crates/cuda` (kept out of scope per chosen Option #2).
- `TP > 2` (e.g. 4× 5060 Ti) or pipeline parallelism.
- Adding `cuBLAS`, `NCCL`, or breaking `GLIBC <= 2.35` static portability.

### Anti-Goals
- Regressing RTX 5090 (`170 SMs`), RTX 3090 (`sm_86`, `24 GiB`), or RTX A6000 (`sm_86`, `48 GiB`) performance or OOM safety — all `16 GiB` and `36-SM` policies must be dynamically gated on `total_vram`/`free_vram` and `sm_count`, and all `sm_120a` native FP4 paths must compile cleanly under dual-arch `sm_120a + sm_86` with `#if __CUDA_ARCH__ >= 1200` guards.
- Keeping any kernel tweak that doesn't show a real A/B win on live RTX 5060 Ti hardware or introduces register spills (`LOCAL:0`, `STACK:0` required on hot kernels).

---

## 4. Approaches Considered

1. **Approach 1 — Existing 4 CUDA Engines Only (`Inkling`, GGUF `Qwen4`, `Flint`, `Qwen3.5`)**  
   Lowest risk and shortest diff, but leaves HF `Qwen4-35B-A3B-NVFP4` + block-8 DFlash2 completely unusable on `2× RTX 5060 Ti 16GB` despite 32 GiB aggregate VRAM and native Blackwell FP4 silicon.
2. **Approach 2 — Existing 4 CUDA Engines + Full Low-Bit & Native `NVFP4` Quant Kernels + HF `Qwen4-35B-A3B-NVFP4` DFlash2 `TP=2` *(Selected)***  
   Captures every RTX 5060 Ti 16GB sweet spot across both `1×` (`IQ1`–`IQ3`/`Q2_K`/`Q3_K` dense+MoE, compact 16 GiB VRAM policies) and `2×` (`IQ4_XS`/`Q4_K_M`/`Q6_K`, native Blackwell `NVFP4` for `Flint`, and HF `Qwen4-NVFP4` + DFlash2 `TP=2`), without expanding into a brand-new `qwen35moe` engine.
3. **Approach 3 — Approach 2 + Native CUDA `qwen35moe`**  
   Adds a full new CUDA architecture engine; better scoped as its own follow-up project.

---

## 5. Architecture & Workstreams

### Workstream 1: 16 GiB VRAM & 36-SM Blackwell Runtime Policies
- **`crates/cuda/src/runtime.rs`:** Update `default_prefill_chunk(tp_size, total_vram_bytes)` and `default_prefix_slots(total_vram_bytes, ctx_len)` for `< 20 GiB` cards (`1` prefix slot on `< 20 GiB` when `tp_size == 1`, `chunk = 512` on `1× 16 GiB`, `chunk = 1024` on `2× 16 GiB` when headroom permits).
- **`crates/cuda/src/qsc_cuda.rs`:** Fix `compute_prefill_split_k` threshold from `(sm_count / 2).max(32)` to `(sm_count * 3 / 4).max(16)` (or `tiles < sm_count && tiles * 2 <= sm_count * 3 / 2` verified live) so 36-SM GPUs don't waste a Split-K reduce pass when `24..36` tiles already fill the chip; tune `qsc_q6kp_rescore` grid to `kernels.sm_count.max(36)`.
- **`crates/cuda/src/qwen4.rs`:**
  - Enable `kv_q8` automatically on `< 20 GiB` cards for all `ctx > 2048` (not only `> 8192`).
  - Lower `should_auto_vram_ple_tp2` hard floor from `17 GiB` to dynamic free-VRAM check (`free_min_bytes >= trunk_per_card + ple_per_card + kv_est + margin`, with `margin = 1.5 GiB` on `< 20 GiB` cards) so `2× 16 GiB` unlocks VRAM-resident `IQ4_NL` PLE on compact `IQ2_S`/`IQ3_XXS` trunks while remaining OOM-safe on larger trunks.
  - Scale `Q4PrefixSlot` count based on remaining free VRAM (`1` slot if tight on `1× 16 GiB`).
- **`crates/cuda/src/qwen35.rs` & `flint.rs`:**
  - Auto-enable `kv_q8` on `< 20 GiB` cards for `ctx > 2048`, auto-enable `gdn_fp16` on `< 20 GiB` `TP=1` when `free_after_weights` is tight (`Qwen3.8-27B` on `1× 16 GiB`), and cap prefix slots dynamically on free VRAM.
  - Wire `pdl_cfg` (`sm_90+` `PDL`) into `FlintCuda` (`flint_ops.cu`, `flint.rs`) and `Qwen35Cuda` (`qwen35.rs`) decode launches (`m <= 4`) to hide launch latency across 49–64 layers on Blackwell.
- **`crates/cuda/src/runner.rs` (`InklingCuda`):**
  - Gate `use_l2_prefetch` on `l2_bytes > (32 << 20) && kernels.sm_count >= 64` (profiled live on 5060 Ti; `INK_L2_PREFETCH=1` override) so 8-CTA prefetch doesn't starve a 36-SM / 32 MiB L2 chip.
  - Auto-enable `kv_fp8` on `< 20 GiB` `TP=1` cards even at `ctx <= 196K` so `Inkling` GGUF fits `1× 16 GiB` with generous context (`32K–64K`), and clamp `SingleSlot`/`Scratch` default chunk (`512`–`1024`) on `< 20 GiB`.
- **`crates/cli/src/budget.rs` & `crates/serve/src/lib.rs`:** Mirror all `< 20 GiB` policies (`Q8_0`/`FP8` KV, `should_auto_vram_ple_tp2_gib`, `eff_chunk`, HF `Qwen4` `TP=2` dispatch).

### Workstream 2: Full Low-Bit & Mid-Bit Quantization Kernel Matrix (`qsc_gemv.cu`, `qsc_gemm_imma.cu`, `qsc_cuda.rs`)
- **Dense `M=1` 2-row GEMV (`qsc_gemv_2row_m1_impl`) & `M=2..4` verify GEMV (`qsc_gemv_dp4a_impl` / `2r_m{2,3,4}`):**
  - Instantiate and dispatch specialized kernels for **`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_NL`, `Q2_K`, `Q3_K`** (reusing existing `qsc_common.cuh` block decoders + SMEM-grid preloading where profitable, zero spills `STACK:0`).
  - Add `M=1` `qsc_gemv_m1_splitk_impl` for `IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XXS`/`IQ4_NL`/`Q3_K` so narrow long-K matrices (`hc_down`) on `1×`/`2×` 5060 Ti stay saturated.
- **Dense `BK=128` `IMMA.16832` Prefill (`qsc_gemm_imma32_128x128_impl`):**
  - Extend `qsc_unpack64_s8` / `qsc_gemm_imma32_128x128` to cover **`IQ1_S`, `IQ1_M`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`, `Q2_K`, `Q3_K`** (joining already-present `IQ3_S`, `IQ3_XXS`, `IQ4_NL`, `IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`).
- **MoE (`QscMoeExperts`):**
  - Add missing **`Q2_K`, `Q3_K`, `Q6_K`** specialized `m1` / `dp4a` / `imma32` instantiations (completing coverage alongside existing `IQ1_*`, `IQ2_*`, `IQ3_*`, `IQ4_*`, `Q4_K`, `Q5_K`, `Q8_0`, `NVFP4`) and verify `PDL` is enabled on all `M=1` / `M=2..4` MoE kernels on `sm_120a`.

### Workstream 3: Native Blackwell `sm_120a` `NVFP4` (`OMMA.SF.16864`) `.qsc` Prefill
- On `sm_120a`, `.qsc` `Canonical::Nvfp4` already stores packed `E2M1` nibble codes (`STREAM_CODES`) + `UE4M3` block-16 scales (`STREAM_PARAMS`) + optional per-tensor/per-expert `.scale`.
- Fix `qsc_cuda.rs` so `sm_120a` never routes `NVFP4` dense or MoE prefill through quarter-rate `HMMA.16816.F32.BF16` (`47 TFLOPS` on 5060 Ti):
  - Quantize prefill activations `x_bf16` on the fly to `NVFP4` (`E2M1` + `UE4M3` block-16 scales, reusing `inkling2_moe_sm120.cu`'s fast `cvt.rn.satfinite.e2m1x2.f32` helper) or stage directly into native `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64` tiles (`qsc_gemm_nvfp4_sm120_128x128`, `qsc_moe_w13_nvfp4_sm120`, `qsc_moe_w2_nvfp4_sm120`, gated on `#if __CUDA_ARCH__ >= 1200`).
  - Keep `sm_86` untouched (`IMMA.16816` / `HMMA.16816`), verified by dual-arch parity tests (`sm_120a` vs CPU oracle and `sm_86`).

### Workstream 4: HF `Qwen4-35B-A3B-NVFP4` + DFlash2 PCIe `TP=2` & 36-SM Tuning
- **`crates/cuda/src/qwen4_weights.rs`:** Add `(rank, tp_size)` sharding to `Qwen4Weights::load`:
  - Column-parallel: QSA `w_q/k/v` (by KV/Q heads), GDN `in_proj_qkv`/`z`/`a`/`b` (using modulo `khead = vhead % n_k_heads` matching `qwen35.rs`/`qwen4.rs`), routed & shared expert `gate_up_proj`.
  - Row-parallel: QSA `o_proj`, GDN `out_proj`, routed & shared expert `down_proj`, vocab-parallel `lm_head`.
  - Replicated: norms, HC projections, router weights, `embed_tokens` (`HostMapped` shared across both ranks), and `Qwen4DFlash2` drafter (`~0.8 GiB`).
  - Optional VRAM-sharded or host-mapped `PLE` (`PleTable` / `mmap` shared cleanly across both ranks).
- **`crates/cuda/src/qwen4_runner.rs` & `engine.rs` & `serve/src/lib.rs`:**
  - Integrate `Option<TpRankEndpoints>` (`Tp2Comm`) into `Qwen4Runner` with in-graph `tp2_push_sum_bf16` AllReduce after mixer `o_proj`/`ssm_out` and MoE `down_proj`, plus vocab-parallel `lm_head` argmax/top-k reduction — preserving 1-sync CUDA-Graphed `m=1` decode and `w=8` DFlash2 verify!
  - Fix 36-SM bugs: remove `.max(170)` clamp on `persistent_grid` (`line 1100`), scale `hc_down` Split-K and QSA `num_splits` by `kernels.sm_count`, and add lockstep `Tp2Qwen4Hf` coordinator in `engine.rs` wired into `serve/src/lib.rs` (`--tp 2` on HF Qwen4 directories).

### Workstream 5: Live Profiling, Verification, Recipes & Cleanup
- Rent a verified `2× RTX 5060 Ti 16GB` (`gpu_ram >= 15 GiB`, `CUDA >= 13.0`) Vast.ai instance.
- Profile baseline vs optimized across `1×` and `2×` RTX 5060 Ti 16GB for:
  - `Qwen4-35B-A3B` & `Swift-Qwen4-35B-A3B` (`1×`: `IQ2_S` / `IQ3_XXS`; `2×`: `IQ4_XS` / `Q4_K_M` + HF `NVFP4` + DFlash2)
  - `Flint v1.1` (`1×`: `IQ2_S` / `IQ2_XXS`; `2×`: native `NVFP4`)
  - `Inkling-2-Mini` (`1×`: GGUF `IQ3_S` / `IQ4_XS` + `dspark`; `2×`: HF safetensors + `mtp.safetensors` & GGUF `IQ4_XS`)
  - `Qwen3.5/3.8` (`1×`: 4B/9B `Q4_K_M`/`Q8_0` & 27B `IQ2_S`/`IQ3_S`/`Q3_K`; `2×`: 27B `IQ4_XS`/`Q4_K_M`/`Q6_K`)
- Benchmark head-to-head against clean upstream `llama.cpp` CUDA `sm_120`.
- Run full CUDA GPU test suite (including new tests for all added quant kernels, `sm_120a` `.qsc` `NVFP4` prefill, and HF `Qwen4` `TP=2` parity), `compute-sanitizer --tool racecheck` (`0` hazards), `ptxas --verbose` (`STACK:0, LOCAL:0`), and `128K` NIAH.
- Publish `recipes/*/*-rtx5060ti.md`, update `README.md`, write `docs/superpowers/specs/2026-12-13-rtx5060ti-16gb-benchmarks.md`, and destroy the Vast.ai instance immediately after.

---

## 6. What's Left to the Builder

- Selecting the exact Vast.ai `2× RTX 5060 Ti 16GB` offer (`gpu_ram >= 15 GiB`, fast disk/network, CUDA `13.0+`) and Docker image.
- Choosing exact `sm_count` / `l2_bytes` / `split_k` thresholds and accepting/rejecting individual kernel tweaks strictly on live `1×` & `2×` RTX 5060 Ti A/B numbers (`LOCAL:0`, exact parity, `0` `racecheck` hazards).
- Determining whether `Flint` / `Inkling` / `Qwen4` / `Qwen3.5` on PCIe Gen5/Gen4 x8 prefer `PeerBarPush` vs `HostMappedPush` and tuning `TP2` DMA thresholds from live PCIe measurements.
