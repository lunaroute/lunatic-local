# NVIDIA GeForce RTX 5060 Ti 16GB (`1×` & `2×` PCIe `TP=2`) — Architecture & Verified Benchmarks

**Date:** 2026-12-13  
**Design Spec:** `docs/superpowers/specs/2026-12-13-rtx5060ti-16gb-opt-design.md`  
**Hardware Tested:** Vast.ai `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`16,311 MiB` GDDR7 each @ `448 GB/s`, `sm_120a`, `36 SMs`, `32 MiB L2`), AMD EPYC 7B13 (`256` vCPUs, `251 GiB` RAM), `SYS` cross-socket PCIe x8 topology (zero NVLink, zero P2P BAR -> automatic `HostMappedPush`), driver `580.126.09`, CUDA `13.0.48`, `rustc 1.100.1`.  
**Baseline:** Clean upstream `llama.cpp` `5e2a182` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`, `-sm layer` on `2×`).

---

## 1. Engineering Changes Summary

1. **`< 20 GiB` VRAM & `36-SM` Dynamic Runtime Policies:**
   - Added VRAM-aware `default_prefill_chunk` (`512` @ `TP=1`, `1024` @ `TP=2`), `default_prefix_slots`, early `Q8_0` KV (`Qwen4` / `Qwen3.5`) & `FP8 E4M3` KV (`Inkling`), optional `FP16` GDN state when free headroom `< 3 GiB`, and dynamic free-VRAM PLE sizing (`should_auto_vram_ple_tp2_gib` with `1.5 GiB` safety margin) so `2× 16 GB` never OOMs on `IQ4_XS`.
   - Fixed `compute_prefill_split_k` (`(sm_count / 2).max(16)`), `qsc_q6kp_rescore` grid (`sm_count.max(36)`), and `qwen4_runner` persistent grid / `hc_down` Split-K / QSA `num_splits` for `36 SMs` without changing RTX 5090 / 3090 / A6000 behavior.
   - Wired Blackwell PDL (`lf_pdl_wait`/`lf_pdl_launch` + `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`) across `flint_ops.cu`, `flint.rs`, `qwen35.rs`, and fast `.qsc` MoE decode kernels.
2. **Dense & MoE 1–3 Bit + `Q2_K`/`Q3_K`/`Q6_K` `.qsc` Kernel Specialization:**
   - Added `qsc_q2k_sub32`, `qsc_q3k_sub32`, `qsc_q6k_sub32` in `qsc_common.cuh`.
   - Added dense `2-row M=1`, `M=2..4`, `M=1` Split-K, and `BK=128` `IMMA32` (`128×128`) kernels for `IQ1_S/M`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ4_NL`, `Q2_K`, and `Q3_K`.
   - Added `Q2_K`/`Q3_K`/`Q6_K` MoE `M=1`, `dp4a`, and `IMMA32` kernels plus non-O1 `IQ1/IQ2/IQ3` `dp4a` MoE fallbacks (`+38.4%` on `1× Inkling UD-IQ3_XXS + DSpark`).
3. **Native Blackwell `sm_120a` `NVFP4` `.qsc` Prefill Kernels:**
   - Added lossless W4A8 `qsc_gemm_imma32_nvfp4_128x128` plus `#if LF_ARCH >= 1200` `OMMA.SF.16864` (`m16n8k64` `e2m1 × e2m1`) dense & MoE kernels with `#else` `HMMA` fallback on `sm_86`.
   - Live RTX 5060 Ti A/B proved grouped 256-expert `Flint-v1.1-NVFP4` (`M_e = 24`) is weight-bandwidth bound, where `HMMA.BF16` MoE beats dynamic-quant `m16n8k64` MoE by `+38%` (`5,116.9` vs `3,711.0 t/s` `pp2048`), so `qsc_moe_{w13,w2}_nvfp4_sm120` is gated on compute-bound `M_e >= 64`.
4. **Native HF `Qwen4-35B-A3B-NVFP4` + `DFlash2` PCIe `TP=2`:**
   - Added `Qwen4HfConfig::sharded(2)`, `Qwen4Weights::load_sharded` (contiguous grouped GDN heads `hk = hv / (nv / nk)`, sharded QSA heads with replicated indexer, 16-aligned NVFP4/FP8/BF16/F32 MoE & shared experts, vocab-parallel `lm_head`, shared host-mapped `embed_w`), `Qwen4DFlash2::load_ex` mmap shortlist builder, in-graph `Tp2Comm` AllReduce & vocab argmax/sampling, `Tp2Qwen4Hf` coordinator, and `serve` `--tp 2` integration.
5. **Live-Discovered Correctness & Tuning Fixes (Task 6):**
   - Fixed warp-divergent `__shfl_sync(0xffffffffu, ...)` deadlocks on non-multiple-of-1024 `K` (e.g. Inkling `hidden = 2304`, `n_b32 = 72`) across `qsc_gemv_2row_m4_impl`, `qsc_moe_w13_q5k_m1`, `qsc_moe_w13_iq4xs_o1_16_impl`, `qsc_q4kp_warp_exact_dot`, and `qsc_q4kp_screen_m1` using `unsigned act_mask = __activemask();` plus CSR `(act_kind & 0x100) == 0` support in `qsc_moe_w13_q5k_m1`.
   - Restored 2-slot SWA prefix cache (`~10 MiB/slot`) in `FlintCuda` (`0.0% -> 99.2%` hit, `10.6×` TTFT).
   - Retained Blackwell L2 prefetch on `>= 32 MiB` L2 after live A/B proved `+4.3%` on `2×` Inkling HF speculative decode (`240.75 -> 251.01 tok/s`) and `+2.4%` on plain decode (`108.72 -> 111.29 tok/s`).

---

## 2. Verification & Portability Matrix

| Check | Result |
|---|---|
| `ldd target/release/lunatic-local` | `libgcc_s.so.1`, `libm.so.6`, `libc.so.6` only — **0** `libcublas` / `libnccl` / `libcudart` |
| Max `GLIBC` symbol version | **`GLIBC_2.34`** (`<= 2.35` Ubuntu 22.04 portable) |
| `ptxas --verbose` (`flint_ops.cu`, `qsc_gemv.cu`, `qsc_gemm_imma.cu`) | **`STACK:0, LOCAL:0`** on **both** `sm_120a` and `sm_86` |
| Full CUDA + CLI budget test suite (`cargo test -p cuda --features cuda` + `budget`) | **77 / 77 PASSED** (`0` failures across 15 test binaries, incl. real `2×` `tp2_qwen4_hf_parity`) |
| `compute-sanitizer --tool racecheck` (`flint_kernels`, `qwen4_kernels`, `tp_comm`, `tp2_qwen4_hf_parity`, `qsc_parity` new kernels) | **`0 hazards displayed (0 errors, 0 warnings)`** across all 7 suites |
| Live HTTP E2E (`/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, `/v1/systemone`) | **PASS** on both `1×` (`Qwen4 UD-IQ2_M`) and `2×` (HF `Qwen4-NVFP4 + DFlash2`) |

---

## 3. Complete Verified Benchmark Summary (`1×` & `2×` RTX 5060 Ti 16GB vs `llama.cpp` `5e2a182`)

| Family | GPUs | Model / Quant | `pp512` (t/s) | `pp2048` (t/s) | `tg` Plain (t/s) | `tg` Spec (t/s) | `llama.cpp` `tg` (t/s) | Decode Speedup | NIAH | VRAM / Card |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| **Qwen4-35B-A3B** | `1×` | `UD-IQ2_M` (2-shard) | **2,979.8** | **2,893.3** | **123.62** | **201.68** *(MTP)* | 79.98 | **2.52×** | **60K PASS** (`325×` T2) | 14.27–15.12 GiB |
| **Qwen4-35B-A3B** | `2×` | `UD-IQ3_XXS` (2-shard) | **3,460.6** | **4,061.6** | **166.24** | **234.26** *(MTP)* | 82.35 | **2.84×** | — | 9.27–9.29 GiB |
| **Qwen4-35B-A3B** | `2×` | `UD-IQ4_XS` (2-shard) | **3,073.4** | **3,793.1** | **142.23** | **219.01** *(MTP)* | 86.90 | **2.52×** | **125K PASS** (`694×` T2) | 10.74 GiB *(11.44 @ 128K)* |
| **Qwen4-35B-A3B** | `2×` | **HF `NVFP4` + `DFlash2`** | **4,012.9** | **4,777.8** | **138.5–140.1** | **220.0** *(code)* / **339.4** *(JSON)* | *N/A* | **Up to 339.4 t/s** | **124K PASS** | 11.32 GiB *(11.85 @ 128K)* |
| **Flint v1.1** | `1×` | `UD-IQ2_XXS` | **3,654.2** | **3,688.4** | **179.09** | — | 126.93 | **+41.1%** | — | 11.77 GiB |
| **Flint v1.1** | `1×` | `UD-Q2_K_XL` | **3,598.9** | **3,666.4** | **170.47** | — | 119.60 | **+42.5%** | — | 13.04 GiB |
| **Flint v1.1** | `2×` | **`NVFP4`** | **4,057.5** | **5,116.9** | **221.74** | — | 117.20 | **1.89×** | **118K PASS** (`10.6×` T2) | 10.96 GiB *(11.63 @ 128K)* |
| **Inkling-2-Mini** | `1×` | GGUF `UD-IQ3_XXS` + `dspark` | **2,105.3** | **2,440.1** | **73.64** | **123.03** *(DSpark)* | 66.92 | **1.84×** | — | 14.05 GiB |
| **Inkling-2-Mini** | `2×` | GGUF `UD-IQ4_XS` + `dspark` | **2,770.4** | **3,657.5** | **111.03** | **217.42** *(DSpark)* | 34.79 *(OOM spill)* | **6.25×** | — | 10.09 GiB |
| **Inkling-2-Mini** | `2×` | **HF Safetensors + `mtp`** | **3,202.5** | **3,857–4,052** | **111.29** | **251.01** *(MTP)* | 34.79 *(GGUF)* | **7.21×** | **124K PASS** (`126.1 t/s` @ 121K) | 10.83 GiB *(12.00 @ 128K)* |
| **Qwen3.5-9B** | `1×` | `Q8_0` | 3,478.3 | 3,381.1 | **47.54** | — | 47.13 | **+0.9%** (`94.2%` BW) | — | 8.70 GiB |
| **Qwen3.5-27B** | `1×` | `UD-IQ2_XXS` | **1,038.0** | **1,008.5** | **40.99** | — | 34.58 | **+18.5%** | — | 9.31 GiB |
| **Qwen3.5-27B** | `1×` | `UD-IQ3_XXS` | 947.8 | 924.9 | **33.83** | — | 30.36 | **+11.4%** | — | 11.96 GiB |
| **Qwen3.5-27B** | `1×` | `Q3_K_S` | 771.9 | 756.0 | **33.13** | — | 30.61 | **+8.2%** | — | 12.76 GiB |
| **Qwen3.5-27B** | `2×` | `IQ4_XS` | **1,438.6** | 1,533.6 | **49.01** | — | 26.80 | **1.83×** | **114K PASS** | 8.31 GiB *(9.91 @ 128K)* |
| **Qwen3.5-27B** | `2×` | `Q4_K_M` | **1,300.6** | 1,382.2 | **44.34** | — | 24.22 | **1.83×** | — | 9.14 GiB |
| **Qwen3.5-27B** | `2×` | `Q6_K` | **1,057.4** | 1,122.3 | **34.56** | — | 18.62 | **1.86×** | — | 11.55 GiB |
