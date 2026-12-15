# NVIDIA RTX 3090 (`sm_86`) `v0.4.7` Full-Model `TP=1` & `TP=2` Benchmark Sweep

**Date:** 2026-12-14  
**Base Commit:** `4657e39` (`v0.4.7`, incorporating PR #20 Wave 4, PR #22 RTX 5060 Ti/CUDA W4A8 `IMMA32` + all-quant kernels, and PR #23 `2× RTX 3090` QSA indexer L2 reuse, warp-histogram top-K, `FAST_RELEASE` register cache `n_u4 <= 1024`, and `chunk=2048` on 20+ GiB cards)  
**Hardware:** AMD EPYC 7262 (8C/16T, 125 GiB RAM) + 1× (`GPU 0`) & 2× (`GPUs 0,1` co-quadrant PCIe Gen4 PHB pair, `HostMappedPush`, zero NVLink, zero NCCL, zero cuBLAS) NVIDIA GeForce RTX 3090 (`sm_86`, 24 GiB GDDR6X @ `936 GB/s`), Driver `620.70.10`, CUDA `13.5`  
**Build:** Unified dual-arch (`sm_120a + sm_86`) release build (`cargo build --release --features vulkan,cuda`)

---

## 1. Qwen4-35B-A3B (`UD-IQ4_XS`) & Swift-Qwen4-35B-A3B (`GSQ-RCO IQ3_S` + `--ple`)

Measured with `perf_qwen4` at `ctx = 131,072` (auto `chunk = 2048`, `Q8_0` KV) and `ctx = 524,288` (`500K` NIAH on `2× RTX 3090`), compared against prior Wave 4 (`f117003`) and clean upstream `llama.cpp` `0a59041` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -ngl 99 -fa 1`).

| Model & GPUs | `pp512` | `pp2048` | Plain `tg128` (`m=1`) | Lossless MTP `nd=2` | `125K` NIAH Prefill / TTFT / Depth Dec | `500K` NIAH (`ctx=524288`) | VRAM / Card |
|---|---:|---:|---:|---:|---|---|---:|
| **Qwen4 `UD-IQ4_XS` `1×`** (`HostPread`, `chunk=2048`) | **4,900.5 t/s** *(+61.1% vs lcpp)* | **6,070.7 t/s** *(**+28.8%** vs `f117003`, **+72.7%** vs lcpp)* | **176.1 t/s** *(24/24)* | **256.1 t/s** *(24/24, **+95.0%** vs lcpp)* | **PASS** (`582139`, **4,792.6 t/s** [`26.08s`, **+16.4%**], `46.2 ms` TTFT, `216.8 t/s` dec) | — | `21.31–22.38 GiB` |
| **Qwen4 `UD-IQ4_XS` `2×`** (`VramSharded`, `chunk=2048`) | **5,698.3 t/s** *(+45.3% vs lcpp)* | **7,225.5 t/s** *(**+8.2%** vs `f117003`, **+47.1%** vs lcpp)* | **211.9 t/s** *(24/24, +61.1% vs lcpp)* | **336.5 t/s** *(2.97 ms/tok, 24/24, **2.56×** vs lcpp)* | **PASS** (`582139`, **6,496.7 t/s** [`19.24s`, **+8.1%**], `36.9 ms` TTFT, `238.1 t/s` dec) | **PASS** (`582139`, **5,621.6 t/s** [`88.94s`], `43.6 ms` TTFT, `157.9 t/s` dec, `15.24 GiB`, `HostPread`) | `16.84–17.41 GiB` |
| **Swift-Qwen4 `IQ3_S` `1×`** (`HostPread`, `chunk=2048`) | **4,594.2 t/s** | **5,751.2 t/s** *(**+8.3%** vs `f117003`)* | **194.8 t/s** *(24/24)* | **272.7 t/s** | **PASS** (`582139`, **4,577.7 t/s** [`27.31s`], `49.5 ms` TTFT, `208.2 t/s` dec) | — | `17.15–18.12 GiB` |
| **Swift-Qwen4 `IQ3_S` `2×`** (`VramSharded`, `chunk=2048`) | **5,480.5 t/s** | **7,036.9 t/s** *(**+8.4%** vs `f117003`)* | **247.7 t/s** | **315.1 t/s** *(24/24 vs plain)* | **PASS** (`582139`, **6,335.4 t/s** [`19.73s`, **+8.0%**], `39.1 ms` TTFT, `255.6 t/s` dec) | **PASS** (`582139`, **5,860.6 t/s** [`85.32s`], `41.8 ms` TTFT, `186.0 t/s` dec, `18.55 GiB`, **`VramSharded`**!) | `14.85–15.37 GiB` |
| `llama.cpp` `0a59041` `1×` / `2×` (`-sm layer`) | `3,041` / `3,921` | `3,515` / `4,913` | `131.4` / `131.5` | *`-sm row` fails* | — | — | `~20.2` / `~15.8 GiB` |

---

## 2. Inkling-2-Mini (HF Safetensors `+ mtp.safetensors` & GGUF `UD-IQ4_XS` `+ dspark-Q8_0`)

Measured with `perf_inkling` at `ctx = 32,768` (auto `chunk = 4096`, `fp8_in=true`, `kv_fp8=true`).

| Checkpoint & GPUs | `pp512` | `pp4096` | Plain `tg128` (`m=1`) | Lossless DSpark `tg128` | Prior Baseline (`pp512` / `pp4096` / plain / DSpark) | VRAM / Card |
|---|---:|---:|---:|---:|---|---:|
| **HF + `mtp` `1×`** | **2,513.7 t/s** *(**+22.0%**, beats lcpp)* | **3,525.9 t/s** *(**+29.3%**, **1.58×** lcpp)* | **91.19 t/s** | **229.43 t/s** *(5.25 tok/rnd, **2.04×** lcpp)* | `2,059.6` / `2,726.5` / `92.54` / `246.62` | `18.26–19.15 GiB` |
| **HF + `mtp` `2×`** | **2,950.7 t/s** *(**+20.7%**, **5.43×** lcpp)* | **4,113.6 t/s** *(**+22.9%**, **7.88×** lcpp)* | **109.94 t/s** *(+2.6%)* | **291.43 t/s** *(+1.4%, 5.25 tok/rnd)* | `2,443.8` / `3,347.3` / `107.19` / `287.39` | `10.05–10.93 GiB` |
| **GGUF `UD-IQ4_XS` `1×`** | **2,558.1 t/s** *(**+25.9%**, beats lcpp)* | **3,570.1 t/s** *(**+31.9%**, **1.60×** lcpp)* | **92.47 t/s** *(+2.6%)* | **218.87 t/s** *(4.85 tok/rnd, **1.94×** lcpp)* | `2,031.7` / `2,705.8` / `90.12` / `231.40` | `16.74–17.64 GiB` |
| **GGUF `UD-IQ4_XS` `2×`** | **2,997.3 t/s** *(**+22.3%**, **5.52×** lcpp)* | **4,118.5 t/s** *(**+22.0%**, **7.89×** lcpp)* | **110.08 t/s** *(+4.6%)* | **291.06 t/s** *(**+3.8%**, 5.25 tok/rnd)* | `2,450.8` / `3,376.2` / `105.23` / `280.46` | `9.29–10.19 GiB` |
| `llama.cpp` `65c9b15` `1×` / `2×` (`-sm layer`) | `2,506.1` / `543.2` | `2,233.9` / `521.9` | `88.24` / `27.98` | `112.63` / *OOM* | — | `~19.8` / `~11.5 GiB` |

*(With `chunk=4096` + PR #22/#23, Inkling-2-Mini is now a **100% clean sweep** over `llama.cpp` across `pp512`, `pp4096`, and decode on both `1×` and `2×` RTX 3090.)*

---

## 3. RecursiveSI Flint v1.1 (`NVFP4`)

Measured with `perf_flint` at `ctx = 8,192` (`chunk = 1024`, `Q8_0` KV).

| GPUs | `pp512` | `pp4096` | `tg128` Short | `tg128 @ 512` | `tg128 @ 4096` | Prior Baseline (`pp512` / `pp4096` / short / `@512` / `@4096`) | VRAM / Card |
|---|---:|---:|---:|---:|---:|---|---:|
| **`1×` (`TP=1`)** | **4,833.2 t/s** | **6,492.6 t/s** *(**+18.9%**, **+41.2%** vs lcpp)* | **234.33 t/s** *(+2.9%, **+49.9%** vs lcpp)* | **219.79 t/s** *(+4.0%)* | **196.50 t/s** *(+3.8%)* | `5,120.1` / `5,459.1` / `227.83` / `211.33` / `189.39` | `21.30 GiB` |
| **`2×` (`TP=2`)** | **5,626.1 t/s** *(+18.7% vs lcpp)* | **7,849.3 t/s** *(+2.8%, **+26.0%** vs lcpp)* | **260.59 t/s** *(**+8.9%**, **+67.3%** vs lcpp)* | **239.42 t/s** *(**+7.2%**)* | **215.81 t/s** *(**+6.7%**)* | `5,768.5` / `7,638.5` / `239.36` / `223.24` / `202.18` | `10.79 GiB` |
| `llama.cpp` `0a59041` `1×` / `2×` | `4,836.0` / `4,738.2` | `4,597.0` / `6,228.5` | `156.32` / `155.79` | — | — | — | `21.07` / `~11.0 GiB` |

---

## 4. Qwen3.5-27B (`IQ4_XS`)

Measured with `perf_qwen35` at `ctx = 4,096` (`chunk = 1024`, `F16` KV).

| GPUs | `pp512` | `pp2048` | `tg128` Short | `tg128 @ 512` | `tg128 @ 2048` | Prior Baseline (`pp512` / `pp2048` / short / `@512` / `@2048`) | VRAM / Card |
|---|---:|---:|---:|---:|---:|---|---:|
| **`1×` (`TP=1`)** | `1,734.8 t/s` | `1,773.7 t/s` | **52.94 t/s** *(+3.4% vs lcpp)* | **52.45 t/s** | **51.10 t/s** | `1,914.2` / `1,868.0` / `52.93` / `52.37` / `51.12` | `15.46 GiB` |
| **`2×` (`TP=2`)** | **2,300.8 t/s** *(+20.6% vs lcpp)* | **2,557.8 t/s** *(**+10.0%** vs prior)* | **84.79 t/s** *(**+3.3%**, **+65.0%** vs lcpp)* | **83.34 t/s** *(+2.2%)* | **80.54 t/s** *(+2.7%)* | `2,338.5` / `2,325.6` / `82.10` / `81.56` / `78.41` | `7.91 GiB` |
| `llama.cpp` `0a59041` `1×` / `2×` | `1,909.6` / `1,907.1` | `1,886.9` / `2,665.1` | `51.22` / `51.39` | — | — | — | `~15.4` / `~7.9 GiB` |

---

## 5. Key Drivers & Follow-Up Tuning Opportunities

### Major Gains Confirmed
1. **PR #23 (`chunk=2048` + QSA Indexer `[M-tiles, pool-tiles]` L2 Reuse + Warp-Histogram Top-K):** Lifted `Qwen4 1× pp2048` `+28.8%` (`4,714 → 6,071 t/s`), `2× pp2048` `+8.2%` (`6,676 → 7,226 t/s`), `Swift-Qwen4 2× pp2048` past 7K (`6,492 → 7,037 t/s`), `125K` NIAH under 20s on `2×` (`6,497 t/s` Qwen4 / `6,335 t/s` Swift), and delivered `5,622–5,861 t/s` cold **`500K` NIAH PASS** (`85–89s`, `41.8–43.6 ms` Turn-2 TTFT).
2. **PR #22 (`qsc_gemm_imma32_nvfp4_128x128` lossless W4A8 + `chunk=4096`):** Lifted `Flint 1× pp4096` `+18.9%` (`5,459 → 6,493 t/s`) and `Inkling-2-Mini` prefill `+21%–+32%` across all 4 HF/GGUF `1×`/`2×` configs (`>4,110 t/s` `2× pp4096`).
3. **PR #23 (`FAST_RELEASE` `n_u4 <= 1024` in `tp_comm.cu` + PR #20 Full-Duplex 4-Slice DMA):** Lifted `TP=2` decode across every architecture (`Flint` `239.4 → 260.6 t/s` [`+8.9%`], `Qwen3.5-27B` `82.1 → 84.8 t/s` [`+3.3%`] & `pp2048` `2,326 → 2,558 t/s` [`+10.0%`], `Inkling GGUF` DSpark `280.5 → 291.1 t/s` [`+3.8%`], `Qwen4` MTP `336.5 t/s`).

### Small `TP=1` Regressions Logged for Next Optimization Pass
1. **`Qwen3.5-27B 1×` prefill (`pp512`: `1,914 → 1,735 t/s`, `pp2048`: `1,868 → 1,774 t/s`):** Reproed at both `chunk=512` and `chunk=1024`; likely overhead from deterministic planar Split-K (`qsc_splitk_reduce_f32`) or `compute_prefill_split_k` threshold change (`max(32) → max(16)`).
2. **`Inkling-2-Mini 1×` DSpark (`HF`: `246.6 → 229.4 t/s`, `GGUF`: `231.4 → 218.9 t/s`):** While `2×` improved (`291.4 / 291.1 t/s`), `1×` dipped `-5%..−7%` (candidate: `ink2_attn_res_dual_2304` `__launch_bounds__(288, 2)` 113-reg cap on `sm_86`).
3. **`Flint 1×/2× pp512` (`5,120 → 4,833` / `5,769 → 5,626`):** Minor dip at `m=512` alongside the large `+18.9%` `1× pp4096` win (`qsc_gemm_imma32_nvfp4_128x128` vs `qsc_gemm_hmma_bf16_nvfp4_128x128` crossover at smaller `m`).
