# NVIDIA GeForce RTX 5060 Ti 16GB (`1×` & `2×` PCIe `TP=2`, PR #22) — Architecture, Engineering Lessons & Verified Benchmarks

**Date:** 2026-12-13  
**Commit on `main`:** `8fb9bc8` (PR #22 — `perf(cuda): optimize 1x & 2x RTX 5060 Ti 16GB across all CUDA engines + HF Qwen4 NVFP4 TP=2`)  
**Design Spec & Plan:** `docs/superpowers/specs/2026-12-13-rtx5060ti-16gb-opt-design.md`, `docs/superpowers/plans/2026-12-13-rtx5060ti-16gb-opt.md`  
**Hardware Tested:** Vast.ai `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`16,311 MiB` GDDR7 each @ `448 GB/s`, `sm_120a`, `36 SMs`, `32 MiB L2`), AMD EPYC 7B13 (`256` vCPUs, `251 GiB` RAM), `SYS` cross-socket PCIe x8 topology (zero NVLink, zero P2P BAR → automatic `HostMappedPush`, zero `cuBLAS`, zero `NCCL`), driver `580.126.09`, CUDA `13.0.48`, `rustc 1.100.1`.  
**Competitor Baseline:** Clean upstream `llama.cpp` `5e2a182` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`; `-sm row` fails on split buffers, so `2×` compares against `-sm layer`).

---

## 1. Executive Summary

PR #22 makes **1× (16 GiB, `TP=1`)** and **2× (32 GiB PCIe `TP=2`) NVIDIA GeForce RTX 5060 Ti 16GB** a first-class, tuned, and verified `lunatic-local` CUDA target across all 4 existing CUDA engines (`Qwen4`/`Swift-Qwen4`, `Flint v1.1`, `Inkling-2-Mini`, `Qwen3.5`/`Qwen3.8`) plus **PCIe `TP=2` support for native HF `Qwen4-35B-A3B-NVFP4` + `DFlash2`**, while keeping dual-arch (`sm_120a + sm_86`) zero-`cuBLAS`/zero-`NCCL` portability (`GLIBC <= 2.34`), `STACK:0, LOCAL:0` across all hot kernels, `77/77` CUDA + budget tests green, and `0` `compute-sanitizer --tool racecheck` hazards.

- **Qwen4-35B-A3B (`56.4B` total):** `201.7 tok/s` MTP on `1×` (`UD-IQ2_M`, `2.52×` `llama.cpp`), `219.0–234.3 tok/s` MTP on `2×` GGUF (`2.52×–2.84×`, `24/24` bit-exact), and up to **`339.4 tok/s`** JSON / **`220.0 tok/s`** Python code on `2×` native HF `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2` (`11.3–11.9 GiB/card`, `124K` NIAH PASS).
- **Flint v1.1 (`39.8B`):** `179.1 tok/s` (`UD-IQ2_XXS`, `+41.1%`) and `170.5 tok/s` (`UD-Q2_K_XL`, `+42.5%`) on `1×`; **`221.7 tok/s`** (`1.89×`) and **`5,116.9 tok/s` `pp2048`** (`+37.1%`) on `2×` native `NVFP4` (`11.0–11.6 GiB/card`, `118K` NIAH PASS, `99.2%` prefix-cache hit).
- **Inkling-2-Mini (`26.1B`):** `123.0 tok/s` DSpark (`1.84×`) on `1×` (`UD-IQ3_XXS`, `14.1 GiB`); **`217.4 tok/s`** GGUF (`6.25×` vs `llama.cpp` `-sm layer` OOM spill) and **`251.0 tok/s`** native HF + `mtp` (`7.21×`, `124K` NIAH PASS at `126.1 tok/s` `121K`-depth decode) on `2×`.
- **Qwen3.5 Dense (`9B` & `27B`):** `47.5 tok/s` on `9B Q8_0` (`94.2%` of 448 GB/s GDDR7), `41.0 / 33.8 / 33.1 tok/s` on `1×` `27B` 2–3 bit (`+8.2%..+18.5%`), and `49.0 / 44.3 / 34.6 tok/s` on `2×` `27B` `IQ4_XS / Q4_K_M / Q6_K` (`1.83×–1.86×` `llama.cpp`, `114K` NIAH PASS).

---

## 2. Architecture Changes

1. **`< 20 GiB` VRAM & `36-SM` Dynamic Runtime Policies** (`crates/cuda/src/{runtime.rs,qsc_cuda.rs,qwen4.rs,qwen35.rs,flint.rs,runner.rs}`, `crates/cli/src/budget.rs`):
   - VRAM-aware `default_prefill_chunk` (`512` @ `TP=1`, `1024` @ `TP=2`), `default_prefix_slots`, early `Q8_0` KV (`Qwen4` / `Qwen3.5`) & `FP8 E4M3` KV (`Inkling`), optional `FP16` GDN state when free headroom `< 3 GiB`, and dynamic free-VRAM `VramSharded` PLE sizing (`should_auto_vram_ple_tp2_gib` with `1.5 GiB` margin) protecting `2× 16 GiB` from OOM on `UD-IQ4_XS`.
   - 36-SM scheduling fixes: `compute_prefill_split_k` (`(sm_count / 2).max(16)`), `qsc_q6kp_rescore` grid (`sm_count.max(36)`), and `qwen4_runner` persistent grid / `hc_down` Split-K / QSA `num_splits`.
   - Blackwell PDL (`lf_pdl_wait`/`lf_pdl_launch` + `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`) across `flint_ops.cu`, `flint.rs`, `qwen35.rs`, and fast `.qsc` MoE decode kernels (guarded via `#if LF_ARCH >= 900` / `sm.has_pdl()`).
2. **Dense & MoE 1–3 Bit + `Q2_K`/`Q3_K`/`Q6_K` `.qsc` Kernel Specialization** (`crates/cuda/cu/{qsc_common.cuh,qsc_gemv.cu,qsc_gemm_imma.cu}`, `crates/cuda/src/qsc_cuda.rs`):
   - Added `qsc_q2k_sub32`, `qsc_q3k_sub32`, `qsc_q6k_sub32` subblock unpackers.
   - Added dense `2-row M=1`, `M=2..4`, `M=1` Split-K, and `BK=128` `IMMA32` (`128×128`) kernels for `IQ1_S/M`, `IQ2_XXS/XS/S`, `IQ3_XXS/S`, `IQ4_NL`, `Q2_K`, and `Q3_K`.
   - Added `Q2_K`/`Q3_K`/`Q6_K` MoE `M=1`, `dp4a`, and `IMMA32` kernels plus non-O1 `IQ1/IQ2/IQ3` `dp4a` MoE fallbacks.
3. **Native Blackwell `sm_120a` `NVFP4` `.qsc` Prefill Kernels** (`crates/cuda/cu/qsc_gemm_imma.cu`, `crates/cuda/src/qsc_cuda.rs`):
   - Added lossless W4A8 `qsc_gemm_imma32_nvfp4_128x128` dense prefill plus `#if LF_ARCH >= 1200` `OMMA.SF.16864` (`m16n8k64` `e2m1 × e2m1`) dense & MoE kernels (`#else` `HMMA` fallback on `sm_86`).
4. **Native HF `Qwen4-35B-A3B-NVFP4` + `DFlash2` PCIe `TP=2`** (`crates/cuda/src/{qwen4_config.rs,qwen4_weights.rs,qwen4_dflash2.rs,qwen4_runner.rs,engine.rs}`, `crates/serve/src/lib.rs`, `crates/cli/src/bin/perf_qwen4_cuda.rs`):
   - `Qwen4HfConfig::sharded(2)` validates head and 16-aligned MoE/shared-expert divisibility.
   - `Qwen4Weights::load_sharded` shards contiguous grouped GDN heads (`hk = hv / (nv / nk)`), QSA heads (replicated indexer), NVFP4/FP8/BF16/F32 MoE & shared experts, and vocab-parallel `lm_head` (`v_half = (vocab / 2) & !15`), sharing host-mapped `embed_w`.
   - `Qwen4DFlash2::load_ex` quantizes static & dynamic FP8 shortlist rows from mmap'd safetensors at `TP=2` (`0` extra VRAM).
   - `Qwen4Cuda::open_tp2`, `Tp2Qwen4Hf`, and `CudaGraph::Qwen4HfTp2` wire in-graph `Tp2Comm` AllReduce (`q4_moe_shexp_merge` + `tp2_push_sum_bf16`) and vocab-parallel argmax/sampling.

---

## 3. Live-Discovered Bugs & Empirical A/B Rulings

Every non-trivial ruling below was discovered and verified directly on live `2× RTX 5060 Ti 16GB` hardware:

1. **Warp-Divergent `__shfl_sync(0xffffffffu, ...)` Deadlock on Non-1024-Multiple `K` (`qsc_gemv.cu`):**
   - `Inkling-2-Mini-UD-IQ4_XS` (`hidden = 2304`, `n_b32 = 72`, `n_blocks = 9`) exposed a `sm_120a` Independent Thread Scheduling warp deadlock in `qsc_moe_w13_q5k_m1` (and latent copies in `qsc_gemv_2row_m4_impl`, `qsc_moe_w13_iq4xs_o1_16_impl`, `qsc_q4kp_warp_exact_dot`, `qsc_q4kp_screen_m1`) where partial last loop iterations (`lanes 0..7` active, `lanes 8..31` exited) called `__shfl_sync(0xffffffffu, ...)`. In addition, `qsc_moe_w13_q5k_m1` assumed `(act_kind & 0x100) != 0` and failed on CSR `Inkling` inputs.
   - **Fix:** Because `k % 256 == 0` guarantees every 8-lane/4-lane superblock group enters together, switched to `unsigned act_mask = __activemask(); __shfl_sync(act_mask, ...)` (`0` extra registers/instructions) and added CSR support in `qsc_moe_w13_q5k_m1`. Unblocked `2× Inkling UD-IQ4_XS + DSpark` at **`217.4 tok/s`** (`6.25×` `llama.cpp`).
2. **Non-O1 `IQ1/IQ2/IQ3` `dp4a` MoE Fallbacks (`qsc_gemv.cu`, `qsc_cuda.rs`):**
   - `1× Inkling UD-IQ3_XXS + DSpark` (`bs = 8`, `use_o1 = false`) originally fell through to generic FP-dequant `qsc_moe_w13_act_dp4a` (`88.90 tok/s`). Adding the 14 missing `qsc_moe_{w13,w2}_{iq*}_dp4a` instantiations boosted it **`+38.4%`** to **`123.03 tok/s`** (`1.84×` `llama.cpp`).
3. **`NVFP4` `.qsc` Prefill A/B Ruling (`qsc_cuda.rs`):**
   - Dense `NVFP4` prefill defaults to lossless W4A8 `qsc_gemm_imma32_nvfp4_128x128` (fixing `tp2_flint_parity` W4A4 logit drift; `LUNATIC_NVFP4_DENSE_W4A4=1` opts into W4A4).
   - Grouped 256-expert `Flint-v1.1-NVFP4` (`chunk = 1024 → M_e = 24`) is weight-bandwidth bound: live A/B showed 2-CTA/SM `qsc_moe_{w13,w2}_nvfp4_hmma` beats dynamic-quant `m16n8k64` by **`+38%`** (`5,116.9` vs `3,711.0 tok/s` `pp2048`). Gated `qsc_moe_{w13,w2}_nvfp4_sm120` on compute-bound `M_e >= 64` (`total_pairs >= n_experts * 64` or `LUNATIC_FORCE_SM120_NVFP4_MOE=1`).
4. **Flint 2-Slot SWA Prefix Cache (`flint.rs`):**
   - `FlintPrefixSlot` only copies the 513-token SWA window (`~10 MiB/slot`). Keeping `n_prefix_slots = 2` on `< 20 GiB` cards restored Turn-2 prefix-cache hit rate from `0.0%` to **`99.2%`** (`43.5 ms` vs `459.2 ms` = **`10.6×` faster TTFT**, `16/16` exact).
5. **Inkling Blackwell L2 Prefetch on 32 MiB L2 (`runner.rs`):**
   - Live A/B on `2× RTX 5060 Ti` (`32 MiB` L2, `36 SMs`) proved `INK_L2_PREFETCH=1` improves `2×` Inkling HF speculative decode by **`+4.3%`** (`240.75 → 251.01 tok/s`) and plain decode by **`+2.4%`** (`108.72 → 111.29 tok/s`). Retained L2 prefetch for `l2_bytes >= 32 MiB`.
6. **HF `Qwen4-35B-A3B-NVFP4` 41 GB `BF16` PLE Page-Cache Sensitivity:**
   - Cold NVMe page faults across the 41 GB mmap'd `per_layer_token_embd` table throttled diverse prose to `21.5 tok/s` (DFlash2) / `64.6 tok/s` (plain); warming safetensors into Linux page cache (`cat *.safetensors > /dev/null`) jumped decode immediately to **`339.4 tok/s`** JSON, **`220.0 tok/s`** code, and **`138.5–140.1 tok/s`** plain across all prompts.

---

## 4. Verification & Portability Matrix

| Check | Result |
|---|---|
| `ldd target/release/lunatic-local` | `libgcc_s.so.1`, `libm.so.6`, `libc.so.6` only — **0** `libcublas` / `libnccl` / `libcudart` |
| Max `GLIBC` symbol version | **`GLIBC_2.34`** (`<= 2.35` Ubuntu 22.04 portable) |
| `ptxas --verbose` (`flint_ops.cu`, `qsc_gemv.cu`, `qsc_gemm_imma.cu`) | **`STACK:0, LOCAL:0`** on **both** `sm_120a` and `sm_86` |
| Full CUDA + CLI budget test suite (`cargo test -p cuda --features cuda` + `budget`) | **77 / 77 PASSED** (`0` failures across 15 test binaries, incl. real `2×` `tp2_qwen4_hf_parity`) |
| `compute-sanitizer --tool racecheck` (`flint_kernels`, `qwen4_kernels`, `tp_comm`, `tp2_qwen4_hf_parity`, `qsc_parity` new kernels) | **`0 hazards displayed (0 errors, 0 warnings)`** across all 7 suites |
| GitHub Actions CI (PR #22, run `49215691895`) | **PASS** on both Linux `x86_64` (Vulkan + CUDA `sm_120a + sm_86`) and macOS Apple Silicon (Native Metal 4) |
| Live HTTP E2E (`/v1/models`, `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, `/v1/systemone`) | **PASS** on both `1×` (`Qwen4 UD-IQ2_M`) and `2×` (HF `Qwen4-NVFP4 + DFlash2`) |

---

## 5. Complete Verified Benchmark Summary (`1×` & `2×` RTX 5060 Ti 16GB vs `llama.cpp` `5e2a182`)

### 5.1 Short-Context Prefill & Decode (`ctx = 16K–32K`)

| Family | GPUs | Model / Quant | `pp512` (t/s) | `pp2048` (t/s) | `tg` Plain (t/s) | `tg` Spec (t/s) | `llama.cpp` `tg` (t/s) | Decode Speedup | VRAM / Card |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B** | `1×` | `UD-IQ2_M` (2-shard) | **2,979.8** | **2,893.3** | **123.62** | **201.68** *(MTP)* | 79.98 | **2.52×** | 14.27–15.12 GiB |
| **Qwen4-35B-A3B** | `2×` | `UD-IQ3_XXS` (2-shard) | **3,460.6** | **4,061.6** | **166.24** | **234.26** *(MTP)* | 82.35 | **2.84×** | 9.27–9.29 GiB |
| **Qwen4-35B-A3B** | `2×` | `UD-IQ4_XS` (2-shard) | **3,073.4** | **3,793.1** | **142.23** | **219.01** *(MTP)* | 86.90 | **2.52×** | 10.74 GiB |
| **Qwen4-35B-A3B** | `2×` | **HF `NVFP4` + `DFlash2`** | **4,012.9** | **4,777.8** | **138.5–140.1** | **220.0** *(code)* / **339.4** *(JSON)* | *N/A* | **Up to 339.4 t/s** | 10.73–11.32 GiB |
| **Flint v1.1** | `1×` | `UD-IQ2_XXS` | **3,654.2** | **3,688.4** | **179.09** | — | 126.93 | **+41.1%** | 11.77 GiB |
| **Flint v1.1** | `1×` | `UD-Q2_K_XL` | **3,598.9** | **3,666.4** | **170.47** | — | 119.60 | **+42.5%** | 13.04 GiB |
| **Flint v1.1** | `2×` | **`NVFP4`** | **4,057.5** | **5,116.9** | **221.74** | — | 117.20 | **1.89×** | 10.96 GiB |
| **Inkling-2-Mini** | `1×` | GGUF `UD-IQ3_XXS` + `dspark` | **2,105.3** | **2,440.1** | **73.64** | **123.03** *(DSpark)* | 66.92 | **1.84×** | 14.05 GiB |
| **Inkling-2-Mini** | `2×` | GGUF `UD-IQ4_XS` + `dspark` | **2,770.4** | **3,657.5** | **111.03** | **217.42** *(DSpark)* | 34.79 *(OOM spill)* | **6.25×** | 10.09 GiB |
| **Inkling-2-Mini** | `2×` | **HF Safetensors + `mtp`** | **3,202.5** | **3,857–4,052** | **111.29** | **251.01** *(MTP)* | 34.79 *(GGUF)* | **7.21×** | 10.83 GiB |
| **Qwen3.5-9B** | `1×` | `Q8_0` | 3,478.3 | 3,381.1 | **47.54** | — | 47.13 | **+0.9%** (`94.2%` BW) | 8.70 GiB |
| **Qwen3.5-27B** | `1×` | `UD-IQ2_XXS` | **1,038.0** | **1,008.5** | **40.99** | — | 34.58 | **+18.5%** | 9.31 GiB |
| **Qwen3.5-27B** | `1×` | `UD-IQ3_XXS` | 947.8 | 924.9 | **33.83** | — | 30.36 | **+11.4%** | 11.96 GiB |
| **Qwen3.5-27B** | `1×` | `Q3_K_S` | 771.9 | 756.0 | **33.13** | — | 30.61 | **+8.2%** | 12.76 GiB |
| **Qwen3.5-27B** | `2×` | `IQ4_XS` | **1,438.6** | 1,533.6 | **49.01** | — | 26.80 | **1.83×** | 8.31 GiB |
| **Qwen3.5-27B** | `2×` | `Q4_K_M` | **1,300.6** | 1,382.2 | **44.34** | — | 24.22 | **1.83×** | 9.14 GiB |
| **Qwen3.5-27B** | `2×` | `Q6_K` | **1,057.4** | 1,122.3 | **34.56** | — | 18.62 | **1.86×** | 11.55 GiB |

### 5.2 Long-Context (`60K–125K`) NIAH Prefill, Depth Decode & Prefix-Cache TTFT

| GPUs | Model / Quant | Context Depth | NIAH | Cold Prefill (t/s) | Depth Decode (t/s) | Turn-2 Prefix-Cache TTFT | VRAM / Card |
|---:|---|---:|:---:|---:|---:|---|---:|
| **`1×`** | **Qwen4-35B-A3B** `UD-IQ2_M` (plain) | **60K** (`--ctx 65536`) | **PASS** (`582139`) | **2,584.5** (`23.2s`) | **92.7** (T1) / **111.6** (T2) | **71.5 ms** (`99.9%` hit, **`325×`**) | `14.64 GiB` |
| **`2×`** | **Qwen4-35B-A3B** `UD-IQ4_XS` (MTP `nd=2`) | **125K** (`--ctx 131072`) | **PASS** (`582139`) | **3,100.9** (`40.3s`) | **126.9** (T1) / **186.6** (T2) | **58.1 ms** (`100.0%` hit, **`694×`**) | `11.44 GiB` |
| **`2×`** | **Qwen4-35B-A3B** HF `NVFP4` + `DFlash2` | **124K** (`--ctx 131072`) | **PASS** (`739184`) | **2,579.9** (`48.1s`) | **67.0** *(6-tok answer)* | — | `11.85 GiB` |
| **`2×`** | **Inkling-2-Mini** HF + `mtp` | **124K** (`--ctx 135168`) | **PASS** (`739184`) | **3,456.3** (`35.9s`) | **126.1** DSpark / **59.8** plain | — | `12.00 GiB` |
| **`2×`** | **Flint v1.1** `NVFP4` | **118K** (`--ctx 131072`) | **PASS** (`AMBER-QUARTZ-94812`) | **1,541.3** (`76.7s`) | **53.7** | — | `11.63 GiB` |
| **`2×`** | **Qwen3.5-27B** `IQ4_XS` (plain) | **114K** (`--ctx 131072`) | **PASS** (`AMBER-QUARTZ-94812`) | **426.5** (`268.2s`) | **15.6** | — | `9.91 GiB` |
