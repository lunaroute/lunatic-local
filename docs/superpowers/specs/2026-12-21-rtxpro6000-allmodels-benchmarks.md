# NVIDIA RTX PRO 6000 (`96 GB`, `600 W`, `sm_120a`) — Full-Model Profiling, Silicon Optimization & Benchmark Report

## 1. Hardware & Verification Environment

- **GPU**: `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`97,887 MiB` GDDR7 @ `14,001 MHz` = `1,792 GB/s`, Compute Capability `12.0` / `sm_120a`, `188` SMs @ up to `3,090 MHz` max / `2,850 MHz` sustained under load, `128 MiB` L2, **`600.00 W` / `600.00 W`** board power limit, ECC `Disabled`, PCIe x16).
- **Host / Toolkit**: `AMD EPYC 9B14` (`48` effective vCPUs, `> 500 GiB` free DDR5), Ubuntu `24.04.4 LTS`, NVIDIA Driver `620.70.10`, CUDA `13.2` (`nvcc V13.2.78`), `lunatic-local` `0.5.11` (`CUDA_ARCHS=sm_120a,sm_86`, **zero** `cuBLAS`, **zero** `NCCL`, **zero** `libcudart` runtime dependencies).
- **Compiler & Sanitizer Gates**:
  - `nvcc -arch=sm_120a -Xptxas=-v` on `qsc_gemv.cu`, `qwen4_hc_ple.cu`, and `qwen4_ops.cu`: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across every entry kernel.
  - Live `sm_120a` GPU test binaries (`kernels_smoke`: **31/31 PASS**, `qsc_parity`: **26/26 PASS**, including `nvfp4_m1_vs_m2_to_m8_bit_exact_dense_and_moe`).
  - `compute-sanitizer --tool memcheck` & `--tool racecheck` on `qsc_moe_all_23_formats_and_mixed_gate_up_parity`, `nvfp4_m1_vs_m2_to_m8_bit_exact_dense_and_moe`, and `FlintCuda + DFlashCuda`: **`0 errors, 0 hazards`**.

---

## 2. Root-Cause Optimizations & Parity Fixes Landed

1. **Auto GPU-Resident 20.5B Engram PLE (`device_ple`) Across Single-Slot & 64-Slot Batching (`host.rs`, `qwen4_hc_ple.cu`, `qwen4_runner.rs`)**:
   - Previously, `Qwen4Cuda` left `device_ple` disabled unless `LUNATIC_DEVICE_PLE=1` was manually exported, and restricted `device_ple` to `n_slots == 1` (`!batched`). On discrete GPUs, cold `mmap` page faults and single-threaded CPU n-gram lookups (`1,024 × 32` lookups + `5.24 MiB` PCIe UVA copies per 64-slot speculative round) throttled decode from `735 tok/s` down to `119.5 tok/s` cold (`3,848 tok/s` at `c=64`).
   - `device_ple_enabled` now auto-enables GPU PLE on discrete GPUs whenever `>= 16 GiB` VRAM headroom remains after weights, KV, and drafter (`42.79 GiB` at `c=1, ctx=32K`; `49.53 GiB` at `c=64, ctx=4K` — leaving `46–53 GiB` free on 96 GB RTX PRO 6000 while leaving 16–48 GiB cards and integrated UMA GB10 untouched), and extends `q4_ple_ngram_gather_dev` to batched per-row `[prev0, prev1]` contexts (`8 KiB` vs `5.24 MiB`).
   - **Measured gain**: **`4.93×` faster cold `c=1` decode** (`119.5 -> 588.7 -> 735.5 tok/s`), **`+52.9%..+57.3%` faster cold `c=64` batching** (`3,848 -> 5,883.8 tok/s` JSON, `3,019 -> 4,748.7 tok/s` code, `3,225.4 tok/s` `temp=1.0`).
2. **Unlocking Blackwell `Sm120a` Speculative Kernels & Concurrent `shexp_stream` Overlap (`qwen4_runner.rs`, `qwen4_dflash2.rs`)**:
   - Enabled 4-row weight-sharing `q4_hc_down_4x2_fp8` / `q4_hc_down_2x2_fp8`, `q4_qsa_indexer_score_decode` + `q4_qsa_indexer_topk_decode` (**`+64.9%` faster `128K` NIAH decode**, `107.7 -> 177.6 tok/s`), GQA-grouped `q4_df2_attn_ring_g8` / `g4`, the `61,440`-row (`57,344` static + `4,096` dynamic) DFlash-2 shortlist when `> 8 GiB` VRAM is free, and GPU `T > 0` speculative DFlash-2 rejection sampling (`3/3` exact `--verify-sampled`, **`620.7–829.3 tok/s`** at `T=0.6`) on `Sm120a`.
   - Overlapped Shared-Expert (`shexp_w13 -> q4_shexp_swiglu_gated -> shexp_down`) on `shexp_stream` concurrently with `ink2_moe_prep_fused` + routed MoE across all 40 layers inside captured CUDA Graphs (`+3.5%` JSON, `+4.5%` prose, `0` extra VRAM, `3/3` bit-exact).
3. **80+ GiB VRAM Defaults: `chunk = 4096` & Lossless `FP16` KV up to `128K` (`runtime.rs`, `qwen4.rs`, `qwen35.rs`, `flint.rs`, `serve/src/lib.rs`, `perf_nemotron.rs`)**:
   - `default_prefill_chunk` scales to `4096` on `>= 80 GiB` GPUs (and `2048` for `Nemotron-H` on `>= 40 GiB`, lifting `Nemotron-3.5-Lightning` `pp4096` **`+66.8%` from `14,343 -> 23,930.4 tok/s`** and `Flint` `pp4096` **`+24.3%` from `18,063 -> 22,444.5 tok/s`**).
   - `default_qwen4_kv_q8` and `default_qwen35_kv_q8` keep fast lossless `FP16` KV up to `131,072` (`128K`) on `>= 80 GiB` GPUs, restoring `24/24` `llama.cpp` greedy parity and boosting Qwen4 GGUF `DFlash-2` JSON to **`877.4 tok/s`** (`17,514 tok/s` `pp4096`, `16,760 tok/s` `125K` NIAH prefill).
4. **Fused 2-Row `__ldcs` (`L2::evict_first`) `NVFP4` MoE `w13` & 8-Lane `32`-Row/CTA `w2` (`qsc_gemv.cu`, `qsc_cuda.rs`, `nemotron_h.rs`)**:
   - Added fused 2-row `QSC_FMT_NVFP4` inner loop with 32-bit scale shuffle + `__ldcs` (`L2::evict_first`) in `qsc_moe_w13_m1_impl`, plus `qsc_moe_w2_nvfp4_m1_8l` and `qsc_moe_w2_nvfp4_o1_8l_lpt` (`32` rows/CTA, `128`-byte coalesced `__ldcs` loads, preventing 1.5 GiB/tok of single-use routed experts from evicting activations/KV from the 128 MiB L2 cache) and fixed `NemotronHCuda`'s `rows_per_cta` launch geometry for `NVFP4`/`Q4_K`/`Q6_K`.
   - **Measured gain**: **`+25.1%` pure `M=1` decode speedup on `Flint-v1.1-NVFP4`** (`347.4 -> 428.8–434.5 tok/s`, **`1.85×` RTX 3090**).
5. **Inkling-2-Mini `5/5` Greedy & Sampled Speculative Parity Fix + Inco `DFlash2` Shortlist on `Sm120a` (`runner.rs`)**:
   - Enabled row-consistent `match_decode_gqa` and the `61,440`-row Inco `DFlash2` shortlist on `Sm120a`, turning `1/5` parity into **`5/5 exact` greedy AND `5/5 exact` sampled (`T=0.6`)** across both bundled `DSpark` (`545.4 tok/s` greedy, `533.1 tok/s` `T=0.6`) and Inco `DFlash2` (`556.4 tok/s` CLI, **`652.4 tok/s` HTTP E2E / `702.0 tok/s` HTTP decode**).
6. **Canonical `NVFP4` & Scalar Router `M = 1..8` Bit-Exact Accumulation + Block-8 `Flint-DFlash2` CUDA Integration (`qsc_gemv.cu`, `nemotron_h.cu`, `flint_ops.cu`, `qsc_cuda.rs`, `flint.rs`, `engine.rs`, `serve/src/lib.rs`, `perf_flint.rs`)**:
   - Standardized dense `NVFP4` (`M = 1..16`, honoring distinct 16-elem `ds0.x`/`ds1.x` scales and 32-lane warps), ungated `ReLU²` MoE (`nt_moe_up_relu2_nvfp4_batch`), gated SwiGLU MoE (`qsc_moe_w13_nvfp4_o1_16_lpt` + O(1) LPT active-expert compaction in `fl_router_topk`), and 1-row/CTA scalar routers (`qsc_gemv_{f32,f16,bf16}_1r_m4` extended to `m <= 8`), delivering **`128/128 × 3` exact `--verify-mtp-parity` on `Nemotron-3.5-Lightning-30B-A3B-NVFP4`** (`613.0 tok/s` `tg128`, `518.0 tok/s` JSON `tg256`, `471.7 tok/s` HTTP JSON E2E) and **`256/256 × 3` exact `--verify-dflash-parity` on `Flint-v1.1-NVFP4 + Flint-DFlash2-Q8_0`**.
   - Wired auto-discovered external block-8 `DFlashCuda` (`incoai/Flint-DFlash2-GGUF`, pre-layer taps `[6, 16, 27, 37, 47]`, single-pass `m = 2..=8` CUDA-graphed `fl_attn_decode_gqa8_part`, confidence gate `p_min = 0.45`, `FlintPrefixSlot` drafter snapshots, and `T >= 0` exact point-mass speculative sampling) into `FlintCuda`, lifting **`Flint-v1.1-NVFP4` decode up to `871.9 tok/s` `tg128` (`782.2 tok/s` HTTP JSON E2E, `698.5–707.3 tok/s` HTTP Python E2E, `458.0 tok/s` CLI prose, `385.9–447.2 tok/s` `T=0.6` exact sampled)**.

---

## 3. Qwen 4 (`Qwen4-35B-A3B`, `56.4B` Total) Benchmarks on 600W RTX PRO 6000

### 3.1 Native HF `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2` (Zero Env Flags)

| Workload | Throughput | TTFT / Latency | VRAM | Parity / Notes |
|---|---:|---:|---:|---|
| **Single-User CLI — Structured JSON (`n=256 / 512`)** | **`888.2 / 875.7 tok/s`** | `16.4 ms` | `42.79 GiB` | `6.71–7.00 tok/rnd`, auto `dev_ple=true` |
| **Single-User CLI — Python Code (`n=256 / 512`)** | **`707.0 / 735.5 tok/s`** | `16.6 ms` | `42.79 GiB` | `4.94–5.06 tok/rnd`, `3/3` exact greedy parity |
| **Single-User CLI — Prose (`n=256 / 512`)** | **`335.1 / 343.0 tok/s`** | `15.5 ms` | `42.79 GiB` | `1.88–1.93 tok/rnd`, beats RTX 5090 (`325.8`) |
| **Single-User CLI — Sampled `T=0.6` (`code / JSON / prose`)** | **`620.7 / 829.3 / 328.7 tok/s`** | `15.7–16.8 ms` | `42.79 GiB` | **`3/3` exact `--verify-sampled`** |
| **Single-User CLI — Plain `M=1` (`--no-draft`)** | **`259.0 tok/s`** | `15.3–16.3 ms` | `42.15 GiB` | Beats RTX 5090 (`241.4–256.8 tok/s`) |
| **Cold Prefill (`pp4096` / `pp16384`)** | **`15,074.4 / 13,528.3 tok/s`** | `0.27 s / 1.21 s` | `42.15 GiB` | Auto `chunk = 4096` |
| **`128K` Sparse-QSA NIAH (`128,000` tok)** | **`10,002.9 tok/s` pf · `177.6 tok/s` dec** | `12.80 s` prefill | `43.80 GiB` | **PASS** (`"739184"`), `+64.9%` faster 128K decode |
| **Live HTTP SSE (`512` tok) — Code / JSON / Prose** | **`699.8 / 792.8 / 357.2 tok/s` E2E** *(dec `717.8 / 815.1 / 361.0`)* | `17.5–19.5 ms` | `42.79 GiB` | `/v1/messages`, `/v1/decisions` (`63 ms`), `/v1/systemone` (`64 ms`) PASS |
| **64-Slot Batching (`--slots 64 --ctx 4096`, `temp=0.0`)** | **`5,883.8` JSON · `4,748.7` code · `2,707.3` prose tok/s** | **`56.8–57.3 ms`** p50 | `49.53 GiB` | Auto GPU PLE (`0` cold page faults); beats 5090 code (`4,095`) by **`+16.0%`** |
| **64-Slot Batching (`--slots 64 --ctx 4096`, `temp=1.0, top_p=0.95`)** | **`3,225.4 tok/s`** (`2,647.7` 64-distinct) | `102.5 ms` p50 | `49.53 GiB` | Beats RTX 5090 (`2,075–2,183 tok/s`) by **`+48%..+55%`** |

### 3.2 GGUF `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` + `dflash-Qwen4-35B-A3B-Q8_0.gguf` (Zero Env Flags)

| Workload | RTX PRO 6000 (`600 W`) | vs `1×` RTX 3090 (`sm_86`) | Notes |
|---|---:|---:|---|
| **Plain `M=1` Decode (`tg128`)** | **`294.98 tok/s`** (`3.39 ms/tok`) | **`1.73×`** (`170.1 tok/s`) | **`24/24` exact** vs `llama.cpp` (auto `kv=f16`, `32.17 GiB`) |
| **`DFlash-2` (`B=8`) — Math / Python / JSON** | **`605.88 / 756.30 / 877.41 tok/s`** | **`1.88× / 1.67× / 1.72×`** (`322 / 453 / 509`) | `128/128` exact math & JSON (`90.2%` accept, `7.11 tok/rnd`) |
| **Cold Prefill (`pp4096`)** | **`17,514.03 tok/s`** (`233.9 ms`) | **`2.88×`** (`6,070.7 tok/s`) | Auto `VramSharded` 20.5B PLE (`34.10 GiB` @ `128K`) |
| **`125K` Sparse-QSA NIAH + Turn-2 Prefix Cache** | **`16,760.4 tok/s` pf (`7.46 s`) · `304.39 tok/s` T2 dec** | **`3.50×` pf** (`4,793 tok/s`, `26.1 s`) | **PASS** (`582139`), `100.0%` hit (`125,006`), **`17.4 ms` cached TTFT (`429×`)** |
| **Live HTTP SSE (`256` tok) — Code / JSON / Prose** | **`587.4 / 694.5 / 251.0 tok/s` E2E** *(dec `612.5 / 729.5 / 254.6`)* | **`+63%` JSON** (`425 tok/s`) | **`BurstEdit`: `698.2 tok/s` E2E (`715.5` dec)**; Turn-2 `22.0 ms` TTFT |

---

## 4. All Other Supported LLM & Decision Models on 600W RTX PRO 6000

| Model Family & Checkpoint | CLI Decode (`tok/s`) | CLI Prefill `pp4096` (`tok/s`) | Live HTTP E2E `code / struct / prose` (`tok/s`) | vs `1×` RTX 3090 / RTX 5090 & Parity | VRAM |
|---|---:|---:|---|---|---:|
| **Muse Glimmer 1.5 30B** (`NVFP4` + `DFlash-2` 16-node tree) | **`484.90`** (`n=512` LRU) | **`12,968`** (`pp2048`) | **`506.3` `code` (best `529.1`) · `763.4` `copy` (best `900.6`) · `255.8` `prose`** *(5-trial median)* | Beats **1× 3090** (`402.4`) by **`+26%`** & **RTX 5090** (`498.8 / 726.6`) on `code` & `copy` | `25.25 GiB` |
| **Mistral 5 Nano** (`NemoChonk-Nano-95B-A7B`, depth-3 MTP) | **`238.1–258.8`** (`178.7` plain, `167.0` @ `1M`) | **`4,930.9`** | **`218.4` direct · `247.5` reasoning · `407.5` `BurstEdit`** | Does **not** fit 24/32/48 GB cards; Mistral vLLM fork crashes on `sm_120a`; `100%` SHA-256 parity | `51.93–60.91 GiB` |
| **Inkling-2-Mini** (`NVFP4`+`MXFP8` + `DSpark` / **Inco `DFlash2`**) | **`545.4`** DSpark · **`556.4`** DFlash2 · **`533.1`** `T=0.6` (`206.7` plain) | **`21,302.9`** (`192.3 ms`) | DSpark: **`505.0 / 501.1 / 254.6`** · **Inco DFlash2: `652.4 / 548.6 / 281.2`** *(dec **`702.0`**!)* · **`c=64`: `3,418.5` greedy / `2,558.5` `T=1.0`** | **`6.04×` 3090 `pp4096`** (`3,526`), **`2.42×` 3090 `tg`** (`229.4`), **`+37%` over 5090 `c=64`** (`2,490`); **`5/5` greedy & `5/5` sampled exact** | `20.27–20.35 GiB` |
| **Flint v1.1** (`39.8B/2.5B` `NVFP4` + **`Flint-DFlash2-Q8_0` `B=8`** / pure `M=1`) | **`871.9`** `tg128` (`509.4` code · **`736.4` JSON** · `458.0` prose; `428.8–434.5` pure `M=1`) | **`22,444.5`** (`M=1`) · **`18,628.2`** (`+DFlash2` taps) | **`698.5–707.3` code · `782.2` JSON · `370.5` prose** *(dec **`753–762` code / `855` JSON**; `T=0.6`: **`385.9–447.2`**)* | **`3.72×` 3090 decode** (`234.3`), **`256/256 × 3` greedy & `T=0.6` seed-777 exact**, `8K` NIAH PASS (`16,846` pf), `16/16` prefix parity | `24.03 GiB` (`23.57` `M=1`) |
| **Nemotron-3.5-Lightning-30B-A3B** (`Q4_0` / `UD-Q4_K_M` / **`NVFP4`** + `MTP`) | `Q4_0`: **`738.0`** (`349.1` plain) · `Q4_K_M`: **`705.1`** (`328.9` plain) · **`NVFP4`: `613.0` `tg128` (`518.0` JSON / `445.8` py, `296.4` plain)** | `Q4_0`: **`23,930.4`** · `Q4_K_M`: **`22,695.3`** · `NVFP4`: **`10,931.8`** | `Q4_0`: **`414.0 / 472.5 / 389.0`** · `Q4_K_M`: **`392.3 / 450.8 / 389.7`** · **`NVFP4`: `391.6 / 471.7 / 347.8`** | **`128/128 × 3` exact MTP parity** across **all three** (`Q4_0`, `UD-Q4_K_M`, and `NVFP4`!) | `19.91 / 25.14 / 21.22 GiB` |
| **Tencent Hy-MT3-1.8B** (`Q4_K_M` / `Q8_0` text translation, `hunyuan-dense`) | `Q4_K_M`: **`764.1` plain `M=1` · `2,001.2` `BurstEdit`**; `Q8_0`: **`608.7` plain `M=1` · `1,836.3` `BurstEdit`** | `Q4_K_M`: **`37,195.9` `pp512`** (`23,841.9` `pp4096`) · `Q8_0`: **`42,805.0` `pp512`** (`26,115.4` `pp4096`) | `Q4_K_M`: **`702.5` ZH→EN (`95 ms`) · `697.4` EN→ZH (`62 ms`) · `1,460.9` EN→DE**; `Q8_0`: **`571.7 / 566.0 / 1,225.1`** | **`1.69×` 3090 `M=1`** (`453 / 360`), **`1.96–1.97×` 3090 `BurstEdit`** (`1,019 / 932`), **`2.24–2.28×` 3090 `pp512`** (`16.3k / 19.1k`); 4K NIAH PASS | `2.39 / 2.99 GiB` @ `8K` |
| **Nemotron-3-Nano-4B** (`Q8_0`) | **`303.81`** | **`23,795.6`** (`pp512` `21,755.4`) | **`328.5 / 419.3 / 311.1`** *(dec `333.4 / 427.9 / 315.2`)* | `12.7–14.5 ms` HTTP TTFT, `32 ms` `/v1/systemone` | `5.99 GiB` |
| **Nemotron-3.5-Decision-8B** (`Q4_K_M`, bidirectional `mistral3`) | decision-only | — | `/v1/decisions` **`30.4 ms`** · `/v1/systemone` **`29.5 ms`** *(5-trial median)* | **`2.96×` faster** than RTX 3090 (`89.9 / 86.3 ms`), `BAT = 0.0` | `5.2 GiB` |
| **Qwen3.6-35B-A3B** (`UD-Q4_K_M` + `DFlash` `Q8_0` `B=16`) | **`391.5` math · `453.3` py · `666.3` JSON** (`503.4` inline MTP, `326–428` plain) | **`17,321.5`** (`236.5 ms`) | **`409.0 / 537.6 / 360.2`** *(dec `424.7 / 566.3 / 371.7`)* | `128/128` exact JSON (`10.67 tok/rnd`), auto `kv=f16` | `23.59 GiB` |
| **Qwen3.5-27B** (`IQ4_XS` Dense + `DFlash` `Q4_K_M` `B=16`) | **`221.1` math · `178.7` py · `316.9` JSON** (`95–134` plain) | **`5,109.6`** (`2.88×` 3090's `1,774`) | **`197.8 / 295.3 / 154.8`** *(dec `205.4 / 313.6 / 159.2`)* | **`1.87×–2.13×` faster than 1× 3090 + DFlash** (`118 / 84 / 168 tok/s`), **`128/128 × 3` exact!** | `22.27 GiB` |
| **Qwen3.5-9B** (`Q8_0` Dense + `DFlash` `Q4_K_M` `B=16`) | **`412.3` math · `495.3` py · `983.1` JSON** (`166–242` plain) | **`16,227.2`** | **`467.2 / 642.7 / 270.4`** *(dec `483.4 / 675.4 / 275.0`)* | Up to **`4.06×` over plain**, `128/128` exact JSON (`11.64 tok/rnd`) | `13.25 GiB` |
| **Qwen3.5-4B** (`IQ4_XS` Dense + `DFlash` `Q8_0` `B=16`) | **`567.9` math · `703.3` py · `1,071.3` JSON** (`407–558` plain) | **`25,870.7`** (`158.3 ms`) | **`632.5 / 809.8 / 429.2`** *(dec `655.7 / 847.3 / 438.1`)* | `128/128` exact py & JSON (`10.67 tok/rnd`), `14.4 ms` TTFT | `6.84 GiB` |

---

## 5. Speech-to-Text (ASR) & Speech-LLM (`Nemotron-3.5-Transcribe-30B-A4B`) on 600W RTX PRO 6000

Measured on official FLEURS English test clips (`en_us-1671__row_000110.wav` = `10.02 s` and `en_us-1852__row_000300.wav` = `25.68 s`, 5-run median after warmup):

| Audio Model | Quant | VRAM | `10.02 s` EN (`total` / **RTFx**) | `25.68 s` EN (`total` / **RTFx**) | vs `1×` RTX 3090 (`25.68 s` RTFx) |
|---|---|---:|---:|---:|---|
| **Nemotron 3.5 ASR Streaming (0.6B)** | `q4_1` | `519.6 MiB` | **`11.37 ms` (`881.3×`)** | **`17.78 ms` (`1,444.1×`)** | **`2.02×` faster** (`714.7×` / `35.93 ms`) |
| **Cohere Transcribe 2.0 Nano (0.45B)** | `q4_1` | `446.3 MiB` | **`12.52 ms` (`800.4×`)** | **`21.65 ms` (`1,186.3×`, `5,542 tok/s`)** | **`1.89×` faster** (`627.6×` / `40.92 ms`) |
| **Cohere Transcribe 2.0 Full (2.15B)** | `q4_1` | `1,483.7 MiB` | **`25.10 ms` (`399.3×`)** | **`42.55 ms` (`603.5×`, `2,946 tok/s`)** | **`1.91×` faster** (`315.9×` / `81.30 ms`) |
| **Whisper Large v3 Turbo (0.81B)** | `q4_1` / `q8_0` | `729 / 1,058 MiB` | **`26.01 ms` (`385.2×`)** | **`30.68 ms` (`836.9×`)** / **`33.37 ms` (`769.5×`)** | **`2.13–2.16×` faster** (`387.9×` / `361.3×`) |
| **Whisper Large v3 (1.55B)** | `q4_1` / `q8_0` | `1.52 / 2.10 GiB` | **`67.31 ms` (`148.9×`)** | **`97.60 ms` (`263.1×`)** / **`113.88 ms` (`225.5×`)** | **`1.65–1.70×` faster** (`159.4×` / `132.6×`) |
| **Nemotron 3.5 Transcribe 30B-A4B + `DFlash2`** | `IQ4_NL` + `F16` PEE + `BF16` `DFlash2` | `22.09 GiB` | **`85.92 ms` (`116.6×`)** *(`exact=true`)* | **`141.20 ms` (`181.9×`, `437.7 tok/s`, `10.60 tok/rnd`)** *(`exact=true`)* | **`2.34×` faster** than 3090 + DFlash2 (`77.7×` / `330.40 ms`) |
