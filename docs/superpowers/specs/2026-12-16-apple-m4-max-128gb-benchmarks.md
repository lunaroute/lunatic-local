# Apple M4 Max (128 GB, 40-Core Metal 4 GPU): 3-Way Frontier, `llama.cpp` Comparisons & Systems Benchmarks

## Overview

This report compares throughput, kernel performance, RULER-style retrieval, perplexity and task scores on a **40-core Apple M4 Max with 128 GB unified memory** (`MTLGPUFamilyApple9`, `107.52 GiB` Metal recommended working set, **`422.9 GB/s`** streaming DRAM ceiling, **`13.55 TFLOP/s`** BF16 `simdgroup_matrix` ceiling, macOS 27.2) comparing:

1. **Qwen4-35B-A3B-UD-IQ4_XS** (`unsloth/Qwen4-35B-A3B-GGUF`, 2-shard: `20.52 GB` trunk/MTP + `11.52 GB` Engram PLE)
2. **Swift-Qwen4-35B-A3B-IQ4_XS** (`ukisai/Swift-Qwen4-35B-A3B-GGUF`, `20.52 GB` trunk/MTP + identical symlinked `11.52 GB` PLE shard)
3. **Inkling-2-Mini-UD-IQ4_XS** (`unsloth/Inkling-2-Mini-GGUF`, `15.73 GB` trunk + `0.50 GB` `dspark-Inkling-2-Mini-Q8_0.gguf`)

**Tested Software Baseline:** `lunatic-local` `v0.4.8` release (`info` + `.qsc` sidecar + sanity) and `main` commit `8c17940` (including PRs #32, #33, #34) vs Homebrew `llama.cpp 1.1.1` (build 12977, `1579b0254`). `cargo test --workspace` passed **142/142** tests (33 hardware-model tests ignored).

---

## 1. M4 Max 40-Core Silicon Ceiling (`metal_m4_bench`)

These are measured peaks, not hardware limits. To repeat the kernel measurements on Apple Silicon at `8c17940`:

```sh
LUNATIC_REQUIRE_GPU=1 LUNATIC_REQUIRE_METAL4=1 cargo test --locked --release \
  -p kernels --test metal_m4_bench -- --nocapture
```

See the [serving recipe](../../../recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-max.md) for model setup. The HTTP and evaluation tables are historical results, not a fully reproducible suite. The original model hashes, workload scripts, prompts, seeds, grading harness and raw logs are not included. For a repeat run, record those inputs, the server flags (including draft mode), timing boundaries and cache state alongside the results.

- **Raw GPU DRAM Streaming Roof:** **`422.9 GB/s`**
- **Matrix Roof (`12288 × 512 × 2048`):** **`13.55 TFLOP/s`** (`BF16`, `BM=64, BN=64`, 4 WGs/core); `Q8_0` hits **`12.63 TFLOP/s`** with `BM=64, BN=128` (2 WGs/core) vs `11.10 TFLOP/s` with `BM=64, BN=64` (4 WGs/core)
- **Metal 4 `RecordedCmd` Overhead:** `1,200` barrier-chained dispatches in `2.139 ms` (**`1.78 us / dispatch`**)
- **Raw `perf_qwen4` / `qwen4exp` Micro-Showdown:** Plain `M=1` `100.21 t/s` (`9.98 ms/step`, peak `103.50 t/s`), `pp512` **`1,436.8 t/s`**

### 1.1 Decode GEMV Bandwidth Utilization Across Quant Formats (40-Core Actionable Finding)

| Format | Shape / Payload | Latency | Effective Bandwidth | % of `422.9 GB/s` Roof | Notes |
|---|---|---:|---:|---:|---|
| `Q6_K` | `16384×4096` (`55.1 MB`) | `0.16 ms` | **`348.0 GB/s`** | **82.3%** | Saturates 40 cores well |
| `Q8_0` | `16384×4096` (`71.3 MB`) | `0.21 ms` | **`332.7 GB/s`** | **78.7%** | Saturates 40 cores well |
| `Q4_K` | `32768×4096` (`75.5 MB`) | `0.31 ms` | `247.2 GB/s` | 58.5% | Moderate headroom left |
| `IQ3_XXS` | `32768×4096` (`51.4 MB`) | `0.26 ms` | `200.1 GB/s` | 47.3% | Below streaming peak |
| **`IQ4_XS`** | `32768×4096` (`71.3 MB`) | `0.61 ms` | **`116.9 GB/s`** | **27.6%** | Profile kernel |
| **`Q5_K`** | `32768×4096` (`92.3 MB`) | `0.79 ms` | **`116.4 GB/s`** | **27.5%** | Profile kernel |
| **`NVFP4`** | `32768×4096` (`75.5 MB`) | `0.77 ms` | **`97.4 GB/s`** | **23.0%** | Profile kernel |

The `116.9 GB/s` measurement is from the M4 Max, not the 10-core M4 (`96.4 GB/s` streaming peak). Bandwidth alone cannot identify the limiting resource. On a 40-core M4 Max (`422.9 GB/s`), `IQ4_XS`, `Q5_K`, and `NVFP4` GEMV reach only 23–28% of memory bandwidth. *(PR #41 in `v0.4.10` updated `gemv_kq.metal` and `gemv_id_misc.metal` for Flint, leaving `gemv_l4t.metal` `IQ4_XS` untouched.)*

**Read the table above as a single-point measurement, not a format ranking.** Each row is one `32768×4096` `M=1` dispatch on one 40-core M4 Max, captured at `8c17940` **before** PR #47 (`e1c9acc`) revised `gemv_l4t.metal` (`IQ4_XS`) and `gemv_kq.metal` (`Q5_K`, `Q6_K`). Repeating this test on a 10-core M4 at `main` (`18dcadb`) puts every format between `88.6` and `102.9 GB/s` against a `95.6 GB/s` roof, with `IQ4_XS` at `92.7%`, `Q5_K` at `102.3%` and `NVFP4` at `107.6%` (51–92 MB tensors partially hit SLC across the timed iterations): the format ordering inverts and no format is an outlier. The per-format `lunatic-local bench` totals in [the M2 Ultra recipe](../../../recipes/qwen4-35b-a3b/qwen4-35b-a3b-m2-ultra.md) ([#105](https://github.com/lunaroute/lunatic-local/pull/105)) are a different measurement again — they sum a model's tensors per format, so small totals (e.g. `Q8_0` `0.88 GB` at `43.8 GB/s`) are dispatch-overhead bound. Do not choose a GGUF quantization from any of these tables; the bytes dominate, and a like-for-like `A-B-B-A` token-throughput comparison on your own machine is the only useful signal.

---

## 2. Kernel Prefill, End-to-End HTTP Speed & `llama.cpp 1.1.1` Baselines

### 2.1 Prefill Sweep (`perf_qwen4` / `perf_inkling` vs `llama-bench` build 12977)

| Model (`IQ4_XS`) | Context / Depth | `lunatic-local` | `llama-bench` Metal | Speedup |
|---|---|---:|---:|---:|
| Qwen4-35B-A3B | `pp512` | **`1,394.3 t/s`** | `1,012.9 t/s` | **1.38×** |
| Qwen4-35B-A3B | `pp2048` | **`1,361.3 t/s`** | `999.4 t/s` | **1.36×** |
| Qwen4-35B-A3B | `pp8192` | **`1,381.0 t/s`** | — | — |
| Swift-Qwen4-35B-A3B | `pp512` / `pp2048` | — | `1,327.4` / `1,261.4 t/s` | — |
| Inkling-2-Mini | `pp512` | **`826.1 t/s`** | `334.9 t/s` | **2.47×** |
| Inkling-2-Mini | `pp2048` | **`742.6 t/s`** | `187.7 t/s` | **3.96×** |
| Inkling-2-Mini | `pp8192` | **`622.3 t/s`** | — | — |

### 2.2 End-to-End HTTP SSE Decode Workloads (`--ctx 32768`)

`llama-server` Inkling DSpark ran with `-md dspark-Inkling-2-Mini-Q8_0.gguf --spec-draft-n-max 3`.

| Model | Workload | `lunatic-local` Spec | `lunatic-local` Plain | `llama.cpp 1.1.1` Plain | `llama.cpp 1.1.1` DSpark | Speedup (`lunatic` vs `llama` Plain) |
|---|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | `prose_256` (`T=0`) | **86.59 t/s** | 79.90 t/s | 75.62 t/s | — | **1.15×** |
| Qwen4-35B-A3B | `code_512` (`T=0`) | **98.13 t/s** | 85.61 t/s | 77.20 t/s | — | **1.27×** |
| Qwen4-35B-A3B | `edit_burst` (`T=0`) | **91.96 t/s** | 85.37 t/s | 76.63 t/s | — | **1.20×** |
| Qwen4-35B-A3B | `json_tool` (`T=0`) | **105.68 t/s** | 90.35 t/s | 74.81 t/s | — | **1.41×** |
| Qwen4-35B-A3B | `sampled_code` (`T=0.6`) | **95.19 t/s** | 86.88 t/s | 76.14 t/s | — | **1.25×** |
| Swift-Qwen4-35B-A3B | `prose_256` (`T=0`) | **91.33 t/s** | 86.30 t/s | 78.05 t/s | — | **1.17×** |
| Swift-Qwen4-35B-A3B | `code_512` (`T=0`) | **108.90 t/s** | 86.15 t/s | 67.34 t/s | — | **1.62×** |
| Swift-Qwen4-35B-A3B | `edit_burst` (`T=0`) | **106.94 t/s** | 90.42 t/s | 63.09 t/s | — | **1.70×** |
| Swift-Qwen4-35B-A3B | `json_tool` (`T=0`) | **127.03 t/s** | 90.54 t/s | 69.67 t/s | — | **1.82×** |
| Swift-Qwen4-35B-A3B | `sampled_code` (`T=0.6`) | **107.53 t/s** | 85.53 t/s | 69.07 t/s | — | **1.56×** |
| Inkling-2-Mini | `prose_256` (`T=0`) | 48.61 t/s *(bug)* | **67.91 t/s** | 14.65 t/s | 24.71 t/s | **4.64×** |
| Inkling-2-Mini | `code_512` (`T=0`) | 45.13 t/s *(bug)* | **63.47 t/s** | 12.50 t/s | 24.62 t/s | **5.08×** |
| Inkling-2-Mini | `edit_burst` (`T=0`) | 48.36 t/s *(bug)* | **66.39 t/s** | 13.64 t/s | 29.41 t/s | **4.87×** |
| Inkling-2-Mini | `json_tool` (`T=0`) | 43.99 t/s *(bug)* | **68.29 t/s** | 12.93 t/s | 32.10 t/s | **5.28×** |
| Inkling-2-Mini | `sampled_code` (`T=0.6`) | 45.44 t/s *(bug)* | **64.32 t/s** | 14.01 t/s | 23.45 t/s | **4.59×** |

*(Plain Inkling in `lunatic-local` is **4.6×–5.3× faster** than `llama.cpp` Plain and **2.1×–2.8× faster** than `llama.cpp` DSpark, while `lunatic-local`'s DSpark path currently suffers from the Metal 4 bug detailed in Section 7.)*

---

## 3. Interleaved `A-B-B-A` Kernel & Flag Ablations

Each ablation ran interleaved `A-B-B-A` trials on the same idle GPU:

| Experiment | Condition A (Avg) | Condition B (Avg) | Delta |
|---|---:|---:|---:|
| `v0.4.8` vs `8c17940` (`pp~2K`; includes #32, not isolated) | `1,129.3 t/s` | `1,350.0 t/s` | **`+19.54%`** |
| PR #33: Qwen4 MTP `default` vs `QWEN4_EXACT_VERIFY=1` + `LUNATIC_MTL_MATH=safe` | `92.84 t/s` | `108.14 t/s` | **`+16.48%`** |
| `LUNATIC_ICB=0` vs `1` (`MTLIndirectCommandBuffer`, Qwen4 plain) | `92.04 t/s` | `93.28 t/s` | `+1.35%` |
| `LUNATIC_Q6KP=0` vs `1` (Qwen4 plain) | `90.32 t/s` | `90.83 t/s` | `+0.56%` |
| PR #24: Inkling DSpark (`n=3`) SPIRV-Cross (`NATIVE=0`) vs Native MSL (`NATIVE=1`) | `60.12 t/s` | `56.98 t/s` | `-5.22%` *(masked by 0% DSpark accept; prefill improved `246.8 -> 207.5 ms`)* |

---

## 4. RULER-Style Four-Passkey Retrieval & Multi-Turn Prefix Cache (`4K`–`216K`)

Four distinct passkey needles (`ALPHA-7419`, `DELTA-3825`, `SIGMA-9042`, `OMEGA-5163`) followed by a Turn-2 recall query:

| Model | Prompt Tokens | Needles Found | Cold Prefill | Decode | Turn-2 Cached TTFT (`cached_tokens`) |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B | 6,650 | **4/4** | 654.1 t/s | 78.65 t/s | `123.6 ms` (`6,682`) |
| Qwen4-35B-A3B | 53,884 | **4/4** | 1,286.5 t/s | 84.10 t/s | `147.2 ms` (`53,916`) |
| Qwen4-35B-A3B | 113,072 | **4/4** | 1,121.0 t/s | 76.57 t/s | `157.7 ms` (`113,104`) |
| Qwen4-35B-A3B | **215,728** | **4/4** | 1,088.1 t/s | 69.76 t/s | **`229.0 ms`** (`215,760`) |
| Swift-Qwen4-35B-A3B | 6,650 | **4/4** | 685.8 t/s | 82.62 t/s | `119.2 ms` (`6,682`) |
| Swift-Qwen4-35B-A3B | 53,884 | **4/4** | 1,301.1 t/s | 80.43 t/s | `145.7 ms` (`53,916`) |
| Swift-Qwen4-35B-A3B | 113,072 | **4/4** | 1,163.1 t/s | 73.68 t/s | `173.9 ms` (`113,104`) |
| Inkling-2-Mini (`--no-draft`) | 4,178 | **4/4** | 605.5 t/s | 48.84 t/s | `425.8 ms` (`4,096`) |
| Inkling-2-Mini (`--no-draft`) | 31,793 | **4/4** | 447.4 t/s | 25.88 t/s | `619.3 ms` (`31,744`) |
| Inkling-2-Mini (`--no-draft`) | 112,921 | **4/4** | 229.3 t/s | 10.67 t/s | **`503,149.3 ms` (`0` cached)** |

---

## 5. Multi-Slot Interleaved Agent Loops & API Surface Parity

### 5.1 `--slots 1` vs `--slots 8` & `LUNATIC_QUEUE=sjf` (`Swift-Qwen4-35B-A3B`, 8 Agents × 3 Rounds + 5-Req Burst)

| Config | Turn-1 Median TTFT | Return Median TTFT | Worst Return TTFT | Cached Returns | 5-Request Burst Walls (s) |
|---|---:|---:|---:|---:|---|
| `slots1_fifo` | 11.77 s | 13.54 s | 15.14 s | 0/16 | `[8.55, 22.07, 49.48, 35.54, 62.90]` |
| `slots8_fifo` | 13.40 s | **0.14 s** (**96×**) | **0.14 s** | **16/16** | `[8.19, 22.63, 8.41, 8.69, 8.92]` |
| `slots8_sjf` | 13.44 s | **0.14 s** (**96×**) | **0.15 s** | **16/16** | `[8.39, 22.15, 8.83, 9.09, 8.56]` |

Both eight-slot modes cached all 16 returns. The ~96× difference is relative to one slot; these medians show no additional TTFT improvement from SJF.

### 5.2 API Surface Smoke Tests (`/v1/*`)

All three models returned **HTTP 200** across every surface:

| Model | `/v1/responses` | `/v1/messages` | `/v1/decisions` (cold / warm) | `/v1/systemone` (cold / warm) |
|---|---:|---:|---:|---:|
| Qwen4-35B-A3B | 200 (`2,258.5 ms`) | 200 (`113.7 ms`) | 200 (`434.4 / 408.3 ms`) | 200 (`432.8 / 418.7 ms`) |
| Swift-Qwen4-35B-A3B | 200 (`330.2 ms`) | 200 (`108.9 ms`) | 200 (`411.0 / 407.6 ms`) | 200 (`417.0 / 416.0 ms`) |
| Inkling-2-Mini | 200 (`430.1 ms`) | 200 (`207.7 ms`) | 200 (`1,114.7 / 1,118.3 ms`) | 200 (`1,162.5 / 1,163.7 ms`) |

---

## 6. 3-Way Frontier Capability Benchmarks & `llama.cpp` Comparisons

All 1,356 graded generations executed programmatically on `lunatic-local main` (`8c17940`) with zero HTTP/server errors (Inkling used `--no-draft`).

### 6.1 Quality × Token-Efficiency × Latency Scorecard

| Benchmark | Model | Graded | Score | Avg Think Tok | Avg Total Tok | Avg Speed | Avg Wall/Prob |
|---|---|---:|---:|---:|---:|---:|---:|
| **AIME 2025** (`T=0.6, max=16K`) | Qwen4-35B-A3B | 19/30 | **63.3%** | 8,101.7 | 8,585.8 | 63.1 t/s | 156.49 s |
| **AIME 2025** (`T=0.6, max=16K`) | Swift-Qwen4-35B-A3B | 23/30 | **76.7%** | 6,814.5 | 7,394.2 | 47.6 t/s | 169.08 s |
| **AIME 2025** (`T=0.6, max=16K`) | Inkling-2-Mini | 20/30 | **66.7%** | 0 | 7,251.3 | 30.5 t/s | 264.53 s |
| **HumanEval+** (`T=0.0, max=4K`) | Qwen4-35B-A3B | 128/164 | **78.0%** *(94.5% base)* | 493.4 | 801.6 | 67.6 t/s | 13.94 s |
| **HumanEval+** (`T=0.0, max=4K`) | Swift-Qwen4-35B-A3B | 125/164 | **76.2%** *(92.1% base)* | 391.6 | 673.8 | 57.4 t/s | 13.26 s |
| **HumanEval+** (`T=0.0, max=4K`) | Inkling-2-Mini | 124/164 | **75.6%** *(90.9% base)* | 0 | 215.0 | 37.0 t/s | 7.03 s |
| **LiveCodeBench v6** (`T=0.6, max=8K`) | Qwen4-35B-A3B | 23/60 | **38.3%** | 4,672.1 | 4,887.4 | 87.4 t/s | 63.40 s |
| **LiveCodeBench v6** (`T=0.6, max=8K`) | Swift-Qwen4-35B-A3B | 24/60 | **40.0%** | 4,618.8 | 4,809.8 | **91.0 t/s** | 58.58 s |
| **LiveCodeBench v6** (`T=0.6, max=8K`) | Inkling-2-Mini | 20/60 | **33.3%** | 0 | 3,020.7 | 57.0 t/s | 61.42 s |
| **GPQA Diamond** (`T=0.6, max=8K`) | Qwen4-35B-A3B | 151/198 | **76.3%** | 2,514.2 | 2,833.3 | **90.5 t/s** | 33.67 s |
| **GPQA Diamond** (`T=0.6, max=8K`) | Swift-Qwen4-35B-A3B | 147/198 | **74.2%** | 2,283.1 | 2,579.5 | 88.2 t/s | 31.24 s |
| **GPQA Diamond** (`T=0.6, max=8K`) | Inkling-2-Mini | 126/198 | **63.6%** | 0 | 2,903.6 | 57.5 t/s | 56.29 s |

*Note:* Overnight and daytime runs used different workloads, so speed differences cannot be attributed to throttling alone. On `8c17940`, Inkling emitted CoT inside `content`; zeros in the thinking column mean not separately counted, not absence of reasoning. PR #38 in `v0.4.9` added dedicated `<|content_thinking|>` and tool-call parsing in `crates/serve/src/inkling_chat.rs`.

### 6.2 Perplexity smoke tests and HumanEval+ outcomes

The tools scored different token ranges. These PPL results do **not** test numerical parity. A direct comparison requires identical input bytes, token IDs, context, warm-up and scored positions.

- **Perplexity (`repo/README.md`):**
  - **Qwen4-35B-A3B (`IQ4_XS`):** `perf_qwen4` (`0..1024`) = **`6.5799`** vs `llama-perplexity` (`512..1024`) = **`5.8154`**
  - **Inkling-2-Mini (`IQ4_XS`):** `perf_inkling` (`0..1400`) = **`4.5997`** vs `llama-perplexity` (`512..1024`) = **`4.5302`** (`perf_*` scores the cold sequence from token 0)
- **Greedy `HumanEval+` (`T = 0.0`):** Agreement refers to task outcomes, not identical generated code or token IDs.
  - **Qwen4 Spec vs Plain (`n=30`):** **93.3% Plus (100.0% Base)** vs **90.0% Plus (96.7% Base)** (`29/30` matching outcomes)
  - **Qwen4 Spec vs `llama.cpp 1.1.1` (`n=50`):** **78.0% Plus (98.0% Base)** vs **78.0% Plus (96.0% Base)** (`48/50` matching outcomes)

---

## 7. Observations and follow-ups

These are reports from the benchmark campaign, not a retest of every issue on the release tag. Follow-up PRs are linked separately.

1. **Inkling 2 Mini DSpark on Metal 4 (0/21 drafts accepted; 3/5 exact greedy matches):**
   - `perf_inkling --model "$inkling" --draft dspark-Inkling-2-Mini-Q8_0.gguf --verify-parity` fails (`3/5` exact: prompts #3 & #4 diverge at tokens 34 and 59; `accept = 0/0, 0/6, 0/6, 0/5, 0/4`), and HTTP DSpark (`48.6 t/s`) is slower than plain (`67.9 t/s`).
   - `llama-server -md dspark-Inkling-2-Mini-Q8_0.gguf --spec-draft-n-max 3` on the exact same GGUFs doubles speed (`12.5–14.7 -> 23.5–32.1 t/s`). That comparison alone does not isolate a cause. [PR #43](https://github.com/lunaroute/lunatic-local/pull/43) investigates the `M=3` Metal threadgroup allocation.
2. **BUG — Oversized Prompts (`prompt_tokens > --ctx`) Bypass HTTP 400 Validation:**
   - Even after PR #37 (`v0.4.9`) clamped `max_tokens` to `max_model_len`, an oversized prompt still causes Qwen 4 to return a silent empty HTTP 200 SSE stream (`0.105 s`) and causes Inkling to panic in `tokio-rt-worker` at `crates/vk/src/metal.rs:697` (`read_buf_at` bounds assert), poisoning the engine lock (`503`) for subsequent requests. [PR #44](https://github.com/lunaroute/lunatic-local/pull/44) proposes validating the prompt length before generation.
3. **Inkling 2 Mini prefix-cache miss at `112.9K`:**
   - Turn-2 prefix cache hit cleanly at `4,178` (`425.8 ms`) and `31,793` (`619.3 ms`), but missed completely at `112,921` (`cached_tokens=0`, `503.1 s` Turn-2 TTFT).
   - At `8c17940`, `InklingPrefixCache` in `crates/model/src/inkling_gpu.rs` skips snapshots larger than `PREFIX_CACHE_MAX_BYTES` (1.5 GiB). Full-attention KV grows with prefix length. Check `approx_bytes` at insertion before treating the miss as a defect; snapshot size was not recorded.
4. **40-core GEMV profiling (`IQ4_XS`, `Q5_K`, `NVFP4`):**
   - Profile occupancy, memory traffic and instruction throughput before choosing a kernel optimization. Different quantization formats need not reach the same effective bandwidth.
   - The 23–28% figures are single-shape, single-machine and pre-PR #47 (see the note under §1.1); they do not reproduce on a 10-core M4 at `main`. Re-measure before treating any format as a tuning target.
5. **UX / Build — `lunatic-local info` Silent Fallback & macOS 27.2 CLT Build:**
   - When Metal init fails, `info` silently reports `LIMIT_GIB = 15.43` (`crates/cli/src/budget.rs:32`) instead of surfacing device init failure. On macOS 27.2 paired with Xcode 16.4, the reported build used Rust `1.100.1` and `DEVELOPER_DIR=/Library/Developer/CommandLineTools MACOSX_DEPLOYMENT_TARGET=15.0`.
6. **Changes after `8c17940`:**
   - `v0.4.9` includes grow-on-demand slot banks (#36), output token limits and poisoned-lock handling (#37), and Inkling tool/thinking parsing (#38). `v0.4.10` (`7baf4f6`) includes Flint optimizations (#41). The later CUDA commit `917b3f8` (#40) is not part of that tag.
