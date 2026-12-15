# Qwen4-35B-A3B & Swift-Qwen4-35B-A3B on Intel Panther Lake (Arc B390 `Xe3`, 32 GB UMA)

This recipe covers running **Qwen4-35B-A3B**, **Swift-Qwen4-35B-A3B** (`GSQ-RCO` / standalone Engram / Strata MTP), and **Qwen4 DFlash 2** (`qwen4exp`, 35B MoE + 20.5B Engram/N-Gram PLE + 2B MTP or block-8 DFlash 2) on **Intel Panther Lake / Arc B390 (`Xe3`)** unified-memory laptops via Vulkan (`Mesa 26.2.5 ANV`, `8×16×16` XMX Cooperative Matrix + explicit SIMD32 compute). See [`docs/superpowers/specs/2026-12-13-intel-panther-lake-arc-b390-architecture-and-benchmarks.md`](../../docs/superpowers/specs/2026-12-13-intel-panther-lake-arc-b390-architecture-and-benchmarks.md) for full architecture and kernel fix notes.

---

## Key Capabilities on Intel Arc B390 (`Xe3`)

- **Explicit Intel Xe SIMD32 Default (`crates/vk/src/device.rs`):** Forces `required_subgroup_size = 32` when `min_subgroup_size < 32 && max_subgroup_size >= 32` so heavy `M=8` GEMV shaders never silently drop to SIMD16 and corrupt `subgroupShuffleXor(..., 16u)` — lifting both `M=1` decode (`31.37 → 32.44 t/s`) and `M=8` verify (`98.67 → 109.87 t/s`).
- **FP16 GDN State (`gdn_f16`) + Single-Slot `ReplaySSM` (`batch_m = 8`):** Stores all 30 GDN `[128 × 128]` recurrent states in finite-clamped FP16 with FP32 register math (`1.03–1.08 ms`/30L, `-440 MiB` VRAM), fitting **`ctx = 131,072` (128K)** in **`20.90 GiB`** on a 32 GB laptop (`23.16 GiB` heap via `ttm.pages_limit=5997757`) with zero-copy `mmap` Engram/PLE (`0 GiB` GPU VRAM).
- **Planar `Q6KP` Screened Exact `lm_head` (`+0.00 GiB` VRAM):** `M=1,2` use hi4+lo2 exact screening (`2.90 ms`, `1.44×` faster than `gemv_kq`), while `M=4,8` use single-pass batched logits (`4.34–4.40 ms` across all 8 tokens).
- **Speculative Decoding (`MTP`, `DFlash 2` Block-8, & OpenAI `"prediction"` `BurstEdit`):** Narrow `(64×16)` / `(32×16)` Intel Xe `8×16×16` XMX CoopMat tiles + finite-clamped `Q4_OP_DF2_SWIGLU_F16` power block-8 **DFlash 2** (`dflash-Qwen4-*.gguf`), **Hybrid MTP+Burst**, **OpenAI `"prediction"` `BurstEdit`** (`82.43 t/s` decode / `69.44 t/s` wall), and exact `temperature > 0` Leviathan/Chen rejection sampling.
- **Native XMX Vision (`mmproj-F16.gguf`) & Calibrated Decisions:** Auto-discovers sibling `mmproj-F16.gguf` and serves `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, and `/v1/systemone` (`noul`, `choice`, `score`, `box`) from the same loaded weights.

---

## Memory Budget (`lunatic-local info`, 32 GB Laptop)

Measured on Intel Core Ultra X7 358H / Arc B390 (`30 GiB` RAM, `ttm.pages_limit=5997757` → `23.16 GiB` Vulkan heap, `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` + `IQ4_NL` PLE):

| Context (`--ctx`) | KV Format | Weights | KV Cache | State + Fixed | `info` Total | Live GPU Allocated (`perf_qwen4`, `batch_m=8`) |
|---|---|---:|---:|---:|---:|---:|
| **`4,096`** | `F16` | `18.77 GiB` | `0.09 GiB` | `0.47 GiB` | **`19.32 GiB`** | — |
| **`8,192`** | `F16` | `18.77 GiB` | `0.17 GiB` | `0.47 GiB` | **`19.41 GiB`** | **`19.56 GiB`** |
| **`32,768`** | `Q8_0` | `18.77 GiB` | `0.37 GiB` | `0.47 GiB` | **`19.60 GiB`** | — |
| **`131,072` (128K)** | `Q8_0` | `18.77 GiB` | `1.46 GiB` | `0.47 GiB` | **`20.70 GiB`** | **`20.90 GiB`** |

*Note: Engram / PLE shard (`11.52 GB` `IQ4_NL`) streams via zero-copy `mmap` / parallel `pread` (`0 GiB` GPU VRAM).*

---

## Verified Benchmarks Across Context Lengths (`main @ 99a6532`)

Measured on **Intel Core Ultra X7 358H / Arc B390 iGPU** (35 W PL1 / 60 W PL2 laptop, Mesa 26.2.5 ANV Vulkan 1.4, `Qwen4-35B-A3B-UD-IQ4_XS`, `gdn=f16`, `replay_ssm=true`, `batch_m=8`, explicit SIMD32).

### 1. Direct GPU Kernel Scaling by Context Depth (`perf_qwen4 --ctx 131072 --pos <N> --profile`)

| Context Depth (`pos`) | `M=1` Full Step (GPU) | `M=8` Verify Step (GPU) | `qsa_idx_topk` (`M=1` / `M=8`) | `q6kp_lm_head` (`M=1` / `M=8`) | `gdn_deltarule` (`M=1` / `M=8`) |
|---|---:|---:|---:|---:|---:|
| **`0` (`ctx=8K`, `19.56 GiB`)** | **`30.82 ms` (`32.44 t/s`)** | **`72.81 ms` (`109.87 t/s`)** | `0.09 / 0.09 ms` | `2.90 / 4.40 ms` | `1.03 / 4.57 ms` |
| **`16,384` (`ctx=128K`, `20.90 GiB`)** | **`33.06 ms` (`30.24 t/s`)** | **`76.22 ms` (`104.96 t/s`)** | `0.79 / 2.67 ms` | `2.94 / 4.39 ms` | `1.09 / 4.93 ms` |
| **`32,768` (`ctx=128K`, `20.90 GiB`)** | **`32.69 ms` (`30.59 t/s`)** | **`78.32 ms` (`102.14 t/s`)** | `1.13 / 4.92 ms` | `2.96 / 4.35 ms` | `1.22 / 4.78 ms` |
| **`65,536` (`ctx=128K`, `20.90 GiB`)** | **`34.03 ms` (`29.39 t/s`)** | **`82.13 ms` (`97.41 t/s`)** | `1.81 / 9.53 ms` | `2.97 / 4.34 ms` | `1.10 / 4.76 ms` |
| **`125,000` (`ctx=128K`, `20.90 GiB`)** | **`34.51 ms` (`28.98 t/s`)** | **`91.11 ms` (`87.81 t/s`)** | `3.00 / 17.63 ms` | `2.93 / 4.34 ms` | `1.08 / 4.64 ms` |

*Sparse QSA keeps `M=1` within `10.7%` and `M=8` within `20.1%` across the entire `0 → 125K` span.*

### 2. End-to-End Prefill, Decode & NIAH Across Context Lengths (`ctx=131072`, HTTP SSE + `perf_qwen4`)

| Prompt Length | Mode | Prefill (`pp`) | TTFT | Decode (`tg`) | Notes / Verification |
|---|---|---:|---:|---:|---|
| **`512` tok** | `perf_qwen4 --pp 512` / HTTP | **`928.5 t/s`** *(846.0 HTTP)* | `0.55 s` | **`47.51 t/s`** *(MTP `acc=31/33`, `parity=true`)* | `serve` prose warm: `40.43 t/s` wall |
| **`2,048` tok** | `perf_qwen4 --pp 2048` / HTTP | **`1,297.0 t/s`** *(1,238.5 CLI)* | `1.56 s` | **`36.07 t/s`** *(HTTP, thermal-soaked)* | NIAH PASS |
| **`8,177` tok** | HTTP SSE (`--ctx 131072`) | **`1,288.9 t/s`** | `6.34 s` | **`34.52 t/s`** *(128 tok)* | NIAH PASS |
| **`16,381` tok** | HTTP SSE (`--ctx 131072`) | **`1,299.7 t/s`** | `12.60 s` | **`37.57 t/s`** *(128 tok)* | NIAH PASS |
| **`32,781` tok** | HTTP SSE (`--ctx 131072`) | **`1,285.3 t/s`** | `25.50 s` | **`32.77 t/s`** *(128 tok)* | NIAH PASS |
| **`65,581` tok** | HTTP SSE (`--ctx 131072`) | **`1,268.9 t/s`** | `51.68 s` | **`31.45 t/s`** *(102 tok)* | README haystack `@76.7K`: `851.3 t/s`, NIAH PASS |
| **`120,115` tok** | HTTP SSE (`--ctx 131072`) | **`1,239.4 t/s`** | `96.92 s` | **`33.37 t/s`** *(128 tok)* | NIAH PASS |
| **`125,000` tok** | `perf_qwen4 --long-test 125000` | **`719.2 t/s`** *(README haystack)* | `173.81 s` | **`41.48 t/s`** *(MTP `acc=3/3`)* | `needle_582139=true`, `GPU=20.90 GiB` |

*Sustained 35 W PL1 laptop thermal soaking reduces HTTP decode after 10–90 s prefills vs short-burst PL2 (`40.4–47.5 t/s`).*

### 3. BurstEdit (`prediction`) & Calibrated `/v1/systemone`

| Workload | Pure Decode (`tg`) | End-to-End Wall | Notes |
|---|---:|---:|---|
| **OpenAI `"prediction"` `BurstEdit`** (`129 tok`, Python refactor) | **`82.43 t/s`** | **`69.44 t/s`** *(TTFT `305 ms`)* | 100% lossless `M=8` `ReplaySSM` verification |
| **`/v1/systemone`** (`noul` + `choice`, 2 Qs) | — | **`567.5 ms`** | `dup=0.9837`, `team=billing (0.9991)` |

---

## Quick Start

```bash
# Build Vulkan release binaries
cargo build --release --bin lunatic-local --bin perf_qwen4

# Serve Qwen4-35B-A3B @ 128K context on 32 GB UMA (auto-discovers shard-2 PLE, mmproj, and sibling MTP/DFlash 2)
./target/release/lunatic-local serve \
  models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --ctx 131072

# Serve Swift-Qwen4-35B-A3B (auto-discovers ./engram/*.gguf_file & ./Strata_mtp-*.gguf, or pass --ple)
./target/release/lunatic-local serve \
  models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf \
  --ple models/engram/Swift-Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --host 127.0.0.1 --port 8080 --ctx 65536

# Run 125K NIAH & GPU depth profiling
./target/release/perf_qwen4 \
  --model models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx 131072 --long-test 125000
./target/release/perf_qwen4 \
  --model models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx 131072 --pos 125000 --profile
```
