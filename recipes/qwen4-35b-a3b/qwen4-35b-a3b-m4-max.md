# Qwen4-35B-A3B & Swift-Qwen4-35B-A3B on Apple M4 Max (Metal 4, 128 GB unified memory)

This recipe covers serving **Qwen4-35B-A3B** and **Swift-Qwen4-35B-A3B** (`qwen4exp`) on a **40-core Apple M4 Max with 128 GB unified memory** through the Metal 4 backend (`v0.4.8` / `8c17940` baseline, notes for `v0.4.10`). The reported Metal working set is `107.52 GiB`. The memory estimates below cover up to 16 slots at 128K context. The separate 215.7K retrieval test does not establish capacity for 16 simultaneous long histories.

---

## Key points on M4 Max (40-core GPU, 128 GB)

- **Measured silicon ceiling (`metal_m4_bench`):** `422.9 GB/s` streaming DRAM bandwidth, `13.55 TFLOP/s` BF16 `simdgroup_matrix` (`BM=64 BN=64`), `1.78 us/dispatch` across `1,200` barrier-chained Metal 4 dispatches.
- **Head-to-head speed (`8c17940` + PR #32 / #33):**
  - **Qwen4-35B-A3B-UD-IQ4_XS:** `86.6 t/s` prose, `98.1 t/s` code, `105.7 t/s` JSON tool calls, `1,394.3 t/s` `pp512` (`1.38×` over `llama.cpp 1.1.1`).
  - **Swift-Qwen4-35B-A3B-IQ4_XS (shared Engram PLE):** `91.3 t/s` prose, `108.9 t/s` code, `127.0 t/s` JSON tool calls (**`1.82×`** over `llama.cpp 1.1.1`), using **1–21% fewer thinking tokens** than Qwen4 across the four reported benchmarks (about 1% on LiveCodeBench and 21% on HumanEval+).
- **Zero-copy shared Engram PLE across checkpoints:** `Qwen4-35B-A3B-UD-IQ4_XS` and `Swift-Qwen4-35B-A3B-IQ4_XS` used a shared `IQ4_NL` PLE shard (`00002-of-00002.gguf`, `11.52 GB`, zero-copy `mmap`) in this setup. Verify that your revisions have byte-identical shards before symlinking; matching quantization alone is not sufficient.
- **Interleaved agent slots (`--slots 8`, FIFO or SJF):** `16/16` cached returns at **`0.14 s` median return TTFT** vs `13.54 s` on `--slots 1` (~96×). Both eight-slot modes had the same median; the five-request burst ranged from `8.4–22.2 s` with SJF versus `8.2–22.6 s` with eight-slot FIFO.
- **215.7K RULER-style retrieval:** `Qwen4-35B-A3B-UD-IQ4_XS` achieves `4/4` needle recall at `215,728` prompt tokens (`1,088 t/s` prefill, `69.8 t/s` decode, **`229.0 ms` Turn-2 cached TTFT** with `215,760` cached tokens).

---

## Memory budget (`lunatic-local info`)

Models:
- `Qwen4-35B-A3B-UD-IQ4_XS` (`unsloth/Qwen4-35B-A3B-GGUF`, `.qsc` sidecar `20.51 GB` built in `46.0 s`)
- `Swift-Qwen4-35B-A3B-IQ4_XS` (`ukisai/Swift-Qwen4-35B-A3B-GGUF`, `.qsc` sidecar `20.51 GB` built in `53.4 s`)

Metal recommended working set (`MTLDevice.recommendedMaxWorkingSetSize`): **`107.52 GiB`**.

| Checkpoint | `--ctx` | `--slots` | Weights | KV | State | Fixed | `info` total |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Swift-Qwen4-35B-A3B-IQ4_XS` | 32,768 | 1 | 19.72 GiB | 0.37 GiB | 0.18 GiB | 0.29 GiB | **20.56 GiB** |
| `Swift-Qwen4-35B-A3B-IQ4_XS` | 32,768 | 8 | 19.72 GiB | 3.49 GiB | 1.41 GiB | 0.29 GiB | **24.91 GiB** |
| `Swift-Qwen4-35B-A3B-IQ4_XS` | 32,768 | 16 | 19.72 GiB | 6.58 GiB | 2.81 GiB | 0.29 GiB | **29.41 GiB** |
| `Swift-Qwen4-35B-A3B-IQ4_XS` | 131,072 | 1 | 19.72 GiB | 1.46 GiB | 0.18 GiB | 0.29 GiB | **21.65 GiB** |
| `Swift-Qwen4-35B-A3B-IQ4_XS` | 131,072 | 8 | 19.72 GiB | 13.93 GiB | 1.41 GiB | 0.29 GiB | **35.35 GiB** |
| `Swift-Qwen4-35B-A3B-IQ4_XS` | 131,072 | 16 | 19.72 GiB | 26.31 GiB | 2.81 GiB | 0.29 GiB | **49.13 GiB** |

*`per_layer_token_embd.weight` (`11.52 GB` shard 2) stays zero-copy `mmap` outside the static GPU weight budget. Starting in `v0.4.9` (#36), `--slots 8` allocates compact 4K-row banks on demand instead of reserving worst-case KV upfront.*

---

## Reported benchmarks (`8c17940`, macOS 27.2, M4 Max 128 GB)

### 1. HTTP throughput vs `llama.cpp 1.1.1` (`--ctx 32768`, build 12977)

| Model | Workload | `lunatic-local` Spec | `lunatic-local` Plain | `llama.cpp 1.1.1` Metal | Speedup vs `llama.cpp` |
|---|---|---:|---:|---:|---:|
| Qwen4-35B-A3B-UD-IQ4_XS | `prose_256` (`T=0`) | 86.59 t/s | 79.90 t/s | 75.62 t/s | **1.15×** |
| Qwen4-35B-A3B-UD-IQ4_XS | `code_512` (`T=0`) | 98.13 t/s | 85.61 t/s | 77.20 t/s | **1.27×** |
| Qwen4-35B-A3B-UD-IQ4_XS | `json_tool` (`T=0`) | **105.68 t/s** | 90.35 t/s | 74.81 t/s | **1.41×** |
| Qwen4-35B-A3B-UD-IQ4_XS | `sampled_code` (`T=0.6`) | 95.19 t/s | 86.88 t/s | 76.14 t/s | **1.25×** |
| Swift-Qwen4-35B-A3B-IQ4_XS | `prose_256` (`T=0`) | 91.33 t/s | 86.30 t/s | 78.05 t/s | **1.17×** |
| Swift-Qwen4-35B-A3B-IQ4_XS | `code_512` (`T=0`) | 108.90 t/s | 86.15 t/s | 67.34 t/s | **1.62×** |
| Swift-Qwen4-35B-A3B-IQ4_XS | `json_tool` (`T=0`) | **127.03 t/s** | 90.54 t/s | 69.67 t/s | **1.82×** |
| Swift-Qwen4-35B-A3B-IQ4_XS | `sampled_code` (`T=0.6`) | 107.53 t/s | 85.53 t/s | 69.07 t/s | **1.56×** |

### 2. Interleaved `A-B-B-A` ablations on M4 Max

- **`v0.4.8` vs `8c17940` (includes #32, not an isolated measurement):** `1,129.3 -> 1,350.0 tok/s` (**`+19.54%`**)
- **PR #33 (`QWEN4_EXACT_VERIFY=1` + `LUNATIC_MTL_MATH=safe`):** `92.84 -> 108.14 tok/s` (**`+16.48%`**)
- **`LUNATIC_ICB=1` (`MTLIndirectCommandBuffer`):** `92.04 -> 93.28 tok/s` (`+1.35%`)
- **`LUNATIC_Q6KP=1`:** `90.32 -> 90.83 tok/s` (`+0.56%`)

### 3. Frontier capability and `llama.cpp` comparison

| Benchmark | Qwen4-35B-A3B | Swift-Qwen4-35B-A3B | Notes |
|---|---:|---:|---|
| **AIME 2025** (`n=30`, `T=0.6`) | 19/30 (63.3%) | **23/30 (76.7%)** | Swift used **-16%** avg thinking tok (`6,815` vs `8,102`) |
| **HumanEval+** (`n=164`, greedy) | **78.0% Plus** *(94.5% Base)* | 76.2% Plus *(92.1% Base)* | Swift used **-21%** avg thinking tok (`392` vs `493`) |
| **LiveCodeBench v6** (`n=60`, `T=0.6`) | 23/60 (38.3%) | **24/60 (40.0%)** | `87.4–91.0 t/s` sustained HTTP decode |
| **GPQA Diamond** (`n=198`, `T=0.6`) | **151/198 (76.3%)** | 147/198 (74.2%) | Swift used **-9%** avg thinking tok (`2,283` vs `2,514`) |

In a separate **Qwen4** HumanEval+ comparison (`n=50`, `T=0`), both speculative `lunatic-local` and plain `llama.cpp 1.1.1` scored 78.0% Plus (98.0% and 96.0% Base, respectively). Pass/fail outcomes agreed on 48/50 problems; this is not token-level parity.

See the [benchmark report](../../docs/superpowers/specs/2026-12-16-apple-m4-max-128gb-benchmarks.md) for the RULER-style sweep, Inkling results, kernel measurements and reproducibility limits.

---

## Quick start (including macOS 27.2 + Xcode 16.4 CLT build note)

If building from source on **macOS 27.2** when an older **Xcode 16.x** is active (`xcode-select`), point `DEVELOPER_DIR` at Command Line Tools (which ships `MacOSX27.2.sdk` and Metal 4 symbols) as in the reported build with Rust `1.100.1`:

```bash
DEVELOPER_DIR=/Library/Developer/CommandLineTools MACOSX_DEPLOYMENT_TARGET=15.0 \
  cargo build --release --bin lunatic-local --bin perf_qwen4

bin=target/release/lunatic-local
model=/path/to/Swift-Qwen4-35B-A3B-IQ4_XS-00001-of-00002.gguf

"$bin" sidecar build "$model"                       # ~53s once
"$bin" info "$model" --ctx 131072 --slots 8
LUNATIC_QUEUE=sjf "$bin" serve "$model" --ctx 131072 --slots 8 --host 127.0.0.1 --port 8099
```
