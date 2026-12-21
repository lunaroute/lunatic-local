# Cohere Transcribe 2.0 (Nano 0.45B & Full 2.15B) on Apple Silicon (Metal 4)

Native Apple Silicon Metal 3 / Metal 4 inference for **`CohereLabs/cohere-transcribe-2.0-nano`** (0.45B: 24L Conformer encoder `d=768`, 4L GQA decoder `d=1024`) and **`CohereLabs/cohere-transcribe-2.0`** (2.15B: 48L Conformer encoder `d=1280`, 8L GQA decoder `d=1024`).

Loads official HuggingFace `model.safetensors` checkpoints directly with zero external runtime dependencies, zero conversion step, and on-the-fly quantization (`bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`, plus arbitrary `<enc>:<dec>` mixes).

---

## Architecture & Metal 4 Optimizations

- **Pure-Rust audio & Mel frontend (`crates/model/src/cohere_audio.rs`):** WAV loader (PCM16/24/32, IEEE F32, stereo-to-mono, 16 kHz resampler), energy-based quiet-boundary chunking for audio >30 s, sparse nonzero-range Slaney Mel filterbank + multithreaded 512-pt radix-2 FFT (`1.2 ms` for 10 s, `2.9 ms` for 25.7 s).
- **Fused Conformer encoder (`crates/vk/metal_shaders/cohere_asr_ops.metal`, `crates/model/src/cohere_asr_gpu.rs`):**
  - Subsampler 1×1 pointwise convs dispatched via `qwen4_mm.metal` (`simdgroup_matrix` on M1–M4, Metal 4 NAX `matmul2d` on M5+ with `LUNATIC_ENABLE_NAX=1`).
  - BatchNorm1d folded into depthwise Conv1D weights at load time; GLU + `k=9` depthwise conv + SiLU fused in threadgroup memory.
  - Every `RES_ADD_BIAS` fused into the following `RMSNorm` (eliminating 96 GPU barriers in Nano and 192 in Full).
  - Precomputed encoder & decoder RoPE `(cos, sin)` tables; adaptive `BN=32/64` encoder GEMM tiling; F16 subsampler + lifetime scratch aliasing (~100 MiB saved).
  - Bidirectional `simdgroup_matrix` FlashAttention-2 (`BQ=32, BK=32, WG=128`) specialized for `Dh=96` (Nano) and `Dh=160` (Full) with vectorized `half4` loads and in-register online softmax rescaling.
  - Cross-attention K/V precomputed once per clip at the end of the encoder graph.
- **Zero-SLM batched decoder:**
  - Single-submission 5-token prompt prefill + batched `K=4` autoregressive decode per Metal command buffer.
  - Zero-SLM, zero-barrier `WG=128` `Q4_0` and `Q4_1` GEMV kernels (8 rows/WG, vectorized `uchar4 -> half4` unpacking) plus `Q5_0` (`float4` dot accumulation), `Q8_0` (`gemv_q8.metal`), `F16`, and `BF16`.

---

## Measured Speed & GPU Memory on Base Apple M4 (10-Core GPU, 16 GB UMA)

Measured warm medians (`--warmup 1 --runs 5` for Nano, `--runs 3` for Full) with `LUNATIC_MTL_DIRECT_WAIT=1 LUNATIC_ICB=1` on a base 10-core Apple M4 (`96.4 GB/s` DRAM roof, `3.584 TFLOP/s` matrix roof).

### Cohere Transcribe 2.0 Nano (0.45B)

| `--quant` | GPU Memory | 10.02 s EN (`enc` / `dec` / `total`) | 10.02 s RTFx | 25.68 s EN (`enc` / `dec` / `total`) | 25.68 s RTFx |
|---|---:|---|---:|---|---:|
| **`hybrid_q4`** (`f16:q4_0`) | 897.9 MiB | 43.2 / 27.2 / **71.73 ms** | **139.7×** | 98.4 / 55.1 / **156.42 ms** | **164.2×** |
| **`q4_0`** | **412.7 MiB** | 43.2 / 27.3 / **71.58 ms** | **140.0×** | 104.4 / 54.7 / **162.04 ms** | **158.5×** |
| **`q4_1`** *(recommended compact)* | **438.3 MiB** | 42.6 / 29.4 / **73.29 ms** | **136.7×** | 103.9 / 58.0 / **164.91 ms** | **155.7×** |
| `q8_q4_1` (`q8_0:q4_1`) | 586.0 MiB | 43.8 / 29.7 / **74.74 ms** | **134.1×** | — | — |
| `q5_0` | 463.9 MiB | 45.5 / 32.3 / **78.97 ms** | **126.9×** | — | — |
| `q8_0` | 617.5 MiB | 43.7 / 41.8 / **86.68 ms** | **115.6×** | — | — |
| `f16` | 969.4 MiB | 44.1 / 67.9 / 113.23 ms | 88.5× | — | — |
| `bf16` | 1,001.4 MiB | 44.6 / 68.5 / 114.41 ms | 87.6× | — | — |

### Cohere Transcribe 2.0 Full (2.15B)

| `--quant` | GPU Memory | 10.02 s EN (`enc` / `dec` / `total`) | 10.02 s RTFx | 25.68 s EN (`enc` / `dec` / `total`) | 25.68 s RTFx |
|---|---:|---|---:|---|---:|
| **`hybrid_q4`** (`f16:q4_0`) | 4,045.8 MiB | 183.5 / 47.7 / **232.37 ms** | **43.1×** | 484.8 / 97.1 / **584.81 ms** | **43.9×** |
| **`q4_0`** | **1,350.5 MiB** | 186.5 / 47.8 / **235.55 ms** | **42.5×** | 519.0 / 91.9 / **613.72 ms** | **41.8×** |
| **`q4_1`** *(recommended compact)* | **1,475.7 MiB** | 185.8 / 50.4 / **237.40 ms** | **42.2×** | 511.8 / 96.0 / **610.74 ms** | **42.0×** |
| `q8_q4_1` (`q8_0:q4_1`) | 2,296.0 MiB | 184.4 / 50.2 / **235.76 ms** | **42.5×** | — | — |
| `q5_0` | 1,600.9 MiB | 194.0 / 60.2 / **255.45 ms** | **39.2×** | — | — |
| `q8_0` | 2,352.0 MiB | 184.4 / 73.2 / **258.78 ms** | **38.7×** | — | — |
| `f16` | 4,197.8 MiB | 184.0 / 121.8 / 306.93 ms | 32.6× | — | — |
| `bf16` | 4,229.8 MiB | 187.3 / 122.8 / 311.31 ms | 32.2× | — | — |

---

## Multilingual Accuracy & Parity (10 Official FLEURS Clips, 9 Languages)

Evaluated across 10 clips (`144.0 s` total) from Cohere's official `tests/samples.json` spanning `en` (×2), `de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, and `ja` (302 reference words/characters). Scored against each model's own official PyTorch FP32 verbatim transcript and against FLEURS human ground truth (normalized WER for spaced languages, CER for Japanese):

| Model | `--quant` | GPU Memory | Exact vs PyTorch FP32 | Diff vs PyTorch FP32 | Norm WER/CER vs Human GT |
|---|---|---:|---:|---:|---:|
| **Nano (0.45B)** | `f16` | 969 MiB | **10 / 10** | **0.00%** | 6.95% (21/302) |
| **Nano (0.45B)** | `q8_0` | 618 MiB | **10 / 10** | **0.00%** | 6.95% (21/302) |
| **Nano (0.45B)** | **`q4_1`** | **438 MiB** | **8 / 10** | **1.32%** | **5.96%** (18/302) |
| **Nano (0.45B)** | `hybrid_q4` | 898 MiB | **8 / 10** | **0.99%** | 7.28% (22/302) |
| **Nano (0.45B)** | `q4_0` | 413 MiB | 7 / 10 | 2.32% | 7.95% (24/302) |
| **Full (2.15B)** | **`q8_0`** | 2.30 GiB | **9 / 10** | **0.66%** | **4.30%** (13/302) |
| **Full (2.15B)** | **`q4_1`** | **1.44 GiB** | **8 / 10** | **0.99%** | **4.30%** (13/302) |
| **Full (2.15B)** | `hybrid_q4` | 3.95 GiB | **8 / 10** | **1.32%** | 4.97% (15/302) |
| **Full (2.15B)** | `q4_0` | 1.32 GiB | 5 / 10 | 2.97% | 5.30% (16/302) |

---

## Published Apple Silicon Context (Different Chips & Clip Sets)

| Runtime / Model | Hardware | Memory | Speed (RTFx) | Scope |
|---|---|---:|---:|---|
| **`lunatic-local` Nano (`q4_1` / `hybrid_q4`)** | **Base M4 (10-core, 96 GB/s)** | **438 / 898 MiB** | **155.7× – 164.2×** | Warm median, 25.7 s EN clip |
| `FluidVoice-Labs` CoreML (Nano 8-bit) | M5 Max (ANE) | ~450 MB | 104× | Published model card |
| `simicvm` CoreML (Nano) | M4 Max (40-core, 423 GB/s) | — | 184.8× | Published pooled 71K clips |
| `CrispASR` ggml Metal (Nano Q8/Q4_K) | M1 (8-core, 68 GB/s) | 463 MB | ~57× | Published 24 s clip (~420 ms) |
| `cohere-metal` (Nano) | M5 Pro (~20-core + NAX) | ~200 MB opt. | 397× | Published LibriSpeech test-clean |
| **`lunatic-local` Full 2.15B (`q4_1` / `hybrid_q4`)** | **Base M4 (10-core, 96 GB/s)** | **1.44 / 3.95 GiB** | **42.0× – 43.9×** | Warm median, 25.7 s EN clip |
| `RheinIndustries` MLX-Q8 (Full 2.15B) | M4 Max (40-core, 423 GB/s) | 3.23 GB peak | 43.2× – 45.3× | Published 8,652 clips |

---

## Quick Start & Reproduction

```bash
# Build release binaries on Apple Silicon
cargo build --release --bin lunatic-local --bin perf_cohere_asr

# Transcribe a WAV file (default --quant q4_1; also bf16, f16, q8_0, q5_0, q4_0, hybrid_q4, or <enc>:<dec>)
LUNATIC_MTL_DIRECT_WAIT=1 LUNATIC_ICB=1 target/release/lunatic-local transcribe \
  models/cohere-transcribe-2.0-nano path/to/audio.wav --lang en --quant q4_1

# Benchmark warm throughput
LUNATIC_MTL_DIRECT_WAIT=1 LUNATIC_ICB=1 target/release/perf_cohere_asr \
  --model models/cohere-transcribe-2.0 --wav path/to/audio.wav --lang en --quant q4_1 --warmup 1 --runs 5
```
