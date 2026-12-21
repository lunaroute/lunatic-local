# OpenAI Whisper (Large v3 & Large v3 Turbo) on Apple Silicon (Metal 4)

Native Apple Silicon Metal 3 / Metal 4 speech-to-text inference for **`openai/whisper-large-v3-turbo`** (32L encoder + 4L decoder, `d=1280`) and **`openai/whisper-large-v3`** (32L encoder + 32L decoder, `d=1280`).

Loads official HuggingFace `model.safetensors` directly with on-the-fly quantization (`bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`, or arbitrary `<enc>:<dec>` mixes), automatic `.asrc` packed weight caching (`~134 ms` warm load), and zero external runtime dependencies.

---

## Architecture & Metal 4 Optimizations

- **Exact `N_FFT = 400` Whisper Mel frontend (`crates/model/src/whisper.rs`):** Multithreaded Cooley-Tukey `400 = 16 × 25` FFT, periodic Hann window, Slaney 128/80-bin mel filterbank, `log10` dynamic-range clamping (`2.8 ms` for 30 s audio).
- **Fused `simdgroup_matrix` encoder (`crates/vk/metal_shaders/whisper_ops.metal`, `crates/model/src/whisper_gpu.rs`):**
  - `conv1` (`128 -> 1280`, `k=3`) and `conv2` (`1280 -> 1280`, `k=3, s=2`) lowered via `WHISP_OP_IM2COL_F16` + `qwen4_mm.metal` (`simdgroup_matrix` on M1–M4 sustaining `3.22 TFLOP/s` = `90%` of M4's `3.584 TFLOP/s` clock roof, and Metal 4 NAX `matmul2d` on M5+).
  - Every `out_proj` and `fc2` residual + bias fused into vectorized `float4`/`half4` `LayerNorm` (64 GPU barriers eliminated across 32 layers); vectorized `half4` `QKV_BIAS_SPLIT` and `BIAS_GELU`.
  - Specialized `head_dim = 64` bidirectional `simdgroup_matrix` FlashAttention-2 (`BQ=64, BK=32, WG=256`, 16.0 KiB exact SLM, register-resident `Q`, hoisted `P`, dual `sh_k`+`sh_v` with 2 barriers/tile, native 1-cycle `exp2`).
  - Fast-math-safe `gelu_f` (`tanh` argument clamped to `[-10, 10]` to avoid `inf/inf = NaN` on Whisper Large v3's late-layer activations).
  - Cross-attention K/V precomputed once per chunk at the end of the encoder graph.
- **Batched zero-SLM decoder:**
  - Single-submission 3-token prompt prefill + batched `K=4` autoregressive decode per Metal submission.
  - Zero-SLM `WG=128` `Q4_0` / `Q4_1` / `Q5_0` GEMVs with fused bias add, plus `Q8_0`, `F16`, and `BF16`.

---

## Measured Benchmarks on Base Apple M4 (10-Core GPU, 16 GB UMA)

Measured warm medians (`--warmup 1 --runs 3`) with `LUNATIC_MTL_DIRECT_WAIT=1 LUNATIC_ICB=1` on `openai/whisper-large-v3-turbo` (always encodes the full 30 s / 1,500-frame Whisper window for exact OpenAI/HF parity):

| `--quant` | GPU Memory | 25.68 s EN (`enc` / `dec` / `total`) | 25.68 s RTFx | 30 s Window RTFx | Decoder | 10-Clip / 9-Lang FLEURS Norm WER/CER |
|---|---:|---|---:|---:|---:|---:|
| **`hybrid_q4`** (`f16:q4_0`) | 1,544.8 MiB | 767.7 / 80.3 / **850.74 ms** | **30.2×** | **35.3×** | **610 tok/s** | 7.62% (23/302) |
| **`q4_1`** *(compact)* | **729.2 MiB** | 789.6 / 77.8 / **870.09 ms** | **29.5×** | **34.5×** | **605 tok/s** | 8.94% (27/302) |
| **`q4_0`** *(smallest)* | **682.3 MiB** | 792.3 / 79.4 / **874.42 ms** | **29.4×** | **34.3×** | **630 tok/s** | 9.27% (28/302) |
| **`q8_0`** *(recommended quality)* | 1,057.7 MiB | 777.7 / 112.7 / **893.15 ms** | **28.8×** | **33.6×** | 417 tok/s | **6.62%** (20/302) |
| `f16` *(reference)* | 1,635.0 MiB | 768.6 / 177.4 / 948.84 ms | 27.1× | 31.6× | 265 tok/s | 6.95% (21/302) |

### Opt-in Dynamic Window (`WHISPER_DYNAMIC=1`, Recommended with `hybrid_q4` / `f16`)

For short clips (<25 s), `WHISPER_DYNAMIC=1` trims trailing silence to `audio + 1 s` (rounded up to 64 encoder frames) instead of encoding all 1,500 frames:
- **`hybrid_q4` + `WHISPER_DYNAMIC=1`:** **291.4 ms (34.4× RT)** on 10.02 s EN (`576` frames, **3.0× faster** than 30 s padded) and **764.2 ms (33.6× RT)** on 25.68 s EN (`1,344` frames), with **identical 7.62% (23/302)** 10-clip / 9-language FLEURS WER/CER.
- *Note:* Quantized encoders (`q8_0`/`q4_1`) can hallucinate on trimmed windows; keep the default fixed 30 s window for quantized encoders.

### Apple M5+ Neural Accelerators (`LUNATIC_ENABLE_NAX=1`)

`qwen4_mm.metal` now enables the Metal 4 `mpp::tensor_ops::matmul2d` cooperative-tensor NAX path for **both `OUT_MODE=0` (F32) and `OUT_MODE=1` (F16)** outputs (`SPEC_2 == 0u || SPEC_2 == 1u`), unlocking M5 GPU Neural Accelerators for all F16-output ASR encoders (Whisper v3 / Turbo, Cohere Transcribe 2.0, Nemotron 3.5 ASR) when `LUNATIC_ENABLE_NAX=1` is set on Apple10+ hardware. *(Not yet benchmarked on physical M5 silicon.)*

---

## Quick Start

```bash
cargo build --release --bin lunatic-local --bin perf_whisper

# Auto-detected via config.json (`model_type: "whisper"`)
LUNATIC_MTL_DIRECT_WAIT=1 LUNATIC_ICB=1 target/release/lunatic-local transcribe \
  models/whisper-large-v3-turbo path/to/audio.wav --lang en --quant q8_0

# Warm benchmark. Both accept <enc>:<dec> quant pairs; --task translate requires Large v3, not Turbo.
LUNATIC_MTL_DIRECT_WAIT=1 LUNATIC_ICB=1 target/release/perf_whisper \
  --model models/whisper-large-v3-turbo --wav path/to/audio.wav --lang en --quant q8_0 --runs 3
```
