# Cohere Transcribe 2.0 (Nano 0.45B & Full 2.15B) on NVIDIA RTX 3090 (`sm_86`, `TP=1`, Zero `cuBLAS`)

Native portable CUDA (`sm_86` + `sm_120a`) single-GPU (`TP=1`) inference for **`CohereLabs/cohere-transcribe-2.0-nano`** (0.45B: 24L Conformer encoder `d=768`, 4L GQA decoder `d=1024`) and **`CohereLabs/cohere-transcribe-2.0`** (2.15B: 48L Conformer encoder `d=1280`, 8L GQA decoder `d=1024`) on **NVIDIA GeForce RTX 3090 (24 GB, `936 GB/s`)**.

Loads official HuggingFace `model.safetensors` checkpoints directly with zero `cuBLAS`, zero conversion step, and on-the-fly quantization (`bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`, plus arbitrary `<enc>:<dec>` mixes).

---

## Architecture & Native `sm_86` Optimizations (`crates/cuda/cu/asr_ops.cu`, `crates/cuda/src/cohere_asr.rs`)

- **Shared pure-Rust audio & Mel frontend (`crates/model/src/cohere_audio.rs`):** WAV loader (PCM16/24/32, IEEE F32, stereo-to-mono, 16 kHz resampler), energy-based quiet-boundary chunking for audio >30 s, sparse Slaney Mel filterbank + multithreaded 512-pt radix-2 FFT.
- **Zero-`cuBLAS` double-buffered Tensor-Core encoder (`STACK:0 LOCAL:0`):**
  - `asr_gemm_hmma_{f16,bf16,q8_0,q5_0,q4_1,q4_0}_bn{32,64}`: 2-stage `cp.async.cg` + SIMD `__half2` dequant `HMMA.16816.F32.F16` (`100 KiB` SMEM carveout, swapped `A=X, B=W` for coalesced `half2` stores, adaptive `BN=32/64` tiling to saturate all 82 SMs).
  - **Register-only-softmax Tensor-Core FlashAttention-2** (`asr_cohere_enc_attn_d96` & `asr_cohere_enc_attn_d160`, `BQ=32, BK=32, block=64`, zero SMEM for `S`/`P`/epilogue, 2 barriers/tile -> **`10–12 µs/layer`**!).
  - Folded BatchNorm1d depthwise Conv1D (`asr_cohere_conv_glu_dw_silu`), fused residual-add + bias + RMSNorm (`asr_cohere_rms_norm_f16`), precomputed encoder & decoder RoPE tables, and cached per-shape encoder **CUDA Graphs** (`GraphExec`).
- **CUDA-Graphed `__dp4a` decoder:**
  - Single-submission 5-token prompt prefill graph + batched `K=4` autoregressive decode graph (`asr_cohere_dec_embed` -> 4L/8L -> `lm_head` -> `float4` `asr_cohere_dec_argmax`).
  - Vectorized `half4` 16-warp/head `asr_cohere_dec_cross_attn` (`block=512`, `grid=8`) and 4-CTA 4-warp/head `asr_cohere_dec_self_attn` (`grid=4`, `block=256`), both with **fused inline `Q8_0` output quantization** (`-8` kernel launches/tok on Nano, `-16` on Full).
  - Pure hardware `__dp4a` 2-row/warp `L2::256B` streaming GEMVs (`REG:33–39 STACK:0 SHARED:0`) across `Q8_0`, `Q5_0` (no-carry `0x00204081u` bit-scatter), `Q4_1`, and `Q4_0`, plus `F16` and `BF16`.

---

## Verified Speed & VRAM on `1×` NVIDIA RTX 3090 (`sm_86`, `TP=1`)

Measured live on AMD EPYC 7262 + NVIDIA GeForce RTX 3090 (`sm_86`, 24 GB) warm medians (`--warmup 1 --runs 5`) on the exact same official FLEURS English clips (`en_us-1671__row_000110.wav` = `10.02 s`, `en_us-1852__row_000300.wav` = `25.68 s`) as the Apple Silicon recipe.

### Cohere Transcribe 2.0 Nano (0.45B)

| `--quant` | VRAM | 10.02 s EN (`enc` / `dec` / `total`) | 10.02 s RTFx | 25.68 s EN (`enc` / `dec` / `total`) | 25.68 s RTFx | Decode Speed |
|---|---:|---|---:|---|---:|---:|
| **`q4_0`** | **412.7 MiB** | 6.80 / 8.24 / **17.52 ms** | **571.9×** | 13.89 / 19.81 / **39.94 ms** | **642.9×** | **4,248 tok/s** *(3,281 @ 25s)* |
| **`q4_1`** *(recommended compact)* | **438.3 MiB** | 6.67 / 8.45 / **17.70 ms** | **566.0×** | 13.68 / 20.23 / **40.92 ms** | **627.6×** | **4,140 tok/s** *(3,214 @ 25s)* |
| **`hybrid_q4`** (`f16:q4_0`) | 897.9 MiB | 6.46 / 8.16 / **17.39 ms** | **576.3×** | 15.54 / 19.47 / **41.39 ms** | **620.5×** | **4,291 tok/s** *(3,338 @ 25s)* |
| `q8_q4_1` (`q8_0:q4_1`) | 586.0 MiB | 7.02 / 8.49 / **18.08 ms** | **554.1×** | 14.30 / 20.24 / **40.86 ms** | **628.4×** | 4,123 tok/s |
| `q5_0` | 463.9 MiB | 6.93 / 8.55 / **18.12 ms** | **553.0×** | 14.31 / 20.37 / **40.94 ms** | **627.2×** | 4,094 tok/s |
| **`q8_0`** *(100% PyTorch parity)* | 617.5 MiB | 7.03 / 9.97 / **19.68 ms** | **509.2×** | 13.70 / 21.66 / **42.86 ms** | **599.1×** | **3,512 tok/s** |
| `f16` | 969.4 MiB | 6.49 / 12.36 / **22.07 ms** | **454.0×** | 15.56 / 26.42 / **48.54 ms** | **529.0×** | 2,831 tok/s |
| `bf16` | 1,001.4 MiB | 6.81 / 12.39 / **21.88 ms** | **458.0×** | 14.28 / 26.43 / **47.07 ms** | **545.6×** | 2,824 tok/s |

### Cohere Transcribe 2.0 Full (2.15B)

| `--quant` | VRAM | 10.02 s EN (`enc` / `dec` / `total`) | 10.02 s RTFx | 25.68 s EN (`enc` / `dec` / `total`) | 25.68 s RTFx | Decode Speed |
|---|---:|---|---:|---|---:|---:|
| **`q4_1`** *(recommended compact)* | **1,475.7 MiB** | 20.57 / 17.06 / **40.44 ms** | **247.8×** | 39.82 / 34.84 / **81.30 ms** | **315.9×** | **2,052 tok/s** *(1,780 @ 25s)* |
| **`q4_0`** | **1,350.5 MiB** | 21.08 / 17.11 / **41.22 ms** | **243.1×** | 40.41 / 34.27 / **81.41 ms** | **315.5×** | **2,046 tok/s** *(1,838 @ 25s)* |
| `q8_q4_1` (`q8_0:q4_1`) | 2,296.0 MiB | 22.20 / 17.73 / **43.00 ms** | **233.0×** | 42.35 / 35.11 / **84.14 ms** | **305.2×** | 1,975 tok/s |
| `q5_0` | 1,600.9 MiB | 22.21 / 18.14 / **43.49 ms** | **230.4×** | 42.92 / 35.68 / **85.42 ms** | **300.6×** | 1,929 tok/s |
| **`q8_0`** *(near-lossless)* | 2,352.0 MiB | 21.83 / 20.05 / **45.06 ms** | **222.4×** | 42.01 / 39.01 / **87.73 ms** | **292.7×** | **1,746 tok/s** |
| `hybrid_q4` (`f16:q4_0`) | 4,045.8 MiB | 22.77 / 17.46 / **43.11 ms** | **232.4×** | 47.39 / 36.92 / **91.25 ms** | **281.4×** | 2,005 tok/s |
| `bf16` | 4,229.8 MiB | 21.92 / 23.68 / **48.38 ms** | **207.1×** | 44.14 / 45.41 / **95.83 ms** | **268.0×** | 1,478 tok/s |
| `f16` | 4,197.8 MiB | 22.53 / 23.68 / **49.46 ms** | **202.6×** | 47.09 / 45.44 / **99.99 ms** | **256.8×** | 1,478 tok/s |

---

## Verified Multilingual Accuracy & Parity (ALL 28 Official FLEURS Clips, 14 Languages, `488.4 s`)

Evaluated across **all 28 official clips** (`488.4 s` total across `ar`, `zh`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`) from `CohereLabs/cohere-transcribe-2.0*/tests/samples.json` against each model's official PyTorch FP32 verbatim transcript and FLEURS human ground truth:

| Model | `--quant` | VRAM | Exact vs PyTorch FP32 | Word/Char Diff vs PyTorch FP32 | Norm WER/CER vs GT (All 28) | Pooled 28-Clip Wall & RTFx |
|---|---|---:|---:|---:|---:|---:|
| **Nano (0.45B)** | **`f16`** | 969 MiB | **28 / 28** | **0.00%** (0/1012) | 11.08% | `1.22 s` (**400.5×**) |
| **Nano (0.45B)** | **`q8_0`** | 618 MiB | **28 / 28** | **0.00%** (0/1012) | 11.08% | `1.09 s` (**449.0×**) |
| **Nano (0.45B)** | **`q4_1`** | **438 MiB** | **21 / 28** | **1.28%** (13/1012) | **10.78%** | **`1.00 s` (`487.4×`)** |
| **Nano (0.45B)** | `q4_0` | **413 MiB** | 19 / 28 | 1.09% (11/1012) | 11.68% | **`0.99 s` (`492.7×`)** |
| **Full (2.15B)** | **`f16`** | 4,198 MiB | **27 / 28** | **0.10%** (1/998) | **10.17%** | `2.54 s` (**192.1×**) |
| **Full (2.15B)** | **`q8_0`** | 2,352 MiB | **27 / 28** | **0.10%** (1/998) | **10.17%** | `2.24 s` (**217.6×**) |
| **Full (2.15B)** | **`q4_1`** | **1,476 MiB** | **21 / 28** | **0.50%** (5/998) | 10.27% | **`2.07 s` (`235.7×`)** |
| **Full (2.15B)** | `hybrid_q4` | 4,046 MiB | **23 / 28** | **0.30%** (3/998) | 10.37% | `2.20 s` (**222.1×**) |
| **Full (2.15B)** | `q4_0` | **1,351 MiB** | 19 / 28 | 0.70% (7/998) | 10.57% | `2.08 s` (**235.0×**) |

*(On the 10-clip / 9-language subset [`en`×2, `de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `ja`]: Nano `bf16`/`f16`/`q8_0` hit **10/10 exact**, `0.00%` diff; Nano `hybrid_q4`/`q5_0` hit **9/10 exact**, `0.00%` word diff; Full `bf16`/`f16`/`q8_0` hit **9/10 exact**, `0.40%` diff and **4.82% WER/CER**.)*

---

## Quick Start & Reproduction

```bash
# Build native CUDA binaries (dual-arch sm_120a + sm_86)
cargo build --release --no-default-features --features cuda \
  --bin lunatic-local --bin perf_cohere_asr

# Download official HuggingFace checkpoint
hf download CohereLabs/cohere-transcribe-2.0-nano --local-dir ./models/cohere-transcribe-2.0-nano
# or Full 2.15B:
hf download CohereLabs/cohere-transcribe-2.0 --local-dir ./models/cohere-transcribe-2.0

# Transcribe a WAV file (pass --device N on multi-GPU hosts)
./target/release/lunatic-local transcribe \
  ./models/cohere-transcribe-2.0-nano path/to/audio.wav --lang en --quant q4_1 --device 0

# Warm throughput benchmark
./target/release/perf_cohere_asr \
  --model ./models/cohere-transcribe-2.0 --wav path/to/audio.wav --lang en --quant q4_1 --warmup 1 --runs 5 --device 0
```


## Verified on RTX 4090 (`sm_89`)

The same dual-arch (`sm_120a + sm_86`) build runs on RTX 4090 through the `sm_86` cubin fallback (`--warmup 1 --runs 5`, official FLEURS `10.02 s` / `25.68 s` EN clips; a native `CUDA_ARCHS=sm_89` build measures the same within noise): Nano `q4_1` **12.06 / 22.69 ms** (`830.9× / 1131.6×`), Nano `q8_0` **13.33 / 25.22 ms** (`751.7× / 1018.4×`), Full `q4_1` **26.37 / 47.59 ms** (`380.0× / 539.6×`), Full `q8_0` **29.97 / 51.78 ms** (`334.3× / 496.0×`). The 28-clip FLEURS transcript check against the repo PyTorch references is unchanged from the 3090 run (Full `q8_0` 27/28 exact, Nano `q8_0` 27/28, both `q4_1` 21/28), and `asr_cuda_parity` passes 8/8 on `sm_89`. Full table: [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#7b-native-asr-diarisation-translation--tts-on-1-rtx-4090-sm_89-ada).
