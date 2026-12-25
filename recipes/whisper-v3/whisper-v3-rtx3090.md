# OpenAI Whisper (Large v3 & Large v3 Turbo) on NVIDIA RTX 3090 (`sm_86`, Zero `cuBLAS`)

Native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`) single-GPU (`TP=1`) speech-to-text inference for **`openai/whisper-large-v3-turbo`** (`32L` encoder + `4L` decoder, `d=1280`, `809M` params) and **`openai/whisper-large-v3`** (`32L` encoder + `32L` decoder, `d=1280`, `1.55B` params).

Loads official HuggingFace `model.safetensors` directly with on-the-fly quantization (`bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`, `hybrid`, `hybrid_q4`, or any `<enc>:<dec>` pair), automatic `.asrc` packed weight disk caching (`0.70–1.79 s` warm load), OpenAI `/v1/audio/transcriptions` HTTP serving, and zero external `cuBLAS` / `cuDNN` dependencies.

---

## Architecture & `sm_86` Native CUDA Optimizations

- **Double-buffered `cp.async.cg` `HMMA.16816.F32.F16` Encoder GEMMs (`crates/cuda/cu/asr_ops.cu`):**
  - Supports all 6 ASR weight formats (`F16`, `BF16`, `Q8_0`, `Q5_0`, `Q4_1`, `Q4_0`) with 128B-coalesced `cp.async.cg` activation and FP16/BF16 weight staging (`STACK:0 LOCAL:0`).
  - `conv1` (`128 -> 1280, k=3`) and `conv2` (`1280 -> 1280, k=3, s=2`) lowered via `asr_whisp_im2col_f16` + FP16 Tensor-Core GEMM; `out_proj` and `fc2` residuals + biases fused directly into `asr_whisp_enc_layernorm_f16`.
- **Register-Only-Softmax `Dh=64` Tensor-Core FlashAttention-2 (`asr_whisp_enc_attn_d64`):**
  - `BQ=64, BK=32, 128` threads (`4` warps), `18 KiB` SMEM (`REG:100 STACK:0 LOCAL:0`), double-buffered `cp.async.cg` K/V tiles, `ldmatrix.x4` + `HMMA.16816.F32.F16`, running **`147 µs/layer`** across all 20 heads × 1,500 frames (`~78 TFLOPS` effective throughput, `4.7 ms` across all 32 layers).
- **Split-K FlashDecoding Cross-Attention (`asr_whisp_dec_cross_attn_d64_split` + `reduce`):**
  - Launches `20 heads × 8 splits = 160` CTAs across all 82 SMs (`2 CTAs/SM`) with `uint2` (`half4`) 128B-coalesced 16-lane half-warp loads (2 tokens/warp) and exact half-warp shuffle masks (`0x0000FFFF` / `0xFFFF0000`), followed by an L2-resident 64-thread combine + fused inline `Q8_0` quantization kernel.
  - Cuts cross-attention from `88.0 µs/layer` (20-CTA naive) down to **`16.9 µs/layer` (`5.2×` faster!)**, accelerating Whisper Large v3 32L decode by **`2.15×`** (`174 -> 374–431 tok/s`) and Turbo 4L decode by **`2.0×`** (`1,217 -> 2,551–2,911 tok/s`).
- **Full Encoder & Decoder CUDA Graphs (`GraphExec`):**
  - Per-`t_enc` encoder graph (including cross-K/V precomputation), 3-token prompt prefill graph, and batched `K=4` autoregressive decode graph with bias-fused `L2::256B` `__dp4a` decoder GEMVs and register-cached `D=1280` `asr_whisp_dec_layernorm_q8` (`STACK:0 LOCAL:0`, `0` `compute-sanitizer --tool racecheck` hazards).

---

## Measured Benchmarks on `1×` NVIDIA RTX 3090 (`sm_86`, 24 GB GDDR6X, `TP=1`)

Measured warm medians (`--warmup 1 --runs 5`, fixed 30 s / 1,500-frame Whisper window matching OpenAI/HF reference) on GPU 2 (`NVIDIA GeForce RTX 3090`, CUDA `13.5`) using official FLEURS test clips (`10.02 s` `en_us-1671__row_000110.wav`, `25.68 s` `en_us-1852__row_000300.wav`, and all 28 clips / 14 languages / `488.4 s` total audio):

### 1. OpenAI Whisper Large v3 Turbo (`32L` enc + `4L` dec, `809M` params)

| `--quant` | VRAM | Warm Load (`.asrc`) | `10.02 s` EN (`enc` / `dec` / **total**, RTFx) | `25.68 s` EN (`enc` / `dec` / **total**, RTFx) | Decoder | All 28 FLEURS (`488.4 s`, 14 Langs) | Exact vs `f16` |
|---|---:|---:|---|---|---:|---|---:|
| **`q4_0`** | **682.4 MiB** | `698 ms` | `41.7` / `9.4` / **`58.59 ms`** (**171.0×**) | `42.0` / `17.2` / **`66.34 ms`** (**387.1×**) | **2,911 tok/s** | **`2.01 s`** (**243.0×** pooled) | 4/28 |
| **`q4_1`** | **729.3 MiB** | `721 ms` | `41.7` / `9.8` / **`60.03 ms`** (**166.9×**) | `42.2` / `16.5` / **`66.20 ms`** (**387.9×**) | **2,850 tok/s** | **`2.04 s`** (**239.1×** pooled) | 14/28 |
| **`q8_0`** *(recommended)* | **1,057.8 MiB** | `855 ms` | `44.6` / `11.7` / **`63.40 ms`** (**158.0×**) | `44.2` / `19.6` / **`71.09 ms`** (**361.3×**) | **2,394 tok/s** | **`2.24 s`** (**218.5×** pooled) | **26/28** |
| **`hybrid`** (`f16:q8_0`) | 1,620.3 MiB | `1,055 ms` | `48.5` / `11.7` / **`67.27 ms`** (**149.0×**) | `48.3` / `19.7` / **`75.10 ms`** (**341.9×**) | **2,389 tok/s** | **`2.34 s`** (**208.5×** pooled) | **27/28** |
| `hybrid_q4` (`f16:q4_0`) | 1,544.9 MiB | `1,084 ms` | `48.7` / `9.5` / **`65.89 ms`** (**152.1×**) | `47.9` / `17.2` / **`72.47 ms`** (**354.3×**) | **2,847 tok/s** | — | — |
| `f16` *(reference)* | 1,635.0 MiB | `1,105 ms` | `50.4` / `15.9` / **`73.41 ms`** (**136.5×**) | `48.5` / `26.5` / **`82.16 ms`** (**312.6×**) | 1,772 tok/s | **`2.66 s`** (**183.7×** pooled) | 28/28 |

*Opt-in dynamic window (`WHISPER_DYNAMIC=1`, `q4_1`):* **`34.38 ms` (`291.5×` RTFx)** on `10.02 s` EN (`576` frames) and **`74.73 ms` (`343.6×` RTFx)** on `25.68 s` EN (`1,344` frames).

### 2. OpenAI Whisper Large v3 (`32L` enc + `32L` dec, `1.55B` params)

| `--quant` | VRAM | Warm Load (`.asrc`) | `10.02 s` EN (`enc` / `dec` / **total**, RTFx) | `25.68 s` EN (`enc` / `dec` / **total**, RTFx) | Decoder | All 28 FLEURS (`488.4 s`, 14 Langs) | Exact vs `f16` |
|---|---:|---:|---|---|---:|---|---:|
| **`q4_0`** | **1,470.7 MiB** | `987 ms` | `47.1` / `62.0` / **`116.85 ms`** (**85.8×**) | `47.2` / `111.4` / **`166.03 ms`** (**154.7×**) | **431.0 tok/s** | **`5.81 s`** (**84.1×** pooled) | 15/28 |
| **`q4_1`** | **1,555.9 MiB** | `1,038 ms` | `47.5` / `64.1` / **`119.00 ms`** (**84.2×**) | `47.5` / `106.5` / **`161.09 ms`** (**159.4×**) | **422.5 tok/s** | **`5.97 s`** (**81.8×** pooled) | 16/28 |
| **`hybrid_q4`** (`f16:q4_0`) | 2,333.2 MiB | `1,354 ms` | `53.7` / `62.2` / **`123.24 ms`** (**81.3×**) | `53.8` / `111.6` / **`176.26 ms`** (**145.7×**) | **430.2 tok/s** | — | — |
| **`q8_0`** *(recommended)* | **2,152.3 MiB** | `1,293 ms` | `50.3` / `73.7` / **`131.31 ms`** (**76.3×**) | `50.0` / `132.3` / **`193.63 ms`** (**132.6×**) | **362.8 tok/s** | **`6.69 s`** (**73.0×** pooled) | **27/28** |
| **`hybrid`** (`f16:q8_0`) | 2,714.8 MiB | `1,534 ms` | `54.4` / `73.7` / **`135.45 ms`** (**74.0×**) | `54.2` / `132.2` / **`193.82 ms`** (**132.5×**) | **363.0 tok/s** | **`6.77 s`** (**72.1×** pooled) | **26/28** |
| `f16` *(reference)* | 3,303.8 MiB | `1,788 ms` | `54.6` / `93.3` / **`155.09 ms`** (**64.6×**) | `55.0` / `167.6` / **`229.86 ms`** (**111.7×**) | 286.3 tok/s | **`8.07 s`** (**60.5×** pooled) | 28/28 |

---

## Quick Start

```bash
# Both checkpoints support transcription. --task translate requires full Large v3, not Turbo.
# Build native zero-cuBLAS CUDA binaries (dual-arch sm_86 + sm_120a)
cargo build --release --no-default-features --features cuda -p lunatic-local \
  --bin lunatic-local --bin perf_whisper

# Download official HuggingFace weights
hf download openai/whisper-large-v3-turbo --local-dir /path/to/whisper-large-v3-turbo

# CLI transcription (auto-detected via config.json `model_type: "whisper"`)
./target/release/lunatic-local transcribe /path/to/whisper-large-v3-turbo audio.wav \
  --lang en --quant q8_0 --device 0

# OpenAI-compatible HTTP server (/v1/audio/transcriptions)
./target/release/lunatic-local serve /path/to/whisper-large-v3-turbo \
  --quant q8_0 --device 0 --host 0.0.0.0 --port 8080

# Warm benchmark
./target/release/perf_whisper --model /path/to/whisper-large-v3-turbo \
  --wav audio.wav --lang en --quant q8_0 --runs 5 --warmup 1 --device 0
```


## Verified on RTX 4090 (`sm_89`)

Same dual-arch (`sm_120a + sm_86`) build, `sm_86` cubin fallback, `--warmup 1 --runs 5` on the FLEURS `10.02 s` / `25.68 s` EN clips: Turbo `q4_1` **30.49 / 35.33 ms** (`328.7× / 726.9×`, `3,403–3,992 tok/s` decode), Turbo `q8_0` **32.32 / 38.48 ms**, Turbo `f16` **34.28 / 42.96 ms**, Large v3 `q4_1` **76.52 / 110.44 ms**, `q8_0` **86.84 / 136.05 ms** (`393–436 tok/s` decode), `f16` **104.09 / 168.60 ms**; `WHISPER_DYNAMIC=1` Turbo `q4_1`: **17.03 / 33.39 ms** (`588.4× / 769.1×`). Changes from these runs: the 400-pt log-mel now evaluates 4 frames per thread with lane-wise arrays (bit-identical output; 30 s mel `12.4 → 1.5 ms`, 576-frame `5.2 → 0.57 ms`, thread cap 16), `CROSS_ATTN_SPLITS` `8 → 16` (`7.94 → 5.23 µs/layer`, `−2 %` decode). `no_speech_prob` matches `--device cpu` within `0.001` (`jfk`, 5 s silence, 5 s room tone: `0.0273/0.0263`, `0.7039/0.7041`, `0.1193/0.1191`), `compression_ratio` identical, and the silence gate suppresses at `--no-speech-threshold 0.65 --logprob-threshold -0.3`. Full table: [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#7b-native-asr-diarisation-translation--tts-on-1-rtx-4090-sm_89-ada).
