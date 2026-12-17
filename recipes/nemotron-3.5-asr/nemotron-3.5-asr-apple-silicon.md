# NVIDIA Nemotron 3.5 ASR Streaming 0.6B on Apple Silicon (Metal 4)

Native Apple Silicon Metal 3 / Metal 4 speech-to-text inference for **`nvidia/nemotron-3.5-asr-streaming-0.6b`** (24-layer FastConformer encoder `d=1024`, Transformer-XL relative-position chunked sliding-window attention, 128-language prompt conditioning, 2-layer LSTM RNN-T predictor + joint head).

Loads official HuggingFace `model.safetensors` directly with on-the-fly quantization (`f16`, `bf16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`) and zero external dependencies.

---

## Measured Performance on Base Apple M4 (10-Core GPU, 16 GB UMA)

Measured warm medians (`--warmup 1 --runs 5`) with `LUNATIC_MTL_DIRECT_WAIT=1 LUNATIC_ICB=1`:

| `--quant` | GPU Memory | 10.02 s EN (`enc` / `dec` / `total`) | 10.02 s RTFx | 25.68 s EN (`enc` / `dec` / `total`) | 25.68 s RTFx | 10-Clip / 9-Lang FLEURS Norm WER/CER |
|---|---:|---|---:|---|---:|---:|
| **`q4_0`** | **483.6 MiB** | 66.5 / 35.2 / **102.66 ms** | **97.6×** | 152.7 / 75.3 / **230.20 ms** | **111.6×** | **12.91%** (39/302) |
| **`q4_1`** | **519.6 MiB** | 66.5 / 35.1 / **102.48 ms** | **97.8×** | 151.5 / 72.5 / **226.24 ms** | **113.5×** | 13.91% (42/302) |
| **`q8_0`** | 771.6 MiB | 65.7 / 35.7 / **102.30 ms** | **97.9×** | 145.0 / 72.5 / **219.76 ms** | **116.9×** | 13.91% (42/302) |
| **`f16`** | 1,331.2 MiB | 65.6 / 45.7 / **112.27 ms** | **89.2×** | 142.8 / 102.1 / **247.09 ms** | **103.9×** | 13.25% (40/302) |

*(Note: `f16` and `q8_0` produced identical normalized WER/CER across all 10 FLEURS clips in 9 languages; Nemotron 3.5 ASR Streaming spells numbers in words — e.g. `"two thousand five"` vs `"2005"` — which increases raw string-normalized WER against digit-formatted references.)*

---

## Quick Start

```bash
cargo build --release --bin lunatic-local --bin perf_nemotron_asr

# Auto-detected via config.json (`nemotron3_5_asr`)
LUNATIC_MTL_DIRECT_WAIT=1 LUNATIC_ICB=1 target/release/lunatic-local transcribe \
  models/nemotron-3.5-asr-streaming-0.6b path/to/audio.wav --lang en --quant q4_1

# Warm benchmark
LUNATIC_MTL_DIRECT_WAIT=1 LUNATIC_ICB=1 target/release/perf_nemotron_asr \
  --model models/nemotron-3.5-asr-streaming-0.6b --wav path/to/audio.wav --lang en --quant q4_1 --runs 5
```

---

## Status of `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (34B / 4.3B Active)

The 34B offline speech LLM (`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`) uses a 52-layer hybrid **Mamba-2 SSM + 128-expert top-6 MoE + GQA Attention** backbone (`nemotron_h`) paired with a 32-layer Transformer ASR encoder and Nemotron-3-Diarization speaker encoder (~18.7 GB in `IQ4_NL`, ~11 GB in `IQ2_NL`).

- **Implemented & GPU-verified in this repo:** `Nemotron35TranscribeConfig` (`crates/model/src/nemotron_transcribe.rs`) and the native Metal Mamba-2 SSM single-token decode kernel `NEM_OP_MAMBA2_STEP` (`crates/vk/metal_shaders/nemotron_asr_ops.metal`, verified `< 1e-5` max error vs CPU reference for `H=64, P=64, N_state=128, G=8`).
- **Remaining for full 30B-A4B end-to-end execution:** Full `nemotron_h` 52-layer GGUF/safetensors runner + 32L ASR encoder + `mmproj` loader (requires a 24–128 GB Mac or an `IQ2`/`Q2_0` GGUF + ~12–20 GB free disk space to test end-to-end).
