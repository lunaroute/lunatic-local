# NVIDIA Nemotron 3.5 ASR Streaming 0.6B on NVIDIA RTX 3090 (`sm_86`, `TP=1`, Zero `cuBLAS`)

Native portable CUDA (`sm_86` + `sm_120a`) single-GPU (`TP=1`) inference for **`nvidia/nemotron-3.5-asr-streaming-0.6b`** (24-layer FastConformer encoder `d=1024`, Transformer-XL relative-position chunked sliding-window attention, 128-language prompt conditioning, 2-layer LSTM RNN-T predictor + batched joint head) on **NVIDIA GeForce RTX 3090 (24 GB, `936 GB/s`)**.

Loads official HuggingFace `model.safetensors` directly with on-the-fly quantization (`f16`, `bf16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`), zero `cuBLAS`, and full CUDA Graph capture for both encoder and RNN-T decoder.

---

## Architecture & Native `sm_86` Optimizations (`crates/cuda/cu/asr_ops.cu`, `crates/cuda/src/nemotron_asr.rs`)

- **Causal FastConformer Encoder (`STACK:0 LOCAL:0`, CUDA-Graphed per `(mel_frames, t_enc)`):**
  - Causal `left_pad=2` Conv2D subsampler (`asr_nem_sub_{conv0,dw,bias_relu}`), fused residual-add LayerNorm (`asr_nem_layernorm_f16`), causal `left_pad=8` depthwise Conv1D (`asr_nem_conv_glu_causal`), and coalesced 4-warp `half4` Transformer-XL relative-position sliding-window attention (`asr_nem_rel_attn`, precomputed 63-position `pos_embed`).
  - All encoder & prompt-projector projections run on our native double-buffered `cp.async.cg` `HMMA.16816.F32.F16` GEMMs (`asr_gemm_hmma_*_bn{32,64}`) with `100 KiB` SMEM carveout.
- **100% GPU Fused CUDA-Graphed RNN-T Decoder:**
  - `pred_and_joint_graph` fuses 2-layer LSTM (`asr_nem_lstm_gates_{q4_1,f16}` + `asr_nem_lstm_update`) + `asr_nem_dec_proj_f16` + batched `K=1..8` Joint Head (`asr_nem_joint_head_{q4_1,f16}`) + `asr_nem_joint_argmax` into a single GPU graph replay!
  - Pure `__dp4a` `asr_nem_joint_head_q4_1` quantizes `ReLU(enc + dec)` in SMEM (`6.4 KiB` SMEM, 8 lanes/row = 32 rows/CTA, `K <= 8` frame reuse) for `6.7–13.0 ms` total clip decode latency (`-47%` vs naive F32 dequant).

---

## Verified Speed & VRAM on `1×` NVIDIA RTX 3090 (`sm_86`, `TP=1`)

Measured live on AMD EPYC 7262 + NVIDIA GeForce RTX 3090 (`sm_86`, 24 GB) warm medians (`--warmup 1 --runs 5`) on the official FLEURS English clips (`10.02 s` and `25.68 s`) plus pooled throughput across all 28 official FLEURS clips (`488.4 s`, 14 languages):

| `--quant` | VRAM | 10.02 s EN (`enc` / `dec` / `total`) | 10.02 s RTFx | 25.68 s EN (`enc` / `dec` / `total`) | 25.68 s RTFx | Pooled 28-Clip (`488.4 s`) |
|---|---:|---|---:|---|---:|---:|
| **`q4_1`** *(recommended)* | **519.6 MiB** | 9.17 / 6.72 / **17.91 ms** | **559.6×** | 18.38 / 13.03 / **35.93 ms** | **714.7×** | **`0.75 s` (`647.9×`)** |
| **`q4_0`** | **483.6 MiB** | 9.33 / 6.83 / **18.12 ms** | **552.9×** | 18.61 / 13.21 / **36.61 ms** | **701.4×** | **`0.75 s` (`650.2×`)** |
| **`q8_0`** | 771.6 MiB | 9.64 / 6.90 / **18.71 ms** | **535.5×** | 19.10 / 13.54 / **37.25 ms** | **689.4×** | `0.77 s` (**633.4×**) |
| `q5_0` | 555.6 MiB | 9.56 / 7.02 / **18.69 ms** | **536.1×** | 19.42 / 13.69 / **37.87 ms** | **678.1×** | — |
| **`f16`** *(full precision)* | 1,331.2 MiB | 8.81 / 9.03 / **20.93 ms** | **478.8×** | 18.81 / 16.68 / **40.19 ms** | **638.9×** | `0.88 s` (**554.2×**) |
| `bf16` | 1,331.2 MiB | 9.20 / 9.02 / **20.83 ms** | **481.0×** | 19.12 / 17.57 / **41.46 ms** | **619.4×** | — |

*(Note: On the 10-clip / 9-language subset [`en`×2, `de`, `fr`, `es`, `it`, `pt`, `nl`, `pl`, `ja`], `bf16` and `f16` achieved identical `16.47%` raw normalized WER/CER, `q8_0` `16.87%`, and `q4_0` `18.07%`; Nemotron 3.5 ASR Streaming spells numbers in words — e.g. `"two thousand five"` vs `"2005"`, `"quinze cent trente-sept"` vs `"1537"` — inflating raw digit-normalized WER.)*

---

## Quick Start

```bash
# Build native CUDA binaries (dual-arch sm_120a + sm_86)
cargo build --release --no-default-features --features cuda \
  --bin lunatic-local --bin perf_nemotron_asr

# Download official HuggingFace checkpoint
hf download nvidia/nemotron-3.5-asr-streaming-0.6b \
  config.json tokenizer.json tokenizer_config.json processor_config.json generation_config.json model.safetensors \
  --local-dir ./models/nemotron-3.5-asr-streaming-0.6b

# Transcribe a WAV file (auto-detected via config.json `nemotron3_5_asr`)
./target/release/lunatic-local transcribe \
  ./models/nemotron-3.5-asr-streaming-0.6b path/to/audio.wav --lang en --quant q4_1 --device 0

# Warm benchmark
./target/release/perf_nemotron_asr \
  --model ./models/nemotron-3.5-asr-streaming-0.6b --wav path/to/audio.wav --lang en --quant q4_1 --runs 5 --device 0
```

---

## Status of `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (`nemo_speechlm`) on CUDA

- **Implemented & GPU-verified on RTX 3090 (`sm_86`) and Blackwell (`sm_120a`):** `Nemotron35TranscribeConfig` (`crates/model/src/nemotron_transcribe.rs`) and native CUDA Mamba-2 SSM single-token decode kernel **`asr_nem_mamba2_step`** (`crates/cuda/cu/asr_ops.cu`, SMEM-staged `B`/`C`, `REG:48 STACK:0 LOCAL:0`, verified `< 1e-5` max error vs `mamba2_step_cpu` in `crates/cuda/tests/asr_cuda_parity.rs` for `H=64, P=64, N_state=128, G=8`, `0` `racecheck` hazards).
- **Remaining:** Full 52-layer `nemotron_h` hybrid Mamba-2 + MoE + Attention runner + 32L ASR encoder + `mmproj` loader (same status as Apple Silicon Metal).


## Verified on RTX 4090 (`sm_89`)

`perf_nemotron_asr`, `--warmup 1 --runs 5`, FLEURS `10.02 s` / `25.68 s` EN clips: `q4_1` **11.70 / 20.10 ms** (`856.3× / 1277.8×`), `q8_0` **12.54 / 21.62 ms**, `f16` **12.01 / 21.82 ms**, `bf16` **18.42 / 27.75 ms**, `q5_0` **12.71 / 22.13 ms**, `q4_0` **12.41 / 21.37 ms**. Also ran inside `lunatic-asr --test live` (2/2 on `sm_89`). Full table: [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#7b-native-asr-diarisation-translation--tts-on-1-rtx-4090-sm_89-ada).
