# Caramel-2 (1.1B Flow-Matching TTS) on NVIDIA CUDA

Caramel-2 (`naklecha/caramel-2`, Apache-2.0, Copyright 2026 Cloudy Softwares Inc.) is a
1.1B-parameter 48 kHz flow-matching TTS model: 14-layer `base_lm` + 4-layer `residual_lm`,
12-layer `feat_encoder`, 12-layer flow-matching `estimator`, and a 6-stage 48 kHz convolutional
vocoder. `lunatic-local` runs it natively on NVIDIA CUDA (`sm_86` Ampere, `sm_89` Ada,
`sm_120a` Blackwell, `sm_121a` DGX Spark/N1X) with zero `cuBLAS` dependency (`crates/cuda/src/caramel.rs`
+ `crates/cuda/cu/caramel_ops.cu`, `0` `ptxas` stack spills across all target architectures).

## Architecture Highlights
- **Load-time BF16 fusion (`2.28 GiB` VRAM):** `model.safetensors` BF16 weights upload directly to
  VRAM with fused `qkv_w [2560, H]` and `gate_up_w [2*I, H]` across all 42 transformer layers (zero
  extra VRAM, no sidecar).
- **`cp.async` BF16 Tensor-Core HMMA + single-pass batch tiles + Split-K:** Dedicated
  `32×32`/`32×64`/`64×32`/`64×64`/`96×32`/`96×64` tiles ensure every `best_of = 1..=4` estimator
  batch (`M = 22, 44, 66, 88`) reads weights in a single pass (`gy = 1`) with deterministic Split-K
  saturating all 128 SMs, paired with `__ldcs` warp-per-row GEMV (`M <= 4`) and fused SMEM
  bidirectional RoPE+attention (`L <= 11`, zero KV DRAM traffic).
- **Per-patch CUDA Graphs + cached flow time embeddings:** Two graphs (`graph_flow_all` + `graph_ar`)
  run each 160 ms audio patch with 1 host sync (`LUNATIC_CARAMEL_NO_GRAPH=1` opts out); `time_table`
  is cached per `(steps, schedule)`.
- **Pure-FP32 48 kHz CUDA vocoder (`220.9 MiB` VRAM):** Repacked multi-phase `ConvTranspose1d` +
  pointwise `1×1` FP32 tiled GEMM achieves **`119.26 dB` SNR** vs MLX with bit-exact streaming
  (`max_diff = 0.0`) at **`413×` real time**.
- **True incremental streaming:** `stream()` generates and vocodes patches incrementally in
  `chunk_frames / 4` chunks (default 2 patches = 320 ms) and stops immediately on client cancel,
  reaching **`23.4 ms` engine / `27.4 ms` HTTP TTFA** on RTX 4090.

## Setup & Usage

```bash
mkdir -p models/caramel-2
for f in config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors NOTICE LICENSE; do
  curl -sL -o models/caramel-2/$f https://huggingface.co/naklecha/caramel-2/resolve/main/$f
done

cargo build --release --locked --no-default-features --features cuda --bin lunatic-local
./target/release/lunatic-local probe --type tts

# CLI synthesis (48 kHz mono WAV; set LUNATIC_CARAMEL_NO_FFMPEG=1 to skip Opus VoIP round-trip)
./target/release/lunatic-local speak models/caramel-2 \
  "Hey, um... I'm Caramel. This is actually my voice." \
  --voice caramel-2-female --steps 7 --best-of 1 --out hello.wav

# Persistent HTTP server (/v1/audio/speech buffered WAV & low-TTFA streamed 48 kHz PCM)
./target/release/lunatic-local serve models/caramel-2 --host 127.0.0.1 --port 8080
curl -fsS http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Hey, um... I'\''m Caramel. This is actually my voice.","voice":"caramel-2-female","steps":7,"response_format":"pcm","stream":true}' \
  --output stream.pcm
```

## Measured on 1× NVIDIA RTX 4090 (`sm_89` running `sm_86` cubin, EPYC 7742 host)

Warm server medians (5 runs after 1 warmup; `2.28 GiB` VRAM):

| Workload | Audio | Pure GPU (`caramel2_cuda`) | HTTP (`NO_FFMPEG=1`, LUFS) | HTTP (incl. `ffmpeg` Opus) | Speedup vs M4 Metal |
|---|---:|---:|---:|---:|---:|
| `steps=7, best_of=1` ("Hey, um... I'm Caramel...") | `4.00 s` | **`235.6 ms`** (`16.98× RT`) | **`264.8 ms`** (`15.10× RT`) | `529.7 ms` (`7.55× RT`) | **`5.9–6.7×`** (`1.57 s`) |
| `steps=16, best_of=1` ("Hey, um... I'm Caramel...") | `3.68 s` | **`422.4 ms`** (`8.71× RT`) | **`449.3 ms`** (`8.19× RT`) | `705.4 ms` (`5.22× RT`) | **`6.0–6.4×`** (`2.69 s`) |
| `steps=16, best_of=1` ("Wait, hold on... apartment?") | `3.04 s` | **`348.8 ms`** (`8.71× RT`) | **`377.6 ms`** (`8.05× RT`) | `634.9 ms` (`4.79× RT`) | **`5.6–6.1×`** (`2.12 s`) |
| `steps=16, best_of=4` ("Wait, hold on... apartment?") | `3.20 s` | **`567.8 ms`** (`5.64× RT`) | **`575.5 ms`** (`5.56× RT`) | `799.8 ms` (`4.00× RT`) | **`7.8–7.9×`** (`4.50 s`) |
| Streamed 48 kHz PCM (`steps=7`, incremental chunks) | `4.00 s` | **TTFA `23.4 ms`**, `252.8 ms` (`15.82× RT`) | **TTFA `27.4 ms`**, `277.2 ms` (`14.43× RT`) | — | **~60× lower TTFA** |
| 48 kHz CUDA vocoder alone (`take0_patches.npy`) | `2.72 s` | **`6.59 ms`** (`413.0× RT`) | — | — | **`8.4×`** (`55.6 ms`) |

- **1× NVIDIA RTX 5060 Ti 16GB (`sm_120a`, 36 SMs, `LUNATIC_CARAMEL_NO_FFMPEG=1`, `2.28 GiB` VRAM):** `steps=7, best_of=1` **`8.22× RT`** (`RTF 0.122`, `16.00 s` in `1.95 s`), `steps=16, best_of=1` **`4.27× RT`** (`RTF 0.234`, `16.64 s` in `3.90 s`), `steps=16, best_of=4` **`3.04× RT`** (`RTF 0.329`, `19.84 s` in `6.53 s`).
- **1× NVIDIA RTX 5070 12GB (`sm_120a`, 48 SMs) / 1× RTX 5070 Ti 16GB (`70 SMs`) / 1× RTX 5090 32GB (`170 SMs`, `575 W`):** `steps=7, b=1` **`12.79×` / `14.01×` / `16.24× RT`**, `steps=16, b=1` **`6.94×` / `7.73×` / `9.38× RT`**, `steps=16, b=4` **`4.11×` / `5.32×` / `5.47× RT`**.
- **1× NVIDIA RTX A6000 48GB (`sm_86`, 84 SMs, `300 W`):** `steps=7, b=1` **`8.93× RT`**, `steps=16, b=1` **`5.30× RT`**, `steps=16, b=4` **`2.83× RT`**.

## Parity & ASR Round-Trip Verification
- **MLX golden fixtures:** prefill `lm_h` `7.41e-3` / `res_h` `5.70e-3` rel-RMS; vocoder **`119.26 dB` SNR** vs `take0_wav.npy`, streaming vs buffered **`0.0` max diff**.
- **CPU FP32 oracle (`CaramelModel`):** AR step 0 `emb = 1.64e-3`, `nlm_q = 1.27e-7`, `res_h = 7.72e-4`; patches 0–1 `1.24e-3` / `6.34e-3` rel-RMS; batched `B=4` vs `B=1` take 0 `1.49e-3` / `6.00e-3`.
- **Whisper Large v3 Turbo (`q8_0`) round-trip on RTX 4090:** 5/5 synthesized WAVs (female + male, `steps=7` + `steps=16`, `best_of=1` + `best_of=4`, `normal` + `serious`) transcribed verbatim.

```bash
# Synthetic non-ignored kernel parity (BF16 GEMV/HMMA/Split-K, fused local RoPE+attn, vocoder ConvT)
cargo test --release --locked --no-default-features --features cuda -p cuda --test caramel2_cuda

# Real-checkpoint MLX/CPU/streaming/batched parity & benchmarks
CARAMEL_DIR=$PWD/models/caramel-2 cargo test --release --locked --no-default-features --features cuda -p cuda --test caramel2_cuda -- --include-ignored --nocapture --test-threads=1
```
