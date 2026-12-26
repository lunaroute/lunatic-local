# Qwen3-TTS-12Hz on AMD RDNA 3.5 Vulkan (Radeon 890M / Strix Point / Strix Halo)

Native Vulkan (`Wave32`) text-to-speech for **Qwen3-TTS-12Hz** (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `1.7B-Base`, `0.6B-CustomVoice`, `1.7B-CustomVoice`). The engine (`crates/model/src/qwen3_tts_vk.rs`, op wrappers in `crates/kernels/src/tts.rs`, shaders `crates/vk/shaders/tts_{common.glsl,ops.comp,conv.comp,sampler.comp}`) is a direct port of the Apple Silicon Metal engine and shares the backend-neutral `.lunatic-tts-<quant>-v1.ttsc` packed-weight cache and the CPU FP32 ECAPA-TDNN speaker encoder.

`catalog` lists the Vulkan targets `amd-rdna-apu` (RDNA 3.5 APU), `amd-rdna-dgpu` (RDNA 3/4 dGPU) and `intel-arc` (Xe2/Xe3, forced SIMD32 through ANV `subgroupSizeControl`, see the [Intel Arc recipe](qwen3-tts-12hz-arc-b390.md)) for the four Qwen3-TTS presets. The kernels require **32-lane subgroups** (`subgroupSizeControl`); other Vulkan devices are rejected with an explicit error and are not listed for TTS. On Intel Arc B390 the same checkpoint measures RTF ~0.42 at `q8_0` (2.37× real time, TTFA ~0.19–0.29 s, ~34 ms/frame) with greedy parity `1e-6`.

---

## Download

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  --local-dir ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice
# Voice cloning: Qwen/Qwen3-TTS-12Hz-0.6B-Base (or 1.7B-Base) + a reference WAV
```

## Build

Default features on Linux already include the Vulkan (`gpu`) backend:

```bash
cargo build --release --locked --bin lunatic-local --bin perf_tts
```

## Commands

```bash
# Preset voice (CustomVoice)
./target/release/lunatic-local speak ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  "Hello from AMD Vulkan." --voice ryan --lang english --quant q8_0 --out out.wav

# Voice cloning (Base) — CPU FP32 ECAPA-TDNN X-vector encoder + GPU Talker/CP/Vocoder
./target/release/lunatic-local speak ~/Models/Qwen3-TTS-12Hz-1.7B-Base \
  "Hello from my local model." --ref-audio ref.wav --lang english --out speech.wav

# HTTP server: /v1/audio/speech (WAV or streaming 24 kHz PCM)
./target/release/lunatic-local serve ~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice --host 127.0.0.1 --port 18081
curl -fsS http://127.0.0.1:18081/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Hello from lunatic-local.","voice":"ryan","language":"english","response_format":"wav"}' \
  --output welcome-http.wav

# Probe/catalog on this machine
./target/release/lunatic-local probe --type tts
./target/release/lunatic-local catalog --hardware amd-rdna-apu --type tts
```

Use `--quant q8_0` (default, ~25% smaller / faster weight reads) or `--quant f16`. The linears use 64-bit `uvec2` weight loads with 4-way accumulator unrolling; the shaders are split into three modules (`tts_ops`, `tts_conv`, `tts_sampler`) so the GEMV pipelines keep only 256 B of static shared memory; the on-GPU top-k sampler uses register-cached logits with double-buffered subgroup maxima. `--chunk-frames 4` (default) emits 320 ms PCM chunks. Add `--cpu` to `speak`/`serve` to run the pure-Rust FP32 reference oracle instead.

## Model flow

- **Talker** (28 layers, GQA-16/8, head_dim 128, QK-RMSNorm, split-half RoPE, SwiGLU): one recorded dispatch graph for single-token decode and one for any 1–16 token prefill chunk (`GpuWeight::record_dyn` reads `seq_len` from the `FrameState` GPU buffer at run time). Speaker + language KV prefix caching is identical to the Metal engine.
- **Code Predictor** (5 layers, 15 steps): the whole 15-step chain — embedding gather, per-step transformer, LM head, on-GPU greedy/top-k/top-p sampler and next-Talker embedding accumulation — runs in **one command buffer submission per frame**.
- **Fused decode attention (OP 30):** for single-token steps (Talker decode, Code Predictor steps 1..14) QK-RMSNorm, split-half RoPE, the KV-cache write and GQA attention run in one `32 × (n_q + n_kv)`-thread workgroup (one subgroup per head, memory barrier between the KV write and the query reads), replacing two dispatches per layer.
- **Vocoder** (12 Hz `SWA=72`, `SplitRVQ`, 8L pre-transformer, 2× ConvNeXt upsample, 4 decoder blocks with overlap-add transposed convolutions, SnakeBeta, GELU, LayerNorm): race-free immutable-history causal convolutions; tiled shared-memory conv / transposed-conv kernels (256 timesteps × 32 channels × 16-input tiles for causal convs; 32 blocks × 32 channels × 32-input tiles for transposed convs) with vec4 (`LDS.128`) shared weight tiles; conv weights are uploaded channel-major so every vec4 is one aligned 8-byte f16 load.
- Sampling and `TtsRng` are host code shared with the Metal/CUDA engines, so greedy output is deterministic and matches the CPU oracle.

## Measured (Ryzen AI 9 HX 370 / Radeon 890M, RADV STRIX1, 60.4 GiB LPDDR5x)

`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`, `voice=ryan`, `--lang english`, `--chunk-frames 4`, warm `.ttsc` (3 runs each, all `eos`):

| Quant | Text | Frames | Audio | Total | **RTF (RTFx)** | TTFA |
|---|---|---:|---:|---:|---:|---:|
| `q8_0` | "Hello there, this is a test of the AMD Vulkan Qwen3 TTS engine." | 78 | 6.24 s | ~2.98 s | **0.478 (2.10×)** | ~210 ms |
| `q8_0` greedy (`--temp 0`) | same sentence | 69 | 5.52 s | ~2.60 s | **0.471 (2.12×)** | ~207 ms |
| `f16` | same sentence | 76 | 6.08 s | ~4.29 s | **0.706 (1.42×)** | ~313 ms |

- Warm `q8_0` stage costs: Talker prefill 14 tokens ~8 ms in one dispatch; Talker decode ~7.5 ms/token (GEMV ~5.8 ms = 81 GB/s, at the APU's DRAM read bandwidth); Code Predictor ~20.6 ms/frame (~1.28 GB Q8_0 weight reads/frame); vocoder ~25 ms per 4-frame chunk (~6 ms/frame). GEMV weight traffic (~1.75 GB per frame at `q8_0`) is the floor at this bandwidth.
- Greedy 4-frame WAV matches the CPU FP32 oracle to `1e-6`; fused attention kernel matches the split kernels; GPU sampler matches host `sample_logits`; prefix cache + cancellation verified.

## Tests

```bash
# Synthetic checkpoint parity (F16 + Q8_0, cp_h 64/32), shader compile, device enumeration
cargo test --locked -p lunatic-tts --test live vulkan_tests -- --nocapture

# Real-checkpoint greedy parity, prefix cache and cancellation (ignored)
QWEN3_TTS_DIR=~/Models/Qwen3-TTS-12Hz-0.6B-CustomVoice \
  cargo test --release --locked -p lunatic-tts --test live \
    vulkan_tests::vulkan_real_checkpoint_greedy_matches_cpu_oracle -- --ignored --nocapture
```

## Notes

- First run builds `.lunatic-tts-<quant>-v1.ttsc` next to the checkpoint (shared with Metal/CUDA); `LUNATIC_TTS_CACHE=0` disables, `LUNATIC_TTS_CACHE_DIR=<dir>` relocates it.
- The vocoder is the dominant cost on a bandwidth-limited iGPU; it is compute/instruction-bound in the tiled conv loop. `--quant q8_0` for Talker/CP is the faster choice (vocoder stays F16).
- `AGENTS.md` §"Text-to-speech" documents the engine internals; `docs/BENCHMARKS.md` has the full table.
