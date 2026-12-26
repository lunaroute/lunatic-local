# Caramel-2 (1.1B flow-matching TTS) on Apple Silicon Metal

Caramel-2 (`naklecha/caramel-2`, Apache-2.0, Copyright 2026 Cloudy Softwares Inc.) is a
1.1B-parameter text-to-speech model: a 14-layer text LM with a 4-layer residual LM, a flow-matching
estimator that denoises 160 ms audio patches over a guidance schedule, a patch encoder and a
convolutional vocoder. `lunatic-local` runs it natively in Rust + Metal with BF16 weights imported
zero-copy from the safetensors files and FP32 activations. The reference (`caramel.py`, MLX) was used
only to produce the parity fixtures.

## Setup

```bash
mkdir -p models/caramel-2
for f in config.json tokenizer.json model.safetensors vocoder.safetensors voices.safetensors NOTICE LICENSE; do
  curl -sL -o models/caramel-2/$f https://huggingface.co/naklecha/caramel-2/resolve/main/$f
done
./lunatic-local probe --type tts          # Caramel-2 1.1B listed on apple-silicon (about 2.3 GiB)
```

## Speak

```bash
./lunatic-local speak models/caramel-2 "Hey, um... I'm Caramel. This is actually my voice." \
  --voice caramel-2-female --out hello.wav --best-of 1 --steps 7
```

Options: `--voice caramel-2-female|caramel-2-male` (required), `--tone normal|thinking|happy|excited|serious|shout`,
`--schedule cosine125_180|cosine130_185|linear120_185|flat125`, `--steps 2..64` (flow steps; default 16),
`--best-of 1..4` (parallel candidates, scored; default 4), `--seed N`, `--max-tokens N` (patch cap, 160 ms per patch),
`--chunk-frames N` (multiples of 4), `--cpu` (the CPU oracle, about 30× slower). Pause tags `<p:200>`,
`<p:500>`, `<p:900>` are typed inline. Output is 48 kHz mono 16-bit WAV, mastered to −16 LUFS with a
true-peak limiter (and, when `ffmpeg` is on PATH, an Opus round trip as the reference does; set
`LUNATIC_CARAMEL_NO_FFMPEG=1` to skip it).

## Serve

```bash
./lunatic-local serve models/caramel-2 --host 127.0.0.1 --port 8080
curl -fsS http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' \
  -d '{"input":"Streaming test.","voice":"caramel-2-male","response_format":"pcm","stream":true}' --output stream.pcm
```

`POST /v1/audio/speech` takes the usual `input`, `voice`, `response_format` (`wav` or `pcm`), `stream`,
`max_tokens`, `seed`, `chunk_frames` plus `tone`, `steps`, `best_of`, `schedule`. Streamed PCM is one
unmastered take in whole-patch chunks (default 8 frames = 320 ms, `X-Sample-Rate: 48000`); buffered WAV
runs `best_of` candidates, scores them and masters the winner. Unknown voice, tone or schedule names
return HTTP 400 listing the valid names; `ref_audio`, `temperature`, `top_k`, `top_p` and
`repetition_penalty` are refused on this model. `GET /v1/models` reports `sample_rate: 48000`.

## Measured (Apple M4, 16 GiB, macOS 26.6.2, this build)

| command | audio | time | notes |
|---|---:|---:|---|
| `speak … --best-of 1 --steps 7` ("Hey, um... I'm Caramel. This is actually my voice.") | 4.00 s | 1.57 s | **RTF 0.39 (2.54× RT)**; Metal 4 MPP + fused QKV/SwiGLU + Metal vocoder |
| `speak … --best-of 1 --steps 16` ("Wait, hold on... you actually got the apartment?") | 2.72 s | 2.12 s | **RTF 0.78 (1.28× RT)** (MLX `caramel.py`: 3.12 s) |
| `speak … --best-of 1 --steps 16` ("Hey, um... I'm Caramel. This is actually my voice.") | 3.52 s | 2.69 s | **RTF 0.77 (1.31× RT)** (MLX `caramel.py`: 4.81 s) |
| `speak … --best-of 4 --steps 16` ("Wait, hold on... you actually got the apartment?") | 2.24 s | 4.50 s | four takes batched on Metal + Metal vocoder (RTF 2.01) |
| Metal vocoder alone (`take0_patches.npy`) | 2.72 s | 55.6 ms | **49× RT**, 125.2 dB SNR vs MLX, bit-exact streaming |
| `/v1/audio/speech` streamed PCM, `steps 4`, "Streaming test." | 1.12 s | — | first chunk after the take finishes (vocoder is chunked, generation is not) |

Parity against the MLX reference (injected noise, fixtures under `crates/model/tests/fixtures/caramel2/`):
prefill `lm_h`/`res_h` 6.7e-3 / 5.5e-3 rel-RMS; one flow velocity 5.7e-3; stop logits exact;
Metal vocoder 125.2 dB SNR (bit-exact stream vs buffered); whole takes match for the first patches
and then diverge at the FSQ `round()` discontinuity, so whole-utterance equality is checked by ASR
round trip, not samples.

The Metal linear op, vocoder pointwise convolutions, and vocoder transposed convolutions use Metal 4
`mpp::tensor_ops::matmul2d` (`device bfloat × device half -> float` for `M > 4` transformer weights,
`device float × device float -> float` for the F32 vocoder), which dispatches to M4 MPP and M5
(`Apple10+`) NAX hardware; set `LUNATIC_ENABLE_NAX=0` to use the Metal 3 `simdgroup_matrix` / `float4`
fallback. M5 hardware numbers are not yet measured here.

## Proxy & End-to-End Dubbing Pipeline

All four models — Cohere Transcribe 2.0 Nano (`q4_1`), Nemotron-3-Diarization, Hy-MT3-1.8B (`Q4_K_M`),
and Caramel-2 — run simultaneously in one eager `lunatic-local proxy` group on a 16 GiB M4 using
[`recipes/proxy/apple-silicon-m4-16gb-dubbing.yaml`](../proxy/apple-silicon-m4-16gb-dubbing.yaml). On a
30.13 s 2-speaker 4-turn French dialogue (macOS `say` `Amélie` + `Thomas`), the full pipeline dubbed
into 29.60 s of 2-speaker 48 kHz English speech (`caramel-2-female` / `caramel-2-male`, `steps=16, best_of=1`)
in **23.46 s total** (590 ms ASR+diarization, 1,926 ms Hy-MT3 translation, 20,945 ms Caramel-2 for
27.20 s speech at RTF 0.77), and round-trip English ASR+diarization (404 ms) recovered both speakers
and all four turns verbatim.

## Tests

```bash
cargo test --locked -p model --lib caramel                      # CPU math, tables, filters, scoring, mastering
CARAMEL_DIR=$PWD/models/caramel-2 cargo test --release --locked -p model --test caramel2_cpu_steps -- --ignored
cargo test --locked --features metal -p model --test caramel2_metal_kernels
CARAMEL_DIR=$PWD/models/caramel-2 cargo test --release --locked --features metal -p model --test caramel2_gpu_engine -- --ignored --test-threads=1
CARAMEL_DIR=$PWD/models/caramel-2 cargo test --release --locked --features metal -p lunatic-tts --test caramel2 -- --ignored
python3 tools/caramel_reference/dump_fixtures.py --caramel-dir /tmp/caramel --weights models/caramel-2   # regenerate fixtures (MLX)
```
