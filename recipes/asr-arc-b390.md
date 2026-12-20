# Speech recognition on Intel Arc B390

Linux Vulkan uses SIMD16 XMX (8×16×16 FP16 inputs, FP32 accumulation) for projections and Whisper/Cohere encoder attention. Reductions use SIMD32. Nemotron retains relative attention. Whisper and Nemotron have no CPU inference fallback; Cohere Transcribe 2.0 Nano also runs on x86_64 CPU (`--device cpu`, see the CPU recipe).

```bash
cargo build --release --locked --bin lunatic-local --bin perf_cohere_asr --bin perf_nemotron_asr --bin perf_whisper
bin=target/release/lunatic-local
$bin catalog --hardware intel-arc --type asr
$bin probe --type asr --json
```

`catalog` describes the target, not the current driver. In `probe`, check `gpus[].supports_asr`, then `models.asr[].runnable` for each preset. A cooperative matrix extension alone is insufficient. Vulkan opens the first physical device. On UMA, check RAM availability as well as the reported heap. These are single-device estimates, not reservations.

## Checkpoints and measurements

Use one Hugging Face directory per checkpoint. Keep the original files and the `.lunatic-*.asrc` cache. The CLI, JSONL worker and HTTP server default to Q4_1. `AsrEngine::load(dir, None, None)` defaults to F16 encoder / Q8_0 decoder (`hybrid`) except for Nemotron, which defaults to Q4_1.

| Official repository | Q4_1 GPU MiB | Warm Q4_1 ms | Warm Rust default ms | Streaming compute s |
|---|---:|---:|---:|---:|
| `CohereLabs/cohere-transcribe-2.0-nano` | 446 | 62.6 | 76.1 | 1.85 |
| `CohereLabs/cohere-transcribe-2.0` | 1484 | 142.2 | 189.0 | 4.20 |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | 520 | 63.7 | 62.4 | 1.86 |
| `openai/whisper-large-v3-turbo` | 729 | 263.0 | 295.0 | 5.18 |
| `openai/whisper-large-v3` | 1556 | 600.8 | 741.3 | 9.71 |

B390, [11 s JFK sample](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav), English, one model at a time. Warm values are median direct Rust timings over three whole-clip calls after one warmup, excluding loading. Streaming compute is total time to process the same clip in 0.5 s pushes, Q4_1, excluding capture. The rolling decoder reprocesses up to 20 s by default. Large v3 can miss a 0.5 s deadline even when the average is faster than real time. These are not corpus accuracy scores.

## Run

```bash
hf download openai/whisper-large-v3 config.json tokenizer.json model.safetensors --local-dir models/whisper-large-v3
$bin transcribe models/whisper-large-v3 audio.wav --lang es
$bin serve models/whisper-large-v3 --host 127.0.0.1 --port 8080
```

From a second terminal:

```bash
curl -fsS http://127.0.0.1:8080/v1/models
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions -F file=@audio.wav -F language=es
curl -fsS http://127.0.0.1:8080/v1/audio/translations -F file=@audio.wav -F language=es
```

Only full Whisper Large v3 translates to English. Check `data[0].surfaces` before requesting translation. Turbo, Cohere and Nemotron return HTTP 400. Use `response_format=verbose_json` for word timestamps (estimated on Whisper). Stop the server before benchmarking. For the optional live tests, download all five checkpoints into `models/<repository-basename>` and provide the JFK WAV:

```bash
ASR_MODELS="$PWD/models" ASR_JFK=/path/to/jfk.wav cargo test --release --locked -p lunatic-asr --no-default-features --features vulkan --test live -- --ignored --nocapture --test-threads=1
```
