# Speech recognition on Intel Arc B390

For speaker-labelled transcripts with Cohere or Nemotron ASR, see [Nemotron-3-Diarization on Intel Arc B390](nemotron-3-diarization/nemotron-3-diarization-arc-b390.md).

Linux Vulkan uses SIMD16 XMX (8×16×16 FP16 inputs, FP32 accumulation) for projections and Whisper/Cohere encoder attention. Reductions use SIMD32. Nemotron retains relative attention. Nemotron has no CPU inference fallback; Cohere Transcribe 2.0 (Nano and Full) and Whisper Large v3 / Turbo also run on x86_64 CPU (`--device cpu`, see the [Cohere CPU recipe](cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md) and [Whisper CPU recipe](whisper-v3/whisper-v3-cpu.md)).

```bash
cargo build --release --locked --bin lunatic-local --bin perf_cohere_asr --bin perf_nemotron_asr --bin perf_whisper
bin=target/release/lunatic-local
$bin catalog --hardware intel-arc --type asr
$bin probe --type asr --json
```

`catalog` describes the target, not the current driver. In `probe`, check `gpus[].supports_asr`, then `models.asr[].runnable` for each preset. A cooperative matrix extension alone is insufficient. Vulkan opens the first physical device. On UMA, check RAM availability as well as the reported heap. These are single-device estimates, not reservations.

## Checkpoints and measurements

Use one Hugging Face directory per checkpoint. Keep the original files and the `.lunatic-*.asrc` cache. The CLI, JSONL worker and HTTP server default to Q4_1. `AsrEngine::load(dir, None, None)` defaults to F16 encoder / Q8_0 decoder (`hybrid`) except for Nemotron, which defaults to Q4_1.

Earlier reference measurements (not the sweep baseline):

| Official repository | Q4_1 GPU MiB | Warm Q4_1 ms | Warm Rust default ms | Streaming compute s |
|---|---:|---:|---:|---:|
| `CohereLabs/cohere-transcribe-2.0-nano` | 446 | 62.6 | 76.1 | 1.85 |
| `CohereLabs/cohere-transcribe-2.0` | 1484 | 142.2 | 189.0 | 4.20 |
| `nvidia/nemotron-3.5-asr-streaming-0.6b` | 520 | 63.7 | 62.4 | 1.86 |
| `openai/whisper-large-v3-turbo` | 729 | 263.0 | 295.0 | 5.18 |
| `openai/whisper-large-v3` | 1556 | 600.8 | 741.3 | 9.71 |

B390, [11 s JFK sample](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav), English, one model at a time. Warm values are median direct Rust timings over three whole-clip calls after one warmup, excluding loading. Streaming compute is total time to process the same clip in 0.5 s pushes, Q4_1, excluding capture. The rolling decoder reprocesses up to 20 s by default. Large v3 can miss a 0.5 s deadline even when the average is faster than real time. These are not corpus accuracy scores.

## B390 sweep

Core Ultra X7 358H, ANV 26.3.1, AC, `.asrc` hits. [Inputs, hashes and per-process measurements](asr-arc-b390-2026-12-21.json). Fresh release processes in **A/B/B/A** order per checkpoint (`18d09c8` → `e0fc536`); mean of two warm CLI medians, in ms. Require both paired savings to exceed the larger within-build spread. All 20 final transcripts matched byte-for-byte within each checkpoint, with the same frame and token counts.

| Q4_1, JFK 11 s | Base → candidate ms | Latency reduction | Candidate first partial / stable step ms | Stream compute s |
|---|---:|---:|---:|---:|
| Cohere Nano | 54.91 → 52.15 | 5.0% | 67 / 71 | 0.83 |
| Cohere Full | 126.20 → 124.83 | inconclusive | 144 / 149 | 1.88 |
| Nemotron ASR | 52.97 → 51.25 | 3.3% | 84 / 73 | 0.87 |
| Whisper Turbo | 247.54 → 267.10 | inconclusive | 198 / 198 | 2.22 |
| Whisper Large v3 | 533.48 → 509.58 | 4.5% | 259 / 319 | 3.76 |

Streaming columns are **separate single Rust runs**, 0.5 s pushes, 1 s steps, first partial at 1 s of audio and first commit at 2 s. The base Whisper streams lost “ask not” (Turbo) and “not what” (Large), though whole clips passed. Estimated word times moved earlier as more text arrived. When a unique matching boundary moves back 0.10–1 s, the stream now estimates the tail from the last committed end. This is still heuristic, not alignment. Exact decoder timestamps follow the previous path. All five matched the reference on both 11 s and 10.99 s (990 ms pending at finalization), with concatenated deltas and monotonic word bounds checked. Nano also passed a 33 s repeated stream. No streaming speed comparison for the failed outputs.

```bash
# Use the binary and model directory for each row, with no other inference running.
for build in "$BASE" "$CANDIDATE" "$CANDIDATE" "$BASE"; do
  "$build/target/release/$PERF" --model "$MODEL" --wav "$ASR_JFK" --lang en --quant q4_1 --warmup 3 --runs 13
done
# PERF=perf_cohere_asr, perf_nemotron_asr or perf_whisper. For CPU validation:
ASR_MODELS="$PWD/models" cargo test --release --locked -p lunatic-asr --no-default-features --test cpu_live -- --ignored --nocapture
```

- Cohere: median 425,984-byte DTW read at offset 81,920 fell from 1,448 / 2,873 µs to 19 / 18 µs (Nano / Full) with cached readback. Token transfers were only 16–32 bytes. Traced 9 recorded submissions per clip for Cohere and Whisper, 70 for Nemotron. The shared DTW buffer change wins on Nano; Full was inconclusive even at 6 warmups / 21 runs (126.57 → 124.64 ms). The earlier instrumented Full trial included a 367 ms base outlier and is not a speed claim.
- Nemotron: B390 Q4_1 uses 32-frame instead of 64-frame tiles for a 1–32 frame remainder through 160 frames. Forced 32-frame trials on repeated/truncated JFK slowed 21 and 26 s clips by about 6%; longer inputs keep 64. The 11 s secondary probe was noisy; both the prototype and final 11 s comparisons above the noise gate favored 32.
- Whisper: 128×256 instead of 128×128 for the B390 Q4_1 Large v3 encoder at 1,500 frames. Turbo's tile experiment was inconclusive and **not enabled**. Turbo CLI means rose 7.9% and 5.9% on two comparisons, with 30–35 ms variation on the unchanged base. Reversing order (B/A/A/B) gave 231.81 / 235.69 / 230.40 / 260.47 ms; no attribution to the build.
- Isolated tile/readback replays matched 57,408 active Cohere DTW FP32 values, 830,080 Nemotron projected FP32 values across eight lengths and 124,800,000 Large v3 final encoder and cross-KV FP16 values bit-for-bit, plus token IDs and available word times. JSON `parity` entries are byte count, tensor SHA-256 and token/timing record SHA-256. Experimental arrays are separate A/B/B/A trials (9 runs for cached DTW or changed tiles, 7 for forced Nemotron frame widths), not pooled with release results.
- CPU control only: use the CPU recipe's 12-worker Q4_1 command (`0`, `avx2`, `decoder`, `1`, `auto`), then repeat without affinity or thread/SIMD overrides. All 20 transcripts matched the reference. Pinned `auto` was unusually slow (1,117 / 2,594 ms vs unpinned 257 / 673 ms); one process per mode is insufficient for a dispatch change. No CPU, precision or power changes.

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
