# NVIDIA Nemotron-3-Diarization on Apple Silicon (Metal)

Native Apple Silicon Metal speaker diarisation ("who spoke when") for **`nvidia/Nemotron-3-Diarization`** (31-layer bidirectional Transformer encoder `d=512`, 8 heads, RoPE, sub-pixel upsampling head, up to 8 speakers, licence OpenMDW-1.1). It runs offline over whole recordings of any length, using 340-frame chunks with 40 frames of look-ahead and a 264-frame streaming speaker cache.

The model labels speakers and does not transcribe. Pair it with Cohere Transcribe 2.0 or Nemotron 3.5 ASR (`--diarizer`) to get speaker-labelled words and turns.

**This guide covers Apple Silicon Metal.** For Linux, see the [AMD RDNA 3.5 Vulkan recipe](nemotron-3-diarization-rdna35.md), [Intel Arc Vulkan recipe](nemotron-3-diarization-arc-b390.md), [NVIDIA Ampere CUDA recipe](nemotron-3-diarization-rtx3090.md), [NVIDIA Blackwell CUDA recipe](nemotron-3-diarization-blackwell.md) or [NVIDIA DGX Spark recipe](nemotron-3-diarization-dgx-spark.md).

---

## Download

```bash
huggingface-cli download nvidia/Nemotron-3-Diarization \
  --include config.json model.safetensors processor_config.json \
  --local-dir ~/Models/asr/nemotron-3-diarization
```

The checkpoint (`config.json`, `model.safetensors`, `processor_config.json`; about 397 MB of f32 tensors) is read directly. Matrix weights (including `classifier.dense.weight`) are converted to f16 at load (189.7 MiB resident on the GPU); norms, biases, `silence_embeds` and `classifier.out_proj` stay f32. There is no quantised option: q8_0 weights split one test recording's host across two speakers.

## Build

```bash
cargo build --release --features metal --bin lunatic-local --bin perf_diar
```

## The three commands

**1. Diarise a file** (any format the transcribe path decodes; stereo and other sample rates are resampled to 16 kHz mono):

```bash
./target/release/lunatic-local diarize ~/Models/asr/nemotron-3-diarization meeting.wav --format rttm
./target/release/lunatic-local diarize ~/Models/asr/nemotron-3-diarization meeting.wav --format json \
  --threshold 0.5 --min-speaker-s 5 --probs-out probs.npy
```

- `--format rttm|json` (default `rttm`). Speakers are lettered `A`, `B`, ... in order of first appearance.
- `--threshold` (default 0.5) turns per-speaker activity into segments. `--min-speaker-s` (default 5.0) drops speaker slots with less speech than that in the whole file, unless no slot reaches it.
- `--probs-out file.npy` writes the per-10 ms activity probabilities as an NPY float32 array of shape `(n, 8)`.
- Audio shorter than one 10 ms mel frame (< 160 samples), empty audio and pure silence give zero segments and zero speakers.

**2. Transcribe with speakers:**

```bash
./target/release/lunatic-local transcribe ~/Models/asr/cohere-transcribe-2.0 \
  --diarizer ~/Models/asr/nemotron-3-diarization --response-format diarized_json meeting.wav
```

`--response-format` is `text` (paragraphs of `Speaker A: ...`), `verbose_json` (the usual verbose JSON plus a `speaker` on each word, one segment per speaker turn, `speakers` and `usage.diar_ms`) or `diarized_json` (OpenAI's shape: `transcript.text.segment` segments with `speaker`, plus `words` and `speakers`). Each word gets one speaker; overlapped speech is not transcribed per speaker. The ASR model must have model-aligned word times: Cohere Transcribe 2.0 and Nemotron 3.5 ASR qualify, Whisper does not (exit code 2).

**3. Serve with speakers:**

```bash
./target/release/lunatic-local serve ~/Models/asr/cohere-transcribe-2.0 \
  --diarizer ~/Models/asr/nemotron-3-diarization --port 18080

curl -fsS http://127.0.0.1:18080/v1/audio/transcriptions -F file=@meeting.wav -F response_format=diarized_json
curl -fsS http://127.0.0.1:18080/v1/audio/transcriptions -F file=@meeting.wav -F response_format=verbose_json -F diarize=true
```

`response_format=diarized_json` always diarises; `verbose_json` diarises when `diarize` is `1`, `true` or `yes`. Pass `min_speaker_s` (query or multipart, default `5.0`; CLI `transcribe --min-speaker-s`) to override the diariser's per-slot total-speech filter on short windows. A diarised request to a Whisper model, or to a server started without `--diarizer`, returns HTTP 400 with the reason and logs one stderr line. Requests without diarisation return exactly what the server returned before. Requests run one at a time.

Benchmark: `perf_diar --model ~/Models/asr/nemotron-3-diarization --wav meeting.wav [--runs 3] [--warmup 1] [--profile] [--parity <reference_clip_dir>] [--json]`.

---

## Measured Speed, Memory and Accuracy

All **measured** on an Apple M4 Max (64 GB), `--release --features metal`, commit `2916c7d` on lunatic-local `c30cd85`, in one session with nothing else on the GPU. Full tables and method are in [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#nemotron-3-diarization-speaker-diarisation-on-apple-silicon-metal).

| | value |
|---|---|
| Speed, 99.7 min recording (`perf_diar`, median of 3 after 1 warm-up) | **6.11 s total, 979x real time** (median of ten runs, 5.68 to 6.38 s) |
| `lunatic-local diarize`, same file | 5.16 to 5.21 s (1149x to 1160x real time) |
| Reference: PyTorch f16, same GPU and file, alternated with the port | 6.54 to 7.84 s (port faster in every pair, by 9 to 30 %) |
| Peak memory, same file: maximum resident set size | 847 MB |
| Peak memory, same file: macOS peak memory footprint (counts GPU-mapped memory) | 1.23 GB |
| AMI DER, 6 meetings, 0 s collar, overlap scored | **8.44 %** (Transformers reference on the same meetings: 8.46 %) |
| Step parity vs f32 CPU reference (bound 0.02) | worst 0.0128 |

The same binary's speed differs by up to about 15 % between runs and about a third between sessions (the same code took 4.60 s in another session, when PyTorch took 5.63 s), so compare figures from one session; see the benchmark notes. Open tuning candidate: attention is about 26 % of a step; a new kernel is estimated (not measured) at 3-5 %.
