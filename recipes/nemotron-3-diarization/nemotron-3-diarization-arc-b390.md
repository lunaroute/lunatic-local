# Nemotron-3-Diarization on Intel Arc B390

Run whole-recording speaker diarization on Linux Vulkan with Intel XMX. The F16 model labels up to eight speakers in order of first appearance. It does not produce text. For speaker-labelled words, load it alongside [Cohere Transcribe 2.0 or Nemotron 3.5 ASR](../asr-arc-b390.md). Whisper and live streaming are not supported for diarization.

## Build and check the device

```bash
cargo build --release --locked --bin lunatic-local --bin perf_diar
bin=./target/release
$bin/lunatic-local probe --type asr --json
```

Check that Vulkan device 0 is the Intel GPU and that `models.asr[]` lists `nemotron-3-diarization` with `runnable: true`, `transcribes: false` and `quant: "f16"`. The static catalog alone does not confirm driver support. The diarizer has no CPU fallback.

## Run

```bash
export NEMOTRON_DIAR_DIR="$PWD/models/nemotron-3-diarization"
hf download nvidia/Nemotron-3-Diarization config.json processor_config.json model.safetensors \
  --local-dir "$NEMOTRON_DIAR_DIR"

$bin/lunatic-local diarize "$NEMOTRON_DIAR_DIR" meeting.wav --format json
$bin/lunatic-local diarize "$NEMOTRON_DIAR_DIR" meeting.wav --format rttm > meeting.rttm
```

By default, the activity threshold is 0.5 and a speaker needs five seconds of speech. For short turns, try `--min-speaker-s 1`. Standalone segments can overlap. In a transcript, each recognized word gets one speaker; speech missed by ASR will not appear as a turn.

```bash
asr=./models/nemotron-3.5-asr-streaming-0.6b
$bin/lunatic-local transcribe "$asr" --diarizer "$NEMOTRON_DIAR_DIR" \
  --response-format diarized_json meeting.wav
$bin/lunatic-local serve "$asr" --diarizer "$NEMOTRON_DIAR_DIR" --host 127.0.0.1 --port 18080
```

Use [the transcription API](../../docs/SPEECH.md#speaker-diarisation) with `response_format=diarized_json` or `response_format=verbose_json` and `diarize=true`. Plain requests skip diarization.

## Benchmark and verify

```bash
$bin/perf_diar --model "$NEMOTRON_DIAR_DIR" --wav meeting.wav --warmup 2 --runs 11 --json
```

For parity, generate FP32 probabilities for the **same 16 kHz mono WAV** using the [reference environment](../../tools/diar_reference/README.md). Only this optional check needs Python.

```bash
ref=$(mktemp -d)
python tools/diar_reference/run_reference.py meeting.wav --device cpu --dtype f32 --out "$ref/probs.npz"
python tools/diar_reference/export_raw.py "$ref/probs.npz" "$ref" --check
$bin/perf_diar --model "$NEMOTRON_DIAR_DIR" --wav meeting.wav --warmup 2 --runs 11 --parity "$ref" --json
```

On a 120 s two-speaker clip the warm median fell from **98.99 ms to 75.83 ms** (1,212× to 1,582× real time, 30.5% higher throughput). Both builds agreed with FP32 on 99.98% of speech frames. This excludes load, decoding and transcription. The 10 s run showed no clear gain. See [input details and paired measurements](../../docs/BENCHMARKS.md#nemotron-3-diarization-on-arc-b390). Run `--profile` separately with no other GPU workload; it times additional dispatches.
