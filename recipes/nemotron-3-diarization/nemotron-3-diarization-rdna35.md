# Nemotron-3-Diarization on AMD RDNA 3.5 (Radeon 890M / Strix)

Run whole-recording speaker diarization on Linux Vulkan with AMD RDNA 3/3.5 Wave32 WMMA. The F16 model labels up to eight speakers in order of first appearance and does not produce text. For speaker-labelled words, load it alongside Cohere Transcribe 2.0 or Nemotron 3.5 ASR (see [docs/SPEECH.md](../../docs/SPEECH.md)). Whisper and live streaming are not supported for diarization.

## Build and check the device

```bash
cargo build --release --locked --bin lunatic-local --bin perf_diar
bin=./target/release
$bin/lunatic-local probe --type asr --json
```

Check that Vulkan device 0 is the AMD RDNA GPU (`matched_target.id` is `amd-rdna-apu` or `amd-rdna-dgpu`, `gpus[0].supports_asr: true`) and that `models.asr[]` lists `nemotron-3-diarization` with `runnable: true`, `transcribes: false` and `quant: "f16"`. The diarizer needs a cooperative matrix 16×16×16 F16 tile and subgroup size control (`supports_asr`), so devices without WMMA ASR do not list it. The static catalog alone does not confirm driver support. The diarizer has no CPU fallback.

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

Use [the transcription API](../../docs/SPEECH.md#speaker-diarisation) with `response_format=diarized_json` or `response_format=verbose_json` and `diarize=true`. Plain requests skip diarization. On Vulkan `--device` accepts only device 0.

## Benchmark and verify

```bash
$bin/perf_diar --model "$NEMOTRON_DIAR_DIR" --wav meeting.wav --warmup 1 --runs 5 --json
```

For parity, generate FP32 probabilities for the **same 16 kHz mono WAV** using the [reference environment](../../tools/diar_reference/README.md). Only this optional check needs Python.

```bash
ref=$(mktemp -d)
python tools/diar_reference/run_reference.py meeting.wav --device cpu --dtype f32 --out "$ref/probs.npz"
python tools/diar_reference/export_raw.py "$ref/probs.npz" "$ref" --check
$bin/perf_diar --model "$NEMOTRON_DIAR_DIR" --wav meeting.wav --warmup 1 --runs 5 --parity "$ref" --json
```

On this Ryzen AI 9 HX 370 / Radeon 890M host (60.4 GiB UMA, RADV `STRIX1`), a 600 s clip (23 steps) ran in a warm median of **780.0 ms (769× real time; 767–782 ms across invocations, 759.4 ms in the encoder steps)**, including log-mel and embedding, excluding model load and WAV decode. A 120 s clip (5 steps) took 169.6 ms (707× RT; 166–171 ms across invocations) and frame agreement with the FP32 Transformers reference was **1.00000** (600 s clip: 0.99898; bound 0.98). A 10 s single-speaker clip took 19.9 ms (502× RT) with max |Δp| 0.0012, a 22 s two-speaker clip 23.9 ms (921× RT) with max |Δp| 0.0054, and a 27.2 s padded clip 48.6 ms (560× RT) with max |Δp| 0.0021 (bound 0.02 each). Peak memory was 218.9 MiB resident on the GPU at 600 s and 440 MB RSS. These are local test clips, not the Apple benchmark recordings; see [method, tuning steps and profile details](../../docs/BENCHMARKS.md#nemotron-3-diarization-on-amd-rdna-35-radeon-890m).

The RDNA path uses per-role Wave32 WMMA tiles (`64×128` for fc1/fc2/o, `128×128` for qkv, `64×64` on steps under 512 rows) with 256 threads, a swapped grid so N tiles reuse a weight block from L2, single-slice `o_proj`/`fc2`, a fused residual+bias F32 GEMM epilogue (register-cached plain LayerNorm reads `h` once), fused FC1 bias/GELU after F16 rounding, a fused QKV GEMM + head split + RoPE epilogue (no intermediate qkv buffer or `rope_split` pass, bit-identical to the unfused path), out-of-range N-tile skipping, and a dedicated `diar_attn_wmma` FlashAttention with hoisted query tiles, skipped rescaling on unchanged softmax peaks and last-frame key masking. Intel XMX keeps its 128×128 tiles and two split-K slices; Metal keeps its existing dispatches. Run `--profile` separately with no other GPU workload; it times additional dispatches.
