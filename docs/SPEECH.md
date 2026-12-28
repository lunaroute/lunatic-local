# Local speech recognition and synthesis

[Back to lunatic-local](../README.md) · [Audio API reference](../AGENTS.md) · [Benchmarks](BENCHMARKS.md)

Use the CLI for one recording, `serve` for an HTTP API, or the [embedded libraries](#embed-speech-in-an-application) to process audio in your own app. Each direct `serve` loads one checkpoint; the examples use different ports so you can run both at once. To share one address across ASR, TTS and other models, use [proxy mode](#serve-asr-and-tts-from-one-address).

## Speech to text

For Cohere Transcribe 2.0, Nemotron 3.5 ASR Streaming, and Whisper Large v3 or Turbo, download the full checkpoint directory with its config, tokenizer, and safetensors. Keep Nemotron's `processor_config.json`. The separate Nemotron 3.5 Transcribe 30B recipes ([Apple Silicon Metal](../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-apple-silicon.md) · [AMD RDNA 3.5 Vulkan](../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md) · [NVIDIA RTX 3090 CUDA](../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rtx3090.md)) use a pair of GGUF files instead.

```bash
./lunatic-local probe --type asr
./lunatic-local transcribe /path/to/cohere-transcribe-2.0-nano audio.wav --lang en
./lunatic-local serve /path/to/cohere-transcribe-2.0-nano --port 18080
```

In a second terminal, send a recording to the running server:

```bash
curl -fsS http://127.0.0.1:18080/v1/audio/transcriptions \
  -F file=@audio.wav -F response_format=verbose_json
```

For translation into English through `/v1/audio/translations`, use the full Whisper Large v3 checkpoint (not Turbo) or Nemotron 3.5 Transcribe 30B-A4B. See the [Whisper recipes](../recipes/whisper-v3/).

### Silence filtering and Silero VAD

Whisper models run a built-in silence and hallucination-loop gate across CPU, Metal, Vulkan, and CUDA (`no_speech_prob` at `<|startoftranscript|>`, mean token `avg_logprob`, LZ77 `compression_ratio`, and trailing token-repeat early stopping), and emit `no_speech_prob`, `avg_logprob`, and `compression_ratio` on `verbose_json` `segments[0]`. Tune or disable it via `--no-whisper-filter` (or `LUNATIC_WHISPER_NO_FILTER=1`), `--no-speech-threshold <F>` (default `0.6`; `1.0` disables the silence gate), `--logprob-threshold <F>` (default `-1.0`), and `--compression-ratio-threshold <F>` (default `2.4`), or per request via HTTP/JSONL fields (`whisper_filter`, `no_speech_threshold`, `logprob_threshold` / `log_prob_threshold`, `compression_ratio_threshold`).

For always-on microphones or Whisper Large v3 Turbo (whose distilled 4-layer decoder outputs near-zero `no_speech_prob` on silence), add a pure-Rust CPU **Silero VAD v5/v6** pre-filter by placing `ggml-silero-v6.2.0.bin` / `ggml-silero-v5.1.2.bin` (from `ggml-org/whisper-vad`, ~864 KiB, MIT) or `silero-vad-v5.safetensors` next to the model or binary (or pass `--vad-model <path>` / `LUNATIC_VAD_MODEL`):

```bash
./lunatic-local serve /path/to/whisper-large-v3 \
  --vad-model /path/to/ggml-silero-v6.2.0.bin \
  --vad-threshold 0.5 --vad-min-speech-ms 100 --vad-min-silence-ms 500 --vad-pad-ms 400
```

- **Defaults:** auto-discovered Silero weights default **on** for Whisper (pass `--no-vad` to turn off by default) and **opt-in** for Cohere / Nemotron (`--vad`, `--vad-model`, or per-request HTTP `vad_filter=true`).
- **Lock-free multi-mic gating:** HTTP requests run Silero VAD in parallel on CPU *before* taking the ASR engine lock, returning `{"text":""}` immediately on quiet chunks without touching the GPU, and remapping speech word timestamps back onto the original clip timeline.
- **Per-request overrides:** `/v1/audio/transcriptions`, `/v1/audio/translations`, and `--stdin-jsonl` accept `vad_filter`, `vad_threshold`, `vad_min_speech_ms`, `vad_min_silence_ms`, and `vad_pad_ms` (all flags also work in `proxy` YAML `models.<id>.args`).

### Nemotron 3.5 Transcribe 30B-A4B

`nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` is a 63-layer Parallel Expert Encoder plus a 52-layer hybrid `nemotron_h_moe` LLM. It uses NVIDIA's official GGUF pair (`...-Encoder-F16.gguf` and `...-IQ4_NL.gguf`, about 20 GB) instead of a Hugging Face safetensors directory. It runs on Apple Silicon Metal (`32+ GiB` unified memory), Linux Intel Arc XMX and AMD RDNA 3/3.5 Vulkan (~20.9 GiB GPU-resident with MTP), and NVIDIA CUDA, transcribes 40 languages, and translates speech to English through `/v1/audio/translations`. Inline MTP speculative decoding is enabled by default on Metal and Vulkan (`NEMOTRON_MTP=0` disables it; see the recipes for tuning). See the [Apple Silicon Metal recipe](../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-apple-silicon.md), [Intel Arc B390 Vulkan recipe](../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-intel-arc.md), [AMD RDNA 3.5 Vulkan recipe](../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rdna35.md), and [NVIDIA RTX 3090 CUDA recipe](../recipes/nemotron-3.5-transcribe/nemotron-3.5-transcribe-rtx3090.md):

```bash
./lunatic-local transcribe /path/to/nemotron-3.5-transcribe-30b-a4b audio.wav --lang en
./lunatic-local transcribe /path/to/nemotron-3.5-transcribe-30b-a4b german.wav --lang en --task translate
./lunatic-local serve /path/to/nemotron-3.5-transcribe-30b-a4b --port 18080
```

On Radeon 890M this transcribes a 10 s English FLEURS clip in 1.1 s (9.0× real time) and 25.7 s in 2.0 s (12.8×); the 28-clip FLEURS sweep runs at 9.6× pooled. On Intel Arc B390 (`Xe3` XMX Vulkan) the same 10 s clip takes `1.10 s` (`9.1×`), 25.7 s `2.14 s` (`12.0×`), and the 28-clip FLEURS sweep runs at `9.8×` pooled (`50.01 s`). GPU transcription currently supports Apple Silicon Metal (`32+ GiB` UMA; op and full-PEE parity verified on M4, real-checkpoint Mac throughput unmeasured), Intel Arc XMX and AMD RDNA 3/3.5 Wave32 WMMA (Linux Vulkan), and CUDA.

### Speaker diarisation

**Nemotron-3-Diarization** ([Apple Silicon Metal recipe](../recipes/nemotron-3-diarization/nemotron-3-diarization-apple-silicon.md) · [AMD RDNA 3.5 Vulkan recipe](../recipes/nemotron-3-diarization/nemotron-3-diarization-rdna35.md) · [Intel Arc Vulkan recipe](../recipes/nemotron-3-diarization/nemotron-3-diarization-arc-b390.md) · [NVIDIA Ampere CUDA recipe](../recipes/nemotron-3-diarization/nemotron-3-diarization-rtx3090.md) · [NVIDIA Blackwell CUDA recipe](../recipes/nemotron-3-diarization/nemotron-3-diarization-blackwell.md) · [NVIDIA DGX Spark recipe](../recipes/nemotron-3-diarization/nemotron-3-diarization-dgx-spark.md)) labels who spoke when, up to 8 speakers, over whole recordings. It runs on Apple Silicon Metal, AMD RDNA 3/3.5 WMMA Vulkan and Intel Arc XMX Vulkan (device 0), and NVIDIA CUDA (`RTX 3090` Ampere, `RTX 4090` Ada; `RTX PRO 6000`, `RTX 5090`, `RTX 5060 Ti` Blackwell; DGX Spark `GB10` / `N1X`) and does not transcribe. Use it on its own (pass `--device <N>` on multi-GPU CUDA hosts), or load it beside Cohere Transcribe 2.0 or Nemotron 3.5 ASR to give each word a speaker:

```bash
./lunatic-local diarize /path/to/nemotron-3-diarization meeting.wav --format rttm
./lunatic-local transcribe /path/to/cohere-transcribe-2.0 --diarizer /path/to/nemotron-3-diarization \
  --response-format diarized_json meeting.wav
./lunatic-local serve /path/to/cohere-transcribe-2.0 --diarizer /path/to/nemotron-3-diarization --port 18080
curl -fsS http://127.0.0.1:18080/v1/audio/transcriptions \
  -F file=@meeting.wav -F response_format=diarized_json   # or response_format=verbose_json -F diarize=true
```

### Speaker voice ID (SpeechBrain ECAPA-TDNN)

Voice ID extracts 192-dimensional SpeechBrain ECAPA-TDNN speaker embeddings and matches caller-supplied candidate profiles entirely on **CPU**, with no database, auth layer, Python runtime or extra crates. Use a `ecapa_tdnn_speaker` checkpoint directory exported from the pinned `speechbrain/spkrec-ecapa-voxceleb` revision by [`tools/voice_id_reference/export_ecapa.py`](../tools/voice_id_reference/export_ecapa.py). Candidate schema, limits, proxy configuration, calibration and measured CPU numbers: [recipes/voice-id/README.md](../recipes/voice-id/README.md).

```bash
./lunatic-local embed-voice models/ecapa-tdnn-voxceleb clip16k.wav --json
./lunatic-local identify-voice models/ecapa-tdnn-voxceleb clip16k.wav \
  --candidates candidates.json --threshold 0.5 --margin 0.1 --json
./lunatic-local serve models/ecapa-tdnn-voxceleb --port 18082
curl -fsS http://127.0.0.1:18082/v1/audio/embeddings -F file=@clip16k.wav
curl -fsS http://127.0.0.1:18082/v1/audio/voiceprints/identify \
  -F file=@clip16k.wav -F "candidates=$(cat candidates.json)" \
  -F accept_threshold=0.5 -F ambiguity_margin=0.1
```

`embed-voice` accepts 16 kHz mono clips with at least 500 ms of measured speech and returns `model_key`, `dimension`, `embedding`, `duration_ms` and `speech_ms`. `serve <spk_dir>` exposes `POST /v1/audio/embeddings` and `POST /v1/audio/voiceprints/identify` (32 MiB body cap), plus `GET /v1/models` reporting `surfaces: ["audio/embeddings"]` and `capabilities.voice_id`.

Attach it to diarised speech with `--speaker-model <spk_dir>` alongside `--diarizer <diar_dir>` on `serve`, `transcribe` (with `--response-format diarized_json` or `verbose_json`) and `diarize --format json`:

```bash
./lunatic-local transcribe models/cohere-transcribe-2.0-nano --diarizer models/Nemotron-3-Diarization \
  --speaker-model models/ecapa-tdnn-voxceleb --response-format diarized_json \
  --identify-speakers --candidates candidates.json --threshold 0.5 --margin 0.1 meeting.wav
./lunatic-local diarize models/Nemotron-3-Diarization meeting.wav --format json \
  --speaker-model models/ecapa-tdnn-voxceleb --identify-speakers --candidates candidates.json \
  --accept-threshold 0.5 --margin 0.1 --return-speaker-embeddings
```

Responses gain `speaker_identities` (`matched` / `unknown` / `ambiguous` / `insufficient_audio`, with `voiceprint_id` / `name` only on `matched`) and, with `--return-speaker-embeddings` or `return_speaker_embeddings=true`, `speaker_embeddings`. On `diarize`, `--threshold` stays the diariser's speaker threshold and `--accept-threshold` is Voice ID's; on `transcribe`, `--threshold` and `--margin` are Voice ID's overrides. HTTP transcription requests use the multipart/query fields `identify_speakers`, `return_speaker_embeddings`, `candidates`, `accept_threshold`, `ambiguity_margin` and `min_speech_ms`, and need a diarised response format. Without `--speaker-model`, every request keeps its existing schema and pays zero Voice ID compute.

**Fail closed while uncalibrated:** embedding extraction works unconditionally, while `identify-voice`, `identify_speakers=true` and `POST /v1/audio/voiceprints/identify` return `400 model_uncalibrated` until `config.json` carries a calibrated `operating_point` or the caller passes both `accept_threshold` and `ambiguity_margin`. The pinned export currently has no `operating_point`: Milestone D calibration with `tools/voice_id_reference/eval_voice_id.py` on LibriSpeech and VoxConverse/AMI is still pending (see [the calibration steps](../recipes/voice-id/README.md#6-calibration-milestone-d--pending-external-datasets)). Single-clip VAD is measurement-only: `speech_ms` changes with `--vad-model`, the embedding does not.

### CPU-only transcription

Cohere Transcribe 2.0 (Nano and Full) and OpenAI Whisper Large v3 / Large v3 Turbo run on x86-64 without a GPU. Add `--device cpu` to `transcribe` or `serve` to select the CPU explicitly (or omit `--device` on a host with no ASR-capable GPU for automatic CPU fallback). For a CPU-only build, run these commands from the repository root:

```bash
cargo build --release --locked --no-default-features --features cpu --bin lunatic-local
./target/release/lunatic-local catalog --hardware x86-cpu --type asr
./target/release/lunatic-local transcribe /path/to/cohere-transcribe-2.0-nano audio.wav \
  --lang en --device cpu --quant q4_1
./target/release/lunatic-local transcribe /path/to/whisper-large-v3 audio.wav \
  --lang en --device cpu --quant q4_1
```

The runtime selects AVX-512 (including 512-bit AVX-512 VNNI), AVX2 (+ AVX-VNNI / AVX-VNNI-INT8), or scalar kernels. The [Cohere CPU guide](../recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md) and [Whisper CPU guide](../recipes/whisper-v3/whisper-v3-cpu.md) cover VNNI, `WHISPER_DYNAMIC=1`, thread counts, quantization, and measured speed and accuracy.

## Text to speech

Use a standard Qwen3-TTS-12Hz 0.6B or 1.7B checkpoint directory (BF16, F16, or F32 safetensors). **CustomVoice** uses preset speakers; the 1.7B version also accepts style instructions. **Base** uses a reference WAV. Use a voice you have permission to reproduce.

GPU synthesis runs natively on **Apple Silicon Metal** (macOS), **32-lane Vulkan** (Linux — AMD RDNA 3/3.5 Wave32 such as Radeon 890M / Strix Halo / RDNA dGPUs, and Intel Arc Xe2/Xe3 such as Arc B390 through ANV `subgroupSizeControl`; see the [AMD recipe](../recipes/qwen3-tts-12hz/qwen3-tts-12hz-rdna35.md) and the [Intel Arc recipe](../recipes/qwen3-tts-12hz/qwen3-tts-12hz-arc-b390.md)) and **NVIDIA CUDA** (Linux — `sm_86` RTX 3090, `sm_89` RTX 4090 running the `sm_86` cubin, `sm_120a` Blackwell, `sm_121a` DGX Spark/N1X; see the [RTX 3090 recipe](../recipes/qwen3-tts-12hz/qwen3-tts-12hz-rtx3090.md)). Add `--cpu` to `speak` or `serve` to use the pure-Rust FP32 reference implementation instead.

```bash
./lunatic-local probe --type tts
./lunatic-local speak /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice "Welcome to LunaRoute." \
  --voice ryan --lang english --out welcome.wav
./lunatic-local speak /path/to/Qwen3-TTS-12Hz-1.7B-Base "Hello from my local model." \
  --ref-audio ref.wav --lang english --out speech.wav
./lunatic-local serve /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice --port 18081
```

From a second terminal, request a 24 kHz WAV:

```bash
curl -fsS http://127.0.0.1:18081/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello from lunatic-local.","voice":"ryan","language":"english","response_format":"wav"}' \
  --output welcome-http.wav
```

For streaming, request `"stream": true` with `"response_format": "pcm"` instead of WAV. See the [speech API examples](../AGENTS.md#36-openai-text-to-speech-post-v1audiospeech) for streaming and reference audio. For a persistent CLI worker, use `--stdin-jsonl`.

**Caramel-2 (Apple Silicon Metal, 48 kHz):** `lunatic-local speak` and `serve` also run Cloudy's 1.1B flow-matching TTS (`naklecha/caramel-2`) natively on Apple Silicon Metal (zero-copy BF16 safetensors, two voices `caramel-2-female`/`caramel-2-male`, six tones via `--tone`, best-of-N candidate scoring via `--best-of`, −16 LUFS mastering, and native Metal vocoder). See the [Caramel-2 Apple Silicon recipe](../recipes/caramel-2/caramel-2-apple-silicon.md).

## Serve ASR and TTS from one address

Use [`lunatic-local proxy`](../AGENTS.md#6-proxy-mode-lunatic-local-proxy) to put transcription, translation, speech and text models behind one base URL. Create `models.yaml` in the directory above `./models/`; relative paths resolve from the YAML file's directory:

```yaml
host: 127.0.0.1
port: 8080
models:
  cohere:
    path: ./models/cohere-transcribe-2.0-nano
  tts:
    path: ./models/Qwen3-TTS-12Hz-0.6B-CustomVoice
    args: ["--cpu"]   # omit on Apple Silicon Metal
  voice-id:
    path: ./models/ecapa-tdnn-voxceleb   # standalone Voice ID HTTP server

groups:
  audio:
    models: [cohere, tts]
    diarizer:         # optional; omit without a Nemotron-3-Diarization checkpoint
      path: ./models/Nemotron-3-Diarization
      attach_to: [cohere]
    speaker_model:    # optional Voice ID attribution; needs `diarizer:` on the same group
      path: ./models/ecapa-tdnn-voxceleb
      attach_to: [cohere]
  voice:
    models: [voice-id]
```

```bash
./lunatic-local proxy models.yaml --check   # validates paths, flags and diarizer eligibility
./lunatic-local proxy models.yaml
```

`GET /v1/models` reports every configured ID without starting a model. While cold, entries have `status.value: "unloaded"`, and each ASR entry shows `capabilities.audio_diarization` (`{"supported":true}` or `{"supported":false,"reason":"..."}`). The first audio request starts the whole `audio` group, so all its members must fit in memory together. Select the model explicitly:

```bash
curl -fsS http://127.0.0.1:8080/v1/models

curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav -F model=cohere -F response_format=verbose_json

curl -fsS http://127.0.0.1:8080/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"model":"tts","input":"Hello from lunatic-local.","voice":"ryan","language":"english","response_format":"wav"}' \
  --output welcome-http.wav
```

For speaker labels, first check `GET /v1/models`: only when `capabilities.audio_diarization.supported` is `true` for `cohere`, change its transcription request to `-F response_format=diarized_json` (or `verbose_json` with `-F diarize=true`). Otherwise that request returns `400` before loading a group. With a group `speaker_model:` attached, the same check applies to `capabilities.voice_id` (`{"supported":true,"model_key":...,"dimension":192,"calibrated":false}`), and diarised transcriptions can add `-F identify_speakers=true -F "candidates=$(cat candidates.json)"`; the standalone `voice-id` model serves `POST /v1/audio/embeddings` and `POST /v1/audio/voiceprints/identify` (`32 MiB` cap, validated before any group switch). `--check` reports `speaker_model` attachments and copy counts too.

`--check` reports diarizer attachments and copy counts without loading weights or binding the port. Proxy auto-attachment is validated on Apple Silicon Metal, AMD RDNA 3/3.5 and Intel Arc Vulkan (device 0), and NVIDIA Ampere/Ada `sm_86`/`sm_89`, Blackwell `sm_120a` and DGX Spark `sm_121a` (following `--device` and `LUNATIC_CUDA_DEVICE`). On a CPU-only host (or `--device cpu`) the diarizer is skipped (`"reason":"unsupported_backend"`) and ordinary ASR still works. Set inherited variables such as `LUNATIC_CUDA_DEVICE` in the parent shell before both `--check` and startup; there is no YAML environment field.

## Embed speech in an application

Use `lunatic-asr` or `lunatic-tts` without the HTTP server. Add the dependency you need to `Cargo.toml`. These examples select Apple Silicon Metal:

```toml
[dependencies]
lunatic-asr = { git = "https://github.com/lunaroute/lunatic-local", tag = "v0.6.1", default-features = false, features = ["metal"] }
lunatic-tts = { git = "https://github.com/lunaroute/lunatic-local", tag = "v0.6.1", default-features = false, features = ["metal"] }
```

On Linux, select `"vulkan"` or `"cuda"` for GPU transcription (ASR), and `"vulkan"` or `"cuda"` for GPU TTS. For a CPU-only dependency, omit the `features` array, keep `default-features = false`, and use `AsrEngine::load_cpu(model_dir, None)` for Cohere or Whisper, or `TtsEngine::load_cpu(model_dir)` for synthesis.

### Stream a transcript

Pass 16 kHz mono samples. `push_pcm` reports committed text, a tentative tail, and word timestamps. `finalize` flushes the remaining audio.

```rust
use lunatic_asr::{AsrEngine, StreamConfig};
use std::{error::Error, path::Path};

fn transcribe(model_dir: &Path, pcm: &[f32]) -> Result<String, Box<dyn Error>> {
    let mut engine = AsrEngine::load(model_dir, None, None)?;
    let mut stream = engine.stream(StreamConfig::default());
    for chunk in pcm.chunks(16_000) {
        let update = stream.push_pcm(chunk)?;
        println!("{}{}", update.committed, update.partial);
    }
    Ok(stream.finalize()?.committed)
}
```

### Extract and match speaker embeddings

`lunatic-asr` exposes the SpeechBrain ECAPA-TDNN engine and open-set matcher without pulling in any database or HTTP server (`SpeakerEmbeddingEngine::load` runs the native CUDA engine when the `cuda` feature and a GPU are available — RTX 3090: 23 ms per 30 s clip, 700x the CPU engine, same embeddings to `cosine 1.0`; `load_cpu` keeps the pure-CPU path):

```rust
use lunatic_asr::voice_id::{
    resolve_operating_point, validate_candidates_json, MatchOverrides, SpeakerEmbeddingEngine,
    SpeakerRecognizer,
};
use std::{error::Error, path::Path};

fn identify(spk_dir: &Path, pcm_16k: &[f32], candidates_json: &str) -> Result<(), Box<dyn Error>> {
    let engine = SpeakerEmbeddingEngine::load(spk_dir)?;
    let info = engine.info();
    let op = resolve_operating_point(
        info.operating_point.as_ref(),
        &MatchOverrides { accept_threshold: Some(0.5), ambiguity_margin: Some(0.1), min_speech_ms: None },
    )?;
    let candidates = validate_candidates_json(candidates_json, &info.model_key, info.dimension)?;
    let emb = engine.embed_pcm(pcm_16k, 16_000, None)?;
    let res = SpeakerRecognizer::match_embedding(&emb, &candidates, &op)?;
    println!("status={} id={:?}", res.outcome.as_str(), res.voiceprint_id);
    Ok(())
}
```

### Synthesize with a reference voice

Load a Base checkpoint. The speaker embedding can be reused for more sentences without reprocessing the recording.

```rust
use lunatic_tts::{encode_wav_pcm16_24k, prepare_reference_wav_24k, SynthesizeOptions, TtsEngine};
use std::{error::Error, path::Path};

fn speak(model_dir: &Path, reference: &[u8]) -> Result<Vec<u8>, Box<dyn Error>> {
    let mut engine = TtsEngine::load(model_dir, Some("q8_0"), None)?;
    let (audio, _) = prepare_reference_wav_24k(reference)?;
    let speaker = engine.encode_speaker(&audio)?;
    let (pcm, _) = engine.synthesize("Hello from lunatic-local.", &SynthesizeOptions {
        language: "english",
        speaker: Some(&speaker),
        ..Default::default()
    })?;
    Ok(encode_wav_pcm16_24k(&pcm))
}
```
