# Stateless Voice ID (`speechbrain-ecapa-voxceleb`, CUDA, Metal, Vulkan or CPU)

`lunatic-local` extracts 192-dimensional SpeechBrain ECAPA-TDNN speaker embeddings and matches callers' inline candidate profiles, with no database, auth layer, Python runtime or extra crates. On an NVIDIA GPU (build with `--features cuda`) the fbank frontend and the ECAPA-TDNN network run as native FP32 CUDA kernels (zero cuBLAS, RTX 3090: ~9 ms per 1.5 s clip, 23 ms per 30 s clip — 700x the CPU engine); on Apple Silicon the same kernels run through Metal (`metal` feature); on Linux through Vulkan on an AMD RDNA or Intel Xe GPU (`gpu`/`vulkan` feature, the default build); on every other host the same math runs on the CPU. All backends return the same embedding for one `model_key` (`cosine 1.0`), so candidate profiles enrolled on one backend match on the other. Every request is stateless: callers either read the returned embedding or pass candidate embeddings inline for server-side open-set matching.

- **Standalone Voice ID** (`serve <spk_dir>`, CUDA / Metal / Vulkan / CPU build): `POST /v1/audio/embeddings` returns an embedding; `POST /v1/audio/voiceprints/identify` matches a clip against inline `candidates`.
- **Diarized speaker attribution**: `serve <asr_dir> --diarizer <diar_dir> --speaker-model <spk_dir>`, `transcribe --diarizer ... --speaker-model ...`, and `diarize <diar_dir> <audio> --format json --speaker-model <spk_dir>` identify or return embeddings for each diarised speaker (`A`, `B`, ...).
- **Zero drift:** without `--speaker-model`, existing speech and `proxy` requests are byte-identical and pay zero Voice ID compute.

Checkpoint, similarity math and calibration target: [design spec](../../docs/superpowers/specs/2026-12-25-voice-id-design.md). Benchmark numbers: [docs/BENCHMARKS.md](../../docs/BENCHMARKS.md#voice-id-speechbrain-ecapa-tdnn-speaker-embeddings-on-apple-silicon-cpu).

## 1. Export the checkpoint

`tools/voice_id_reference/export_ecapa.py` is an offline exporter (never a runtime dependency; needs Python `torch`, `huggingface_hub`, `safetensors`). It downloads the pinned upstream revision, copies every `embedding_model.ckpt` tensor verbatim plus `mean_var_norm_emb.glob_mean/glob_std` into `model.safetensors`, computes its SHA-256, and writes `config.json`:

```bash
python3 tools/voice_id_reference/export_ecapa.py --out-dir models/ecapa-tdnn-voxceleb
```

Pinned upstream: `speechbrain/spkrec-ecapa-voxceleb` revision `0f99f2d0ebe89ac095bcc5903c4dd8f72b367286`. That export is `model.safetensors` **83,246,892 bytes**, SHA-256 `1e730b868567dc6b6cddb5c842112797ee27cc005d1609f4a6889523b62aa826`, compatibility key `ecapa_tdnn_speaker:v1:192:1e730b868567dc6b` (`<model_type>:v<frontend_version>:<embedding_dim>:<weights_sha256[..16]>`). Every load re-hashes `model.safetensors` against `config.json`'s `weights_sha256` and fails closed on mismatch.

Golden parity fixtures (needs `torch`, `soundfile`, `speechbrain`):

```bash
python3 tools/voice_id_reference/export_ecapa.py \
  --out-dir models/ecapa-tdnn-voxceleb \
  --fixture-wav clip16k.wav --fixture-out /tmp/voice-id-ref
VOICE_ID_REF_DIR=/tmp/voice-id-ref cargo test --release --locked --no-default-features \
  -p model --lib speechbrain_reference_parity -- --ignored --nocapture
```

`clip16k.wav` must already be 16 kHz mono (upstream SpeechBrain does no resampling). The fixtures are `audio.wav`, `fbank.npy` (post sentence norm, `[T, 80]` F32) and `norm_emb.npy` (`[192]` F32).

## 2. CLI

```bash
# Embed one 16 kHz mono clip (needs >= 500 ms measured speech).
./lunatic-local embed-voice models/ecapa-tdnn-voxceleb clip.wav --json
# {"object":"audio.embedding","model_key":"ecapa_tdnn_speaker:v1:192:...","dimension":192,
#  "embedding":[192 floats],"duration_ms":3000,"speech_ms":2600}

# Identify against inline candidates (fails closed while the checkpoint is uncalibrated
# unless BOTH --threshold and --margin are passed).
./lunatic-local identify-voice models/ecapa-tdnn-voxceleb clip.wav \
  --candidates candidates.json --threshold 0.5 --margin 0.1 --json
# {"status":"matched","voiceprint_id":"alex","name":"Alex","speech_ms":2600}

# Standalone HTTP server (CUDA, then Vulkan/Metal, when a GPU is present, else CPU; --device cpu
# forces the CPU engine; optional --vad-model only measures speech_ms).
./lunatic-local serve models/ecapa-tdnn-voxceleb --host 127.0.0.1 --port 18082 --device 0
```

- `embed-voice` prints `<model_key> dim=<N> duration_ms=<MS> speech_ms=<MS>` and the vector JSON array on two lines, or one JSON object with `--json`. Pure silence/too-short audio fails with `insufficient_speech`.
- `identify-voice` prints `matched|unknown|ambiguous|insufficient_audio|unavailable`, `speech_ms` and the matched `voiceprint_id`/`name`, or one JSON object with `--json`. `--vad-model` changes only `speech_ms`; embeddings are identical with or without it.
- `serve` accepts `--host`, `--port`, `--served-model-name`, `--vad-model`. It advertises `/v1/models`, `/models`, `/v1/models/{id}`, `/models/{id}` (including `default`), `/health`, `/v1/audio/embeddings` and `/v1/audio/voiceprints/identify`.
- `--device <N|cpu|auto>` (default `auto`): `embed-voice`, `identify-voice`, `serve <spk_dir>` and `perf_voice_id` use the native CUDA engine on device `N` when built with `--features cuda`, else the native Vulkan (Linux) / Metal (Apple Silicon) engine on a `gpu`/`vulkan`/`metal` build (device `0`, the only GPU device), else the CPU engine; `LUNATIC_CUDA_DEVICE` sets the default CUDA ordinal. `transcribe --speaker-model` follows the ASR `--device`.

Candidate profiles JSON is the same for CLI, HTTP and proxy:

```json
[
  {"id": "alex", "name": "Alex", "model_key": "ecapa_tdnn_speaker:v1:192:1e730b868567dc6b",
   "embeddings": [[192 floats]]}
]
```

Limits (violations return `400 invalid_candidates` or `model_incompatible`): at most **1,000** candidates, **16** embeddings per candidate, **4,096** total embeddings per request, `id`/`name` at most **128 UTF-8 bytes**, unique `id`s, `embeddings` non-empty, matching `model_key` and dimension, every value finite and non-zero-norm. A candidate's score is the cosine against the L2-normalised centroid of its unit embeddings (`-1.0` if they cancel); the highest score wins, `ambiguous` when `top1 - top2 < ambiguity_margin`, `unknown` when `top1 < accept_threshold`.

## 3. HTTP

`POST /v1/audio/embeddings` accepts `multipart/form-data` field `file` (or `audio_file`), a raw body in any format `lunatic-local` decodes (WAV, etc.) with `Content-Type: audio/wav`, or 16 kHz mono PCM (`audio/pcm`, signed 16-bit LE; add `f32` to the Content-Type for f32le). Body cap: **32 MiB** (`413 payload_too_large`).

```bash
curl -fsS http://127.0.0.1:18082/v1/audio/embeddings -F file=@clip.wav
# {"object":"audio.embedding","model_key":"...","dimension":192,"embedding":[...],"duration_ms":3000,"speech_ms":2600}
```

`POST /v1/audio/voiceprints/identify` accepts `multipart/form-data` with `file` and `candidates`; optional form fields (or query parameters) `accept_threshold`, `ambiguity_margin`, `min_speech_ms`:

```bash
curl -fsS http://127.0.0.1:18082/v1/audio/voiceprints/identify \
  -F file=@clip.wav -F "candidates=$(cat candidates.json)" \
  -F accept_threshold=0.5 -F ambiguity_margin=0.1
# {"status":"matched","voiceprint_id":"alex","name":"Alex","speech_ms":2600}
```

`status` is one of `matched`, `unknown`, `ambiguous`, `insufficient_audio`, `unavailable`; only `matched` carries `voiceprint_id`/`name`, and all five are `200 OK` results. Errors use `{"error":{"message":"...","code":"..."}}`: `400` (`invalid_request`, `invalid_audio`, `invalid_candidates`, `model_incompatible`, `model_uncalibrated`), `404 model_not_found`, `413 payload_too_large`, `422 insufficient_speech` (clip below 500 ms speech on `/v1/audio/embeddings`), `503` (`model_unavailable`, `capacity_exceeded`).

`GET /v1/models` reports `surfaces: ["audio/embeddings"]`, `endpoints: ["/v1/audio/embeddings", "/v1/audio/voiceprints/identify"]`, `architecture.modality: "audio->embedding"`, `capabilities.audio_embeddings: {supported, model_key, dimension}`, and `capabilities.voice_id: {supported, model_key, dimension, calibrated}`:

```json
{
  "object": "list",
  "data": [{
    "id": "ecapa-tdnn-voxceleb", "object": "model", "type": "model",
    "display_name": "ecapa-tdnn-voxceleb", "owned_by": "lunatic-local", "lifecycle": "active",
    "surfaces": ["audio/embeddings"],
    "endpoints": ["/v1/audio/embeddings", "/v1/audio/voiceprints/identify"],
    "status": {"value": "loaded"},
    "architecture": {"modality": "audio->embedding", "input_modalities": ["audio"], "output_modalities": ["embedding"]},
    "capabilities": {
      "audio_embeddings": {"supported": true, "model_key": "ecapa_tdnn_speaker:v1:192:1e730b868567dc6b", "dimension": 192},
      "voice_id": {"supported": true, "model_key": "ecapa_tdnn_speaker:v1:192:1e730b868567dc6b", "dimension": 192, "calibrated": false},
      "chat": {"supported": false}, "decisions": {"supported": false}
    }
  }],
  "first_id": "ecapa-tdnn-voxceleb", "last_id": "ecapa-tdnn-voxceleb", "has_more": false
}
```

### Diarised attribution

Attach the checkpoint to any diarised output (`serve` or `transcribe`):

```bash
./lunatic-local serve models/cohere-transcribe-2.0-nano \
  --diarizer models/Nemotron-3-Diarization \
  --speaker-model models/ecapa-tdnn-voxceleb --port 18080

curl -fsS http://127.0.0.1:18080/v1/audio/transcriptions \
  -F file=@meeting.wav -F response_format=diarized_json \
  -F 'candidates=[...]' -F identify_speakers=true \
  -F accept_threshold=0.5 -F ambiguity_margin=0.1
```

- Transcription request fields (multipart or query): `identify_speakers=true`, `return_speaker_embeddings=true`, `candidates`, `accept_threshold`, `ambiguity_margin`, `min_speech_ms` (and optionally `min_speaker_s` for the diariser's own per-slot total-speech filter, default `5.0 s`). Voice ID output requires a diarised response (`response_format=diarized_json`, or `verbose_json` with `diarize=true`); otherwise `400 unsupported_output_mode`. Without `--speaker-model` on the server, Voice ID requests return `400 voice_id_disabled`; `candidates` or overrides without `identify_speakers=true` return `400 invalid_request`.
- Responses add top-level `speaker_identities` (`[{"speaker":"A","status":"matched","voiceprint_id":"alex","name":"Alex"}]`) and, with `return_speaker_embeddings=true`, `speaker_embeddings` (`[{"speaker":"A","status":"ok","model_key":"...","dimension":192,"embedding":[...],"speech_ms":4200}]`). `verbose_json` adds `usage.voice_id_ms`; CLI `diarize --format json` adds `timing.voice_id_ms` (`diarized_json` carries only `speaker_identities`/`speaker_embeddings`).
- Defaults when uncalibrated and both thresholds are passed: `min_speech_ms = 1500`, `overlap_threshold = 0.3`. Each final diarised speaker is embedded from its clean non-overlapped frames (`probs[slot] > 0.5` and every other slot `<= overlap_threshold`), capped at the top-confidence 25 s, and a speaker whose clean frames are below the embedding floor (`500 ms` for embeddings alone, or `min_speech_ms` when matching) gets `insufficient_audio`. Note that `min_speaker_s` filters diariser slots by total speech (including overlapped frames) before Voice ID runs, so lowering `min_speaker_s` retains brief speakers in the transcript even if their clean non-overlapped speech is too short to embed. Two diarised speakers that claim the same candidate keep the best only when it beats the runner-up by `ambiguity_margin`; otherwise both become `ambiguous`.
- `GET /v1/models` on the ASR server keeps existing `surfaces`/`endpoints` and adds `capabilities.voice_id` (`supported: true, model_key, dimension, calibrated`, or `supported: false, reason` in `not_configured` / `not_selected` / `estimated_word_timestamps` / `unsupported_backend` / `unvalidated_device`).

`diarize` CLI: `--speaker-model` requires `--format json`, `--identify-speakers` requires `--candidates`, overrides require `--identify-speakers`, and `--speaker-model` needs `--identify-speakers` or `--return-speaker-embeddings`. **`--threshold` stays the diariser's speaker threshold; Voice ID's threshold is `--accept-threshold`** (`--margin` = `ambiguity_margin`, `--min-speech-ms` = `min_speech_ms`):

```bash
./lunatic-local diarize models/Nemotron-3-Diarization meeting.wav --format json \
  --speaker-model models/ecapa-tdnn-voxceleb \
  --identify-speakers --candidates candidates.json \
  --accept-threshold 0.5 --margin 0.1 --min-speech-ms 1500 \
  --return-speaker-embeddings > meeting.json
```

`transcribe` uses `--threshold` (not `--accept-threshold`) for Voice ID's `accept_threshold`, and requires `--response-format diarized_json` or `verbose_json`; `--stdin-jsonl` is refused with Voice ID flags.

## 4. NVIDIA GPUs (RTX 3090 and other CUDA devices)

Build with the CUDA feature; nothing else changes on the request side.

```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_voice_id
./target/release/perf_voice_id --model models/ecapa-tdnn-voxceleb --wav clip16k.wav --runs 5 --warmup 1   # backend=cuda
./target/release/perf_voice_id --model models/ecapa-tdnn-voxceleb --wav clip16k.wav --runs 3 --warmup 1 --device cpu
```

Measured on one RTX 3090 (`sm_86`, CUDA 13.5) against the CPU engine on the same host (AMD EPYC 7262, 8 cores):

| clip | CPU engine | CUDA engine | speed-up |
|---:|---:|---:|---:|
| 1.5 s | 603 ms | **9.0 ms** | 67x |
| 5 s | 1.9 s | **10.5 ms** | 179x |
| 15 s | 7.2 s | **15.3 ms** | 471x |
| 30 s | 16.1 s | **23 ms** | 700x |
| 45 s | 20.9 s | **41 ms** | 507x |

The GPU embedding matches the CPU embedding to `cosine 1.00000000` in FP32 (`LUNATIC_VOICE_ID_FP32=1`, max `|diff|` `<= 7.6e-6`) and `cosine >= 0.9999987` (`max |diff| <= 3.3e-4`) with default TF32 Tensor Cores (`vi_gemm_tf32_{32x32,64x64,128x128}`), so identification thresholds and enrolled candidate profiles carry over unchanged. Device memory dropped to **230.3 MiB** via algebraic ASP global-context factorization; concurrent HTTP requests serialize safely via an interior lock (`301.2 req/s` across 8 clients, `0.0` diff); the diarised attribution path (`--speaker-model`) embeds each diarised speaker with the same engine.

Measured on **1× RTX 4090 (`sm_89` running `sm_86` cubin, EPYC 7742 host)** (`perf_voice_id --runs 7 --warmup 2 --profile`):

| clip | RTX 4090 baseline (FP32 SIMT) | **RTX 4090 optimized (TF32 + Graphs)** | **RTFx** | speedup |
|---|---:|---:|---:|---:|
| 1.5 s | 6.3 ms | **1.2 ms** | **1,286×** | **5.25×** |
| 5 s | 6.8 ms | **1.8 ms** | **2,776×** | **3.78×** |
| 15 s | 9.4 ms | **3.3 ms** (`2.81 ms` GPU) | **4,545×** | **2.85×** |
| 30 s | 13.5 ms | **4.9 ms** (`3.84 ms` GPU) | **6,070×** | **2.76×** |
| 45 s | 26.2 ms | **9.9 ms** | **4,533×** | **2.65×** |
| Diarised 7 speakers (`97.6 s`) | 53.0 ms `voice_id_ms` | **16.8–18.0 ms** `voice_id_ms` | — | **3.0×** |

Optional overrides: `--profile` on `perf_voice_id` prints per-stage CUDA timings; `LUNATIC_VOICE_ID_FP32=1` forces FP32 SIMT GEMM (`cosine 1.00000000`, `7.3 ms` @ 30 s on 4090); `LUNATIC_VOICE_ID_NO_GRAPH=1` disables per-`T` LRU CUDA Graph capture.

## 4b. AMD RDNA 3/3.5 Vulkan (Radeon 890M, Strix Point) and other Linux Vulkan GPUs

The default Linux build (`--features vulkan`, or `gpu`) runs the same FP32 kernels through Vulkan: `SpeakerEmbeddingEngine::load` picks CUDA, then Vulkan, then the CPU engine, so nothing changes on the request side and `--device cpu` still forces the CPU engine (`--device 0` is the only Vulkan ordinal).

```bash
cargo build --release --locked --bin lunatic-local --bin perf_voice_id
./target/release/perf_voice_id --model models/ecapa-tdnn-voxceleb --wav clip16k.wav --runs 3 --warmup 1      # backend=vulkan
./target/release/lunatic-local embed-voice models/ecapa-tdnn-voxceleb clip16k.wav --device 0 --json
```

Measured on **AMD Ryzen AI 9 HX 370 / Radeon 890M (RADV STRIX1)** on the **real pinned `speechbrain/spkrec-ecapa-voxceleb` export** (`233` tensors, `80 MiB`, `268.6 MiB` GPU arena, cold load `139.6–170.1 ms`):
- **`ecapa_vk_matches_cpu_and_latency_on_real_checkpoint`** (real weights, Vulkan vs Zen 5 CPU): **9.0 ms** (1 s, `111× RT`, `25×` CPU), **15.4 ms** (5 s, `325× RT`, `62×` CPU), **36.6 ms** (15 s, `410× RT`, `80×` CPU), **67.9 ms** (30 s, `442× RT`, `89×` CPU), **110.9 ms** (45 s, `406× RT`, `79×` CPU) — **`cosine = 1.00000000`** vs CPU on every duration, all 23 layer taps `max_abs <= 1.91e-4`.
- **`perf_voice_id` on 11.00 s `jfk.wav`**: Vulkan **`29.6 ms`** median (**`371.3× RT`**, `397.9 MB` RSS, `1,000`-candidate gallery `0.60 ms`) vs Zen 5 CPU **`2,161.0 ms`** (`5.1× RT`, `73×` slower).
- **Full Strix Point triple stack (`serve models/tinyasr --diarizer models/nemotron-3-diarization --speaker-model models/ecapa-tdnn-voxceleb`)**: 22.84 s 2-speaker clip (`verbose_json`, `diarize=true`, `identify_speakers=true`, `return_speaker_embeddings=true`, `accept_threshold=0.35`, `ambiguity_margin=0.05`) completed in **`276.4 ms` wall (`82.6× RT` end-to-end)**: TinyASR CPU `194.0 ms`, Vulkan diarizer `27.4 ms`, Vulkan Voice ID `45.9 ms`, matching both speakers (`A -> jfk`, `B -> caller_en`) and returning both 192-d embeddings.

The engine is GEMM-bound at ~2 TFLOPS FP32 on this part.

**Intel Arc Xe3 Vulkan (Arc B390 / Panther Lake, ANV, 16-core Core Ultra X7 358H) — measured:** the same shaders run unchanged (`backend=vulkan`, `268.6 MiB` GPU arena, cold load `207–241 ms`, `363–380 MB` peak RSS; all synthetic + real-checkpoint tests in `voice_id_vk.rs` pass). Real pinned export (`speechbrain/spkrec-ecapa-voxceleb` @ `0f99f2d0…`, `233` tensors, `model_key ecapa_tdnn_speaker:v1:192:e980bb75f097ab8e`; `--device cpu` = this host's x86 CPU):

| clip | **Arc B390 Vulkan** (`perf_voice_id` median) | **RTFx** | x86 CPU (`--device cpu`) | Speedup vs CPU | Cosine vs CPU |
|---:|---:|---:|---:|---:|---:|
| 1 s | **6.5 ms** | 153× | ~270 ms | ~40× | `1.00000000` |
| 1.5 s | **9.1 ms** | 165× | 333–340 ms | 37× | `1.00000000` |
| 5 s | **12.6 ms** | 397× | 1,481–1,494 ms | ~118× | `1.00000000` |
| 11 s `jfk.wav` (`363 MB` RSS, 1,000-candidate gallery `0.52 ms`) | **20.2 ms** | 543× | 3,296 ms | 163× | `1.00000000` |
| 15 s | **27.2 ms** | 551× | 4,843–4,952 ms | ~180× | `1.00000000` |
| 30 s | **52.1 ms** | 576× | 10,941–11,049 ms | ~211× | `1.00000000` |
| 45 s (two 15 s windows) | **67.5 ms** | 548× | 14,449–14,621 ms | ~215× | `1.00000000` |

**Intel uses the 64-row GEMM tile** (`vi_gemm_tile`: vendor id `0x8086` → `64×64` = 32 FP32 accumulators per thread, the same reason Metal's native shader uses 8×4): the default `128×64` tile has 16×4 = 64 accumulators per thread and spills on Intel Xe's 128-GRF register file — 30 s network `609 ms → 45 ms` (13.4×), 1 s `39 → 7.6 ms`. With it the Arc matches or beats the Radeon 890M (`29.6 ms` jfk, `67.9 ms` @ 30 s). Worst layer tap `fc` `max_abs 1.77e-4` (Radeon `<= 1.91e-4`), all other taps `<= 1.1e-4`, embedding `cosine 1.00000000` at every duration. HTTP warm `/v1/audio/embeddings`: 1.5 s `7.5 ms`, 5 s `17 ms`, 11 s `34 ms`, 15 s `43 ms`, 30 s `84 ms`; `/v1/audio/voiceprints/identify` matched `(jfk)` with thresholds and `400 model_uncalibrated` without; triple stack (`serve models/tinyasr --diarizer models/nemotron-3-diarization --speaker-model <spk_dir>`) `diarized_json + identify_speakers=true + return_speaker_embeddings=true` on `jfk.wav`: `0.16–0.22 s` wall, `speaker_identities [{speaker A, matched, jfk}]` + 192-d embedding. Stage profile (`ecapa_vk_stage_profile`): 30 s `fbank 15.1 ms / net 45.3 ms`.

## 5. Proxy

Put a standalone speaker checkpoint in `models:` (no `ctx`) to serve `/v1/audio/embeddings` and `/v1/audio/voiceprints/identify`, and attach `speaker_model:` to a group whose ASR model already has a `diarizer:`:

```yaml
models:
  cohere:
    path: ./models/cohere-transcribe-2.0-nano
  voice-id:
    path: ./models/ecapa-tdnn-voxceleb
groups:
  audio:
    models: [cohere]
    diarizer:
      path: ./models/Nemotron-3-Diarization
      attach_to: [cohere]
    speaker_model:
      path: ./models/ecapa-tdnn-voxceleb
      attach_to: [cohere]      # optional; defaults to the group's diarizer-eligible ASR models
  voice:
    models: [voice-id]
```

- `speaker_model:` requires `diarizer:` on the same group; `attach_to` may only narrow that group's diarizer-eligible ASR models. `--check` prints the resolved `speaker_model` attachments and `speaker_model copies: N` without loading weights.
- The standalone `voice-id` model is advertised with `surfaces: ["audio/embeddings"]` and `capabilities.voice_id`, mismatched routes return `400` (an ASR model with a speaker_model attached is not a speaker server), and diarised transcript requests use the ASR model ID on `/v1/audio/transcriptions`.
- `/v1/audio/embeddings` (multipart or raw audio) and `/v1/audio/voiceprints/identify` (multipart, `file` + `candidates` + optional thresholds) have the **32 MiB** cap; all candidates, calibration and overrides are validated **before** any group switch or eviction, and coded errors (`model_uncalibrated`, `invalid_candidates`, `model_incompatible`, ...) pass through unchanged. `GET /v1/models` keeps `capabilities.voice_id` across cold, live and unloaded transitions, and credential/connection header stripping matches every other proxy route.

## 6. Calibration (Milestone D)

**Calibrated operating point** (locked in `tools/voice_id_reference/export_ecapa.py`'s `OPERATING_POINT` and emitted into `config.json` on export):

```json
{
  "accept_threshold": 0.50,
  "ambiguity_margin": 0.10,
  "min_speech_ms": 1000,
  "overlap_threshold": 0.3
}
```

Measured with `tools/voice_id_reference/eval_voice_id.py` against `serve models/ecapa-tdnn-voxceleb` (Vulkan on AMD Radeon 890M, `model_key = ecapa_tdnn_speaker:v1:192:e980bb75f097ab8e`, `cosine = 1.00000000` vs CPU/CUDA/Metal) and `lunatic-local diarize` (`models/nemotron-3-diarization`) on **LibriSpeech** (`dev-clean` + `dev-other` + `test-clean` + `test-other`, 146 speakers, 11,089 embedded utterances) and **AMI Meeting Corpus** (`IS1009a-d`, `ES2004a-d`, `TS3003a-d`, `EN2002a-d`, 16 speakers across 4 rooms, enrolled from session `a`, evaluated on 12 held-out sessions `b`/`c`/`d` = 47 diarized speaker tracks):

**1:1 Verification (LibriSpeech, 113 enrolled vs 33 unknown, all 10,751–10,977 probes):**
- 3-clip enrollment: **EER `0.830%`** (centroid, `@ 0.50`: FAR `0.015%`, FRR `5.608%`) vs `0.945%` (max-sample) — confirming centroid aggregation over max-sample.
- 1-clip enrollment: **EER `1.342%`** (centroid, `@ 0.50`: FAR `0.005%`, FRR `12.995%`); `test-clean` only `1.435%`, `test-other` only `2.778%`.

**Open-set 1:N curves (LibriSpeech, 10 random gallery trials × all probes, centroid scoring, `ambiguity_margin = 0.10`, `min_speech_ms = 1000`, `95.5%` probe coverage):**

| Enrollment | Gallery `N` | `accept_threshold` | Recall | Wrong-ID | Ambiguous | Unknown False-ID |
|---|---:|---:|---:|---:|---:|---:|
| 3 clips | 5 | `0.50` | **96.06%** | `0.000%` | `0.03%` | **0.078%** |
| 3 clips | 20 | `0.50` | **94.33%** | `0.000%` | `0.07%` | **0.222%** |
| 3 clips | **50** *(target)* | **`0.50`** | **94.32%** | `0.000%` | `0.17%` | **0.679%** |
| 3 clips | 100 | `0.50` | 94.84% | `0.000%` | `0.32%` | 1.096% |
| 3 clips | 100 *(override)* | **`0.55`** | **91.81%** | `0.000%` | `0.13%` | **0.229%** |
| 1 clip | 5 | `0.50` | 90.68% | `0.000%` | `0.00%` | 0.042% |
| 1 clip | 20 | `0.50` | 86.88% | `0.000%` | `0.09%` | 0.116% |
| 1 clip | **50** *(target)* | **`0.50`** | **87.72%** | `0.000%` | `0.15%` | **0.368%** |
| 1 clip | 100 | `0.50` | 87.41% | `0.000%` | `0.30%` | 0.528% |
| 1 clip | 100 *(override)* | `0.55` | 80.98% | `0.000%` | `0.13%` | 0.100% |

On the smaller `test-clean` (40 enrolled) vs `test-other` (33 unknown) and swapped `test-other` (32 enrolled) vs `test-clean` (40 unknown) 1-clip splits at `0.50 / 0.10 / 1000`: recall `86.79%` / `83.58%`, wrong-ID `0.000%` / `0.000%`, unknown false-ID `0.037%` / `0.000%`. For galleries of `N >= 100` (and up to the 1,000-candidate limit), pass a tighter per-request `accept_threshold` override (e.g. `0.55` at `N = 100`).

**Diarized meeting attribution (AMI Meeting Corpus, 12 held-out meetings `IS1009b-d`, `ES2004b-d`, `TS3003b-d`, `EN2002b-d`, 47 diarized speaker tracks, `N = 50` gallery = 16 AMI + 34 LibriSpeech distractors, `0.50 / 0.10 / 1000`, `overlap_threshold = 0.3`):**
- **3-clip enrollment** from session `a`: **47/47 (`100.00%`) accuracy**, `0.00%` wrong-ID, `0.00%` ambiguous, `16/16` (`100%`) speaker coverage, and **0/47 (`0.00%`)** leave-one-team-out unknown false-ID.
- **1-clip enrollment** from session `a`: **44/47 (`93.62%`) accuracy**, `0.00%` wrong-ID, `0.00%` ambiguous, `15/16` (`93.8%`) speaker coverage, and **0/47 (`0.00%`)** leave-one-team-out unknown false-ID.
- **`overlap_threshold` sweep (`0.1..0.5`)**: plateaued across `0.2..0.5` with identical accuracy and coverage (`0.1` added `2.13%` ambiguity on 1-clip enroll), confirming `0.3`.

**Reproducing calibration.** Run the harness against a GPU `serve <spk_dir>` (`--serve`) so embedding runs at ~10–15 ms/clip instead of CPU speed (or per-clip process startup). If an older `config.json` lacks `operating_point`, matching still fails closed with `400 model_uncalibrated` unless callers pass both `accept_threshold` and `ambiguity_margin` (re-run `export_ecapa.py` to write the calibrated `config.json`).

**Compatibility keys are tied to the export.** `model_key` ends in the first 16 hex digits of the `model.safetensors` SHA-256, and the file's header is not byte-reproducible across `safetensors` library versions: an export made with a different version than the documented one can carry a different key (`e980bb75f097ab8e` instead of `1e730b868567dc6b` on an otherwise identical 233-tensor checkpoint). Embeddings are unaffected, but candidate profiles are rejected with `model_incompatible` under a different key, so enroll candidates with the same exported directory that will serve them (or re-enroll after re-exporting), and record the key with the calibration report.

**Manifests.** `tools/voice_id_reference/build_librispeech_manifest.py` builds the speaker manifest below from an unpacked LibriSpeech tree (sorted utterances per speaker, the first `--enroll` enroll and the rest test; `--unknown-subset` turns a subset into unknown probes; `--self-test` needs no dataset). `lunatic-local serve` decodes LibriSpeech FLAC directly, or pass `--decode --wav-dir <dir>` to pre-decode 16 kHz WAVs with `ffmpeg`.

```bash
python3 tools/voice_id_reference/build_librispeech_manifest.py --self-test
python3 tools/voice_id_reference/build_librispeech_manifest.py --root /data/LibriSpeech \
  --subsets dev-clean,dev-other,test-clean,test-other --unknown-subset test-other --enroll 3 \
  --out /data/librispeech/speakers.json
```

Speaker manifest (`speakers.json`) and diarization manifest (`recordings.json`):

```json
{"speakers": [
  {"id": "1089", "subset": "test-clean", "enroll": ["/data/ls/1089-a.wav"], "test": ["/data/ls/1089-b.wav"]},
  {"id": "unknown-1", "enroll": [], "test": ["/data/ls/unknown-c.wav"]}
]}
```

```json
{"recordings": [
  {"audio": "/data/ami/ES2004b.wav", "rttm": "/data/ami/ES2004b.rttm"}
]}
```

(`recordings[]` may carry inline `"segments": [{"start": 0.0, "end": 2.5, "speaker": "1089"}]` instead of `rttm`.) Clips must be 16 kHz mono WAVs (or another format `ffmpeg` decodes; LibriSpeech FLAC therefore needs `ffmpeg` installed). `unknown-*` speakers with `enroll: []` contribute unknown test probes; gallery sizes are capped to the enrolled speaker count (minimum 2).

```bash
# Build the release binary once (CUDA engine on NVIDIA GPUs; --features cpu for a CPU-only host).
cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_voice_id

# 1:1 + 1:N calibration. Start the speaker server (GPU) once and point the harness at it
# (--serve); --cache stores vectors so re-scoring never re-runs the model. Without a GPU,
# drop --serve and the harness spawns `embed-voice` once per clip.
./target/release/lunatic-local serve models/ecapa-tdnn-voxceleb --host 127.0.0.1 --port 18082 --device 0 &
python3 tools/voice_id_reference/eval_voice_id.py \
  --speaker-model models/ecapa-tdnn-voxceleb \
  --manifest /data/librispeech/speakers.json \
  --serve http://127.0.0.1:18082 \
  --cache /tmp/voice-id-librispeech-cache.json \
  --gallery-sizes 5,20,50,100,1000 \
  --out /tmp/voice-id-librispeech-report.json

# Diarized attribution on VoxConverse/AMI (needs a GPU Metal/Vulkan/CUDA build for `diarize`).
python3 tools/voice_id_reference/eval_voice_id.py \
  --speaker-model models/ecapa-tdnn-voxceleb \
  --manifest /data/librispeech/speakers.json \
  --diar-manifest /data/ami/recordings.json \
  --diarizer models/Nemotron-3-Diarization \
  --lunatic-local ./target/release/lunatic-local \
  --cache /tmp/voice-id-cache.json \
  --overlap-thresholds 0.1,0.2,0.3,0.4,0.5 \
  --out /tmp/voice-id-report.json
```

`--serve http://127.0.0.1:18082` reads embeddings from a running `serve <spk_dir>` instead of spawning `embed-voice` per clip (the GPU path: ~10 ms per clip; the per-clip CLI mode pays ~1.4 s of CUDA context creation each). The diarized command below spawns `lunatic-local diarize` per recording (diariser and speaker model both on the GPU via the ASR `--device`); `--serve` then covers only the enrollment clips. The report's `recommended_operating_point` is the candidate (`accept_threshold`, `ambiguity_margin`, `min_speech_ms`, plus `overlap_threshold` from the diarized sweep) that meets the target; paste it into `OPERATING_POINT` in `tools/voice_id_reference/export_ecapa.py` and re-run the exporter so `config.json` carries the calibrated values. The harness compares centroid vs max-sample scoring and untrimmed `embed-voice` enrollment vs diarized clean-span queries in the same report. `--cache` files contain raw embedding vectors, like the API response; keep them local and delete them when done.

## 7. CPU benchmarks and parity

Measured on an Apple M4 (10 cores, 16 GiB unified memory, macOS 26.6.2 `25G83`), `perf_voice_id` from commit `7893c68` (engine unchanged from `a1e41cf`), built with `cargo build --release --locked --no-default-features --features cpu`. Checkpoint: the pinned export above (`83.2 MB`, `ecapa_tdnn_speaker:v1:192:1e730b868567dc6b`), uncalibrated.

```bash
./target/release/perf_voice_id --model models/ecapa-tdnn-voxceleb --wav clip16k.wav \
  --runs 3 --warmup 1 [--gallery-sizes 10,50,100,1000] [--parity /tmp/voice-id-ref] [--json]
```

Embedding latency (median of 3 runs after 1 warmup; synthetic harmonic/syllable clips, plus the SpeechBrain golden fixture):

| clip | duration | measured `speech_ms` | embedding median | RTFx | peak RSS |
|---|---:|---:|---:|---:|---:|
| SpeechBrain golden `audio.wav` | 1.50 s | 1000 | 340.8 ms (5 runs: 340.1–345.5) | 4.4× | 170.7 MB |
| harmonic/syllable clip | 1.50 s | 1220 | 344.7 ms | 4.4× | 170.7 MB |
| harmonic/syllable clip | 5.00 s | 4300 | 1056.0 ms | 4.7× | 170.6 MB |
| harmonic/syllable clip | 15.00 s | 12900 | 3166.3 ms | 4.7× | 240.5 MB |
| harmonic/syllable clip | 30.00 s | 25800 | 6389.7 ms | 4.7× | 405.5 MB |

Cold load (SHA-256 verification + safetensors parse) was 141.7–184.2 ms across these runs. Peak RSS grows with the clip (30 s clip: 405.5 MB; weights are ~83 MB). Synthetic gallery matching (`SpeakerRecognizer::match_embedding`, single query, 192-d embeddings, `--gallery-sizes 10,50,100,1000`, median of 3):

| gallery candidates | median latency | matches/s |
|---:|---:|---:|
| 10 | 0.0049 ms | ~205,000 |
| 50 | 0.0223 ms | ~44,900 |
| 100 | 0.0443 ms | ~22,600 |
| 1,000 | 0.4410 ms | ~2,270 |

Across all five clips the medians were 0.0045–0.0049 ms, 0.0222–0.0297 ms, 0.0442–0.0541 ms and 0.4406–0.4695 ms at 10 / 50 / 100 / 1,000 candidates.

Golden parity (`--parity /tmp/voice-id-ref`, the SpeechBrain fixture above): fbank max |diff| **3.43e-5**, embedding max |diff| **6.71e-7**, cosine **1.000000** (`PASS`; bounds `1e-4` / `0.99999`). The model crate's `speechbrain_reference_parity` test measures the same: `fbank_diff=0.000034332275`, `emb_diff=0.00000067055225`, `cosine=1`.

**Not measured here:** x86-64 CPU numbers. Do not copy Apple Silicon figures into an x86-64 row; run `perf_voice_id` on that host.

## 8. Limitations

- **Not authentication.** ECMAScript/ECAPA cosine thresholds are a local recognition aid; they do not resist determined spoofing, replay, voice cloning, or adversarial audio. Do not use Voice ID as an authentication factor.
- **Gallery scaling.** The locked default `operating_point` (`0.50 / 0.10 / 1000 ms / 0.3`) is calibrated for `< 1%` open-set 1:N false-ID at the local meeting regime (`N <= 50`: measured `0.679%` 3-clip / `0.368%` 1-clip on LibriSpeech, `0.00%` LOTO on AMI). For larger galleries (`N >= 100`, up to the 1,000-candidate cap), pass tighter `accept_threshold` overrides (e.g. `0.55` drops `N = 100` false-ID from `1.096%` to `0.229%`). Checkpoints without `operating_point` in `config.json` still fail closed (`400 model_uncalibrated`) unless callers pass both thresholds.
- **Short speech / overlap.** Speakers under `min_speech_ms` of clean speech return `insufficient_audio`; diarised speakers whose frames are mostly overlapped are dropped rather than attributed. Short or noisy clips reduce accuracy.
- **Single-clip VAD is measurement-only.** `embed_pcm` never trims silence, so embeddings under one `model_key` are identical with or without `--vad-model`; only `speech_ms` changes.
- **Biometric data.** Embeddings are derived from voice and identify (to some degree) a person. Redacted `Debug` output and logs never print vectors or candidate names, but `candidates` JSON, returned `embedding`s and `eval_voice_id.py --cache` files are sensitive; protect them accordingly.
- **One model key at a time.** Embeddings from different checkpoints (different `model_key`) cannot be mixed; candidates with a mismatched `model_key` are rejected (`400 model_incompatible`).
