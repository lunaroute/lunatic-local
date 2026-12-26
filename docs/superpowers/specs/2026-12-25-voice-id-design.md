# Lunatic Local — Voice ID v0.1 Design (Stateless)

**Date:** 2026-12-25  
**Status:** Approved  
**Source Spec:** `lunatic-local-voice-id-spec-v0.1-2.md` (scoped to stateless v0.1; local SQLite persistence deferred to v0.2)  
**Selected Approach:** Approach 1 — Extend `crates/model`, `crates/lunatic-asr`, `crates/cli`, and `lunatic-local proxy` (no new workspace crates, zero DB/crypto/auth dependencies).

---

## 1. Intent and Why

`lunatic-local` already provides local speech recognition (`Cohere Transcribe 2.0`, `Nemotron 3.5 ASR`, `Whisper`, `Nemotron 3.5 Transcribe 30B`) and local speaker diarization (`Nemotron-3-Diarization`). Diarization answers *who spoke when* inside a single recording using anonymous labels (`A`, `B`, ...), which do not carry across recordings.

Voice ID v0.1 adds local, offline speaker embeddings and open-set speaker attribution without cloud biometrics, Python, or ONNX Runtime — while keeping `lunatic-local` **completely stateless** so host applications and orchestrators remain the single source of truth for user records, consent, encryption, and access control.

It supports both stateless workflows from one shared engine:
1. **Return embeddings (caller matches):** Call `POST /v1/audio/embeddings` (or CLI `embed-voice`) to embed an enrollment/query clip, or pass `return_speaker_embeddings=true` on diarized `POST /v1/audio/transcriptions` / `diarize` to get one clean embedding per diarized speaker (`A`, `B`, ...) and match them in the caller's own DB.
2. **Send inline candidates (`lunatic-local` matches):** Pass caller-owned candidate embeddings inline on diarized `POST /v1/audio/transcriptions` (`identify_speakers=true` + `candidates`) or standalone `POST /v1/audio/voiceprints/identify` (and CLI `--candidates <file.json>`) so `lunatic-local` runs its calibrated open-set matcher and returns `speaker_identities` (`matched` / `unknown` / `ambiguous` / `insufficient_audio` / `unavailable`).

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
- Pure-Rust FP32 CPU speaker-embedding inference on Apple Silicon and x86-64 from a pinned SpeechBrain ECAPA-TDNN safetensors checkpoint directory (`config.json` + `model.safetensors`), with zero external runtime dependencies.
- Stateless single-clip embedding extraction (`POST /v1/audio/embeddings`, CLI `embed-voice`, embedded Rust `SpeakerEmbeddingEngine`) with speech-duration quality reporting.
- Stateless diarized speaker attribution on `POST /v1/audio/transcriptions`, `transcribe --diarizer`, and `diarize` for timestamp-eligible ASR models (`Cohere Transcribe 2.0`, `Nemotron 3.5 ASR`): supports returning per-speaker embeddings (`return_speaker_embeddings=true`), matching against inline candidate profiles (`identify_speakers=true` + `candidates`), or both.
- Stateless single-clip open-set matching (`POST /v1/audio/voiceprints/identify` with inline `candidates`) and embedded Rust `SpeakerRecognizer` usable with any caller-supplied storage.
- Full `lunatic-local proxy` wiring in v0.1: standalone `Kind::SpeakerEmbedding` model for `/v1/audio/embeddings` and `/v1/audio/voiceprints/identify`, plus optional group-attached `speaker_model:` mirroring `diarizer:` for diarized `/v1/audio/transcriptions`.
- Preserves existing response schemas and zero extra compute when Voice ID is not requested.
- Measured numerical parity against upstream SpeechBrain, empirical operating-point calibration on licensed/consented audio, and CPU latency/memory benchmarks before release.

### Non-Goals (v0.1)
- Built-in persistent voiceprint database (SQLite), encryption at rest, OS Keychain/Secret Service integration, or HTTP profile CRUD (`/v1/audio/voiceprints` create/list/patch/delete) and HTTP management auth/CSRF — deferred to v0.2 if standalone CLI/server storage is later needed.
- Voice authentication, access control, identity proofing, or anti-spoofing/liveness detection.
- GPU acceleration for speaker embeddings before CPU profiling justifies it.
- Real-time / streaming named speaker attribution (v0.1 operates on completed clips/recordings).
- Integrated word-level speaker naming for ASR models with estimated timestamps (`Whisper`, `Nemotron 3.5 Transcribe 30B`).

### Anti-Goals (Failure Even If It Works)
- **Unmeasured hardcoded thresholds presented as calibrated:** Do not ship an unmeasured arbitrary default threshold as production-calibrated; operating points come from Milestone D validation and are versioned per model.
- **Biometric or audio leakage in logs / errors:** Never log raw vectors, candidate names, or audio payloads; redact float arrays in `Debug` impls and error strings; release request audio/candidate buffers immediately when a request finishes or cancels.
- **Breaking existing schemas or proxy invariants:** Non-opted-in `/v1/audio/transcriptions`, `diarize`, and `proxy` requests must remain byte-identical with zero speaker-model inference, and `proxy` keeps its `GET`/`POST`-only surface and existing credential-stripping behavior untouched.

---

## 3. Approaches Considered

| Approach | Summary | Tradeoffs |
|---|---|---|
| **1. Extend `model` + `lunatic-asr` + `cli` + `proxy` (Selected)** | Put ECAPA-TDNN + fbank in `crates/model/src/speaker_embedding/`; engine, matcher, and diarization attribution in `crates/lunatic-asr/src/voice_id/`; HTTP, CLI, `catalog`/`probe`, and `proxy` wiring in `crates/cli/`. | Smallest diff across the workspace; matches how `Diarizer` and `SileroVad` already live in `lunatic-asr`; keeps `proxy` a thin `GET`/`POST` byte relay with zero new dependencies. External Rust embedders who want Voice ID without ASR still compile `lunatic-asr`'s CPU ASR modules. |
| **2. Dedicated `crates/lunatic-voice-id` crate** | Sibling crate to `lunatic-asr` and `lunatic-tts` depending only on `model`, with optional re-exports from `lunatic-asr`. | Cleanest dependency isolation for Voice-ID-only Rust embedders, at the cost of extra workspace crate wiring, feature matrices, and release packaging. |
| **3. `proxy`-orchestrated attribution** | Only a standalone speaker child loads the speaker model; `proxy` decodes audio and parses diarizer output to attribute ASR responses. | Avoids loading the ~83 MB speaker model in ASR children, but forces audio decoding/JSON rewriting into `proxy` (breaking its thin-relay design) and duplicates attribution for standalone `serve`/`transcribe`. |

**Decision (user-selected):** Approach 1, stateless v0.1.

---

## 4. Existing Codebase Integration & Constraints

Confirmed against the current repository:
- **Audio decoding:** `crates/model/src/cohere_audio.rs` (`decode_audio_16k_mono`, `load_wav_16k_mono`, `SAMPLE_RATE = 16_000`) decodes WAV natively and MP3/M4A/OGG/FLAC/WebM via `ffmpeg` / macOS `afconvert`. Decode once per request and share the 16 kHz mono `f32` PCM buffer across ASR, diarization, and speaker embeddings.
- **Speech gating (VAD):** `crates/model/src/silero_vad.rs` (`SileroVad`, `Send + Sync`, pure-Rust CPU) already exists and can optionally measure clean speech duration when loaded, with a built-in pure-Rust energy/duration speech gate when no Silero weights are present.
- **Diarization:** `crates/lunatic-asr/src/diar.rs` (`Diarizer`) runs on Metal, Vulkan (AMD RDNA / Intel Arc), and CUDA (`sm_86`/`sm_89`/`sm_120a`/`sm_121a`). `crates/model/src/nemotron3_diar/post.rs` produces `DiarResult { frame_s: 0.01, probs: Vec<[f32; 8]>, slot_speaker: [Option<usize>; 8], segments, n_speakers, timing }`. `diarization_support()` permits only `CohereTranscribe` and `NemotronAsr`.
- **ECAPA-TDNN reference primitives:** `crates/model/src/qwen3_tts/speaker.rs` already implements pure-Rust FP32 reflect-padded `TdnnBlock`, `SeRes2NetBlock`, MFA, and Attentive Statistics Pooling. SpeechBrain ECAPA-TDNN adds `BatchNorm1d`, an 80-bin SpeechBrain/Kaldi fbank frontend, and `mean_var_norm_emb`; leave `qwen3_tts/speaker.rs` behavior and test parity untouched (share only pure low-level helpers if they cannot cause TTS drift).
- **Safetensors loader:** `crates/model/src/safetensors.rs` (`Safetensors::open_dir`) is the standard weight loader across HF speech checkpoints.
- **Transcript formatting & HTTP:** `crates/cli/src/diar_format.rs` builds `diarized_json`, diarized `verbose_json`, and `Speaker A: ...` text. `crates/cli/src/asr_http.rs` serves HTTP/1.1 on `TcpStream` with a single `Mutex<Engines>` lock.
- **Proxy:** `crates/cli/src/proxy/` supports `GET` (discovery) and `POST` over fixed `Endpoint` variants (`route.rs`), 4 model `Kind`s (`registry.rs`), group-level `diarizer:` (`config.rs`), and strips `Authorization`/`X-Api-Key` on relay (`http.rs`).
- **Catalog & probe:** `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` must stay in lockstep whenever a new model or speech role is added.
- **Zero new external runtime dependencies:** Single self-contained native binary on macOS (`aarch64`) and Linux (`x86_64`/`aarch64`).

---

## 5. Detailed Design

### 5.1 Model Layer (`crates/model/src/speaker_embedding/`)

**Checkpoint & format (user-selected: safetensors directory):**
- Initial model: **SpeechBrain ECAPA-TDNN** (`speechbrain/spkrec-ecapa-voxceleb`, Apache-2.0, 192-dim output, ~83 MB FP32).
- Checkpoint directory layout (same convention as Cohere/Whisper/Nemotron/Qwen3-TTS):
  - `config.json` containing `"model_type": "ecapa_tdnn_speaker"`, architecture hyperparameters (`n_mels: 80`, `channels: [1024, 1024, 1024, 1024, 3072]`, `kernel_sizes: [5, 3, 3, 3, 1]`, `dilations: [1, 2, 3, 4, 1]`, `res2net_scale: 8`, `se_channels: 128`, `attention_channels: 128`, `embedding_dim: 192`, `global_context: true`), frontend parameters (`sample_rate: 16000`, `n_fft: 400`, `win_length: 400`, `hop_length: 160`, `f_min: 0.0`, `f_max: 8000.0`, `deltas: false`, `norm_type: "sentence"`, `std_norm: false`), `frontend_version: 1`, `upstream_repo`, `upstream_revision`, `weights_sha256`, and optional calibrated `operating_point: { accept_threshold, ambiguity_margin, min_speech_ms, overlap_threshold }` (populated once Milestone D completes).
  - `model.safetensors` containing all `embedding_model.ckpt` weights (including `BatchNorm1d` running stats, either folded cleanly at export or applied at load/eval with validated `< 1e-5` parity) plus `mean_var_norm_emb.ckpt` parameters.
- **Distribution (our call):** Ship a deterministic offline export script (`tools/voice_id_reference/export_ecapa.py`) pinned to an exact upstream commit of `speechbrain/spkrec-ecapa-voxceleb` that writes `config.json`, `model.safetensors`, SHA-256 checksums, and golden `.npy` fbank + embedding parity fixtures. Once Milestone D locks `operating_point`, commit those calibrated values into `export_ecapa.py` so both local exports and any LunaRoute-hosted HF mirror emit the identical calibrated `config.json`. Never a runtime dependency.

**Compatibility key (`model_key`):**
- Format: `<model_type>:v<frontend_version>:<embedding_dim>:<weights_sha256[..16]>` (e.g., `ecapa_tdnn_speaker:v1:192:a1b2c3d4e5f60718`).
- At cold inspection (`inspect_speaker_model`, used by `proxy` startup/`--check` without reading weights), `model_key` is derived from `config.json`'s `weights_sha256`. At actual engine load (`SpeakerEmbeddingEngine::load`), the engine hashes `model.safetensors` and fails load if the file digest does not match `config.json`'s `weights_sha256`.
- Embeddings are comparable **only** when `model_key` and `dimension` match identically. Mismatched candidate embeddings are rejected explicitly (`model_incompatible`), never silently compared.

**Inference contract & VAD determinism (our call):**
- Pure-Rust FP32 CPU (`Send + Sync` immutable weights, per-call scratch buffers so inference can run safely without mutating model state).
- Input: finite mono `f32` PCM + explicit sample rate (resampled to 16 kHz in the embedded API if sample rate differs; NaN/Inf, zero sample rate, or empty input return typed validation errors).
- **Single-clip VAD is measurement-only (our call):** `SpeakerEmbeddingEngine::embed_pcm` runs SpeechBrain's exact fbank + ECAPA-TDNN + `mean_var_norm_emb` directly on the passed PCM without trimming silence. Optional `SileroVad` (or built-in energy VAD) only measures `speech_ms` for quality gating. This guarantees identical embeddings under the same `model_key` regardless of whether `--vad-model` is loaded, and exact parity with upstream SpeechBrain `encode_batch`. (Milestone D explicitly measures enrollment-with-silence vs diarized-trimmed speech so any domain shift is captured in the operating point.)
- Output: finite, L2-normalized `[f32; 192]` (after `mean_var_norm_emb`), so cosine similarity between any two compatible embeddings is their dot product.
- **Bounded memory on long clips (our call):** Cap single-pass feature extraction to a bounded window (e.g., up to 30 s per pass; for longer single-speaker clips, average L2-normalized embeddings across bounded 15 s windows and re-normalize) so peak scratch memory stays predictable regardless of input duration. Exact windowing behavior validated in Milestone A/D.

### 5.2 Recognition & Diarization Attribution (`crates/lunatic-asr/src/voice_id/`)

**Core public Rust types:**
- `SpeakerEmbeddingEngine` — loads safetensors checkpoint directory, exposes `SpeakerModelInfo` (`name`, `model_key`, `dimension`, `sample_rate`, `operating_point`), extracts `SpeakerEmbedding`.
- `inspect_speaker_model(dir: &Path) -> Result<Option<SpeakerModelInfo>>` — fast cold `config.json` inspector (no weight loading).
- `SpeakerEmbedding` — `{ model_key: String, dimension: usize, vector: Vec<f32>, duration_ms: u32, speech_ms: u32 }` with redacted `Debug` (prints metadata & dimension, never floats).
- `CandidateProfile` — caller-provided `{ id: String, name: Option<String>, model_key: String, embeddings: Vec<Vec<f32>> }` (validated finite, non-empty, exact `dimension`, L2-normalized on ingest; redacted `Debug`).
- `OperatingPoint` — `{ accept_threshold: f32, ambiguity_margin: f32, min_speech_ms: u32, overlap_threshold: f32 }`.
- `RecognitionOutcome` — `Matched`, `Unknown`, `Ambiguous`, `InsufficientAudio`, `Unavailable`.
- `RecognitionResult` — `{ outcome: RecognitionOutcome, voiceprint_id: Option<String>, name: Option<String>, speech_ms: u32 }` (no raw vectors or candidate rankings returned in recognition results).
- `SpeakerEmbeddingResult` — `{ speaker: String, status: EmbeddingStatus, model_key: String, dimension: usize, embedding: Option<Vec<f32>>, speech_ms: u32 }` (for `return_speaker_embeddings=true`, where `status` is `ok` or `insufficient_audio`).
- `SpeakerRecognizer` — stateless open-set matcher, shared `validate_candidates_json` helper (reused by both HTTP handlers and `proxy` pre-eviction checks), and diarization attribution helper over any `&[CandidateProfile]` (plus an optional lightweight `CandidateSource` trait so embedded Rust apps can bridge directly from their own DB).

**Speech quality check (single-clip extraction & identification):**
- Measure active speech duration (`speech_ms`) using `SileroVad` when loaded, else a pure-Rust frame-energy speech activity detector.
- `POST /v1/audio/embeddings` always returns `duration_ms` and `speech_ms`, and rejects empty/corrupt/unusable clips with `< min_embed_speech_ms` (initial 500 ms, validated in Milestone D) as `422 insufficient_speech` so callers know when an enrollment clip is too short or silent.
- Recognition (`identify` / `identify_speakers`) returns `InsufficientAudio` (`200 OK`, not an HTTP error) when `speech_ms < operating_point.min_speech_ms`.

**Open-set scoring & uncalibrated policy (our call):**
- Validate all candidates against the loaded engine's `model_key` and `dimension`; reject incompatible candidates with `400 model_incompatible`. If the candidate list is empty (`[]`), return `Unavailable` (`200 OK`).
- Per-candidate score: cosine similarity against the L2-normalized centroid of that candidate's embeddings (evaluated against max/top-k sample cosine in Milestone D; update if measurements clearly favor another aggregation).
- Accept top-1 candidate `c1` as `Matched` only when `score(c1) >= accept_threshold` **and** (if a second candidate `c2` exists) `score(c1) - score(c2) >= ambiguity_margin`. If `score(c1) >= accept_threshold` but margin fails, return `Ambiguous`. Otherwise `Unknown`.
- **When `operating_point` is absent from `config.json` (our call):** `POST /v1/audio/embeddings` and `return_speaker_embeddings=true` still work unconditionally, while `identify` / `identify_speakers` fail closed with `400 model_uncalibrated` unless the request/CLI supplies both `accept_threshold` and `ambiguity_margin` overrides. Milestone D populates the calibrated `operating_point` in `config.json`.

**Diarization attribution (`attribute_diarized_speakers`):**
- Inputs: shared 16 kHz mono PCM, `DiarResult`, `&SpeakerEmbeddingEngine`, optional `&[CandidateProfile]`, and `return_embeddings: bool`.
- For each final diarized speaker `s` (`0..diar.n_speakers`), map back to its raw `slot` via `diar.slot_speaker`, and collect clean non-overlapping 10 ms frames where `probs[t][slot] > 0.5` and every other active slot has `probs[t][other] <= overlap_threshold` (initial 0.3, validated in Milestone D).
- Select top-confidence clean spans up to a bounded cap (e.g., 20–30 s per speaker) so long recordings stay O(1) memory and fast.
- If clean speech `< min_speech_ms`, mark that speaker `insufficient_audio` without running ECAPA-TDNN.
- Otherwise run `SpeakerEmbeddingEngine` once per speaker (at most 8 speakers per Nemotron-3-Diarization recording).
- When `candidates` are supplied: match each speaker embedding against `candidates`, then enforce recording-level uniqueness (**our call:** if two distinct diarized speakers both match the same candidate `id`, do not blindly assign both — keep the clearly higher-scoring match only if it exceeds the runner-up by `ambiguity_margin`, else mark both `ambiguous`).
- Anonymous diarizer letters (`A`, `B`, ...) on all segments and words are never altered.

### 5.3 HTTP API (`crates/cli/src/voice_http.rs` + `asr_http.rs`)

**Strict separation between standalone speaker server and ASR+diarizer server (our call):**
- **Standalone speaker server:** `lunatic-local serve <spk_dir> [--host <ip>] [--port <N>] [--vad-model <path>]` mounts `POST /v1/audio/embeddings`, `POST /v1/audio/voiceprints/identify`, `GET /v1/models`, and `GET /health`.
- **Combined ASR + diarizer + speaker server:** `lunatic-local serve <asr_dir> --diarizer <d> --speaker-model <s> ...` mounts existing ASR routes (`/v1/audio/transcriptions`, `/v1/audio/translations` if supported) with Voice ID opt-in fields on `/v1/audio/transcriptions`. `--speaker-model` on an ASR server **requires** `--diarizer` (exits 2 otherwise), and does **not** alter ASR `/v1/models` `surfaces` (`["audio/transcriptions"]`) or `endpoints` — standalone embedding/identify callers use `serve <spk_dir>` (or a `Kind::SpeakerEmbedding` entry in `proxy`).

**Endpoints:**

| Method | Path | Server | Request & Response |
|---|---|---|---|
| `POST` | `/v1/audio/embeddings` | Standalone `<spk_dir>` | Multipart `file` or raw audio/PCM (cap 32 MiB). Returns `{ object: "audio.embedding", model_key, dimension, embedding: [...], duration_ms, speech_ms }`. |
| `POST` | `/v1/audio/voiceprints/identify` | Standalone `<spk_dir>` | Multipart `file` + `candidates` JSON field (cap 32 MiB; optional `accept_threshold`, `ambiguity_margin`, `min_speech_ms`). Returns `{ status, voiceprint_id, name, speech_ms }` (`matched` / `unknown` / `ambiguous` / `insufficient_audio` / `unavailable`). No raw vectors or rankings. |
| `POST` | `/v1/audio/transcriptions` | ASR + `--diarizer` + `--speaker-model` | Existing route (cap 256 MiB) extended with opt-in fields below. Unchanged when omitted. |

**Inline `candidates` schema & bounds (our call):**
```json
[
  {
    "id": "person-01",
    "name": "Alex",
    "model_key": "ecapa_tdnn_speaker:v1:192:a1b2c3d4e5f60718",
    "embeddings": [[0.012, -0.044, "..."]]
  }
]
```
- Bounded per request so inline JSON always fits cleanly alongside audio inside the 32 MiB `/v1/audio/voiceprints/identify` cap:
  - Max **1,000** candidates per request
  - Max **16** embeddings per individual candidate
  - Max **4,096 total embeddings** across all candidates in one request (~9 MiB worst-case JSON, leaving >22 MiB for audio in 32 MiB; callers with >256 enrolled people send pre-averaged 1-vector centroids per candidate)
  - Max **128 UTF-8 bytes** for `id` and `name`; duplicate `id`s rejected with `400 invalid_candidates`.

**Extensions to `POST /v1/audio/transcriptions`:**
- Optional query/multipart fields (all default off):
  - `return_speaker_embeddings`: `true|false` (default `false`) — returns per-speaker clean embeddings for caller-side matching.
  - `identify_speakers`: `true|false` (default `false`) — runs server-side open-set matching against inline `candidates`.
  - `candidates`: JSON array of `CandidateProfile` (required when `identify_speakers=true`; rejected with `400` if supplied when `identify_speakers=false` so callers don't assume matching ran).
  - Optional `accept_threshold` (`[-1.0, 1.0]`), `ambiguity_margin` (`[0.0, 2.0]`), and `min_speech_ms` (`u32`) overrides.
- Up-front validation (HTTP `400` before any ASR/diarization work):
  - Reject if `identify_speakers=true` or `return_speaker_embeddings=true` without diarized output mode (`diarized_json`, or `verbose_json` + `diarize=true`), without a timestamp-eligible ASR model (`Cohere` / `Nemotron ASR`), without `--diarizer`, or without `--speaker-model`.
  - Reject if `identify_speakers=true` without `candidates`, or if `candidates` fails bounds/schema/`model_key`/dimension/finite-float validation, or if uncalibrated without threshold overrides.
- Response additions (only when opted in; existing `speakers`, `segments[].speaker`, and `words[].speaker` are untouched):
  - When `identify_speakers=true`: top-level `"speaker_identities": [{"speaker": "A", "status": "matched", "voiceprint_id": "person-01", "name": "Alex"}, ...]`.
  - When `return_speaker_embeddings=true`: top-level `"speaker_embeddings": [{"speaker": "A", "status": "ok", "model_key": "...", "dimension": 192, "embedding": [...], "speech_ms": 4200}, ...]`.
  - Both flags may be enabled together on the same request.
  - Diarized `verbose_json` adds `usage.voice_id_ms` when either flag is active.

**Structured error format & HTTP status mapping (our call):**
- Envelope: `{"error": {"message": "...", "code": "<machine_code>"}}`.
- Status mapping:
  - `400 Bad Request`: `voice_id_disabled`, `unsupported_output_mode`, `invalid_audio`, `invalid_candidates`, `model_incompatible`, `model_uncalibrated`, `invalid_request`
  - `404 Not Found`: `model_not_found`
  - `413 Payload Too Large`: `payload_too_large`
  - `422 Unprocessable Entity`: `insufficient_speech` (only on `/v1/audio/embeddings` when clip is silent/too short to embed)
  - `503 Service Unavailable`: `model_unavailable`, `capacity_exceeded` (e.g., proxy admission/byte permits exhausted)
- `unknown`, `ambiguous`, `insufficient_audio`, and `unavailable` recognition outcomes are `200 OK`, never HTTP errors.

**Discovery (`GET /v1/models`):**
- Standalone speaker server advertises `surfaces: ["audio/embeddings"]`, `endpoints: ["/v1/audio/embeddings", "/v1/audio/voiceprints/identify"]`, `architecture.modality: "audio->embedding"`, and `capabilities`: `audio_embeddings: { supported: true, model_key, dimension }`, `voice_id: { supported: true, calibrated: bool }`.
- ASR server preserves existing `surfaces` and `endpoints`, adding `capabilities.voice_id`: `{ supported: true, model_key, dimension, calibrated: bool }` when `--speaker-model` is loaded, or `{ supported: false, reason }` (`not_configured` / `not_selected` / `estimated_word_timestamps` / `unsupported_backend` / `unvalidated_device` matching `capabilities.audio_diarization`).

### 5.4 CLI Surface & Catalog/Probe (`crates/cli/src/`)

- **Standalone embedding extraction:**
  - `lunatic-local embed-voice <spk_dir> <audio> [--vad-model <path>] [--json]`
- **Standalone stateless identification:**
  - `lunatic-local identify-voice <spk_dir> <audio> --candidates <file.json> [--threshold <f>] [--margin <f>] [--min-speech-ms <ms>] [--json]`
- **Integrated speech commands:**
  - `lunatic-local transcribe <asr_dir> --diarizer <d> --speaker-model <s> [--return-speaker-embeddings] [--identify-speakers --candidates <file.json>] [--threshold <f>] [--margin <f>] --response-format diarized_json|verbose_json <audio>` (exits 2 on `text` format, unsupported ASR family, or missing `--diarizer`/`--speaker-model`).
  - `lunatic-local diarize <diar_dir> <audio> --format json --speaker-model <s> [--return-speaker-embeddings] [--identify-speakers --candidates <file.json>]` (RTTM output unchanged; exits 2 if Voice ID flags are passed with `--format rttm`).
  - `lunatic-local serve <spk_dir> [--host <ip>] [--port <N>]` and `lunatic-local serve <asr_dir> --diarizer <d> --speaker-model <s> ...`.
- **Catalog & probe (`catalog.rs`, `probe.rs`):**
  - Add `speechbrain-ecapa-voxceleb` under `--type asr` with `transcribes: false` (mirroring `nemotron-3-diarization`), supported on CPU across Apple Silicon and Linux x86-64/arm64 (~85 MiB weights + scratch estimate).

### 5.5 `lunatic-local proxy` Wiring (`crates/cli/src/proxy/`)

Because v0.1 is stateless, `proxy` stays purely `GET`/`POST` and keeps its existing credential-stripping behavior completely intact.

**YAML configuration (`config.rs`, `registry.rs`):**
- **Standalone speaker model:** Any model whose `path` inspects via `inspect_speaker_model` as `model_type: "ecapa_tdnn_speaker"` becomes `Kind::SpeakerEmbedding`. Typically placed in its own unpooled group (small ~85 MB CPU footprint; does not contend with GPU `exclusive_pool`s).
- **Group-attached speaker model (mirroring `diarizer:`):**
  ```yaml
  groups:
    audio:
      models: [cohere]
      diarizer:
        path: ./models/nemotron-3-diarization
      speaker_model:
        path: ./models/ecapa-tdnn-voxceleb
        attach_to: [cohere]   # optional subset of diarizer-eligible ASR models in this group
    voice:
      models: [speaker-id]
      startup: lazy
  ```
- **Coupling rule (our call):** `speaker_model:` on a group requires `diarizer:` on that group (`--check` fails otherwise), and every `attach_to` target must be eligible for that group's `diarizer:`. On a host where `diarizer:` is soft-skipped with a warning (`unsupported_backend`, `unvalidated_device`, or `estimated_word_timestamps`), `speaker_model:` is soft-skipped alongside it with matching `capabilities.voice_id: { supported: false, reason }` so one `models.yaml` stays portable across machines.
- Add `--speaker-model` to `PROXY_OWNED_FLAGS` (resolved relative to the YAML directory, same as `--diarizer`).
- `proxy --check` validates speaker-model checkpoints (`config.json` via `inspect_speaker_model`, without hashing weights), verifies attachment targets, and reports resolved speaker-model attachments/copies (never exposing filesystem paths in discovery JSON).

**Routing, pre-eviction checks & error codes (`route.rs`, `http.rs`, `discovery.rs`):**
- Add two `POST` endpoints to `route.rs` (32 MiB cap each), routing strictly to `Kind::SpeakerEmbedding` models (so standalone embedding/identify calls never evict a GPU ASR/LLM pool):
  - `Endpoint::SpeakerEmbed` (`POST /v1/audio/embeddings`)
  - `Endpoint::VoiceprintIdentify` (`POST /v1/audio/voiceprints/identify`)
- **Pre-eviction validation (our call):** Using cold `SpeakerModelInfo` (from `config.json`) plus the shared `lunatic_asr::voice_id::validate_candidates_json` helper:
  - On `Endpoint::VoiceprintIdentify`: validate multipart framing, `candidates` schema/bounds/`model_key`/dimension, and calibration/override readiness **before** waking or evicting any group.
  - On `Endpoint::Transcript`: parse `identify_speakers`, `return_speaker_embeddings`, and `candidates`; when opted in, verify the selected ASR target has both diarizer AND speaker model attached, diarized output format is requested, and (for `identify_speakers=true`) `candidates` + calibration/overrides pass validation **before** evicting any resident group.
- Extend `proxy::Problem` with an optional `code: Option<&'static str>` so Voice ID pre-eviction errors emit the same `{"error": {"message", "code"}}` contract as direct `serve`, while leaving existing non-Voice-ID proxy error payloads byte-identical.
- `GET /v1/models` cold discovery reflects `Kind::SpeakerEmbedding` (`surfaces: ["audio/embeddings"]`) and `capabilities.voice_id` on ASR entries.

---

## 6. Implementation Sequence & Release Gates

Milestones A–C deliver the full working stateless engine, CLI, HTTP, and `proxy` integration (failing closed with `model_uncalibrated` unless threshold overrides or a calibrated `config.json` are present). Milestone D is the release gate before declaring v0.1 calibrated/production-ready and commits the locked `operating_point` back into `tools/voice_id_reference/export_ecapa.py`.

1. **Milestone A — Reference Export, Native Engine & Stateless Extraction**
   - Build `tools/voice_id_reference/export_ecapa.py` + pinned golden `.npy` fbank & embedding fixtures for `speechbrain/spkrec-ecapa-voxceleb`.
   - Implement `crates/model/src/speaker_embedding/` (80-bin fbank + ECAPA-TDNN + BN + `mean_var_norm_emb`) and `SpeakerEmbeddingEngine` + `inspect_speaker_model` in `crates/lunatic-asr/src/voice_id/`.
   - Wire `embed-voice` CLI, standalone `serve <spk_dir>` (`POST /v1/audio/embeddings`), and `catalog`/`probe`.
   - *Gate:* Reference parity (`max |diff| < 1e-4`, cosine `> 0.99999`), SHA-256 `model_key` verification, input-validation tests, CPU latency & peak memory measurements on Apple Silicon + x86-64, zero regressions in existing tests.

2. **Milestone B — Stateless Recognizer & Standalone Identification**
   - Implement `SpeakerRecognizer` (measurement-only VAD speech gating, `validate_candidates_json`, `model_key` compatibility guard, open-set cosine scoring, `matched`/`unknown`/`ambiguous`/`insufficient_audio`/`unavailable`, fail-closed uncalibrated guard).
   - Wire `identify-voice` CLI and `POST /v1/audio/voiceprints/identify`.
   - *Gate:* Unit & integration tests for matched, unknown, ambiguous, insufficient audio, `model_key` mismatch, uncalibrated rejection + explicit override, redacted `Debug`/logs, and malformed/oversized candidate bounds (`>1,000` candidates or `>4,096` embeddings).

3. **Milestone C — Integrated Diarization Attribution & `lunatic-local proxy`**
   - Implement clean non-overlapping frame extraction from `DiarResult`, recording-level uniqueness/conflict handling, and `diar_format.rs` additions (`speaker_identities`, `speaker_embeddings`).
   - Wire `--speaker-model`, `--return-speaker-embeddings`, and `--identify-speakers --candidates` into `transcribe`, `diarize`, and `serve <asr_dir>`.
   - Wire `Kind::SpeakerEmbedding`, group `speaker_model:`, `/v1/audio/embeddings`, `/v1/audio/voiceprints/identify`, pre-eviction validation, and `Problem.code` into `crates/cli/src/proxy/`.
   - *Gate:* Multi-speaker attribution tests (matched/unknown/ambiguous/insufficient/conflict + both flags together), byte-identical backward compatibility when disabled, full `proxy` tests (routing, cold/live discovery, soft-skip portability, pre-eviction rejection, credential-stripping preserved).

4. **Milestone D — Empirical Calibration, Quality & Performance Release Gate**
   - **Calibration datasets & target (our call):** Measure 1:1 verification EER/FAR/FRR on LibriSpeech (`test-clean`, `test-other`), open-set 1:N false-identification rate across gallery sizes (`N = 5, 20, 50, 100, 1000`), and diarized recording-speaker attribution accuracy + coverage on VoxConverse / AMI (plus any held-out consented recordings), including enrollment-with-silence vs diarized-trimmed speech. Lock the default `operating_point` in `export_ecapa.py` / `config.json` for **`< 1%` open-set 1:N false-ID at the local meeting regime (`N <= 50`)**, and publish measured FAR/recall curves up to `N = 1,000` so larger galleries know when to pass tighter `accept_threshold` overrides.
   - Benchmark cold load, warm embedding latency/RTF across clip durations, diarized recognition overhead, candidate-list scaling (10..1,000 candidates), and disabled-path zero-overhead on Apple Silicon and x86-64 CPU; evaluate whether SIMD/GPU optimization is warranted.
   - Document limitations, reproducible commands, pinned hashes, and results in `docs/BENCHMARKS.md`, `docs/SPEECH.md`, `AGENTS.md`, and a Voice ID recipe.

---

## 7. Calls Made in This Design & What's Left to the Builder

### Calls made in this design (check these when reviewing)
- **Stateless-only v0.1:** Deferred SQLite, at-rest encryption, key management, and HTTP profile CRUD/auth to v0.2 per your clarification.
- **Checkpoint distribution:** Ship a deterministic `tools/voice_id_reference/export_ecapa.py` building `config.json` + `model.safetensors` (works identically for a LunaRoute HF mirror or local export); once Milestone D locks `operating_point`, commit it into `export_ecapa.py`.
- **Measurement-only single-clip VAD:** Single-clip extraction does not trim silence before ECAPA-TDNN, keeping `model_key` outputs deterministic with or without `--vad-model` and exact-matching upstream SpeechBrain.
- **Fail-closed uncalibrated matching:** When `operating_point` is absent from `config.json`, embedding extraction works while `identify` / `identify_speakers` require explicit `accept_threshold` + `ambiguity_margin` overrides until Milestone D locks `operating_point`.
- **Clean coupling between `--speaker-model` and `--diarizer`:** `--speaker-model` on an ASR server/group requires `--diarizer` and soft-skips with it on non-diarizer hosts; standalone `/v1/audio/embeddings` and `/v1/audio/voiceprints/identify` route only to standalone `Kind::SpeakerEmbedding` models (never waking a GPU ASR pool or changing ASR `/v1/models` `surfaces`).
- **Pre-eviction validation & cold `model_key`:** `proxy` reads `weights_sha256` from `config.json` cold (child verifies SHA-256 on load) and calls the shared `validate_candidates_json` helper pre-eviction so bad payloads/mismatched `model_key` never evict an LLM.
- **Request bounds & conflict rule:** 32 MiB cap on `/v1/audio/embeddings` and `/v1/audio/voiceprints/identify`; max 1,000 inline candidates, 16 embeddings/candidate, and **4,096 total embeddings/request** (~9 MiB JSON worst-case, fitting comfortably inside 32 MiB); 20–30 s clean speech cap per diarized speaker; recording-level uniqueness check against duplicate speaker assignments.
- **Milestone D calibration:** LibriSpeech + VoxConverse/AMI (+ consented clips), locked for `< 1%` open-set 1:N false-ID at `N <= 50` with curves published to `N = 1,000`.

### Left to the builder
- Exact `config.json` field layout for `ecapa_tdnn_speaker` and whether BatchNorm1d parameters are folded at export time or applied at load time (whichever yields cleaner `< 1e-5` parity with SpeechBrain).
- Internal module layout within `crates/model/src/speaker_embedding/`, `crates/lunatic-asr/src/voice_id/`, and `crates/cli/src/voice_http.rs`.
- Exact energy-based fallback VAD heuristic when `SileroVad` is not loaded.
- Exact SIMD/micro-optimizations for CPU Conv1d/fbank if Milestone A/D profiling shows CPU latency needs tightening.
- Exact `proxy` cold-discovery JSON wording as long as it preserves existing `/v1/models` invariants.
