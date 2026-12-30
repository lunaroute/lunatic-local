# TinyASR Support on macOS (with Dynamic Language Packs & LRU Cache)

## Intent & Why

Add support for [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) to `lunatic-local` on macOS (and any CPU host). TinyASR provides 38 quantized INT4 Zipformer and Zapformer language packs (`*.tzf` / `*.tzf.gz`, ~30–38 MiB each, covering 75 languages) with exact word timestamps, built-in Silero VAD sentence segmentation, and a 3.7 MiB spoken language identifier (`tinylid.bin.gz`), running at ~120× realtime on Apple Silicon CPU (~100 MiB RAM per loaded pack) while leaving the Metal GPU free for LLMs and diarization.

Because TinyASR splits its 75 languages across 38 separate packs, loading all packs eagerly would consume ~3.8 GiB of RAM. Instead, `lunatic-local` will index pack headers without loading weights, detect spoken language on the fly with `tinylid` when `--lang` / `language` is omitted, and dynamically load/evict language packs through a bounded LRU cache.

## Goals

- Support both a **single pack** (`<pack>.tzf` / `<pack>.tzf.gz`) and a **pack directory** (e.g. `TelegramMessenger/TinyASR/models/` with 1..38 packs + `silero_vad.onnx[.gz]` + optional `tinylid.bin[.gz]` + optional `tinypar.tpar[.gz]`).
- Fast startup: parse only the ~2 KB TZF header (`TZF1`..`TZF7`) from each `.tzf` / `.tzf.gz` to discover its authoritative language codes without decompressing tensor payloads.
- Fast spoken language identification via `tinylid.bin[.gz]` (restricted to the languages present in the local directory) whenever `language` is omitted.
- Dynamic on-demand pack loading and unloading via a bounded LRU cache (default `2` packs ≈ ~200 MiB RAM, configurable via `LUNATIC_TINYASR_MAX_PACKS`).
- Full integration across `lunatic-asr`, `lunatic-local transcribe`, `lunatic-local serve` (`/v1/audio/transcriptions`), `lunatic-local proxy`, `probe --type asr`, and `catalog --type asr`.
- Exact word timestamps (`TimestampQuality::Exact`) so `--diarizer` (Nemotron-3-Diarization on Metal) and `--speaker-model` compose cleanly with TinyASR.

## Non-Goals

- No Metal GPU shader port of Zipformer or Zapformer.
- No loading of float32 training checkpoints (`checkpoints/float32/*/model.safetensors`).
- No automatic network downloads of missing packs from Hugging Face at runtime (strictly local/offline).
- No `/v1/audio/translations` support (returns HTTP 400, matching Cohere Transcribe 2.0 and Nemotron 3.5 ASR).

## Approaches Considered

1. **Approach A (Selected) — Wrap the upstream `tinyasr` Rust crate (pinned git revision, Apache-2.0, `#![deny(unsafe_code)]`, zero transitive dependencies) in `crates/lunatic-asr`**
   - Uses `tinyasr`'s existing ARM `i8mm`/`dotprod`/NEON (and x86 AVX-512/AVX2) kernels, Zipformer + Zapformer encoders, RNN-T beam=4 second-pass decoder, Silero VAD ONNX runner, `tinylid`, and `tinypar`.
   - Uses `flate2` (already in `Cargo.lock`) for `.gz` decompression.
   - Minimal new code: a thin TZF header reader, a dynamic pack registry + LRU cache, and `ModelFamily::TinyAsr` wiring.

2. **Approach B (Rejected) — Reimplement Zipformer, Zapformer, TZF1–7, RNN-T beam search, and `tinylid` natively in `crates/model` (CPU or Metal)**
   - Duplicates thousands of lines of two 6-stack transducer architectures and a custom int4 format.
   - At ~35 MiB weights, Metal GPU dispatch overhead will not meaningfully beat Apple Silicon ARM `i8mm`/`dotprod` CPU, and would contend with LLMs for GPU residency.

## Design

### 1. Crate & Dependency Wiring

- Pin `tinyasr = { git = "https://github.com/dkaraush/tinyasr", rev = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84" }` and `flate2 = "1"` in `crates/lunatic-asr/Cargo.toml`.
- Add `crates/lunatic-asr/src/tinyasr_engine.rs` implementing:
  - TZF header reader (`read_tzf_langs(path) -> Result<Vec<String>>`), reading magic `TZF1`..`TZF7`, `cfg` map, and `text` map (`lang.0`..`lang.(n-1)`) from the leading ~2 KB of a `.tzf` or streaming `GzDecoder` of a `.tzf.gz`.
  - Pack discovery (`discover_tinyasr(path) -> Result<Option<TinyAsrLayout>>`) for single `.tzf[.gz]` files and pack directories.
  - `TinyAsrEngine`: holds `vad_bytes: Vec<u8>`, optional `para_bytes: Vec<u8>`, optional `lid: tinyasr::lid::Model`, `packs: Vec<PackEntry>`, `lru: VecDeque<LoadedPack>`, `max_packs: usize`, `threads: usize`, `beam: usize`.

### 2. Model Inspection & `ModelFamily::TinyAsr`

- Add `ModelFamily::TinyAsr` (`as_str() -> "tinyasr"`) in `crates/lunatic-asr/src/lib.rs`.
- `inspect_model(path)` checks `discover_tinyasr(path)` for both files (`*.tzf`, `*.tzf.gz`) and directories containing at least one valid `*.tzf[.gz]` pack.
- Returns `ModelInfo`:
  - `family: ModelFamily::TinyAsr`
  - `arch: "tinyasr"`
  - `languages: TINYASR_LANGUAGES` (static list of the 75 TinyASR language codes)
  - `supports_streaming: true`
  - `timestamps: TimestampQuality::Exact`
  - `supports_translate: false`
  - `default_quant: "int4"`
- `choose_auto_backend`: `ModelFamily::TinyAsr` always selects `AutoChoice::Cpu` (CPU-native on Apple Silicon and other hosts). `AsrEngine::load` and `AsrEngine::load_cpu` both load `TinyAsrEngine` when `quant` is `None` or `"int4"` (rejecting other `--quant` values with a clear error).

### 3. Dynamic Pack Loading, `tinylid` Routing & Bounded LRU

- **Startup (`TinyAsrEngine::load`):**
  - Requires `silero_vad.onnx` or `silero_vad.onnx.gz` in the pack directory (or next to a single `.tzf[.gz]` file; also respects `LUNATIC_VAD_MODEL` if it points to a `.onnx[.gz]` file). Decompressed once into `vad_bytes` (~1.8 MiB).
  - Loads optional `tinylid.bin` / `tinylid.bin.gz` (~31 MiB RAM), attaches VAD via `lid.set_vad(&vad_bytes)`, and sets `lid.set_threads(threads)`.
  - Loads optional `tinypar.tpar` / `tinypar.tpar.gz` bytes (~0.7 MiB) to bind onto each loaded pack.
  - Indexes all `*.tzf` / `*.tzf.gz` packs via header-only parsing (`PackEntry { path, is_gz, langs }`).
  - If there is only 1 pack, loads it eagerly so corrupt files fail fast at startup. For multi-pack directories, packs load lazily on first request.
- **Per-request language selection:**
  1. If `options.language` is `Some(raw)` (trimmed, ignoring `"auto"`):
     - Split on `,` to support both a single language (`--lang de`) and a candidate shortlist (`--lang en,de,ru`).
     - Normalize each code (case-insensitive, `_`/`-` normalized, base-language prefix match like `"uz"` -> `"uz-Latn"`), deduplicate, and verify every candidate is covered by at least one local pack (else error clearly listing available local languages).
     - If 1 candidate: use it directly (skips `tinylid`).
     - If 2+ candidates: run `lid.detect(samples, &candidates)` using `tinylid` (requires `tinylid.bin[.gz]`; if missing, return a clear error). If `None` (silence / no speech), return an empty transcript without loading a pack.
  2. If `options.language` is `None` or `"auto"`:
     - If exactly 1 language is available across local packs, use it.
     - Else if `tinylid` is loaded, run `lid.detect(samples, &available_langs)`. If `None` (silence / no speech detected by VAD), return an empty transcript immediately without loading any pack.
     - Else return an error asking the caller to pass `--lang` / `language` or place `tinylid.bin[.gz]` in the model directory.
- **Pack tie-breaking & LRU cache:**
  - When multiple packs cover the chosen language (e.g. `en` in `en-ru-uk` and `en-es-it-pt`):
    1. Prefer a pack already resident in the LRU cache (avoids eviction and reload).
    2. Else prefer a single-language pack (`fa.tzf` over `en-fa.tzf`).
    3. Else pick the lexicographically first pack path (deterministic).
  - `max_packs` defaults to `2` (~200 MiB RAM), overridable via `LUNATIC_TINYASR_MAX_PACKS=<N>` (`N >= 1`). On cache miss when `lru.len() >= max_packs`, evict the oldest pack before loading the new one.
  - Thread count defaults to `LUNATIC_ASR_THREADS` or `min(available_parallelism, 4)`. Beam width defaults to `tinyasr::DEFAULT_BEAM` (`4`), overridable via `LUNATIC_TINYASR_BEAM`.

### 4. Transcription, Word Assembly & Diarization

- Runs `tinyasr::Transcription::new(&models, &lang, beam)`, feeds `samples`, calls `finish()`, and collects all `tinyasr::Word` items.
- Assembles `text` respecting `Word::join` (no leading space when `join == true`, preserving CJK/Khmer formatting) and emits `Vec<WordTimestamp>` with exact `start_s`/`end_s`.
- Update `check_diarizer` in `crates/cli/src/main.rs` so `--diarizer` is accepted with `ModelFamily::TinyAsr` when a GPU diarizer backend is available (TinyASR runs on CPU while Nemotron-3-Diarization runs on Metal).
- Add `tinyasr` entry to `crates/cli/src/catalog.rs` (and verify `crates/cli/src/probe.rs` surfaces it on `apple-silicon` and `x86-cpu`).

### 5. Testing & Verification

- **Unit tests (no external files):**
  - TZF header parsing for `TZF3`–`TZF7`, uncompressed and `.gz`, plus truncated/bad-magic rejection.
  - Directory & single-file discovery (`inspect_model`).
  - Language resolution, pack tie-breaking (resident-first, single-lang-first, lexicographical), and bounded LRU eviction order.
  - `Word::join` text assembly and `WordTimestamp` mapping.
  - `catalog` / `probe` assertions.
- **Live integration test (`#[ignore]`, `TINYASR_DIR=<models_dir>`):**
  - Multi-pack transcription (`en-ru-uk` + `fr-de` + `silero_vad.onnx.gz` + `tinylid.bin.gz`), explicit `--lang`, `tinylid` auto-detection, LRU eviction with `LUNATIC_TINYASR_MAX_PACKS=1`, and word timestamps.
