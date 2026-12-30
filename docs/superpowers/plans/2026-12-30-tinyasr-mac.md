# TinyASR macOS Support Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add `TelegramMessenger/TinyASR` (Zipformer + Zapformer `.tzf`/`.tzf.gz` packs) to `lunatic-local` on macOS (and any CPU host) with fast TZF header indexing, `tinylid` spoken language detection (supporting omitted/`auto`, single `--lang`, and comma-separated `--lang en,de,ru` candidate lists), dynamic pack loading with a bounded LRU cache, and full `transcribe` / `serve` / `proxy` / `--diarizer` / `catalog` / `probe` integration.

**Architecture:** Wrap the Apache-2.0 `tinyasr` Rust crate (pinned rev `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`, zero transitive deps, `#![deny(unsafe_code)]`) and `flate2` in a new `crates/lunatic-asr/src/tinyasr_engine.rs` module, expose it through `ModelFamily::TinyAsr` in `crates/lunatic-asr/src/lib.rs`, allow exact-timestamp diarization in `crates/lunatic-asr/src/diar.rs`, accept single `.tzf[.gz]` files in `crates/cli/src/proxy/registry.rs`, and add `tinyasr` to `crates/cli/src/catalog.rs` and `AGENTS.md`.

**Tech Stack:** Rust (edition 2024), `tinyasr` (git rev `c2e03f26442ab2e4b9e14c3919a85eede2f86d84`), `flate2 = "1"` (already in `Cargo.lock`).

**Spec:** `docs/superpowers/specs/2026-12-30-tinyasr-mac-design.md`

## Global Constraints

- Pin `tinyasr` to exact git revision `c2e03f26442ab2e4b9e14c3919a85eede2f86d84` (`Apache-2.0`, zero transitive deps) and use `flate2 = "1"` (already in `Cargo.lock`).
- Strictly local/offline at runtime — never download packs over the network.
- `ModelFamily::TinyAsr` reports `arch = "tinyasr"`, `timestamps = TimestampQuality::Exact`, `supports_streaming = true`, `supports_translate = false`, `default_quant = "int4"`.
- Default LRU capacity = `2` packs (`LUNATIC_TINYASR_MAX_PACKS >= 1` override); default threads = `LUNATIC_ASR_THREADS` or `min(available_parallelism, 4)`; default beam = `tinyasr::DEFAULT_BEAM` (`4`, `LUNATIC_TINYASR_BEAM >= 1` override).
- Keep `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` in lockstep; update `AGENTS.md` in the same change.

## Review Focus

- **Truncated or corrupted `.tzf` / `.tzf.gz` file:** `read_tzf_langs` and `discover_tinyasr` must return a clean `Err` (or `Ok(None)` for non-TZF files during `inspect_model`), never panic on short/invalid headers or corrupt gzip streams.
- **Overlapping language packs (e.g. `en` in `en-ru-uk` and `en-es-it-pt`):** Pack selection must prefer an already-resident LRU pack first (no unnecessary eviction/reload), then a single-language pack, then lexicographical path order.
- **Silence / no-speech audio with `tinylid` auto-detection:** When `lid.detect(...)` returns `None`, `TinyAsrEngine::transcribe` must return an empty transcript (`""`, empty words) without loading a pack or returning an error.
- **Comma-separated `--lang` with an unsupported code or missing `tinylid`:** `--lang en,xx` must fail with a clear error listing local languages; `--lang en,de` without `tinylid.bin[.gz]` must fail with a clear error explaining `tinylid.bin[.gz]` is required.
- **Proxy YAML with both a pack directory and a single `.tzf[.gz]` file:** `proxy --check` must inspect both cleanly without trying to parse `.tzf[.gz]` as GGUF, reject `ctx` on TinyASR models, and support `diarizer` attachment.

---

### Task 1: Add `tinyasr` + `flate2` dependencies and implement `TinyAsrEngine` (TZF header parser, discovery, `tinylid` routing, bounded LRU, transcription)

**Files:**
- Modify: `crates/lunatic-asr/Cargo.toml`
- Create: `crates/lunatic-asr/src/tinyasr_engine.rs`
- Modify: `crates/lunatic-asr/src/lib.rs` (add `pub mod tinyasr_engine;`)

**Interfaces:**
- Produces in `crates/lunatic-asr/src/tinyasr_engine.rs`:
  - `pub const TINYASR_LANGUAGES: &[&str]` (all 75 TinyASR language codes)
  - `pub struct TinyAsrLayout { pub name: String, pub root: PathBuf, pub packs: Vec<PackEntry>, pub vad_path: Option<PathBuf>, pub lid_path: Option<PathBuf>, pub para_path: Option<PathBuf> }`
  - `pub struct PackEntry { pub path: PathBuf, pub is_gz: bool, pub langs: Vec<String> }`
  - `pub fn read_tzf_langs(path: &Path) -> Result<Vec<String>>`
  - `pub fn discover_tinyasr(path: &Path) -> Result<Option<TinyAsrLayout>>`
  - `pub struct TinyAsrEngine`
  - `impl TinyAsrEngine { pub fn load(path: &Path) -> Result<Self>; pub fn available_languages(&self) -> Vec<String>; pub fn loaded_pack_count(&self) -> usize; pub fn transcribe(&mut self, pcm_16k_mono: &[f32], lang: Option<&str>) -> Result<(String, CohereTiming)>; }`

- [ ] **Step 1: Add `tinyasr` and `flate2` to `crates/lunatic-asr/Cargo.toml`**

Add:
```toml
flate2 = "1"
tinyasr = { git = "https://github.com/dkaraush/tinyasr", rev = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84" }
```
Verify `cargo check --features metal -p lunatic-asr` resolves the crate cleanly.

- [ ] **Step 2: Write unit tests in `crates/lunatic-asr/src/tinyasr_engine.rs`**

Add `#[cfg(test)] mod tests` testing:
1. `tzf_header_reads_plain_and_gzip_and_rejects_bad_magic`: build synthetic minimal `TZF3` and `TZF7` headers (plain and gzipped via `flate2::write::GzEncoder`), verify `read_tzf_langs` returns `["en", "ru", "uk"]`; verify truncated and wrong-magic files return `Err`.
2. `discover_tinyasr_handles_single_file_and_pack_directory`: tempdir with `en-ru-uk.tzf.gz`, `fr-de.tzf`, `silero_vad.onnx.gz`, `tinylid.bin.gz`, `tinypar.tpar.gz` — verify both directory discovery and single-file discovery populate `packs`, `vad_path`, `lid_path`, `para_path`, and ignore non-TZF files.
3. `select_pack_prefers_resident_then_single_lang_then_lex`: verify tie-breaking for `"en"` across `en-es-it-pt.tzf.gz` and `en-ru-uk.tzf.gz` (resident wins when loaded; single-lang `fa.tzf` beats `en-fa.tzf`; lex order otherwise).
4. `parse_lang_candidates_handles_single_multi_auto_and_errors`: verify `None`/`Some("auto")` -> all local langs; `Some("de")` -> `["de"]`; `Some("en, de, ru")` -> `["en", "de", "ru"]`; `Some("uz")` matches `"uz-Latn"`; `Some("en,xx")` returns `Err` listing available languages.
5. `lru_cache_evicts_oldest_and_promotes_hits`: test the LRU eviction helper directly with `max_packs = 2` (insert A, insert B, touch A, insert C -> B evicted, A + C remain).
6. `assemble_words_respects_join_flag`: verify `Word { text: "Hello", join: false }`, `Word { text: "world", join: false }` -> `"Hello world"`, and CJK `join: true` words concatenate without spaces while preserving `WordTimestamp` `start_s`/`end_s`.

- [ ] **Step 3: Implement `crates/lunatic-asr/src/tinyasr_engine.rs`**

Implement:
- `read_tzf_langs(path: &Path) -> Result<Vec<String>>`: stream-read magic (`TZF1`..`TZF7`), `cfg` table (`u32` count of `(u16-prefixed UTF-8 key, i32 val)`), and for `TZF3`..`TZF7` the `text` table (`u32` count of `(u16-prefixed UTF-8 key, u16-prefixed UTF-8 val)`), collecting `lang.0`, `lang.1`, ... up to `n_langs` (or sorted `lang.<idx>` keys). Support `.gz` via `flate2::read::GzDecoder`.
- `discover_tinyasr(path: &Path) -> Result<Option<TinyAsrLayout>>`:
  - If `path.is_file()` and filename ends with `.tzf` or `.tzf.gz`: parse header; look in parent dir for `silero_vad.onnx` / `silero_vad.onnx.gz`, `tinylid.bin` / `tinylid.bin.gz`, `tinypar.tpar` / `tinypar.tpar.gz`.
  - If `path.is_dir()`: scan entries ending with `.tzf` or `.tzf.gz` (sorted by path), parse headers, return `Ok(None)` if zero packs found; also detect `silero_vad.onnx[.gz]`, `tinylid.bin[.gz]`, `tinypar.tpar[.gz]`.
- `TinyAsrEngine`:
  - `load(path)`: resolve `TinyAsrLayout`, read & decompress `silero_vad.onnx[.gz]` (checking `LUNATIC_VAD_MODEL` fallback if `.onnx[.gz]` and not found in dir), load optional `tinylid.bin[.gz]` (`lid.set_vad(&vad_bytes)`, `lid.set_threads(threads)`), read optional `tinypar.tpar[.gz]`, read `LUNATIC_TINYASR_MAX_PACKS` (default `2`), `LUNATIC_ASR_THREADS` (default `min(available_parallelism, 4)`), `LUNATIC_TINYASR_BEAM` (default `tinyasr::DEFAULT_BEAM`). If `packs.len() == 1`, load that single pack eagerly.
  - `transcribe(&mut self, pcm_16k_mono, lang)`:
    - Parse `lang` candidates (None/`"auto"` vs single vs comma-separated list).
    - Resolve exact language: 1 candidate -> direct; 2+ candidates -> require `lid`, run `lid.detect(pcm_16k_mono, &cand_refs)`; if `None` (silence), return `Ok((String::new(), CohereTiming { ... }))` without loading any pack.
    - Select pack index (resident-first -> single-lang -> lex), promote or load into bounded LRU (evicting oldest if `lru.len() >= max_packs`; `.tzf` uses `Models::load_file`, `.tzf.gz` decompresses and uses `Models::load`; bind `tinypar` if present; `set_threads`).
    - Run `tinyasr::Transcription::new(models, &resolved_lang, self.beam)`, `push(pcm_16k_mono)`, `finish()`, collect `Vec<tinyasr::Word>`, assemble text + `Vec<WordTimestamp>`, populate `CohereTiming` (`total_ms`, `audio_s`, `words`, `timestamps_estimated: false`).

- [ ] **Step 4: Run unit tests to verify they pass**

Run: `cargo test --features metal -p lunatic-asr --lib tinyasr_engine`
Expected: all 6 unit tests PASS.

- [ ] **Step 5: Commit**

```bash
git add Cargo.lock crates/lunatic-asr/Cargo.toml crates/lunatic-asr/src/tinyasr_engine.rs crates/lunatic-asr/src/lib.rs
git commit -m "feat(asr): add TinyAsrEngine with TZF header indexing, tinylid routing, and LRU packs"
```

---

### Task 2: Wire `ModelFamily::TinyAsr` into `lunatic-asr` (`inspect_model`, `AsrEngine`, `diarization_support`)

**Files:**
- Modify: `crates/lunatic-asr/src/lib.rs`
- Modify: `crates/lunatic-asr/src/diar.rs`

**Interfaces:**
- Consumes: `crate::tinyasr_engine::{discover_tinyasr, TinyAsrEngine, TINYASR_LANGUAGES}`
- Produces: `ModelFamily::TinyAsr` handled in `inspect_model`, `choose_auto_backend`, `AsrEngine::load`, `AsrEngine::load_cpu`, `AsrEngine::transcribe`, and `diarization_support`.

- [ ] **Step 1: Write failing unit tests in `crates/lunatic-asr/src/lib.rs` and `crates/lunatic-asr/src/diar.rs`**

In `crates/lunatic-asr/src/lib.rs`:
- `inspect_model_detects_tinyasr_file_and_dir`: create a tempdir with a minimal valid `TZF3` file (`en-ru-uk.tzf`), assert `inspect_model(dir)` and `inspect_model(file)` both return `Some(info)` with `family == ModelFamily::TinyAsr`, `arch == "tinyasr"`, `timestamps == TimestampQuality::Exact`, `!supports_translate`, `default_quant == "int4"`.
- In `choose_auto_backend` test: assert `choose_auto_backend(ModelFamily::TinyAsr, true, true, true)` returns `AutoChoice::Cpu` (CPU-native even when GPU is present).
In `crates/lunatic-asr/src/diar.rs`:
- Assert `diarization_support(&info("tinyasr", ModelFamily::TinyAsr)).is_ok()`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --features metal -p lunatic-asr --lib inspect_model`
Expected: FAIL (missing `ModelFamily::TinyAsr`).

- [ ] **Step 3: Wire `ModelFamily::TinyAsr` in `crates/lunatic-asr/src/lib.rs` and `crates/lunatic-asr/src/diar.rs`**

- Add `ModelFamily::TinyAsr` (`"tinyasr"`), `BackendEngine::TinyAsr(TinyAsrEngine)`.
- In `inspect_model(path)`: check `tinyasr_engine::discover_tinyasr(path)?` (before `config.json` check so both `.tzf[.gz]` files and pack directories are detected).
- In `choose_auto_backend`: return `AutoChoice::Cpu` for `ModelFamily::TinyAsr`.
- In `AsrEngine::load_cpu` and `AsrEngine::load`: validate `quant` is `None` or `"int4"` (case-insensitive), load `TinyAsrEngine::load(dir)?`. If an explicit GPU `device` ordinal is passed for `TinyAsr`, return a clear error noting TinyASR is CPU-only (omit `--device` or pass `--device cpu`).
- In `AsrEngine::transcribe`: dispatch `BackendEngine::TinyAsr(e) => e.transcribe(pcm_16k_mono, lang)`.
- In `crates/lunatic-asr/src/diar.rs`: `diarization_support` already checks `info.timestamps == TimestampQuality::Exact` (or `ModelFamily` match — verify and include `ModelFamily::TinyAsr`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --features metal -p lunatic-asr --lib`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/lunatic-asr/src/lib.rs crates/lunatic-asr/src/diar.rs
git commit -m "feat(asr): wire ModelFamily::TinyAsr into AsrEngine and diarization"
```

---

### Task 3: Wire TinyASR into `proxy`, `catalog`, `probe`, and `AGENTS.md`

**Files:**
- Modify: `crates/cli/src/proxy/registry.rs`
- Modify: `crates/cli/src/catalog.rs`
- Modify: `AGENTS.md`

**Interfaces:**
- Consumes: `lunatic_asr::inspect_model(path)` (now supporting both pack directories and single `.tzf[.gz]` files)

- [ ] **Step 1: Write failing tests in `crates/cli/src/proxy/registry.rs` and `crates/cli/src/catalog.rs`**

- In `crates/cli/src/proxy/registry.rs` tests: add `inspect_model_accepts_tinyasr_dir_and_single_tzf_file` (tempdir with minimal `TZF3` file; assert `proxy` config validation accepts both the directory and the `.tzf` file as ASR models, rejects `ctx`, and advertises `audio/transcriptions`).
- In `crates/cli/src/catalog.rs` tests: assert `"tinyasr"` appears in `catalog --hardware apple-silicon --type asr --json` with `arch == "tinyasr"` and `transcribes == true`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --features metal -p lunatic-local --lib tinyasr`
Expected: FAIL.

- [ ] **Step 3: Implement proxy file inspection, catalog entry, and `AGENTS.md` docs**

- In `crates/cli/src/proxy/registry.rs` `inspect_model`: before `Gguf::open_header_only(path)` on the file branch, call `if let Some(info) = lunatic_asr::inspect_model(path)? { ensure!(model.ctx.is_none(), ...); return Ok(Facts::Asr(info)); }`.
- In `crates/cli/src/catalog.rs`: add `ModelSpec` for `id: "tinyasr"` (`name: "TinyASR (TelegramMessenger)"`, `kind: ModelKind::Asr`, `arch: "tinyasr"`, `params: "38 INT4 Zipformer/Zapformer packs (75 languages)"`, `fixed_gib: 0.14`, `quants: &[QuantEntry { name: "int4", weights_gib: 0.035, recommended: true, min_tp: 1, hardware_ids: ALL_HW_PLUS_CPU, ... }]`).
- Update `AGENTS.md` to document `TinyASR` (single `.tzf[.gz]` or multi-pack directory, `--lang en,de,ru` / `tinylid` auto-detection, `LUNATIC_TINYASR_MAX_PACKS`, `proxy` YAML usage).

- [ ] **Step 4: Run full check & unit tests**

Run:
```bash
cargo test --features metal -p lunatic-asr --lib
cargo test --features metal -p lunatic-local --lib
cargo check --workspace --tests --features metal
```
Expected: all tests PASS and workspace compiles cleanly.

- [ ] **Step 5: Commit**

```bash
git add crates/cli/src/proxy/registry.rs crates/cli/src/catalog.rs AGENTS.md
git commit -m "feat(cli): support TinyASR in proxy YAML, catalog, probe, and docs"
```

---

### Task 4: Add live multi-pack integration test & verify on real `TelegramMessenger/TinyASR` packs on this Mac

**Files:**
- Create: `crates/lunatic-asr/tests/tinyasr_live.rs`

**Interfaces:**
- Consumes: `lunatic_asr::{inspect_model, AsrEngine, TranscribeOptions, ModelFamily, TimestampQuality}`

- [ ] **Step 1: Create `crates/lunatic-asr/tests/tinyasr_live.rs`**

Add `#[ignore = "set TINYASR_DIR to a directory with *.tzf[.gz], silero_vad.onnx[.gz], and tinylid.bin[.gz]"]` integration test verifying:
1. `inspect_model` detects the pack directory as `ModelFamily::TinyAsr`.
2. Explicit `--lang en` transcribes an English WAV and produces exact word timestamps.
3. Comma-separated `--lang en,de` and omitted `language: None` (`tinylid` auto-detect) transcribe accurately.
4. With `LUNATIC_TINYASR_MAX_PACKS=1`, switching between two language packs (e.g. `en` -> `de` -> `en`) dynamically loads and evicts packs without error.

- [ ] **Step 2: Run live verification against real HuggingFace `TelegramMessenger/TinyASR` packs (downloaded into `/tmp/tinyasr-test`)**

Download `en-ru-uk.tzf.gz`, `fr-de.tzf.gz`, `silero_vad.onnx.gz`, `tinylid.bin.gz` to `/tmp/tinyasr-test`, run `TINYASR_DIR=/tmp/tinyasr-test cargo test --release --features metal -p lunatic-asr --test tinyasr_live -- --ignored --nocapture`, and also smoke-test `lunatic-local transcribe` and `lunatic-local proxy --check`.

- [ ] **Step 3: Commit**

```bash
git add crates/lunatic-asr/tests/tinyasr_live.rs
git commit -m "test(asr): add live multi-pack TinyASR integration test"
```
