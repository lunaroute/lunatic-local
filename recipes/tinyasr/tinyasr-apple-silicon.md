# TinyASR (`TelegramMessenger/TinyASR`) on Apple Silicon

Run [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) natively in `lunatic-local` on Apple Silicon (M1–M5) with zero external inference dependencies. TinyASR provides 38 quantized INT4 **Zipformer2** and **Zapformer** language packs (~30–38 MiB each, 75 languages) with exact word timestamps, Silero VAD sentence chunking, and `tinylid` spoken language detection — running entirely on CPU (`i8mm` `smmla` on M2–M5, `dotprod` `sdot` on M1) so the Metal GPU stays free for LLMs and Nemotron-3-Diarization.

---

## 1. Download Packs & Companions

Download one or more language packs plus `silero_vad.onnx.gz` (required) and `tinylid.bin.gz` (optional, enables automatic language detection across packs):

```bash
mkdir -p models/tinyasr
hf download TelegramMessenger/TinyASR \
  models/silero_vad.onnx.gz \
  models/tinylid.bin.gz \
  models/en-ru-uk.tzf.gz \
  models/fr-de.tzf.gz \
  models/ko.tzf.gz \
  --local-dir models/tinyasr
```

> **Tip:** Both `.tzf.gz` and uncompressed `.tzf` files work out of the box. Decompressing packs (`gunzip models/tinyasr/*.tzf.gz`) roughly halves cold pack-switch time (~260 ms → ~140 ms).

---

## 2. How Dynamic Pack Loading & `tinylid` Work

- **Fast startup:** When pointed at a pack directory, `lunatic-local` reads only the ~2 KiB `TZF1`–`TZF7` header from each `.tzf`/`.tzf.gz` file to index its languages without decompressing weights.
- **Language selection (`--lang` / HTTP `language`):**
  - **Single (`--lang de`):** skips `tinylid`, loads the pack covering `de`, and transcribes directly.
  - **Shortlist (`--lang en,de,ru`):** validates each code against local packs, runs `tinylid` restricted to just those candidates, then loads the winning pack.
  - **Omitted or `auto`:** uses the sole language if only 1 exists locally; otherwise runs `tinylid` across all locally available languages (returns empty on silence without loading a pack).
- **Bounded LRU pack cache:** Packs load on demand and stay in a bounded LRU cache (default `2` packs ≈ ~200 MiB RAM; override with `LUNATIC_TINYASR_MAX_PACKS=<N>`). When multiple local packs cover the same language (e.g. `en`), an already-resident pack is preferred first, then a single-language pack, then lexicographical order.
- **Environment knobs:**
  - `LUNATIC_TINYASR_MAX_PACKS` (default `2`): max resident packs in LRU.
  - `LUNATIC_TINYASR_BEAM` (default `4`): RNN-T/TDT beam width (`1` = greedy).
  - `LUNATIC_ASR_THREADS` (default `min(cpus, 4)`): worker thread count.

---

## 3. CLI, HTTP Server & Diarization

```bash
# Single file or multi-pack directory
./lunatic-local transcribe models/tinyasr/models audio.wav
./lunatic-local transcribe models/tinyasr/models audio.wav --lang en,de
./lunatic-local transcribe models/tinyasr/models/en-ru-uk.tzf.gz audio.wav --lang en

# HTTP server (OpenAI /v1/audio/transcriptions; /v1/audio/translations returns 400)
./lunatic-local serve models/tinyasr/models --host 127.0.0.1 --port 8080

curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F response_format=verbose_json

# With Nemotron-3-Diarization on Metal GPU (TinyASR runs on CPU, diarizer on Metal)
./lunatic-local serve models/tinyasr/models \
  --diarizer models/Nemotron-3-Diarization \
  --host 127.0.0.1 --port 8080
```

---

## 4. Proxy Mode (`models.yaml`)

`lunatic-local proxy` accepts both a TinyASR pack directory and a single `.tzf`/`.tzf.gz` file, with optional `diarizer` and `speaker_model`:

```yaml
models:
  tinyasr:
    path: ./models/tinyasr/models
  tinyasr-en:
    path: ./models/tinyasr/models/en-ru-uk.tzf.gz

groups:
  audio:
    models: [tinyasr]
    diarizer:
      path: ./models/Nemotron-3-Diarization
```

Validate with `./lunatic-local proxy models.yaml --check`.

---

## 5. Measured Performance (Apple M4, 10-core, `--release`, 4 threads, `beam = 4`)

Measured via `crates/lunatic-asr/tests/tinyasr_live.rs` with `tinylid` auto-detection enabled on every turn across Zipformer2 (`en-ru-uk.tzf.gz`, `fr-de.tzf.gz`) and Zapformer (`ko.tzf.gz`):

| Workload (`LUNATIC_TINYASR_MAX_PACKS=2`, `tinylid` auto-LID) | Audio | Elapsed | RTFx |
|---|---:|---:|---:|
| Warm LRU hit — English (Zipformer2) | 5.05 s | **130.3 ms** | **38.7× RT** |
| Warm LRU hit — German (Zipformer2) | 4.64 s | **122.3 ms** | **38.0× RT** |
| Warm LRU hit — Korean (Zapformer) | 3.96 s | **108.0 ms** | **36.6× RT** |
| Cold pack switch — English (incl. `.tzf.gz` gunzip + load) | 5.05 s | **265.6 ms** | **19.0× RT** |
| Cold pack switch — German (incl. `.tzf.gz` gunzip + load) | 4.64 s | **253.5 ms** | **18.3× RT** |
| Cold pack switch — Korean (incl. `.tzf.gz` gunzip + load) | 3.96 s | **254.0 ms** | **15.6× RT** |

Run the live flip-flop LRU & diarization test yourself:

```bash
TINYASR_DIR=models/tinyasr/models \
TINYASR_EN_WAV=en.wav TINYASR_DE_WAV=de.wav TINYASR_KO_WAV=ko.wav \
cargo test --release --features metal -p lunatic-asr --test tinyasr_live -- --ignored --nocapture --test-threads=1
```
