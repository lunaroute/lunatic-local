# TinyASR (`TelegramMessenger/TinyASR`) on x86_64 CPU (AMD Strix Point / AVX-512 / AVX2)

Run [`TelegramMessenger/TinyASR`](https://huggingface.co/TelegramMessenger/TinyASR) natively on x86_64 CPUs with runtime-dispatched 5-tier SIMD (**AVX-512 VNNI → AVX-512 → AVX2 + AVX-VNNI → AVX2 + FMA → portable scalar fallback**). TinyASR runs 38 quantized INT4 **Zipformer2** and **Zapformer** language packs (~30–38 MiB each, 75 languages) with exact word timestamps, Silero VAD sentence chunking, and `tinylid` spoken language detection while leaving the GPU completely free for LLMs and Nemotron-3-Diarization.

---

## 1. Runtime SIMD Dispatch & Fallbacks

On x86_64, `lunatic-local` probes CPUID once and automatically selects the fastest supported path over a shared 16-column × 8-K INT4/INT8 panel layout (plus `NR=16` F32 panels, vectorized activations, and a lock-free per-worker spin-then-park pool):

| Priority | Tier | Required CPUID Features | INT4 / INT8 GEMM | F32 GEMM & Activations |
|---:|---|---|---|---|
| 1 | `avx512+vnni` | `avx512f + bw + dq + vl + avx512vnni` *(Zen 4/5, Ice Lake+)* | 512-bit `vpdpbusd` (`6×32`, `4×16`, `1×16`) | 512-bit AVX-512F FMA |
| 2 | `avx512` | `avx512f + bw + dq + vl` *(Skylake-X / `LUNATIC_ASR_VNNI=0`)* | 512-bit `vpmaddubsw` + `vpmaddwd` (exact `abs`+`mask_sub` for i8) | 512-bit AVX-512F FMA |
| 3 | `avx2+vnni` | `avx2 + fma + avxvnni` *(Alder Lake+ / forced `avx2` on Zen 5)* | 256-bit `vpdpbusd` (`4×16`, `1×16`) | 256-bit AVX2 + FMA |
| 4 | `avx2` | `avx2 + fma` *(Haswell / Zen 1–3 / `LUNATIC_ASR_VNNI=0`)* | 256-bit `vpmaddubsw` + `vpmaddwd` (exact `abs`+`sign` for i8) | 256-bit AVX2 + FMA |
| 5 | `scalar` | Any x86_64 | Portable scalar over identical panels | Portable scalar |

### Environment Overrides
- `LUNATIC_ASR_SIMD=auto|scalar|avx2|avx512` (default `auto`; fails closed if forced tier is unsupported by CPUID)
- `LUNATIC_ASR_VNNI=auto|0|1` (default `auto`; `0` forces non-VNNI fallback within AVX-512 or AVX2)
- `LUNATIC_ASR_THREADS=<N>` (default `min(physical cores, 8)`, using the same physical-core / Linux hybrid-L3 budget as the other CPU ASR engines; previously `min(cpus, 4)`)
- `LUNATIC_TINYASR_MAX_PACKS=<N>` (default `2`, ~200 MiB RAM)
- `LUNATIC_TINYASR_BEAM=<N>` (default `4`; `1` = greedy)
- `LUNATIC_TINYASR_TIMING=1` (prints per-stage `vad`, `lid`, `load`, `mel`, `embed`, `stacks`, `dec` breakdown to stderr)
- `LUNATIC_TINYASR_PARA=0` (disables `tinypar` paragraph / line-break formatting; on by default when `tinypar.tpar[.gz]` sits next to the packs)
- `LUNATIC_TINYASR_CACHE=0` (disables the decompressed-file cache) / `LUNATIC_TINYASR_CACHE_DIR=<dir>` (override its directory): a `.gz` payload is gunzipped once and written atomically next to itself as `<name>.cache` (`en-ru-uk.tzf.gz` → `en-ru-uk.tzf.cache`, `silero_vad.onnx.gz` → `silero_vad.onnx.cache`, `tinylid.bin.gz` → `tinylid.bin.cache`); the cache is reused while it is at least as new as the `.gz` (a newer `.gz` invalidates it, a corrupt pack cache is rebuilt) and is never picked up as a pack (`*.tzf`/`*.tzf.gz` only) or a companion

---

## 2. Quick Start (CLI, HTTP Server & Vulkan Diarization)

```bash
# Download packs + companions (~105 MiB for 3 packs)
mkdir -p models/tinyasr
for f in silero_vad.onnx.gz tinylid.bin.gz tinypar.tpar.gz en-ru-uk.tzf.gz fr-de.tzf.gz ko.tzf.gz; do
  curl -fsSL "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models/$f" \
    -o "models/tinyasr/$f"
done

# Transcribe (single pack or multi-pack directory with automatic tinylid language detection)
./lunatic-local transcribe models/tinyasr audio.wav
./lunatic-local transcribe models/tinyasr audio.wav --lang en,de
./lunatic-local transcribe models/tinyasr/en-ru-uk.tzf.gz audio.wav --lang en

# Persistent HTTP server + Nemotron-3-Diarization on AMD Radeon 890M Vulkan GPU
./lunatic-local serve models/tinyasr \
  --diarizer models/nemotron-3-diarization \
  --host 127.0.0.1 --port 8080

curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav \
  -F response_format=verbose_json \
  -F diarize=true
```

---

## 3. Measured Performance — AMD Ryzen AI 9 HX 370 (Zen 5 Strix Point)

Hardware: AMD Ryzen AI 9 HX 370 (12C / 24T, AVX-512 VNNI + Radeon 890M RADV Vulkan), `--release`, `beam = 4`, 11.00 s JFK clip (`jfk.wav`, 16 kHz mono). All 5 SIMD tiers produced character-for-character identical transcripts on both Zipformer2 (`en-ru-uk.tzf.gz`) and Zapformer (`ko.tzf.gz`).

### 5-Tier SIMD Comparison (4 threads, warm single pack)

| Architecture / Pack | Tier | Elapsed | RTFx | `vad` | `enc` (`embed+stacks`) | `dec` |
|---|---|---:|---:|---:|---:|---:|
| **Zipformer2** (`en-ru-uk`, `--lang en`) | `scalar` | 1,151.2 ms | 9.6× RT | 15.7 ms | 894.9 ms | 238.3 ms |
| **Zipformer2** (`en-ru-uk`, `--lang en`) | `avx2` (no VNNI) | 121.8 ms | **90.3× RT** | 7.4 ms | 82.5 ms | 29.5 ms |
| **Zipformer2** (`en-ru-uk`, `--lang en`) | `avx512` (no VNNI) | 112.7 ms | **97.6× RT** | 6.5 ms | 74.2 ms | 29.6 ms |
| **Zipformer2** (`en-ru-uk`, `--lang en`) | `avx2+vnni` | 109.7 ms | **100.3× RT** | 6.9 ms | 72.2 ms | 28.2 ms |
| **Zipformer2** (`en-ru-uk`, `--lang en`) | **`avx512+vnni`** | **98.7 ms** | **111.5× RT** | 6.5 ms | 62.9 ms | 27.0 ms |
| **Zapformer** (`ko`, `--lang ko`) | `scalar` | 1,199.6 ms | 9.2× RT | 15.7 ms | 880.5 ms | 301.7 ms |
| **Zapformer** (`ko`, `--lang ko`) | `avx2` (no VNNI) | 146.5 ms | **75.1× RT** | 7.4 ms | 96.7 ms | 40.7 ms |
| **Zapformer** (`ko`, `--lang ko`) | `avx512` (no VNNI) | 143.9 ms | **76.5× RT** | 6.6 ms | 97.1 ms | 38.7 ms |
| **Zapformer** (`ko`, `--lang ko`) | `avx2+vnni` | 129.8 ms | **84.8× RT** | 6.9 ms | 84.5 ms | 36.8 ms |
| **Zapformer** (`ko`, `--lang ko`) | **`avx512+vnni`** | **114.4 ms** | **96.1× RT** | 6.5 ms | 73.3 ms | 32.8 ms |

### Multi-Pack Auto-LID (`tinylid`) & Dynamic LRU Flip-Flop (`LUNATIC_TINYASR_MAX_PACKS=2`)

Measured via `tinyasr_live` on three real human speech clips (`PolyAI/minds14` EN `10.84 s`, DE `5.85 s`, KO `5.21 s`, resampled to 16 kHz mono) across `en-ru-uk.tzf.gz`, `fr-de.tzf.gz`, and `ko.tzf.gz` (`avx512+vnni`, 4 threads, `beam = 4`), omitting `--lang` on every call so `tinylid` runs each time:

| Step | LRU Event (`MAX_PACKS=2`) | Detected Lang / Arch | Audio | Elapsed | RTFx | Transcript |
|---:|---|---|---:|---:|---:|---|
| 0 | Cold load `en-ru-uk.tzf.gz` | `en` (Zipformer2) | 10.84 s | 199.7 ms | 54.3× RT | *"I would like to set up a joint account with my partner. How do I proceed with doing that?"* |
| 1 | Cold load `fr-de.tzf.gz` | `de` (Zipformer2) | 5.85 s | 156.1 ms | 37.5× RT | *"Ich möchte gerne Geld auf mein Konto einzahlen."* |
| 2 | **Warm LRU hit** | `en` (Zipformer2) | 10.84 s | **66.8 ms** | **162.2× RT** | *(exact match)* |
| 3 | **Warm LRU hit** | `de` (Zipformer2) | 5.85 s | **27.9 ms** | **209.8× RT** | *(exact match)* |
| 4 | Cold load `ko.tzf.gz` *(evicts `en`)* | `ko` (Zapformer) | 5.21 s | 190.8 ms | 27.3× RT | *"ATM의 돈을 인출하고 싶은데 최대 금액이 얼마인지요."* |
| 5 | **Warm LRU hit** | `de` (Zipformer2) | 5.85 s | **28.9 ms** | **202.2× RT** | *(exact match)* |
| 6 | **Warm LRU hit** | `ko` (Zapformer) | 5.21 s | **44.5 ms** | **117.1× RT** | *(exact match)* |
| 7 | Cold reload `en-ru-uk.tzf.gz` *(evicts `de`)* | `en` (Zipformer2) | 10.84 s | 206.8 ms | 52.4× RT | *(exact match)* |

### Thread Scaling & Live HTTP + Vulkan Diarization (`avx512+vnni`)

| Mode | Threads | Audio | Elapsed | RTFx | Notes |
|---|---:|---:|---:|---:|---|
| Zipformer2 warm (`jfk.wav`, `--lang en`) | 1 | 11.00 s | 169.2 ms | 65.0× RT | single Zen 5 core |
| Zipformer2 warm (`jfk.wav`, `--lang en`) | 2 | 11.00 s | 127.3 ms | 86.4× RT | |
| Zipformer2 warm (`jfk.wav`, `--lang en`) | 4 | 11.00 s | 98.7 ms | 111.5× RT | pre-default count |
| Zipformer2 warm (`jfk.wav`, `--lang en`) | 6 | 11.00 s | 91.0 ms | 120.8× RT | |
| Zipformer2 warm (`jfk.wav`, `--lang en`) | 8 *(default)* | 11.00 s | **88.3 ms** | **124.6× RT** | leaves 4 cores free (12-thread box) |
| Zipformer2 warm (`jfk.wav`, `--lang en`) | 12 | 11.00 s | **86.6 ms** | **127.1× RT** | |
| HTTP `/v1/audio/transcriptions` warm auto-LID (DE) | 4 | 5.85 s | **29.9 ms** | **195.4× RT** | `verbose_json` |
| HTTP `/v1/audio/transcriptions` warm auto-LID (KO) | 4 | 5.21 s | **49.9 ms** | **104.3× RT** | Zapformer `verbose_json` |
| HTTP 2-speaker EN dialogue + auto-LID + **Vulkan Nemotron-3-Diarization** (warm) | 4 | 22.84 s | **181.1 ms** | **126.1× RT** | `speakers = 2`, `asr_enc = 80.2 ms`, `asr_dec = 43.3 ms`, `vulkan_diar = 28.4 ms` on Radeon 890M |

---

## 3b. Measured Performance — Intel Core Ultra X7 358H (Panther Lake, AVX2 + AVX-VNNI)

Hardware: Intel Core Ultra X7 358H (16 cores / 16 threads, no SMT; **AVX2 + FMA + AVX-VNNI, no AVX-512**), 23 GiB Vulkan heap (Arc B390), `--release`, `beam = 4`. CPUID selects tier 3 **`avx2+vnni`** (256-bit `vpdpbusd`). The thread-scaling table below was measured with the old default 4; the default is now 8 (§1). Suffixes of the warm `[tinyasr]` line: `vad/mel/embed/stacks/dec`; `load` is the pack load inside `transcribe` (the CLI process itself also parses the VAD/tinylid companions and discovers packs).

### SIMD tiers (`jfk.wav`, 11.00 s, `--lang en`, 4 threads, pack load excluded)

| Tier | `total` incl. `load=152 ms` | Compute | `embed` | `stacks` | `dec` | Transcript |
|---|---:|---:|---:|---:|---:|---|
| `avx2+vnni` (default) | 289–292 ms | **137 ms** | 24 ms | 71 ms | 32 ms | identical |
| `avx2` (`LUNATIC_ASR_VNNI=0`) | 314–318 ms | 163 ms | 28 ms | 90 ms | 36 ms | identical |
| `scalar` (`LUNATIC_ASR_SIMD=scalar`) | 1,409–1,419 ms | 1,260 ms | 129 ms | 892 ms | 221 ms | identical |

All three tiers produce the same transcript (*"And so my fellow Americans. Ask not what your country can do for you. Ask what you can do for your country."*); AVX-VNNI is **1.19×** over plain AVX2 on the encoder.

### Threads (`jfk.wav`, warm pack, compute = `total − load`)

| Threads | 1 | 2 | 4 | 6 | 8 *(default)* | 12 | 16 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Compute | 218 ms | 160 ms | 139 ms | 127 ms | **114 ms** | 113 ms | 130 ms |
| `dec` | 53 ms | 40 ms | 32 ms | 31 ms | 29 ms | 30 ms | 45–58 ms |

The default is now **8** (physical cores, capped at 8 — see §1): **1.21×** the old default 4; past 8 the decoder regresses (8–16 threads is all 16 physical cores here, no SMT to hide the beam-search barriers) and 16 threads is slower than 4. With the default 8, `jfk.wav` CLI wall is ~200 ms (`transcribe total` ~155 ms).

### Decompressed-file cache (`LUNATIC_TINYASR_CACHE`)

Without the cache, every CLI invocation (and every cold pack switch on a multi-pack directory) pays a ~150 ms gunzip of the 33–38 MiB `.tzf.gz` (plus the VAD/tinylid companions at startup). Measured on `jfk.wav`:

| | `load` | `transcribe total` | CLI wall (process) |
|---|---:|---:|---:|
| `LUNATIC_TINYASR_CACHE=0` | 152 ms | 291 ms (37.7× RT) | 365 ms |
| after cache (all files) | 42 ms | **180 ms (61.1× RT)** | **223 ms** (1.64×) |

First run after cache creation still decompresses (and writes the `.cache` files): `en-ru-uk` 171 ms, `fr-de` 145 ms, `ko` 163 ms; after that `load` is 31–42 ms.

### Multi-pack auto-LID (`tinylid`) on FLEURS clips (warm cache, no `--lang`)

| Clip | Lang / Arch | Audio | `total` | RTFx | `lid` | `load` | Transcript |
|---|---|---:|---:|---:|---:|---:|---|
| `en_us-1671__row_000110.wav` | en / Zipformer2 | 10.02 s | 141–145 ms | 69–71× | 24 ms | 41 ms | *"Congress began funding the Obsinity Initiative in Fiscal 2005 …"* |
| `de_de-1756__row_000453.wav` | de / Zipformer2 | 10.02 s | 146 ms | 68.6× | 27 ms | 41 ms | *"Am späten Sonntag kündigte der Präsident …"* |
| `ko_kr-1670__row_000138.wav` | ko / Zapformer | 25.80 s | 471–478 ms | 54–55× | 31 ms | 45 ms | *"미국 지질조사국 천문지질학팀 …"* |

(Lid cap at 10 s of speech + default 8 threads; with the upstream 30 s cap the KO clip's `lid` was 73 ms and `total` 562 ms.)

### Kernel efficiency & auto-LID cap

`cargo test -p model --lib quant_gemm_bench -- --ignored --nocapture` (INT4 GEMM at encoder shapes `m×k×n` = `25×512×2048`, `50×512×2048`, `25×2048×512`, `25×1024×1536`, `64×1536×512`, `1×512×2048`; median of 5×100 iters) reports achieved GMAC/s (one `vpdpbusd` ymm = 32 int8 MACs):

| threads | chunk shapes | `m = 1` |
|---|---:|---:|
| 1 | 179–188 GMAC/s | 91 GMAC/s |
| 4 | 535–640 GMAC/s | 254 GMAC/s |
| 8 | 640–860 GMAC/s (4.5× of 1) | 290–320 GMAC/s |

So the AVX-VNNI kernel is near its ceiling on this hybrid: 1 P-core ≈ 186 GMAC/s (≈ 77 % of 2 `vpdpbusd`/cycle at P-core clock), and 8 threads ≈ 4 P-cores + 4 E-cores (~2.3–2.9× over 4 threads). The 4×16 / 1×16 tiles are the most that fit AVX2's 16 ymm registers (8 accumulators for 4 tokens × 16 columns), and pre-split int8 panels would not remove µops (the nibble unpack is 2 loads + 4 `AND`/`SRLI`; int8 panels would be 4 loads + 4 `XOR`). Smaller `par_for` task granularity (32–64-column tasks) measured within noise of the current split.

**Auto-LID cap** (`MAX_SAMPLES`, `crates/model/src/tinyasr/lid.rs`): `tinylid` now hears at most **10 s** of VAD speech (upstream 30 s); the positional table stays at upstream's 30 s so the comparison test is like-for-like (`lid_cap_tests::lid_top1_full_vs_10s_prefix`, ignored: 55/56 top-1 matches on the 28 FLEURS clips × {1×, 3× concatenated}, the one difference being a clip where the 30 s answer was random `ro 0.156` vs the correct `de 0.189` at 10 s). `lid` costs ~2.4 ms/s of speech, so auto-LID is now ~30 ms instead of ~75–85 ms on long clips.

### Live HTTP + Vulkan Nemotron-3-Diarization on the Arc B390

`serve models/tinyasr --diarizer models/nemotron-3-diarization` (diariser on the iGPU, TinyASR on the CPU), `verbose_json + diarize=true` on `jfk.wav`: HTTP wall `0.17–0.20 s` warm (`elapsed_ms` 151–220, **49.9–73.1× RT**; `diar_ms` 18–43 ms on the Arc B390), 22 exact-timestamped words, `speakers = ["A"]`. The diariser loaded in 0.45 s (`189.7 MiB` f16).

### Paragraphs (`tinypar`, TPAR4)

`tinypar.tpar[.gz]` (790 KB) is a 4-layer int4 transformer over character-bag / lexicon / pause features that decides space vs `\n` vs `\n\n` at sentence boundaries of transcripts ≥ 300 characters (`crates/model/src/tinyasr/tinypar.rs`, ported from upstream `src/tinypar.rs` onto our `kernels::Packed` / `gemm_into`, full-file `format_all` mode). It is loaded from the pack directory by `TinyAsrEngine::load` (missing file = off; unreadable/foreign TPAR version = one warning and ignored). The `\n` / `\n\n` breaks are `join: true` pseudo-words: `text` gains paragraphs, the word list and timestamps are unchanged.

Verified against the upstream crate on the real model (`TINYASR_DIR=$PWD/models/tinyasr cargo test -p model --lib tinyasr` → `tpar4_matches_upstream_reference_on_real_model`): the 5-sentence `tpar4_load_and_predict` probabilities match upstream (`p2 0.3300` on the Fortnite sentence etc.) and the 9-sentence `format_all` reference text is byte-identical (one `\n\n` after *“…took over half of all playtime.”*). End to end on a 67.7 s concatenated EN clip (jfk + two FLEURS + jfk + FLEURS, 8 pieces, 122 words, default 8 threads): `774 ms` (`87.4× RT`), one `\n\n` after *“…perspectives on particular issues.”*; `LUNATIC_TINYASR_PARA=0` gives the same text without newlines; HTTP `verbose_json` shows the paragraph with `words = 122` (breaks excluded). `jfk.wav` (145 chars < 300) is unchanged.

---

## 4. Verification

```bash
# Cross-tier unit parity (Scalar vs AVX2 / AVX2+VNNI / AVX-512 / AVX-512 VNNI) + pool stress
cargo test --release --locked --features vulkan -p model --lib tinyasr -- --nocapture

# Live multi-pack LRU & auto-LID integration test
TINYASR_DIR=$PWD/models/tinyasr TINYASR_EN_WAV=/tmp/jfk.wav \
  cargo test --release --locked --features vulkan -p lunatic-asr --test tinyasr_live -- --ignored --nocapture --test-threads=1
```
