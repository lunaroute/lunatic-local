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
- `LUNATIC_ASR_THREADS=<N>` (default `min(cpus, 4)`)
- `LUNATIC_TINYASR_MAX_PACKS=<N>` (default `2`, ~200 MiB RAM)
- `LUNATIC_TINYASR_BEAM=<N>` (default `4`; `1` = greedy)
- `LUNATIC_TINYASR_TIMING=1` (prints per-stage `vad`, `lid`, `load`, `mel`, `embed`, `stacks`, `dec` breakdown to stderr)

---

## 2. Quick Start (CLI, HTTP Server & Vulkan Diarization)

```bash
# Download packs + companions (~105 MiB for 3 packs)
mkdir -p models/tinyasr
for f in silero_vad.onnx.gz tinylid.bin.gz en-ru-uk.tzf.gz fr-de.tzf.gz ko.tzf.gz; do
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
| Zipformer2 warm (`jfk.wav`, `--lang en`) | 4 *(default)* | 11.00 s | **98.7 ms** | **111.5× RT** | leaves 8 cores free |
| Zipformer2 warm (`jfk.wav`, `--lang en`) | 6 | 11.00 s | 91.0 ms | 120.8× RT | |
| Zipformer2 warm (`jfk.wav`, `--lang en`) | 8 | 11.00 s | 88.3 ms | 124.6× RT | |
| Zipformer2 warm (`jfk.wav`, `--lang en`) | 12 | 11.00 s | **86.6 ms** | **127.1× RT** | |
| HTTP `/v1/audio/transcriptions` warm auto-LID (DE) | 4 | 5.85 s | **29.9 ms** | **195.4× RT** | `verbose_json` |
| HTTP `/v1/audio/transcriptions` warm auto-LID (KO) | 4 | 5.21 s | **49.9 ms** | **104.3× RT** | Zapformer `verbose_json` |
| HTTP 2-speaker EN dialogue + auto-LID + **Vulkan Nemotron-3-Diarization** (warm) | 4 | 22.84 s | **181.1 ms** | **126.1× RT** | `speakers = 2`, `asr_enc = 80.2 ms`, `asr_dec = 43.3 ms`, `vulkan_diar = 28.4 ms` on Radeon 890M |

---

## 4. Verification

```bash
# Cross-tier unit parity (Scalar vs AVX2 / AVX2+VNNI / AVX-512 / AVX-512 VNNI) + pool stress
cargo test --release --locked --features vulkan -p model --lib tinyasr -- --nocapture

# Live multi-pack LRU & auto-LID integration test
TINYASR_DIR=$PWD/models/tinyasr TINYASR_EN_WAV=/tmp/jfk.wav \
  cargo test --release --locked --features vulkan -p lunatic-asr --test tinyasr_live -- --ignored --nocapture --test-threads=1
```
