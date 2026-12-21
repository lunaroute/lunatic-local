<p align="center">
  <img src="assets/lunatic-local.jpg" alt="lunatic-local" width="100%" />
</p>

<h1 align="center">lunatic-local</h1>

<p align="center">
  <strong>Zero-bloat, bandwidth-saturated local AI inference in Rust.</strong><br />
  By <a href="https://www.lunaroute.com">LunaRoute</a> · Part of the <strong>Lunatic</strong> optimized inference engines initiative.
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#for-ai-agents">For AI Agents</a> ·
  <a href="#supported-models--hardware">Models &amp; Hardware</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="AGENTS.md">AGENTS.md</a>
</p>

---

## Why lunatic-local?

- **Single binary, zero bloat:** Pure Rust — no Python, `cuBLAS`, `NCCL`, or external deps on macOS.
- **Native GPU kernels:** Hand-written **Metal 4**, **CUDA** (`sm_86`/`120a`/`121a`), and **Vulkan 1.3** (AMD WMMA / Intel XMX) across all 23 GGUF quants.
- **One model, Chat + Decisions:** Run LLM endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`) **and** calibrated decisions (`/v1/decisions`, `/v1/systemone`) on the **same loaded model** with a shared GPU prefix cache — no second model needed.
- **Built-in lossless acceleration:** MTP, DFlash / DSpark, Prompt Lookup, and `BurstEdit` (`prediction`) for **2–3.5×** faster decode with exact greedy parity.
- **LLMs, Vision & Speech (ASR + TTS) in one place:** Drop-in OpenAI/Anthropic HTTP APIs — including `/v1/audio/transcriptions`, `/v1/audio/translations`, and our **first Text-to-Speech model support** via `/v1/audio/speech` (**Qwen3-TTS-12Hz** `0.6B` &amp; `1.7B` voice cloning + preset voices on Apple Silicon Metal) — plus embeddable [`lunatic-asr`](#embeddable-rust-asr-crate-lunatic-asr) and [`lunatic-tts`](#text-to-speech--embeddable-rust-tts-crate-lunatic-tts) Rust crates.

### Performance

<p align="center">
  <img src="assets/benchmarks-qwen4.svg" alt="Qwen4-35B-A3B Decode Throughput: lunatic-local vs llama.cpp across NVIDIA CUDA and Apple Silicon Metal 4" width="100%" />
</p>

<details>
<summary><strong>More headline numbers across Apple Silicon, NVIDIA, AMD &amp; Intel</strong></summary>

| Platform | Workload | `lunatic-local` | What It Beats |
|---|---|---|---|
| **Apple M4 Max (Metal 4)** | Nemotron-3.5-Lightning-30B (`Q4_K_M`) | **212 tok/s** MTP+Burst · **1,530 tok/s** prefill | **2.24× `llama.cpp`** decode (`95 tok/s`) · **1.08×** prefill |
| **Apple M4 Max (Metal 4)** | Nemotron-3-Nano-4B (`Q8_0` Burst) | **292 tok/s** decode · **1,536 tok/s** prefill | **3.51× `llama.cpp`** (`83 tok/s`) · **1.17–1.24× `mlx-lm`** prefill |
| **Apple M4 Max (Metal 4)** | `/v1/systemone` multi-question decisions | **194 ms** (`Q=5`) · **93.3%** Decision-8B | **3.5–5.0× faster** than sequential (bit-identical, `BAT = 100.0`) |
| **Apple M4 Max (Metal 4)** | Qwen3-TTS-12Hz (`0.6B` / `1.7B` `Q8_0`, 24 kHz TTS) | **66.6–71.1 ms** TTFA (`0.6B`, **4.80–5.02× RT**) · **101.9 ms** TTFA (`1.7B`, **4.02× RT**) | Beats **`mlx-audio` BF16** TTFA (`89.8 ms`) &amp; speed (`56.0 fps` / `4.48× RT`) w/ Talker KV prefix cache &amp; 1-submit CP |
| **Apple M4 (16 GB, Metal 4)** | [Qwen4-35B-A3B (`UD-IQ1_M` + `DFlash-2`)](recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-16gb.md) | **147–151 / 131–134 tok/s** JSON / code edit · **50.1–56.9 tok/s** Rust / Python · **3.0–4.4 ms** warm TTFT (`277 ms` Turn-2) | **100% wired `9.81 GiB` trunk + `FP16` KV/GDN** in 16 GB UMA; beats **Splash 1.9.0** on cold TTFT (**1.8–3.1×**), rotated TTFT (**220–310×**), JSON edit (**+24–78%**), code edit (**+8–40%**) &amp; startup (**3.2×**) |
| **Apple M4 (16 GB, Metal 4)** | Qwen3.6-35B-A3B (`UD-IQ1_M`) · Muse Glimmer 1.5 30B (`IQ2_XS` + `DFlash-2`) | **136–138 tok/s** MoE `BurstEdit` (**44.1 tok/s** `M=1`, **1.85 s** `.qsc` boot, **4.7–6.2 ms** 6-bank TTFT) · **28.9–39.8 tok/s** Glimmer Counting / `BurstEdit` (**2.4–2.9 ms** 4-bank TTFT) | Both 30B–35B models run **100% GPU-resident** inside 16 GB UMA via zero-copy `.qsc` / GGUF import, single-slot `ReplaySSM`, exact 15-step Viterbi `DFlash-2`, and grow-on-demand GPU KV banks |
| **Apple M4 (16 GB, Metal 4)** | Qwen3.5-4B (`IQ4_XS` / `Q4_K_M` + `DFlash`) · Hy-MT3-1.8B (`Q4_K_M`) | **186–200.5 tok/s** `BurstEdit` (**1.9 ms** 8-bank TTFT) · **96.2 GB/s** · **278 tok/s** batched translate | **99.8%** of M4's physical DRAM ceiling (`96.4 GB/s`) · **3.3× `llama-server -md`** on code/JSON edits |
| **NVIDIA RTX PRO 6000 (CUDA, 600 W)** | [Muse Glimmer 1.5 30B (`NVFP4` + `DFlash-2` tree)](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md) | **`506 / 763 / 256 tok/s`** (`code`/`copy`/`prose` e2e, best **`529 / 901 / 262`**) · **12,968 tok/s** prefill (`14.83 s` `128K` TTFT) · **37–43 ms** warm `32K` TTFT (`475–524 tok/s`) · **1,624 tok/s** `BurstEdit` · **1M ctx** (`274 tok/s`) | Beats Meta **`muse-inference` (`cuda-nvfp4-text` + Helion)** across all categories &amp; beats RTX 5090 (`499 / 727 tok/s`) on `code` &amp; `copy` |
| **NVIDIA RTX PRO 6000 (CUDA, 600 W)** | [Qwen4-35B-A3B (`NVFP4`/`GGUF` + `DFlash2`)](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtxpro6000.md) · Inkling · Flint (`+DFlash2`) · Hy-MT3 · Qwen3.5/3.6 (`DFlash`) · Nemotron · ASR | Qwen4 **`736–888 tok/s`** `c=1` (**`5,884` JSON / `4,749` code / `3,225` `T=1.0`** `c=64`, **`17.5k` `pp4096`**) · Flint+DFlash2 **`707–782` e2e / `872` `tg128`** (`22.4k` `pp4096`) · Inkling **`652` e2e / `3,419` `c=64`** (`21.3k` `pp4096`) · Nemotron **`738` `tg` / `23.9k` `pp4096`** (`NVFP4` `613` `tg`, `128/128×3` exact) · Hy-MT3 **`764 / 2,001 tok/s`** (`37.2k–42.8k` `pp512`) · Qwen3.6/3.5-27B/9B/4B **`666 / 317 / 983 / 1,071 tok/s`** · ASR **`1,444×` RTFx** (`182×` Transcribe-30B) | Auto GPU-resident 20.5B Engram PLE (`c=1..64`), `1.7–6.0×` over 1× RTX 3090 across every model. [Full 600 W report](docs/superpowers/specs/2026-12-21-rtxpro6000-allmodels-benchmarks.md) |
| **NVIDIA RTX 5090 (CUDA)** | Qwen4-35B-A3B ([HF NVFP4](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md#choosing-expert-precision-for-hf-checkpoints) + `DFlash2`) | **1,130 tok/s** `c=1` · **6,511 tok/s** `c=64` | Zero `cuBLAS` / `NCCL` · 64-stream batched speculative decode |
| **NVIDIA RTX 5090 (CUDA)** | [Muse Glimmer 1.5 30B (`NVFP4` + `DFlash-2` tree)](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md) | **`522 tok/s`** code decode (`n=512`) · **499 / 260 / 727 tok/s** (`code`/`prose`/`copy` e2e) · **13.2k tok/s** prefill (`6.7k` @ `128K`) · **1M ctx** (`27.94 GiB`) | Default 16-node tree (600 W); long replies can differ from plain greedy. [32-node experiment](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md#5-32-node-experiment): **713 tok/s** fast (prompt-tuned, different output), **583 tok/s** ordered (matched tested replies). |
| **NVIDIA RTX 5060 Ti (CUDA, 1×/2×16 GB)** | Qwen4-35B-A3B (`DFlash-2`) · Muse Glimmer 1.5 (`IQ2_XS`/`Q4_K`/`NVFP4` + `DFlash-2`) · Nemotron-3.5-Lightning (`Q4_0`/`Q4_K_M`/`Q5_K_M` + MTP) | **400–488 tok/s** Qwen4 GGUF (`283–364` HF NVFP4) · **303.5 tok/s** Glimmer Q4_K (`2,505` NVFP4 pp512, `71.5` 1×16 GB) · **5,512 tok/s** Lightning pp512 (`205 → 292` MTP, `393` tg128) | Fits 16 GiB/card with PCIe TP=2, zero cuBLAS/NCCL. [Qwen4](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md) · [Glimmer](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5060ti.md) · [Nemotron](recipes/nemotron-3.5/nemotron-3.5-rtx5060ti.md) |
| **NVIDIA RTX 3090 (CUDA)** | Muse Glimmer 1.5 30B (`Q4_K` + DFlash-2, `TP=1\|2\|4`) | **394.4 / 502.4 / 530.1 tok/s** DFlash-2 decode (code prompt, `n-gen=512`, median of 3) · **1,604 / 2,572 / 2,826 tok/s** pp512 (median of 5) | PCIe x16, 350 W cards. Separate 420 W RTX 3090: **402.4 tok/s** TP=1. No NVLink, `cuBLAS` or `NCCL`. [RTX 3090 recipe](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx3090.md) · [Benchmarks](docs/BENCHMARKS.md#glimmer-cuda) |
| **NVIDIA RTX 3090 (CUDA)** | [Hy-MT3-1.8B translation](recipes/hy-mt3-1.8b/hy-mt3-1.8b-rtx3090.md) (`Q4_K_M` / `Q8_0`, `TP=1`) | **453 / 360 tok/s** plain decode · **1019 / 932 tok/s** `BurstEdit` · **16.3k / 19.1k tok/s** pp512 | Single 350 W card, zero `cuBLAS`; 2.4–2.9 GiB VRAM @ 8K, 99.4 % prefix-cache hit (7.8× TTFT) |
| **Intel Arc B390 (Vulkan)** | [Qwen4-35B-A3B · sampled coding](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#seeded-responses-benchmark) | **33.21 / 38.25 tok/s** Mix-33G / UD-IQ4_XS | Responses API, 49 input / 128 output, one MTP draft · [before/after and limits](docs/BENCHMARKS.md#sampled-qwen4-responses-on-arc-b390) |
| **Intel Arc B390 (Vulkan)** | [Qwen3.5-4B / Qwen3.6-35B-A3B · sampled coding](recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md#sampled-responses-on-xe3-2026-12-20) | **34.10 / 33.69 tok/s** Q4_K_M / UD-IQ4_XS | Responses API, 38 input / 128 output, single-token sampling |
| **Intel Arc B390 (Vulkan)** | [Inkling-2-Mini / Flint v1.1 · sampled coding](docs/BENCHMARKS.md#inkling-and-flint-sampled-readback-on-arc-b390) | **28.59 / 54.97 tok/s** UD-IQ4_XS / NVFP4 | Responses API, 128 outputs, DSpark / scalar |
| **Intel Arc B390 (Vulkan)** | [Cohere Nano / Nemotron ASR / Whisper Large v3](recipes/asr-arc-b390.md) | **52.1 / 51.2 / 509.6 ms** Q4_1 | 11 s English clip, warm CLI, not streaming |
| **Intel Arc B390 (Vulkan)** | [Nemotron-3-Nano-4B · sampled coding / prose](recipes/nemotron-3.5/nemotron-3.5-arc-b390.md) | **35.36 / 34.81 tok/s** Q4_K_M | Responses API, 128 outputs, 32K capacity |
| **Intel Arc B390 (Vulkan)** | [Muse Glimmer 1.5 30B INT4](recipes/glimmer-1.5-arc-b390.md) · source-only Xe harness | **14.17 tok/s** DFlash-2 · **6.55 tok/s** plain | Merge sort, 16 input / 64 output; [60-run comparison and limits](docs/BENCHMARKS.md#muse-glimmer-15-30b-int4-on-arc-b390) |
| **Intel Arc B390 (Vulkan)** | Decode bandwidth · Qwen3.6 / Flint burst | **103.5 GB/s** · **73–108 tok/s** | **1.26× `llama.cpp`** (`82 GB/s`) · **2.2–2.4×** over plain decode |
| **AMD RDNA 3.5 (Vulkan)** | [Qwen4-35B-A3B (`UD-IQ4_XS`, 890M)](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rdna35.md) | **599.5 tok/s** prefill · **42.6 tok/s** MTP (`27.2` M=1) · **39.4 tok/s** sampled code · **88.1 tok/s** `BurstEdit` (`132` M=8 verify) | Zero-copy `mmap` PLE (`0 GiB` VRAM), `199×` faster `HOST_CACHED` UMA readback, 4-row `K=256` `Q6_K` HC-up & 100% MTP parity |
| **AMD RDNA 3.5 (Vulkan)** | Inkling-2-Mini (`UD-IQ4_XS`, 890M) | **657 tok/s** prefill · **24.6–127 tok/s** decode (**30.0 tok/s** `T=0.7` sampled) | **3.0× `llama.cpp` ROCm/Vulkan** prefill (`218–232 tok/s`) · **1.56–1.77×** cold decode |
| **AMD RDNA 3.5 (Vulkan)** | Muse Glimmer 1.5 30B (`Q4_K` + DFlash-2, 890M) | **137.9 tok/s** prefill · **18.57 tok/s** DFlash-2 (`5.34` M=1) | **93.17% of raw DRAM ceiling** (`73.70 / 79.10 GB/s`, `94.15%` verify) · **3.50×** over M=1 |
| **Intel Arc B390 (Vulkan)** | [Hy-MT3-1.8B (`Q4_K_M`)](recipes/hy-mt3-1.8b/hy-mt3-1.8b-arc-b390.md) | **66.5 / 58.8 tok/s** sampled | Warm 80 / 1,785-token prompts, 40 outputs, 4K context |
| **AMD RDNA 3.5 (Vulkan)** | [Hy-MT3-1.8B (`Q4_K_M`, 890M)](recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md) | **1,815 tok/s** prefill · **54.4 tok/s** `c=1` · **286–301 tok/s** `c=16` batched translate | **92.1–93.2% of the DRAM ceiling** (`72.9–73.7 / 79.1 GB/s`) via `Q6KP` + INT8/FP16 WMMA + `LUNATIC_HY_BATCH=16` |

</details>

*Full benchmark tables &amp; methodology: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** · Per-model guides: **[recipes/](recipes/)**.*

---

## Quick Start

### 1. Install a Prebuilt Release (Recommended)

Download the latest archive from **[GitHub Releases](https://github.com/lunaroute/lunatic-local/releases)** (`aarch64-apple-darwin` for macOS 15+ Apple Silicon, or `x86_64-unknown-linux-gnu` for Linux CUDA + Vulkan):

```bash
tar -xzf lunatic-local-*.tar.gz
cd lunatic-local-*

# macOS only (if downloaded via browser):
xattr -dr com.apple.quarantine .
```

<details>
<summary>Or build from source (Rust 2024 / 1.85+)</summary>

```bash
# macOS (native Metal 4) or Linux (Vulkan)
cargo build --release --bin lunatic-local

# Linux NVIDIA CUDA (zero cuBLAS/NCCL, no Vulkan required)
cargo build --release --no-default-features --features cuda --bins
```

</details>

### 2. Probe Your Machine to See What Fits

Run `probe` to auto-detect your GPUs, VRAM / unified memory, and list every LLM, ASR, and TTS model + quantization that will run cleanly on your hardware:

```bash
./lunatic-local probe
./lunatic-local probe --ctx 16384 --json   # check a larger context or get JSON
./lunatic-local probe --type tts           # list runnable Text-to-Speech presets

# Browse the full supported hardware × model × quantization matrix:
./lunatic-local catalog
```

### 3. Serve Any Model (LLM, Vision, Decision, Speech-to-Text, or Text-to-Speech)

```bash
# Serve a GGUF LLM (auto-discovers sibling mmproj*.gguf for vision & builds .qsc cache once)
./lunatic-local serve /path/to/Qwen4-35B-A3B-IQ4_XS.gguf --port 8080 --ctx 16384

# Serve Speech-to-Text (Cohere Transcribe 2.0, Nemotron 3.5 ASR, or Whisper Large v3)
./lunatic-local serve /path/to/cohere-transcribe-2.0 --port 18080

# Serve Text-to-Speech (Qwen3-TTS-12Hz 0.6B/1.7B Base voice cloning or CustomVoice presets on Apple Silicon Metal)
./lunatic-local serve /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice --port 18081
```

### 4. Query With Any OpenAI or Anthropic Client

Point any SDK, IDE, or CLI tool at `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` or `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`:

```bash
# OpenAI Chat Completions (pass "reasoning_effort": "none" for fast direct replies)
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "reasoning_effort": "none",
    "messages": [{"role": "user", "content": "Explain unified memory in two sentences."}]
  }'

# Calibrated multi-question decisions on the SAME loaded model (shares the GPU prefix cache with chat!)
curl -fsS http://127.0.0.1:8080/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "state": {"ci_green": true, "approvals": 2, "conflicts": false},
    "questions": {
      "ready": {"type": "noul", "instructions": "Is this PR ready to merge?"}
    }
  }'

# Speech-to-Text (WAV, MP3, M4A/AMR-NB, OGG/Opus, FLAC, WebM)
curl -fsS http://127.0.0.1:18080/v1/audio/transcriptions \
  -F file=@audio.wav -F response_format=verbose_json

# Text-to-Speech (24 kHz WAV or streaming PCM; CustomVoice preset or Base X-vector voice cloning)
curl -fsS http://127.0.0.1:18081/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello from lunatic-local.", "voice": "ryan", "language": "english"}' \
  --output speech.wav
```

---

## For AI Agents

Setting up `lunatic-local` with **Claude Code, Codex, Cursor, Pi**, or an automated script?
Have your agent read **[AGENTS.md](AGENTS.md)** (also bundled inside every release archive):

> *"Read `AGENTS.md`, run `./lunatic-local probe --json` to see which models fit on this machine, verify the memory budget with `./lunatic-local info`, and start `./lunatic-local serve` for me."*

`AGENTS.md` is a self-contained operational guide covering hardware probing, `.qsc`/`.asrc`/`.ttsc` cache invariants, readiness polling, and exact request/response schemas for `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/systemone`, `/v1/decisions`, `/v1/audio/transcriptions`, and `/v1/audio/speech`.

---

## Supported Models & Hardware

| Category | Model Families |
|---|---|
| **LLMs & Vision (VLMs)** | Mistral 5 Nano (`nemochonk`, NemoChonk-Nano-95B-A7B on RTX PRO 6000 and Apple Silicon Metal), Qwen 4 (`qwen4exp`), Qwen 3.5 / 3.6 / 3.8 Dense & MoE, NVIDIA Nemotron 3 / 3.5 Hybrid (Nano-4B, Lightning-30B-A3B, Super-120B-A12B), RecursiveSI Flint v1.1, Inkling-2-Mini, Muse Glimmer 1.5 30B *(CUDA `sm_120a`/`sm_86`, Metal & Vulkan RDNA 3.5 / Intel Xe + DFlash-2)* — with native `mmproj` Vision across Metal, CUDA &amp; Vulkan |
| **Text Translation** | Tencent **Hy-MT3-1.8B** (`hunyuan-dense`, native Apple Silicon Metal, Linux Vulkan WMMA/XMX + `Q6KP` screened LM head, and zero-`cuBLAS` CUDA on `sm_86` / `sm_120a` TP=1, + opt-in `LUNATIC_HY_BATCH=16` concurrent batching on Metal and Vulkan — [RTX 3090 recipe](recipes/hy-mt3-1.8b/hy-mt3-1.8b-rtx3090.md) · [RDNA 3.5 recipe](recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md)) |
| **Calibrated Decisions** | Dedicated NVIDIA Nemotron-3.5-Decision-8B (`mistral3` bidirectional encoder) **or** reuse any loaded LLM above via `/v1/systemone` &amp; `/v1/decisions` with shared prefix caching (no second model needed) |
| **Speech-to-Text (ASR)** | Cohere Transcribe 2.0 (w/ cross-attention DTW word timestamps + CJK; **Nano and Full also on x86_64 CPU** with AVX2/FMA/AVX-512 dispatch), NVIDIA Nemotron 3.5 ASR Streaming 0.6B, **NVIDIA Nemotron-3.5-Transcribe-30B-A4B** *(CUDA SpeechLM, transcribe &amp; translate)*, OpenAI Whisper Large v3 / v3-Turbo (transcribe &amp; translate) |
| **Text-to-Speech (TTS)** | **Qwen3-TTS-12Hz** *(first TTS model support in `lunatic-local`)*: `0.6B` &amp; `1.7B` **Base** (ECAPA-TDNN X-vector voice cloning from a reference WAV) and **CustomVoice** (9 preset voices + `1.7B` style/emotion `instruct`), 24 kHz WAV &amp; chunked streaming PCM, `.ttsc` packed weight cache — native **Apple Silicon Metal 4 &amp; Metal 3** (`q8_0` / `f16`) plus a cross-platform pure-Rust **CPU FP32 oracle** (`--cpu`) |

| Platform | Backend |
|---|---|
| **Apple Silicon (M1–M5+)** | Native **Metal 4** (macOS 26+) / **Metal 3** (macOS 15), UMA zero-copy, M5 NAX `matmul2d` |
| **NVIDIA Blackwell & Ampere** | Native **CUDA** `sm_120a` (RTX PRO 6000 / 5090 / 5060 Ti), `sm_121a` (DGX Spark GB10 UMA), `sm_86` (RTX 3090 / A6000), `TP=1\|2\|4\|8` |
| **AMD RDNA 3 / 3.5 / 4** | **Vulkan 1.3** `RADV` Wave32 WMMA + ACE (Radeon 890M, Strix Halo, discrete GPUs) |
| **Intel Arc Xe2 / Xe3** | **Vulkan 1.3** `ANV` XMX CoopMat + `Q6KP` (Arc B390 / Panther Lake) |
| **x86_64 CPU (Zen/Haswell+)** | Pure-Rust CPU ASR for Cohere Transcribe 2.0 Nano and Full: AVX2/FMA, AVX-VNNI, AVX-VNNI-INT8, AVX-512 & AVX-512 VNNI dispatch, scalar fallback (`--no-default-features --features cpu` or `--device cpu`) |

### CPU-only x86_64 ASR (no GPU)

Cohere Transcribe 2.0 **Nano** and **Full** also run pure-Rust on x86_64 CPUs with no GPU (`--no-default-features --features cpu`): runtime-dispatched **AVX-512 / AVX-512 VNNI** (Zen 4/5, Intel AVX-512) and **AVX2/FMA/F16C** (Zen 1–3, Haswell+) kernels, a scalar fallback, batched 6-token decoder prompt prefill, persistent worker pool & scratch buffers, and an int8-activation integer-dot decoder GEMV that is on by default (`LUNATIC_ASR_ACT_Q8=0` disables it). On AVX-512 hosts with `avx512_vnni`, `LUNATIC_ASR_VNNI=auto` enables 512-bit AVX-512 VNNI decoder dots across `q4_0`/`q4_1`/`q5_0`/`q8_0` plus the 512-bit AVX-512 VNNI int8 encoder GEMM for Full `q4_1`. On AVX2, the runtime checks AVX-VNNI and AVX-VNNI-INT8 independently for decoder dots and Full `q4_1` int8 encoder GEMMs; use `LUNATIC_ASR_VNNI=decoder` to keep floating-point encoder activations, `1` to opt Nano into int8 encoder GEMMs, `avx2` for AVX2-only int8 encoder GEMMs without VNNI, or `0` to disable VNNI. On Linux hybrid CPUs with some cores outside L3, automatic worker selection accounts for cache topology; `LUNATIC_ASR_THREADS` overrides it. All seven presets work (`q4_1` default, `hybrid`, `q8_0`, `f16`, `q4_0`, `q5_0`, `bf16`). Use `--device cpu`, or let auto-selection fall back to CPU when no ASR-capable GPU is present. `lunatic-local catalog --hardware x86-cpu --type asr` lists the CPU options, `lunatic-local probe --type asr` reports RAM-budgeted `x86-cpu` rows, and the [Cohere CPU recipe](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md) has build/benchmark details.

- **AMD Ryzen AI 9 HX 370 (Zen 5, 12 cores, AVX-512 VNNI):** Full `q4_1` transcribed 10.02 s / 25.68 s of speech in **329.6 ms / 748.7 ms** (**30.4× / 34.3× RT**, 2.01× faster than baseline `1,505 ms`, **0/28** transcript differences across the 14-language validation set). Nano `q4_1` measured **161.5 ms / 343.9 ms** (**62.0× / 74.7× RT**, **1,089 tok/s** decode) with the default floating-point encoder and **112.4 ms / 213.4 ms** (**89.1× / 120.3× RT**, **1,176 tok/s**) with `LUNATIC_ASR_VNNI=1`; Nano `hybrid` and `f16` both scored **28/28 exact** (**70.8×** and **60.3× RT**).
- **Intel Core Ultra X7 358H (12 L3 workers, AVX2 + AVX-VNNI):** Full `q4_1` transcribed 11 s of speech in **645–649 ms** vs 1,056–1,079 ms before VNNI; Nano took **181–183 ms** with its floating-point encoder. [Benchmark settings and raw results](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md).

```bash
cargo build --release --no-default-features --features cpu --bin lunatic-local --bin perf_cohere_asr
./target/release/lunatic-local probe --type asr
./target/release/lunatic-local transcribe /path/to/cohere-transcribe-2.0-nano audio.wav --lang en --device cpu --quant q4_1
```

---

## Embeddable Rust ASR Crate (`lunatic-asr`)

Embedding GPU Speech-to-Text directly inside a Rust desktop or server app (without `tokio` or the HTTP server)? Add `lunatic-asr` pinned by release tag:

```toml
# macOS Apple Silicon (Metal; no Vulkan linked, MSL compiled at runtime)
lunatic-asr = { git = "https://github.com/lunaroute/lunatic-local", tag = "v0.5.9", default-features = false, features = ["metal"] }

# Linux x86_64 CPU only (Cohere Transcribe 2.0 Nano/Full, no GPU features):
# lunatic-asr = { git = "https://github.com/lunaroute/lunatic-local", default-features = false }
```

```rust
use lunatic_asr::{AsrEngine, StreamConfig, devices, inspect_model};

let gpus = devices(); // Apple Metal, Linux Vulkan, or NVIDIA CUDA
let info = inspect_model(model_dir)?.unwrap(); // family, languages, timestamps, translate
let mut engine = AsrEngine::load(model_dir, None, None)?;

let mut stream = engine.stream(StreamConfig::default());
let update = stream.push_pcm(&pcm_chunk_16k_mono)?; // committed + partial + word timestamps
let final_update = stream.finalize()?;
engine.release();
```

---

## Text-to-Speech & Embeddable Rust TTS Crate (`lunatic-tts`)

`lunatic-local` now includes its **first native Text-to-Speech (TTS) model family**: **Qwen3-TTS-12Hz** (`Qwen/Qwen3-TTS-12Hz-0.6B-Base`, `1.7B-Base`, `0.6B-CustomVoice`, `1.7B-CustomVoice`) reading standard Hugging Face BF16/F16/F32 safetensors directories directly with an atomic `.ttsc` weight cache.

- **Apple Silicon Metal 4 & Metal 3 (`q8_0` default, `f16`):** 25 custom MSL compute ops with GPU FP32 text projection, speaker + language Talker KV prefix caching, single-submit 15-step Code Predictor → Talker chaining, and race-free streaming 12 Hz vocoder convolutions (`66.6–71.1 ms` median TTFA on `0.6B` at **4.80–5.02× real-time**, `101.9 ms` TTFA on `1.7B` at **4.02× real-time** on M4 Max).
- **CLI, JSONL worker & OpenAI HTTP (`/v1/audio/speech`):** Run one-shot `lunatic-local speak`, a persistent warm `--stdin-jsonl` worker, or `lunatic-local serve <tts_dir>` supporting JSON (`voice` preset or `ref_audio_base64`), `multipart/form-data` (`ref_audio` WAV), buffered 24 kHz WAV, and low-latency chunked streaming PCM (`"stream": true, "response_format": "pcm"`). Pass `--cpu` (or `TtsEngine::load_cpu`) on any platform for the pure-Rust FP32 reference oracle.

```bash
# Preset speaker synthesis (CustomVoice)
./lunatic-local speak /path/to/Qwen3-TTS-12Hz-0.6B-CustomVoice "Welcome to LunaRoute." --voice ryan --lang english --out welcome.wav

# Zero-shot X-vector voice cloning from a reference WAV (Base)
./lunatic-local speak /path/to/Qwen3-TTS-12Hz-1.7B-Base "Cloned voice synthesis in pure Rust." --ref-audio ref.wav --lang english --out cloned.wav
```

Embed directly in Rust without `tokio` or `hyper` via `lunatic-tts`:

```toml
# macOS Apple Silicon Metal
lunatic-tts = { git = "https://github.com/lunaroute/lunatic-local", default-features = false, features = ["metal"] }

# Cross-platform pure-Rust CPU FP32 oracle (no GPU features required):
# lunatic-tts = { git = "https://github.com/lunaroute/lunatic-local", default-features = false }
```

```rust
use lunatic_tts::{SynthesizeOptions, TtsEngine, encode_wav_pcm16_24k, prepare_reference_wav_24k};

let mut engine = TtsEngine::load(model_dir, Some("q8_0"), None)?;
let (ref_pcm_24k, _) = prepare_reference_wav_24k(&std::fs::read("ref.wav")?)?;
let speaker = engine.encode_speaker(&ref_pcm_24k)?; // reusable X-vector embedding (Base models)

let (pcm_24k, timing) = engine.synthesize(
    "Hello from lunatic-tts.",
    &SynthesizeOptions {
        language: "english",
        speaker: Some(&speaker), // or `voice: Some("ryan")` on CustomVoice models
        ..Default::default()
    },
)?;
std::fs::write("out.wav", encode_wav_pcm16_24k(&pcm_24k))?;
```

---

## Documentation & License

- **[AGENTS.md](AGENTS.md)** — Agent setup & complete HTTP/CLI schema reference
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Full hardware benchmarks, accuracy validation, workspace layout & tuning knobs
- **[recipes/](recipes/)** — Per-model, per-GPU serving guides
- **[CONTRIBUTORS.md](CONTRIBUTORS.md)** — Project contributors & acknowledgments
- **License:** [Apache-2.0](LICENSE) (`Copyright 2026 LunaRoute, Inc.`)
