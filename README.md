<p align="center">
  <img src="assets/lunatic-local.jpg" alt="lunatic-local" width="100%" />
</p>

<h1 align="center">lunatic-local</h1>

<p align="center">
  <strong>Zero-bloat, bandwidth-saturated local AI inference server in Rust.</strong><br />
  LLMs, Vision, Speech-to-Text, and Calibrated Decisions across Apple Silicon, NVIDIA CUDA, AMD RDNA, and Intel Arc.<br />
  <em>A project by <a href="https://www.lunaroute.com">LunaRoute</a> — part of the <strong>Lunatic</strong> optimized inference engines initiative.</em>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#for-ai-agents">For AI Agents</a> ·
  <a href="#supported-models--hardware">Models &amp; Hardware</a> ·
  <a href="#embeddable-rust-asr-crate-lunatic-asr">Rust ASR Crate</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="AGENTS.md">Agent Guide</a>
</p>

---

## Why lunatic-local?

- **Single binary, zero runtime bloat:** Pure Rust with no Python, no `cuBLAS`, no `NCCL`, and zero external dependencies on macOS (links only Apple system frameworks).
- **Native silicon saturation:** Hand-written **Metal 4** (macOS), **CUDA** (`sm_86` / `sm_120a` / `sm_121a`), and **Vulkan 1.3 CoopMat** (AMD RDNA WMMA / Intel Arc XMX) kernels across all 23 GGUF quantization formats.
- **Lossless speculative decoding built in:** MTP, DFlash / DSpark, Prompt Lookup, and `BurstEdit` (`prediction`) deliver **2–3.5×** faster generation with exact greedy parity.
- **One loaded model for both Chat & Calibrated Decisions (shared cache):** Serve generative LLM endpoints (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`) **and** calibrated decision endpoints (`/v1/decisions`, `/v1/systemone`) from the **exact same loaded model** — even smaller models — sharing the GPU prefix/KV cache between them without loading two separate models.
- **Full OpenAI & Anthropic API coverage:** Also serves Speech-to-Text (`/v1/audio/transcriptions`, `/v1/audio/translations`) with drop-in client compatibility.
- **Zero-copy `.qsc` sidecar caching:** Automatically builds a lossless, page-aligned `.qsc` sidecar once per GGUF for near-instant reloads and zero-copy unified-memory mapping.

### Headline Numbers

| Platform | Workload | Result |
|---|---|---|
| **Apple M4 (16 GB, Metal 4)** | Qwen3.5-4B decode | **99.8%** of physical DRAM ceiling (`96.2 / 96.4 GB/s`) |
| **Apple M4 Max (128 GB, Metal 4)** | Nemotron-3.5-Lightning-30B-A3B (`Q4_K_M`) | **212 tok/s** MTP+Burst (`2.24× llama.cpp`), **1,530 tok/s** prefill |
| **Apple M4 Max (128 GB, Metal 4)** | `/v1/systemone` segmented batching (Qwen4-35B) | **3.5–5.0× faster**, bit-identical probabilities (`BAT = 100.0`) |
| **Apple M4 Max (128 GB, Metal 4)** | Nemotron-3.5-Decision-8B (`Q8_0`) | **93.3%** JevBench accuracy (`Brier 0.0314`), exact `BAT = 0.0` |
| **NVIDIA RTX 5090 (CUDA `sm_120a`)** | Qwen4-35B-A3B (`--slots 64`, DFlash2) | **6,511 tok/s** aggregate JSON · **1,130 tok/s** single-stream |
| **NVIDIA RTX 3090 (CUDA `sm_86`)** | 1× / 2× PCIe `TP=2` & 8× `PP×TP` | **128K–512K** NIAH pass · native Whisper / Cohere / Nemotron ASR |
| **AMD RDNA 3.5 (Vulkan `RADV`)** | Radeon 890M / Strix Halo | **90.2%** DRAM ceiling · 128K context · Wave32 Vision & Whisper |
| **Intel Arc B390 (Vulkan `ANV` XMX)** | Qwen3.6-35B-A3B / Flint v1.1 | **73–108 tok/s** lossless burst · hardware XMX ViT vision |

*Full per-GPU benchmark tables, accuracy validation, and tuning flags: **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** · Per-model serving guides: **[recipes/](recipes/)**.*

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

Run `probe` to auto-detect your GPUs, VRAM / unified memory, and list every LLM and ASR model + quantization that will run cleanly on your hardware:

```bash
./lunatic-local probe
./lunatic-local probe --ctx 16384 --json   # check a larger context or get JSON

# Browse the full supported hardware × model × quantization matrix:
./lunatic-local catalog
```

### 3. Serve Any Model (LLM, Vision, Decision, or Speech-to-Text)

```bash
# Serve a GGUF LLM (auto-discovers sibling mmproj*.gguf for vision & builds .qsc cache once)
./lunatic-local serve /path/to/Qwen4-35B-A3B-IQ4_XS.gguf --port 8080 --ctx 16384

# Serve Speech-to-Text (Cohere Transcribe 2.0, Nemotron 3.5 ASR, or Whisper Large v3)
./lunatic-local serve /path/to/cohere-transcribe-2.0 --port 18080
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
```

---

## For AI Agents

Setting up `lunatic-local` with **Claude Code, Codex, Cursor, Pi**, or an automated script?
Have your agent read **[AGENTS.md](AGENTS.md)** (also bundled inside every release archive):

> *"Read `AGENTS.md`, run `./lunatic-local probe --json` to see which models fit on this machine, verify the memory budget with `./lunatic-local info`, and start `./lunatic-local serve` for me."*

`AGENTS.md` is a self-contained operational guide covering hardware probing, `.qsc` sidecar invariants, readiness polling, and exact request/response schemas for `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/systemone`, and `/v1/decisions`.

---

## Supported Models & Hardware

| Category | Model Families |
|---|---|
| **LLMs & Vision (VLMs)** | Qwen 4 (`qwen4exp`), Qwen 3.5 / 3.6 / 3.8 Dense & MoE, NVIDIA Nemotron 3 / 3.5 Hybrid (Nano-4B, Lightning-30B-A3B, Super-120B-A12B), RecursiveSI Flint v1.1, Inkling-2-Mini (+ `mmproj` Vision) |
| **Calibrated Decisions** | Dedicated NVIDIA Nemotron-3.5-Decision-8B (`mistral3` bidirectional encoder) **or** reuse any loaded LLM above via `/v1/systemone` & `/v1/decisions` with shared prefix caching (no second model needed) |
| **Speech-to-Text (ASR)** | Cohere Transcribe 2.0 (w/ cross-attention DTW word timestamps + CJK), NVIDIA Nemotron 3.5 ASR Streaming 0.6B, OpenAI Whisper Large v3 / v3-Turbo (transcribe & translate) |

| Platform | Backend |
|---|---|
| **Apple Silicon (M1–M5+)** | Native **Metal 4** (macOS 26+) / **Metal 3** (macOS 15), UMA zero-copy, M5 NAX `matmul2d` |
| **NVIDIA Blackwell & Ampere** | Native **CUDA** `sm_120a` (RTX 5090 / 5060 Ti), `sm_121a` (DGX Spark GB10 UMA), `sm_86` (RTX 3090 / A6000), `TP=1\|2\|8` |
| **AMD RDNA 3 / 3.5 / 4** | **Vulkan 1.3** `RADV` Wave32 WMMA + ACE (Radeon 890M, Strix Halo, discrete GPUs) |
| **Intel Arc Xe2 / Xe3** | **Vulkan 1.3** `ANV` XMX CoopMat + `Q6KP` (Arc B390 / Panther Lake) |

---

## Embeddable Rust ASR Crate (`lunatic-asr`)

Embedding GPU Speech-to-Text directly inside a Rust desktop or server app (without `tokio` or the HTTP server)? Add `lunatic-asr` pinned by release tag:

```toml
# macOS Apple Silicon (Metal; no Vulkan linked, MSL compiled at runtime)
lunatic-asr = { git = "https://github.com/lunaroute/lunatic-local", tag = "v0.5.8", default-features = false, features = ["metal"] }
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

## Documentation & License

- **[AGENTS.md](AGENTS.md)** — Agent setup & complete HTTP/CLI schema reference
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Full hardware benchmarks, accuracy validation, workspace layout & tuning knobs
- **[recipes/](recipes/)** — Per-model, per-GPU serving guides
- **[CONTRIBUTORS.md](CONTRIBUTORS.md)** — Project contributors & acknowledgments
- **License:** [Apache-2.0](LICENSE) (`Copyright 2026 LunaRoute, Inc.`)
