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
- **LLMs, Vision & Speech in one place:** Drop-in OpenAI/Anthropic HTTP APIs (including `/v1/audio/transcriptions` & `translations`) plus the embeddable [`lunatic-asr`](#embeddable-rust-asr-crate-lunatic-asr) Rust crate.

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
| **Apple M4 (16 GB, Metal 4)** | Qwen3.5-4B (`IQ4_XS`) · Hy-MT3-1.8B (`Q4_K_M`) | **96.2 GB/s** · **278 tok/s** batched translate | **99.8%** of M4's physical DRAM ceiling (`96.4 GB/s`) |
| **NVIDIA RTX PRO 6000 (CUDA)** | [Muse Glimmer 1.5 30B (`NVFP4` + `DFlash-2`)](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md) | **408–454 / 714–772 / 175–184 tok/s** (`code`/`copy`/`prose`) · **12,968 tok/s** prefill (`14.83 s` `128K` TTFT) · **37–43 ms** warm `32K` TTFT (`475–524 tok/s`) · **1,624 tok/s** `BurstEdit` · **1M ctx** (`274 tok/s`) | Beats Meta **`muse-inference` (`cuda-nvfp4-text` + Helion)** by **+23.5%** `code`, **+37–43%** `copy`, **+6.4%** `prose`, **+8–27%** cold TTFT (`512..128K`, `-1.50 s` @ `128K`), **+32.4%** `128K` decode & **4.28×** warm TTFT |
| **NVIDIA RTX 5090 (CUDA)** | Qwen4-35B-A3B ([HF NVFP4](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md#choosing-expert-precision-for-hf-checkpoints) + `DFlash2`) | **1,130 tok/s** `c=1` · **6,511 tok/s** `c=64` | Zero `cuBLAS` / `NCCL` · 64-stream batched speculative decode |
| **NVIDIA RTX 5090 (CUDA)** | [Muse Glimmer 1.5 30B (`NVFP4` + `DFlash-2` tree)](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md) | **`522 tok/s`** code decode (`n=512`) · **499 / 260 / 727 tok/s** (`code`/`prose`/`copy` e2e) · **13.2k tok/s** prefill (`6.7k` @ `128K`) · **1M ctx** (`27.94 GiB`) | Default 16-node tree (600 W); long replies can differ from plain greedy. [32-node experiment](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md#5-32-node-experiment): **713 tok/s** fast (prompt-tuned, different output), **583 tok/s** ordered (matched tested replies). |
| **NVIDIA RTX 3090 (CUDA)** | Muse Glimmer 1.5 30B (`Q4_K` + DFlash-2, `TP=1\|2\|4`) | **394.4 / 502.4 / 530.1 tok/s** DFlash-2 decode (code prompt, `n-gen=512`, median of 3) · **1,604 / 2,572 / 2,826 tok/s** pp512 (median of 5) | PCIe x16, 350 W cards. Separate 420 W RTX 3090: **402.4 tok/s** TP=1. No NVLink, `cuBLAS` or `NCCL`. [RTX 3090 recipe](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx3090.md) · [Benchmarks](docs/BENCHMARKS.md#glimmer-cuda) |
| **Intel Arc B390 (Vulkan)** | [Muse Glimmer 1.5 30B INT4](recipes/glimmer-1.5-arc-b390.md) · source-only Xe harness | **14.17 tok/s** DFlash-2 · **6.55 tok/s** plain | Merge sort, 16 input / 64 output; [60-run comparison and limits](docs/BENCHMARKS.md#muse-glimmer-15-30b-int4-on-arc-b390) |
| **Intel Arc B390 (Vulkan)** | Decode bandwidth · Qwen3.6 / Flint burst | **103.5 GB/s** · **73–108 tok/s** | **1.26× `llama.cpp`** (`82 GB/s`) · **2.2–2.4×** over plain decode |
| **AMD RDNA 3.5 (Vulkan)** | Inkling-2-Mini (`UD-IQ4_XS`, 890M) | **657 tok/s** prefill · **24.6–127 tok/s** decode | **3.0× `llama.cpp` ROCm/Vulkan** prefill (`218–232 tok/s`) · **1.56–1.77×** cold decode |
| **AMD RDNA 3.5 (Vulkan)** | Muse Glimmer 1.5 30B (`Q4_K` + DFlash-2, 890M) | **137.9 tok/s** prefill · **18.57 tok/s** DFlash-2 (`5.34` M=1) | **93.17% of raw DRAM ceiling** (`73.70 / 79.10 GB/s`, `94.15%` verify) · **3.50×** over M=1 |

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
| **LLMs & Vision (VLMs)** | Mistral 5 Nano (`nemochonk`, NemoChonk-Nano-95B-A7B on RTX PRO 6000 and Apple Silicon Metal), Qwen 4 (`qwen4exp`), Qwen 3.5 / 3.6 / 3.8 Dense & MoE, NVIDIA Nemotron 3 / 3.5 Hybrid (Nano-4B, Lightning-30B-A3B, Super-120B-A12B), RecursiveSI Flint v1.1, Inkling-2-Mini, Muse Glimmer 1.5 30B *(CUDA `sm_120a`/`sm_86`, Metal & Vulkan RDNA 3.5 / Intel Xe + DFlash-2)* — with native `mmproj` Vision across Metal, CUDA &amp; Vulkan |
| **Text Translation** | Tencent **Hy-MT3-1.8B** (`hunyuan-dense`, native Apple Silicon Metal + opt-in `LUNATIC_HY_BATCH=16` concurrent batching) |
| **Calibrated Decisions** | Dedicated NVIDIA Nemotron-3.5-Decision-8B (`mistral3` bidirectional encoder) **or** reuse any loaded LLM above via `/v1/systemone` &amp; `/v1/decisions` with shared prefix caching (no second model needed) |
| **Speech-to-Text (ASR)** | Cohere Transcribe 2.0 (w/ cross-attention DTW word timestamps + CJK; **Nano and Full also on x86_64 CPU** with AVX2/FMA/AVX-512 dispatch), NVIDIA Nemotron 3.5 ASR Streaming 0.6B, **NVIDIA Nemotron-3.5-Transcribe-30B-A4B** *(CUDA SpeechLM, transcribe &amp; translate)*, OpenAI Whisper Large v3 / v3-Turbo (transcribe &amp; translate) |

| Platform | Backend |
|---|---|
| **Apple Silicon (M1–M5+)** | Native **Metal 4** (macOS 26+) / **Metal 3** (macOS 15), UMA zero-copy, M5 NAX `matmul2d` |
| **NVIDIA Blackwell & Ampere** | Native **CUDA** `sm_120a` (RTX PRO 6000 / 5090 / 5060 Ti), `sm_121a` (DGX Spark GB10 UMA), `sm_86` (RTX 3090 / A6000), `TP=1\|2\|4\|8` |
| **AMD RDNA 3 / 3.5 / 4** | **Vulkan 1.3** `RADV` Wave32 WMMA + ACE (Radeon 890M, Strix Halo, discrete GPUs) |
| **Intel Arc Xe2 / Xe3** | **Vulkan 1.3** `ANV` XMX CoopMat + `Q6KP` (Arc B390 / Panther Lake) |
| **x86_64 CPU (Zen/Haswell+)** | Pure-Rust CPU ASR for Cohere Transcribe 2.0 Nano and Full: AVX2/FMA, AVX-VNNI, AVX-VNNI-INT8 and AVX-512 dispatch, scalar fallback (`--no-default-features --features cpu` or `--device cpu`) |

### CPU-only x86_64 ASR (no GPU)

Cohere Transcribe 2.0 **Nano** and **Full** also run pure-Rust on x86_64 CPUs with no GPU (`--no-default-features --features cpu`): runtime-dispatched **AVX2/FMA/F16C** kernels (AVX-512 when detected), a scalar fallback, and an AVX2 integer-dot decoder GEMV that is on by default (`LUNATIC_ASR_ACT_Q8=0` disables it). On AVX2, the runtime checks AVX-VNNI and AVX-VNNI-INT8 independently for decoder dots. Full `q4_1` also uses AVX-VNNI int8 encoder GEMMs when available; use `LUNATIC_ASR_VNNI=decoder` to keep floating-point encoder activations or `0` to disable VNNI. `LUNATIC_ASR_VNNI=avx2` opts into Q4_1 int8 encoder GEMMs without VNNI on the AVX2 path. On Linux hybrid CPUs with some cores outside L3, automatic worker selection now accounts for cache topology; `LUNATIC_ASR_THREADS` still overrides it. All seven presets work (`q4_1` default, `hybrid`, `q8_0`, `f16`, `q4_0`, `q5_0`, `bf16`). Use `--device cpu`, or let auto-selection fall back to CPU when no ASR-capable GPU is present. `lunatic-local catalog --hardware x86-cpu --type asr` lists the CPU options, `lunatic-local probe --type asr` reports RAM-budgeted `x86-cpu` rows, and the [Cohere CPU recipe](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md) has build/benchmark details.

On the Intel Core Ultra X7 358H, Full Q4_1 transcribed 11 s of speech in **645–649 ms** vs 1,056–1,079 ms before VNNI, at the same 12-worker limit. Nano took **181–183 ms** with its floating-point encoder. [Benchmark settings and raw results](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md#main-vs-tuned-cpu-inference).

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

## Documentation & License

- **[AGENTS.md](AGENTS.md)** — Agent setup & complete HTTP/CLI schema reference
- **[docs/BENCHMARKS.md](docs/BENCHMARKS.md)** — Full hardware benchmarks, accuracy validation, workspace layout & tuning knobs
- **[recipes/](recipes/)** — Per-model, per-GPU serving guides
- **[CONTRIBUTORS.md](CONTRIBUTORS.md)** — Project contributors & acknowledgments
- **License:** [Apache-2.0](LICENSE) (`Copyright 2026 LunaRoute, Inc.`)
