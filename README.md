<p align="center">
  <img src="assets/lunatic-local.jpg" width="360" alt="lunatic-local" />
</p>

<h1 align="center">Local AI on the hardware you already own</h1>

<p align="center">
  <strong>lunatic-local</strong> · Developed by <a href="https://www.lunaroute.com/"><strong>LunaRoute</strong></a><br />
  Apple Silicon · NVIDIA · AMD · Intel
</p>

<p align="center">
  <a href="https://github.com/lunaroute/lunatic-local/releases/latest">Download</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#everyday-performance">Performance</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="#one-model-two-inference-modes">Decisions</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="recipes/">Recipes</a>
</p>

Run chat and vision models, translate text, transcribe audio, and generate speech with one local binary. No Python environment or cloud account required.

- **Find a model that fits.** `lunatic-local probe` estimates memory use on your machine.
- **Keep your tools.** Use OpenAI and Anthropic clients for local chat, streaming, and tool calls.
- **Chat and make decisions with one model.** Even a 4B model can do both without loading a second copy. Supported backends can also reuse cached prompts.
- **Run on native GPU kernels.** Metal, CUDA, and Vulkan backends support speculative decoding on selected models.

## Everyday performance

Here's how fast **Qwen4-35B-A3B** generated text on laptops, Macs, and single graphics cards. Select a machine for the benchmark settings and commands.

| Hardware | Tokens/s | Workload | Quantization |
| :--- | ---: | :--- | :--- |
| [Apple M4 · 16 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-16gb.md) | **50–55** | Code generation, DFlash-2 | `UD-IQ1_M` |
| [AMD Strix Point · Radeon 890M](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rdna35.md) | **39** | Sampled code | `UD-IQ4_XS` |
| [Intel Panther Lake · Arc B390](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#seeded-responses-benchmark) | **38** | Sampled code | `UD-IQ4_XS` |
| [Apple M4 Max · 128 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-max.md) | **98** | Code generation | `UD-IQ4_XS` |
| [GeForce RTX 5060 Ti · 16 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md) | **124 / 202** | 128 tokens, plain / MTP | `UD-IQ2_M` |
| [GeForce RTX 3090 · 24 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md) | **176 / 256** | 128 tokens, plain / MTP | `UD-IQ4_XS` |

RTX results show plain decoding first, then multi-token prediction (MTP). Prompts, quantization, and sampling vary across machines, so these figures aren't a head-to-head comparison.

<details>
<summary><strong>Beyond chat:</strong> code edits, decisions, translation, transcription, and speech</summary>

| Task | Hardware | Measured result |
| :--- | :--- | :--- |
| [Edit Python with Qwen4-35B](recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-16gb.md) | Apple M4 · 16 GB | 131–134 tokens/s |
| [Score two questions with Qwen4-35B](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md) | Intel Arc B390 | 568 ms end to end |
| [Translate with Hy-MT3-1.8B](recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md) | AMD Radeon 890M | 286 tokens/s total across 16 requests in 8 languages |
| [Transcribe with Cohere Nano](recipes/asr-arc-b390.md) | Intel Arc B390 | 11 seconds of audio in 52 ms, warm model |
| [Speak with Qwen3-TTS 0.6B CustomVoice](docs/BENCHMARKS.md#qwen3-tts-12hz-text-to-speech-06b--17b-on-apple-silicon) | Apple M4 Max | 67 ms to first audio, 5× real time |

</details>

[Full benchmarks and methodology](docs/BENCHMARKS.md) · [Qwen4 comparison chart](assets/benchmarks-qwen4.svg) · [RTX 5090](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md) · [RTX PRO 6000](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtxpro6000.md)

> **Run locally when you can. Scale with [LunaRoute](https://www.lunaroute.com/) when you need more.**
>
> For models too large for your machine, LunaRoute offers private, hosted inference at a fixed monthly price. **Pay for concurrency, not tokens.** Choose how many requests can run at once with priority. LunaRoute doesn't retain standard inference prompts or responses.
>
> [Explore hosted models](https://docs.lunaroute.com/models/) · [How pricing works](https://docs.lunaroute.com/concepts/usage-and-billing/) · [Privacy](https://www.lunaroute.com/#sec-privacy)

## Supported models

| Task | Model families |
| :--- | :--- |
| **Chat, code, and reasoning** | [Qwen 3.5 / 3.6](recipes/qwen35-qwen36/), [Qwen 3.8](recipes/qwen38-flash-next/), [Qwen4 and Swift-Qwen4](recipes/qwen4-35b-a3b/), [Nemotron 3 / 3.5](recipes/nemotron-3.5/), [Mistral 5 Nano](recipes/nemochonk-95b-a7b/), [Inkling-2-Mini](recipes/inkling-2-mini/), [Flint v1.1](recipes/flint-v1.1/), [Muse Glimmer 1.5](recipes/muse-glimmer-1.5/) |
| **Vision** | [Vision-capable Qwen and Inkling-2-Mini checkpoints](recipes/vision-mmproj-rtx3090.md) with a matching `mmproj` projector |
| **Calibrated decisions** | Every supported chat model, or the dedicated **Nemotron-3.5-Decision-8B** encoder |
| **Text translation** | [Tencent Hy-MT3-1.8B](recipes/hy-mt3-1.8b/) |
| **Speech to text** | [Cohere Transcribe 2.0 Nano and Full](recipes/cohere-transcribe-2.0/), [Whisper Large v3 and Turbo](recipes/whisper-v3/), [Nemotron 3.5 ASR Streaming](recipes/nemotron-3.5-asr/), [Nemotron 3.5 Transcribe 30B](recipes/nemotron-3.5-transcribe/) |
| **Text to speech** | [Qwen3-TTS-12Hz](docs/SPEECH.md#text-to-speech) 0.6B and 1.7B, with preset voices (CustomVoice) or a reference recording (Base) |

Use `./lunatic-local catalog` to browse model and quantization presets by hardware. `./lunatic-local probe` estimates which ones fit **your** machine. Neither command downloads weights.

## One model, two inference modes

A support app can ask **Qwen3.5-4B** or **Nemotron-3-Nano-4B** to draft a customer reply, then use that same running model to decide whether the ticket is urgent and which team should handle it.

| Mode | What you get | Local endpoints |
| :--- | :--- | :--- |
| Generation | Text, code, or tool calls | `/v1/chat/completions` · `/v1/responses` · `/v1/messages` |
| Decisions | Yes/no probabilities, choices, or scores without parsing prose | `/v1/decisions` · `/v1/systemone` |

Both modes **share the same model weights** on one server. On supported model and backend combinations, they also **share a GPU prefix cache**. Only matching opening tokens can be reused, so different prompt templates can limit reuse even for the same document.

For models that support batched decisions, asking multiple questions together lets the engine process their common input once. Other backends evaluate questions sequentially. For example, Glimmer on Vulkan starts each evaluation with an empty cache.

The dedicated Decision-8B encoder is optional and supports decisions only. Check `GET /v1/models` for the active model's `surfaces` and `vision` flag.

## Architecture

`serve` selects an engine from the model you load. Chat and decision requests can use one language engine. Transcription and synthesis use their own checkpoints and can also run directly from the CLI.

```mermaid
flowchart TB
    gen("Generation<br/>Chat · Code · Vision") --> llm("One language model<br/>Shared weights")
    dec("Decisions<br/>Classify · Score") --> llm
    audio("Speech<br/>Transcribe · Speak") --> speech("Speech engines<br/>ASR or TTS checkpoint")
    llm --> gpu("Native GPU kernels<br/>Metal · CUDA · Vulkan")
    speech --> gpu
    speech --> cpu("CPU kernels<br/>Selected speech models")
    classDef entry fill:#ede9fe,stroke:#8b5cf6,color:#2e1065
    classDef engine fill:#4c1d95,stroke:#a78bfa,color:#fff
    classDef device fill:#191432,stroke:#a78bfa,color:#f5f3ff
    class gen,dec,audio entry
    class llm,speech engine
    class gpu,cpu device
```

<details>
<summary><strong>Inside the engine:</strong> model architectures, weight formats, and decoding</summary>

| Architecture | Examples |
| :--- | :--- |
| Dense and mixture-of-experts models with gated delta networks and attention | Qwen 3.5–4 |
| Hybrid Mamba-2 and attention, with dense or routed experts | Nemotron Nano, Lightning, and Super |
| Looped transformer | Inkling-2-Mini |
| Sliding-window and global attention | Flint and Muse Glimmer |
| Sparse attention and mixture of experts | Mistral 5 Nano (NemoChonk) |
| Vision transformer and projector | Qwen and Inkling vision encoders |
| Bidirectional encoder | Nemotron-3.5-Decision-8B |
| Speech encoder-decoder and neural audio generation | Whisper and Qwen3-TTS |

The engine reads GGUF files and selected native checkpoint directories. For most GGUF models, the first load builds a reusable `.qsc` weight cache beside the file. This disk cache is separate from the in-memory prompt cache.

Depending on the model and backend, MTP, DFlash, or DSpark propose several tokens for the model to verify together. For edits, `BurstEdit` can reuse text supplied through the OpenAI `prediction` field. See the [engine layout](docs/BENCHMARKS.md#workspace-structure) and [decision batching design](AGENTS.md#core-architecture).

</details>

### Hardware support

| Platform | Backend | Examples and limits |
| :--- | :--- | :--- |
| Apple Silicon | Metal 3 / 4 | M-series Macs, unified memory, GPU speech synthesis |
| NVIDIA | CUDA | Ampere and Blackwell (RTX 30 series, RTX 50 series, DGX Spark); multi-GPU on selected models |
| AMD Radeon | Vulkan | RDNA 3, 3.5, and 4, including Strix Point and Strix Halo |
| Intel Arc | Vulkan | Xe2 and Xe3, including Panther Lake |
| CPU | Native speech kernels | Cohere Transcribe 2.0 on x86-64; Qwen3-TTS has a CPU reference mode |

Support varies by model. For example, Qwen3-TTS GPU acceleration requires Apple Silicon, and Nemotron 3.5 Transcribe 30B requires CUDA.

## Quick start

**1. Download and extract the [latest release](https://github.com/lunaroute/lunatic-local/releases/latest)** for Apple Silicon (macOS 15+) or x86-64 Linux (CUDA and Vulkan). Open a terminal in the extracted directory and check what fits:

```bash
./lunatic-local probe --ctx 8192
```

If macOS blocks a browser download, verify the archive against its published checksum before following the [first-launch instructions](AGENTS.md#the-qsc-sidecar-cache-invariant).

**2. Choose a model.** On a CPU-only x86-64 machine, try [Cohere speech recognition](AGENTS.md#speech-recognition-asr). On a supported GPU, try [Qwen3.5-4B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/blob/main/Qwen3.5-4B-Q4_K_M.gguf). Save the GGUF file alongside the binary and check the memory estimate before starting the server:

```bash
./lunatic-local info Qwen3.5-4B-Q4_K_M.gguf --ctx 8192
./lunatic-local serve Qwen3.5-4B-Q4_K_M.gguf --ctx 8192 --host 127.0.0.1 --port 8080
```

**3. Send a request** from another terminal once the server is ready. The first start can take longer while the model cache is built.

```bash
curl -fsS http://127.0.0.1:8080/v1/models

curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "default",
    "reasoning_effort": "none",
    "messages": [{
      "role": "user",
      "content": "Draft a reply to: I was charged twice for one order."
    }]
  }'
```

<details>
<summary><strong>Try two decisions on the same server</strong></summary>

```bash
curl -fsS http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "default",
    "state": {"ticket": "I was charged twice for one order."},
    "questions": {
      "duplicate": {
        "type": "noul",
        "instructions": "Does the customer report a duplicate charge?"
      },
      "team": {
        "type": "choice",
        "instructions": "Who should respond?",
        "criteria": {"billing": "Charges and refunds", "sales": "New orders"}
      }
    }
  }'
```

`duplicate` returns a probability between 0 and 1. `team` returns a choice and the probability of each option. See [decision request and response examples](AGENTS.md#complete-v1systemone-example).

</details>

<details>
<summary><strong>Build from source</strong></summary>

From the repository root, choose the command for your backend. Linux Vulkan builds need `glslc`; CUDA builds need the CUDA toolkit.

```bash
# Apple Silicon
cargo build --release --locked --features metal --bin lunatic-local

# Linux AMD or Intel
cargo build --release --locked --features vulkan --bin lunatic-local

# Linux NVIDIA
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local
```

Use `./target/release/lunatic-local` instead of `./lunatic-local` in the examples.

</details>

### For AI agents

Set `OPENAI_BASE_URL=http://127.0.0.1:8080/v1` or `ANTHROPIC_BASE_URL=http://127.0.0.1:8080` in your client. For Claude Code, Codex, Cursor, or Pi, try this setup prompt:

> Read `AGENTS.md`, run `./lunatic-local probe --json`, check my model's memory budget with `info`, and start a local server with `serve`. Verify it with `GET /v1/models`.

## Guides and reference

- [Model and hardware recipes](recipes/) · [Vision](recipes/vision-mmproj-rtx3090.md) · [Translation](recipes/hy-mt3-1.8b/)
- [Speech: CLI, HTTP, and embedded libraries](docs/SPEECH.md) · [CPU-only transcription](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md)
- [CLI and HTTP API reference](AGENTS.md) · [Benchmarks and tuning](docs/BENCHMARKS.md)

[Contributors](CONTRIBUTORS.md) · [Apache-2.0 license](LICENSE) · Copyright 2026 LunaRoute, Inc.
