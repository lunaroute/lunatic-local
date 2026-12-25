<p align="center">
  <img src="assets/lunatic-local.jpg" width="360" alt="lunatic-local" />
</p>

<h1 align="center">Run AI agents locally</h1>

<p align="center">
  <strong>lunatic-local</strong> · Developed by <a href="https://www.lunaroute.com/"><strong>LunaRoute</strong></a><br />
  Apple Silicon · NVIDIA · AMD · Intel
</p>

<p align="center">
  <a href="https://github.com/lunaroute/lunatic-local/releases/latest">Download</a> ·
  <a href="#quick-start">Connect your agent</a> ·
  <a href="#everyday-performance">Performance</a> ·
  <a href="#supported-models">Models</a> ·
  <a href="#one-model-two-inference-modes">Decisions</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="recipes/">Recipes</a>
</p>

`lunatic-local` runs the model behind your agent on your own hardware. Connect **Claude Code**, **Codex**, **Pi**, or an agent you build. Your agent reads files, edits code, and runs tests with the permissions you grant.

- **Use your agent's tools.** Stream tool calls and send results back through the OpenAI Responses or Anthropic Messages API.
- **Reuse context between steps.** Prefix caching lets supported models skip work on instructions, code, and tool results they’ve already processed.
- **Make decisions with the same model.** Route a failed test or score a proposed fix without loading a second model.
- **Find a model that fits.** `lunatic-local probe` estimates memory use for your hardware. Native Metal, CUDA, and Vulkan kernels handle inference.

## Everyday performance

**How quickly does an agent pick up where it left off?** In an [eight-agent test on a 128 GB M4 Max](recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-max.md), Swift-Qwen4-35B-A3B with `--slots 8` reused cached context on all 16 return turns. Median time to the first token on those turns was **140 ms**.

**How fast does it generate code?** The table shows generation rates for **Qwen4-35B-A3B**, not the time to complete an entire task. Select a machine for the settings and commands.

| Hardware | Tokens/s | Workload | Quantization |
| :--- | ---: | :--- | :--- |
| [Apple M4 · 16 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-16gb.md) | **50–55** | Code generation, DFlash-2 | `UD-IQ1_M` |
| [AMD Strix Point · Radeon 890M](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rdna35.md) | **39** | Sampled code | `UD-IQ4_XS` |
| [Intel Panther Lake · Arc B390](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#seeded-responses-benchmark) | **38** | Sampled code | `UD-IQ4_XS` |
| [Apple M4 Max · 128 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-max.md) | **98** | Code generation | `UD-IQ4_XS` |
| [NVIDIA DGX Spark · GB10 128 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md) | **75 / 205–248** | Code & JSON, plain / DFlash-2 (`267` `UD-IQ2_M`) | `UD-IQ4_XS` |
| [GeForce RTX 5060 Ti · 16 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md) | **124 / 202** | 128 tokens, plain / MTP | `UD-IQ2_M` |
| [GeForce RTX 3090 · 24 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md) | **176 / 256** | 128 tokens, plain / MTP | `UD-IQ4_XS` |

NVIDIA results show plain decoding first, then speculative decoding (DFlash-2 or MTP). Prompts, quantization, and sampling vary across machines, so these figures aren't a head-to-head comparison.

<details>
<summary><strong>More workloads:</strong> code edits, decisions, translation, transcription, and speech</summary>

| Task | Hardware | Measured result |
| :--- | :--- | :--- |
| [Edit Rust with Qwen4-35B (`BurstEdit`)](recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md) | NVIDIA DGX Spark · GB10 128 GB | 259–288 tokens/s end to end (`300–341` decode); `762` tokens/s across 16 HF `NVFP4` slots |
| [Run Muse Glimmer 1.5 30B (`NVFP4` & GGUF + `DFlash-2` + CUDA Vision)](recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md) | NVIDIA DGX Spark · GB10 128 GB | `100–137` tokens/s `C=1` & `1,436–1,450` E2E (`1,591–1,615` decode) tokens/s across 64 paged `DFlash-2` slots (`817–877` E2E / `923–934` decode prose; `90–149` multimodal `DFlash-2` tree, `4.61k / 3.97k / 3.46k / 2.76k / 1.95k` prefill @ `2K / 32K / 64K / 128K / 256K`, `580` `BurstEdit`, `100–105` at `1M` `FP16` ctx) |
| [Run Qwen 3.5 / 3.6 / 3.8 (`NVFP4` & GGUF)](recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md) | NVIDIA DGX Spark · GB10 128 GB | Qwen3.5-122B-A10B `18` plain / `28` MTP; Qwen3.6-35B-A3B `78` plain / `106` MTP / `266` JSON DFlash-2 |
| [Edit Python with Qwen4-35B](recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-16gb.md) | Apple M4 · 16 GB | 131–134 tokens/s |
| [Score two questions with Qwen4-35B](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md) | Intel Arc B390 | 568 ms end to end |
| [Translate with Hy-MT3-1.8B](recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md) | AMD Radeon 890M | 286 tokens/s total across 16 requests in 8 languages |
| [Transcribe with Cohere Nano](recipes/asr-arc-b390.md) | Intel Arc B390 | 11 seconds of audio in 52 ms, warm model |
| [Diarize with Nemotron 3](recipes/nemotron-3-diarization/nemotron-3-diarization-arc-b390.md) | Intel Arc B390 | 120 seconds of audio in 75.83 ms, warm model (1,582× real time) |
| [Speak with Qwen3-TTS 0.6B CustomVoice](docs/BENCHMARKS.md#qwen3-tts-12hz-text-to-speech-06b--17b-on-apple-silicon) | Apple M4 Max | 67 ms to first audio, 5× real time |

</details>

[Full benchmarks and methodology](docs/BENCHMARKS.md) · [Qwen4 comparison chart](assets/benchmarks-qwen4.svg) · [DGX Spark (GB10)](recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md) · [RTX 5090](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md) · [RTX PRO 6000](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtxpro6000.md)

> **Run locally when you can. Scale with [LunaRoute](https://www.lunaroute.com/) when you need more.**
>
> For models too large for your machine, LunaRoute offers private, hosted inference at a fixed monthly price. **Pay for concurrency, not tokens.** Choose how many requests can run at once with priority. LunaRoute doesn't retain standard inference prompts or responses.
>
> [Explore hosted models](https://docs.lunaroute.com/models/) · [How pricing works](https://docs.lunaroute.com/concepts/usage-and-billing/) · [Privacy](https://www.lunaroute.com/#sec-privacy)

## Supported models

| Task | Model families |
| :--- | :--- |
| **Native tool calling** | [Qwen 3.5 / 3.6](recipes/qwen35-qwen36/), [Qwen 3.8](recipes/qwen38-flash-next/), [Qwen4 and Swift-Qwen4](recipes/qwen4-35b-a3b/), [Inkling-2-Mini](recipes/inkling-2-mini/), [Mistral 5 Nano](recipes/nemochonk-95b-a7b/) |
| **Code generation, reasoning, and summaries** | The models above, plus [Nemotron 3 / 3.5](recipes/nemotron-3.5/), [Flint v1.1](recipes/flint-v1.1/), [Muse Glimmer 1.5](recipes/muse-glimmer-1.5/) |
| **Vision** | [Muse Glimmer 1.5 30B on CUDA](recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md#33-native-cuda-multimodal-vision-museglimmer-50-layer-tensor-core-vit--dflash-2-32-node-tree-tp--1) (direct HF safetensors or `mmproj*.gguf`, lazy `0 MiB` idle), plus [vision-capable Qwen and Inkling-2-Mini checkpoints](recipes/vision-mmproj-rtx3090.md) with a matching `mmproj` projector |
| **Calibrated decisions** | Every general-purpose language model above, or the dedicated **Nemotron-3.5-Decision-8B** encoder |
| **Text translation** | [Tencent Hy-MT3-1.8B](recipes/hy-mt3-1.8b/) |
| **Speech to text** | [Cohere Transcribe 2.0 Nano and Full](recipes/cohere-transcribe-2.0/), [Whisper Large v3 and Turbo](recipes/whisper-v3/), [Nemotron 3.5 ASR Streaming](recipes/nemotron-3.5-asr/), [Nemotron 3.5 Transcribe 30B](recipes/nemotron-3.5-transcribe/) |
| **Speaker diarisation** | [Nemotron-3-Diarization](recipes/nemotron-3-diarization/) on Apple Silicon Metal, Intel Arc Vulkan and NVIDIA Blackwell CUDA (`RTX PRO 6000`, `RTX 5090`, `RTX 5060 Ti`): who spoke when, and speaker-labelled transcripts with Cohere Transcribe 2.0 or Nemotron 3.5 ASR ([guide](docs/SPEECH.md#speaker-diarisation)) |
| **Text to speech** | [Qwen3-TTS-12Hz](docs/SPEECH.md#text-to-speech) 0.6B and 1.7B, with preset voices (CustomVoice) or a reference recording (Base) |

Use `./lunatic-local catalog` to browse model and quantization presets by hardware. `./lunatic-local probe` estimates which ones fit **your** machine. Neither command downloads weights.

## One model, two inference modes

An agent can give a test log to **Qwen3.5-4B** or **Nemotron-3-Nano-4B** and ask for a diagnosis. The same small model can also estimate whether a retry will help and choose which component to inspect. The agent gets those decisions as structured data.

| Mode | What you get | Local endpoints |
| :--- | :--- | :--- |
| Generation | Code, explanations, or tool calls on supported models | `/v1/responses` · `/v1/messages` · `/v1/chat/completions` |
| Decisions | Yes/no probabilities, choices, or scores without parsing prose | `/v1/decisions` · `/v1/systemone` |

Both modes **share the same model weights** on one server. On supported model and backend combinations, they also **share a GPU prefix cache**. Only matching opening tokens can be reused, so different prompt templates can limit reuse even for the same document.

For models that support batched decisions, asking multiple questions together lets the engine process their common input once. Other backends evaluate questions sequentially. For example, Glimmer on Vulkan starts each evaluation with an empty cache.

The dedicated Decision-8B encoder is optional and supports decisions only. Check `GET /v1/models` for the active model's `surfaces` and `vision` flag.

## Architecture

Your agent sends the task and tool definitions to `lunatic-local`. When the model requests a tool, the agent checks permissions, runs the tool, and sends the result back for the next step. The server handles inference, not command execution. Voice agents can call separate speech models for transcription and synthesis.

```mermaid
flowchart TB
    agent("Local agent<br/>Files · Commands · Tests") <--> gen("Generation<br/>Code · Tool calls")
    agent <--> dec("Decisions<br/>Route · Score")
    gen --> llm("One language model<br/>Shared weights")
    dec --> llm
    agent <--> audio("Speech<br/>Transcribe · Speak")
    audio --> speech("Speech engines<br/>ASR or TTS checkpoint")
    llm --> gpu("Native GPU kernels<br/>Metal · CUDA · Vulkan")
    speech --> gpu
    speech --> cpu("CPU kernels<br/>Selected speech models")
    classDef entry fill:#ede9fe,stroke:#8b5cf6,color:#2e1065
    classDef engine fill:#4c1d95,stroke:#a78bfa,color:#fff
    classDef device fill:#191432,stroke:#a78bfa,color:#f5f3ff
    class gen,dec,audio entry
    class agent,llm,speech engine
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
| NVIDIA | CUDA | Ampere and Blackwell (RTX 30 series, RTX 50 series, DGX Spark GB10 & N1X/N1 UMA); multi-GPU on selected models |
| AMD Radeon | Vulkan | RDNA 3, 3.5, and 4, including Strix Point and Strix Halo |
| Intel Arc | Vulkan | Xe2 and Xe3, including Panther Lake |
| CPU | Native speech kernels | Cohere Transcribe 2.0 and Whisper Large v3 / Turbo on x86-64; Qwen3-TTS has a CPU reference mode |

Support varies by model. For example, Qwen3-TTS GPU acceleration requires Apple Silicon, and Nemotron 3.5 Transcribe 30B requires CUDA.

## Quick start

**1. Download and extract the [latest release](https://github.com/lunaroute/lunatic-local/releases/latest)** for Apple Silicon (macOS 15+) or x86-64 Linux (CUDA and Vulkan). Open a terminal in the extracted directory and check what fits:

```bash
./lunatic-local probe --ctx 32768
```

If macOS blocks a browser download, verify the archive against its published checksum before following the [first-launch instructions](AGENTS.md#the-qsc-sidecar-cache-invariant).

**2. Start a model that supports tool calls.** This example uses [Qwen4-35B-A3B (UD-IQ4_XS)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS). Save **both GGUF shards** (about 32 GB total) next to the binary. Leave space for the `.qsc` weight cache. Check that the model fits before starting the server:

```bash
model=./Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
./lunatic-local info "$model" --ctx 32768
./lunatic-local serve "$model" --ctx 32768 --host 127.0.0.1 --port 8080
```

For a smaller memory budget, see the [16 GB Mac](https://github.com/lunaroute/lunatic-local/blob/main/recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-16gb.md) or [16 GB RTX 5060 Ti](https://github.com/lunaroute/lunatic-local/blob/main/recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md) recipe. Match the agent’s context limit to the server’s `--ctx`.

**Larger MoE models with less RAM:** `serve` can stream routed experts from NVMe for `qwen4exp` and `qwen35moe` GGUFs without lowering the quantization. `--moe-stream auto` is the default; `off` disables streaming and `on` forces it. A positive `--moe-cache-mb <MiB>` also forces streaming under `auto` and caps **expert slots only**, not process RAM. Keep `--moe-cache-bias 0` (default) for lossless routing. `--moe-profile` / `--no-moe-profile` control `<model>.moe.prof`. Keep the first load’s `<model>.moe.qsc` for subsequent starts.

On Linux integrated Vulkan, run `lunatic-local info model.gguf --ctx 1024 --slots 1` in the same memory scope and with the same options as `serve`. `probe` is an estimate. The loader reserves space for the trunk, context, scratch and staging, then splits large expert pools across Vulkan buffers. Under pressure it can omit extra history banks, an automatic drafter or a sibling vision projector; check the startup report. Bundled sidecars need substantial additional disk space. `LUNATIC_MOE_DIRECT_GGUF=1` selects a smaller sidecar **at creation**, not direct I/O. See [Linux AMD Strix Point measurements](docs/BENCHMARKS.md#linux-vulkan-moe-streaming-on-amd-strix-point), [Linux Arc B390 measurements](docs/BENCHMARKS.md#linux-vulkan-moe-streaming-on-arc-b390) and [16 GiB Apple M4 measurements](docs/BENCHMARKS.md#moe-nvme-expert-streaming-on-16-gib-apple-silicon).

**Drafting with streamed experts on Arc B390:** Qwen4 supports [DFlash-2 and prediction-based lookup](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#drafting-with-nvme-expert-streaming). With an 8 GiB expert budget, DFlash-2 improved short Mix-33G Python and JSON decode by 29% and 45% over `--no-draft`, but not prose. [Streamed MTP results](docs/BENCHMARKS.md#qwen4-drafting-with-streamed-experts) are experimental; the Linux Vulkan server disables native MTP when streaming experts.

**3. Run a read-only task with Claude Code.** With the `claude` CLI installed, open a second terminal in a trusted project that has a `README.md`. Check that the server lists your model, then start the agent:

```bash
curl -fsS http://127.0.0.1:8080/v1/models

ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_API_KEY=local \
  CLAUDE_CODE_MAX_CONTEXT_TOKENS=32768 \
  claude --bare --model Qwen4-35B-A3B --tools Read \
  -p 'Read README.md. List the setup commands and flag any missing prerequisites.'
```

`local` is a placeholder, not a real API key. Only the `Read` tool is enabled for this task. The model requests a file, Claude Code reads it, and the model uses the contents to report its findings.

**Using a different agent?** Configure its model provider with the model ID from `/v1/models` (or `/models`, which reports runtime `context_length` / `max_input_tokens`, vision modalities, tool calling, and thinking effort capabilities across OpenAI, Anthropic, OpenRouter, vLLM, and llama.cpp schemas) and the appropriate base URL:

| API / Harness | Base URL / Env |
| :--- | :--- |
| OpenAI Chat / Responses | `http://127.0.0.1:8080/v1` |
| Anthropic Messages | `http://127.0.0.1:8080` |
| Pi (`pi` zero-config auto-discovery via `/models` + `/props`) | `LLAMA_BASE_URL=http://127.0.0.1:8080` |

<details>
<summary><strong>Route a failing test with the same model</strong></summary>

An agent can send test output to the decision API and use the response to choose its next step:

```bash
curl -fsS http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "default",
    "state": {"test": "GET /v1/models", "expected": 200, "actual": 404},
    "questions": {
      "retry": {
        "type": "noul",
        "instructions": "Is this likely to pass if retried without changes?"
      },
      "inspect": {
        "type": "choice",
        "instructions": "What should the agent inspect first?",
        "criteria": {"routes": "HTTP routing", "weights": "Model loading"}
      }
    }
  }'
```

`retry` returns a probability between 0 and 1. `inspect` returns a choice and the probability of each option. See the [decision API examples](AGENTS.md#complete-v1systemone-example).

</details>

<details>
<summary><strong>Build from source</strong></summary>

From the repository root, choose the command for your backend. Linux Vulkan builds need `glslc`; CUDA builds need the CUDA toolkit.

```bash
# Apple Silicon
cargo build --release --locked --features metal --bin lunatic-local

# Linux AMD or Intel
cargo build --release --locked --features vulkan --bin lunatic-local

# Linux NVIDIA (x86-64 Ampere/Blackwell or ARM64 NVIDIA DGX Spark GB10)
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local
```

Use `./target/release/lunatic-local` instead of `./lunatic-local` in the examples.

</details>

## Guides and reference

- [Model and hardware recipes](recipes/) · [Muse Glimmer 1.5 on DGX Spark](recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md) · [Qwen 3.x & `NVFP4` on DGX Spark](recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md) · [Vision](recipes/vision-mmproj-rtx3090.md) · [Translation](recipes/hy-mt3-1.8b/)
- [Speech: CLI, HTTP, and embedded libraries](docs/SPEECH.md) · [CPU-only transcription](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md) · [Whisper on CPU](recipes/whisper-v3/whisper-v3-cpu.md)
- [CLI and HTTP API reference](AGENTS.md) · [Benchmarks and tuning](docs/BENCHMARKS.md)

[Contributors](CONTRIBUTORS.md) · [Apache-2.0 license](LICENSE) · Copyright 2026 LunaRoute, Inc.
