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
  <a href="#serve-several-models-from-one-address">Proxy</a> ·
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
| [2× NVIDIA DGX Spark · 256 GB (200GbE RDMA `--peer`)](recipes/dgx-spark-cluster/README.md) | **120 / 173–382** | Plain / MTP–DFlash-2 across 2 Sparks (`--peer`, zero-NCCL dual-rail RoCEv2) | `UD-IQ4_XS` |
| [GeForce RTX 5060 Ti · 16 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md) | **124 / 202** | 128 tokens, plain / MTP | `UD-IQ2_M` |
| [GeForce RTX 3090 · 24 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md) | **176 / 256** | 128 tokens, plain / MTP | `UD-IQ4_XS` |
| [2× / 4× GeForce RTX 3090 · 48 / 96 GB](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md#4-q8_0-trunk-on-2--4-rtx-3090---tp-2---tp-4---pp-2---tp-2---pp-4---tp-1) | **224 / 318–578** (`2×`) · **284 / 394–782** (`4×`) | Plain / MTP–DFlash-2 (`--tp 2` / `--tp 4`) | `Q8_0` |

NVIDIA results show plain decoding first, then speculative decoding (DFlash-2 or MTP). Prompts, quantization, and sampling vary across machines, so these figures aren't a head-to-head comparison.

<details>
<summary><strong>More workloads:</strong> code edits, decisions, translation, transcription, and speech</summary>

| Task | Hardware | Measured result |
| :--- | :--- | :--- |
| [Edit Rust with Qwen4-35B (`BurstEdit`)](recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md) | NVIDIA DGX Spark · GB10 128 GB | 259–288 tokens/s end to end (`300–341` decode); `762` tokens/s across 16 HF `NVFP4` slots |
| [Run Muse Glimmer 1.5 30B (`NVFP4` & GGUF + `DFlash-2` + CUDA Vision)](recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md) | NVIDIA DGX Spark · GB10 128 GB | `100–137` tokens/s `C=1` & `1,436–1,450` E2E (`1,591–1,615` decode) tokens/s across 64 paged `DFlash-2` slots (`817–877` E2E / `923–934` decode prose; `90–149` multimodal `DFlash-2` tree, `4.61k / 3.97k / 3.46k / 2.76k / 1.95k` prefill @ `2K / 32K / 64K / 128K / 256K`, `580` `BurstEdit`, `100–105` at `1M` `FP16` ctx) |
| [Cluster 2× DGX Spark (`TP=2` over 200GbE dual-rail RoCEv2 RDMA)](recipes/dgx-spark-cluster/README.md) | 2× NVIDIA DGX Spark · 256 GB | `196.04 Gbps` dual-rail RDMA (`mtu: 9000` / `active_mtu = 4096`), `7.14 µs` graphed `M=1` AllReduce; all 9 `TP=2` LLM families via `--peer`: `NemoChonk-95B` `65.5` plain (`1.71×`) / `75.6` MTP / `126–150 ms` warm TTFT @ `16K–128K`, `Qwen4-35B` `120` plain / `173` MTP / `382` JSON DFlash-2, `Qwen3.6-35B` `194` MTP (`1.60×`), `Flint-v1.1` `240` DFlash-2, `Muse-Glimmer-30B` `28.8` plain (`1.95×`) / `146.0` Tree-32 (`1.78×`) |
| [Run Muse Glimmer 1.5 30B `Q8_0` on 2× / 4× RTX 3090 (`TP=2\|4`, `Q8_0` DFlash-2)](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx3090.md#q8_0-on-2--4-rtx-3090-tp--2--tp--4) | 2× / 4× NVIDIA RTX 3090 | **`256` (`2×`) / `309` (`4×`) tokens/s** on a 511-token code prompt with the `Q8_0` drafter; `51.5` / `82.1 tokens/s` plain `M=1`; `16/16` `verify_block16` argmax |
| [Run Muse Glimmer 1.5 30B (`Q4_K` / `IQ4_XS` / `Q8_0` + DFlash-2 Tree)](recipes/muse-glimmer-1.5/muse-glimmer-1.5-rdna35.md) | AMD Radeon 890M · 60 GB | **`185.5` / `181.1` / `190.7` tokens/s** `pp512` (`181–188` `pp2048`, 2-stage INT8 WMMA); **`18.4` / `15.4` / `11.9` tokens/s** DFlash-2 tree (`3.5×`–`4.1×` plain, bit-exact SHA-256); up to **`30.6` / `29.2` / `19.5` tokens/s** HTTP `BurstEdit` |
| [Run Qwen 3.5 / 3.6 / 3.8 (`NVFP4` & GGUF)](recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md) | NVIDIA DGX Spark · GB10 128 GB | Qwen3.5-122B-A10B `18` plain / `28` MTP; Qwen3.6-35B-A3B `78` plain / `106` MTP / `266` JSON DFlash-2 |
| [Edit Python with Qwen4-35B](recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-16gb.md) | Apple M4 · 16 GB | 131–134 tokens/s |
| [Run looped Dory 2.0 4B (`1–4` loops)](recipes/dory2-4b/dory2-4b-apple-silicon.md) | Apple M4 · 16 GB | 360 tokens/s prefill (`bf16` 2-loop); `13.7` plain / `50.5` `BurstEdit` `bf16`, `22.8` `q8_0`, `29.1` `q4_1` decode |
| [Run looped Neutrino-2 (`FV51` + `EAGLE3`)](recipes/neutrino-2/) | Apple M4 · 16 GB / M4 Max · 128 GB | M4 16 GB fused (`5.9 GiB` @ 8K): `176–209` prefill, `26.2–28.1` plain / `28.3` prose · `44.7` code `EAGLE3`; M4 Max expanded: `790` LongBench prefill, `159` HumanEval / `122` GSM8K `EAGLE3` |
| [Run looped Dory 2.0 4B (`1–4` loops)](recipes/dory2-4b/dory2-4b-apple-silicon.md#linux-intel-arc-xe2--xe3-vulkan-intel-arc) | Intel Arc B390 · 31 GB | **837 tokens/s** XMX prefill (`1,181 / 837 / 519` at 1 / 2 / 4 loops `bf16`, `1,269 / 876 / 539` `q4_1`); `13.3` plain / `55.2` `BurstEdit` `bf16`, `21.2` / `72.3` `q8_0`, `30.8` / `91.1` `q4_1` decode; `576/576` `llama.cpp` parity |
| [Run looped Neutrino-2 (`FV51` + `EAGLE3`) on CUDA](recipes/neutrino-2/neutrino-2-rtx3090.md) | NVIDIA RTX 3090 · `TP=1` / `TP=2` | `~113 tok/s` (`8.8 ms/tok`) `TP=1` and `~121 tok/s` (`8.3 ms/tok`) `TP=2` greedy decode (`ctx 4096`, 96-step best-of-3); `TP=2` matches `TP=1` greedy tokens (max logit diff `~0.007`), EAGLE3 draft supported (`--tp 1|2`) |
| [Run looped Dory 2.0 4B (`1–4` loops)](recipes/dory2-4b/dory2-4b-apple-silicon.md#linux-amd-radeon-890m-rdna-35-vulkan-amd-rdna-apu--amd-rdna-dgpu) | AMD Radeon 890M · 60 GB | 535 tokens/s prefill (`bf16` 2-loop, 3.3× llama.cpp Vulkan); `9.4` plain / `47.1` `BurstEdit` `bf16`, `16.3` / `68.9` `q8_0`, `25.6` / `78.4` `q4_1` decode |
| [Run looped Dory 2.0 4B (`1–4` loops) on CUDA](recipes/dory2-4b/dory2-4b-rtx3090.md) | NVIDIA RTX 3090 · 24 GB | BF16 GGUF or NVFP4 HF directory, `num_loops` per request; `288/288` greedy steps vs the `llama.cpp` fixture; **`232 / 158 / 119 / 96` tok/s** NVFP4 greedy decode at `K = 1..4` (`127 / 89 / 69 / 57` BF16), `7.6k` tok/s BF16 prefill, NIAH PASS to `127K` tokens (`12.3 GiB` at `--ctx 131072`) |
| [Run looped Dory 2.0 4B (`1–4` loops) on CUDA](recipes/dory2-4b/dory2-4b-dgx-spark.md) | NVIDIA DGX Spark · GB10 128 GB | Dory 2.0 4B (`1–4` loops) on CUDA: BF16 GGUF or NVFP4 HF directory, `num_loops` per request, one slot, `per_loop` KV; `288/288` greedy steps vs the `llama.cpp` fixture; `97.6 / 66.4 / 50.3 / 40.5` tok/s NVFP4 greedy (`40.0–17.8` BF16) at `K = 1..4`, `8.9k / 5.8k / 3.5k` tok/s prefill (`K = 1 / 2 / 4`), `4.7k` pf / `48.8` dec @ `32K`, `3.0k` / `28.1` @ `128K` & `2.1k` / `17.9` @ `256K` (`K = 2`, NIAH PASS) |
| [Score two questions with Qwen4-35B](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md) | Intel Arc B390 | 568 ms end to end |
| [Translate with Hy-MT3-1.8B](recipes/hy-mt3-1.8b/hy-mt3-1.8b-rdna35.md) | AMD Radeon 890M | 286 tokens/s total across 16 requests in 8 languages |
| [Transcribe with Cohere Nano](recipes/asr-arc-b390.md) | Intel Arc B390 | 11 seconds of audio in 52 ms, warm model |
| [Diarize with Nemotron 3](recipes/nemotron-3-diarization/nemotron-3-diarization-arc-b390.md) | Intel Arc B390 | 120 seconds of audio in 75.83 ms, warm model (1,582× real time) |
| [Diarize with Nemotron 3](recipes/nemotron-3-diarization/nemotron-3-diarization-rdna35.md) | AMD Radeon 890M | 120 seconds of audio in 169.6 ms, warm model (707× real time) |
| [Diarize with Nemotron 3](recipes/nemotron-3-diarization/nemotron-3-diarization-dgx-spark.md) | NVIDIA DGX Spark · GB10 128 GB | 100.6 seconds of audio in 15.9 ms, warm model (6,339× real time) |
| [Extract speaker embeddings with SpeechBrain ECAPA-TDNN](recipes/voice-id/README.md) | Apple M4 CPU | 1.5 s clip in 341 ms (4.4× real time); 1,000-candidate match in 0.44 ms |
| [Speak with Qwen3-TTS 0.6B CustomVoice](docs/BENCHMARKS.md#qwen3-tts-12hz-text-to-speech-06b--17b-on-apple-silicon) | Apple M4 Max | 67 ms to first audio, 5× real time |
| [Speak with Qwen3-TTS 0.6B CustomVoice](docs/BENCHMARKS.md#qwen3-tts-12hz-text-to-speech-on-nvidia-ampere-cuda-sm_86-rtx-3090) | NVIDIA RTX 3090 | 26–30 ms to first audio, 15× real time |
| [Transcribe, diarise, translate & speak](docs/BENCHMARKS.md#7b-native-asr-diarisation-translation--tts-on-1-rtx-4090-sm_89-ada) | NVIDIA RTX 4090 | 10 s FLEURS in 30 ms (Cohere Full), 98 min diarised in 0.66 s, 529 tok/s translation, 20 ms to first audio |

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
| **Native tool calling** | [Qwen 3.5 / 3.6](recipes/qwen35-qwen36/), [Qwen 3.8](recipes/qwen38-flash-next/), [Qwen4 and Swift-Qwen4](recipes/qwen4-35b-a3b/), [Inkling-2-Mini](recipes/inkling-2-mini/), [Mistral 5 Nano](recipes/nemochonk-95b-a7b/) ([multi-GPU TP=2/4 recipe](recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md)), [Dory 2.0 4B](recipes/dory2-4b/dory2-4b-apple-silicon.md) (Apple Silicon Metal, AMD RDNA 3/3.5 and Intel Arc Vulkan & CUDA on [DGX Spark](recipes/dory2-4b/dory2-4b-dgx-spark.md) / [RTX 3090](recipes/dory2-4b/dory2-4b-rtx3090.md)) |
| **Code generation, reasoning, and summaries** | The models above, plus [Nemotron 3 / 3.5](recipes/nemotron-3.5/), [Flint v1.1](recipes/flint-v1.1/), [Muse Glimmer 1.5](recipes/muse-glimmer-1.5/), [Dory 2.0 4B](recipes/dory2-4b/dory2-4b-apple-silicon.md) (Apple Silicon Metal, AMD RDNA 3/3.5 and Intel Arc Vulkan & CUDA on [DGX Spark](recipes/dory2-4b/dory2-4b-dgx-spark.md) / [RTX 3090](recipes/dory2-4b/dory2-4b-rtx3090.md)), [Neutrino-2](recipes/neutrino-2/) (Apple Silicon Metal, CUDA `TP=1|2` on [RTX 3090](recipes/neutrino-2/neutrino-2-rtx3090.md)) |
| **Vision** | [Muse Glimmer 1.5 30B on CUDA](recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md#33-native-cuda-multimodal-vision-museglimmer-50-layer-tensor-core-vit--dflash-2-32-node-tree-tp--1) (direct HF safetensors or `mmproj*.gguf`, lazy `0 MiB` idle), on Apple Silicon Metal (`mmproj*.gguf`, lazy 0 UMA until the first image; a projector that does not fit the Metal 4 working set fails once and leaves text serving up) or on AMD RDNA 3/3.5 Vulkan (`mmproj*.gguf`, eager ~1.6 GiB Q8_0), plus [vision-capable Qwen and Inkling-2-Mini checkpoints](recipes/vision-mmproj-rtx3090.md) with a matching `mmproj` projector |
| **Calibrated decisions** | Every general-purpose language model above, or dedicated decision-only encoders: **Nemotron-3.5-Decision-8B** (`mistral3`, Metal, Vulkan & CUDA — [DGX Spark](recipes/nemotron-3.5/nemotron-3.5-dgx-spark.md#nemotron-35-decision-8b-nvfp4-mistral3-bidirectional-encoder-on-dgx-spark-gb10) & [RTX 3090](recipes/nemotron-3.5/nemotron-3.5-rtx3090.md) recipes, GGUF or direct HF `BF16`/`NVFP4` safetensors) and **Perplexity Decider v1.3 (27B) / Flash v1.3 (5B)** (`pplx-decider-v4` on Apple Silicon Metal, Linux Vulkan & NVIDIA CUDA on [DGX Spark](recipes/pplx-decider/pplx-decider-dgx-spark.md) and [RTX 3090 / Ampere](recipes/pplx-decider/pplx-decider-rtx3090.md), text + 1.6 MP vision + Metal/Vulkan `locate` verbatim span extraction, GGUF or direct HF safetensors) |
| **Text translation** | [Tencent Hy-MT3-1.8B](recipes/hy-mt3-1.8b/) |
| **Speech to text** | [Cohere Transcribe 2.0 Nano and Full](recipes/cohere-transcribe-2.0/), [Whisper Large v3 and Turbo](recipes/whisper-v3/), [Nemotron 3.5 ASR Streaming](recipes/nemotron-3.5-asr/), [Nemotron 3.5 Transcribe 30B](recipes/nemotron-3.5-transcribe/) — with built-in Whisper silence/loop filtering and optional lock-free pure-Rust [Silero VAD v5/v6](docs/SPEECH.md#silence-filtering-and-silero-vad) |
| **Speaker diarisation** | [Nemotron-3-Diarization](recipes/nemotron-3-diarization/) on Apple Silicon Metal, AMD RDNA 3.5 and Intel Arc Vulkan, and NVIDIA CUDA (`RTX 3090`, `RTX 4090`, `RTX PRO 6000`, `RTX 5090`, `RTX 5060 Ti`, DGX Spark `GB10`): who spoke when, and speaker-labelled transcripts with Cohere Transcribe 2.0 or Nemotron 3.5 ASR ([guide](docs/SPEECH.md#speaker-diarisation)) |
| **Speaker voice ID** | [SpeechBrain ECAPA-TDNN](recipes/voice-id/README.md) on CPU (Apple Silicon & Linux): stateless 192-d speaker embeddings (`/v1/audio/embeddings`), open-set matching against caller-supplied candidates (`/v1/audio/voiceprints/identify`), and optional speaker attribution on diarised transcriptions ([guide](docs/SPEECH.md#speaker-voice-id-speechbrain-ecapa-tdnn)) |
| **Text to speech** | [Qwen3-TTS-12Hz](docs/SPEECH.md#text-to-speech) 0.6B and 1.7B on Apple Silicon Metal, AMD RDNA and Intel Arc Vulkan, and NVIDIA CUDA, with preset voices (CustomVoice) or a reference recording (Base) ([RTX 3090 recipe](recipes/qwen3-tts-12hz/qwen3-tts-12hz-rtx3090.md), [Intel Arc B390 recipe](recipes/qwen3-tts-12hz/qwen3-tts-12hz-arc-b390.md)); [Caramel-2](recipes/caramel-2/caramel-2-apple-silicon.md) 1.1B flow-matching TTS on Apple Silicon Metal (two voices, six tones, 48 kHz) |

Use `./lunatic-local catalog` to browse model and quantization presets by hardware. `./lunatic-local probe` estimates which ones fit **your** machine. Neither command downloads weights.

## One model, two inference modes

An agent can give a test log to **Qwen3.5-4B** or **Nemotron-3-Nano-4B** and ask for a diagnosis. The same small model can also estimate whether a retry will help and choose which component to inspect. The agent gets those decisions as structured data.

| Mode | What you get | Local endpoints |
| :--- | :--- | :--- |
| Generation | Code, explanations, or tool calls on supported models | `/v1/responses` · `/v1/messages` · `/v1/chat/completions` |
| Decisions | Yes/no probabilities, choices, or scores without parsing prose | `/v1/decisions` · `/v1/systemone` |

Both modes **share the same model weights** on one server. On supported model and backend combinations, they also **share a GPU prefix cache**. Only matching opening tokens can be reused, so different prompt templates can limit reuse even for the same document.

For models that support batched decisions, asking multiple questions together lets the engine process their common input once. Other backends evaluate questions sequentially. Glimmer on Vulkan now reuses its live KV prefix across decision questions (still evaluating suffixes sequentially, not in one segmented pass).

Dedicated decision-only encoders (**Nemotron-3.5-Decision-8B** and **Perplexity Decider v1.3 / Flash v1.3**) are optional and expose `surfaces: ["decisions", "systemone"]` (rejecting chat/generation with HTTP 400). On `pplx-decider-v4`, `/v1/systemone` also supports JSON-array batching (`[{...}, ...]`), automatic concurrent HTTP coalescing, opt-in `LUNATIC_PPLX_DECIDER_MODE=isolated` shared-state evaluation, `--max-pixels <N>` vision resolution caps, and on Apple Silicon Metal / Linux Vulkan `"type": "locate"` verbatim character-offset span extraction (auto-discovering sibling/`--locate` `locate-span/` adapters lazily with `0 MiB` idle overhead and standalone or mixed `noul`/`choice`/`score` evaluation). Check `GET /v1/models` for the active model's `surfaces`, `capabilities.locate`, and `vision` flag.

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
| Looped hybrid of DeltaProduct, attention and MLP layers | Dory 2.0 4B |
| Sliding-window and global attention | Flint and Muse Glimmer |
| Sparse attention and mixture of experts | Mistral 5 Nano (NemoChonk) |
| Vision transformer and projector | Qwen and Inkling vision encoders |
| Bidirectional / hybrid decision encoders | Nemotron-3.5-Decision-8B (`mistral3`), Perplexity Decider v1.3 27B & Flash v1.3 5B (`pplx-decider-v4`, Metal, Vulkan, DGX Spark & Ampere/RTX 3090 CUDA) |
| Speech encoder-decoder and neural audio generation | Whisper and Qwen3-TTS |

The engine reads GGUF files and selected native checkpoint directories. For most GGUF models on Linux and on a Mac with a writable model directory and enough free disk space, the first load builds a reusable `.qsc` weight cache beside the file, about as large as the model. On macOS, `--sidecar auto` prefers that reclaimable file-backed image (warm starts reuse it) and falls back to an in-memory layout when the volume is tight or read-only; `--sidecar memory` always builds in memory and writes nothing. Both are separate from the in-memory prompt cache.

Depending on the model and backend, MTP, DFlash, or DSpark propose several tokens for the model to verify together. For edits, `BurstEdit` can reuse text supplied through the OpenAI `prediction` field. See the [engine layout](docs/BENCHMARKS.md#workspace-structure) and [decision batching design](AGENTS.md#core-architecture).

</details>

### Hardware support

| Platform | Backend | Examples and limits |
| :--- | :--- | :--- |
| Apple Silicon | Metal 3 / 4 | M-series Macs, unified memory, GPU speech synthesis; single slot (`--slots 2..4` Qwen4 lanes on M5+), no `--tp`/`--pp`, GGUF only except NemoChonk consolidated, Neutrino-2, and `pplx-decider-v4` HF directories, F16 `mmproj` vision — see [macOS limitations](AGENTS.md#macos-apple-silicon-limitations) |
| NVIDIA | CUDA | Ampere and Blackwell (RTX 30 series, RTX 50 series, DGX Spark GB10 & N1X/N1 UMA); multi-GPU on selected models; RTX 3090 (`sm_86`) support matrix and known gaps: [`docs/RTX3090.md`](docs/RTX3090.md) |
| AMD Radeon | Vulkan | RDNA 3, 3.5, and 4, including Strix Point and Strix Halo |
| Intel Arc | Vulkan | Xe2 and Xe3, including Panther Lake |
| CPU | Native speech kernels | Cohere Transcribe 2.0 and Whisper Large v3 / Turbo on x86-64; SpeechBrain ECAPA-TDNN Voice ID on Apple Silicon and Linux; Qwen3-TTS has a CPU reference mode |

Support varies by model. For example, Qwen3-TTS GPU acceleration requires Apple Silicon Metal, a Vulkan device with 32-lane subgroups (AMD RDNA Wave32, or Intel Arc Xe2/Xe3 via ANV `subgroupSizeControl`) or NVIDIA CUDA; other Vulkan GPUs fall back to the CPU reference, and Nemotron 3.5 Transcribe 30B requires Apple Silicon Metal (`32+ GiB` UMA), CUDA, or Intel Arc XMX / AMD RDNA 3/3.5 Vulkan.

## Quick start

**1. Download and extract the [latest release](https://github.com/lunaroute/lunatic-local/releases/latest)** for Apple Silicon (macOS 15+) or x86-64 Linux (CUDA and Vulkan). Open a terminal in the extracted directory and check what fits:

```bash
./lunatic-local probe --ctx 32768
```

If macOS blocks a browser download, verify the archive against its published checksum before following the [first-launch instructions](AGENTS.md#the-qsc-sidecar-cache-invariant).

**2. Start a model that supports tool calls.** This example uses [Qwen4-35B-A3B (UD-IQ4_XS)](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS). Save **both GGUF shards** (about 32 GB total) next to the binary. On Linux, or on a Mac with too little RAM to [build it in memory](AGENTS.md#the-qsc-sidecar-cache-invariant), leave space for the `.qsc` weight cache. Check that the model fits before starting the server:

```bash
model=./Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
./lunatic-local info "$model" --ctx 32768
./lunatic-local serve "$model" --ctx 32768 --host 127.0.0.1 --port 8080
```

For a smaller memory budget, see the [16 GB Mac](https://github.com/lunaroute/lunatic-local/blob/main/recipes/qwen4-35b-a3b/qwen4-35b-a3b-m4-16gb.md) or [16 GB RTX 5060 Ti](https://github.com/lunaroute/lunatic-local/blob/main/recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md) recipe. Match the agent’s context limit to the server’s `--ctx`.

**Larger MoE models with less RAM:** `serve` can stream routed experts from NVMe for `qwen4exp`, `qwen35moe`, and Apple Silicon `nemochonk` (Mistral 5 Nano 95B) GGUFs without lowering the quantization. `--moe-stream auto` is the default; `off` disables streaming and `on` forces it. A positive `--moe-cache-mb <MiB>` also forces streaming under `auto` and caps **expert slots only**, not process RAM. Keep `--moe-cache-bias 0` (default) for lossless routing. `--moe-profile` / `--no-moe-profile` control `<model>.moe.prof`. Keep the first load’s `<model>.moe.qsc` for subsequent starts.

**Longer Qwen4 context & 64-slot batching on discrete NVIDIA GPUs (`--host-kv`):** When `slots × ctx` exceeds free VRAM on discrete CUDA GPUs (`auto` default; override with `--host-kv`, `--no-host-kv`, or `LUNATIC_HOST_KV_MB`), Qwen4 keeps its sparse indexer, GDN state, and GPU PLE in VRAM while automatically spilling QSA KV to UVA-mapped pinned host RAM backed by a write-through VRAM hot ring and 1-layer VRAM prefill staging (`0` CPU syncs, `100%` bit-exact parity inside single-launch CUDA Graphs). This unlocks `64 × 128K` slots (`53.6 GiB` VRAM + `80.6 GiB` RAM, `15.8K` pf / `1,607 tok/s` dec) on [RTX PRO 6000](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtxpro6000.md), `64 × 29.8K` slots & `500K` NIAH on [RTX 5090](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md), and `250K` NIAH (`2,062` pf / `96 tok/s` T2 dec) on a single 16 GB [RTX 5060 Ti](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md).

**Concurrent greedy slots on Qwen4 (Linux Vulkan, `--slots N`):** `serve model.gguf --slots N` with `N > 1` gives Qwen4 `N` concurrent decode slots on AMD and Intel Vulkan: each slot owns its KV / index region and state slot, prompts prefill one at a time into a scratch region and then decode together in one `M = B` trunk pass (smallest recorded graph, `M = 1 / 2 / 4 / 8`). On a Radeon 890M (`UD-IQ4_XS`, `--no-draft --ctx 1024`, 32-token greedy requests) three concurrent requests reach `38.8 tok/s` aggregate vs `23.8` serialized, and six reach `49.9` vs `23.5`, all with output identical to single-request runs ([measurements](docs/BENCHMARKS.md#qwen4-concurrent-decode-slots-on-amd-strix-vulkan), [recipe](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rdna35.md)). `--slots 1` keeps the prompt-history banks; sampled or multimodal requests use the single-request path with MTP, DFlash-2 and `BurstEdit`. `--slots N` allocates `N + 1` KV and state regions (one scratch).

On Linux integrated Vulkan, run `lunatic-local info model.gguf --ctx 1024 --slots 1` in the same memory scope and with the same options as `serve`. `probe` is an estimate. The loader reserves space for the trunk, context, scratch and staging, then splits large expert pools across Vulkan buffers. Under pressure it can omit extra history banks, an automatic drafter or a sibling vision projector; check the startup report. Bundled sidecars need substantial additional disk space. `LUNATIC_MOE_DIRECT_GGUF=1` selects a smaller sidecar **at creation**, not direct I/O. See [Linux AMD Strix Point measurements](docs/BENCHMARKS.md#linux-vulkan-moe-streaming-on-amd-strix-point), [Linux Arc B390 measurements](docs/BENCHMARKS.md#linux-vulkan-moe-streaming-on-arc-b390), [16 GiB Apple M4 measurements](docs/BENCHMARKS.md#moe-nvme-expert-streaming-on-16-gib-apple-silicon), and the [Mistral 5 Nano Apple Silicon recipe](recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-apple-silicon.md).

**Drafting with streamed experts on Arc B390:** Qwen4 supports [DFlash-2 and prediction-based lookup](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#drafting-with-nvme-expert-streaming). With an 8 GiB expert budget, DFlash-2 improved short Mix-33G Python and JSON decode by 29% and 45% over `--no-draft`, but not prose. Native MTP is now kept in the Linux Vulkan streaming plan when memory allows (automatic MTP is omitted under pressure); [streamed MTP results](docs/BENCHMARKS.md#qwen4-drafting-with-streamed-experts) remain experimental.

**Serving several models at one address?** `lunatic-local proxy models.yaml` keeps one base URL for multiple configured model IDs (chat, decisions, transcription, translation and speech). Groups start and stop as a unit so large models can take turns. Direct `serve` instructions above are unchanged; run `lunatic-local quickstart` or `lunatic-local proxy --help`, and see [Serve several models from one address](#serve-several-models-from-one-address).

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

## Serve several models from one address

`lunatic-local proxy` serves several configured model IDs at one address, so an agent can use the same base URL for chat, decisions, transcription, translation and speech and choose a model by ID. Each model runs as a supervised `lunatic-local serve` child. A group starts and stops as a unit; groups that share an `exclusive_pool` take turns so large models do not need to fit in memory at once. Direct `lunatic-local serve` instructions are unchanged.

```bash
./lunatic-local quickstart                           # general agent guide
# --example-config prints annotated YAML to stdout and writes no file itself.
# Refuse to overwrite an existing file, then edit paths, flags and groups for this machine:
(set -o noclobber; ./lunatic-local proxy --example-config > models.yaml) || echo "models.yaml already exists"
./lunatic-local proxy models.yaml --check
./lunatic-local proxy models.yaml
```

`proxy --example-config` needs no config file, hardware probe or installed models. `proxy models.yaml --check` runs the same validation as startup and prints resolved groups, diarizer attachments/copies and warnings; it exits zero on warnings and nonzero on errors. It does not load weights, build `.qsc` / `.asrc` sidecars, bind the configured port or promise the combination fits. Check memory with `lunatic-local info <model> --ctx N` for each model and `probe` for your hardware before serving.

A worked, tested 16 GiB Apple Silicon config — Qwen4, Muse Glimmer, Cohere and Nemotron ASR with diarization, Qwen3-TTS and Hy-MT3 — is at [`recipes/proxy/apple-silicon-m4-16gb.yaml`](recipes/proxy/apple-silicon-m4-16gb.yaml); checkpoint sources and request examples are in [`recipes/proxy/README.md`](recipes/proxy/README.md).

Children inherit the proxy process environment. There is no YAML environment field or variable expansion: put per-model flags in `args`, and set shared variables in the parent shell so `--check` and startup use the same values (for example `LUNATIC_CUDA_DEVICE`, which `--check` also reads for diarizer device eligibility):

```bash
LUNATIC_CUDA_DEVICE=0 ./lunatic-local proxy models.yaml --check
LUNATIC_CUDA_DEVICE=0 ./lunatic-local proxy models.yaml
```

### Configuration (`models.yaml`)

| Field | Default | Meaning |
| :--- | :--- | :--- |
| `host` | `127.0.0.1` | IP address to bind. Binding off loopback logs a warning: there is no authentication layer. |
| `port` | `8080` | Public port, `1`–`65535`. |
| `default_model` | none | Optional existing model ID used when a request omits `model` or sends `default`. |
| `wait_timeout_s` | `300` | Positive integer. Caps each request's pre-dispatch wait (queueing, draining and loading) and each group launch. Request wait expiry returns `504`; a group launch timeout returns `503` to waiters. A live response is never cut off to meet this deadline. |
| `kv_cache_dir` | none | Optional directory for per-model KV cache snapshots (see `models.<id>.kv_cache`). Relative paths resolve from the YAML directory; it is created on demand, so point it at a disk or tmpfs with room for a few hundred MiB per cached model. |
| `models` | required | Nonempty mapping of model IDs to model settings (`name`, `path`, `ctx`, `args`, `kv_cache`). |
| `groups` | required | Nonempty mapping of group names to group settings (`models`, `startup`, `exclusive_pool`, `diarizer`, `speaker_model`). |

Model fields: `path` (required) is a GGUF file or checkpoint directory that the proxy can inspect without loading weights (see the supported types below); `name` is free-form display text and defaults to the ID; `ctx` is an optional positive `u32` for text and decision models (omit to inherit `serve`'s defaults: `2048` for GGUF, `32768` for a directory); `args` is an optional array of `serve` flags, one argument per element (for example `["--tp", "2", "--devices", "0,1"]`). ASR, TTS and speaker-embedding models do not accept `ctx`. `kv_cache: true` (default `false`, text and decision models only, needs `kv_cache_dir`) makes the child save its conversation KV cache to `<kv_cache_dir>/<id>.kv` when the proxy stops it and reload it when it starts, so switching back to the model skips the cold re-prefill of the agent's history (Qwen4 on Metal/Vulkan and on CUDA, GGUF and HF `NVFP4`/`FP8`; see KV Snapshot in `AGENTS.md`). With `kv_cache_dir` set the YAML is authoritative: text children without `kv_cache` get `--kv-snapshot off` even if the parent shell exports `LUNATIC_KV_SNAPSHOT_DIR`.

Group fields: `models` is a nonempty ordered list of model IDs; `startup` is `lazy` (default) or `eager`; `exclusive_pool` is an optional nonblank pool name independent of device names; `diarizer` is optional (`path` to a Nemotron-3-Diarization checkpoint, plus optional `attach_to`); `speaker_model` is optional on any group that also configures a `diarizer` (`path` to an `ecapa_tdnn_speaker` checkpoint, plus optional `attach_to` narrowed to models eligible for that group's diarizer).

Rules and validation:

- Keys are unique, nonblank and case-sensitive. Model IDs travel in CLI arguments, URLs and headers, so each is one or more `/`-separated segments matching `[A-Za-z0-9][A-Za-z0-9._:+-]*` (for example `team/qwen4:fast`). `default` is reserved. Group and pool names are arbitrary internal labels.
- Every model ID belongs to exactly one group. At most one eager group may use an `exclusive_pool`.
- Paths, including relative paths in child arguments (`--draft`, `--ple`, `--mmproj`, `--moe-profile`, `--kv-snapshot`), resolve from the YAML file's directory, not the caller's working directory. There is no shell or variable expansion. Explicitly configured `--draft`, `--ple` and `--mmproj` paths must exist even alongside `--no-draft` or `--no-mmproj`, so omit disabled input paths. `--moe-profile` and `--kv-snapshot` values `0`, `off`, `false` or `none` pass through unchanged as `serve`'s disable sentinel instead of paths; `--kv-snapshot` and `--moe-profile` need not exist beforehand because the child creates them at shutdown.
- `args` accepts known `serve` options and their arity only. Extra positionals, duplicates, missing values, `--help` / `--version`, other modes and overrides of `--host`, `--port`, `--served-model-name`, `--ctx`, `--diarizer` or `--speaker-model` are rejected. Backend-specific weight and runtime validation stays in `serve`.
- `path` must be inspectable without loading weights: ASR (Cohere, Whisper or Nemotron 3.5), TTS (Qwen3-TTS), a Voice ID speaker directory (`ecapa_tdnn_speaker`), a `Nemotron-3.5-Decision-8B` or `pplx-decider-v4` HF directory, a NemoChonk directory, a Qwen4 or Inkling HF directory, or a GGUF architecture `mistral3` (Nemotron-3.5-Decision), `qwen4` / `qwen4exp`, `qwen35` (including `pplx-decider-v4` decision GGUFs) / `qwen35moe`, `flint`, `muse-glimmer`, `hunyuan-dense`, `nemotron_h` / `nemotron_h_moe`, `inkling2` / `inkling2_loop` or `dory2`. Other paths — for example a NemoChonk GGUF or a generative Qwen3.5 HF directory — are rejected by `--check` and startup even when `serve` can load them directly.
- Unknown fields, duplicate keys, multiple YAML documents and broken references are errors. Diagnostics name the field and offending ID.

### Groups, pools, memory and diarizers

- Members of a group start in listed order; requests wait until every child is ready. A partial launch, startup timeout or invalid readiness reply stops and reaps the whole attempted group, marks it `failed` and returns `503` to its waiters. A later request can retry from cold.
- A request holds a lease on its whole group through the last response byte. A switch waits for every lease, then stops and reaps all old children before starting the replacement. Groups in one pool never overlap, a live response is never interrupted to meet a switch deadline, and queued requests are served fairly in arrival order (if switch waiters cancel or time out, the resident group resumes without restarting).
- An unpooled group stays resident after its first lazy load; there is no idle eviction. Put a group in an `exclusive_pool` to let another group reclaim its memory. `eager` loads at proxy start, but a pooled eager group can still be replaced by a later request.
- The proxy does not estimate memory or schedule groups automatically. Plan the simultaneous footprint of each group (members start together) with `info` and choose `ctx`, quantization and flags for this machine. A pooled switch frees the old process's memory before the replacement loads; `.qsc`, `.asrc`, TTS caches and profiles stay on disk, so only process-local KV and warm state are lost.
- **Small-machine setup:** in the sample config, move the `audio` group into `exclusive_pool: large` so requesting any audio member replaces the resident large LLM with the whole audio group.
- `diarizer` is optional on any group. `path` must be a valid Nemotron-3-Diarization checkpoint. Omitting `attach_to` considers every ASR member; `attach_to` must be a nonempty list of distinct ASR IDs from that group and narrows eligibility. Non-ASR targets, out-of-group IDs and bad checkpoints are configuration errors.
- Each eligible selected ASR child loads its own separate diarizer copy; `--check` reports the copy count so you can limit it with `attach_to`. Automatic attachment is validated on Apple Silicon Metal, AMD RDNA 3/3.5 and Intel Arc Vulkan (device 0), and NVIDIA Ampere/Ada `sm_86`/`sm_89`, Blackwell `sm_120a` and DGX Spark `sm_121a` (following `serve` device selection, including `--device` and `LUNATIC_CUDA_DEVICE`). On a CPU-only host (or `--device cpu`) the configured diarizer is skipped with `unsupported_backend`. Incompatible or unconfirmed devices log a warning and skip attachment; ordinary ASR remains available unless the child itself fails to load, which fails the group.
- Effective configuration appears under each ASR model's `capabilities.audio_diarization` even before first load: `{"supported":true}` or `{"supported":false,"reason":"..."}` with `estimated_word_timestamps`, `not_configured`, `not_selected`, `unsupported_backend` or `unvalidated_device`. Supported means configured, not resident. A diarised request is `response_format=diarized_json`, or `verbose_json` with `diarize=true`, `1` or `yes` (same as `asr_http`). Unsupported diarisation requests return `400` before switching groups.

### Discovery and selection

- `GET /v1/models` and `/models` list all configured IDs in stable order with the existing list envelope, first/last IDs, display name, context where applicable, surfaces and known capabilities. Single-ID routes (`GET /v1/models/{id}`, `/models/{id}`, percent-decoded) are preserved; `GET /v1/models/default` (also `/models/default`) resolves `default_model` or the sole model, otherwise `404`. File paths and raw child flags are never exposed.
- `status.value` is `unloaded`, `loading`, `loaded`, `draining` or `failed`. Cold entries come from ASR/TTS inspectors and GGUF/checkpoint metadata; live entries use the child's `/v1/models` and overlay the public ID, display name, proxy state and effective diarization. Runtime-only claims are discarded on unload. GETs never start a model.
- `GET /props` and `/v1/props` describe the default text model (or the sole text-like model when no text default exists), using the configured default only if it supports text. Known properties are returned while cold, live child properties when ready, and only `{"models_autoload":true}` when ambiguous or audio-only. `models_autoload` is always `true` here. Decision-only models count as text-like for `/props`. `/props` never picks the most recently loaded model or starts one.
- `GET /health` reports proxy liveness, not whether every lazy model is running: `starting` during eager activation, `degraded` after group failures, otherwise `ok` (HTTP 200 while accepting requests). Failures do not block unrelated groups.
- POST paths: `/v1/completions`, `/v1/chat/completions`, `/v1/responses`, `/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/decisions`, `/decisions`, `/v1/systemone`, `/systemone`, `/v1/audio/transcriptions`, `/v1/audio/translations`, `/v1/audio/speech`, `/v1/audio/embeddings` and `/v1/audio/voiceprints/identify`. Unknown routes return `404`; there is no generic forwarding.
- Selectors: the JSON top-level `model`; the SystemOne multipart `request` JSON's `model`; the audio multipart form field `model`; ASR raw audio and Voice ID (`/v1/audio/embeddings`, `/v1/audio/voiceprints/identify`) also accept query `model`, with a nonempty form field overriding it. Standalone `/v1/audio/embeddings` and `/v1/audio/voiceprints/identify` route only to standalone `ecapa_tdnn_speaker` entries (never waking a GPU ASR pool). Explicit unknown ID → `404`; wrong surface or malformed selector → `400`. Omitted or `default` chooses `default_model` if it supports the endpoint, otherwise the sole compatible model; if ambiguous or none, `400` asks for a model ID. The proxy never substitutes a different model.
- Route, body size, framing needed for routing, selector, surface, ASR task/diarisation compatibility, and Voice ID candidates/`model_key`/calibration checks are validated before eviction. Endpoint-specific validation stays in the child: a bad prompt, voice, codec, streaming option or audio file can still cause a switch and a child-side `4xx`.

### Limits, relay, failures and shutdown

- Admission limits: at most `64` concurrent POST requests and `512 MiB` of concurrently reserved upload bytes (a request reserves its `Content-Length`, or the endpoint cap for chunked bodies). Exhausted admission returns `503`. Request body caps are `32 MiB` for text/decisions and Voice ID (`/v1/audio/embeddings`, `/v1/audio/voiceprints/identify`), `256 MiB` for ASR transcriptions/translations and `16 MiB` for TTS; oversize bodies return `413`. `wait_timeout_s` applies only before dispatch (`504` on request wait expiry, `503` on group launch timeout); no new proxy generation timeout runs after dispatch.
- The proxy relays the original body bytes, path and query with a recomputed `Content-Length`. It forwards `Content-Type` (including multipart boundaries), `X-Session-Id`, `X-Lunatic-Session` and `Typesafe-Danger-Zone-Images`; it strips connection-specific headers, caller credentials and `Host`. Status, end-to-end headers (including prefix-cache metrics) and body stream back immediately; SSE and PCM stream with backpressure and the proxy never replays inference. Broken upstream before headers → `502`; broken stream after headers stays an error. A clean HTTP EOF stays clean (no SSE terminator is synthesized).
- Client half-close is not supported: a client FIN cancels the connection even before upstream response headers, so do not half-close the write side before reading a response.
- A crashed child makes its group unavailable: drain live responses, then clean up siblings. If a text worker fails while its HTTP listener stays up, an upstream `503` or unexpected transport failure checks that same child's `/health` with a short timeout; the original result is forwarded, and a failed health check is handled as a crash after draining. Stale checks from an old child are ignored. Ordinary application errors do not trigger background polling or restarts.
- Children are launched as the current executable with `serve <path> --host 127.0.0.1 --port 0 --served-model-name <id>` plus resolved flags and inherit the proxy process environment (for example `LUNATIC_CUDA_DEVICE`). There is no YAML environment mapping; requests cannot set flags, paths, ports, executables or environment variables. Configuration is local and trusted.
- `SIGINT` or `SIGTERM` stops admission, rejects queued requests with `503`, allows a bounded drain, then terminates and reaps every child (including those still loading). Bounds: HTTP connections get up to `2 s` for graceful shutdown and up to `2 s` more to finish connection cleanup, a group with live leases gets at most a `30 s` lease grace, and each child gets `SIGTERM` with up to `10 s` before `SIGKILL`. If an exit cannot be confirmed, the pool blocks rather than risking overlapping groups. Children also exit if the parent disappears.
- Lifecycle logs go to stderr: group loading/loaded/stopped/failed transitions with elapsed times, child exit causes and the received signal. Prompts, uploads, credentials and full child argv are never logged.

### Try the proxy

```bash
curl -fsS http://127.0.0.1:8080/v1/models    # status.value: unloaded / loading / loaded / draining / failed

# First request loads the coding group and chats with qwen4.
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"qwen4", "temperature":0, "max_tokens":64,
  "messages":[{"role":"user","content":"Say hello."}]
}'

# Transcribe with cohere (add -F response_format=diarized_json for speaker labels).
curl -fsS http://127.0.0.1:8080/v1/audio/transcriptions \
  -F file=@audio.wav -F model=cohere

# Speech synthesis with the configured TTS model (add --cpu to its args on hosts without Metal).
curl -fsS http://127.0.0.1:8080/v1/audio/speech -H 'Content-Type: application/json' -d '{
  "model":"tts", "input":"Hello from lunatic-local.", "voice":"ryan", "language":"english", "response_format":"wav"
}' --output welcome.wav

# HY-MT3 translation uses chat completions, not /v1/audio/translations.
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"hy-mt3", "temperature":0, "max_tokens":256,
  "messages":[{"role":"user","content":"Translate into English: ..."}]
}'

# Switching to flint drains qwen4 after its live response finishes, then replaces it.
curl -fsS http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"flint", "temperature":0, "max_tokens":64,
  "messages":[{"role":"user","content":"Say hello."}]
}'
curl -fsS http://127.0.0.1:8080/v1/models
```

## Guides and reference

- [Model and hardware recipes](recipes/) · [Muse Glimmer 1.5 on DGX Spark](recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md) · [Qwen 3.x & `NVFP4` on DGX Spark](recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md) · [Vision](recipes/vision-mmproj-rtx3090.md) · [Translation](recipes/hy-mt3-1.8b/)
- [Speech: CLI, HTTP, and embedded libraries](docs/SPEECH.md) · [Speaker voice ID](recipes/voice-id/README.md) · [CPU-only transcription](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-cpu.md) · [Whisper on CPU](recipes/whisper-v3/whisper-v3-cpu.md)
- [CLI and HTTP API reference](AGENTS.md) · [Benchmarks and tuning](docs/BENCHMARKS.md)

[Contributors](CONTRIBUTORS.md) · [Apache-2.0 license](LICENSE) · Copyright 2026 LunaRoute, Inc.
