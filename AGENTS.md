# `lunatic-local` — Agent & Automation Guide (`AGENTS.md`)

This document is a self-contained operational guide for AI agents, tool-calling orchestrators, and automated scripts operating a `lunatic-local` release archive (`lunatic-local-vX.Y.Z-<target>.tar.gz`).

---

## 1. Package Contents & Capabilities

A `lunatic-local` release archive contains:

| File | Purpose |
|---|---|
| `lunatic-local` | Primary CLI & HTTP/1.1 inference + calibrated decision server (`/v1/models`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/systemone`, `/v1/decisions`). |
| `perf_graph` *(macOS)* | Direct Metal 4 benchmark & speculative decoding runner (`--pp`, `M=1` decode, `--lookup`, `--dflash` + 2-branch Weaver tree). |
| `perf_inkling` | Inkling-2-Mini CUDA / Vulkan / Metal benchmark, parity & perplexity harness. |
| `AGENTS.md` | This agent operational guide and exact HTTP/CLI schema reference. |
| `README.md` | Architecture overview and hardware benchmark tables. |
| `LICENSE` / `NOTICE` | Apache License 2.0 & attribution notice (`Copyright 2026 LunaRoute, Inc.`). |

### Supported Backends & Model Architectures (Auto-Detected)
- **macOS (`aarch64-apple-darwin`, `macOS 15.0+`, Apple Silicon M1, M2, M3, M4 & M5+):** Zero external dependencies (links only Apple system frameworks). Uses native **Metal 4** (`MTL4CommandQueue` + `MTL4ArgumentTable` + `MTLResidencySet`) on macOS 26+ and **Metal 3 + `MTLResidencySet`** on macOS 15 across `MTLGPUFamilyApple7..Apple10` (with portable bitwise `BF16` for M1/M2 and opt-in `LUNATIC_ENABLE_NAX=1` Metal 4 `matmul2d` cooperative-tensor dispatch for M5+).
- **Linux (`x86_64-unknown-linux-gnu`, `glibc >= 2.35`):** Dynamically `dlopen`s **NVIDIA CUDA** (`sm_120a` Blackwell & `sm_86` Ampere, `TP=1` or PCIe `TP=2`, zero `cuBLAS`/`NCCL`) or **Vulkan 1.3** (Intel Xe2/Xe3 XMX, AMD RDNA 3/3.5 WMMA).
- **Model Families & Quantizations:** `qwen35` (Qwen 3.5 / 3.8 dense, auto-discovering sibling `*dflash*.gguf`), `qwen35moe` (Qwen 3.5 / 3.6 MoE), `qwen4` / `qwen4exp` (single-file or `-00001-of-0000N.gguf` multi-shard, auto-discovering sibling or `MTP/dflash-*.gguf` block-8 **DFlash 2** drafters and `mtp-*.gguf` heads, plus `BurstEdit` / OpenAI `"prediction"` and `T > 0` speculative rejection sampling), `inkling2_loop` (Thinking Machines Inkling-2-Mini GGUF or native HF safetensors directory on CUDA), and `flint` (RecursiveSI Flint v1.1) across all 23 canonical `.qsc` formats (`BF16`, `F16`, `F32`, `NVFP4`, `Q8_0`, `Q6_K`, `Q5_K`, `Q5_1`, `Q5_0`, `Q4_K`, `Q4_1`, `Q4_0`, `Q3_K`, `Q2_K`, `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, `IQ1_S`).
- **Multimodal Vision (`mmproj`):** Automatically discovers a sibling `mmproj*.gguf` in the same directory as `<model.gguf>` (or pass `--mmproj <path>` / `--no-mmproj`), enabling image inputs across `/v1/chat/completions`, `/v1/messages`, `/v1/systemone`, and `/v1/decisions`.

### The `.qsc` Sidecar Cache Invariant
- On first load of `<model>.gguf`, `lunatic-local` writes a lossless sibling `<model>.qsc` cache (`16384`-byte page-aligned on macOS UMA, `4096`-byte aligned on Linux) separating quantized codes and scale parameters for zero-copy GPU import.
- **Never delete `<model>.qsc` between runs** unless disk space is needed; reusing `<model>.qsc` makes subsequent startups near-instant. If `<model>.gguf` changes, `lunatic-local` detects the mtime/size mismatch and rebuilds `<model>.qsc` automatically.
- If downloaded via a macOS web browser that attaches Gatekeeper quarantine attributes, clear them once with:
  ```bash
  xattr -dr com.apple.quarantine .
  ```

---

## 2. Recommended Agent Workflow (Step-by-Step)

### Step 1: Probe Hardware & Discover Runnable Models (`lunatic-local probe` / `catalog`)
Before selecting or downloading a model on an unfamiliar machine, run `probe` to detect the exact hardware (Apple Silicon unified memory + Metal working set, NVIDIA CUDA GPU count/SM/VRAM, or AMD/Intel Vulkan GPU + UMA/TTM memory) and see which LLM and ASR models + quantizations actually fit:
```bash
./lunatic-local --version
./lunatic-local probe              # human-readable table of detected hardware & runnable LLMs/ASR
./lunatic-local probe --json       # machine-readable JSON (best for agents/orchestrators)
./lunatic-local probe --ctx 16384  # test fit at a larger context window
./lunatic-local catalog            # browse all supported hardware targets, models & quantizations
```

### Step 2: Check Exact GGUF Memory Budget Before Loading (`lunatic-local info`)
Always run `info` before `serve` on an unfamiliar machine or context size to confirm `total GiB` fits within `GPU heap GiB`:
```bash
./lunatic-local info /path/to/model.gguf --ctx 8192 --slots 1
```
- If `total` approaches or exceeds `GPU heap` (or unified memory working set on macOS), lower `--ctx` (e.g. `--ctx 4096`), reduce `--slots`, use a smaller quantization (`IQ4_XS` / `Q4_K_M` / `UD-IQ3_XXS`), or shard across 2 CUDA GPUs (`--tp 2 --devices 0,1`).
- **Qwen4 / Swift-Qwen4 Standalone Engram & N-Gram PLE Tables (`qwen4exp`):** `Swift-Qwen4-35B-A3B` (`GSQ-RCO`, `ukisai`, `IsValorum`, `bartowski`) ships `per_layer_token_embd.weight` outside the trunk shards as a standalone `engram/*.{gguf,gguf_file}` or `ngram/*.{gguf,gguf_file}`. `lunatic-local` auto-discovers it from `./`, `./engram/`, `./ngram/`, `../engram/`, or `../ngram/` (preferring compact `IQ4_NL`/`Q5_1`/`Q8_0` over 41 GiB `BF16` and paging via zero-copy `mmap` with `0 GiB` GPU VRAM on macOS), or you can pass `--ple /path/to/engram.gguf_file` explicitly. External `*mtp*.gguf` heads (e.g. `Strata_mtp-*.gguf`) and `dflash-Qwen4-*.gguf` drafters in `./` or `./MTP/` are also auto-discovered.

### Step 3: Start the Server & Poll Readiness (`GET /v1/models`)
Pick an explicit loopback port, redirect logs to a file, and poll `GET /v1/models` until HTTP 200 (note: the very first run on a new `.gguf` builds `<model>.qsc`, which takes a few seconds for 4B models and 20–60s for 27B–35B models):

```bash
./lunatic-local serve /path/to/model.gguf \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx 8192 \
  >/tmp/lunatic-serve.log 2>&1 &
SERVER_PID=$!

# Poll until ready
until curl -fsS http://127.0.0.1:8080/v1/models >/dev/null 2>&1; do
  kill -0 "$SERVER_PID" 2>/dev/null || { cat /tmp/lunatic-serve.log >&2; exit 1; }
  sleep 0.5
done
```

Inspect `GET /v1/models` to discover the active model ID, enabled surfaces, and whether multimodal vision (`"vision": true`) is active:
```bash
curl -fsS http://127.0.0.1:8080/v1/models
```
```json
{
  "object": "list",
  "data": [
    {
      "id": "Qwen3.5-4B",
      "object": "model",
      "surfaces": ["chat", "decisions", "systemone"],
      "vision": false
    }
  ]
}
```

### Step 4: Clean Shutdown
Send `SIGTERM` (`kill "$SERVER_PID"`) when finished so GPU/UMA residency sets and sockets close cleanly.

> **Maintainer / Agent Note (Catalog & Probe Parity):** Whenever a new model, model architecture, ASR backend, quantization profile, or hardware target is added to `lunatic-local`, update `crates/cli/src/catalog.rs` (hardware targets, model specs, quantizations) and `crates/cli/src/probe.rs` (hardware detection / target matching) in the same change so `lunatic-local catalog` and `lunatic-local probe` remain accurate.

---

## 3. HTTP API Reference & Exact Payloads

### 3.1 OpenAI Chat Completions (`POST /v1/chat/completions`)

- **Important Agent Note on Reasoning Models (`Qwen3.5`, `Qwen4`, `Inkling-2`, `Flint`):**
  - By default, reasoning models emit `<think>...</think>` blocks before the final answer.
  - For **fast, direct, concise answers or structured JSON extraction**, pass `"reasoning_effort": "none"` (or start the server with `--reasoning-effort none`).
  - When reasoning is enabled (`"low" | "medium" | "high" | "max"`), budget **`"max_tokens": 1024` or higher** so generation is not truncated mid-thought (`"finish_reason": "length"`).

```bash
curl -fsS http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "reasoning_effort": "none",
    "temperature": 0.0,
    "max_tokens": 256,
    "stream": false,
    "messages": [
      {"role": "system", "content": "Reply concisely."},
      {"role": "user", "content": "Explain unified memory in two sentences."}
    ]
  }'
```

- **Streaming SSE:** Set `"stream": true` (and optional `"stream_options": {"include_usage": true}`).
- **Prefix cache telemetry:** Responses include `"usage": { ..., "prompt_tokens_details": {"cached_tokens": N} }`. Keep conversation history append-only across agent turns to maximize `cached_tokens` hits (including prior assistant replies).
- **Predicted Outputs (`BurstEdit` for code/file edits):** Pass `"prediction": {"type": "content", "content": "<original file text>"}` when asking the model to edit an existing file; `lunatic-local` indexes both raw and JSON-escaped/diff shadow views with a warm forward cursor for `105–115+ tok/s` lossless speculative bursts (even with `--no-draft`).
- **Sampling controls (`T >= 0` speculative):** `"temperature"`, `"top_p"`, `"top_k"` (exact Leviathan/Chen speculative rejection sampling keeps `DFlash` and `ShadowBurst` active at `temperature > 0`), `"min_p"`, `"seed"`, `"stop"`.
- **Multimodal images (when `"vision": true`):** Pass OpenAI content blocks with inline base64 data URLs (`{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}}`). On macOS UMA, sibling `mmproj` encoders register lazily (`0 MB` wired memory until the first image request arrives).

---

### 3.2 OpenAI Responses (`POST /v1/responses`)

Stateless Responses API surface (always `store: false`; resend the full conversation each turn — `previous_response_id` is rejected with 400):

```bash
curl -fsS http://127.0.0.1:8080/v1/responses \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "instructions": "You are a precise coding assistant.",
    "input": [
      {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Write a Python one-liner to reverse a list."}]}
    ],
    "reasoning": {"effort": "none"},
    "max_output_tokens": 256
  }'
```

- **Input items:** `message` (with `input_text`/`output_text`/`input_image` parts), `reasoning` (raw
  `reasoning_text` parts replay into the thinking block; `encrypted_content` is ignored), `function_call`
  (`call_id`/`name`/`arguments`), and `function_call_output` (`call_id`/`output`). Unknown item types are
  skipped.
- **Output items:** `reasoning` (raw `reasoning_text` parts), `message` (`output_text`), `function_call`
  (`name` + JSON-string `arguments`), plus `usage` and `incomplete_details` (`max_output_tokens`) when the
  cap truncates mid-thinking.
- **Streaming:** `stream: true` emits `response.created`, `response.output_item.added`,
  `response.reasoning_text.delta` / `response.output_text.delta` / `response.function_call_arguments.delta`,
  the matching `.done` events, and a terminal `response.completed` (or `response.incomplete`).
- **Defaults:** `max_output_tokens` (also `max_tokens` / `max_completion_tokens`) defaults to the smaller of
  the server context and 8192 — never the old 512 that starved thinking models into empty turns.

### 3.3 Anthropic Messages (`POST /v1/messages`)

Compatible with Anthropic SDKs and Claude Code / tool harnesses targeting `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`:

```bash
curl -fsS http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "max_tokens": 256,
    "system": "You are a precise coding assistant.",
    "messages": [
      {"role": "user", "content": "Write a Python one-liner to reverse a list."}
    ]
  }'
```

---

### 3.4 SystemOne Calibrated Multi-Question Decisions (`POST /v1/systemone`)

Evaluates **multiple typed decision questions over a shared `state` in a single calibrated forward pass** (reusing the prefilled `state` KV/recurrent prefix across all questions in the request, returning exact normalized probabilities and confidence scores instead of brittle free-text regex parsing).

#### Supported Question Types in `questions.<question_key>`:
1. **`"noul"`** (calibrated boolean probability `0.0..=1.0`):
   ```json
   {"type": "noul", "instructions": "Is the customer reporting a duplicate billing charge?"}
   ```
   Returns: `{"type": "noul", "noul": 0.997236}`
2. **`"choice"`** (mutually exclusive named options; `criteria` is an object mapping `<option_key>` to description string or `null`):
   ```json
   {
     "type": "choice",
     "instructions": "Which team owns this ticket?",
     "criteria": {
       "billing": "Invoices, refunds, duplicate charges",
       "engineering": "API outages, SDK bugs",
       "sales": null
     }
   }
   ```
   Returns: `{"type": "choice", "choice": "billing", "confidence": 0.9908, "probabilities": {"billing": 0.9988, "engineering": 0.0008, "sales": 0.0004}}`
3. **`"score"`** (ordinal rubric; `criteria` is an ordered array of `2..N` level labels from `0` to `N-1`, returning expected value `0..(N-1)` plus per-level probabilities and `legend`):
   ```json
   {
     "type": "score",
     "instructions": "How urgent is this issue?",
     "criteria": ["Low", "Medium", "High"]
   }
   ```
   Returns: `{"type": "score", "score": 1.9973, "confidence": 0.9880, "probabilities": {"0": 0.0010, "1": 0.0006, "2": 0.9984}, "legend": {"0": "Low", "1": "Medium", "2": "High"}}`
4. **`"box"`** (normalized `[0, 1]` bounding-box localization when `"vision": true`):
   ```json
   {"type": "box", "instructions": "Locate the primary submit button."}
   ```
   Returns: `{"type": "box", "top": 0.52, "bottom": 0.75, "left": 0.28, "right": 0.68}`

#### Complete `/v1/systemone` Example:
```bash
curl -fsS http://127.0.0.1:8080/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "state": {
      "ticket_id": "SUP-9042",
      "tier": "enterprise",
      "message": "Our card was charged $499 twice for the same invoice and our prod key was suspended."
    },
    "questions": {
      "is_duplicate": {
        "type": "noul",
        "instructions": "Is the user reporting a duplicate charge?"
      },
      "owner": {
        "type": "choice",
        "instructions": "Which team should handle the refund?",
        "criteria": {
          "billing": "Refunds, invoices, duplicate charges",
          "sales": "New quotes and contracts"
        }
      },
      "urgency": {
        "type": "score",
        "instructions": "Ticket urgency given tier and production impact",
        "criteria": ["Low", "Medium", "High"]
      }
    }
  }'
```

#### Multimodal Images on `/v1/systemone`:
- Requires a loaded vision projector (`"vision": true` in `GET /v1/models`) **and** header `TypeSafe-Danger-Zone-Images: true`.
- Images must be PNG or JPEG with both width and height in `280..=1568` pixels (`<= 16 MiB`), passed either as `"images": ["data:image/png;base64,..."]` in JSON or via `multipart/form-data` (`request` JSON part with `"assets": {"{{img0}}": "img0"}` + binary image part `img0`).

---

### 3.5 OpenAI Decisions (`POST /v1/decisions`)

Evaluates an ordered `questions` array against structured `input` items (`input_text`, `input_json`, `input_image`, `function_call`, `function_call_output`) with automatic cross-request GPU prefix caching (`usage.input_tokens_details.cached_tokens`):

```bash
curl -fsS http://127.0.0.1:8080/v1/decisions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "default",
    "input": [
      {"role": "user", "content": [
        {"type": "input_text", "text": "Evaluate PR merge readiness."},
        {"type": "input_json", "data": {"ci_green": true, "approvals": 2, "conflicts": false}}
      ]}
    ],
    "questions": [
      {"type": "predicate", "name": "can_merge", "instructions": "Are CI checks green with approvals and no conflicts?"},
      {"type": "choice", "name": "action", "instructions": "Next action", "choices": [
        {"value": "merge", "description": "Ready to merge"},
        {"value": "request_changes", "description": "Blocked by CI or conflicts"}
      ]},
      {"type": "score", "name": "confidence_tier", "instructions": "Merge safety", "levels": [
        {"label": "risky"},
        {"label": "safe", "description": "All checks passing"}
      ]}
    ]
  }'
```

---

## 4. Direct CLI Speculative Decoding & Benchmarking (`perf_graph` / `perf_inkling`)

When benchmarking raw silicon speed or running standalone batch generation without HTTP:

```bash
# Inspect all options
./perf_graph --help

# 1. Hardware matrix 512-token prompt prefill benchmark
./perf_graph --model /path/to/Qwen3.5-4B-IQ4_XS.gguf --pp 512

# 2. Lossless DFlash + 2-branch Weaver block-diffusion speculative decoding (macOS Metal 4 / Vulkan)
./perf_graph \
  --model /path/to/Qwen3.5-4B-IQ4_XS.gguf \
  --dflash /path/to/qwen35-4b-dflash-Q4_K_M.gguf \
  --n-gen 256 \
  --prompt "<|im_start|>user
Derive the closed-form sum 1^2 + 2^2 + ... + n^2 by induction.<|im_end|>
<|im_start|>assistant
<think>
</think>

"

# 3. Draft-free empirical n-gram Prompt-Lookup (`--lookup`) speculative decoding (ideal for code edits/refactors)
./perf_graph \
  --model /path/to/Qwen3.5-4B-IQ4_XS.gguf \
  --lookup "<|im_start|>user
Refactor the function below...<|im_end|>
<|im_start|>assistant
<think>
</think>

" \
  --n-gen 128
```
