# Running Inkling 2 Mini on NVIDIA RTX 5090 (`lunatic-local`)

Step-by-step recipe to run Thinking Machines' native **Inkling 2 Mini** checkpoint (`NVFP4` + `MXFP8` + `BF16` + `mtp.safetensors` DSpark speculative decoding) on a single **NVIDIA GeForce RTX 5090 (32 GB GDDR7, `sm_120a`)**:
- **Single-User Lossless (`--ctx 32768`)**: **572–597 tok/s** `tg128`, **252–798 tok/s** `/v1/chat/completions` streaming (`18.93 GiB` / `19,380 MiB` VRAM).
- **Single-User Overdrive (`--spec-margin 0.7`)**: **341–891 tok/s** (**1,001 tok/s** sustained on structured code/tests).
- **64-Concurrent Server (`--slots 64 --ctx 4096`)**: **1,692–1,835 tok/s** at `temp=1.0, top_p=0.95` (**2,473–2,490 tok/s** greedy, **76–135 ms** median TTFT, `28,670 MiB` VRAM).
- **Long-Context (`--ctx 524288`)**: **512K context** (`26.57 GiB` VRAM, **92.9K–220.0K tok/s** warm `PrefixCache` prefill) — with zero external CUDA runtime libraries required beyond the NVIDIA driver (`libcuda.so.1`).

---

## Prerequisites

- **GPU:** 1× NVIDIA GeForce RTX 5090 (32 GB GDDR7, compute capability `12.0` / `sm_120a`)
- **OS:** Linux `x86_64` (`glibc >= 2.35`, e.g. Ubuntu 22.04 or 24.04)
- **NVIDIA Driver:**
  - Host NVIDIA driver **`>= 580`** (`libcuda.so.1` loaded dynamically at runtime via `dlopen` — **no `libcublas` or CUDA toolkit installation required**!)

---

## 1. Download Prebuilt `lunatic-local` Binary

```bash
curl -fLO https://github.com/lunaroute/lunatic-local/releases/download/v0.3.0/lunatic-local-v0.3.0-x86_64-unknown-linux-gnu.tar.gz
curl -fLO https://github.com/lunaroute/lunatic-local/releases/download/v0.3.0/lunatic-local-v0.3.0-x86_64-unknown-linux-gnu.tar.gz.sha256

sha256sum -c lunatic-local-v0.3.0-x86_64-unknown-linux-gnu.tar.gz.sha256
tar -xzf lunatic-local-v0.3.0-x86_64-unknown-linux-gnu.tar.gz
cd lunatic-local-v0.3.0-x86_64-unknown-linux-gnu
./lunatic-local --version
```

---

## 2. Download Native `thinkingmachines/Inkling-2-Mini` Checkpoint (~20 GB)

`lunatic-local` loads Thinking Machines' untouched safetensors + `mtp.safetensors` DSpark drafter directly (no GGUF conversion or `.qsc` sidecar needed):

```bash
pip install -U "huggingface_hub[cli,hf_transfer]"
HF_HUB_ENABLE_HF_TRANSFER=1 hf download thinkingmachines/Inkling-2-Mini \
  config.json hf_quant_config.json tokenizer.json \
  model-00001-of-00001.safetensors mtp.safetensors \
  --local-dir ./models/Inkling-2-Mini
```

---

## 3. Start the Local HTTP Server

`lunatic-local serve` exposes OpenAI `/v1/chat/completions`, `/v1/decisions`, TypeSafe Jev `/v1/systemone`, and Anthropic `/v1/messages` on `127.0.0.1:<port>` (pass `--host 0.0.0.0` to listen externally, and `--reasoning-effort high` to default omitted `reasoning_effort` to `<|content_thinking|>`). *(On multi-GPU machines, prefix with `CUDA_VISIBLE_DEVICES=0` to select the RTX 5090.)*

### Standard Lossless Mode (`32K` context — 572–597 tok/s `tg128`, up to 798 tok/s HTTP, `18.93 GiB` VRAM)
Out-of-the-box, `lunatic-local` maps `embed.weight` and a chunk-boundary `PrefixCache` (`93K–220K tok/s` warm TTFT) into pinned host memory (`0` extra VRAM), pre-swizzles MoE weights/scales into warp-coalesced MMA tiles with 4-stage `cp.async` decode rings, uses 1-sync pipelined `verify(w) -> commit -> draft` CUDA Graphs (`w ∈ {1..8, 10, 12, 16}`) extended by an O(1) `SuffixHashTable` and ASCII/code-weighted `32K` MTP shortlist, and runs 64-key `sm_120a` `QMMA.SF.16832` FP8 FlashAttention:
```bash
./lunatic-local serve ./models/Inkling-2-Mini --port 8080 --ctx 32768
```

### Single-User Overdrive Mode (`--spec-margin 0.7` — 341–891 tok/s, 1,001 tok/s sustained on code/tests)
Accepts draft tokens within `0.7` logits of greedy `max_logit` via a 1-row FP8 unembed dot check (`~0.15 us`, zero extra VRAM):
```bash
./lunatic-local serve ./models/Inkling-2-Mini --port 8080 --ctx 32768 --spec-margin 0.7
```

### High-Concurrency 64-Slot Batching Mode (`--slots 64 --ctx 4096` — 1,692–1,835 tok/s @ `temp=1.0`, 2,490 tok/s greedy, `28.0 GiB` VRAM)
Serves up to 64 simultaneous users via uniform FP8 E4M3 ring SWA + global KV pools, ragged Tensor-Core prefill, `DtoD` duplicate-prefix slot cloning, CUDA-graphed `B ∈ {2, 4, 8, 16, 32, 64}` decode steps, and on-GPU stochastic nucleus sampling (`ink2_sample_rows_f32`), while automatically taking the single-user DSpark fast path (`471 tok/s`) when `c = 1`:
```bash
./lunatic-local serve ./models/Inkling-2-Mini --slots 64 --ctx 4096 --host 0.0.0.0 --port 8080
```

### Strict BF16 Mode (`32K` context — ~361 tok/s `tg128`, `20.1 GiB` VRAM)
```bash
./lunatic-local serve ./models/Inkling-2-Mini --bf16 --kv-bf16 --port 8080 --ctx 32768
```

### 512K Long-Context Mode (`524,288` tokens — 6,070 tok/s prefill, 115 tok/s decode, `26.57 GiB` VRAM)
```bash
./lunatic-local serve ./models/Inkling-2-Mini --port 8080 --ctx 524288
```

---

## 4. Query the Server

### OpenAI `/v1/chat/completions`
```bash
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Write a concise Python LRU cache with unit tests."}],
    "max_tokens": 512,
    "temperature": 0.0
  }' | jq -r '.choices[0].message.content'
```

### Anthropic `/v1/messages` (Streaming SSE)
```bash
curl -sN http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Explain TLS 1.3 handshakes briefly."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

> **Note:** On single-user requests, `temperature: 0.0` runs the adaptive `w <= 16` CUDA-graphed DSpark + `SuffixHashTable` speculative pipeline (`572–597 tok/s` `tg128`, `252–798 tok/s` lossless HTTP, `341–891 tok/s` / `1,001 tok/s` sustained with `--spec-margin 0.7`). With `--slots 64`, concurrent bursts at `temperature: 1.0, top_p: 0.95` run CUDA-graphed 64-slot Tensor-Core decode + on-GPU `ink2_sample_rows_f32` sampling (`1,692–1,835 tok/s` @ `temp=1.0`, `2,473–2,490 tok/s` @ `temp=0.0`, `76–135 ms` median TTFT).

---

## 5. Optional: Run Built-In RTX 5090 Benchmarks

The release archive also includes `perf_inkling` for offline throughput, perplexity, and Needle-in-a-Haystack verification:

```bash
# 8-token DSpark decode throughput (128 tokens)
./perf_inkling --model ./models/Inkling-2-Mini --iters 128

# 4096-token prefill throughput (~18,729 tok/s on RTX 5090)
./perf_inkling --model ./models/Inkling-2-Mini --pp 4096

# 128K NIAH (19.71 GiB VRAM) & 512K Needle-in-a-Haystack retrieval (85.7s prefill, 26.39 GiB VRAM)
./perf_inkling --model ./models/Inkling-2-Mini --ctx 135168 --chunk 1024 --niah 131072
./perf_inkling --model ./models/Inkling-2-Mini --ctx 524288 --chunk 1024 --niah 520000
```
