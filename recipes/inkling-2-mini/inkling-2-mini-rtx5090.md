# Running Inkling 2 Mini on NVIDIA RTX 5090 (`lunatic-local`)

Step-by-step recipe to run Thinking Machines' native **Inkling 2 Mini** checkpoint (`NVFP4` + `MXFP8` + `BF16` + 8-token `mtp.safetensors` DSpark speculative decoding) on a single **NVIDIA GeForce RTX 5090 (32 GB GDDR7, `sm_120a`)** at **~459–502 tok/s** decode, **~18,580 tok/s** `pp4096` prefill, and up to **512K context**.

---

## Prerequisites

- **GPU:** 1× NVIDIA GeForce RTX 5090 (32 GB GDDR7, compute capability `12.0` / `sm_120a`)
- **OS:** Linux `x86_64` (`glibc >= 2.35`, e.g. Ubuntu 22.04 or 24.04)
- **NVIDIA Driver & CUDA 13 Runtime:**
  - Host NVIDIA driver **`>= 580`** (e.g. `580+` / `610+`)
  - CUDA 13 `libcublas.so.13` available in library path (`apt install libcublas-13-1` on bare metal, or run inside `nvidia/cuda:13.1.2-runtime-ubuntu24.04`)

---

## 1. Download Prebuilt `lunatic-local` Binary

```bash
curl -fLO https://github.com/lunaroute/lunatic-local/releases/download/v0.1.0/lunatic-local-v0.1.0-x86_64-unknown-linux-gnu.tar.gz
curl -fLO https://github.com/lunaroute/lunatic-local/releases/download/v0.1.0/lunatic-local-v0.1.0-x86_64-unknown-linux-gnu.tar.gz.sha256

sha256sum -c lunatic-local-v0.1.0-x86_64-unknown-linux-gnu.tar.gz.sha256
tar -xzf lunatic-local-v0.1.0-x86_64-unknown-linux-gnu.tar.gz
cd lunatic-local-v0.1.0-x86_64-unknown-linux-gnu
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

`lunatic-local serve` exposes both OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` on `127.0.0.1:<port>`. *(On multi-GPU machines, prefix with `CUDA_VISIBLE_DEVICES=0` to select the RTX 5090.)*

### Standard Fast Mode (`32K` context — ~459–502 tok/s `tg128`, `21.5 GiB` VRAM)
Out-of-the-box, `lunatic-local` pre-swizzles MoE weights/scales into warp-coalesced MMA tiles, quantizes attention input projections, LM head, and MTP projections to row-wise `FP8 E4M3` (keeping `W_o` in `BF16`), stores global KV in exact-scale `FP8 E4M3`, and switches global prefill attention past 16K keys to 64-key `sm_120a` `QMMA.SF.16832` FP8 Tensor Cores:
```bash
./lunatic-local serve ./models/Inkling-2-Mini --port 8080 --ctx 32768
```

### Strict BF16 Mode (`32K` context — ~361 tok/s `tg128`, `23.1 GiB` VRAM)
```bash
./lunatic-local serve ./models/Inkling-2-Mini --bf16 --kv-bf16 --port 8080 --ctx 32768
```

### 512K Long-Context Mode (`524,288` tokens — 6,280 tok/s prefill, 126 tok/s decode, `28.81 GiB` VRAM)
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

> **Note:** `temperature: 0.0` runs the 8-token CUDA-graphed DSpark speculative pipeline (~459–502 tok/s at 32K, ~126 tok/s at 507K). `temperature > 0` falls back to standard sampled decoding (~159 tok/s).

---

## 5. Optional: Run Built-In RTX 5090 Benchmarks

The release archive also includes `perf_inkling` for offline throughput, perplexity, and Needle-in-a-Haystack verification:

```bash
# 8-token DSpark decode throughput (128 tokens)
./perf_inkling --model ./models/Inkling-2-Mini --iters 128

# 4096-token prefill throughput (~18,580 tok/s on RTX 5090)
./perf_inkling --model ./models/Inkling-2-Mini --pp 4096

# 128K prefill (~12,826 tok/s) & 512K Needle-in-a-Haystack retrieval (82.8s prefill, 28.8 GiB VRAM)
./perf_inkling --model ./models/Inkling-2-Mini --ctx 135168 --pp 131072
./perf_inkling --model ./models/Inkling-2-Mini --ctx 524288 --niah 520000
```
