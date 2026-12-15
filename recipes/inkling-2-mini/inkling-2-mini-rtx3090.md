# Running Inkling 2 Mini on 1× or 2× NVIDIA RTX 3090 (`lunatic-local`)

Step-by-step recipe to run Thinking Machines' **Inkling 2 Mini** (26.1B total / 1.8B active looped MoE — **both** native HuggingFace safetensors `+ mtp.safetensors` **and** `.gguf`/`.qsc` `+ dspark-*.gguf`) on **1× NVIDIA GeForce RTX 3090 (`TP=1`, 24 GB GDDR6X)** or **2× NVIDIA GeForce RTX 3090 over standard PCIe (`TP=2`, 48 GB GDDR6X, zero NVLink, zero NCCL, zero cuBLAS)**:

- **1× RTX 3090 (`--tp 1 --ctx 32768`)**:
  - **Native HF + `mtp.safetensors`:** **229.4 tok/s** `tg128` lossless (`91.2 tok/s` plain `m=1`, **2,513.7 tok/s** `pp512`, **3,525.9 tok/s** `pp4096`, `18.26–19.15 GiB` VRAM — **2.04× faster** decode & **`1.58×` faster** `pp4096` than `llama.cpp` CUDA `sm_86`).
  - **GGUF `UD-IQ4_XS` + `dspark-Q8_0.gguf`:** **218.9 tok/s** `tg128` lossless (`92.5 tok/s` plain `m=1`, **2,558.1 tok/s** `pp512`, **3,570.1 tok/s** `pp4096`, `16.74–17.64 GiB` VRAM, `5/5` bit-exact greedy parity — **1.94× faster** decode & **`1.60×` faster** `pp4096` than `llama.cpp` on the identical GGUF files).
  - **128K Long-Context (`--ctx 135168`):** **PASS** exact `131,072`-token NIAH (`2,054.1 tok/s` avg prefill, **121.6 tok/s** `tg128` at `128K`, `21.09 GiB` VRAM).
  - **16-Concurrent Server (`--slots 16 --ctx 4096`):** **522.6 tok/s** aggregate HTTP completion throughput (`20.75 GiB` VRAM).
- **2× RTX 3090 PCIe-Only (`--tp 2 --ctx 32768`, zero NVLink / zero NCCL)**:
  - **Native HF + `mtp.safetensors`:** **291.4 tok/s** `tg128` lossless (**219.0 tok/s** `tg512`, **2,950.7 tok/s** `pp512`, **4,113.6 tok/s** `pp4096`, `109.9 tok/s` plain `m=1`, **`10.05–10.93 GiB / card` VRAM** — **10.4× faster** decode & **7.9× faster** `pp4096` than `llama.cpp` `2× RTX 3090` `-sm layer`, where `-sm row` fails to load).
  - **GGUF `UD-IQ4_XS` + `dspark-Q8_0.gguf`:** **291.1 tok/s** `tg128` lossless (`160.2 tok/s` `tg512`, **2,997.3 tok/s** `pp512`, **4,118.5 tok/s** `pp4096`, `110.1 tok/s` plain `m=1`, **`9.29–10.19 GiB / card` VRAM**, `5/5` bit-exact greedy parity).
  - **512K Long-Context (`--tp 2 --ctx 524288`):** **PASS** exact `520,000`-token NIAH (`1,314.9 tok/s` avg prefill, **57.2 tok/s** `tg128` at `507K` context, **`15.52 GiB / card` VRAM** — impossible on a single 24 GB card).
  - **64-Concurrent Server (`--tp 2 --slots 64 --ctx 4096`):** **667.1 tok/s** @ `temp=1.0, top_p=0.95` (**633.2 tok/s** greedy, **`15.14 GiB / card` / `15,505 MiB` VRAM**).

---

## Prerequisites

- **GPU:** 1× or 2× NVIDIA GeForce RTX 3090 (24 GB GDDR6X each, compute capability `8.6` / `sm_86`; PCIe Gen4/Gen3 — **no NVLink bridge or P2P BAR support required**)
- **OS:** Linux `x86_64` (`glibc >= 2.35`, e.g. Ubuntu 22.04 or 24.04)
- **NVIDIA Driver:** Host NVIDIA driver exposing `libcuda.so.1` (loaded dynamically via `dlopen` — **no `libcublas.so`, `libnccl.so`, or CUDA toolkit required** at runtime)

---

## 1. Download `Inkling-2-Mini` (Choose HF Safetensors or GGUF)

### Option A: Native `thinkingmachines/Inkling-2-Mini` Checkpoint (~20 GB, Fastest)

```bash
pip install -U "huggingface_hub[cli,hf_transfer]"
HF_HUB_ENABLE_HF_TRANSFER=1 hf download thinkingmachines/Inkling-2-Mini \
  config.json hf_quant_config.json tokenizer.json \
  model-00001-of-00001.safetensors mtp.safetensors \
  --local-dir ./models/Inkling-2-Mini
```

### Option B: Unsloth `UD-IQ4_XS` GGUF + DSpark Drafter (~15.5 GB)

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 hf download unsloth/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-IQ4_XS.gguf dspark-Inkling-2-Mini-Q8_0.gguf \
  --local-dir ./models
```
*(On first launch with a `.gguf` file, `lunatic-local` automatically builds the aligned `.qsc` sidecar cache next to the `.gguf`.)*

---

## 2. Start the Local HTTP Server (`TP=1` or `TP=2` PCIe)

`lunatic-local serve` exposes OpenAI `/v1/chat/completions`, `/v1/decisions`, TypeSafe Jev `/v1/systemone`, and Anthropic `/v1/messages` on `127.0.0.1:<port>`.

> **Multi-GPU PCIe Topology Selection (`--tp 2`):** When `--devices` is omitted, `lunatic-local --tp 2` automatically inspects PCIe bus IDs to select a co-quadrant GPU pair sharing the same CPU root complex (`PHB` / `NODE`) and auto-benchmarks direct P2P BAR writes (`PeerBarPush`) vs zero-copy portable pinned DRAM (`HostMappedPush`), working out of the box even on AMD EPYC / consumer boards where PCIe P2P BAR access is disabled. Pass `--devices 0,1` (or `2,3`, etc.) to pin explicit GPU ordinals.

### Single RTX 3090 (`--tp 1`, `32K` Context — `229.4` tok/s HF / `218.9` tok/s GGUF, `3,526–3,570` tok/s `pp4096`)

```bash
# Native HF safetensors + mtp.safetensors (19.15 GiB VRAM)
./lunatic-local serve ./models/Inkling-2-Mini --tp 1 --devices 0 --port 8080 --ctx 32768

# Single-user near-lossless overdrive
./lunatic-local serve ./models/Inkling-2-Mini --tp 1 --devices 0 --port 8080 --ctx 32768 --spec-margin 0.7

# GGUF + DSpark drafter (17.64 GiB VRAM)
./lunatic-local serve ./models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --tp 1 --devices 0 --port 8080 --ctx 32768

# 128K long-context on 1x RTX 3090 (21.09 GiB VRAM, 121.6 tok/s decode @ 128K)
./lunatic-local serve ./models/Inkling-2-Mini --tp 1 --devices 0 --port 8080 --ctx 135168
```

### Dual RTX 3090 PCIe Tensor Parallelism (`--tp 2`, `32K`–`512K` Context & 64-Slot Batching)

```bash
# Native HF safetensors + mtp.safetensors across 2x RTX 3090 (291.4 tok/s tg128, 4,114 tok/s pp4096, only 10.93 GiB / card!)
./lunatic-local serve ./models/Inkling-2-Mini --tp 2 --port 8080 --ctx 32768

# GGUF + DSpark across 2x RTX 3090 (291.1 tok/s tg128, 4,119 tok/s pp4096, only 10.19 GiB / card!)
./lunatic-local serve ./models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --tp 2 --port 8080 --ctx 32768

# 512K long-context across 2x RTX 3090 (15.52 GiB / card VRAM, 57.2 tok/s decode @ 507K!)
./lunatic-local serve ./models/Inkling-2-Mini --tp 2 --port 8080 --ctx 524288

# 64-concurrent continuous batching across 2x RTX 3090 (667.1 tok/s @ temp=1.0, 15.14 GiB / card!)
./lunatic-local serve ./models/Inkling-2-Mini --tp 2 --slots 64 --ctx 4096 --host 0.0.0.0 --port 8080
```

---

## 3. Inspect Per-Card VRAM Budget & Run Offline Benchmarks

```bash
# Inspect per-card sharded VRAM budget for TP=1 vs TP=2 (15.80 GiB vs 8.12 GiB / card @ 32K)
./lunatic-local info ./models/Inkling-2-Mini-UD-IQ4_XS.gguf --ctx 32768 --tp 1
./lunatic-local info ./models/Inkling-2-Mini-UD-IQ4_XS.gguf --ctx 32768 --tp 2

# 5-prompt bit-exact plain-vs-DSpark greedy parity check (5/5 exact)
./perf_inkling --model ./models/Inkling-2-Mini --tp 1 --verify-parity
./perf_inkling --model ./models/Inkling-2-Mini-UD-IQ4_XS.gguf --draft ./models/dspark-Inkling-2-Mini-Q8_0.gguf --tp 2 --verify-parity

# 128K NIAH on 1x RTX 3090 (21.09 GiB) & 520K NIAH on 2x RTX 3090 (15.52 GiB / card)
./perf_inkling --model ./models/Inkling-2-Mini --tp 1 --ctx 135168 --niah 131072
./perf_inkling --model ./models/Inkling-2-Mini --tp 2 --ctx 524288 --niah 520000
```
