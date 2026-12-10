# Qwen3.5-27B / Qwen3.8-27B (`qwen35`) on NVIDIA RTX A6000 (`1× 48 GB` & `2× 96 GB` PCIe / NVLink `TP=2`)

Native zero-`cuBLAS` / zero-`NCCL` CUDA inference for **`qwen35`** (`unsloth/Qwen3.5-27B-GGUF:Qwen3.5-27B-IQ4_XS.gguf`, 26.9B dense/GDN hybrid: 48 Gated DeltaNet + 16 Gated Full-Attention) on **1× or 2× NVIDIA RTX A6000** (`sm_86`, 84 SMs, 48 GB GDDR6 per card).

2-stage double-buffered `IMMA.16832` with cached 8-byte `IQ4_XS` superblock headers (`45 KiB`, `2 CTAs/SM`, `126 regs`, `0` stack/spill), single-wave `31.2 KiB` `3 CTAs/SM` `q4_gdn_chunk16_tc` (`80 regs`, `STACK:0`), auto VRAM `token_embd`, auto `chunk=1024`, dual-stream PCIe Copy-Engine DMA overlap (`+4.1%` on `2×` PCIe `pp2048`), and auto NVLink 3.0 `DirectPush` fit **128K context on a single A6000 (`20.01 GiB`)** and **`12.45 GiB/card` on 2× A6000**.

## Download Model & Serve

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 hf download unsloth/Qwen3.5-27B-GGUF \
  --include "Qwen3.5-27B-IQ4_XS.gguf" --local-dir models/Qwen3.5-27B-IQ4_XS

# 1× RTX A6000 (TP=1, 18.36 GiB @ 8K, 20.01 GiB @ 128K with auto Q8_0 KV)
./target/release/lunatic-local serve models/Qwen3.5-27B-IQ4_XS/Qwen3.5-27B-IQ4_XS.gguf \
  --tp 1 --devices 0 --ctx 131072 --port 8080

# 2× RTX A6000 (TP=2, auto NVLink 3.0 or PCIe DMA + micro-batch overlap, 10.57 GiB/card @ 8K, 12.45 GiB/card @ 128K)
./target/release/lunatic-local serve models/Qwen3.5-27B-IQ4_XS/Qwen3.5-27B-IQ4_XS.gguf \
  --tp 2 --ctx 131072 --port 8080
```

## Measured Benchmarks (`1×`, `2×` PCIe, & `2×` NVLink 3.0 Full-300 W RTX A6000 vs `llama.cpp` `3a4d304`)

| GPUs | Engine / Mode | `pp512` (t/s) | `pp2048` (t/s) | `tg` Plain | `128K` NIAH (`91.5K` tok) | VRAM / Card |
|---:|---|---:|---:|---:|---|---:|
| **1× A6000** (`TP=1`) | **`lunatic-local` CUDA (`IQ4_XS` header-cached `IMMA32` + 3-CTA GDN)** | **1,636.4** | **1,639.9** | **`42.2 t/s`** *(WIN)* | **PASS** (`492.6 t/s` pf, `15.8 t/s` dec, `20.01 GiB`) | **18.36 GiB** *(20.01 @ 128K)* |
| **1× A6000** | `llama.cpp` `3a4d304` CUDA (`-ngl 99 -fa 1`) | 1,711.4 | 1,698.1 | 41.83 t/s | — | ~15.4 GiB |
| **2× A6000** (`TP=2` PCIe) | **`lunatic-local` CUDA (PCIe DMA + 2-half micro-batch overlap)** | **`2,351.3`** *(**+38.6%**!)* | **2,498.3** *(+4.1% overlap)* | **`69.2 t/s`** *(**+65.0%**!)* | **PASS** (`871.2 t/s` pf, `18.2 t/s` dec, `12.45 GiB/card`) | **10.54 GiB** *(12.45 @ 128K)* |
| **2× A6000** (`TP=2` **NVLink**) | **`lunatic-local` CUDA (auto NVLink `PeerBarPush`)** | **`2,702.1`** *(**+59.3%**!)* | **`2,827.8`** *(**+8.6%**!)* | **`70.0 t/s`** *(**+66.9%**!)* | **PASS** (`12.45 GiB/card`) | **10.58 GiB** *(12.45 @ 128K)* |
| **2× A6000** | `llama.cpp` `3a4d304` CUDA (`-sm layer`) | 1,695.6 | 2,604.7 | 41.94 t/s | — | ~7.9 GiB |
