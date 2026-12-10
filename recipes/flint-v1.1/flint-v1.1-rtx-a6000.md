# RecursiveSI Flint v1.1 (`flint`, NVFP4) on NVIDIA RTX A6000 (`1× 48 GB` & `2× 96 GB` PCIe / NVLink `TP=2`)

Native zero-`cuBLAS` / zero-`NCCL` CUDA inference for **RecursiveSI Flint v1.1** (`ggml-org/Flint-v1.1-GGUF:Flint-v1.1-NVFP4.gguf`, 39.8B / 2.5B active NVFP4 MoE, 49 layers, 35 SWA-513 RoPE + 14 Global NoPE + learned `attn_sinks`, `Q8_0` KV cache) on **1× or 2× NVIDIA RTX A6000** (`sm_86`, 84 SMs, 48 GB GDDR6 per card, un-nerfed `154.8 TFLOPS` BF16→FP32 Tensor Cores).

## Download Model & Build

```bash
cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_flint
HF_HUB_ENABLE_HF_TRANSFER=1 hf download ggml-org/Flint-v1.1-GGUF \
  --include "Flint-v1.1-NVFP4.gguf" --local-dir models/Flint-v1.1-NVFP4
```

On 48 GiB RTX A6000, `lunatic-local` automatically places `token_embd` in GPU VRAM, scales the default prefill chunk to `2048` (+41% `pp4096` vs `chunk=512`), allocates `4` GPU `PrefixSlot`s, runs single-buffered `cp.async.cg` in `qsc_moe_w13_nvfp4_hmma` (4 CTAs/SM), and auto-selects NVLink 3.0 `DirectPush` (`112.5 GB/s`) or 1-hop `PeerDmaFp8` (`cuMemcpyPeerAsync`) on PCIe P2P `TP=2`.

## Serving Commands

```bash
# 1× RTX A6000 (TP=1, auto chunk=2048, 22.39 GiB @ 8K, 24.14 GiB @ 128K!)
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf \
  --tp 1 --devices 0 --ctx 131072 --port 8080

# 2× RTX A6000 (TP=2, auto NVLink 3.0 or PCIe PeerDmaFp8, 11.69 GiB/card @ 8K, 12.54 GiB/card @ 128K)
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf \
  --tp 2 --ctx 131072 --port 8080
```

## Measured Benchmarks (`1×`, `2×` PCIe, & `2×` NVLink 3.0 Full-300 W RTX A6000 vs `llama.cpp` `3a4d304`)

| GPUs | Engine / Mode | `pp512` (t/s) | `pp4096` (t/s) | `tg` Short / `@512` | `125K` NIAH (`119K` tok) | VRAM / Card |
|---:|---|---:|---:|---:|---|---:|
| **1× A6000** (`TP=1`) | **`lunatic-local` CUDA (`chunk=2048`, `cp.async` MoE)** | **`4,817.6`** *(+21.6%)* | **`7,277.9`** *(**+83.4%**!)* | **`200.4` / `194.7 t/s`** *(**+45–49%**)* | **PASS** (`1,711.1 t/s` pf, `39.9 t/s` dec, `24.14 GiB`) | **22.39 GiB** *(24.14 @ 128K)* |
| **1× A6000** | `llama.cpp` `3a4d304` CUDA (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`) | 3,960.7 | 3,967.9 | 134.49 t/s | — | ~21.1 GiB |
| **2× A6000** (`TP=2` PCIe) | **`lunatic-local` CUDA (PCIe `TP=2`)** | **`6,185.9`** *(**+55.5%**!)* | **`8,323.3`** *(**+58.9%**!)* | **`217.4` / `210.4 t/s`** *(**+58–63%**)* | **PASS** (`2,765.6 t/s` pf, `41.9 t/s` dec, `12.54 GiB/card`) | **11.66 GiB** *(12.54 @ 128K)* |
| **2× A6000** (`TP=2` **NVLink**) | **`lunatic-local` CUDA (auto NVLink `PeerBarPush`)** | **`7,211.9`** *(**+81.3%**!)* | **`11,170.2`** *(**2.13×**!)* | **`214.1 t/s`** `@512` *(**+60.4%**)* | **PASS** (`12.54 GiB/card`) | **11.69 GiB** *(12.54 @ 128K)* |
| **2× A6000** | `llama.cpp` `3a4d304` CUDA (`-sm layer`) | 3,976.9 | 5,237.0 | 133.52 t/s | — | ~11.0 GiB |
