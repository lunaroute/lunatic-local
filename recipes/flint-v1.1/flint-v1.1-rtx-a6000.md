# RecursiveSI Flint v1.1 (`flint`, NVFP4) on NVIDIA RTX A6000 (`1× 48 GB` & `2× 96 GB` PCIe `TP=2`)

Native zero-`cuBLAS` / zero-`NCCL` CUDA inference for **RecursiveSI Flint v1.1** (`ggml-org/Flint-v1.1-GGUF:Flint-v1.1-NVFP4.gguf`, 39.8B / 2.5B active NVFP4 MoE, 49 layers, 35 SWA-513 RoPE + 14 Global NoPE + learned `attn_sinks`, `Q8_0` KV cache) on **1× or 2× NVIDIA RTX A6000** (`sm_86`, 84 SMs, 48 GB GDDR6 per card, un-nerfed `154.8 TFLOPS` BF16→FP32 Tensor Cores).

## Download Model & Build

```bash
cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_flint
HF_HUB_ENABLE_HF_TRANSFER=1 hf download ggml-org/Flint-v1.1-GGUF \
  --include "Flint-v1.1-NVFP4.gguf" --local-dir models/Flint-v1.1-NVFP4
```

On 48 GiB RTX A6000, `lunatic-local` automatically places `token_embd` in GPU VRAM, scales the default prefill chunk to `2048` (+41% `pp4096` vs `chunk=512`), allocates `4` GPU `PrefixSlot`s, and auto-selects 1-hop `PeerDmaFp8` (`cuMemcpyPeerAsync`) on PCIe P2P `TP=2`.

## Serving Commands

```bash
# 1× RTX A6000 (TP=1, auto chunk=2048, 22.40 GiB @ 8K, 24.14 GiB @ 128K!)
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf \
  --tp 1 --devices 0 --ctx 131072 --port 8080

# 2× RTX A6000 PCIe (TP=2, auto PeerBarPush + PeerDmaFp8, 11.70 GiB/card @ 8K, 12.54 GiB/card @ 128K)
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf \
  --tp 2 --ctx 131072 --port 8080
```

## Measured Benchmarks (`1×` & `2×` Full-300 W RTX A6000 PCIe Gen3 x16 vs `llama.cpp` `3a4d304`)

| GPUs | Engine / Mode | `pp512` (t/s) | `pp4096` (t/s) | `tg` Short | `tg128 @ 512` | `125K` NIAH (`119K` tok) | VRAM / Card |
|---:|---|---:|---:|---:|---:|---|---:|
| **1× A6000** (`TP=1`) | **`lunatic-local` CUDA (`chunk=2048`, VRAM emb)** | **`4,680.5`** *(+18.2%)* | **`6,878.9`** *(**+73.4%**!)* | **`200.4 t/s`** *(**+49.0%**)* | **`181.6 t/s`** | **PASS** (`1,711.1 t/s` pf, `39.9 t/s` dec, `24.14 GiB`) | **22.40 GiB** *(24.14 @ 128K)* |
| **1× A6000** | `llama.cpp` `3a4d304` CUDA (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`) | 3,960.7 | 3,967.9 | 134.49 t/s | — | — | ~21.1 GiB |
| **2× A6000** (`TP=2` PCIe) | **`lunatic-local` CUDA (`PeerBarPush` + `PeerDmaFp8`)** | **`5,788.7`** *(**+45.6%**!)* | **`8,310.8`** *(**+58.7%**!)* | **`217.4 t/s`** *(**+62.8%**)* | **`194.5 t/s`** | **PASS** (`2,765.6 t/s` pf, `41.9 t/s` dec, `12.54 GiB/card`) | **11.70 GiB** *(12.54 @ 128K)* |
| **2× A6000** (PCIe) | `llama.cpp` `3a4d304` CUDA (`-sm layer`) | 3,976.9 | 5,237.0 | 133.52 t/s | — | — | ~11.0 GiB |
