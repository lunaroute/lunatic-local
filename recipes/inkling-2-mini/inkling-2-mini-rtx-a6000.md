# Inkling 2 Mini (`inkling2_loop`) on NVIDIA RTX A6000 (`1× 48 GB` & `2× 96 GB` PCIe `TP=2`)

Native zero-`cuBLAS` / zero-`NCCL` CUDA inference for Thinking Machines' **Inkling 2 Mini** (both native HF safetensors `+ mtp.safetensors` and Unsloth `UD-IQ4_XS` GGUF `+ dspark-Q8_0.gguf`) on **1× or 2× NVIDIA RTX A6000** (`sm_86`, 84 SMs, 48 GB GDDR6 per card, un-nerfed `154.8 TFLOPS` BF16→FP32 Tensor Cores).

On Ampere `sm_86`, the new `ink2_w8a16_hmma_bf16_128x128` kernel (`126 regs`, `STACK:0`, `2 CTAs/SM`) reads raw BF16 activations directly against FP8/MXFP8 dense weights for `m >= 64` (skipping `ink2_mxfp8_quant_x` and inner-loop E4M3 unpack), boosting `pp512` by **+50–55%** and `pp4096` by **+12–16%** at zero extra VRAM and zero decode penalty — while 48 GB VRAM unlocks **512K context (`25.54 GiB`) and 64-slot continuous batching (`594.4 tok/s`) on a single card**, and **`762.6 tok/s` 64-slot batching on 2× A6000**.

## Serving Commands

```bash
# 1× RTX A6000: 32K serving (214.3 tok/s HF / 206.4 tok/s GGUF DSpark)
./target/release/lunatic-local serve ./models/Inkling-2-Mini --tp 1 --ctx 32768 --port 8080

# 1× RTX A6000: full 512K context (fits in 25.54 GiB!) or 64-slot batching (594.4 tok/s!)
./target/release/lunatic-local serve ./models/Inkling-2-Mini --tp 1 --ctx 524288 --port 8080
./target/release/lunatic-local serve ./models/Inkling-2-Mini --tp 1 --slots 64 --ctx 4096 --port 8080

# 2× RTX A6000 PCIe: 262.2 tok/s DSpark (11.58 GiB/card) or 64-slot batching (762.6 tok/s!)
./target/release/lunatic-local serve ./models/Inkling-2-Mini --tp 2 --ctx 32768 --port 8080
./target/release/lunatic-local serve ./models/Inkling-2-Mini --tp 2 --slots 64 --ctx 4096 --port 8080
```

## Measured Benchmarks (`1×` & `2×` Full-300 W RTX A6000 PCIe Gen3 x16 vs `llama.cpp` `3a4d304`)

| GPUs | Engine / Mode | `pp512` (t/s) | `pp4096` (t/s) | `tg128` Plain | `tg128` DSpark | Long-Ctx / 64-Slot Batching | VRAM / Card |
|---:|---|---:|---:|---:|---:|---|---:|
| **1× A6000** (`TP=1`) | **`lunatic-local` CUDA (HF / GGUF)** | **2,177.4** / **2,186.0** | **`2,884.9`** / **`2,869.7`** *(**+43.0%**!)* | 80.53 t/s | **`214.27`** / **`206.44 t/s`** *(**2.65×**!)* | **512K ctx** (`25.54 GiB`, 128K NIAH PASS); **64-slot HTTP: `594.4 tok/s`** | **18.76–19.55 GiB** *(HF)* / **18.04 GiB** *(GGUF)* |
| **1× A6000** | `llama.cpp` `3a4d304` CUDA (`-ngl 99 -fa 1`) | 2,206.5 | 2,017.2 | 80.93 t/s | — | — | ~15.5 GiB |
| **2× A6000** (`TP=2` PCIe) | **`lunatic-local` CUDA (`PeerBarPush` + `PeerDmaFp8`, HF / GGUF)** | **`2,723.6`** / **`2,682.2`** *(**3.51×**!)* | **`3,646.5`** / **`3,603.9`** *(**4.80×**!)* | **`94.43 t/s`** *(**3.16×**)* | **`262.23`** / **`260.11 t/s`** *(**8.77×**!)* | **64-slot HTTP: `762.6 tok/s`** greedy *(+20.4% over 2× 3090!)* | **10.78–11.58 GiB** *(HF)* / **10.03–10.84 GiB** *(GGUF)* |
| **2× A6000** (PCIe) | `llama.cpp` `3a4d304` CUDA (`-sm layer`) | 775.0 | 760.3 | 29.89 t/s | — | — | ~8.0 GiB |
