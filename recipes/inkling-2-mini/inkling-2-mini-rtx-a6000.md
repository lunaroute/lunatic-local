# Inkling 2 Mini (`inkling2_loop`) on NVIDIA RTX A6000 (`1× 48 GB` & `2× 96 GB` PCIe / NVLink `TP=2`)

Native zero-`cuBLAS` / zero-`NCCL` CUDA inference for Thinking Machines' **Inkling 2 Mini** (both native HF safetensors `+ mtp.safetensors` and Unsloth `UD-IQ4_XS` GGUF `+ dspark-Q8_0.gguf`) on **1× or 2× NVIDIA RTX A6000** (`sm_86`, 84 SMs, 48 GB GDDR6 per card, un-nerfed `154.8 TFLOPS` BF16→FP32 Tensor Cores).

On Ampere `sm_86`, two workstation-tuned HMMA kernels saturate A6000's un-nerfed `154.1 TFLOPS` Tensor Cores with zero register spills (`0` stack/spill, `sm_120a` untouched):
- **`ink2_w8a16_hmma_bf16_128x128`** (`m >= 64`, `126 regs`, `2 CTAs/SM`): reads raw BF16 activations directly against FP8/MXFP8 dense weights (`+50%` `pp512`).
- **Bit-exact `NVFP4 → BF16` `HMMA.16816.F32.BF16` `stage64` MoE** (`32 KiB` smem, `3 CTAs/SM`): exploits the fact that `e2m1 × e4m3` has `<= 6` significant bits (100% bit-exact in BF16!) to cooperatively unpack `s_x_bf` once per `sub` and run pure `ldmatrix + HMMA`, adding another **`+19.5%` on `pp4096`** and **`+11.6%` on `pp512`**.

48 GB VRAM unlocks **512K context (`25.54 GiB`) and 64-slot continuous batching (`594.4 tok/s`) on a single card**, and **`762.6 tok/s` 64-slot batching on 2× A6000**.

## Serving Commands

```bash
# 1× RTX A6000: 32K serving (221.2 tok/s DSpark, 3,499 tok/s pp4096)
./target/release/lunatic-local serve ./models/Inkling-2-Mini --tp 1 --ctx 32768 --port 8080

# 1× RTX A6000: full 512K context (fits in 25.54 GiB!) or 64-slot batching (594.4 tok/s!)
./target/release/lunatic-local serve ./models/Inkling-2-Mini --tp 1 --ctx 524288 --port 8080
./target/release/lunatic-local serve ./models/Inkling-2-Mini --tp 1 --slots 64 --ctx 4096 --port 8080

# 2× RTX A6000: 281.3 tok/s NVLink / 274.1 tok/s PCIe DSpark (11.58 GiB/card) or 64-slot batching (762.6 tok/s!)
./target/release/lunatic-local serve ./models/Inkling-2-Mini --tp 2 --ctx 32768 --port 8080
./target/release/lunatic-local serve ./models/Inkling-2-Mini --tp 2 --slots 64 --ctx 4096 --port 8080
```

## Measured Benchmarks (`1×`, `2×` PCIe, & `2×` NVLink 3.0 Full-300 W RTX A6000 vs `llama.cpp` `3a4d304`)

| GPUs | Engine / Mode | `pp512` (t/s) | `pp4096` (t/s) | `tg128` Plain | `tg128` DSpark | Long-Ctx / 64-Slot Batching | VRAM / Card |
|---:|---|---:|---:|---:|---:|---|---:|
| **1× A6000** (`TP=1`) | **`lunatic-local` CUDA (HF / GGUF)** | **`2,498.1` / `2,507.7`** *(+13.7%)* | **`3,498.6` / `3,495.0`** *(**+73.4%**!)* | **`86.3 t/s`** *(+6.6%)* | **`221.2 t/s`** *(**2.73×**!)* | **512K ctx** (`25.54 GiB`, 128K NIAH PASS); **64-slot HTTP: `594.4 tok/s`** | **18.76–19.55 GiB** *(HF)* / **17.23 GiB** *(GGUF)* |
| **1× A6000** | `llama.cpp` `3a4d304` CUDA (`-ngl 99 -fa 1`) | 2,206.5 | 2,017.2 | 80.93 t/s | — | — | ~15.5 GiB |
| **2× A6000** (`TP=2` PCIe) | **`lunatic-local` CUDA (PCIe `TP=2`, HF)** | **`3,010.3`** *(**3.88×**!)* | **`4,000.6`** *(**5.26×**!)* | **`101.3 t/s`** *(**3.39×**)* | **`274.1 t/s`** *(**9.17×**!)* | **64-slot HTTP: `762.6 tok/s`** greedy *(+20.4% over 2× 3090!)* | **10.71–11.51 GiB** |
| **2× A6000** (`TP=2` **NVLink**) | **`lunatic-local` CUDA (auto NVLink, HF / GGUF)** | **`3,196.2` / `3,228.6`** *(**4.17×**!)* | **`4,408.1` / `4,413.9`** *(**5.81×**!)* | **`103.2` / `103.1 t/s`** *(**3.45×**)* | **`281.3 t/s`** *(**9.41×**!)* | **64-slot HTTP ready** (`10.03–11.58 GiB/card`) | **10.78–11.58 GiB** *(HF)* / **10.03 GiB** *(GGUF)* |
| **2× A6000** | `llama.cpp` `3a4d304` CUDA (`-sm layer`) | 775.0 | 760.3 | 29.89 t/s | — | — | ~8.0 GiB |
