# Native Zero-`cuBLAS` CUDA Vision (`mmproj`) on NVIDIA RTX 3090 (`sm_86`)

Native portable dual-arch (`sm_86` RTX 3090 + `sm_120a` Blackwell) zero-`cuBLAS` CUDA multimodal Vision Transformer (`mmproj-F16.gguf` / `BF16` / `F32`) support across **all vision-capable architectures** in `lunatic-local`:

- **`Qwen3Vl`** (`qwen3vl_merger`): **Qwen4-35B-A3B**, **Qwen3.8-Flash-Next**, **Qwen3.5/3.6/3.8** dense & MoE — 27-layer ViT (`E=1152`, `16H × 72D`, Vision 2D M-RoPE, 2×2 spatial merge, 2-layer GELU projector) + exact 3D interleaved M-RoPE (`sections = [11, 11, 10, 0]`) + post-image `mrope_delta` offset-adjusted graphed decode + Qwen4 `ple_image_token_id` PLE gather. (`qwen2.5vl_merger` projectors use a different tensor layout and are rejected explicitly at load time.)
- **`Inkling2v`** (`inkling2v`): **Inkling-2-Mini** (both GGUF + `.qsc` **and** native HF safetensors directories) — 23-layer ViT (`E=1024`, `16H × 64D`, CLS token + `pre_ln` + LayerScale + 2D Normal RoPE + 2×2 spatial merge + 2-layer exact-`erff` GELU projector) + `token_embd_norm` bypass for projected image embeddings.

Supports `TP=1`, PCIe `TP=2`, and hybrid `PP × TP` (`Qwen4`/`Qwen3.8-Flash-Next`), with lazy VRAM residency (`0 MiB` extra VRAM on text-only workloads; validates GGUF header & `proj_dim` in `<1 ms` on startup and materializes `VisionEncoderCuda` on the first image request, or eagerly with `LUNATIC_VISION_EAGER=1`).

---

## Kernel Architecture (`crates/cuda/cu/vit_ops.cu` + `crates/cuda/src/vision.rs`)

All 10 native ViT kernels compile with **`STACK:0 LOCAL:0`** and pass `compute-sanitizer --tool racecheck` with **`0` hazards**:

- **`vit_gemm_hmma_128x128_{f16,f32}` (`83.1 TFLOPS` FP32-acc, `99.9%` of RTX 3090 boost peak):** 3-stage XOR-swizzled (`phys_c = c ^ (row & 3)`) `cp.async.cg` ring buffer (`48 KiB` SMEM -> `2 CTAs/SM` under 100 KiB SMEM carveout), strictly **1 `__syncthreads()` per `BK=32` tile**, zero SMEM bank conflicts, double-buffered `ldmatrix.x4` prefetching, L2-resident 2D CTA swizzling (`GROUP_M = 8`), and fused bias + GELU (`tanh`/`erff`) epilogue.
- **`vit_fa_hmma_{d64,d72}` (`84.1 TFLOPS` FP32-acc):** Bidirectional double-buffered `cp.async.cg` register-only-softmax Tensor-Core FlashAttention-2 (`BQ=64, BK=32, 128` threads; `Dh=64` for `Inkling2v` and padded `Dh=72 -> 80` for `Qwen3Vl` with 16B-aligned DMA).
- **GPU-Native Image Packing & Bilinear Position Interpolation (`vit_rgb8_pack_patches` + `vit_interp_pos_embd`, `0.04 ms` total):** Uploads raw `RGB8` `u8` pixels via pinned `PinnedStage` (`8×` less PCIe H2D traffic vs F32+F16) and runs normalization, `Qwen3Vl`/`Inkling2v` patch ordering, 2D RoPE coord generation, and bilinear `pos_embd` interpolation directly on GPU (`-12` to `-18 ms` per `768×768` image vs CPU).
- **Zero-Conversion F16 Padded Weight Loader + Pinned D2H + Per-Resolution CUDA Graph Cache:** Raw byte row-copy for padded `F16` weights (`n_ff = 4304 -> 4320`) cuts `Qwen3Vl` cold load `6.1×` (`3,157 ms -> 453–520 ms`), pinned `h_mm_out` cuts `11.8 MB` D2H `4.2×`, and per-resolution `GraphExec` eliminates launch overhead.
- **Zero-Overhead 3D Interleaved M-RoPE (`qwen4_ops.cu`):** `q4_read_mrope_offset` + `q4_apply_partial_imrope` (`sections = [11, 11, 10, 0]`) gated on `frame[3] & 0x80000000u` (preserving 100% compatibility with 16-byte `d_frame` text-only callers and full graphed decode after multimodal prefill).

---

## Verified RTX 3090 Benchmarks (`1×` RTX 3090 `sm_86`, Driver `620.70.10`, CUDA `13.5`)

Measured live on `1× NVIDIA GeForce RTX 3090` (`--devices 2 --ctx 4096`) across a `640×360` PNG (`red circle`, `green triangle`, `blue square`, `"LUNATIC 3090"` banner) and a `768×768` PNG:

| Model (`1×` RTX 3090) | ViT Arch / Proj | Cold Load / VRAM | Encode `640×360` (`total` / GPU) | Encode `768×768` (`total` / GPU) | Live `/v1/chat/completions` (Warm) | Live `/v1/decisions` (`2` Qs + Image) | Live `/v1/systemone` (`choice` + `box`) |
|---|---|---:|---:|---:|---|---|---|
| **Qwen4-35B-A3B (`UD-IQ4_XS`)** | `Qwen3Vl` 27L (`2048`) | **453 ms** (`944 MiB`) | **24.38 ms** (`13.94 ms`, `220t`) | **39.96 ms** (`33.77 ms`, `576t`) | **308 ms** (**90 ms** TTFT, `176 tok/s`, exact OCR + order) | **188 ms** (`circle=1.000`, `blue=0.998`) | **416 ms** (`blue=0.9999`, `box=[0.065, 0.222, 0.315, 0.667]`, GT `[0.063, 0.222, 0.313, 0.667]`) |
| **Qwen3.5-27B (`IQ4_XS`)** | `Qwen3Vl` 27L (`5120`) | **469 ms** (`978 MiB`) | **25.45 ms** (`14.21 ms`, `220t`) | **42.79 ms** (`34.42 ms`, `576t`) | **793 ms** (**228 ms** TTFT, exact OCR + order) | **458 ms** (`circle=0.967`, `blue=0.951`) | **1,118 ms** (`blue=0.995`, `box=[0.08, 0.22, 0.38, 0.68]`) |
| **Inkling-2-Mini (GGUF `UD-IQ4_XS`)** | `Inkling2v` 23L (`2304`) | **269 ms** (`692 MiB`) | **10.40 ms** (`9.81 ms`, `144t`) | **26.86 ms** (`20.95 ms`, `400t`) | **322 ms** (**137 ms** TTFT, exact OCR + order) | **317 ms** (`circle=1.000`, `blue=1.000`) | **715 ms** (`blue=1.000`, `box=[0.055, 0.222, 0.331, 0.665]`) |
| **Inkling-2-Mini (HF FP8/BF16)** | `Inkling2v` 23L (`2304`) | **264 ms** (`692 MiB`) | **10.46 ms** (`9.82 ms`, `144t`) | **26.86 ms** (`20.95 ms`, `400t`) | **395 ms** (**141 ms** TTFT, exact OCR + order) | **325 ms** (`circle=1.000`, `blue=1.000`) | **727 ms** (`blue=1.000`, `box=[0.055, 0.208, 0.331, 0.652]`) |

---

## Usage

Place the sibling `mmproj-F16.gguf` (or `<model>-mmproj-F16.gguf`) next to your model checkpoint and launch `lunatic-local serve` normally (or pass `--mmproj <path>` / `--no-mmproj`):

```bash
# Download mmproj-F16.gguf next to your model
hf download unsloth/Qwen4-35B-A3B-GGUF mmproj-F16.gguf --local-dir models/Qwen4-35B-A3B-UD-IQ4_XS
hf download unsloth/Qwen3.5-27B-GGUF mmproj-F16.gguf --local-dir models/Qwen3.5-27B-IQ4_XS
hf download unsloth/Inkling-2-Mini-GGUF mmproj-F16.gguf --local-dir models/Inkling-2-Mini

# Serve (auto-discovers sibling mmproj lazily; /health reports "vision": true)
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx 32768 --port 8080

# Optional toggles:
#   --mmproj /path/to/mmproj-F16.gguf   Explicit projector override
#   --no-mmproj                         Disable vision even when sibling exists
#   LUNATIC_VISION_EAGER=1              Materialize ViT weights at startup instead of on first image
#   LUNATIC_PROFILE_VISION=1            Print per-image decode+resize / H2D / GPU / total timings
```
