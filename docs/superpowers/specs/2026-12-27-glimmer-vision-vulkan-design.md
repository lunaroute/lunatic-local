# Muse Glimmer 1.5 vision on AMD RDNA 3/3.5 Vulkan — design (2026-12-27)

## Intent

Run the Muse Glimmer 1.5 30B `mmproj` vision tower (50-layer ViT, `E = 1536`, `16H × 96D`, `32×32`
sparse window + full attention, 3-layer erf-GELU adapter) on the Vulkan engine so image inputs work
on Radeon 890M-class Strix machines, where the CUDA engine is not available, and make it as fast as
the iGPU allows.

## Diagnosis (measured)

`VisionEncoder` (`crates/model/src/vision.rs`) already carried the MuseGlimmer config, resize
(`glimmer_smart_resize`) and normalization paths but `open` bailed with "supported on CUDA", and
`GlimmerGpu` had no multimodal prefill. The CUDA engine (`crates/cuda/src/vision.rs`) is the
reference: window-tile permutation with `[seg_start, seg_end)` per row, NeoX half-split 2D RoPE on
1-indexed `(w, h)` coordinates, zero-masked border position interpolation, fused Q/K/V with the
GGUF's interleaved Q/K rows un-permuted at load, channel-major `2×2` pixel shuffle, three adapter
GEMMs and a weightless RMS norm.

The existing Wave32 WMMA attention kernel (`cohere_asr_ops.comp` `encoderAttention`) attended to
every key; the Vulkan F16 GEMM kernel dispatched every ViT GEMM M-tile-major so each weight block
was streamed once per N tile. A real-shape 4-layer bench (`E=1536`, FFN 8960) on a Radeon 890M at
1024 patches put ~90% of the ViT time in GEMM, with `up`/`qkv` at ~2 TFLOPS (`13.3`/`7.2 ms`) and
`dn` at ~7 TFLOPS.

## Approaches

1. **Reuse the CUDA structure on the generic Vulkan ViT pipeline.** Pack patches in window-tile
   order on the CPU (so each window is a contiguous K/V range), reuse `VIT_OP_BIAS_ROPE_QKV` /
   `VIT_OP_BIAS_LS_RES_LN_F16` / `VIT_OP_BIAS_GELU_F16` as-is, and add only what is missing:
   a windowed mode for the WMMA attention (`pc.a4`, `uint2` bounds in `b4`), a pixel-shuffle op
   that gathers through the inverse window permutation, and a weightless RMS norm op.
2. **Port the CUDA kernels one-to-one** (`vit_fa2_dh96`, `vit_glimmer_*`). Rejected: the Vulkan
   ViT pipeline is a single `run_items` submission of pre-bound pipelines; staying inside it keeps
   the Intel XMX / Metal paths and the Qwen3-VL / Inkling projectors untouched.
3. **Stay on F16 weights.** Rejected after measurement: Q8_0 weights are what the shipped
   `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf` contains, halve weight traffic (the limiter at small
   patch counts) and residency, and the F16 WMMA kernel already accepts them (`Q4_MM_Q8`).
4. **W8A8 int8 WMMA everywhere.** Rejected as the default after measurement: the int8 kernel
   (`gemm_kq_wmma`) rescales to float every 32-wide block, which caps it at ~1.3× on the K=1536
   GEMMs and makes it slower below ~1k patches.

## Decision

Approach 1, with the measured precision and tiling choices layered on:

- **Windowed attention** (`cohere_asr_ops.comp`): `encoderAttention` reads per-row
  `[seg_start, seg_end)` bounds from `b4` when `pc.a4 != 0`; each wave visits only the union of
  its 16 queries' windows and masks keys outside the query's own window. The scalar
  `VIT_OP_ATTN_BIDIR_F16` takes the same bounds through `pc.a3` as the reference path.
- **New ops** (`vit_ops.comp`): `VIT_OP_PIXSHUFFLE_F16` (channel-major `2×2` shuffle through the
  inverse window permutation), `VIT_OP_RMSNORM_F32` and `VIT_OP_QUANT_Q8`
  (per-32-block int8 activations in the trunk's `GL_OP_*_Q` layout).
- **Precision** (`LUNATIC_VISION_Q8`): default keeps Q8_0 weights (per-32-block F16 scale, int8
  codes) in the F16-activation WMMA kernel and switches `qkv`/`o`/`up` to the int8 WMMA kernel
  (`gemm_kq_wmma` `FORMAT 0`, a new Q8_0 weight format) for images of at least
  `LUNATIC_VISION_INT8_MIN_TOKENS` patches (default `2048`) when the hidden width is a multiple of
  256. `16` keeps F16 activations, `0` is the exact F16 path. The wide-K `dn` GEMM stays F16.
- **F16 GEMM dispatch**: `128×64` tiles with the N-tile-major grid (`SWAP_GRID`, spec constant 8 of
  `qwen4_mm.comp`, exposed as `pipe_q4_mm_acc_grid`), so one weight block stays in L2 across its N
  tiles. Each layer's `ln1` is fused into the previous FFN residual add (`post_ffn_ln`).
- **Text engine** (`glimmer_gpu.rs`): `prefill_embs_with_hook` / `generate_stream_embs` accept
  pre-computed embedding rows; image rows enter the prefix history as an FNV-1a digest of their
  embeddings so a different image never matches the cache. DFlash-2 is skipped for image prompts
  (it embeds by token id); BurstEdit still drafts.
- **Serve**: on Linux `muse-glimmer` auto-discovers / accepts `--mmproj` (eager load, `proj_dim`
  checked against the trunk); macOS Glimmer and Intel XMX Glimmer stay text-only.

## Measurements (Radeon 890M, 4-layer real-shape bench, GPU ms)

| image (patches) | before | grid swap | + Q8_0 weights | + ln1 fusion | + W8A8 (≥2048) |
|---|---|---|---|---|---|
| 224×224 (256) | 38 | 30 | 26 | **25** | 25 |
| 448×448 (1024) | 131 | 62 | 64 | **64** | 64 |
| 784×560 (2240) | 273 | 156 | 147 | 147 | **122** |
| 1120×840 (4800) | 589 | 357 | 345 | 345 | **280** |

Isolated int8-vs-F16 kernel A/B at the same Q8_0 weights: 0.9× (256 patches), 1.08× (1024),
1.27× (2240), 1.33× (4800). The 50-layer tower extrapolates to ~0.8 s at 448×448 and ~3.5 s at
1120×840. Residency is ~1.6 GiB as Q8_0 (3 GiB as F16).

Parity against the FP32 oracle on a synthetic `muse-glimmer-1.5` mmproj (`cos`, `max_abs`):
F16 `1.000000` / `0.002`, Q8_0 weights `0.99997` / `0.023`, W8A8 `0.99985` / `0.06`. The windowed
WMMA attention matches the CPU oracle at `1.1e-3`; the pixel shuffle is exact; the Q8_0 int8 GEMM
matches a reference built from the GPU's own quantized activations at `1e-5` relative.

## Non-goals

Real-checkpoint accuracy and throughput (no Glimmer mmproj was available on the development
machine; the synthetic checkpoint uses the real dimensions). The CUDA and Metal vision paths. A
K-quant weight encoder. Changing the int8 kernel's per-block rescale.

## Verification

`kernels::vision_wmma::glimmer_windowed_attention_matches_cpu`,
`kernels::vit_ops::vit_ops_glimmer_pixel_shuffle`, `kernels::gemm_kq_q8`,
`model::glimmer_vision_vk::{glimmer_vision_vk_matches_fp32_oracle, glimmer_vision_vk_w8a8_matches_fp32_oracle}`
(GPU tests; skip without a Vulkan GPU), the CLI `probe`/`catalog` vision flags, and the
ignored `glimmer_vision_vk_bench_real_dims` benchmark behind `LUNATIC_PROFILE_VISION=1`.
