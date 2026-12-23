# Nemotron-3-Diarization on AMD RDNA 3.5 (Strix) — Design (2026-12-23)

## Intent

Bring `nvidia/Nemotron-3-Diarization` speaker diarisation to AMD Strix Point / Strix Halo (RDNA 3/3.5 Wave32 WMMA, RADV Vulkan) with parity with the existing Metal, Intel Arc and CUDA engines. Match the existing whole-recording feature: standalone segments, Cohere/Nemotron word labels and HTTP, discovery and `perf_diar`.

## Approaches

Reuse the existing Vulkan Rust graph, speaker cache, formats and public interfaces; add only the RDNA Wave32 shader equivalents of the two Intel-specific kernels. This avoids duplicating model logic or introducing a Python runtime. Check shader results against CPU oracles and run checkpoint parity on reference clips.

## Decisions

- **Device gate:** accept `vendor_id` `0x1002` (AMD) alongside `0x8086` (Intel) when `Gpu::supports_asr()` reports a 16×16×16 F16 cooperative-matrix tile and subgroup-size control. Devices without WMMA ASR are refused by the existing engine gate and keep the diariser hidden in `probe` (catalog rows add `amd-rdna-apu` and `amd-rdna-dgpu`).
- **Attention:** new `crates/vk/shaders/diar_attn_wmma.comp`, a Wave32 16×16×16 WMMA FlashAttention with two 32-lane waves per workgroup, 32 queries per workgroup, `a3` key-count masking (0 = all keys) and the Whisper/diariser push-constant ABI. Intel keeps `asr_attn_xmx.comp`; Metal keeps `WHISP_OP_ENC_ATTN_D64`.
- **GEMM:** `kernels::nemotron3_diar::pipe_diar_mm` dispatches `qwen4_mm` by cooperative-matrix shape: `qwen4_mm_diar_wmma.spv` (+ `-DRDNA3_WMMA=1 -DDIAR_GELU=1`) for fused FC1, `QWEN4_MM_WMMA_SPV` otherwise on RDNA; the XMX shaders stay for Intel. `DIAR_GELU` in the RDNA WMMA epilogue keeps the separate op's F16 rounding (`unpackHalf2x16(packHalf2x16(...))` for the projection, `float16_t` store for the bias+GELU result) because RADV lowers `packHalf2x16` to `v_cvt_pkrtz_f16_f32` (toward zero) while `float16_t` conversion rounds to nearest.
- **Shapes:** `diar_mm_layout_for(gpu, role, tokens)` picks per-role tiles: Metal keeps 64×64; Intel Xe XMX keeps 128×128; RDNA Wave32 uses `128×128` for qkv, `64×128` for fc1/fc2/o (grid swapped where weights dominate L2), single split-K slice for residual projections, and a `64×64` family for steps under 512 rows so short clips still fill the 16-CU GPU. `split_k(gpu)` picks 1/1 on RDNA, 2/2 on XMX, 2/4 on Metal.
- **Traffic reductions (RDNA only):** `qwen4_mm` gains `SWAP_GRID`, a `DIAR_RESIDUAL` F32 epilogue (residual + bias folded into `o_proj`/`fc2` so LayerNorm reads only `h`) and out-of-range N-tile skipping in the WMMA loop; `diar_attn_wmma` hoists query tiles out of the key loop. A dedicated BK=64 F16 GEMM shader was evaluated and rejected (lower occupancy, slower than `qwen4_mm`'s WMMA path).
- **Shared ops:** `nemotron3_diar_ops.comp`, Whisper's `ENC_LAYERNORM_F16`/`IM2COL_F16` and `qwen4_mm` WMMA are already Wave32-compatible; no changes needed beyond the fused epilogue.
- **Discovery and surfaces:** `catalog` and `probe` advertise `nemotron-3-diarization` (`f16`, `transcribes: false`) on `amd-rdna-apu`/`amd-rdna-dgpu`; CLI/server refusal messages name AMD RDNA alongside Intel Arc; `--device` on Vulkan accepts only device 0.
- **Non-goals:** CPU diarisation, live/streaming diarisation, quantized weights, and tuning Intel/Metal/CUDA paths.

## Verification

- GPU op tests (`nemotron3_diar_ops`) cover gather/LayerNorm, RoPE split, GELU, fused FC1 bias+GELU bit-identity, bias/ReLU, head, split-K LayerNorm and key-masked attention against CPU oracles.
- Live model tests (`nemotron3_diar_gpu`) compare teacher-forced per-step probabilities and free-running clips against FP32 Transformers references (`<= 0.02`; `>= 98%` frame agreement on long clips).
- CLI/HTTP/ASR live tests (`diar_cli`, `diar_server`, `diar_live`) check standalone diarisation, speaker-labelled transcripts and unchanged plain requests.
- `perf_diar --parity` and `--profile` record warm median timing, RTFx, memory and per-op breakdown for `docs/BENCHMARKS.md` and the RDNA recipe.
