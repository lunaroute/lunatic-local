# Nemotron 3.5 Transcribe 30B-A4B on Apple Silicon Metal — Design (2026-12-26)

## Intent

Run `nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B` (63-layer Parallel Expert Encoder + 52-layer `nemotron_h_moe` hybrid LLM with inline MTP) natively on Apple Silicon Metal (`32+ GiB` unified memory Macs), bringing macOS to parity with the AMD RDNA 3/3.5 Vulkan backend across `lunatic-local transcribe`, `serve` (`/v1/audio/transcriptions` and `/v1/audio/translations`), `proxy`, `catalog`/`probe`, and `perf_nemotron_transcribe`.

## Goals & Non-Goals

- **Goals:**
  - Load NVIDIA's official `Encoder-F16.gguf` + `IQ4_NL.gguf` pair on Apple Silicon Metal via the shared `NemotronTranscribeGpu` engine.
  - Exact PEE numerical parity against the plain-Rust CPU references across all 6 PEE ops, plus synthetic Metal end-to-end verification of `PeeGpu` and `NemotronHGpu` audio-embedding splice + MTP decode on 16 GB M4 hardware.
  - Accurate `catalog` and `probe` reporting on `apple-silicon` (runnable on Macs whose working set fits the ~20.9 GiB resident footprint; marked too-large on 16–24 GB Macs).
- **Non-Goals:**
  - NVMe MoE expert streaming in `NemotronHGpu` (fitting the 30B model on 16–24 GB Macs).
  - External `DFlash-2` speculative decoding (CUDA-only; Metal uses the LLM's inline `blk.52.nextn.*` MTP block, matching Vulkan).
  - Quantized PEE encoder weights (`--quant f16` only, matching Vulkan) or `--diarizer` attachment.
  - Unmeasured real-checkpoint throughput claims (no 32+ GB Mac or checkpoint on this dev host).

## Approaches

1. **Extend the shared `NemotronTranscribeGpu` + `kernels::nemotron_pee` with two native Metal shaders (chosen).**
   - Reuses the existing Metal `NemotronHGpu` (including `prefill_embeddings`, inline MTP, and `greedy_decode_from_prefill`), `Nemotron35MelFrontend`, `qwen4_mm.metal` (`Q4_MM_F16` + `OUT_MODE=1` IEEE RNE F16 output + automatic M5 NAX), `whisper_ops.metal` (LayerNorm, im2col, `Dh=64` FlashAttention), and `nemotron3_diar_ops.metal` (diarizer QKV+RoPE, bias+GELU/ReLU).
   - Only adds `nemotron_pee_ops.metal` and `pee_attn_d128.metal`, lifts the macOS gates, and fixes three Metal-specific ABI differences (`64×64` non-swapped GEMM layout, `diar_attn_rows(gpu) = 64` for the diarizer branch, and `16384`-byte `.qsc` alignment for UMA zero-copy import).
   - Trade-off: tiny, maintainable diff that stays in lockstep with AMD Vulkan; keeps Metal and Vulkan sharing one engine.
2. **Write a separate Metal-only transcribe engine.**
   - Rejected: duplicates ~900 lines of PEE graph assembly, sliding-window chunking, and SALM prompt splicing for zero benefit, and drifts from Vulkan.
3. **Add NVMe MoE streaming to `NemotronHGpu` so 30B runs on 16 GB Macs.**
   - Deferred: major separate project out of scope for bringing resident Metal support to parity with Vulkan.

## Design Summary

- **Metal shaders (`crates/vk/metal_shaders/`):**
  - `nemotron_pee_ops.metal`: 3 ops matching `nemotron_pee_ops.comp` ABI (`LMTL_SLOTS: 0..6`, `LMTL_PUSH: 30`, `SPEC_0 = OP`):
    - `OP 0` (`PEE_OP_QKV_NORM_ROPE`, `WG=128`, grid `(T, H, 1)`): QKV split `[T, 3D] -> Q/K/V [H, T, Dh]`, optional per-head Q/K LayerNorm over `Dh=128`, and NeoX partial half-split RoPE.
    - `OP 1` (`PEE_OP_FUSE_INPLACE_F16`, `WG=256`, grid `(T, 1, 1)`): 8-frame sigmoid speaker pooling, threshold, 8-speaker LayerNorm, `D`-dim ASR LayerNorm, and `diar_kernel` injection in place.
    - `OP 2` (`PEE_OP_F16_BIAS_TO_F32`, `WG=256`, grid `(ceil(D/256), T, 1)`): `out[t, i] = float(in[t, i]) + bias[i]`.
  - `pee_attn_d128.metal`: bidirectional `simdgroup_matrix` FlashAttention-2 (`Dh=128`, `BQ=32`, `BK=32`, `WG=128`, 4 simdgroups × 8 Q-rows = 32 queries/WG, `20 KiB` SLM), matching `PcWhisper` push constants (`a0=L, a1=H, a2=d (0->128), a3=keys (0->L), f0=scale`) and `PEE_ATTN_ROWS = 32`, supporting arbitrary `L >= 1` including short sequences (`L < 16`) without padding leaks.
- **Kernel & build wiring:**
  - `crates/kernels/build.rs`: bundle `"nemotron_pee_ops"` and `"pee_attn_d128"` in the macOS native Metal ASR shader loop.
  - `crates/kernels/src/nemotron_pee.rs`: enable `NEMOTRON_PEE_OPS_SPV`, `PEE_ATTN_D128_SPV`, `pipe_pee_op` (`&[(0, op)]` on macOS), `pipe_pee_mm` (`pipe_q4_mm_acc` with `Q4_MM_F16`, `x_f16=true`, `out_mode=1` on macOS), and `pipe_pee_attn` (`WG=128` on macOS).
- **Engine (`crates/model/src/nemotron_transcribe_gpu.rs`):**
  - Use a `pee_mm_layout()` helper: `DiarMmL { bm: 64, bn: 64, wg: 128, sg_m: 2, swap: false }` on macOS (since `qwen4_mm.metal` does not use `swap`), retaining `64×128, swap: true` on Linux RDNA.
  - Dispatch the diarizer attention branch with `diar_attn_rows(gpu)` (`64` on Metal, `32` on Vulkan) instead of `PEE_ATTN_ROWS`.
  - Accept macOS Metal in `NemotronTranscribeGpu::load`, and use `16384`-byte `.qsc` sidecar alignment on macOS (`4096` on Linux).
- **CLI, ASR loader, catalog & probe:**
  - `crates/lunatic-asr/src/lib.rs`: enable `NemotronTranscribe30B` on macOS Metal in `load_vulkan_engine`.
  - `crates/cli/src/bin/perf_nemotron_transcribe.rs`: compile the GPU runner on macOS Metal as well as Linux Vulkan.
  - `crates/cli/src/catalog.rs` & `crates/cli/src/probe.rs`: add `"apple-silicon"` to `TRANSCRIBE_30B_HW`, update feature notes and unit tests (checking runnable on 64 GB Mac and too-large on 16 GB Mac).
- **Verification:**
  - Enable all 6 GPU op tests in `crates/model/tests/nemotron_pee_ops.rs` on macOS Metal (including `L < 16` and non-multiple-of-32 attention edge cases and `a2 != 0` / `a3 != 0`).
  - Add a Metal GPU test verifying `PeeGpu` forward output (both 32L/31L-style branch + head + fusion + sliding-window chunking on a tiny synthetic encoder) against a plain-Rust CPU reference, plus `nemotron_transcribe_live` enabled on macOS for 32+ GB Macs with real checkpoints.
  - Verify `cargo check --workspace --tests --locked --features metal` (which also validates Vulkan GLSL) and run the Metal GPU tests on this Apple M4.
