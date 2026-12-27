# Caramel-2 (1.1B Flow-Matching TTS) Native CUDA Backend — Design

**Date:** 2026-12-27  
**Branch:** `feat/caramel2-cuda`  
**Status:** Implemented & Verified on RTX 4090 (`sm_89` running `sm_86` cubin)

---

## 1. Goal & Scope

Add a native zero-`cuBLAS` NVIDIA CUDA engine (`cuda::CaramelCuda`) and 48 kHz CUDA vocoder (`CaramelVocoderCuda`) for Cloudy's `naklecha/caramel-2` 1.1B flow-matching TTS model across `sm_86`/`sm_89`/`sm_120a`/`sm_121a`, verified and benchmarked on an NVIDIA RTX 4090 (`sm_89` running `sm_86` cubin):

- Wire `CaramelCuda` into `lunatic-tts` (`CaramelBackend::Cuda`), `lunatic-local speak` / `serve` (`/v1/audio/speech` WAV & true incremental streaming PCM), `catalog.rs`, and `probe.rs` (for `nvidia-ampere`, `nvidia-blackwell`, `nvidia-dgx-spark`, `nvidia-n1x` alongside `apple-silicon`).
- Reuse 100% of `model::caramel::{config, tokenize, tables, weights, score, master, cpu}` (zero duplicated tokenizer/schedule/scoring/mastering logic).
- Verify strict parity against the existing MLX golden fixtures (`crates/model/tests/fixtures/caramel2/`), the CPU FP32 oracle (`CaramelCpu`), streaming vs buffered vocoder bit-equality, batched `best_of = 1..=4`, determinism, `0` `ptxas` stack spills across `sm_86`/`sm_120a`/`sm_121a`, and live ASR round-trip intelligibility on RTX 4090.

## 2. Architecture & Performance Strategy

### 2.1 Load-Time Weight Packing (Zero Extra VRAM)
- `model.safetensors` (~2.16 GiB BF16): upload BF16 directly to VRAM; fuse per-layer `[q_proj; k_proj; v_proj]` → contiguous `qkv_w [2560, H]` and `[gate_proj; up_proj]` → contiguous `gate_up_w [2*I, H]` across all 42 transformer layers (`base_lm` 14L, `residual_lm` 4L, `feat_encoder` 12L, `estimator` 12L). Bias vectors are converted to FP32 on load.
- `voices.safetensors`: pre-transpose `[layers, 2, ref_len, 128]` → slot-major `[layers, ref_len, 256]` FP32 once at load and upload to VRAM for fast `copy_dtod_async` per-request KV initialization.
- `vocoder.safetensors` (~240 MiB F32): pack all F32 weights into one contiguous 16-byte-aligned device buffer, repacking `b*.up_w` from `[C_out, 2*stride, C_in]` → `[stride, C_out, 2*C_in]` (`[w(phase+stride), w(phase)]`) so `ConvTranspose1d` reduces to one coalesced GEMM over contiguous `(x_pad[l], x_pad[l+1])`.
- Total VRAM footprint: **~2.55 GiB** (fits RTX 3090/4090/5060 Ti 16 GB/5090/PRO 6000/DGX Spark).

### 2.2 CUDA Kernels (`crates/cuda/cu/caramel_ops.cu`)
All kernels use the existing 112-byte `TtsOpArgs` struct (`0` `ptxas` spills on `sm_86`/`sm_120a`/`sm_121a`):
1. **BF16 Linear (`c2_bf16_gemv_m1_4`, `c2_bf16_gemm_32x64`, `c2_bf16_gemm_64x64`, `c2_splitk_reduce`):**
   - `M <= 4`: warp-per-row vectorized `uint4` (`8 × bf16`) weight loads shared across all `M ∈ 1..4` rows in registers (`B = 4` takes almost the same time as `B = 1`).
   - `M > 4`: double-buffered BF16 Tensor-Core HMMA (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, `BK = 32`, `13.8 KiB` SMEM for `32×64` → high SM occupancy) reading BF16 inputs and BF16 weights with FP32 accumulation + optional bias + optional residual add.
   - **Deterministic Split-K (`split_k = 2` or `4`):** engages when `grid_x * grid_y < 64 && K >= 1024` (e.g., estimator `o_proj [1024, 2048]` and `down_proj [1024, 4096]` at `B = 1`, `M = 22`) so all 128 SMs on RTX 4090 stay saturated, reduced deterministically via `c2_splitk_reduce`.
2. **Fused Transformer & Flow Ops:**
   - `c2_rmsnorm`: FP32 RMSNorm with BF16 weights; optionally emits packed BF16 directly into `normed_bf16`.
   - `c2_swiglu`: reads fused `gate_up [M, 2*inter]` FP32, computes `silu(gate) * up`, writes BF16 (`M > 4`) or FP32 (`M <= 4`).
   - `c2_local_rope_attn`: **single fused kernel** for `feat_encoder` (`L = 5`) and `estimator` (`L = 11`) — reads fused `qkv [R, L, 2560]`, applies `local_rope[0..L]` in FP32, runs bidirectional GQA-8 attention in SMEM (`<= 5.6 KiB`, zero KV DRAM traffic), and outputs BF16 `attn_out`.
   - `c2_lm_rope_kv_attn_decode`: **single fused kernel** for `base_lm` / `residual_lm` AR decode (`M = B <= 4`) — reads device `pos = d_aux[AUX_POS]` (CUDA Graph safe), applies optional `lm_rope`, writes K/V to per-take FP32 KV cache, runs GQA-8 causal attention over `0..=pos` across 128 threads per `(take, head)`.
   - `c2_lm_prefill_kv_write` + `c2_lm_prefill_attn`: prefill KV write and causal GQA-8 attention (`L <= 256`).
   - Elementwise/layout ops: `c2_embed_gather`, `c2_silu_inplace`, `c2_fsq_inplace`, `c2_flow_seq_build`, `c2_flow_update`, `c2_enc_build`, `c2_concat_rows`, `c2_copy_patch_in`, `c2_copy_patch_out`, `c2_f32_to_bf16`.
3. **48 kHz Pure-FP32 CUDA Vocoder (`c2_voc_snake`, `c2_voc_dw_conv`, `c2_voc_gemm_32x64`, `c2_voc_out_conv`):**
   - Pure FP32 arithmetic (`> 115 dB` SNR vs MLX golden fixture) with tiled `32×64` FP32 GEMM shared by both pointwise `1×1` convs and repacked multi-phase `ConvTranspose1d` (`grid.z = stride`), plus GPU-resident causal history ring buffers updated via `copy_dtod_async` for bit-identical streaming vs buffered output.

### 2.3 CUDA Graphs & True Incremental Streaming
- Capture two CUDA Graphs per `(B, steps, zero, cap, cache_len)` (disableable via `LUNATIC_CARAMEL_NO_GRAPH=1`):
  1. `graph_flow_all`: `prep + noise copy[d_aux[AUX_PATCH]] + all (steps - zero) unrolled flow iterations`.
  2. `graph_ar`: `stop_head + feat_encoder + 14L base_lm + fsq + fusion + 4L residual_lm + patches[d_aux[AUX_PATCH]] = x`.
- Per-patch loop updates `[pos, patch]` via pinned `HostMappedBuffer`, launches `graph_flow_all` + `graph_ar`, reads `stop_logits` (`8 * B` bytes) via pinned buffer, and checks cancellation/deadline.
- **True incremental `stream()`:** runs `B = 1` per-patch loop and invokes `vocoder.decode(&chunk, true)` every `chunk_frames / 4` patches (default 2 patches = 320 ms) **during generation** rather than waiting for the entire utterance — giving sub-30 ms TTFA on RTX 4090 and immediate stop on client cancel!

## 3. Verification & Benchmarks
- Non-ignored synthetic CUDA tests in `crates/cuda/tests/caramel2_cuda.rs`: BF16 GEMV/HMMA (incl. Split-K & non-aligned shapes), fused local RoPE+attention, LM RoPE+KV+attention, flow update/FSQ, and all 4 vocoder kernels against CPU FP32.
- Ignored real-checkpoint tests (`CARAMEL_DIR=...`) run on RTX 4090: prefill parity (`< 1e-2` rel-RMS vs MLX), vocoder parity (`> 110 dB` SNR vs MLX + bit-exact stream vs buffered), CPU take parity (`< 2e-2` rel-RMS patches 0–1), batched `best_of = 1` vs `2`/`4` parity, incremental streaming TTFA & early cancel, determinism, and Cohere ASR round-trip intelligibility.
- Benchmark `best_of=1 steps=7`, `best_of=1 steps=16`, `best_of=4 steps=16`, vocoder-only, and streaming HTTP `/v1/audio/speech` on RTX 4090; update `recipes/caramel-2/caramel-2-cuda.md`, `docs/BENCHMARKS.md`, and `AGENTS.md`.

## 4. Measured RTX 4090 Outcomes

Measured on `1× NVIDIA GeForce RTX 4090` (`sm_89` running `sm_86` cubin, `2.28 GiB` VRAM, `0` `ptxas` stack frame / spill stores / spill loads across `sm_86`/`sm_120a`/`sm_121a`):
- **Pure GPU (`caramel2_cuda`):** `steps=7, B=1` (`4.00 s`) **`235.6 ms`** (`16.98× RT`); `steps=16, B=1` (`3.68 s` / `3.04 s`) **`422.4 / 348.8 ms`** (`8.71× RT`); `steps=16, B=4` (`3.20 s`, 4 parallel takes + parallel scoring) **`567.8 ms`** (`5.64× RT`); 48 kHz vocoder alone (`2.72 s`) **`6.59 ms`** (`413.0× RT`, `119.26 dB` SNR, `0.0` stream diff).
- **Live HTTP `/v1/audio/speech`:** incremental streamed 48 kHz PCM (`steps=7`): **TTFA `27.4 ms`**, total `277.2 ms` (`14.43× RT`); buffered WAV (`LUNATIC_CARAMEL_NO_FFMPEG=1`): **`264.8 ms`** (`15.10× RT`, `steps=7 B=1`), **`449.3 / 377.6 ms`** (`8.19× / 8.05× RT`, `steps=16 B=1`), **`575.5 ms`** (`5.56× RT`, `steps=16 B=4`).
- **Parity & ASR round-trip:** MLX prefill `7.41e-3` / `5.70e-3` rel-RMS; CPU AR `nlm_q = 1.27e-7`, patches 0–1 `1.24e-3` / `6.34e-3`; Whisper Large v3 Turbo transcribed all 5 synthesized WAVs verbatim.
