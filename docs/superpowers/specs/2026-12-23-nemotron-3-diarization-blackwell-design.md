# Nemotron-3-Diarization on NVIDIA Blackwell CUDA — Design (2026-12-23)

## Intent

Bring `nvidia/Nemotron-3-Diarization` speaker diarisation to NVIDIA Blackwell desktop GPUs (`sm_120a`: RTX PRO 6000, RTX 5090, RTX 5060 Ti) on Linux CUDA with full feature parity with the existing Apple Silicon Metal engine.

## Goals

1. Native zero-`cuBLAS` CUDA engine (`Nemotron3DiarCuda`) in `crates/cuda` loading the official Hugging Face `model.safetensors` + `config.json` directly (FP16 matrix weights; FP32 norms, biases, `silence_embeds`, and `classifier.out_proj`, matching Metal precision).
2. Full feature parity across `lunatic_asr::Diarizer`, `lunatic-local diarize`, `lunatic-local transcribe --diarizer`, `lunatic-local serve --diarizer`, and `perf_diar` on CUDA builds, including `--device <N>` / `LUNATIC_CUDA_DEVICE` GPU selection.
3. Update `catalog` and `probe` so `nvidia-blackwell` (RTX PRO 6000 / RTX 5090 / RTX 5060 Ti) lists `nemotron-3-diarization` (`f16`, `transcribes: false`), along with CLI help, docs, and tests.
4. Preserve reference parity thresholds (teacher-forced per-step `|dp| <= 0.02` vs. FP32 reference; `>= 98%` free-running frame agreement on long audio; unchanged plain ASR responses).

## Non-goals

- Vulkan or CPU diarisation engines.
- Listing Ampere (`sm_86`) or DGX Spark (`sm_121a`) in `catalog`/`probe` before those targets are explicitly validated (though the CUDA kernels are standard `sm_80+` HMMA and compile for all configured `CUDA_ARCHS`).
- Quantized (e.g. `q8_0`) weights (previously shown to split a single speaker across slots).
- Streaming diarisation or speaker naming.
- Fabricated benchmark numbers: real per-GPU timings for RTX PRO 6000, RTX 5090, and RTX 5060 Ti go into `docs/BENCHMARKS.md` and a Blackwell recipe only after being measured on those GPUs.

## Anti-goals

- Duplicating existing CUDA kernels when `asr_ops.cu` and `nemotron_h.cu` already provide exact-match implementations.
- Breaking Whisper or Nemotron-3.5-Transcribe CUDA behavior when extending `asr_whisp_enc_attn_d64` with optional key masking.
- Leaving `diar` device placement out of sync when `transcribe`/`serve` passes `--device <N>`.

## Constraints

- The local build host has CUDA 13.1 (`nvcc`) for compiling `sm_120a` (and `sm_86`) cubins, but only a local `T400` (`sm_75`), so live execution, reference parity, and speed measurements require running on Blackwell hardware (`RTX PRO 6000`, `RTX 5090`, `RTX 5060 Ti`) with `NEMOTRON_DIAR_DIR` / `NEMOTRON_DIAR_REF`.
- Must preserve zero-`cuBLAS` design, clean macOS Metal builds, Linux Vulkan-only builds, and Linux CUDA / Vulkan+CUDA builds.
- `perf_diar` RSS reporting must handle both macOS (`ru_maxrss` in bytes) and Linux (`ru_maxrss` in KiB).

## Approaches Considered

1. **Reuse existing `asr_ops.cu` + `nemotron_h.cu` kernels plus two minimal diariser ops (chosen).**
   - Reuse `asr_gemm_hmma_f16_bn{32,64}` (`launch_asr_gemm`), `asr_whisp_enc_layernorm_f16` (with fused `h += res_f16 + bias`), `nt_pee_qkv_norm_rope` (no QK norm, full 64-dim NeoX RoPE), `asr_whisp_enc_attn_d64` (extended with optional `a3` key-count mask, `0` = all `T` keys), `nt_pee_bias_gelu_erf_f16`, and `nt_pee_diar_upsample_relu`.
   - Add only two small kernels in `asr_ops.cu`: `diar_gather_ln_f32` (gather from F16 resident embeddings or F32 `silence_embeds` -> two-pass F32 LayerNorm -> F32 residual `h`) and `diar_head_out_f32` (ReLU + `dense_b` + FP32 `out_proj` -> `logits10` F32 + mean-sigmoid `probs80` F32).
   - Capture each `(l, n_valid)` step in a cached CUDA `GraphExec` (invalidated if the resident embeddings buffer grows) and overlap per-chunk CPU log-mel extraction with the previous GPU step, mirroring Metal.
   - Trade-off: smallest diff, zero duplicated GEMM/FA2/RoPE/upsampler code; split-K GEMMs or custom RoPE tables can be added later only if Blackwell profiling justifies them.

2. **Write a standalone `nemotron3_diar.cu` kernel file replicating every encoder and head kernel.**
   - Trade-off: clean isolation, but duplicates ~700 lines of tested Tensor-Core HMMA GEMM, FlashAttention-2, LayerNorm, RoPE, GELU, and sub-pixel upsampler kernels and increases cubin build time/binary size for no benefit.

3. **Run through Vulkan compute shaders on NVIDIA GPUs.**
   - Trade-off: violates repo convention (NVIDIA GPUs use native CUDA, not Vulkan) and requires writing a full GLSL shader suite from scratch.

## Decisions

- **Engine & precision:** Approach 1 (`crates/cuda/src/nemotron3_diar.rs`), FP16 matrix weights (including `embedder.projection`, `qkv`, `o_proj`, `fc1`, `fc2`, `proj`, `upsampler.conv`, `classifier.dense`), F16 resident embeddings (`1 KiB / 80 ms frame`), FP32 residual stream, LayerNorms, biases, `silence_embeds`, and `classifier.out_proj`.
- **Device selection:** `Diarizer::load(dir, device)` supports `Option<usize>` on CUDA (explicit ordinal, else `LUNATIC_CUDA_DEVICE`, else first supported CUDA GPU); `diarize`, `perf_diar`, `transcribe --diarizer`, and `serve --diarizer` forward `--device`.
- **Catalog & probe:** List `nemotron-3-diarization` (`f16`, `transcribes: false`) on `apple-silicon` and `nvidia-blackwell` only.
- **Verification:** Add cubin-embedding + op-level CUDA tests (including masked `asr_whisp_enc_attn_d64`, `diar_gather_ln_f32`, `diar_head_out_f32`), live teacher-forced & free-running parity tests (`NEMOTRON_DIAR_DIR` / `NEMOTRON_DIAR_REF`), CLI/server live tests enabled for CUDA as well as Metal, and `perf_diar` CUDA + `--device` support.

## Left to the Builder

- Exact buffer layout, graph cache eviction policy (`MAX_GRAPHS = 8`, keeping `max_step_frames`), and `profile_step` implementation using CUDA events.
- Exact refusal wording for non-Metal/non-CUDA builds (`"diarisation needs Apple Silicon Metal or NVIDIA CUDA"`).
- Blackwell recipe skeleton vs. post-measurement doc update once hardware timings are collected.
