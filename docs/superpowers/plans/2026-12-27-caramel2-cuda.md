# Caramel-2 Native CUDA Backend Implementation Plan

> **For agentic workers:** Execute task-by-task using native TDD, zero `ptxas` stack spills across `sm_86`/`sm_120a`/`sm_121a`, and live RTX 4090 hardware verification.

**Goal:** Build and optimize a native zero-`cuBLAS` NVIDIA CUDA engine (`cuda::CaramelCuda`) and 48 kHz CUDA vocoder (`CaramelVocoderCuda`) for Caramel-2 (`naklecha/caramel-2`), wire it into `lunatic-tts`, `catalog.rs`, and `probe.rs`, verify MLX/CPU/ASR parity, and benchmark on RTX 4090.

**Architecture:** BF16 weights with load-time fused `qkv` and `gate_up`, BF16 Tensor-Core HMMA (`mma.m16n8k16`) + deterministic Split-K + warp `uint4` GEMV for `M <= 4`, fused SMEM local RoPE+attention (`L <= 11`), fused LM decode RoPE+KV+attention, pure-FP32 tiled GEMM vocoder with repacked multi-phase `ConvTranspose1d`, per-patch CUDA Graphs (`graph_flow_all` + `graph_ar`), and true incremental streaming TTFA.

**Tech Stack:** Rust (`crates/cuda`, `crates/lunatic-tts`, `crates/cli`), CUDA C++17 (`crates/cuda/cu/caramel_ops.cu`), `TtsOpArgs` (112-byte ABI).

## Review Focus
- **BF16 HMMA & Split-K math:** `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` operand/output mapping, non-aligned `M, N, K` bounds, `flags` (bias / residual add / bf16 vs f32 input), and deterministic Split-K reduction across `M = 5..256`.
- **Fused attention & KV layouts:** Local bidirectional GQA-8 (`L = 5` encoder, `L = 11` estimator) and LM causal GQA-8 (voice prefix `0..ref_len`, text `ref_len..prefix_len`, AR `prefix_len+i`, `base_lm` with RoPE vs `residual_lm` without RoPE, multi-take stride isolation for `B = 1..=4`).
- **48 kHz Vocoder bit-exact streaming:** Repacked `up_w [stride, C_out, 2*C_in]`, causal history ring updates (`L < pad` and `L >= pad`), and `> 110 dB` SNR vs MLX `take0_wav.npy`.
- **CUDA Graph capture & incremental streaming:** Device-side `d_aux` (`pos`, `patch`) updates via pinned host staging, graph cache invalidation on `(B, steps, zero, cap, cache_len)`, stream-sync on error paths, and early cancellation during `stream()`.
- **Catalog, probe, & non-CUDA builds:** `catalog.rs`, `probe.rs`, and `lunatic-tts` compile and pass unit tests under both `--features cpu` and `--features cuda`.

---

### Task 1: CUDA Kernels (`caramel_ops.cu`) & Synthetic Kernel Parity Tests

**Files:**
- Create: `crates/cuda/cu/caramel_ops.cu`
- Modify: `crates/cuda/src/runtime.rs` (add `c2_bf16_gemm_` to `needs_100k_smem`)
- Create: `crates/cuda/tests/caramel2_cuda.rs` (non-ignored synthetic kernel parity tests)

**Steps:**
1. Implement all Caramel-2 CUDA kernels in `crates/cuda/cu/caramel_ops.cu` using `TtsOpArgs`:
   - `c2_bf16_gemv_m1_4`, `c2_bf16_gemm_32x64`, `c2_bf16_gemm_64x64`, `c2_splitk_reduce`
   - `c2_rmsnorm`, `c2_swiglu`, `c2_f32_to_bf16`
   - `c2_local_rope_attn`, `c2_lm_prefill_kv_write`, `c2_lm_prefill_attn`, `c2_lm_rope_kv_attn_decode`
   - `c2_embed_gather`, `c2_silu_inplace`, `c2_fsq_inplace`, `c2_flow_seq_build`, `c2_flow_update`, `c2_enc_build`, `c2_concat_rows`, `c2_copy_patch_in`, `c2_copy_patch_out`
   - `c2_voc_snake`, `c2_voc_dw_conv`, `c2_voc_gemm_32x64`, `c2_voc_out_conv`
2. Verify `0` `ptxas` stack frame / spill stores / spill loads on `sm_86`, `sm_120a`, and `sm_121a`.
3. Write non-ignored kernel unit tests in `crates/cuda/tests/caramel2_cuda.rs` verifying BF16 GEMV/HMMA/Split-K, fused local/LM attention, flow/FSQ ops, and vocoder ops against CPU FP32 references, and run them on RTX 4090.
4. Commit.

### Task 2: 48 kHz CUDA Vocoder (`CaramelVocoderCuda`) & MLX Fixture Parity

**Files:**
- Create: `crates/cuda/src/caramel.rs` (initial module with `CaramelVocoderCuda`)
- Modify: `crates/cuda/src/lib.rs` (declare `pub mod caramel;` and re-export)
- Modify: `crates/cuda/tests/caramel2_cuda.rs` (add `cuda_vocoder_matches_mlx_reference_and_streams_bit_identically`)

**Steps:**
1. Implement `CaramelVocoderCuda::load`, `reset_state`, and `decode(latents, carry_state)` with repacked `up_w`, GPU-resident causal histories, and `copy_dtod_async` history shifts.
2. Add MLX golden fixture test (`take0_patches.npy` → `take0_wav.npy`, `voc_stream1.npy`/`voc_stream2.npy`) asserting `> 110 dB` SNR vs MLX and bit-exact streaming (`chunk = 8` frames) vs buffered output.
3. Run on RTX 4090 and measure vocoder runtime (target `< 8 ms` for `2.72 s` = `> 340× RT`).
4. Commit.

### Task 3: Full `CaramelCuda` Engine (Prefill, Batched Flow + AR, CUDA Graphs, Incremental Streaming)

**Files:**
- Modify: `crates/cuda/src/caramel.rs` (add `CaramelCuda`: weight loader with `qkv`/`gate_up` fusion, prefill, `run_takes`, CUDA Graph capture `graph_flow_all` + `graph_ar`, `generate`, `generate_unmastered`, true incremental `stream`, `debug_*` parity hooks)
- Modify: `crates/cuda/tests/caramel2_cuda.rs` (add real-checkpoint prefill, CPU take parity, batched `best_of=1..4`, incremental streaming TTFA + early cancel, and determinism tests)

**Steps:**
1. Implement `CaramelCuda::load` (fused BF16 `qkv`/`gate_up`, pre-transposed voice prefixes, RoPE tables, pinned host staging, vocoder).
2. Implement `prefill`, `enqueue_flow_all`, `enqueue_ar`, CUDA Graph capture (`LUNATIC_CARAMEL_NO_GRAPH=1` toggle), `run_takes`, `generate`, `generate_unmastered`, and incremental `stream`.
3. Run ALL real-checkpoint tests (`CARAMEL_DIR=/root/bench/models/caramel-2`) on RTX 4090 and verify strict parity against MLX fixtures and `CaramelCpu`.
4. Commit.

### Task 4: Wire `lunatic-tts`, `catalog.rs`, `probe.rs` & End-to-End CLI/HTTP/ASR Verification

**Files:**
- Modify: `crates/lunatic-tts/src/lib.rs` (add `CaramelBackend::Cuda(Box<cuda::CaramelCuda>)`, wire `device` in `load_caramel`)
- Modify: `crates/cli/src/catalog.rs` (add NVIDIA CUDA hardware targets to `caramel-2`, update catalog unit tests)
- Modify: `crates/cli/src/probe.rs` (update RTX 4090 TTS count test to expect Caramel-2 alongside Qwen3-TTS)

**Steps:**
1. Wire `CaramelCuda` into `lunatic-tts` and update `catalog.rs` + `probe.rs` tests.
2. Verify both `--features cpu` and multi-arch `--features cuda` (`sm_120a,sm_86,sm_121a`) builds and tests (`catalog`, `probe`, `lunatic-tts`).
3. Run `lunatic-local probe --type tts`, `lunatic-local speak` (`best_of=1 steps=7`, `best_of=1 steps=16`, `best_of=4 steps=16`), `lunatic-local serve` (`/v1/audio/speech` WAV + streamed PCM TTFA), and ASR round-trip intelligibility on RTX 4090.
4. Commit.

### Task 5: RTX 4090 Benchmarks, Profiling & Documentation

**Files:**
- Create: `recipes/caramel-2/caramel-2-cuda.md`
- Modify: `docs/BENCHMARKS.md` (§7b RTX 4090 + Caramel-2 CUDA table)
- Modify: `AGENTS.md` (document Caramel-2 CUDA support & RTX 4090 numbers)
- Modify: `docs/superpowers/specs/2026-12-27-caramel2-cuda-design.md` (append verified RTX 4090 outcomes)

**Steps:**
1. Collect clean multi-run RTX 4090 benchmarks (`best_of=1 steps=7`, `best_of=1 steps=16`, `best_of=4 steps=16`, vocoder alone, streaming TTFA, HTTP `/v1/audio/speech`, ASR round-trip transcript, VRAM usage).
2. Update recipe, `docs/BENCHMARKS.md`, `AGENTS.md`, and spec.
3. Commit, run fresh whole-branch review, fix any issues, push PR, wait for CI green, and squash-merge.
