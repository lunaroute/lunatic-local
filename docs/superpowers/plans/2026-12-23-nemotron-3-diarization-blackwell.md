# Nemotron-3-Diarization on NVIDIA Blackwell CUDA — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add full Linux CUDA support for `nvidia/Nemotron-3-Diarization` on NVIDIA Blackwell desktop GPUs (`sm_120a`: RTX PRO 6000, RTX 5090, RTX 5060 Ti), matching Apple Silicon Metal across `lunatic-asr`, `diarize`, `transcribe --diarizer`, `serve --diarizer`, `perf_diar`, `catalog`, and `probe`.

**Architecture:** Reuse the existing zero-`cuBLAS` CUDA ASR kernels (`asr_gemm_hmma_f16_bn{32,64}`, `asr_whisp_enc_layernorm_f16`, `nt_pee_qkv_norm_rope`, `nt_pee_bias_gelu_erf_f16`, `nt_pee_diar_upsample_relu`), extend `asr_whisp_enc_attn_d64` with an optional key-count mask (`a3`), and add only two small CUDA kernels (`diar_gather_ln_f32` and `diar_head_out_f32`). Build `Nemotron3DiarCuda` in `crates/cuda/src/nemotron3_diar.rs` with cached per-`(l, n_valid)` CUDA Graphs and background-thread mel overlap, then wire it through `lunatic-asr`, CLI/HTTP server, `perf_diar`, `catalog`, and `probe`.

**Tech Stack:** Rust workspace (`model`, `cuda`, `lunatic-asr`, `lunatic-local`), CUDA C++17 (`nvcc` 13.1 compiling `sm_120a` + `sm_86` cubins), CUDA Driver API (`GraphExec`, `Event`, `Stream`), zero `cuBLAS`.

**Spec:** `docs/superpowers/specs/2026-12-23-nemotron-3-diarization-blackwell-design.md`

## Global Constraints

- Zero `cuBLAS` / `NCCL`; all CUDA kernels compile via `crates/cuda/build.rs` into embedded cubins (`sm_120a` and `sm_86`).
- Precision matches Metal: FP16 matrix weights (`embedder.projection`, `qkv`, `o_proj`, `fc1`, `fc2`, `proj`, `upsampler.conv`, `classifier.dense`), FP16 resident embeddings (`1 KiB / 80 ms frame`), FP32 residual stream, LayerNorms, biases, `silence_embeds`, and `classifier.out_proj`. No quantized option.
- Existing Whisper and Nemotron-3.5-Transcribe CUDA callers pass `a3 = 0` to `asr_whisp_enc_attn_d64` and must remain bit-identical.
- `catalog` and `probe` list `nemotron-3-diarization` (`f16`, `transcribes: false`) on `apple-silicon` and `nvidia-blackwell` only (not `nvidia-ampere`, `nvidia-dgx-spark`, Vulkan, or `x86-cpu`).
- No fabricated benchmark numbers in docs; only measured figures belong in `docs/BENCHMARKS.md` and recipes.
- All feature combinations must compile cleanly: `--no-default-features --features cuda`, `--features vulkan,cuda`, default `--features vulkan` (Linux), and `--no-default-features --features cpu`.
- Refusals (`diarize` bad args/dir, `--diarizer` on Whisper/non-diarizer/`--device cpu`, unsupported builds) exit 2 with a plain stderr message before loading weights.

## Review Focus

1. **Last-frame padding key mask (`n_valid == l - 1`):** Recordings whose length leaves the final encoder frame as pure padding must mask key `l - 1` out of softmax while still computing query row `l - 1` for the upsampler convolution; `a3 == 0` must keep all `T` keys unchanged. Pinned in Task 1 (`asr_whisp_enc_attn_d64_key_mask_matches_cpu`).
2. **Stale CUDA Graphs after embeddings buffer growth:** Calling `diarize()` on a short file and then a longer file reallocates `embeds` to a new device pointer; cached `GraphExec`s holding the old pointer must be cleared before replay. Pinned in Task 2 (`Nemotron3DiarCuda::begin_embed` + `reembed_longer_file_clears_graphs`).
3. **Mixed-GPU host auto-selection (e.g. `sm_75` at ordinal 0 + Blackwell `sm_120` at ordinal 1):** `Diarizer::load(dir, None)` must pick the first supported CUDA GPU via `select_cuda_ordinal`, not blindly fail on ordinal 0; explicit `--device <N>` must forward to both ASR and diariser, and `--device cpu` with `--diarizer` must exit 2 before loading. Pinned in Task 3 (`select_diar_cuda_ordinal`) and Task 4 (`refusals_exit_2` + unit test for `--device` validation).
4. **Linux `ru_maxrss` units in `perf_diar`:** `getrusage` reports KiB on Linux vs. bytes on macOS; `peak_rss_bytes()` must multiply by 1024 on non-macOS so RSS reporting is accurate. Pinned in Task 4 (`peak_rss_bytes` unit test).
5. **Empty, sub-10 ms (< 160 samples), and pure-silence audio:** Must return an empty `DiarResult` (`0` speakers, `0` segments) without launching a zero-length kernel or panicking. Pinned in Task 2 (`empty_and_short_audio_return_empty_result`).

---

## File Structure

| File | Responsibility |
|---|---|
| `crates/cuda/cu/asr_ops.cu` | Add optional `a3` key-count mask to `asr_whisp_enc_attn_d64`; add `diar_gather_ln_f32` and `diar_head_out_f32`. |
| `crates/model/src/nemotron3_diar/mod.rs` | Host shared `EmbedInfo`, `StepOut`, `StepProfile` structs so Metal and CUDA expose identical types. |
| `crates/model/src/nemotron3_diar_gpu.rs` | Re-export `EmbedInfo`, `StepOut`, `StepProfile` from `crate::nemotron3_diar` instead of defining duplicates. |
| `crates/cuda/src/nemotron3_diar.rs` | New `Nemotron3DiarCuda` engine: safetensors load, chunked F16 embed, graphed 31L encoder + head step, overlapped mel offline loop, `profile_step`. |
| `crates/cuda/src/lib.rs` | Expose `pub mod nemotron3_diar;` and `pub use nemotron3_diar::Nemotron3DiarCuda;`. |
| `crates/cuda/tests/asr_cuda_parity.rs` | Verify `diar_gather_ln_f32` and `diar_head_out_f32` exist in both `sm_120a` and `sm_86` embedded cubins. |
| `crates/cuda/tests/nemotron3_diar_cuda.rs` | Op-level CUDA parity tests (`gather_ln`, `head_out`, masked `attn_d64`) + live model teacher-forced/free-running/edge-case tests. |
| `crates/lunatic-asr/src/lib.rs` | Expose `pub(crate)` CUDA ordinal selector helper for `diar.rs`; re-export `Diarizer` under `cuda` as well as macOS `gpu`. |
| `crates/lunatic-asr/src/diar.rs` | Multi-backend `Diarizer` enum (`Metal` on macOS, `Cuda` under `feature = "cuda"`), honoring `device: Option<usize>` and `LUNATIC_CUDA_DEVICE`. |
| `crates/lunatic-asr/tests/diar_live.rs` | Enable live `Diarizer` tests under `feature = "cuda"` as well as macOS `gpu`. |
| `crates/cli/Cargo.toml` | Drop `required-features = ["vulkan"]` from `perf_diar` so CUDA-only builds produce `perf_diar`. |
| `crates/cli/src/diar.rs` | Add `--device` arg validation (`parse_diar_device`), enable `run` under `cuda`, pass `device` to `Diarizer::load`. |
| `crates/cli/src/asr_http.rs` | Enable `DiarSlot` / `load_diar_slot(dir, device)` / `diar_loaded` / `run_diar` under `cuda`, update refusal wording. |
| `crates/cli/src/main.rs` | Enable `diarize` and `--diarizer` under `cuda`, forward `--device` to `diarize`/`load_diar_slot`, refuse `--device cpu` with `--diarizer`. |
| `crates/cli/src/bin/perf_diar.rs` | Support CUDA backend + `--device <N>`, fix Linux `ru_maxrss * 1024`, keep Metal path intact. |
| `crates/cli/tests/diar_cli.rs` | Enable CLI tests under `cuda`; extend `refusals_exit_2` with invalid `--device`. |
| `crates/cli/tests/diar_server.rs` | Enable live server diarisation tests under `cuda`. |
| `crates/cli/src/catalog.rs` | Add `"nvidia-blackwell"` to `nemotron-3-diarization` `hardware_ids`, update notes/features and unit tests. |
| `crates/cli/src/probe.rs` | Update diariser fit tests for `apple-silicon` and `nvidia-blackwell` (RTX PRO 6000, RTX 5090, RTX 5060 Ti). |
| `crates/cli/src/lib.rs` | Update `--help` text for `overview`, `serve`, `transcribe`, `diarize` (incl. `--device <N>` and Blackwell CUDA). |
| `AGENTS.md`, `README.md`, `docs/SPEECH.md` | Document Blackwell CUDA diarisation support and build/run commands (no unmeasured perf claims). |

---

### Task 1: CUDA Kernels for Diarisation + Cubin & Op Tests

**Files:**
- Modify: `crates/cuda/cu/asr_ops.cu`
- Modify: `crates/cuda/tests/asr_cuda_parity.rs`
- Create: `crates/cuda/tests/nemotron3_diar_cuda.rs`

**Interfaces:**
- Consumes: existing `AsrOpArgs`, `lf_warp_sum`, `asr_unpack_half2`, `asr_whisp_enc_attn_d64` in `crates/cuda/cu/asr_ops.cu`.
- Produces:
  - `asr_whisp_enc_attn_d64`: `a3 == 0` keeps all `T` keys; `0 < a3 < T` masks keys `>= a3` out of softmax while preserving `[H, T, 64]` K/V head stride and all `T` query outputs.
  - `diar_gather_ln_f32(AsrOpArgs)`: `grid=[L, 1, 1], block=[128, 1, 1]`. `b0=embeds [n_enc, D] F16`, `b1=silence [D] F32`, `b2=src [L] I32`, `b3=ln_w [D] F32`, `b4=ln_b [D] F32`, `b5=h [L, D] F32`, `a0=L`, `a1=D (multiple of 4)`, `f0=eps`. Two-pass mean/variance in F32.
  - `diar_head_out_f32(AsrOpArgs)`: `grid=[L, 1, 1], block=[256, 1, 1]` (8 warps = 8 sub-frames). `b0=dense [8L, Hd] F16`, `b1=dense_b [Hd] F32`, `b2=out_w [8, Hd] F32`, `b3=out_b [8] F32`, `b4=logits10 [8L, 8] F32`, `b5=probs80 [L, 8] F32`, `a0=L`, `a1=Hd`. Exact `expf` sigmoid, mean over 8 sub-frames.

- [ ] **Step 1: Add cubin symbol checks to `crates/cuda/tests/asr_cuda_parity.rs` and op parity tests to `crates/cuda/tests/nemotron3_diar_cuda.rs`**

In `crates/cuda/tests/asr_cuda_parity.rs`, append `"diar_gather_ln_f32"` and `"diar_head_out_f32"` to `required` in `asr_ops_cubin_is_embedded_for_both_sm86_and_sm120a`.

Create `crates/cuda/tests/nemotron3_diar_cuda.rs` (`#![cfg(feature = "cuda")]`) with `maybe_gpu()` (honoring `LUNATIC_CUDA_DEVICE`, failing if `LUNATIC_REQUIRE_GPU=1` when unavailable, skipping otherwise) and three op-level tests:
- `diar_gather_ln_matches_cpu`: `L = 5`, `D = 512`, `src = [2, -1, 0, -1, 1]` (covering both F16 `embeds` and F32 `silence_embeds` with large-offset values so two-pass variance matters), compare against F64 CPU LayerNorm (`max_abs < 2e-3`).
- `diar_head_out_matches_cpu`: `L = 7`, `Hd = 192`, verify `logits10` (`8*L*8`) and `probs80` (`L*8`) against F64 CPU reference (`max_abs < 2e-3`).
- `asr_whisp_enc_attn_d64_key_mask_matches_cpu`: `T = 67`, `H = 8`, `Dh = 64`, put huge values (`50.0`) in key/value row `66`; verify `a3 = 66` matches CPU attention over keys `0..66` for ALL `67` query rows (`max_abs < 3e-3`), and verify `a3 = 0` matches unmasked CPU attention over `0..67` (`max_abs < 3e-3`).

- [ ] **Step 2: Run the cubin test to verify it fails before kernel implementation**

Run: `cargo test --no-default-features --features cuda -p cuda --test asr_cuda_parity asr_ops_cubin_is_embedded_for_both_sm86_and_sm120a`
Expected: FAIL mentioning missing `diar_gather_ln_f32` / `diar_head_out_f32`.

- [ ] **Step 3: Implement the key mask and two kernels in `crates/cuda/cu/asr_ops.cu`**

1. In `asr_whisp_enc_attn_d64`, add `uint32_t K_len = (a.a3 != 0u && a.a3 < T) ? a.a3 : T;` and use `K_len` in `stage_kv`, `n_tiles`, and `k_len` while keeping `q0 >= T`, `qt < T`, `k_in`/`v_in` head stride `(int64_t)h * T * D`, and output writeback `qt0 < T` / `qt1 < T` bound to `T`.
2. Append `diar_gather_ln_f32` and `diar_head_out_f32` at the end of `crates/cuda/cu/asr_ops.cu` matching the exact interfaces above.

- [ ] **Step 4: Run tests to verify cubins compile for `sm_120a` & `sm_86` and tests pass**

Run:
```bash
cargo test --no-default-features --features cuda -p cuda --test asr_cuda_parity asr_ops_cubin_is_embedded_for_both_sm86_and_sm120a
cargo test --no-default-features --features cuda -p cuda --test nemotron3_diar_cuda
```
Expected: `asr_ops_cubin_is_embedded_for_both_sm86_and_sm120a` PASS; `nemotron3_diar_cuda` compiles and passes (or skips GPU execution cleanly on non-sm86/sm120 hosts when `LUNATIC_REQUIRE_GPU` is unset; passes on Blackwell).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/asr_ops.cu crates/cuda/tests/asr_cuda_parity.rs crates/cuda/tests/nemotron3_diar_cuda.rs
git commit -m "feat(cuda,diar): add diar_gather_ln_f32, diar_head_out_f32, and optional key mask in asr_whisp_enc_attn_d64"
```

---

### Task 2: Shared Diariser Types & `Nemotron3DiarCuda` Engine

**Files:**
- Modify: `crates/model/src/nemotron3_diar/mod.rs`
- Modify: `crates/model/src/nemotron3_diar_gpu.rs`
- Create: `crates/cuda/src/nemotron3_diar.rs`
- Modify: `crates/cuda/src/lib.rs`
- Modify: `crates/cuda/tests/nemotron3_diar_cuda.rs`

**Interfaces:**
- Consumes: Task 1 CUDA kernels + existing `launch_asr_gemm`, `alloc_buf`, `upload_f32_buf`, `upload_u16_buf`, `upload_asr_mat`, `resolve_asr_device`, `asr_whisp_enc_layernorm_f16`, `nt_pee_qkv_norm_rope`, `nt_pee_bias_gelu_erf_f16`, `nt_pee_diar_upsample_relu`; `model::nemotron3_diar::{Nemotron3DiarConfig, SpeakerCache, finalize, DiarOptions, DiarResult, DiarTiming, N_SPK, SILENCE, SUBSAMPLE}`; `model::cohere_audio::{mel_frame_count, MelFrontend, N_MELS}`.
- Produces:
  - In `model::nemotron3_diar`: `pub struct EmbedInfo`, `pub struct StepOut`, `pub struct StepProfile` (re-exported in `model::nemotron3_diar_gpu` so Metal callers do not break).
  - In `cuda::nemotron3_diar` (re-exported as `cuda::Nemotron3DiarCuda`):
    - `pub gpu_mem_bytes: u64`, `pub weights_bytes: u64`, `pub device_name: String`
    - `pub fn load(dir: &Path, device_ordinal: Option<usize>) -> Result<Self>`
    - `pub fn config(&self) -> &Nemotron3DiarConfig`
    - `pub fn embed(&mut self, pcm: &[f32]) -> Result<EmbedInfo>`
    - `pub fn run_step(&mut self, sources: &[i32], n_valid: usize) -> Result<StepOut>`
    - `pub fn diarize(&mut self, pcm: &[f32], opts: &DiarOptions) -> Result<DiarResult>`
    - `pub fn profile_step(&mut self, l: usize) -> Result<StepProfile>`

- [ ] **Step 1: Add live engine & edge-case tests to `crates/cuda/tests/nemotron3_diar_cuda.rs`**

Add tests mirroring `crates/model/tests/nemotron3_diar_gpu.rs` (skipping cleanly when `NEMOTRON_DIAR_DIR` or supported CUDA GPU is unavailable):
- `teacher_forced_steps_match_reference`: replays every step of `["memo10s", "lisp2m", "en2002b", "odd27_2s1"]` from `NEMOTRON_DIAR_REF` and asserts `worst |dp| <= 0.02` on `logits10` (after sigmoid) and `probs80[..n_valid]`.
- `free_running_diarize_matches_reference`: asserts `max_abs_diff <= 0.02` on `memo10s`, `frame_agreement >= 0.98` on `lisp2m` and `en2002b`.
- `empty_and_short_audio_return_empty_result`: asserts `pcm = &[]`, `pcm = &[0.0; 159]` (sub-10 ms), and 5 s of zeros all return `n_speakers == 0` and `segments.is_empty()`.
- `run_step_without_embed_and_invalid_source_error`: asserts `run_step` before `embed` errors, and out-of-range source index errors.
- `reembed_longer_file_clears_graphs`: calls `diarize` on 5 s audio then 60 s audio (forcing `embeds` reallocation past initial `chunk_len` capacity) and asserts both complete cleanly with valid `probs` length `pcm.len() / 160`.

- [ ] **Step 2: Run compile check to verify tests fail before `Nemotron3DiarCuda` exists**

Run: `cargo test --no-default-features --features cuda -p cuda --test nemotron3_diar_cuda --no-run`
Expected: FAIL (`Nemotron3DiarCuda` not found).

- [ ] **Step 3: Move `EmbedInfo`, `StepOut`, `StepProfile` to `crates/model/src/nemotron3_diar/mod.rs` and re-export in `nemotron3_diar_gpu.rs`**

Keep field names and visibility identical so `crates/model/tests/nemotron3_diar_gpu.rs` and `perf_diar` keep working unchanged on macOS.

- [ ] **Step 4: Implement `Nemotron3DiarCuda` in `crates/cuda/src/nemotron3_diar.rs` and export from `crates/cuda/src/lib.rs`**

Key implementation details:
- Validate `cfg.head_dim == 64`, `cfg.head_hidden == 192` (required by `nt_pee_diar_upsample_relu`), `cfg.hidden % 32 == 0`, `cfg.ffn % 32 == 0`, `cfg.n_mels == N_MELS`, `cfg.layers > 0`.
- Load safetensors directly from `dir`: upload matrix weights as `WeightFmt::F16` via `upload_asr_mat` (and raw `[1536, 192, 3]` F16 bits for `model.upsampler.conv.weight` without reordering); keep all LayerNorms, biases, `silence_embeds`, and `classifier.out_proj.{weight,bias}` in F32; call `st.advise_dontneed_except(&[])` before dropping `st`.
- `begin_embed(samples)`: reset `self.n_enc = 0; self.n_enc_valid = 0;`; when `n_enc > self.embeds_cap`, drop old `embeds`, set `embeds_cap = 0`, call `self.step_graphs.clear()`, allocate new `[cap, D]` F16 buffer (`cap = n_enc.next_multiple_of(cfg.chunk_len)`), update `self.gpu_mem_bytes`.
- `embed_chunk(stage_f16, c)`: upload `[frames, 1024]` F16 to `i_mel`, call `launch_asr_gemm` (`embed_w`, `i_mel`, `i_chunk_out`, `frames`), `copy_dtod_async` to `embeds.ptr() + c * chunk_len * d * 2`.
- `record_step_ops(l, n_valid)`:
  1. `diar_gather_ln_f32` (`embeds`, `silence`, `i_src`, `in_ln_w`, `in_ln_b`, `i_h`, `l`, `d`, `1e-5`)
  2. For each layer `li` in `0..cfg.layers`:
     - `asr_whisp_enc_layernorm_f16`: `li == 0` -> `a1 = 0`; `li > 0` -> `a1 = 1` with `b4 = i_big2` (prev `fc2` out), `b5 = prev fc2_b`
     - `launch_asr_gemm` (`qkv`, `i_norm` -> `i_big1`)
     - `nt_pee_qkv_norm_rope` (`b0=i_big1, b1=0, b2=i_q, b3=i_k, b4=i_v, a0=l, a1=H, a2=64, a3=64, f0=1e-5, f1=rope_theta`, `grid=[l, H, 1], block=[128, 1, 1]`)
     - `asr_whisp_enc_attn_d64` (`b0=i_q, b1=i_k, b2=i_v, b3=i_attn, a0=l, a1=H, a3=if n_valid==l {0} else {n_valid}, f0=1/sqrt(64)`)
     - `launch_asr_gemm` (`o`, `i_attn` -> `i_big2`)
     - `asr_whisp_enc_layernorm_f16` (`a1=1, b4=i_big2, b5=ly.o_b`)
     - `launch_asr_gemm` (`fc1`, `i_norm` -> `i_big1`)
     - `nt_pee_bias_gelu_erf_f16` (`b0=i_big1, b1=ly.fc1_b, a0=ffn`, `grid=[(ffn/4).div_ceil(256), l, 1], block=[256, 1, 1]`)
     - `launch_asr_gemm` (`fc2`, `i_big1` -> `i_big2`)
  3. Tail:
     - `asr_whisp_enc_layernorm_f16` (final LN, `a1=1, b4=i_big2, b5=last fc2_b`)
     - `launch_asr_gemm` (`proj`, `i_norm` -> `i_proj`)
     - `nt_pee_diar_upsample_relu` (`b0=i_proj, b1=i_proj_b, b2=i_conv_w, b3=i_conv_b, b4=i_up, a0=l`, `grid=[l, 192, 1], block=[256, 1, 1]`)
     - `launch_asr_gemm` (`dense`, `i_up` -> `i_dense`, `n_tok = 8 * l`)
     - `diar_head_out_f32` (`b0=i_dense, b1=i_dense_b, b2=i_out_w, b3=i_out_b, b4=i_logits, b5=i_probs, a0=l, a1=192`, `grid=[l, 1, 1], block=[256, 1, 1]`)
- `run_step(sources, n_valid)`: validate inputs (matching Metal's exact bounds and errors), write `sources` to `i_src`, capture & cache `GraphExec` keyed by `(l, n_valid)` (evicting non-`max_l` entries at `MAX_GRAPHS = 8`), `graph.launch(&stream)`, `stream.synchronize()`, read `logits10` and `probs80`.
- `diarize(pcm, opts)`: mirror Metal's overlapped per-chunk log-mel thread (`mel_chunk` -> `Vec<u16>` F16 on the worker thread so host conversion overlaps GPU execution!), zero `probs80[n_valid..]` before `cache.update`, slice chunk `logits10`, apply sigmoid, truncate to `n`, return `finalize(probs, opts, timing)`.
- `profile_step(l)`: capture & time the whole step graph, a 1-block trivial baseline graph, and one graph per op kind across all 31 layers using `Event::new_timed` (median of 15 launches after 1 warmup).

- [ ] **Step 5: Run compilation & tests**

Run:
```bash
cargo test --no-default-features --features cuda -p cuda --test nemotron3_diar_cuda
cargo check --workspace --tests --features vulkan,cuda
```
Expected: Compiles cleanly with zero warnings; tests pass (live model tests skip cleanly if `NEMOTRON_DIAR_DIR` is unset, or pass on Blackwell with `NEMOTRON_DIAR_DIR` & `NEMOTRON_DIAR_REF` set).

- [ ] **Step 6: Commit**

```bash
git add crates/model/src/nemotron3_diar/mod.rs crates/model/src/nemotron3_diar_gpu.rs crates/cuda/src/nemotron3_diar.rs crates/cuda/src/lib.rs crates/cuda/tests/nemotron3_diar_cuda.rs
git commit -m "feat(cuda,diar): implement Nemotron3DiarCuda engine with CUDA Graph capture and parity tests"
```

---

### Task 3: Multi-Backend `lunatic_asr::Diarizer` API

**Files:**
- Modify: `crates/lunatic-asr/src/lib.rs`
- Modify: `crates/lunatic-asr/src/diar.rs`
- Modify: `crates/lunatic-asr/tests/diar_live.rs`

**Interfaces:**
- Consumes: `cuda::Nemotron3DiarCuda` (Task 2), `model::nemotron3_diar_gpu::Nemotron3DiarGpu` (macOS), `select_cuda_ordinal` / `cuda_asr_device` in `crates/lunatic-asr/src/lib.rs`.
- Produces:
  - `#[cfg(any(feature = "cuda", all(feature = "gpu", target_os = "macos")))] pub use diar::Diarizer;`
  - `Diarizer::load(dir: &Path, device: Option<usize>) -> Result<Self>` (auto-selects CUDA via `cuda_asr_device()` when `device` is `None` on CUDA builds; honors explicit `Some(ord)`; rejects non-diarizer directories before opening GPU).
  - `Diarizer::diarize(&mut self, pcm_16k: &[f32]) -> Result<DiarResult>`
  - `Diarizer::diarize_with(&mut self, pcm_16k: &[f32], opts: &DiarOptions) -> Result<DiarResult>`
  - `Diarizer::name(&self) -> &str`

- [ ] **Step 1: Add unit tests to `crates/lunatic-asr/src/diar.rs` and enable `diar_live.rs` for CUDA**

In `crates/lunatic-asr/src/diar.rs`:
- Add `rejects_non_diarizer_dir_on_cuda` (`#[cfg(feature = "cuda")]`): verifies `Diarizer::load(cohere_dir, None)` fails with `"not a Nemotron-3-Diarization"` before touching CUDA.
- Add `select_diar_cuda_ordinal_skips_unsupported_sm`: tests that given `[Some((7, 5)), Some((12, 0))]`, auto-selection picks `Some(1)` (skips T400 `sm_75`, picks Blackwell `sm_120`).
In `crates/lunatic-asr/tests/diar_live.rs`:
- Update `#![cfg(all(feature = "gpu", target_os = "macos"))]` to `#![cfg(any(feature = "cuda", all(feature = "gpu", target_os = "macos")))]`.

- [ ] **Step 2: Run tests to verify failure before implementation**

Run: `cargo test --no-default-features --features cuda -p lunatic-asr`
Expected: FAIL (`Diarizer` not exported under `cuda`).

- [ ] **Step 3: Implement multi-backend `Diarizer` in `crates/lunatic-asr/src/diar.rs` and re-export in `lib.rs`**

- Make `select_cuda_ordinal` and `cuda_asr_device` `pub(crate)` in `crates/lunatic-asr/src/lib.rs`.
- Update `pub use diar::Diarizer;` cfg to `#[cfg(any(feature = "cuda", all(feature = "gpu", target_os = "macos")))]`.
- In `diar.rs`, back `Diarizer` with `enum DiarInner`:
  - `#[cfg(feature = "cuda")] Cuda(cuda::Nemotron3DiarCuda)`
  - `#[cfg(all(feature = "gpu", target_os = "macos"))] Metal(model::nemotron3_diar_gpu::Nemotron3DiarGpu, vk::Gpu)` (model before `vk::Gpu` for drop order!)
- In `Diarizer::load(dir, device)`: check `is_diarizer_dir(dir)` first; on `cuda`, resolve `ord = device.or_else(crate::cuda_asr_device)` and call `cuda::Nemotron3DiarCuda::load(dir, ord)` (producing a clear error if `ord` is `None` on a host with only unsupported GPUs); on macOS `gpu`, keep the existing Metal path.

- [ ] **Step 4: Run `lunatic-asr` tests across feature matrices**

Run:
```bash
cargo test --no-default-features --features cuda -p lunatic-asr
cargo test --features vulkan,cuda -p lunatic-asr
cargo test --no-default-features -p lunatic-asr
```
Expected: All unit tests pass; live tests skip cleanly when env vars are unset.

- [ ] **Step 5: Commit**

```bash
git add crates/lunatic-asr/src/lib.rs crates/lunatic-asr/src/diar.rs crates/lunatic-asr/tests/diar_live.rs
git commit -m "feat(lunatic-asr,diar): enable Diarizer on NVIDIA CUDA with GPU ordinal selection"
```

---

### Task 4: CLI (`diarize`, `transcribe --diarizer`, `serve --diarizer`) & `perf_diar` on CUDA

**Files:**
- Modify: `crates/cli/Cargo.toml`
- Modify: `crates/cli/src/diar.rs`
- Modify: `crates/cli/src/asr_http.rs`
- Modify: `crates/cli/src/main.rs`
- Modify: `crates/cli/src/bin/perf_diar.rs`
- Modify: `crates/cli/tests/diar_cli.rs`
- Modify: `crates/cli/tests/diar_server.rs`

**Interfaces:**
- Consumes: `lunatic_asr::Diarizer` (Task 3), `cuda::Nemotron3DiarCuda` (Task 2), `model::nemotron3_diar::StepProfile` (Task 2).
- Produces:
  - `lunatic_local::diar::parse_diar_device(device: Option<&str>) -> std::result::Result<Option<usize>, String>`
  - `lunatic_local::diar::run(model_dir, audio, format, opts, probs_out, device: Option<usize>) -> Result<()>` (compiled on `cuda` and macOS `vulkan`).
  - `lunatic_local::asr_http::load_diar_slot(dir: Option<&Path>, device: Option<usize>) -> Result<DiarSlot>` (compiled on `cuda` and macOS `vulkan`).
  - `lunatic-local diarize <diar_dir> <audio> [--device N] ...`
  - `perf_diar --model <DIAR_DIR> --wav <FILE> [--device N] [--runs N] [--warmup N] [--profile] [--parity <DIR>] [--json]` (built without requiring `vulkan`, accurate Linux `peak_rss_bytes`).

- [ ] **Step 1: Add/extend CLI unit and refusal tests**

- In `crates/cli/src/diar.rs`: add unit test `parse_diar_device_validates_ordinal` (`None -> Ok(None)`, `Some("0") -> Ok(Some(0))`, `Some("2") -> Ok(Some(2))`, `Some("cpu") -> Err`, `Some("abc") -> Err`, `Some("-1") -> Err`).
- In `crates/cli/tests/diar_cli.rs`: update `#![cfg(...)]` to `any(feature = "cuda", all(feature = "vulkan", target_os = "macos"))` and add `(&diar, &["--device", "abc"], "invalid --device 'abc'")` to `refusals_exit_2`.
- In `crates/cli/tests/diar_server.rs`: update `#![cfg(...)]` to `any(feature = "cuda", all(feature = "vulkan", target_os = "macos"))`.
- In `crates/cli/src/bin/perf_diar.rs`: add unit test `peak_rss_bytes_is_nonzero_and_plausible` checking `peak_rss_bytes() >= 1_000_000` (catches missing `* 1024` scaling on Linux!).

- [ ] **Step 2: Run tests to verify failure before implementation**

Run: `cargo test --no-default-features --features cuda -p lunatic-local --test diar_cli refusals_exit_2`
Expected: FAIL (`diar_cli` gated out or `--device` unsupported).

- [ ] **Step 3: Implement CLI, HTTP server slot, and `perf_diar` CUDA support**

1. `crates/cli/Cargo.toml`: remove `required-features = ["vulkan"]` from `[[bin]] name = "perf_diar"`.
2. `crates/cli/src/diar.rs`: add `parse_diar_device`; enable `run` under `#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]`; pass `device` to `lunatic_asr::Diarizer::load(model_dir, device)?`.
3. `crates/cli/src/asr_http.rs`: update `DiarSlot`, `load_diar_slot(dir: Option<&Path>, device: Option<usize>)`, `diar_loaded`, `run_diar` cfgs to `any(feature = "cuda", all(feature = "vulkan", target_os = "macos"))`; update unsupported-build message to `"diarisation needs Apple Silicon Metal or NVIDIA CUDA"`.
4. `crates/cli/src/main.rs`:
   - Update `check_diarizer` to check `cfg!(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))` and accept `device: Option<&str>` — if `device` is `cpu` (case-insensitive), exit 2 with `"--diarizer needs Apple Silicon Metal or NVIDIA CUDA (not --device cpu)"`.
   - Extract `diar_device = match lunatic_local::asr::parse_device_arg(device.as_deref())? { AsrDeviceArg::Gpu(n) => Some(n), _ => None }` in `serve` and `transcribe` and pass it to `load_diar_slot`.
   - Enable `Some("diarize")` under `#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]`, parse `--device` with `parse_diar_device` (exiting 2 on error), pass to `lunatic_local::diar::run`, and update fallback message to `"diarize needs Apple Silicon Metal or NVIDIA CUDA"`.
5. `crates/cli/src/bin/perf_diar.rs`:
   - Support `#[cfg(any(feature = "cuda", all(feature = "vulkan", target_os = "macos")))]`, preferring Metal on macOS and CUDA on `feature = "cuda"`.
   - Add `--device <N>` flag (validated, passed to `Nemotron3DiarCuda::load` on CUDA; rejected if non-0 on Metal).
   - Fix `peak_rss_bytes()`: `ru.ru_maxrss as u64` on macOS, `(ru.ru_maxrss as u64) * 1024` on Linux/other Unix.
   - Report `gpu_bytes_allocated` on CUDA as `eng.gpu_mem_bytes` (or device `mem_info` used delta) and `gpu_bytes_resident` as `eng.gpu_mem_bytes`, plus `device_name` in stderr/summary.

- [ ] **Step 4: Build & run CLI + `perf_diar` tests across feature combinations**

Run:
```bash
cargo test --no-default-features --features cuda -p lunatic-local --lib diar::
cargo test --no-default-features --features cuda -p lunatic-local --lib asr_http::
cargo test --no-default-features --features cuda -p lunatic-local --test diar_cli
cargo test --no-default-features --features cuda -p lunatic-local --bin perf_diar
cargo build --no-default-features --features cuda --bin lunatic-local --bin perf_diar
cargo check --features vulkan,cuda --bins --tests
cargo check --features vulkan --bins --tests
```
Expected: All pass and compile cleanly! (`diar_cli::refusals_exit_2` runs and passes locally!)

- [ ] **Step 5: Commit**

```bash
git add crates/cli/Cargo.toml crates/cli/src/diar.rs crates/cli/src/asr_http.rs crates/cli/src/main.rs crates/cli/src/bin/perf_diar.rs crates/cli/tests/diar_cli.rs crates/cli/tests/diar_server.rs
git commit -m "feat(cli,diar): enable diarize, --diarizer, and perf_diar on NVIDIA CUDA with --device support"
```

---

### Task 5: Catalog, Probe, Help Text, and Documentation for NVIDIA Blackwell

**Files:**
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`
- Modify: `crates/cli/src/lib.rs`
- Modify: `AGENTS.md`
- Modify: `README.md`
- Modify: `docs/SPEECH.md`

**Interfaces:**
- Consumes: CLI `--device` and CUDA diarisation support from Tasks 1–4.
- Produces:
  - `catalog` lists `nemotron-3-diarization` (`f16`, `transcribes: false`) for `apple-silicon` and `nvidia-blackwell`.
  - `probe` reports `nemotron-3-diarization` as runnable (`transcribes: false`, `diariser only`) on Apple Silicon and NVIDIA Blackwell (`RTX PRO 6000`, `RTX 5090`, `RTX 5060 Ti`), and omits it on `nvidia-ampere`, `nvidia-dgx-spark`, Vulkan, and `x86-cpu`.
  - Help text and docs describe Apple Silicon Metal and NVIDIA Blackwell CUDA support accurately without unmeasured performance numbers.

- [ ] **Step 1: Update unit tests in `catalog.rs`, `probe.rs`, and `lib.rs` first**

- `crates/cli/src/catalog.rs`:
  - Update ASR row count expectation (`+ usize::from(matches!(hw.id, "apple-silicon" | "nvidia-blackwell"))`).
  - Update `diariser_is_listed_on_apple_silicon_only` -> `diariser_is_listed_on_apple_silicon_and_blackwell` asserting `apple-silicon` and `nvidia-blackwell` list `nemotron-3-diarization` (`f16`, `transcribes: false`, `supports_translate: false`) and all other targets do not.
- `crates/cli/src/probe.rs`:
  - Update `diariser_is_runnable_only_on_apple_silicon` -> `diariser_is_runnable_on_apple_silicon_and_blackwell`: assert runnable + `"diariser only"` text marker on Apple Silicon AND on mocked RTX PRO 6000 (96 GB, `sm_120`), RTX 5090 (32 GB, `sm_120`), and RTX 5060 Ti (16 GB, `sm_120`); assert absent on `intel-arc`, `nvidia-ampere`, `nvidia-dgx-spark`, and `x86-cpu`.
- `crates/cli/src/lib.rs`:
  - In `diarisation_is_in_help`, also assert `render_help(HelpTopic::Diarize)` contains `"--device"`.

- [ ] **Step 2: Run catalog/probe/help tests to verify failure before edits**

Run: `cargo test --no-default-features --features cuda -p lunatic-local --lib "catalog::|probe::|diarisation_is_in_help"`
Expected: FAIL on `nvidia-blackwell` diariser assertions and `--device` in help.

- [ ] **Step 3: Update `catalog.rs`, `probe.rs`, `lib.rs`, `AGENTS.md`, `README.md`, and `docs/SPEECH.md`**

- `crates/cli/src/catalog.rs`: add `const DIAR_HW: &[&str] = &["apple-silicon", "nvidia-blackwell"];`, assign to `nemotron-3-diarization`, update `features` and `notes` to mention Apple Silicon Metal and NVIDIA Blackwell CUDA (`RTX PRO 6000 / RTX 5090 / RTX 5060 Ti`).
- `crates/cli/src/lib.rs`: update overview, `serve`, `transcribe`, and `diarize` help text to cover Apple Silicon Metal & NVIDIA Blackwell CUDA and document `--device <N>` in `diarize --help`.
- `AGENTS.md`, `README.md`, `docs/SPEECH.md`: update Nemotron-3-Diarization entries to state Apple Silicon Metal and NVIDIA Blackwell CUDA (`RTX PRO 6000`, `RTX 5090`, `RTX 5060 Ti`) support, `--device <N>`, and how to build/run `perf_diar` on CUDA (leaving per-GPU Blackwell numbers in `docs/BENCHMARKS.md` / recipe for hardware measurement).

- [ ] **Step 4: Run full workspace unit test & check suite**

Run:
```bash
cargo test --no-default-features --features cuda -p lunatic-local --lib
cargo test --no-default-features --features cuda -p lunatic-local --test diar_cli
cargo test --no-default-features --features cuda -p cuda --test asr_cuda_parity asr_ops_cubin_is_embedded_for_both_sm86_and_sm120a
cargo test --no-default-features --features cuda -p lunatic-asr
cargo test --features vulkan -p lunatic-local --lib
cargo test --no-default-features --features cpu -p lunatic-local --lib
```
Expected: All pass!

- [ ] **Step 5: Commit**

```bash
git add crates/cli/src/catalog.rs crates/cli/src/probe.rs crates/cli/src/lib.rs AGENTS.md README.md docs/SPEECH.md
git commit -m "feat(cli,docs): list Nemotron-3-Diarization on NVIDIA Blackwell in catalog, probe, help, and docs"
```

---

## Hardware Verification Checklist (Run on RTX PRO 6000, RTX 5090, RTX 5060 Ti)

Once deployed to Blackwell hardware with `NEMOTRON_DIAR_DIR`, `NEMOTRON_DIAR_REF`, and `COHERE_DIR`:
1. `LUNATIC_REQUIRE_GPU=1 cargo test --release --no-default-features --features cuda -p cuda --test nemotron3_diar_cuda -- --nocapture` (verifies op parity, teacher-forced `|dp| <= 0.02`, free-running `>= 0.98` agreement, and graph invalidation on longer re-embed).
2. `cargo test --release --no-default-features --features cuda -p lunatic-asr --test diar_live -- --nocapture`
3. `cargo test --release --no-default-features --features cuda -p lunatic-local --test diar_cli --test diar_server -- --nocapture`
4. `./target/release/perf_diar --model "$NEMOTRON_DIAR_DIR" --wav <99.7-min-wav> --runs 3 --warmup 1 --profile --parity "$NEMOTRON_DIAR_REF/..."` on each of RTX PRO 6000, RTX 5090, and RTX 5060 Ti to capture real speed, profile breakdown, and VRAM/RSS figures for `docs/BENCHMARKS.md` and `recipes/nemotron-3-diarization/`.
