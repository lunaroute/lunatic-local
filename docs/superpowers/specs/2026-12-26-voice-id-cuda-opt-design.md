# Voice ID (`EcapaCuda`) & Diarized Attribution CUDA Optimization on RTX 4090

**Date:** 2026-12-26
**Branch / Worktree:** `feat/voice-id-cuda-opt` (`.worktrees/feat-voice-id-cuda-opt`)
**Status:** Implemented & Verified on RTX 4090 (`sm_89` via `sm_86` cubin)

## 1. Intent & Why

`cuda::EcapaCuda` (`crates/cuda/src/voice_id.rs`, `crates/cuda/cu/voice_id_ops.cu`) currently runs SpeechBrain ECAPA-TDNN speaker embeddings at `9.0 ms` (1.5 s clip) to `23 ms` (30 s clip) on RTX 3090 (`~4.3 TFLOPS` FP32) and has no RTX 4090 (`sm_89` Ada) measurements or optimizations. In diarized speaker attribution (`diar_attr.rs`), embedding 7–8 speakers takes ~120–160 ms on top of Nemotron-3-Diarization's `10.3 ms` on RTX 4090.

Additionally, code inspection revealed a concurrency bug: `voice_http.rs` shares `Arc<SpeakerEmbeddingEngine>` across per-connection threads without locking, while `EcapaCuda::embed_16k(&self)` mutates shared device scratch (`self.pcm`, `self.sc`) without synchronization.

## 2. Goals, Non-Goals, and Anti-Goals

**Goals:**
- Fix concurrent safety in `EcapaCuda` via an internal `Mutex<EcapaRunState>` guarding scratch, pinned host staging buffers, and captured CUDA Graphs (zero public API breaks).
- Add per-stage CUDA event profiling (`EcapaCuda::profile_16k` + `perf_voice_id --profile`) so every optimization is measured against an RTX 4090 baseline.
- Optimize `EcapaCuda` kernels & execution for RTX 4090 (`sm_89` running `sm_86` cubins, also accelerating `sm_86` Ampere & `sm_120a`/`sm_121a` Blackwell):
  1. **Coalesced GPU fbank (`vi_fbank_db` + `vi_fbank_norm`):** transpose `cos`/`sin` tables to `[n_fft, n_bins_padded]` for 100% coalesced warp loads, and emit channel-major `[n_mels, T]` directly (eliminating `vi_transpose_cl`).
  2. **Kernel fusions & zero-copy elimination:** fuse `bias + ReLU + BN (+ Tanh)` into GEMM/GEMV epilogues (cuts 28 `vi_post` passes), fuse Res2Net `src + prev` into `vi_im2col_reflect` (cuts 18 `vi_add` passes), write Res2Net outputs directly to `r2` (cuts 21 `copy_dtod_async` passes), and use dedicated warp GEMV for `N = 1` layers (`se_conv1`, `se_conv2`, `fc`).
  3. **Tensor-Core TF32 GEMM (`mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`) with adaptive tiling (`64×64` + `128×128`) & Split-K for short clips:** keeps full FP32 exponent/dynamic range (with `LUNATIC_VOICE_ID_FP32=1` A/B toggle and fallback if any real-checkpoint parity bound fails).
  4. **Pinned `HostMappedBuffer` I/O + LRU CUDA Graph capture** keyed by frame count `T` for the network forward pass (eliminating ~65 host launch round-trips per clip, especially on short 1.5–5 s clips and repeated 15 s / 25 s windows).
- Verify strict cross-backend parity (`cosine > 0.99999`, `max_abs < 1e-3` on tiny & real SpeechBrain `spkrec-ecapa-voxceleb` checkpoints, plus SpeechBrain golden fixture `cosine >= 0.99999` / `max_abs <= 1e-4`), concurrent HTTP safety, `0` `ptxas` stack spills across `sm_86`/`sm_120a`/`sm_121a`, and benchmark both standalone `perf_voice_id` (1.5 s–45 s) and end-to-end diarized speaker attribution on a rented **RTX 4090**.

**Non-Goals:**
- Caramel-2 CUDA backend (separate follow-up PR on the same rented RTX 4090).
- Milestone D LibriSpeech dataset calibration (`OPERATING_POINT` stays `None`).
- Changing `model_key`, embedding math contract, or CPU `EcapaTdnn` engine.

**Anti-Goals:**
- Never break enrollment compatibility between CPU and CUDA backends (`cosine > 0.99999` required).
- Never introduce `ptxas` register spills or drop `sm_86` / `sm_120a` / `sm_121a` compatibility.

## 3. Approaches Considered

1. **Pure FP32 SIMT tuning only (double-buffering + fusions + graphs, no Tensor Cores)** — Guarantees `~1e-6` bit-level closeness to CPU FP32, but caps GEMM throughput below Ada's 82.6 TFLOPS FP32 ceiling (~30–40 TFLOPS practical vs ~100+ TFLOPS TF32).
2. **TF32 Tensor-Core GEMM (`mma.m16n8k8`) + fusions + coalesced fbank + pinned I/O + CUDA Graphs (Chosen)** — Preserves full FP32 8-bit exponent (zero FP16 overflow risk) while unlocking 165 TFLOPS Tensor Cores on RTX 4090 (`sm_89` via `sm_86` cubin), paired with `64×64` small-tile / Split-K dispatch for short clips (`T = 151`), dedicated `N = 1` warp GEMVs, and `LUNATIC_VOICE_ID_FP32=1` fallback if real SpeechBrain parity requires FP32 on any layer.
3. **FP16 HMMA (`mma.m16n8k16.f16`) everywhere** — Highest theoretical TFLOPS (330 TFLOPS), but ECAPA-TDNN activations/BN scales can exceed FP16 precision and risk violating the `1e-4` / `0.99999` cross-backend enrollment parity requirement; only worth probing if TF32 leaves meaningful compute time on the table.

## 4. Verification & Benchmark Plan

- **Unit & concurrency tests:** thread-safety concurrent `embed_16k` test (spawning parallel threads against one `Arc<EcapaCuda>`), `vi_im2col_reflect` fused-add + `vi_fbank_db` coalesced + `vi_gemv` + `vi_gemm_tf32` parity against CPU `EcapaTdnn` on synthetic tiny checkpoint and real `speechbrain/spkrec-ecapa-voxceleb` export.
- **RTX 4090 benchmarks (before vs after on identical rented GPU):**
  - `perf_voice_id --profile` at `1.5 s`, `5 s`, `15 s`, `30 s`, `45 s` (stage breakdown + wall latency + RTFx).
  - Real SpeechBrain golden parity (`--parity`).
  - End-to-end diarized speaker attribution (`lunatic-local diarize --format json --speaker-model ...`) on multi-speaker audio (Nemotron-3-Diarization + `EcapaCuda` `voice_id_ms`).
- Update `docs/BENCHMARKS.md` (§7b RTX 4090 + Voice ID section) and `recipes/voice-id/README.md`.

## 5. Measured RTX 4090 Outcomes

Measured on `1× NVIDIA GeForce RTX 4090` (`sm_89` running `sm_86` cubin, `0` `ptxas` stack spills across `sm_86`/`sm_120a`/`sm_121a`):
- **Stage breakthroughs (1.5 s / 30 s):** `fc` `0.909 → 0.013 ms` (70×), `se` `0.536 → 0.036 ms` (15×), `fbank` @ 30 s `2.403 → 0.303 ms` (7.9×), `asp` `1.488/2.084 → 0.167/0.407 ms` (5–9×, `-108.5 MiB` VRAM via ASP global-context factorization), `res2net` `1.587/1.712 → 0.442/0.616 ms` (3–3.6×), `tdnn1+tdnn2` `1.015/2.092 → 0.286/0.996 ms` (2.1–3.5×), `mfa` `0.508/2.385 → 0.161/1.328 ms` (1.8–3.2×).
- **End-to-end (`perf_voice_id`, median of 7 after 2 warmups):** `1.5 s` `6.3 → 1.2 ms` (`1,286× RT`), `5 s` `6.8 → 1.8 ms` (`2,776× RT`), `15 s` `9.4 → 3.3 ms` (`4,545× RT`), `30 s` `13.5 → 4.9 ms` (`4.09 ms` GPU, `6,070× RT`, `3,770×` CPU), `45 s` `26.2 → 9.9 ms` (`4,533× RT`).
- **Diarized 7-speaker attribution (`97.6 s` demo):** `voice_id_ms` `53.0 → 16.8–18.0 ms` (`3.0×`, all 7 speakers `cosine >= 0.99999978` vs FP32); concurrent 8-thread HTTP `/v1/audio/embeddings`: `301.2 req/s`, `max_diff = 0.0`.
