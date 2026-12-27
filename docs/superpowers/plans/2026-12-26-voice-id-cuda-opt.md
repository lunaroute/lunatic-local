# Voice ID (`EcapaCuda`) CUDA Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Optimize `cuda::EcapaCuda` (Voice ID & diarized speaker attribution) for RTX 4090 (`sm_89` via `sm_86` cubin) via coalesced fbank, kernel fusions, TF32 Tensor-Core GEMMs with small-tile/GEMV paths, pinned I/O, CUDA Graph capture, and thread-safe interior locking, achieving 5–10× lower latency while preserving `cosine > 0.99999` CPU/SpeechBrain parity.

**Architecture:** Serialize per-instance device scratch, pinned host staging (`HostMappedBuffer`), and an LRU `HashMap<usize, GraphExec>` inside `Mutex<EcapaRunState>` on `EcapaCuda`. Replace the 150-launch 1-stage FP32 SIMT path in `voice_id_ops.cu` with a coalesced channel-major fbank frontend, fused `im2col + add`, fused `GEMM/GEMV + bias + ReLU + BN + Tanh` (TF32 `mma.m16n8k8` `64×64`/`128×128` + `N=1` warp GEMV + FP32 SIMT fallback), and per-`T` CUDA Graph capture for the ECAPA network forward pass.

**Tech Stack:** Rust (`cuda`, `lunatic-asr`, `cli`), CUDA driver API (`cuGraph*`, `HostMappedBuffer`, `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`, `cp.async`), `vastai` CLI (rented RTX 4090).

**Spec:** `docs/superpowers/specs/2026-12-26-voice-id-cuda-opt-design.md`

## Global Constraints

- Worktree / branch: `.worktrees/feat-voice-id-cuda-opt` on branch `feat/voice-id-cuda-opt`.
- Cross-backend parity: GPU vs CPU `cosine > 0.99999`, `max_abs < 1e-3` (and SpeechBrain golden fixture `cosine >= 0.99999`, `max_abs <= 1e-4`); `model_key` unchanged.
- `0` `ptxas` stack spills across `sm_86`, `sm_120a`, and `sm_121a`.
- `EcapaCuda` public `&self` methods remain `Send + Sync` and race-free under concurrent HTTP threads.
- Keep `LUNATIC_VOICE_ID_FP32=1` (FP32 SIMT GEMM) and `LUNATIC_VOICE_ID_NO_GRAPH=1` A/B toggles for profiling/debugging.

## Review Focus

- **Concurrent HTTP safety (`voice_http.rs`):** Multiple threads calling `EcapaCuda::embed_16k(&self)` simultaneously must serialize cleanly via `Mutex<EcapaRunState>` and return bit-identical embeddings with zero scratch corruption (pinned in Task 2).
- **Short & non-aligned clip dimensions (`T` not multiple of 8/64/128, `K` not multiple of 8, `C` tiny test checkpoint vs 1024/1536 real checkpoint):** TF32 `64×64`/`128×128` GEMMs, fused `im2col`, and `vi_gemv` must handle arbitrary `M, N, K` without out-of-bounds reads/writes (pinned in Tasks 2, 3).
- **TF32 precision vs SpeechBrain parity:** TF32 rounds mantissa to 10 bits; verify real `speechbrain/spkrec-ecapa-voxceleb` parity (`cosine > 0.99999`, `max_abs < 1e-4`) on RTX 4090 and fall back to selective FP32 if needed (pinned in Task 4).
- **CUDA Graph capture LRU eviction & tap mode:** `forward_fbank_taps` (debug taps) must bypass graph capture; the LRU `HashMap<usize, GraphExec>` must cap entries (e.g. 16) so arbitrary variable-length HTTP traffic never leaks GPU graph memory (pinned in Task 3).
- **Non-CUDA builds (`--features cpu` / macOS Metal):** `perf_voice_id --profile` and `lunatic-asr` must compile cleanly without `--features cuda` (pinned in Task 1).

## File Structure

- `crates/cuda/src/voice_id.rs`: `EcapaStageProfile`, `EcapaRunState` (`Mutex`, pinned `HostMappedBuffer` PCM/emb, LRU `GraphExec` cache), fused launches, `profile_16k`.
- `crates/cuda/cu/voice_id_ops.cu`: coalesced `vi_fbank_db` + channel-major `vi_fbank_norm`, fused `vi_im2col_reflect` (+ optional residual add), `vi_gemv` (`N=1` warp GEMV + fused ReLU/BN), `vi_gemm_tf32_64x64` / `vi_gemm_tf32_128x128` + fused `vi_gemm` FP32 fallback (all with fused `bias + ReLU + BN + Tanh` epilogue).
- `crates/cuda/tests/voice_id_cuda.rs`: tiny-checkpoint + real-checkpoint parity, concurrent multi-thread safety test, and stage profiling test.
- `crates/cli/src/bin/perf_voice_id.rs`: `--profile` flag printing per-stage GPU timings when running on CUDA.
- `docs/BENCHMARKS.md`, `recipes/voice-id/README.md`: RTX 4090 baseline vs optimized Voice ID + diarized attribution tables.

---

### Task 1: Baseline Profiling Harness (`--profile`) & RTX 4090 Setup

**Files:**
- Modify: `crates/cuda/src/voice_id.rs`
- Modify: `crates/cli/src/bin/perf_voice_id.rs`
- Modify: `crates/lunatic-asr/src/voice_id/mod.rs`

**Interfaces:**
- Produces:
  - `pub struct EcapaProfile { pub h2d_ms: f64, pub fbank_ms: f64, pub block0_ms: f64, pub se_tdnn1_ms: f64, pub res2net_ms: f64, pub se_tdnn2_ms: f64, pub se_gate_ms: f64, pub mfa_ms: f64, pub asp_ms: f64, pub fc_fin_ms: f64, pub d2h_ms: f64, pub total_ms: f64, pub frames: usize }`
  - `EcapaCuda::profile_16k(&self, pcm_16k: &[f32]) -> Result<EcapaProfile>`
  - `SpeakerEmbeddingEngine::profile_16k(&self, pcm_16k: &[f32]) -> Result<Option<cuda::EcapaProfile>>` (returns `Ok(None)` on CPU / non-CUDA builds)
  - `perf_voice_id --profile` CLI switch

- [ ] **Step 1: Add `EcapaProfile`, `EcapaCuda::profile_16k`, and `perf_voice_id --profile`**

Implement CUDA `Event`-based stage timing on `EcapaCuda` (measuring H2D, fbank, block0, SE tdnn1, Res2Net, SE tdnn2, SE gate, MFA, ASP, FC+finalize, D2H), forward via `SpeakerEmbeddingEngine::profile_16k` (gated on `#[cfg(feature = "cuda")]`), and print the stage table in `perf_voice_id --profile`.

- [ ] **Step 2: Verify compile on both CUDA (`sm_86,sm_120a,sm_121a`) and CPU-only builds**

Run:
- `cargo check --locked --no-default-features --features cpu -p lunatic-local --bin perf_voice_id`
- `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p cuda -p lunatic-local --bin perf_voice_id`
Expected: clean compile on both.

- [ ] **Step 3: Rent RTX 4090 (`vastai`, labeled `vid-c2-4090`), upload baseline binaries, export `speechbrain/spkrec-ecapa-voxceleb` + golden fixture, and record baseline RTX 4090 numbers**

Record baseline `perf_voice_id --profile` at `1.5 s`, `5 s`, `15 s`, `30 s`, `45 s`, golden parity, and diarized speaker attribution (`Nemotron-3-Diarization` + `EcapaCuda`).

- [ ] **Step 4: Commit profiling harness**

```bash
git add crates/cuda/src/voice_id.rs crates/lunatic-asr/src/voice_id/mod.rs crates/cli/src/bin/perf_voice_id.rs
git commit -m "feat(voice-id): add per-stage CUDA profiler and perf_voice_id --profile"
```

---

### Task 2: Thread-Safe `Mutex` + Pinned I/O + Coalesced Fbank + Kernel Fusions + `N=1` Warp GEMV

**Files:**
- Modify: `crates/cuda/cu/voice_id_ops.cu`
- Modify: `crates/cuda/src/voice_id.rs`
- Modify: `crates/cuda/tests/voice_id_cuda.rs`

**Interfaces:**
- Consumes: `HostMappedBuffer`, `copy_uva_async` from `crates/cuda/src/runtime.rs`.
- Produces:
  - `Mutex<EcapaRunState>` inside `EcapaCuda` (holding `pcm_host`, `emb_host`, and serializing scratch access).
  - Coalesced `[n_fft, n_bins_padded]` `cos`/`sin` fbank tables + direct channel-major `[n_mels, T]` `vi_fbank_norm` (preserving `[T, n_mels]` option for `extract_fbank`).
  - Fused `vi_im2col_reflect` (optional second input `b2` summed during reflect gather).
  - Fused `bias + ReLU + BN + Tanh` epilogue on `vi_gemm` and new `vi_gemv` (`N=1` warp-per-row GEMV).
  - Direct Res2Net output into `r2[s]` (zero `copy_dtod_async`, zero `res_out`/`res_sum` copies).
  - Concurrent thread-safety test `ecapa_cuda_concurrent_threads_match_serial` in `crates/cuda/tests/voice_id_cuda.rs`.

- [ ] **Step 1: Write concurrent safety test + kernel parity test in `crates/cuda/tests/voice_id_cuda.rs`**

Add `ecapa_cuda_concurrent_threads_match_serial`: spawns 4 threads embedding 4 distinct synthetic clips concurrently on one `Arc<EcapaCuda>`, asserting each thread matches its serial baseline (`max_abs == 0.0` or `< 1e-6`).

- [ ] **Step 2: Implement coalesced fbank, fused kernels, `vi_gemv`, and `Mutex<EcapaRunState>` + pinned staging**

Update `voice_id_ops.cu` and `voice_id.rs`. Verify `0` `ptxas` stack spills on `sm_86`, `sm_120a`, and `sm_121a`.

- [ ] **Step 3: Build, push to RTX 4090, verify parity + concurrency test + measure Phase A speedup**

Run `voice_id_cuda` (tiny + concurrent + real checkpoint) and `perf_voice_id --profile` on the rented RTX 4090.

- [ ] **Step 4: Commit**

```bash
git add crates/cuda/cu/voice_id_ops.cu crates/cuda/src/voice_id.rs crates/cuda/tests/voice_id_cuda.rs
git commit -m "perf(voice-id): fuse ECAPA epilogues/Res2Net, coalesce fbank, add GEMV and thread-safe pinned I/O"
```

---

### Task 3: TF32 Tensor-Core GEMM (`64×64` + `128×128` + Split-K) & LRU CUDA Graph Capture

**Files:**
- Modify: `crates/cuda/cu/voice_id_ops.cu`
- Modify: `crates/cuda/src/voice_id.rs`
- Modify: `crates/cuda/tests/voice_id_cuda.rs`

**Interfaces:**
- Consumes: fused epilogue ABI (`b4 = bn_scale`, `b5 = bn_shift`, `a3 = flags`) from Task 2; `Graph` / `GraphExec` from `crates/cuda/src/runtime.rs`.
- Produces:
  - `vi_gemm_tf32_64x64` (`BM=64, BN=64, BK=16`, `mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32`, 4 warps = 128 threads, arbitrary `M, N, K` tail handling, fused `bias + ReLU + BN + Tanh` epilogue).
  - `vi_gemm_tf32_128x128` (`BM=128, BN=128, BK=16`, 8 warps = 256 threads, double-buffered SMEM, fused epilogue).
  - `LUNATIC_VOICE_ID_FP32=1` override selecting FP32 SIMT `vi_gemm` and `LUNATIC_VOICE_ID_NO_GRAPH=1` disabling graph capture.
  - Bounded LRU CUDA Graph cache (`cap = 16`) in `EcapaRunState` keyed by `t` for `forward_fbank_device(t)` (bypassed when `taps.is_some()` or profiling).
  - Pure unit test `graph_lru_evicts_oldest_when_at_cap` in `crates/cuda/src/voice_id.rs`.

- [ ] **Step 1: Write unit test for LRU graph cache eviction in `crates/cuda/src/voice_id.rs` (RED)**

Test that inserting 17 distinct frame counts into the `cap = 16` LRU cache evicts the least-recently-used key while touching an older key keeps it resident.

- [ ] **Step 2: Implement TF32 Tensor-Core GEMM kernels (`64×64` + `128×128`), adaptive tile selection, and LRU CUDA Graph capture**

Verify `0` `ptxas` stack spills across `sm_86`, `sm_120a`, and `sm_121a`. Verify pure unit tests pass locally.

- [ ] **Step 3: Build, push to RTX 4090, verify SpeechBrain golden parity + full real-checkpoint parity + A/B TF32 vs FP32 & Graph vs No-Graph**

Check exact `cosine` and `max_abs` against CPU `EcapaTdnn` AND upstream SpeechBrain golden `norm_emb.npy` (`cosine >= 0.99999`, `max_abs <= 1e-4`). If TF32 violates the golden threshold on any layer (e.g. `block0` or `asp`), switch that layer to FP32 SIMT and re-verify!

- [ ] **Step 4: Commit**

```bash
git add crates/cuda/cu/voice_id_ops.cu crates/cuda/src/voice_id.rs crates/cuda/tests/voice_id_cuda.rs
git commit -m "perf(voice-id): add TF32 Tensor-Core GEMMs and LRU CUDA Graph capture for EcapaCuda"
```

---

### Task 4: End-to-End RTX 4090 Benchmarks (Standalone + Diarized Attribution) & Docs

**Files:**
- Modify: `docs/BENCHMARKS.md`
- Modify: `recipes/voice-id/README.md`
- Modify: `docs/superpowers/specs/2026-12-26-voice-id-cuda-opt-design.md`

- [ ] **Step 1: Run complete RTX 4090 benchmark suite**

Measure on the rented RTX 4090 (5 runs after 2 warmups, medians):
- `perf_voice_id --profile` at `1.5 s`, `5 s`, `15 s`, `30 s`, `45 s` (baseline vs optimized, TF32 vs `LUNATIC_VOICE_ID_FP32=1`, Graph vs `LUNATIC_VOICE_ID_NO_GRAPH=1`).
- Golden SpeechBrain parity (`--parity`).
- End-to-end diarized speaker attribution (`lunatic-local diarize --format json --speaker-model ...`) on multi-speaker audio (comparing `voice_id_ms` baseline vs optimized alongside Nemotron-3-Diarization).
- Standalone HTTP throughput (`serve <spk_dir>` concurrent `/v1/audio/embeddings` smoke check).

- [ ] **Step 2: Update `docs/BENCHMARKS.md`, `recipes/voice-id/README.md`, and spec with exact measured RTX 4090 numbers, then commit**

```bash
git add docs/BENCHMARKS.md recipes/voice-id/README.md docs/superpowers/specs/2026-12-26-voice-id-cuda-opt-design.md
git commit -m "docs: record RTX 4090 Voice ID CUDA optimization benchmarks and parity"
```

Note: Keep the rented RTX 4090 instance (`vid-c2-4090`) alive if proceeding immediately into Project 2 (`feat/caramel2-cuda`); destroy it immediately if stopping after Project 1.
