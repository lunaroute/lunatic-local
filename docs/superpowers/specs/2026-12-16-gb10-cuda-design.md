# NVIDIA DGX Spark (`GB10`, `sm_121a`, ARM64) CUDA Bring-Up, Optimization & PR 46 Head-to-Head Design

**Date:** 2026-12-16  
**Branch / Worktree:** `feat/gb10-cuda` at `.worktrees/feat-gb10-cuda` (based on `origin/main` `593eca6`, `v0.4.11`)  
**Target Hardware:** NVIDIA GB10 Grace Blackwell Superchip (`aarch64-unknown-linux-gnu`, integrated `sm_121a` / Compute Capability `12.1`, 48 SMs, ~122–128 GB unified LPDDR5x @ ~273 GB/s, CUDA 13.0+)  
**Test Host:** Live Vast.ai `1× GB10` ARM64 instance (`gpu_name=GB10`, CUDA 13.0+, 300 GB disk), destroyed immediately after benchmark & parity collection.

---

## 1. Intent & Why

`lunatic-local` `v0.4.11` ships native zero-`cuBLAS`/zero-`NCCL` CUDA kernels tuned for discrete x86_64 GPUs (`sm_120a` RTX 5090 / 5060 Ti and `sm_86` RTX 3090 / A6000), but cannot currently build or run cleanly on **NVIDIA DGX Spark (`GB10`)**:

1. **Architecture & binary selection (`sm_121a` vs `sm_121`):** `crates/cuda/build.rs` defaults to `sm_120a` + `sm_86`, while `crates/cuda/src/runtime.rs` maps compute capability `(12, 1)` to `Sm::Other(121)` (`"sm_121"`), missing the architecture-accelerated `"sm_121a"` target required by Blackwell block-scaled `FP4`/`FP8` MMA instructions. It also requests 96 KiB dynamic shared memory on `q4_gdn_prefill_chunk32`, which uses only static shared memory.
2. **Integrated 128 GB shared-memory budgeting:** On GB10's unified LPDDR5x memory, `cuMemGetInfo` reports `MemFree` without counting reclaimable Linux file cache (`MemAvailable`), causing `Qwen4Cuda` and `MultiSlotPool` to clamp 32K+ context requests down to tiny capacities right after reading multi-gigabyte checkpoints from disk.
3. **Bandwidth-bound 48-SM integrated Blackwell profile:** At ~273 GB/s unified memory bandwidth and 48 SMs (vs 1,792 GB/s and 170 SMs on RTX 5090), time per committed token depends critically on lossless speculative verification (matching target decode arithmetic so draft acceptance does not collapse), compact draft vocabularies, low-overhead draft/sparse-indexer attention, and multi-turn prompt-prefix reuse.
4. **Clean engineering baseline vs PR 46:** PR 46 (`65c5d34`) explored GB10 alongside RTX PRO 6000, CUDA vision/MP4 video, and unrelated Vulkan fixes across 79 files. Building a clean, minimal, text-only GB10 CUDA branch from `v0.4.11` and benchmarking it head-to-head against PR 46 on the exact same GB10 machine lets us validate every optimization from first principles and port only changes that fix a real divergence or win measurable `tok/s`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Stage 1 — Clean GB10 (`sm_121a`) Bring-Up & Kernel Verification:**
   - Add `Sm::Sm121a` (`(12, 1)` -> `"sm_121a"`) in `crates/cuda/src/runtime.rs` and auto-select single-target `sm_121a` on `aarch64-linux` in `crates/cuda/build.rs` (keeping `x86_64` dual-target `sm_120a,sm_86`), plus `CUDA_ARCHS: sm_120a,sm_86,sm_121a` compile coverage in `.github/workflows/ci.yml`.
   - Fix `q4_gdn_prefill_chunk32` dynamic shared-memory opt-in in `runtime.rs`, add missing `lf_pdl_wait()` barriers on the four scalar GEMVs in `qsc_gemv.cu`, and add cgroup-v2-aware `MemAvailable` slot admission (`Context::memory_for_slots`) strictly gated on integrated `Sm121a` (`CU_DEVICE_ATTRIBUTE_INTEGRATED == 1`).
   - Update CUDA ELF cubin tests so single-target `sm_121a` builds validate `cuda::CUBIN_TABLES` cleanly, and pass the full `crates/cuda` unit and kernel test suite on live GB10 hardware.
2. **Stage 2 — Model Parity, Prefix Reuse & Throughput Across All 4 CUDA Families on GB10:**
   - **Qwen4 (`Qwen4-35B-A3B-NVFP4` + `DFlash2` HF & `qwen4exp` GGUF):** Guarantee greedy and seeded (`T > 0`) speculative verification parity with `M=1` decode (row-wise 2-split / tiled FP8 `hc_down`, stopping verification spans at the QSA dense/sparse boundary, unpooled `idx_k_tail` capacity across chunk appends, deterministic `ink2_sample_rows_f32` top-k tie-breaking, and `qwen4_qsa` decode indexer kernels), wire single-slot `Qwen4Cuda` prompt-prefix reuse into `serve`, and decouple verification buffer sizing from prefill chunk size.
   - **Inkling-2 (`Inkling-2-Mini` + `DSpark` & optional Inco `DFlash2`):** Fix pre-clip `q_scale`/`rel_scale` L2 clipping parity, align single-slot GQA-3 verification split boundaries with `M=1` decode, support native Inco `Inkling-2-Mini-DFlash2` block-8 drafting (with 61,440-row Markov shortlist prior, paired noncausal ring attention, and lazy multi-chunk prefix snapshots including draft KV rings), and preserve request-owned RNG seeds in `serve`.
   - **Qwen3.5 / Qwen3.6 MoE (`qwen35` & `qwen35moe` GGUF) and Flint (`flint` GGUF):** Support tied embeddings and routed `qwen35moe` experts (`QscMoeScratch` + `fl_moe_shexp_combine` shared gate) on CUDA, fix CUDA-graph sampled logits row selection, retain pre-tail interior prefix checkpoints for multi-turn chat reuse, and ensure consistent leading `<think>` reasoning separation across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`.
3. **Stage 3 — Head-to-Head Benchmark & Parity Comparison Against PR 46:**
   - Build both `feat/gb10-cuda` and `origin/pr-46` (`65c5d34`) on the same rented GB10 instance.
   - Run paired A/B benchmarks (cold prefill, greedy decode, seeded `T > 0` decode, multi-turn prefix-cached chat, and token-digest parity checks) across all four model families.
   - Port over any remaining GB10 optimization from PR 46 only if it fixes a verified token/state divergence or improves committed `tok/s`, record the side-by-side results in `docs/superpowers/specs/2026-12-16-gb10-cuda-benchmarks.md`, and destroy the Vast.ai instance.

### Non-Goals
- CUDA multimodal vision (`mmproj` / native ViT) or FFmpeg MP4 video decoding (defer to a dedicated multimodal PR).
- Unrelated Vulkan fixes (`crates/vk/*`, `crates/model/src/qwen4_gpu.rs`) or personal replay examples (`examples/cuda_replay.rs`).
- Multi-GPU `TP=2` benchmarks on GB10 (DGX Spark is a single integrated GB10 SoC; existing `TP=2` tests remain covered by synthetic parity tests).

### Anti-Goals
- Leaving PR 46 closed or modified — PR 46 stays open and untouched as our A/B reference.
- Merging unmeasured complexity: any kernel or heuristic that does not improve correctness or measured GB10 `tok/s` stays out.
- Polluting shared `crates/model` structs (such as `model::sample::SampleCfg`) with dead fields unused outside CUDA, or regressing `x86_64` (`sm_120a`, `sm_86`) and macOS Metal builds.

---

## 3. Constraints

- Zero `cuBLAS`, zero `NCCL`, zero CUDA Toolkit runtime linkage (`dlopen("libcuda.so.1")` only; `GLIBC <= 2.35` on `x86_64` release builds).
- `.github/workflows/release.yml` remains `CUDA_ARCHS: sm_120a,sm_86` for `x86_64-unknown-linux-gnu`; `.github/workflows/ci.yml` compiles `CUDA_ARCHS: sm_120a,sm_86,sm_121a`.
- Zero `ptxas` stack spills (`STACK:0, LOCAL:0`) on hot decode/verify kernels and `0` `compute-sanitizer` errors on new/modified GB10 kernels.
- Vast.ai GB10 rental must be torn down (`vastai destroy instance <id>`) as soon as verification and benchmark artifacts are retrieved.

---

## 4. Approaches Considered

1. **Approach 1 — Cherry-pick / trim PR 46 directly**  
   Fastest to assemble on paper, but inherits entangled RTX PRO 6000 / vision / `SampleCfg` churn without independent baseline-to-candidate attribution on GB10 silicon.
2. **Approach 2 — Clean `feat/gb10-cuda` branch off `v0.4.11` + live Vast.ai GB10 bring-up & head-to-head vs PR 46 *(Selected)***  
   Keeps the diff strictly focused on text-only CUDA + GB10 correctness and speed, fixes the `/v1/messages` reasoning split inconsistency cleanly, and uses live paired measurements against `origin/pr-46` on the same physical GB10 to prove nothing valuable was missed.
3. **Approach 3 — Full GB10 + CUDA Vision/Video rebuild**  
   Mixes two independent subsystems (ARM64 `sm_121a` inference port and multimodal encoder/FFmpeg pipeline), repeating the scope bloat of PR 46.

---

## 5. Decisions Locked In & Builder Latitude

### Locked In
- Work happens in `.worktrees/feat-gb10-cuda` on branch `feat/gb10-cuda` starting from `origin/main` (`593eca6`).
- PR 46 (`origin/pr-46`, `65c5d34`) is never modified or closed; it is checked out in a separate directory on the remote GB10 host solely for Stage 3 head-to-head benchmarking.
- Scope covers text-only CUDA across Qwen4 (+ DFlash2), Inkling-2 (+ DSpark & Inco DFlash2), Qwen3.5 / Qwen3.6 MoE, and Flint, plus consistent `<think>` reasoning separation across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`.
- Vast.ai GB10 instance (`$0.27–$0.40/hr`, ARM64 CUDA 13+, ~300 GB disk) is provisioned when hardware execution starts and destroyed at the end of Stage 3.

### Left to the Builder
- Exact Vast.ai offer selection among the live verified ARM64 GB10 offers (`63745291` preferred for 6.8 Gbps network + CUDA 13.3; fallback to fastest available verified `gpu_name=GB10` offer if taken) and container bootstrap commands.
- Internal helper decomposition within `crates/cuda` and `crates/serve`, provided public CLI flags stay backward-compatible and `crates/model` / `crates/vk` avoid unnecessary churn.
- Dropping or keeping individual micro-optimizations (e.g., draft shortlist table sizes, QSA decode grid caps, periodic record predictor) based on live Stage 2/3 A/B measurements on the rented GB10.
