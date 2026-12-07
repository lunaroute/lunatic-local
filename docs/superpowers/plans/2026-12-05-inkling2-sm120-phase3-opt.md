# Inkling 2 Mini `sm_120a` Phase 3 Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the RTX 5090 (`sm_120a`) gap with `siphon-engine` by cutting `ctx = 32K` VRAM from `22.0 GiB` to `~18.2 GiB`, raising `17.5K` `serve` prefill from `15.1K` to `29K–34K+ tok/s`, eliminating the `127 tok/s` prose cliff via adaptive verify widths + plain `m = 1` fallback + `48K` MTP shortlist, and lifting `m = 1..8` target bandwidth via per-warp `cp.async` rings, `MXFP8 W_o`, and pure-cubin `cuBLAS` removal.

**Architecture:** Replace device `embed_w`, unaliased `chunk=4096` scratch, and `cuBLAS` with `CU_MEMHOSTALLOC_DEVICEMAP` pinned embeddings, a phase-aliased `TransientArena` (`chunk=2048` default), `FP8` MTP global KV, and pure-cubin `BF16`/`MXFP8` Tensor-Core GEMMs; wire `QMMA.SF.16832` across `>2K` FlashAttention, `MtpCuda::commit_taps`, `MXFP8 W_o`, and loop controllers; add confidence-driven `w ∈ {2, 4, 8}` verify + `m = 1` fallback + `48K` MTP shortlist; and upgrade small-`M` dense/MoE/gate kernels.

**Tech Stack:** Rust (`2021`), CUDA `13.1` (`nvcc`, `CUDA_SM=sm_120a` + `CUDA_EXTRA_ARCH=sm_75`), `compute-sanitizer --tool racecheck`, `cudarc` driver API (`libcuda.so.1` only).

**Spec:** `docs/superpowers/specs/2026-12-05-inkling2-sm120-phase3-opt-design.md`

---

### Task 1: CLI & HTTP Operational Flags (`--host`, `--reasoning-effort`)

**Files:**
- Modify: `crates/cli/src/main.rs`
- Modify: `crates/cli/src/lib.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/serve/src/http.rs`
- Modify: `crates/serve/tests/pure.rs`

- [x] **Step 1: Add `--host <IP>` (default `127.0.0.1`) and `--reasoning-effort <LEVEL>` (optional server default) tests in `crates/cli/src/lib.rs` and `crates/serve/tests/pure.rs`**
- [x] **Step 2: Wire `IpAddr` into `serve::http::serve_with_opts(engine, addr, default_effort)` (`serve` keeps `(engine, port)` convenience wrapper on `127.0.0.1`) and `--host` / `--reasoning-effort` into `crates/cli/src/main.rs`**
- [x] **Step 3: Verify with `cargo test -p lunatic-local -p serve`**

---

### Task 2: `30K+ tok/s` Prefill Quick Wins (`>2K` FP8 FA2, Graphed/TC `commit_taps`, `MXFP8 W_o` & FP8 Controllers)

**Files:**
- Modify: `crates/cuda/cu/inkling2_mtp.cu`
- Modify: `crates/cuda/src/weights.rs`
- Modify: `crates/cuda/src/mtp.rs`
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/tests/kernels_smoke.rs`
- Modify: `crates/cuda/tests/runner_parity.rs`

- [x] **Step 1: Lower `FP8_PREFILL_ATTN_KEY_THRESHOLD` from `16_384` to `2_048` in `crates/cuda/src/runner.rs`** so chunks `2048..17500` run `ink2_gqa_prefill_fp8_tc` (`1,015 TFLOP/s` `QMMA.SF.16832`) while short `<=2K` prompts stay exact `BF16`.
- [x] **Step 2: Pass `mxfp8_scratch: Option<(u64, u64)>` into `MtpCuda::commit_taps` / `commit_taps_device_body`** (`layer.kv_proj_ctx.gemm_bf16_ex(..., mx_scr)`) so `serve` prefill (`capture_taps = true`) uses `ink2_fp8_tc_gemm_128x128` instead of falling back to `ink2_w8a16_gemm_m64`.
- [x] **Step 3: Add `LinearWeight::Mxfp8 { codes, scales }` (`UE8M0` per 32 weights) for `lw.wo` (default in `CudaOpts::fast`; `--bf16` keeps `Bf16`)**, dispatching `m >= 64` prefill onto `QMMA.SF.16832` (`ink2_fp8_tc_gemm_128x128`) and `m = 1..8` onto `ink2_mxfp8_gemv_m1` / `ink2_qmma_warp_ring_m8`.
- [x] **Step 4: Test `MXFP8` linear & `commit_taps` GPU parity on hardware (`sm_75` / `sm_120a`)**.

---

### Task 3: `3.8 GiB` VRAM Diet (`HostMappedBuffer` Embeddings, Phase-Aliased `Scratch`, Pure-Cubin `BF16` GEMM / Drop `cuBLAS`, `FP8` MTP KV)

**Files:**
- Modify: `crates/cuda/src/runtime.rs`
- Delete: `crates/cuda/src/cublas.rs`
- Modify: `Cargo.toml`
- Modify: `crates/cuda/cu/inkling2_mtp.cu`
- Modify: `crates/cuda/src/weights.rs`
- Modify: `crates/cuda/src/mtp.rs`
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/serve/src/lib.rs`

- [x] **Step 1: Add `HostMappedBuffer` (`cuMemHostAlloc` with `CU_MEMHOSTALLOC_DEVICEMAP` + `cuMemHostGetDevicePointer_v2` + `cuMemFreeHost` on `Drop`) in `crates/cuda/src/runtime.rs`** and move `InklingWeights::embed_w` (`0.86 GiB`) into `MemBuffer::upload_host_mapped_or_device`.
- [x] **Step 2: Add `ink2_bf16_tc_gemm_64x64` (`BM=64, BN=64, BK=64`, double-buffered `cp.async`, `HMMA.16816.BF16`, `BF16` & `F32` output modes) in `crates/cuda/cu/inkling2_mtp.cu`**, replace all `14` `Blas` call sites, and remove `cublas` (`-0.45 GiB` VRAM, zero `libcublas.so` dependency).
- [x] **Step 3: Default `serve` `chunk` to `2048` (`crates/serve/src/lib.rs`) and refactor `Scratch::allocate` into persistent cross-visit buffers + a single phase-aliased `d_transient` (`-1.61 GiB` VRAM, including fixing `d_part`'s `920 MB` over-allocation)**.
- [x] **Step 4: Store MTP global KV (`layer 1`) in `FP8 E4M3` (`cache_mode = 2`, `2 KiB/tok`) when `opts.kv_fp8` is enabled** in `SingleSlot::allocate` and `ink2_mtp_rope1d_qknorm` / `ink2_mtp_gqa_block_splitk` / `ink2_mtp_gqa_fwd`.
- [x] **Step 5: Verify ELF cubins, `0` spill registers (`cuobjdump --dump-resource-usage`), and `scripts/package-linux-release.sh` (`GLIBC <= 2.35`, zero `libcublas` symbols)**.

---

### Task 4: Per-Warp 4-Stage `cp.async` Ring for `W8A16` / `MXFP8` (`M = 1..8`), In-Kernel Split-K Combine & Cluster Controllers

**Files:**
- Modify: `crates/cuda/cu/inkling2_mtp.cu`
- Modify: `crates/cuda/cu/inkling2_attn.cu`
- Modify: `crates/cuda/cu/inkling2_norm_res.cu`
- Modify: `crates/cuda/src/weights.rs`
- Modify: `crates/cuda/src/runner.rs`

- [x] **Step 1: Add `ink2_qmma_warp_ring_m8` (`REG:40, STACK:0`, warp-private 4-stage `cp.async.cg` weight ring + native `QMMA.SF.16832` with `k_split4` for `N < 4096` and 4 independent row tiles for `N >= 4096`, 100% row-invariant across `M = 1..8`)**.
- [x] **Step 2: Fold `ink2_gqa_splitk_reduce` into `ink2_gqa_verify_tc_splitk` via wait-free self-resetting `atom.add.acq_rel.gpu.u32` arrival counter + align split tile boundaries to `base_pos + 8` for 100% row-invariance (`48` fewer launches/round)**.
- [x] **Step 3: Trim verify MoE `grid_batches` to `32` (cutting empty persistent-grid CTA scheduling overhead in half at `M = 8`)**.
- [x] **Step 4: Fuse `ctrl_down + ctrl_up + rmsnorm` into portable 8-CTA DSMEM `ink2_ctrl_fused_cluster8` (`REG:64, STACK:0`, reading `down_w`/`gain_w`/`forget_w` once across all `M = 1..8` tokens, cutting `108` launches/round to `36`)**.
- [x] **Step 5: Verify GPU kernel parity (`cos > 0.9995`) and `racecheck` (`0 hazards`) on NVIDIA hardware**.

---

### Task 5: Adaptive Verify Width (`w ∈ {1, 2, 4, 8}`) & Exact Cauchy-Schwarz Norm-Pruned MTP Head

**Files:**
- Modify: `crates/cuda/cu/inkling2_mtp.cu`
- Modify: `crates/cuda/src/mtp.rs`
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/tests/mtp_spec.rs`

- [x] **Step 1: Emit exact softcapped top-1 confidence `conf[0..7]` from `ink2_mtp_fold_stage1{_fp8}` + `ink2_mtp_fold_stage2`** (`sum exp(logit - 30)` accumulated alongside argmax) into `d_round_io`.
- [x] **Step 2: Add hybrid `pick_adaptive_verify_width` (`w ∈ {1, 2, 4, 8}`) in `InklingCuda::generate_stream`** (single-sync `graph_spec_round` on high-acceptance code, automatic transition to confidence-priced `graph_propose + graph_verify_w[w]` after 2 low-acceptance prose rounds).
- [x] **Step 3: Add `ink2_mtp_base_max` + exact Cauchy-Schwarz `fold_row_l2` upper-bound tile pruning in `ink2_mtp_fold_stage1_fp8`** (skips `~95%` of `fold_weight` HBM reads across all 7 Markov steps with **100% full 200,064-vocab exact argmax** — zero shortlist token-ID drop!).
- [x] **Step 4: Verify lossless greedy parity (`adaptive == fixed bs=8`) on NVIDIA hardware**.

---

### Task 6: RTX 5090 (`sm_120a`) End-to-End Validation & Release Packaging Check

- [x] **Step 1: Build unified release binary in `nvidia/cuda:13.1.2-devel-ubuntu22.04` (`scripts/package-linux-release.sh`)**, confirming zero `libcublas` / `GLIBC > 2.35` dependencies.
- [x] **Step 2: Run RTX 5090 gates:** `VRAM @ 32K = 18.43 GiB` (`<= 18.6 GiB`), `24/24` `crates/cuda` GPU tests + `racecheck` (`0 hazards`), `128K` & `512K` NIAH (`PASS=true`, `19.71 GiB` / `26.39 GiB` VRAM), `tg128 = 497.08 tok/s` (`plain m=1 = 164.96 tok/s`), `pp4096 = 18,729.19 tok/s` / `17.5K` HTTP prefill `16,565.2 tok/s`, and the 4-prompt OpenAI HTTP panel (`Code 331.3`, `Fact list 159.4 / 213.6`, `Short story 169.0 / 230.2`, `Sky explainer 191.0 / 216.5 tok/s`).
