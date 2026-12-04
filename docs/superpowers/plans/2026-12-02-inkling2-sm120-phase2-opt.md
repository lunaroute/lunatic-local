# Inkling 2 Mini `sm_120a` Phase 2 Kernel Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Push `lunatic-local` on RTX 5090 (`sm_120a`) from `436.5` to `485–535+ tok/s` (`tg128`), `16,901` to `19,000+ tok/s` (`pp4096`), and `11,752` to `14,000+ tok/s` (`128K` prefill) via load-time MoE MMA repacking, `cp.async` `BF16` `W_o` kernels, fused controller epilogue + audited PDL, and `KT = 64` `FP8` FlashAttention.

**Architecture:** Repack NVFP4 and MXFP8 expert codes and scales at load time into warp-coalesced MMA tiles (`0` extra VRAM), add a `cp.async` `BF16` `M <= 16` GEMV/GEMM path for `W_o`, fuse `ctrl_up + rms_norm_batched3` into one register-resident kernel while enabling `pdl: true` on the 5-stage MoE chain, and widen `ink2_gqa_prefill_fp8_tc` to double-buffered `KT = 64` key tiles inside `< 48 KiB` static shared memory.

**Tech Stack:** Rust (`2021`), CUDA `13.1` (`nvcc`, `CUDA_SM=sm_120a` + `CUDA_EXTRA_ARCH=sm_75`), `compute-sanitizer --tool racecheck`, `cudarc`, `cuBLAS`.

**Spec:** `docs/superpowers/specs/2026-12-02-inkling2-sm120-phase2-opt-design.md`

## Global Constraints

- Compile cleanly for both `CUDA_SM=sm_120a` and `CUDA_EXTRA_ARCH=sm_75` using `NVCC=/usr/local/cuda-13.1/bin/nvcc`.
- Zero shared-memory `WAR`/`RAW`/`WAW` hazards under `/usr/local/cuda-13.1/bin/compute-sanitizer --tool racecheck --error-exitcode=1`.
- Zero extra steady-state VRAM from MoE repacking; keep `W_o` in exact `BF16`; preserve lossless `bs=8 == m=1` parity, `PPL <= 3.42` (`<= 3.60` on 790-line `README.md`), and `512K` NIAH `PASS=true`.
- Git commits must use `-c user.name="Eran Sandler" -c user.email="eran@sandler.co.il"`.
- Vast.ai safety: rent only a native Linux (`.02`/`.05`/`.07` driver, never `.09` WSL2) US 575W RTX 5090 with `--label lunatic-local-rtx5090-opt2` and destroy ONLY its specific new contract ID immediately after benchmarking.

## Review Focus

1. Every 2-stage shared-memory loop (`ink2_bf16_gemm_m16` for `n_steps >= 3` and `KT = 64` `ink2_gqa_prefill_fp8_tc` for `n_tiles >= 3`) must include a trailing `__syncthreads()` and pass `compute-sanitizer --tool racecheck` with `0 hazards` (Tasks 2 & 4).
2. MoE load-time repacking must check shape alignment (`rows % 16 == 0`, NVFP4 `row_bytes % 32 == 0 && scale_cols % 4 == 0`, MXFP8 `row_bytes % 64 == 0 && scale_cols % 2 == 0`) and pass `repacked` via `_pad & 1` so un-repacked callers remain valid (Task 1).
3. Fused `ink2_ctrl_up_rmsnorm_batched` must guard `hidden <= 4096` (`16` half-warps × `16` regs) and fall back cleanly when `hidden > 4096` (Task 3).
4. Every kernel launched with `pdl: true` must call `lf_pdl_wait()` before reading upstream global memory and `lf_pdl_launch()` on every return path so CUDA Graphs and downstream kernels never deadlock or read stale state (Task 3).
5. `KT = 64` `ink2_gqa_prefill_fp8_tc` can span up to `63 + 63 + 1 = 127` relative distances per tile, so `s_rp4` must hold `128` entries (`s_rp4[128][2]`) with `d_base = max(0, q_pos_min - (k0 + 63))` while total static shared memory stays `<= 48,128 B` (Task 4).

---

### Task 1: Load-Time Pre-Swizzled MoE Weights & Scales (`NVFP4` & `MXFP8`)

**Files:**
- Modify: `crates/cuda/cu/inkling2_moe_sm120.cu`
- Modify: `crates/cuda/src/weights.rs`
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/tests/kernels_smoke.rs`

**Interfaces:**
- Produces in `crates/cuda/cu/inkling2_moe_sm120.cu` (using existing `Ink2MoeRepackArgs { src, dst, n_experts, rows, row_bytes, _pad }`):
  - `LF_KERNEL(ink2_repack_moe_codes_mma, Ink2MoeRepackArgs)`: `grid = [(rows / 16) * (row_bytes / 32), n_experts, 1], block = [32, 1, 1]`. Lane `lane` (`g = lane >> 2`, `t0 = lane & 3`) packs `{row[m+g, ks*32+t0*4], row[m+g+8, ks*32+t0*4], row[m+g, ks*32+16+t0*4], row[m+g+8, ks*32+16+t0*4]}` (`4 × uint32_t`) into `((uint4*)dst)[((eid * (rows/16) + mt16) * (row_bytes/32) + ks) * 32 + lane]`.
  - `LF_KERNEL(ink2_repack_nvfp4_scales_mma, Ink2MoeRepackArgs)`: `grid = [(rows / 16) * (row_bytes / 4), n_experts, 1], block = [32, 1, 1]`. Threads `tid < 16` copy `uint32_t` from `(eid, mt16 * 16 + tid, ks * 4)` into `((uint32_t*)dst)[((eid * (rows/16) + mt16) * (row_bytes/4) + ks) * 16 + tid]`.
  - `LF_KERNEL(ink2_repack_mxfp8_scales_mma, Ink2MoeRepackArgs)`: `grid = [(rows / 16) * (row_bytes / 2), n_experts, 1], block = [32, 1, 1]`. Threads `tid < 16` copy `uint16_t` (`2` adjacent `ks` scale bytes) from `(eid, mt16 * 16 + tid, kp * 2)` into `((uint16_t*)dst)[((eid * (rows/16) + mt16) * (row_bytes/2) + kp) * 16 + tid]`.
  - In `ink2_nvfp4_w13_swiglu`, `ink2_nvfp4_w2`, `ink2_mxfp8_w13_swiglu`, and `ink2_mxfp8_w2`: when `(a._pad & 1) != 0`, load `ra[0..3]` via one `uint4` load (`((const uint4*)w_exp)[((m_tile >> 4) * k_steps + ks) * 32 + lane]`) and `sfa` from the contiguous repacked scale tile (`m_sf = ((lane & 1) << 3) | g`), across all three branches (`n_sb <= 1`, `stage64`, and fallback `n_sb <= 4`).
- Produces in `crates/cuda/src/weights.rs` & `crates/cuda/src/runner.rs`:
  - `DevExperts::Nvfp4 { ..., repacked: bool }` and `DevExperts::Mxfp8 { ..., repacked: bool }`, repacked on GPU during `InklingWeights::load` (dropping raw buffers per matrix so peak VRAM overhead is one matrix). `runner.rs` passes `_pad: i32::from(*repacked)`.

- [ ] **Step 1: Write failing MoE repack bit-identity test in `crates/cuda/tests/kernels_smoke.rs`**

Add `moe_repacked_mma_layout_is_bit_exact_for_decode_and_prefill` testing `ink2_repack_moe_codes_mma`, `ink2_repack_nvfp4_scales_mma`, and `ink2_repack_mxfp8_scales_mma` across `tokens = 1, 8, 220` (`_pad = 1` vs `_pad = 0`), asserting bit-for-bit `assert_eq!` on `d_out` for both NVFP4 and MXFP8.

- [ ] **Step 2: Run test to verify it fails**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda --test kernels_smoke moe_repacked_mma_layout`
Expected: FAIL (`missing CUDA kernel ink2_repack_moe_codes_mma`).

- [ ] **Step 3: Implement the 3 repack kernels, `(a._pad & 1)` coalesced MMA loads in all 4 MoE kernels, and load-time repacking in `weights.rs` + `runner.rs`**

- [ ] **Step 4: Run tests + `compute-sanitizer --tool racecheck` to verify they pass**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda` and `/usr/local/cuda-13.1/bin/compute-sanitizer --tool racecheck --error-exitcode=1 target/debug/deps/kernels_smoke-* moe_repacked_mma_layout`
Expected: PASS (`0 failures`, `0 hazards`).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/inkling2_moe_sm120.cu crates/cuda/src/weights.rs crates/cuda/src/runner.rs crates/cuda/tests/kernels_smoke.rs
git -c user.name="Eran Sandler" -c user.email="eran@sandler.co.il" commit -m "perf(cuda): pre-swizzle NVFP4 and MXFP8 MoE weights and scales into coalesced MMA tiles"
```

---

### Task 2: Coalesced `cp.async` `BF16` Small-`M` (`M <= 16`) Kernel for `W_o` & `LinearWeightRef` Alignment Guard

**Files:**
- Modify: `crates/cuda/cu/inkling2_mtp.cu`
- Modify: `crates/cuda/src/weights.rs`
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/src/mtp.rs`
- Modify: `crates/cuda/tests/kernels_smoke.rs`

**Interfaces:**
- Produces in `crates/cuda/cu/inkling2_mtp.cu` (reusing `Ink2W8A16GemmArgs` with `w_codes` holding `const bf16_t*` when `w_scales == nullptr`):
  - `LF_KERNEL(ink2_bf16_gemv_m1, Ink2W8A16GemmArgs)`: `grid = [ceil(N / 4), 1, 1], block = [128, 1, 1]`. Stages `x_bf16` in `2048`-element F32 shared tiles, loads `bf16` weights via `uint4` (`8` `bf16`/lane = `256` `bf16` = `512B` contiguous/warp) with scalar tail, writes via `ink2_w8a16_write_elem`.
  - `LF_KERNEL(ink2_bf16_gemm_m16, Ink2W8A16GemmArgs)`: `2 <= M <= 16`, `grid = [ceil(N / 16), 1, 1], block = [128, 1, 1]`, `N_TILE = 16, K_TILE = 64` (`16 × 64 × 2B = 2,048B = 1` `16B` `cp.async.cg` load/thread into `s_w[2][16][72]` `__half` + `s_x[2][16][72]` `__half`), `ink2_mma_f16_m16n8k16` (or `m16n8k16.f32.bf16.bf16.f32` directly on `bf16_t` so zero `bf16->f16` conversion is needed!), with trailing `__syncthreads()` at the end of `step` and general scalar fallback when `(K & 63) != 0` or unaligned.
- Produces in `crates/cuda/src/weights.rs`:
  - `pub fn launch_bf16_linear(blas: &Blas, kernels: &Kernels, stream: &Stream, x_ptr: u64, w_ptr: u64, out_ptr: u64, m: usize, n: usize, k: usize) -> Result<()>` (dispatches `ink2_bf16_gemv_m1` for `m == 1`, `ink2_bf16_gemm_m16` for `2 <= m <= 16`, and `blas.gemm_bf16_to_bf16` for `m > 16`; used by `LinearWeightRef::Bf16::gemm_bf16_ex` and `runner.rs` `lw.wo`).
  - Pointer alignment guard `(codes_ptr & 15) == 0 && (xq_ptr & 15) == 0 && (xs_ptr & 1) == 0` in `LinearWeightRef::launch_w8a16`.

- [ ] **Step 1: Write failing `BF16` GEMV/GEMM + alignment fallback test in `crates/cuda/tests/kernels_smoke.rs`**

Add `bf16_small_m_gemv_and_gemm_m16_match_cpu_and_pass_racecheck` testing `launch_bf16_linear` across `(M, N, K)` = `(1, 150, 256)`, `(1, 24, 64)`, `(8, 150, 192)` (`n_steps = 3`!), `(8, 150, 320)` (`n_steps = 5`!), and `(8, 24, 72)` (unaligned `K % 64 != 0` fallback), plus unaligned `xq_ptr + 2` fallback in `LinearWeightRef::gemm_bf16_ex`, asserting `cos > 0.9995`.

- [ ] **Step 2: Run test to verify it fails**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda --test kernels_smoke bf16_small_m`
Expected: FAIL (`launch_bf16_linear` missing).

- [ ] **Step 3: Implement `ink2_bf16_gemv_m1`, `ink2_bf16_gemm_m16` (using exact `bf16_t` `HMMA.16816.BF16`), `launch_bf16_linear`, `lw.wo` call site in `runner.rs`, and `weights.rs` alignment guard**

- [ ] **Step 4: Run tests + `compute-sanitizer --tool racecheck` to verify they pass**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda` and `/usr/local/cuda-13.1/bin/compute-sanitizer --tool racecheck --error-exitcode=1 target/debug/deps/kernels_smoke-* bf16_small_m`
Expected: PASS (`0 failures`, `0 hazards`).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/inkling2_mtp.cu crates/cuda/src/weights.rs crates/cuda/src/runner.rs crates/cuda/tests/kernels_smoke.rs
git -c user.name="Eran Sandler" -c user.email="eran@sandler.co.il" commit -m "perf(cuda): add coalesced cp.async BF16 small-M GEMV/GEMM for Wo"
```

---

### Task 3: Fused `ink2_ctrl_up_rmsnorm_batched` & Audited `PDL` (`pdl: true`)

**Files:**
- Modify: `crates/cuda/cu/inkling2_norm_res.cu`
- Modify: `crates/cuda/cu/inkling2_moe_sm120.cu`
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/tests/kernels_smoke.rs`

**Interfaces:**
- Produces in `crates/cuda/cu/inkling2_norm_res.cu`:
  - `LF_KERNEL(ink2_ctrl_up_rmsnorm_batched, Ink2CtrlBatchArgs)`: `grid = [tokens, 1, n_mods], block = [256, 1, 1]` (`16` half-warps of `16` threads, `hidden <= 4096`). Loads `s_lat[0..rank]` once per `(tok, mi)`, computes up to `16` columns per half-warp (`c = u * 16 + hw`, `u = 0..ceil(h/16)-1`) in registers `vals[16]` (broadcast from `sub == 0` or computed per thread? Computed by half-warp `hw` with `sub == 0` owning `c = u * 16 + hw` -> `16` columns per `u` across the `16` half-warps = `256` columns per `u`?? Wait: `16` half-warps × `1` col/half-warp = `16` cols per `u`, so `h = 2304` is `2304 / 16 = 144` `u`-steps — instead store `float s_mix[2304]` = **`9 KiB` shared memory** written by `sub == 0`, `__syncthreads()`, then all `256` threads reduce `sq` and write `lf_tobf(s_mix[c] * rstd * lf_bf(w[c]))` coalesced!! Supports up to `h <= 4096` = `16 KiB` smem with ZERO register array bloat!).
- Produces in `crates/cuda/cu/inkling2_moe_sm120.cu` & `crates/cuda/src/runner.rs`:
  - Add `lf_pdl_wait()` at entry (before `expert_offsets` read) and `lf_pdl_launch()` at exit of `ink2_nvfp4_w13_swiglu`, `ink2_nvfp4_w2`, `ink2_mxfp8_w13_swiglu`, and `ink2_mxfp8_w2`.
  - Add `InklingCuda::launch_pdl` setting `cfg.pdl = true` (honoring `!env_flag("INK_NO_PDL")`) and use it on the audited MoE + `ink2_moe_combine_sconv_2d` pipeline in `run_layer_gpu`.

- [ ] **Step 1: Write failing test for `ink2_ctrl_up_rmsnorm_batched` vs `ctrl_up + rms_norm_batched3` in `crates/cuda/tests/kernels_smoke.rs`**

Add `fused_ctrl_up_rmsnorm_matches_two_kernel_reference` testing `tokens = 8, hidden = 256, rank = 64, n_mods = 3` and asserting exact bit-for-bit `assert_eq!` on `norm_outs[0..3]` against `ink2_ctrl_up_batched` + `ink2_rms_norm_batched3`.

- [ ] **Step 2: Run test to verify it fails**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda --test kernels_smoke fused_ctrl_up_rmsnorm`
Expected: FAIL (`missing CUDA kernel ink2_ctrl_up_rmsnorm_batched`).

- [ ] **Step 3: Implement `ink2_ctrl_up_rmsnorm_batched`, MoE `lf_pdl_wait`/`lf_pdl_launch`, and `runner.rs` `launch_pdl` wiring**

- [ ] **Step 4: Run full `cuda` test suite + `racecheck` to verify green**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda` and `/usr/local/cuda-13.1/bin/compute-sanitizer --tool racecheck --error-exitcode=1 target/debug/deps/kernels_smoke-* fused_ctrl_up_rmsnorm`
Expected: PASS (`0 failures`, `0 hazards`).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/inkling2_norm_res.cu crates/cuda/cu/inkling2_moe_sm120.cu crates/cuda/src/runner.rs crates/cuda/tests/kernels_smoke.rs
git -c user.name="Eran Sandler" -c user.email="eran@sandler.co.il" commit -m "perf(cuda): fuse ctrl_up+rmsnorm epilogue and enable PDL on MoE pipeline"
```

---

### Task 4: Double-Buffered `KT = 64` Key Tiles in `ink2_gqa_prefill_fp8_tc`

**Files:**
- Modify: `crates/cuda/cu/inkling2_attn.cu`
- Modify: `crates/cuda/tests/runner_parity.rs`

**Interfaces:**
- Produces in `crates/cuda/cu/inkling2_attn.cu`:
  - Upgrade `ink2_gqa_prefill_fp8_tc` to `KT = 64` (`s_k[2][64][144]` = `18,432 B`, `s_v[2][64][128]` = `16,384 B`, `s_vt[128][72]` = `9,216 B`, `s_rp4[128][2]` = `4,096 B` -> total `48,128 B <= 49,152 B`):
    - Cooperative `stage_kv`: `512` `16B` loads (`for (int i = tid; i < 512; i += 384)`, `kr = i >> 3` in `0..63`, `c16 = (i & 7) * 16`).
    - `S = Q K^T`: `s[8][4]` (`8` `n8` key sub-tiles = `64` keys) accumulated over `ks = 0..3`.
    - `4x4` `__byte_perm` `V -> V^T` transpose over `512` tiles (`for (int idx = tid; idx < 512; idx += 384)`, `dim4 = (idx & 31) * 4`, `grp4 = (idx >> 5) * 4` in `0..60`, `k0_p = (grp4 & 48) + 2 * ((grp4 >> 2) & 3)`).
    - Single online-softmax rescale of `o[16][4]` per `64` keys, followed by `khalf = 0..1` (`2 × 32 = 64` keys) back-to-back `QMMA.SF.16832` `O += P V` with trailing `__syncthreads()`.

- [ ] **Step 1: Write failing `KT = 64` test in `crates/cuda/tests/runner_parity.rs` (`prompt_len = 220, chunk = 72`, `n_tiles >= 4` on `KT = 64`)**

Assert `cuda::runner::FP8_FA_KEY_TILE == 64` and expand `gqa_g3_12warp_bf16_and_forced_fp8_fa2_match_cpu_oracle` to `seq` length `222` (`prefill(&seq[..216])` in chunks of `72`, crossing `4` `KT = 64` tiles = `n_tiles >= 4` so 2-stage buffer reuse, partial tail tile, and `127`-span `s_rp4` are all exercised).

- [ ] **Step 2: Run test to verify it fails**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda --test runner_parity gqa_g3_12warp`
Expected: FAIL (`FP8_FA_KEY_TILE` missing).

- [ ] **Step 3: Implement `KT = 64` `ink2_gqa_prefill_fp8_tc` in `crates/cuda/cu/inkling2_attn.cu` and `pub const FP8_FA_KEY_TILE: usize = 64;` in `crates/cuda/src/runner.rs`**

- [ ] **Step 4: Verify `runner_parity` + `compute-sanitizer --tool racecheck` on `gqa_g3_12warp_bf16_and_forced_fp8_fa2_match_cpu_oracle`**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda --test runner_parity gqa_g3_12warp` and `/usr/local/cuda-13.1/bin/compute-sanitizer --tool racecheck --error-exitcode=1 target/debug/deps/runner_parity-* gqa_g3_12warp`
Expected: PASS (`cos > 0.98`, `0 hazards`).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/inkling2_attn.cu crates/cuda/tests/runner_parity.rs
git -c user.name="Eran Sandler" -c user.email="eran@sandler.co.il" commit -m "perf(cuda): widen sm_120a FP8 FlashAttention to double-buffered 64-key tiles"
```

---

### Task 5: RTX 5090 (`sm_120a`) Phase 2 Benchmarks, Accuracy Gates, & Docs Polish

**Files:**
- Modify: `README.md`
- Modify: `recipes/inkling-2-mini/inkling-2-mini-rtx5090.md`

- [ ] **Step 1: Build portable `glibc <= 2.35` `sm_120a` + Vulkan release archive in `nvidia/cuda:13.1.2-devel-ubuntu22.04`**

- [ ] **Step 2: Rent one native-Linux (`.02`/`.05`/`.07` driver) US 575W RTX 5090 on Vast.ai (`--label lunatic-local-rtx5090-opt2`), benchmark (`--verify-parity`, `--ppl`, `tg128`, `pp512`, `pp4096`, `128K` prefill, `512K` NIAH), and run a 5s `nsys` check**

- [ ] **Step 3: Immediately destroy ONLY the newly rented Vast.ai contract ID and confirm `0` test instances remain**

- [ ] **Step 4: Update `README.md` (including fixing the deferred `--ctx > 196608` prose + TDP header note) and `recipes/inkling-2-mini/inkling-2-mini-rtx5090.md`, run full local test suite, and commit**

```bash
git add README.md recipes/inkling-2-mini/inkling-2-mini-rtx5090.md
git -c user.name="Eran Sandler" -c user.email="eran@sandler.co.il" commit -m "docs: record Phase 2 RTX 5090 Inkling 2 Mini benchmarks and clarify FP8 KV defaults"
```
