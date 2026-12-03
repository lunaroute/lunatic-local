# Inkling 2 Mini `sm_120a` Siphon-Beating Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Optimize `lunatic-local`'s `sm_120a` CUDA decode, speculative loop, MoE prefill, and GQA FP8 FlashAttention to surpass `siphon-engine` on RTX 5090 across `tg128` (`>490 tok/s`), `pp4096` (`>18.5K tok/s`), and `128K` prefill (`>15.4K tok/s`) with lossless greedy speculative parity and `PPL <= 3.42`.

**Architecture:** Introduce `CudaOpts` defaulting to row-wise `FP8 E4M3` for `q_all_pack`, `unembed_w`, and `MtpCuda` projections plus `FP8` global KV while keeping `W_o` in `BF16`. Replace strided `W8A16` loads with coalesced `uint4`/`cp.async` kernels and an `sm_120a` `QMMA.SF.16832` `128x128` prefill GEMM, fuse `propose + verify` + async `commit` into CUDA Graphs, stage 64 routed tokens in shared memory for MoE prefill, and share staged KV tiles across `3:1` GQA heads (`12` warps/CTA) with `>16K` `QMMA.SF.16832` FP8 global FlashAttention.

**Tech Stack:** Rust (`2021`), CUDA `13.1` (`nvcc`, PTX `sm_120a` + `CUDA_EXTRA_ARCH=sm_75` portable fallback), `cudarc` (`dynamic-loading`), `cuBLAS`.

**Spec:** `docs/superpowers/specs/2026-12-02-inkling2-sm120-siphon-opt-design.md`

## Global Constraints

- Compile all CUDA changes cleanly for both `CUDA_SM=sm_120a` and `CUDA_EXTRA_ARCH=sm_75` using `NVCC=/usr/local/cuda-13.1/bin/nvcc` and `--no-default-features --features cuda` locally.
- Keep `W_o` (`attn.wo_ud.weight`) in `BF16` by default; quantize `q_all_pack`, `unembed_w`, and `MtpCuda` projections to row-wise `FP8 E4M3` (`amax / 448` F32 row scale) by default (`--bf16` / `INK_BF16=1` restores BF16; `--kv-bf16` / `INK_KV_BF16=1` restores BF16 global KV).
- Preserve bit-exact greedy speculative parity (`bs = 8` DSpark == `m = 1`) when both runners share the same `CudaOpts`, and `PPL <= 3.42` + `512K` NIAH `PASS=true` on RTX 5090.
- Git commits on `sb1` must pass `-c user.name="Eran Sandler" -c user.email="eran@sandler.co.il"`.
- Vast.ai safety: never touch any of the existing ~27 instances; label the single test RTX 5090 `--label lunatic-local-rtx5090-opt` and destroy ONLY its specific new contract ID immediately after benchmarking.

## Review Focus

1. Non-multiple-of-128 `K`/`N` or unaligned `M` (`K = 64, 192`, `M = 1, 7, 8, 69`, `N = 24, 150`) in `LinearWeight::Fp8` GEMV/GEMM must never read/write out-of-bounds or corrupt tail elements (tested in Task 2).
2. Row slicing `LinearWeight::Fp8` `q_all_pack` during modulated loop passes (`same_qkv_src == false`) must advance `codes` by `row0 * cols` bytes and `scales` by `row0 * 4` bytes (tested in Task 1).
3. Multi-request `reset()` -> `prefill()` -> `generate_stream()` reuse with cached `graph_spec_round` and `graph_commit[0..8]` must keep `d_pos` and `d_mtp_pos` aligned across turns (tested in Task 3).
4. `12`-warp `3:1` GQA prefill FlashAttention must guard `n_heads == n_kv_heads * 3` (falling back for `group != 3`) and mask tail queries (`tokens = 72`) across SWA ring wrap and `FP8` FA2 (tested in Task 4).
5. `perf_inkling --verify-parity` must pass identical `CudaOpts` (`with_mtp(false)`) to the plain `m = 1` reference runner so default Fast-FP8 parity checks compare identical weights and KV formats (tested in Task 1).

---

### Task 1: `CudaOpts` Fast-Default Profile, `LinearWeightRef` Row Slicing, & CLI Flags (`--bf16`, `--kv-bf16`)

**Files:**
- Modify: `crates/cuda/src/weights.rs`
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/src/lib.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/lib.rs`
- Modify: `crates/cli/src/main.rs`
- Modify: `crates/cli/src/bin/perf_inkling.rs`
- Modify: `crates/cuda/tests/runner_parity.rs`
- Modify: `crates/cuda/tests/mtp_spec.rs`

**Interfaces:**
- Produces in `crates/cuda/src/weights.rs`:
  - `pub enum LinearWeightRef<'a> { Bf16 { ptr: u64 }, Fp8 { codes_ptr: u64, scales_ptr: u64 } }`
  - `LinearWeight::as_ref(&self) -> LinearWeightRef<'_>`
  - `LinearWeight::slice_rows(&self, row0: usize, cols: usize) -> LinearWeightRef<'_>` (`Bf16` adds `(row0 * cols * 2) as u64`; `Fp8` adds `(row0 * cols) as u64` to `codes` and `(row0 * 4) as u64` to `scales`)
  - `LinearWeightRef::{gemm_bf16, gemm_f32, gemm_softcap_f32}`
  - `DevLayerWeights::q_all_pack: LinearWeight`, `wk_row_offset: usize`, `wv_row_offset: usize` (replaces `wk_offset_bytes` / `wv_offset_bytes`); `InklingWeights::load(ctx, stream, kernels, st, cfg, quant, fp8_dense_in: bool) -> Result<Self>`
- Produces in `crates/cuda/src/runner.rs` (re-exported in `crates/cuda/src/lib.rs`):
  - `#[derive(Clone, Copy, Debug, PartialEq, Eq)] pub struct CudaOpts { pub load_mtp: bool, pub fp8_dense_in: bool, pub fp8_unembed: bool, pub fp8_mtp: bool, pub kv_fp8: bool, pub fp8_prefill_attn_auto: bool }`
  - `CudaOpts::fast(load_mtp: bool) -> Self` (all `fp8_*` & `kv_fp8` = `true`, honoring `INK_BF16=1` -> sets `fp8_dense_in/fp8_unembed/fp8_mtp/fp8_prefill_attn_auto = false`, and `INK_KV_BF16=1` -> sets `kv_fp8 = false`)
  - `CudaOpts::bf16(load_mtp: bool) -> Self` (all `fp8_*` & `kv_fp8` = `false`)
  - `CudaOpts::with_mtp(self, load_mtp: bool) -> Self`
  - `InklingCuda::open_with_cuda_opts(ckpt_dir: &Path, ctx_len: usize, chunk: usize, opts: CudaOpts) -> Result<Self>` (`InklingCuda::open` delegates to `CudaOpts::fast(load_mtp)`; keep `open_with_fp8` / `open_with_opts` thin wrappers with `fp8_dense_in: false` so existing strict-BF16 tests keep exact behavior)
  - `InklingCuda::opts(&self) -> CudaOpts`

- [ ] **Step 1: Write failing tests in `crates/cuda/tests/runner_parity.rs`, `crates/cuda/tests/mtp_spec.rs`, `crates/cli/src/lib.rs`, and `crates/cli/src/bin/perf_inkling.rs`**

Add:
- `crates/cuda/tests/runner_parity.rs`: update `toy_looped_prefill_decode_and_swa_wrap_match_cpu_oracle` to open strict BF16 via `InklingCuda::open_with_cuda_opts(dir.path(), 128, 16, cuda::CudaOpts::bf16(false))`, and add `fast_default_profile_looped_swa_and_modulated_qpack_slices_match_oracle` asserting `InklingCuda::open(dir.path(), 128, 16, false)` has `gpu.opts().fp8_dense_in && gpu.opts().fp8_unembed && gpu.kv_fp8()` and achieves `cos > 0.975 && max_diff < 0.75` across looped modulated passes (`pos = 69..76`).
- `crates/cuda/tests/mtp_spec.rs`: add `fast_default_profile_speculative_bs8_is_bit_exact_with_plain_m1` opening both `plain` (`InklingCuda::open(dir.path(), 256, 32, false)`) and `spec` (`InklingCuda::open(dir.path(), 256, 32, true)`) on a looped toy checkpoint + MTP and asserting `got_spec == got_plain` over 40 generated tokens.
- `crates/cli/src/lib.rs`: test `parse_positional` with `--bf16` and `--kv-bf16` boolean flags.
- `crates/cli/src/bin/perf_inkling.rs`: update `open_plain_for_parity(model_dir, ctx, chunk, opts: cuda::CudaOpts)` to call `opts.with_mtp(false)` and assert `plain.opts() == opts.with_mtp(false)`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda -p lunatic-local --test runner_parity --test mtp_spec`
Expected: FAIL to compile (`CudaOpts` and `open_with_cuda_opts` missing).

- [ ] **Step 3: Implement `LinearWeightRef`, `CudaOpts`, `q_all_pack` FP8 quantization, and `--bf16` / `--kv-bf16` CLI wiring**

In `weights.rs`, implement `LinearWeightRef<'a>` + `slice_rows(row0, cols)` and quantize `q_all_pack` via `LinearWeight::from_bf16_maybe_fp8(..., full_pack_rows, h, fp8_dense_in)` while keeping `wo: DeviceBuffer` in BF16. In `runner.rs:run_layer_gpu`, replace the 1 or 3 `blas.gemm_bf16_to_bf16(..., lw.q_all_pack...)` calls with `lw.q_all_pack.as_ref().gemm_bf16(...)` and `lw.q_all_pack.slice_rows(lw.wk_row_offset, h).gemm_bf16(...)` / `slice_rows(lw.wv_row_offset, h).gemm_bf16(...)`. Wire `--bf16` and `--kv-bf16` through `serve::Engine::open_with_cuda_opts`, `crates/cli/src/main.rs`, and `crates/cli/src/bin/perf_inkling.rs`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda -p serve -p lunatic-local`
Expected: PASS (0 failures).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/weights.rs crates/cuda/src/runner.rs crates/cuda/src/lib.rs crates/serve/src/lib.rs crates/cli/src/lib.rs crates/cli/src/main.rs crates/cli/src/bin/perf_inkling.rs crates/cuda/tests/runner_parity.rs crates/cuda/tests/mtp_spec.rs
git -c user.name="Eran Sandler" -c user.email="eran@sandler.co.il" commit -m "feat(cuda): default to fast FP8 input/unembed/MTP/KV profile with BF16 Wo"
```

---

### Task 2: Coalesced `W8A16` Decode GEMV/GEMM & `sm_120a` `QMMA.SF.16832` Prefill GEMM

**Files:**
- Modify: `crates/cuda/cu/inkling2_common.cuh`
- Modify: `crates/cuda/cu/inkling2_mtp.cu`
- Modify: `crates/cuda/src/params.rs`
- Modify: `crates/cuda/src/weights.rs`
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/src/mtp.rs`
- Modify: `crates/cuda/tests/kernels_smoke.rs`

**Interfaces:**
- Consumes: `LinearWeightRef` from Task 1; `ink2_mxfp8_quant_x` (`Ink2MoeMxfp8Args`) in `inkling2_moe_sm120.cu`.
- Produces in `crates/cuda/cu/inkling2_common.cuh` & `crates/cuda/src/params.rs`:
  - `pub struct Ink2Fp8TcGemmArgs { pub x_q: DPtr, pub x_scale: DPtr, pub w_codes: DPtr, pub w_scales: DPtr, pub out: DPtr, pub m: i32, pub n: i32, pub k: i32, pub mode: i32, pub softcap: f32, pub unpadded_n: i32, pub _pad: i32 }` (`sizeof == 64`, asserted in C++ and Rust)
- Produces in `crates/cuda/cu/inkling2_mtp.cu`:
  - `LF_KERNEL(ink2_w8a16_gemv_m1, Ink2W8A16GemmArgs)`: `grid = [ceil(N / 4), 1, 1], block = [128, 1, 1]` (4 warps, 1 row/warp). Stages `x_bf16[0..K]` in shared memory (in `2048`-element tiles so arbitrary `K` fits in `4 KiB` smem), loads `w_codes` via `uint4` (`16` `E4M3` bytes/lane = `512B` contiguous/warp) with scalar tail for `K % 16 != 0`, widens via `ink2_e4m3x2_to_f16x2`, sums in `F32`, multiplies `w_scales[n]`, writes via `ink2_w8a16_write_elem`.
  - Upgraded `LF_KERNEL(ink2_w8a16_gemm_m16, Ink2W8A16GemmArgs)`: `2 <= M <= 16`, `N_TILE = 16, K_TILE = 128`, `block = [128, 1, 1]`, double-buffered `s_w[2][16][136]` (`uint8_t`) + `s_x[2][16][136]` (`__half`) loaded via coalesced 16-byte `cp.async.cg` (`8` threads × `16B` = `128B` per row when `(K & 15) == 0`, clean scalar fallback when `(K & 15) != 0`), register-unpacked via `ink2_e4m3x2_to_f16x2` into `ink2_mma_f16_m16n8k16`.
  - `LF_KERNEL(ink2_fp8_tc_gemm_128x128, Ink2Fp8TcGemmArgs)`: `grid = [ceil(N / 128), ceil(M / 128), 1], block = [256, 1, 1]` (`8` warps arranged `4 × 2`, each warp computing `32 × 64` via `QMMA.SF.16832` `m16n8k32` `e4m3 × e4m3`, `BK = 64` staged in `s_w[128][64]` + `s_x[128][64]` + `s_xs[128][2]` via `16B` `cp.async.cg`, `sfa = 0x7Fu` = `1.0`, `sfb = s_xs`, multiplying `w_scales[n]` in `F32` epilogue).
- Produces in `crates/cuda/src/weights.rs`:
  - Optional MXFP8 scratch slice `(x_q_ptr: u64, x_scale_ptr: u64)` passed into `LinearWeightRef::gemm_bf16_ex` / `gemm_softcap_f32_ex` from `runner.rs` (`Scratch.d_xq`, `Scratch.d_xs`) so when `M >= 64 && K.is_multiple_of(64)` it launches `ink2_mxfp8_quant_x` + `ink2_fp8_tc_gemm_128x128`, otherwise `ink2_w8a16_gemv_m1` (`M == 1`), `ink2_w8a16_gemm_m16` (`2 <= M <= 16`), or `ink2_w8a16_gemm_m64`.

- [ ] **Step 1: Write failing kernel parity tests in `crates/cuda/tests/kernels_smoke.rs`**

Add `w8a16_gemv_m16_and_fp8_tc_128x128_match_cpu_reference` in `crates/cuda/tests/kernels_smoke.rs` verifying:
- Entrypoints `ink2_w8a16_gemv_m1`, `ink2_w8a16_gemm_m16`, and `ink2_fp8_tc_gemm_128x128` exist in `cuda::CUBINS`.
- On GPU: test `(M, N, K)` across `(1, 150, 256)`, `(1, 24, 64)`, `(7, 150, 192)`, `(8, 150, 256)`, and `(69, 150, 192)` (`ink2_mxfp8_quant_x` + `ink2_fp8_tc_gemm_128x128`) for `mode = 0` (BF16), `mode = 1` (F32), and `mode = 2` (softcap + `unpadded_n = 140` `-INFINITY` tail), asserting `cos > 0.998` vs CPU reference and exact `-INFINITY` at `col >= 140`.

- [ ] **Step 2: Run test to verify it fails**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda --test kernels_smoke w8a16_gemv_m16_and_fp8_tc_128x128`
Expected: FAIL (`ink2_w8a16_gemv_m1` / `ink2_fp8_tc_gemm_128x128` missing).

- [ ] **Step 3: Implement `ink2_w8a16_gemv_m1`, `cp.async` `ink2_w8a16_gemm_m16`, and `ink2_fp8_tc_gemm_128x128` + `LinearWeightRef` dispatch**

Share `ink2_mma_mxfp8_m16n8k32` in `inkling2_common.cuh` (moved from `inkling2_moe_sm120.cu` so `inkling2_mtp.cu` and `inkling2_attn.cu` both call the single definition with its `LF_ARCH >= 1200` PTX + `LF_ARCH < 1200` warp-shuffle mirror). Implement the three kernels in `inkling2_mtp.cu` and wire `(self.scratch.d_xq.ptr(), self.scratch.d_xs.ptr())` in `runner.rs` for `q_all_pack` and `unembed_w`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda`
Expected: PASS (all `kernels_smoke`, `runner_parity`, `mtp_spec` green).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/inkling2_common.cuh crates/cuda/cu/inkling2_moe_sm120.cu crates/cuda/cu/inkling2_mtp.cu crates/cuda/src/params.rs crates/cuda/src/weights.rs crates/cuda/src/runner.rs crates/cuda/src/mtp.rs crates/cuda/tests/kernels_smoke.rs
git -c user.name="Eran Sandler" -c user.email="eran@sandler.co.il" commit -m "perf(cuda): add coalesced W8A16 decode GEMV/GEMM and sm_120a FP8 TC prefill GEMM"
```

---

### Task 3: Fully Graphed Speculative Round (`graph_spec_round` + Async `graph_commit[0..8]`)

**Files:**
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/src/mtp.rs`
- Modify: `crates/cuda/tests/mtp_spec.rs`

**Interfaces:**
- Consumes: `SingleSlot`, `MtpCuda::propose_device_body`, `MtpCuda::commit_taps`.
- Produces in `crates/cuda/src/runner.rs` & `crates/cuda/src/mtp.rs`:
  - `SingleSlot`: `d_round_in: DeviceBuffer` (`[3] i32` = `[anchor_tok, pos, mtp_pos]`; `d_draft_toks[0]` initialized from `d_round_in[0]` or `d_pos`/`d_mtp_pos` aliased inside `d_round_in`), `d_round_out: DeviceBuffer` (`[16] i32` = `[draft_toks[0..8], argmax_ids[0..8]]`), `spec_round_warmed: bool`, `graph_spec_round: Option<GraphExec>`, `commit_warmed: [bool; 8]`, `graph_commit: [Option<GraphExec>; 8]`.
  - `MtpCuda::commit_taps_device_body(&self, slot: &SingleSlot, taps: &[DeviceBuffer], n_rows: usize, use_pos_ptr: bool, stream: &Stream, blas: &Blas, kernels: &Kernels) -> Result<()>` (uses `pos_ptr: slot.d_mtp_pos.ptr()` when `use_pos_ptr` is `true`, updating `slot.mtp_len += n_rows` on host in `commit_taps` / `commit_verify_round`).
  - `InklingCuda::spec_round_device_body(&self, bs: usize) -> Result<()>` (`mtp.propose_device_body` + `verify_bs8_device_body` writing `argmax_ids` directly to `d_round_out[bs..2*bs]` while `d_draft_toks` aliases `d_round_out[0..bs]`).
  - `InklingCuda::commit_verify_round(&mut self, committed: usize) -> Result<()>`: when `1 <= committed <= 8` and `mtp` local window `>= committed`, warms once then captures/launches `slot.graph_commit[committed - 1]` asynchronously on `self.stream` (zero `stream.synchronize()`).

- [ ] **Step 1: Write failing multi-turn graphed speculative + reset parity test in `crates/cuda/tests/mtp_spec.rs`**

Add `graphed_spec_round_and_commit_survive_multi_turn_reset_and_partial_rollback` in `crates/cuda/tests/mtp_spec.rs`:
- Run 3 consecutive `generate_stream` calls separated by `spec.reset()?` with different prompt lengths (`19`, `37`, `53` tokens) and `max_new = 36` (enough rounds to warm + capture + replay `graph_spec_round` and multiple `graph_commit[k]` buckets), plus `perturb_mtp_for_test` on turn 2 to exercise `k = 0..7` accept lengths, asserting exact token-by-token equality against `plain` (`m = 1`) on every turn.

- [ ] **Step 2: Run test and inspect baseline**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda --test mtp_spec`
Expected: Confirm test compiles (add assertion on `spec.spec_graph_captured_for_test()` returning `(bool, usize)` = `(graph_spec_round.is_some(), graph_commit.iter().flatten().count())` so Step 2 FAILS until `graph_spec_round` + `graph_commit` exist).

- [ ] **Step 3: Implement `graph_spec_round`, contiguous 12B HtoD / 64B DtoH buffers, and async `graph_commit[0..8]`**

Alias `d_pos` (`offset 0`), `d_mtp_pos` (`offset 4`) in a 16-byte `d_state_i32` buffer and alias `d_draft_toks` (`offset 0`, `bs * 4` bytes) + `d_argmax_ids` (`offset bs * 4`, `max_logit_rows * 4` bytes) in one contiguous `d_round_io` buffer so `generate_stream` performs 1 async HtoD (`[pos, mtp_pos]` + `anchor`), 1 `graph_spec_round` launch, 1 `stream.synchronize()`, 1 `64B` DtoH read, and 1 async `graph_commit[emitted - 1]` launch. Ensure `reset()` zeros `d_state_i32` without invalidating graphs.

- [ ] **Step 4: Run tests to verify they pass**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda --test mtp_spec`
Expected: PASS with `spec_graph_captured_for_test().0 == true` and `>= 1` captured commit graph.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/runner.rs crates/cuda/src/mtp.rs crates/cuda/tests/mtp_spec.rs
git -c user.name="Eran Sandler" -c user.email="eran@sandler.co.il" commit -m "perf(cuda): fuse propose+verify into single CUDA graph with async graphed commit"
```

---

### Task 4: 64-Token Smem-Staged `sm_120a` MoE & `12`-Warp `3:1` GQA `FP8` Tensor-Core FlashAttention

**Files:**
- Modify: `crates/cuda/cu/inkling2_moe_sm120.cu`
- Modify: `crates/cuda/cu/inkling2_attn.cu`
- Modify: `crates/cuda/src/runner.rs`
- Modify: `crates/cuda/tests/kernels_smoke.rs`
- Modify: `crates/cuda/tests/runner_parity.rs`

**Interfaces:**
- Consumes: `ink2_mma_mxfp8_m16n8k32` in `inkling2_common.cuh` (from Task 2).
- Produces in `crates/cuda/cu/inkling2_moe_sm120.cu`:
  - Prefill branch (`a.tokens > 16`) in `ink2_nvfp4_w13_swiglu`, `ink2_nvfp4_w2`, `ink2_mxfp8_w13_swiglu`, and `ink2_mxfp8_w2` upgraded to `chunk_shift = 6` (`64` routed tokens/CTA, `n_sb <= 8`), cooperatively staging each `64`-byte `K`-slice (`2 × k64` for NVFP4, `2 × k32` for MXFP8) into `__shared__ __align__(16) uint8_t s_bq[64][64]` + `__shared__ uint32_t s_bs[64][2]` via 16-byte loads (`2` `uint4`/thread when row bytes `% 64 == 0`, clean fallback for tiny `K < 128` toy tests) and reading `rb[2]` + `sfb` from shared memory across all 4 warps.
- Produces in `crates/cuda/cu/inkling2_attn.cu` & `crates/cuda/src/runner.rs`:
  - `ink2_gqa_prefill_tc`: upgraded to `3:1` GQA shared-KV mode when `(a._pad & 4) != 0` (`grid = [ceil(tokens / 64), n_kv_heads, 1], block = [384, 1, 1]` = `12` warps: `q_sub = wid / 3` in `0..3`, `qh = wid % 3` in `0..2`, `head = kh * 3 + qh`), keeping the 4-warp `block = [128, 1, 1]` path when `(a._pad & 4) == 0` (`group != 3`). Also enables `cp.async` staging on `kv_fp8` (`8B` / `16B` loads unpacked to `s_k`/`s_v`) for `<= 16K` keys.
  - `LF_KERNEL(ink2_gqa_prefill_fp8_tc, Ink2GqaArgs)`: `grid = [ceil(tokens / 64), n_kv_heads, 1], block = [384, 1, 1]` (`12` warps, `3:1` GQA). Quantizes each warp's 16 queries to `MXFP8` (`qf_fp8[4][4]` + `q_sfa[4]`), stages `32 × 128` `E4M3` `K` & `V` tiles (`4 KiB` each via `cp.async`) + transposed `s_vt[128][32]` (`4 KiB`), computes `S = Q K^T` via `ink2_mma_mxfp8_m16n8k32` (`sfb = 0x7Bu` = `1/16`), applies causal mask + `rel_proj` + online softmax, quantizes `P * 256.0f` to `E4M3` (`sfa = 0x77u` = `1/256`), and accumulates `O += P V` via `ink2_mma_mxfp8_m16n8k32` (`sfb = 0x7Au` = `1/32`), finishing with `sink_raw` + `gate_raw` sigmoid.
  - `runner.rs` dispatches `ink2_gqa_prefill_fp8_tc` when `opts.fp8_prefill_attn_auto && !is_local && vslot.cache_mode == 2 && group == 3 && t_cfg.d_rel <= 16 && n_rows >= 64 && (start_pos + n_rows > 16_384 || env_flag("INK_FORCE_FP8_FA"))`.

- [ ] **Step 1: Write failing tests in `crates/cuda/tests/kernels_smoke.rs` and `crates/cuda/tests/runner_parity.rs`**

Add:
- `crates/cuda/tests/kernels_smoke.rs`: assert `ink2_gqa_prefill_fp8_tc` is in `cuda::CUBINS`, and add `moe_64tok_staged_prefill_matches_decode_path` running `tokens = 96` (`total_pairs = 768`, >64 tokens/expert) on both NVFP4 (`K = 128, inter = 128`) and MXFP8 (`K = 128, inter = 128`) against `tokens = 1` per-token execution (`cos > 0.9999`).
- `crates/cuda/tests/runner_parity.rs`: add `gqa_g3_12warp_bf16_and_forced_fp8_fa2_match_cpu_oracle` on the `group = 3` (`n_heads = 6, n_kv_heads = 2, head_dim = 128, d_rel = 16`) toy checkpoint with `prompt_len = 144, chunk = 72` (non-multiple of 64, crossing `sliding_window = 64`), asserting both `INK_FORCE_FP8_FA=0` (`12`-warp BF16 FA2) and `INK_FORCE_FP8_FA=1` (`12`-warp FP8 `QMMA.SF.16832` FA2) match `CpuInkling2` with `cos > 0.985`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda -p cuda --test kernels_smoke --test runner_parity`
Expected: FAIL (`ink2_gqa_prefill_fp8_tc` missing).

- [ ] **Step 3: Implement 64-token staged MoE prefill, `12`-warp `3:1` GQA BF16 FA2, and `ink2_gqa_prefill_fp8_tc`**

Update `inkling2_moe_sm120.cu` (`chunk_shift = 6` when `a.tokens > 16 && K >= 128`), `inkling2_attn.cu` (`12`-warp `3:1` GQA `ink2_gqa_prefill_tc` + `ink2_gqa_prefill_fp8_tc`), and `runner.rs` dispatch.

- [ ] **Step 4: Run full local CUDA & workspace test suite**

Run: `NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75 cargo test --no-default-features --features cuda --workspace --exclude vk --exclude kernels`
Expected: PASS (all unit, oracle, runner parity, and speculative parity tests green on `sm_75`).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/inkling2_moe_sm120.cu crates/cuda/cu/inkling2_attn.cu crates/cuda/src/runner.rs crates/cuda/tests/kernels_smoke.rs crates/cuda/tests/runner_parity.rs
git -c user.name="Eran Sandler" -c user.email="eran@sandler.co.il" commit -m "perf(cuda): add 64-tok smem MoE prefill and 12-warp 3:1 GQA FP8 FlashAttention"
```

---

### Task 5: RTX 5090 (`sm_120a`) Benchmarks, Accuracy Gates, & Documentation Update

**Files:**
- Modify: `README.md`
- Modify: `recipes/inkling-2-mini/inkling-2-mini-rtx5090.md`

**Interfaces:**
- Consumes: optimized `lunatic-local` & `perf_inkling` binaries built in `nvidia/cuda:13.1.2-devel-ubuntu22.04` (`CUDA_SM=sm_120a`).
- Produces: verified RTX 5090 benchmark numbers (`tg128`, `pp512`, `pp4096`, `128K` prefill, `PPL`, `verify-parity`, `512K` NIAH) recorded in `README.md` and `recipes/inkling-2-mini/inkling-2-mini-rtx5090.md`.

- [ ] **Step 1: Build release `perf_inkling` & `lunatic-local` (`sm_120a` + Vulkan) locally in Docker**

Run inside `nvidia/cuda:13.1.2-devel-ubuntu22.04` (`CUDA_SM=sm_120a cargo build --release -p lunatic-local --bins`) so the rented RTX 5090 spends zero minutes compiling Rust/CUDA.

- [ ] **Step 2: Rent one US high-TDP (`575W` if available, else record exact `nvidia-smi -q -d POWER` cap) RTX 5090 on Vast.ai (`--label lunatic-local-rtx5090-opt`)**

Check `~/.local/bin/vastai show instances` count before creating, rent 1 instance with `--label lunatic-local-rtx5090-opt`, download `thinkingmachines/Inkling-2-Mini` via `hf download`, and upload `perf_inkling` + `lunatic-local` + `README.md`.

- [ ] **Step 3: Run RTX 5090 accuracy & throughput gates (`sm_120a`)**

Execute on the rented RTX 5090:
1. `nvidia-smi --query-gpu=name,power.limit,clocks.max.sm,clocks.max.mem --format=csv`
2. `./perf_inkling --model /models/Inkling-2-Mini --verify-parity` -> must print `mismatches=0` (`PASS`)
3. `./perf_inkling --model /models/Inkling-2-Mini --ppl README.md` (and `--bf16 --kv-bf16` reference) -> must satisfy `PPL <= 3.42`
4. `./perf_inkling --model /models/Inkling-2-Mini --iters 128` (`tg128` default Fast profile vs `--bf16 --kv-bf16` `v0.1.0`-equivalent baseline on the exact same GPU/power cap!)
5. `./perf_inkling --model /models/Inkling-2-Mini --pp 512` and `--pp 4096`
6. `128K` (`131,072` tok) prefill benchmark (`--ctx 135168 --pp 131072`) and `512K` (`--ctx 524288 --niah 520000`) recall check (`739184` `PASS=true`).

- [ ] **Step 4: Immediately destroy ONLY the newly rented Vast.ai instance and verify instance count**

Run `yes | ~/.local/bin/vastai destroy instance <NEW_CONTRACT_ID>` and confirm `~/.local/bin/vastai show instances` shows `<NEW_CONTRACT_ID>` gone and all pre-existing instances untouched.

- [ ] **Step 5: Update `README.md` & `recipes/inkling-2-mini/inkling-2-mini-rtx5090.md` with measured RTX 5090 results and commit**

```bash
git add README.md recipes/inkling-2-mini/inkling-2-mini-rtx5090.md
git -c user.name="Eran Sandler" -c user.email="eran@sandler.co.il" commit -m "docs: update RTX 5090 Inkling 2 Mini benchmarks and FP8 default flags"
```
