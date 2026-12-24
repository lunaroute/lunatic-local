# GB10 Muse Glimmer Round 4 — Long-Context (`32K`–`1M`) Prefill & Decode Acceleration — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Accelerate Muse Glimmer 1.5 30B (`muse-glimmer`) long-context (`2K`–`1M`) prefill by `+25–40%` and long-context (`32K`–`1M`) decode/tree-verify attention bandwidth by `~2.5–3×` on NVIDIA DGX Spark (`GB10`, `sm_121a`) while keeping lossless `FP16` Global KV, `0` `ptxas` spills, and `24/24` quality.

**Architecture:** Replace `256-byte`-strided uncoalesced global reads in `gl_swiglu_quant_nvfp4_sm120` and `gl_postnorm_res_prenorm_nvfp4_sm120` with single-pass warp-coalesced loads + conflict-free SMEM `64`-elem block transpose (paired with coalesced `BF16` `base_mode == 0` `ffn_gu` output for `m >= 128` on `Sm::Sm121a`), widen Global NoPE FlashAttention-2 prefill from `8` to `16` query tokens/CTA (`gl_attn_prefill_tc_q256`, `256` queries, `-50%` Global KV sweeps) plus 2-stage `cp.async` `--kv-q8` prefill, and upgrade `!kv_q8` decode/verify attention (`gl_attn_gqa16_tc_part` & `gl_attn_gqa16_tc_part_m16`) to 2-stage `cp.async.cg` direct-`FP16` (`HMMA.16816.F16`) double-buffering with `pos0 >= 16384` `M = 1` `split_k = 48` dual-graph co-residency.

**Tech Stack:** Rust (`edition = 2021`), zero-`cuBLAS` CUDA Driver API (`dlopen("libcuda.so.1")`), `nvcc` `sm_121a` / `sm_120a` / `sm_86` cubins (`crates/cuda`).

**Spec:** `docs/superpowers/specs/2026-12-24-gb10-glimmer-longctx-design.md`

## Global Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` linkage (`dlopen("libcuda.so.1")` only).
- `0` `ptxas` stack/register spills (`0 bytes stack frame, 0 spill stores, 0 spill loads`) across **all** `.cu` entry kernels on `-arch=sm_121a`.
- `PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` must compile cleanly (note: `-arch=sm_86` limits static `__shared__` per kernel to `<= 49,152` B unless the `> 48 KiB` allocation is guarded by `#if LF_ARCH >= 1200` and registered in `crates/cuda/src/runtime.rs` `needs_100k_smem`!).
- All GPU test runs on `sparky1` (`GB10`, 2 hardware compute queues) must pass `-- --test-threads=1`.
- Preserve `16/16`, `32/32` & `64/64` `--gpu-parity`, `--niah 32768` & `--niah 131072`, `--prefix-test` (`16/16`), and `24/24` `scripts/glimmer_quality.py`; do not modify `.metal` or `.comp` shaders or discrete `Sm::Sm120a` GEMM thresholds.

## Review Focus

1. **`sm_86` `ptxas` static shared-memory overflow (`> 49,152 B`) in multi-arch `CUDA_ARCHS=sm_120a,sm_86,sm_121a` builds:** Unlike `sm_120a`/`sm_121a`, `-arch=sm_86` fails compilation if any unguarded static `__shared__` exceeds `48 KiB` (`49,152 B`), AND `sm_120a`/`sm_121a` require `cuFuncSetAttribute(CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES / PREFERRED_SHARED_MEMORY_CARVEOUT)` in `runtime.rs` `needs_100k_smem` (`gl_attn_gqa16_tc_part_m16` already check `runtime.rs` for `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` vs static SMEM limits on `sm_86`!). Guard `> 48 KiB` static SMEM bodies (`gl_attn_prefill_tc_q256`, `75.9 KiB` `gl_attn_gqa16_tc_part_m16`) with `#if LF_ARCH >= 1200` (keeping `<= 48 KiB` `#else` on `sm_86`) and register `gl_attn_prefill_tc_q256` in `runtime.rs` (pinned in Tasks 2 & 3).
2. **Bank conflicts or tail-dimension OOB when `dim` is not a power of two (`H = 6656 = 104 * 64`, `FF = 19968 = 312 * 64`, toy tests `dim = 256 / 512`):** Coalesced SMEM staging in `gl_swiglu_quant_nvfp4_sm120` and `gl_postnorm_res_prenorm_nvfp4_sm120` must pad each `64`-elem (`32`-`uint32_t`) block row to stride `33` (`s_bf2[MAX_B64][33]`) and fall back cleanly to the general loop if `n_b64 > MAX_B64` (e.g., if a custom config has `dim > 19968`), while preserving `0.0` max-abs bit-identity on `FP32` inputs (pinned in Task 1).
3. **`BF16` `d_ffn_gu` (`tap_or_flags & 2`) stride mismatch between fused `[gate | up]` (`[M, 2 * FF]`) and `Split` `(w_gate, w_up)` (`[M, FF]` each):** Only enable `BF16` `ffn_gu` (`base_mode = 0`, `tap_or_flags |= 2`) when `DevGlimmerFfnGu::Fused` is active, `m >= 128`, `self.kernels.sm == Sm::Sm121a`, and `!env_flag("LUNATIC_NO_BF16_FFN_GU")`, keeping `Split` and `m < 128` (`--gpu-parity` + decode/verify!) on `FP32` `base_mode = 1` (pinned in Task 1).
4. **`FP16` (`__half2`) vs `BF16` (`__nv_bfloat162`) mismatch in `gl_attn_gqa16_tc_part` & `_m16` when `kv_q8 == true` vs `kv_q8 == false`:** Uncompressed KV cache in `gl_qk_norm_rope_kv` stores **IEEE `FP16` (`gl_pack_half2`)**, NOT `BF16`! Direct `cp.async.cg` + `gl_mma_f16_m16n8k16` (`HMMA.16816.F16`) must pack `Q * (kq_scale * LOG2E)` as **`FP16` (`gl_pack_half2`)** and skip the post-MMA `* q_sc` multiply on the `!kv_q8` path, while keeping the `kv_q8 == true` (`--kv-q8`) branch unpacking `Q8_0` KV properly without mixing `BF16` and `FP16` operands (pinned in Task 3).
5. **CUDA Graph `pos0 >= 16384` `M = 1` `split_k = 48` transition corrupting `active_sk` in `gl_attn_reduce_gate_q8`:** Both `gl_attn_gqa16_tc_part` and `gl_attn_reduce_gate_q8` receive `split_k` via `a.split_k_and_flags & 0xFFFF` baked into the captured graph; `step_m1` and `step_logits` / `step_sampled_gpu` must select `(graph_m1_argmax, m1_argmax_warmed)` for `pos < 16384` and `(graph_m1_argmax_long, m1_argmax_long_warmed)` for `pos >= 16384` (passing `known_pos0 = pos` into `launch_trunk_body_ex`!) so both kernels always see the exact same `split_k` (`24` vs `48`) (pinned in Task 3).

---

### File Map

- `crates/cuda/cu/qsc_gemm_imma.cu` — Add coalesced `uint2` (`bf16x4`) SMEM store for `base_mode == 0 && split_k == 1` in `qsc_rep_write_tile_epilogue`.
- `crates/cuda/cu/glimmer_ops.cu` — Rewrite `gl_swiglu_quant_nvfp4_sm120` (+ `BF16` `tap_or_flags & 2` input mode) and `gl_postnorm_res_prenorm_nvfp4_sm120` with single-pass warp-coalesced loads + `s_bf2[..][33]` SMEM transpose; add `#if LF_ARCH >= 1200` `16`-token (`256`-query, `512`-thread) `gl_attn_prefill_tc_q256` and 2-stage `cp.async` `gl_attn_prefill_q8_tc`; upgrade `!kv_q8` path of `gl_attn_gqa16_tc_part` and `gl_attn_gqa16_tc_part_m16` to 2-stage `cp.async.cg` direct-`FP16` (`gl_mma_f16_m16n8k16`).
- `crates/cuda/src/runtime.rs` — Add `"gl_attn_prefill_tc_q256"` to `needs_100k_smem`.
- `crates/cuda/src/glimmer.rs` — Enable `BF16` `ffn_gu` (`m >= 128`, `Sm::Sm121a`, `Fused`, `!LUNATIC_NO_BF16_FFN_GU`), dispatch `gl_attn_prefill_tc_q256` on Global layers (`m >= 64, known_pos0 + m >= 2048`), update `select_decode_split_k(m, is_swa, pos0)` (`24` for `M = 2..8`; `48` for `Sm::Sm121a` `M == 1` at `pos0 >= 16384`), and add `_long` `M = 1` CUDA Graph slots.
- `crates/cli/src/bin/perf_glimmer.rs` — Add `--decode-at-ctx <N>` (prefilling `N` non-repetitive tokens, then measuring plain `M = 1` and non-repetitive LRU `DFlash-2` tree decode at `pos = N`).
- `crates/cuda/tests/glimmer_cuda_parity.rs` — Add unit/GPU parity tests for Tasks 1–3.
- `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`, `README.md` — Update with Round-4 long-context prefill & decode benchmarks.

---

### Task 1: Warp-Coalesced `gl_swiglu_quant_nvfp4_sm120` & `gl_postnorm_res_prenorm_nvfp4_sm120` + Prefill `BF16` `ffn_gu`

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`, `crates/cuda/cu/qsc_gemm_imma.cu`
- Modify: `crates/cuda/src/glimmer.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces:
  - Coalesced `base_mode == 0 && split_k == 1` `BF16` (`uint2`) path in `qsc_rep_write_tile_epilogue` (`qsc_gemm_imma.cu`)
  - Coalesced `gl_swiglu_quant_nvfp4_sm120` supporting `FP32` (`(tap_or_flags & 2) == 0`) and `BF16` (`(tap_or_flags & 2) != 0`) inputs
  - Coalesced single-read `gl_postnorm_res_prenorm_nvfp4_sm120` (`block = [256, 1, 1]`)
  - Env opt-out: `LUNATIC_NO_BF16_FFN_GU=1`

- [ ] **Step 1: Write failing GPU parity tests in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add `glimmer_coalesced_swiglu_postnorm_and_bf16_ffn_gu_prefill_parity` to `crates/cuda/tests/glimmer_cuda_parity.rs`:
1. Directly launch `gl_swiglu_quant_nvfp4_sm120` across `m = 19` rows (`m_pad8 = 24`, testing padded tail rows `19..24`!) at `dim = 19968` (`312` `b64` blocks) and `dim = 512` for both `FP32` input (`tap_or_flags = 1`) and `BF16` input (`tap_or_flags = 3`, where `FP32` inputs were pre-rounded to `BF16`):
   - Assert `FP32` mode matches CPU reference `BF16`-rounded `NVFP4` (`fp4`, `sf`, `outer`) **bit-for-bit (`0` byte diffs)**, and `BF16` input mode (`tap_or_flags = 3`) matches CPU `silu(bf16(g)) * bf16(u)` -> `NVFP4` **bit-for-bit (`0` byte diffs)**!
2. Directly launch `gl_postnorm_res_prenorm_nvfp4_sm120` across `m = 19` rows at `dim = 6656` (`104` `b64` blocks) and assert `h` (`FP32`), `x_fp4`, `x_sf`, and `x_outer` match CPU reference within `< 1e-5` (`0` byte diffs on `x_fp4`/`x_sf`).
3. On a synthetic `NVFP4` `GlimmerCuda`, run `eval_logits` on a `160`-token prompt (`m >= 128`, exercising `qsc_rep_write_tile_epilogue` `base_mode == 0` `BF16` `d_ffn_gu` + `tap_or_flags = 3`!) vs `LUNATIC_NO_BF16_FFN_GU=1` (`FP32` `d_ffn_gu`) and sequential `M = 1` `step_logits`, asserting cosine similarity `>= 0.9995` and identical top-1 argmax!

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity glimmer_coalesced_swiglu -- --test-threads=1`
Expected: FAIL (`tap_or_flags = 3` `BF16` input mode in `gl_swiglu_quant_nvfp4_sm120` reads `BF16` bytes as `FP32` garbage!).

- [ ] **Step 3: Implement coalesced `gl_swiglu_quant_nvfp4_sm120`, coalesced `gl_postnorm_res_prenorm_nvfp4_sm120`, and `BF16` `ffn_gu` prefill epilogue**

1. **`crates/cuda/cu/qsc_gemm_imma.cu` (`qsc_rep_write_tile_epilogue`):** Add an `else if (base_mode == 0 && split_k == 1 && s_ep != nullptr && (n_lim & 3) == 0 && n_cta + 128 <= n_lim)` branch right after `base_mode == 1`, packing `4` floats from `s_ep[ep_r][ep_c4 + 0..3]` into `uint2` (`two __nv_bfloat162` words) and writing `*(uint2*)(((bf16_t*)out) + (int64_t)mg * n_lim + n_cta + ep_c4)` coalesced across all 32 warp lanes.
2. **`crates/cuda/cu/glimmer_ops.cu` (`gl_swiglu_quant_nvfp4_sm120` & `gl_postnorm_res_prenorm_nvfp4_sm120`):**
   - In `gl_swiglu_quant_nvfp4_sm120`: when `n_b64 <= 312 && n_b64 <= bdim`, allocate `__shared__ uint32_t s_bf2[312][33]` (`41,184 B` <= `48 KiB` on all archs!). Have all `bdim` threads loop `for (int c4 = tid; c4 < (a.dim >> 2); c4 += bdim)` with **contiguous `c4` across lanes `0..31`**, reading `float4` (`(a.tap_or_flags & 2) == 0`) or `uint2` (`4 × bf16`, `(a.tap_or_flags & 2) != 0`) from `g_row` and `u_row`, computing `silu(g) * u`, packing `p01, p23` (`gl_pack_bf16x2`), updating thread `amax`, and storing `s_bf2[c4 >> 4][(c4 & 15) * 2 + 0] = p01; s_bf2[c4 >> 4][(c4 & 15) * 2 + 1] = p23;`. After warp/CTA `amax -> outer` reduction (`__syncthreads()`), thread `tid < n_b64` loads `bf2[0..32]` from conflict-free `s_bf2[tid][0..32]` and calls `gl_quant64_bf16reg_to_nvfp4_sm120`. Keep the 2-pass fallback (also supporting `tap_or_flags & 2`) for `n_b64 > 312`.
   - In `gl_postnorm_res_prenorm_nvfp4_sm120`: support `block = [256, 1, 1]`; when `n_b64 <= 128` (`dim <= 8192`, `6656 -> n_b64 = 104`), cache up to `8` `float4`s (`ry[8], rh[8]`) per thread via coalesced `i4 = tid + k * 256` (`bdim == 256`), compute `sc_y` -> update `rh[k]` & store `h4[i4]` coalesced -> compute `sc_h` in registers (`0` global re-reads!) -> write `gl_pack_bf16x2` to `__shared__ uint32_t s_bf2[128][33]` (`16,896 B` SMEM), `__syncthreads()`, and threads `tid < n_b64` call `gl_quant64_bf16reg_to_nvfp4_sm120`.
3. **`crates/cuda/src/glimmer.rs` (`launch_trunk_body_ex`):**
   - Launch `gl_postnorm_res_prenorm_nvfp4_sm120` with `q_threads = 256` when `h >= 4096`.
   - When `matches!(&lw.w_ffn_gu, DevGlimmerFfnGu::Fused(w) if w.nvfp4_rep_sm120) && prequant_down.is_some() && self.kernels.sm == Sm::Sm121a && m >= 128 && !env_flag("LUNATIC_NO_BF16_FFN_GU")`, pass `mode = 0` (`BF16` output) to `w_ffn_gu.launch_prequant_w4a4` and `tap_or_flags = i32::from(fused_gu) | 2` to `gl_swiglu_quant_nvfp4_sm120`.

- [ ] **Step 4: Verify `0` `ptxas` spills (`sm_121a`) + 3-arch compile (`sm_86` SMEM check!) + GPU tests**

Run:
```bash
for arch in sm_121a sm_86; do
  nvcc -arch=$arch -cubin -O3 -std=c++17 -I crates/cuda/cu -I target/release/build/cuda*/out -Xptxas=-v crates/cuda/cu/glimmer_ops.cu -o /tmp/gl_$arch.cubin
done 2>&1 | grep "spill stores" | grep -v "0 bytes spill stores" || echo "ZERO_SPILLS_BOTH_ARCHS"
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity -- --test-threads=1
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
```
Expected: `ZERO_SPILLS_BOTH_ARCHS`, all `glimmer_cuda_parity` tests PASS, 3-arch workspace check clean.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/cu/qsc_gemm_imma.cu crates/cuda/src/glimmer.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "perf(cuda,glimmer): warp-coalesced SwiGLU/PostNorm NVFP4 quant & BF16 ffn_gu prefill epilogue"
```

---

### Task 2: `16`-Token (`256`-Query, `512`-Thread) `gl_attn_prefill_tc_q256` & 2-Stage `cp.async` `gl_attn_prefill_q8_tc`

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/runtime.rs`, `crates/cuda/src/glimmer.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces:
  - CUDA kernel: `gl_attn_prefill_tc_q256` (`grid = [ceil(M / toks_per_cta_256), n_kv, 1], block = [512, 1, 1]`, `toks_per_cta_256 = max(1, 256 / group)`)
  - 2-stage `cp.async` pipelined `gl_attn_prefill_q8_tc`
  - Env opt-out: `LUNATIC_NO_FA2_Q256=1`

- [ ] **Step 1: Write failing GPU parity test in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add `glimmer_fa2_q256_global_and_cp_async_q8_long_prefill_parity` to `crates/cuda/tests/glimmer_cuda_parity.rs`:
- Assert `"gl_attn_prefill_tc_q256"` is present in `cubin_kernel_names` for every built target.
- On a synthetic 4-layer `muse-glimmer` (`ctx = 4096`, testing both default `FP16` Global KV and `LUNATIC_GLIMMER_KV_Q8=1` `Q8_0` Global KV!), prefill a `2,200`-token sequence in two chunks (`2048` + `152` -> `known_pos0 + m >= 2048` & `m >= 64`, triggering `gl_attn_prefill_tc_q256` on Global layers in `FP16` mode and 2-stage `gl_attn_prefill_q8_tc` in `Q8_0` mode!).
- Assert `gl_attn_prefill_tc_q256` matches `LUNATIC_NO_FA2_Q256=1` (`gl_attn_prefill_tc`) within `< 1e-3` max abs logit diff (identical top-1 argmax), and 2-stage `gl_attn_prefill_q8_tc` matches `GlimmerCpu` / `FP16` prefill within `< 5e-2` (identical top-1 argmax).

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity glimmer_fa2_q256 -- --test-threads=1`
Expected: FAIL (`gl_attn_prefill_tc_q256` symbol missing from cubins).

- [ ] **Step 3: Implement `gl_attn_prefill_tc_q256` (`512` threads, `256` queries) and 2-stage `cp.async` `gl_attn_prefill_q8_tc`**

1. **`crates/cuda/cu/glimmer_ops.cu`:**
   - Add `extern "C" __global__ __launch_bounds__(512, 1) void gl_attn_prefill_tc_q256(const __grid_constant__ GlimmerAttnArgs a)`:
     - Guard the `59.4 KiB` SMEM body with `#if LF_ARCH >= 1200` (`#else` empty no-op stub so `-arch=sm_86` stays `<= 48 KiB` static SMEM!).
     - `16` warps (`512` threads), `toks_per_cta = max(1, 256 / group)` (`16` tokens/CTA when `group = 16`), `SharedFa2Fp16` (`k[2][32][136]` + `v[2][32][136]` = `34,816 B`, unioned with `float out[32][132]` if `out_q8` epilogue needs SMEM, though on `Sm120a`/`Sm121a` `out_q8 == 0` takes the fast direct register-to-`bf16x2` epilogue!) + `__shared__ __align__(16) uint32_t s_q_hi[256][24]` (`24,576 B`).
     - Reuse the exact 2-stage `issue_fp16_kv_stage` (`512` threads -> `1` `cp.async16` per thread for `K` and `1` for `V`!), `qf_lo[5][4]` + `s_q_hi` `HMMA.16816.F16`, online softmax `exp2f`, `tile_all_zero_fp16` skip, and inline `sigmoid(gate)` epilogue from `gl_attn_prefill_tc`.
   - Upgrade `gl_attn_prefill_q8_tc` (`glimmer_ops.cu:1770+`): replace its single-buffered `k_q8[32][34]` / `v_q8[32][34]` blocking load with 2-stage `gl_cp_async16_pred` double-buffered `uint32_t k_q8[2][32][36]` + `v_q8[2][32][36]` (`18,432 B` SMEM <= `48 KiB` on all archs!), prefetching `k0 + 32` while unpacking `st` (`Q8_0 -> FP16`) into SMEM/registers and executing `gl_mma_f16_m16n8k16`.
2. **`crates/cuda/src/runtime.rs` & `crates/cuda/src/glimmer.rs`:**
   - Add `|| name == "gl_attn_prefill_tc_q256"` to `needs_100k_smem` (and ensure `CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES` / static `> 48 KiB` opt-in works cleanly just like `gl_attn_gqa16_tc_part_m16`).
   - In `GlimmerCuda::launch_trunk_body_ex` (`!use_split_k_path` branch): when `!lw.is_swa && !layer_kv_q8 && self.kernels.sm.cc_num() >= 120 && m >= 64 && (known_pos0 + m >= 2048) && !env_flag("LUNATIC_NO_FA2_Q256")`, compute `toks_per_cta_256 = (256 / group).max(1)` (`16`) and launch `"gl_attn_prefill_tc_q256"` with `grid = [(m as u32).div_ceil(toks_per_cta_256 as u32), nkv as u32, 1], block = [512, 1, 1]`.

- [ ] **Step 4: Verify `0` `ptxas` spills (`sm_121a` & `sm_86` compile!) and run GPU parity tests**

Run:
```bash
for arch in sm_121a sm_86; do
  nvcc -arch=$arch -cubin -O3 -std=c++17 -I crates/cuda/cu -I target/release/build/cuda*/out -Xptxas=-v crates/cuda/cu/glimmer_ops.cu -o /tmp/gl_$arch.cubin
done 2>&1 | grep "spill stores" | grep -v "0 bytes spill stores" || echo "ZERO_SPILLS_BOTH_ARCHS"
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity -- --test-threads=1
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
```
Expected: `ZERO_SPILLS_BOTH_ARCHS`, all `glimmer_cuda_parity` tests PASS, 3-arch workspace check clean.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/src/runtime.rs crates/cuda/src/glimmer.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "perf(cuda,glimmer): 16-tok (256-query) Global FA2 prefill & 2-stage cp.async Q8_0 FA2"
```

---

### Task 3: 2-Stage `cp.async.cg` Direct-`FP16` (`HMMA.16816.F16`) Decode & Tree-Verify Attention, `pos0 >= 16384` `M = 1` `_long` Split-K `48` & `--decode-at-ctx`

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/glimmer.rs`
- Modify: `crates/cli/src/bin/perf_glimmer.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces:
  - 2-stage `cp.async.cg` direct-`FP16` (`gl_mma_f16_m16n8k16`) `!kv_q8` path in `gl_attn_gqa16_tc_part` (`34.8 KiB` SMEM) and `gl_attn_gqa16_tc_part_m16` (`#if LF_ARCH >= 1200`, `<= 78 KiB` SMEM)
  - `GlimmerCuda::select_decode_split_k(&self, m: usize, is_swa: bool, pos0: usize) -> usize` (`24` on `M = 2..8`; `48` on `Sm::Sm121a` `M == 1` when `pos0 >= 16384`, backed by `graph_m1_argmax_long` & `graph_m1_logits_long`)
  - `perf_glimmer --decode-at-ctx <N>` CLI benchmark flag

- [ ] **Step 1: Write failing GPU parity test in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add `glimmer_cp_async_fp16_decode_tree_verify_and_16k_long_splitk_parity` to `crates/cuda/tests/glimmer_cuda_parity.rs`:
1. On a synthetic `muse-glimmer` (`ctx = 20480`, `FP16` Global KV), verify `verify_block_check_n` at `16`, `32`, and `64` tokens (`16/16`, `32/32`, `64/64` exact argmax matches vs sequential `step_m1`) and `LUNATIC_GLIMMER_TREE=32` + `TREE=64` 16-token greedy parity after prefilling `2,200` tokens (crossing SWA-2048 wrap!).
2. Advance/prefill across the `pos0 = 16384` boundary (`pos0 = 16380..16390`), running `step_m1` and `step_logits` before (`pos < 16384`, `split_k = 24` short graph) and after (`pos >= 16384`, `split_k = 48` `_long` graph, captured & replayed `>= 3` steps!), asserting `< 1e-3` max abs logit diff against `INK_NO_GRAPH=1` ungraphed `split_k = 24` reference (identical argmax across every boundary step!).

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity glimmer_cp_async_fp16_decode -- --test-threads=1`
Expected: FAIL (asserting `eng.has_captured_long_m1_graph() == true` after `pos >= 16384` steps fails because `graph_m1_argmax_long` does not exist yet).

- [ ] **Step 3: Implement 2-stage `cp.async.cg` direct-`FP16` decode/verify attention, `pos0 >= 16384` `M = 1` `_long` graph Split-K `48`, and `perf_glimmer --decode-at-ctx`**

1. **`crates/cuda/cu/glimmer_ops.cu` (`gl_attn_gqa16_tc_part` & `gl_attn_gqa16_tc_part_m16`):**
   - In `gl_attn_gqa16_tc_part` (`block = [256, 1, 1]`, `M = 1..8`): when `!kv_q8`, pack `qf[8][4]` in registers as **`FP16` (`gl_pack_half2(qr[d] * q_sc, qr[d+1] * q_sc)`)** (pre-scaled by `q_sc = a.kq_scale * LOG2E`), stage `K` and `V` directly from global `FP16` KV cache into double-buffered `uint32_t k_f16[2][32][68]` + `v_f16[2][32][68]` (`34,816 B` SMEM <= `48 KiB` on all archs!) via `gl_cp_async16_pred` (`2` `16 B` async copies for `K` + `2` for `V` per thread per 32-key tile), prefetch `k0 + 32` into `st ^ 1` (`lf_cp_async_wait<1>()`), and execute `gl_mma_f16_m16n8k16` on `K` and transposed `V` (`gl_ldsm4_vt` on `(const bf16_t*)v_f16[st]`, packing `P` with `gl_pack_half2` instead of `gl_pack_bf16x2`!) without multiplying `s` by `q_sc` again. Keep the `kv_q8 == true` path intact.
   - In `gl_attn_gqa16_tc_part_m16` (`block = [512, 1, 1]`, `M = 9..64`): under `#if LF_ARCH >= 1200` when `!kv_q8`, hold `qf_lo[3][4]` (`ks = 0..3`) in registers and `uint32_t s_q_hi[256][40]` (`ks = 3..8`, `40,960 B`) + double-buffered `k_f16[2][32][68]` + `v_f16[2][32][68]` (`34,816 B`) + `SharedInv512` (`~64 B`) = **`75,840 B` total SMEM** (down from `82,988 B`, `0` spills!), pre-scaling `Q` by `q_sc` into `FP16` (`gl_pack_half2`) and running 2-stage `gl_cp_async16_pred` (`1` `16 B` copy for `K` and `1` for `V` per thread across `512` threads!) + `gl_mma_f16_m16n8k16` (including full `tree == 1` `u32` and `tree == 2` `u64` ancestor-mask handling!). Keep `#else` (`sm_86` `<= 48 KiB` or fallback) and `kv_q8 == true` intact.
2. **`crates/cuda/src/glimmer.rs`:**
   - Update `select_decode_split_k(&self, m: usize, is_swa: bool, pos0: usize) -> usize`:
     - On `sm_count < 128 && !is_swa`: return `48` when `self.kernels.sm == Sm::Sm121a && m == 1 && pos0 >= 16384 && !env_flag("LUNATIC_NO_LONG_M1_SK48")`, else `((sm_count as usize) / nkv).clamp(16, GLIMMER_MAX_SPLIT_K)` (`24` for `M = 1`, `M = 2..8`, and `wide_q256` `M = 9..64`!).
   - Add `graph_m1_argmax_long: Option<GraphExec>`, `m1_argmax_long_warmed: bool`, `graph_m1_logits_long: Option<GraphExec>`, `m1_logits_long_warmed: bool` (cleared on `reset()`) and `pub fn has_captured_long_m1_graph(&self) -> bool`, selecting the `_long` slot in `step_m1` and `launch_m1_logits_only` when `self.kernels.sm == Sm::Sm121a && pos >= 16384` (passing `known_pos0 = pos` to `launch_trunk_body_ex`).
3. **`crates/cli/src/bin/perf_glimmer.rs`:**
   - Add `--decode-at-ctx <N>`: generates a deterministic non-repetitive multi-topic technical document of `N - 96` tokens (varied vocabulary/numbers so `SuffixDrafter` cannot lock onto a synthetic repeat loop!), appends the 68-token LRU Python prompt at position `N - 68`, measures cold prefill `tok/s` (`N` tokens), snapshots/restores or runs plain `M = 1` (`--no-draft`, `64` tokens at `pos = N`) and `DFlash-2` tree (`n_gen` tokens at `pos = N`, reporting `tok/s`, `tok/rnd`, and `GLIMMER_PROFILE` if set).

- [ ] **Step 4: Verify `0` `ptxas` spills (`sm_121a` & `sm_86`) and run GPU parity tests**

Run:
```bash
for arch in sm_121a sm_86; do
  nvcc -arch=$arch -cubin -O3 -std=c++17 -I crates/cuda/cu -I target/release/build/cuda*/out -Xptxas=-v crates/cuda/cu/glimmer_ops.cu -o /tmp/gl_$arch.cubin
done 2>&1 | grep "spill stores" | grep -v "0 bytes spill stores" || echo "ZERO_SPILLS_BOTH_ARCHS"
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity -- --test-threads=1
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
```
Expected: `ZERO_SPILLS_BOTH_ARCHS`, all `glimmer_cuda_parity` tests PASS, 3-arch workspace check clean.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/src/glimmer.rs crates/cli/src/bin/perf_glimmer.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "perf(cuda,glimmer): 2-stage cp.async FP16 decode/tree-verify attention, >=16K M=1 sk=48 & --decode-at-ctx"
```

---

### Task 4: Live `sparky1` (`NVIDIA GB10`) Long-Context A/B & `nsys` Verification (`2K`–`128K`–`1M`) + Docs Update

**Files:**
- Modify (only if live A/B disables an opt-out sub-lever): `crates/cuda/src/glimmer.rs`
- Modify: `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`, `README.md`

- [ ] **Step 1: Build release binaries, verify `0` `ptxas` spills across ALL `.cu` files, and run `--gpu-parity` (`16/16`, `32/32`, `64/64`)**

Run:
```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_glimmer
for f in crates/cuda/cu/*.cu; do
  nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I target/release/build/cuda*/out -Xptxas=-v "$f" -o /tmp/check.cubin
done 2>&1 | grep "spill stores" | grep -v "0 bytes spill stores" || echo "ALL_CUBINS_ZERO_SPILLS"
./target/release/perf_glimmer --model /home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4 --ctx 8192 --n-gen 0 --gpu-parity
```
Expected: `ALL_CUBINS_ZERO_SPILLS`, `16/16`, `32/32`, `64/64` exact argmax matches.

- [ ] **Step 2: `nsys` & Controlled Before/After Long-Context Sweep on `sparky1` (`HF NVFP4`)**

1. Run `nsys profile --trace=cuda --cuda-graph-trace=node --stats=true` on `--context-sweep 32768` and compare per-kernel times directly against Round 2's `32K` `nsys` baseline (`gl_swiglu_quant_nvfp4_sm120` `5,352 µs`, `ffn_gu` `7,892 µs`, `gl_attn_prefill_tc` `5,065 µs` / max `26,053 µs`, `gl_postnorm_res_prenorm_nvfp4_sm120` `1,488 µs`, `gl_attn_gqa16_tc_part` `227..559 µs`, `gl_attn_gqa16_tc_part_m16` max `818 µs`).
2. Run controlled A/Bs on `LUNATIC_NO_BF16_FFN_GU=1`, `LUNATIC_NO_FA2_Q256=1`, and `LUNATIC_NO_LONG_M1_SK48=1` (keeping each enabled by default only if it wins wall-clock speed AND passes quality/NIAH!).
3. Measure full long-context table (`512, 2048, 8192, 32768, 131072` `--context-sweep`, **plus honest non-repetitive `--decode-at-ctx 32768` and `--decode-at-ctx 131072` `--n-gen 256` for both plain `M = 1` and `DFlash-2` 32-node tree!**), plus `--kv-q8` `32K`/`128K` prefill, `--prefix-test` (`32K`), `--niah 32768`, `--niah 131072`, `1M` `FP16` context fit & decode, and `scripts/glimmer_quality.py` (`24/24`).

- [ ] **Step 3: Update `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md` & `README.md`, run final tests, and commit**

```bash
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
cargo test --release --locked --no-default-features --features cuda -p lunatic-local -p cuda --test qsc_parity --test glimmer_cuda_parity -- --test-threads=1
git add crates/ recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md docs/BENCHMARKS.md AGENTS.md README.md
git commit -m "perf,docs(glimmer,dgx-spark): accelerate GB10 32K-1M prefill & decode attention"
```
