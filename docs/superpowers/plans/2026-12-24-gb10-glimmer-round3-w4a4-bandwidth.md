# GB10 Muse Glimmer Round 3 — `W4A4` 4-Warp `BN=64` Decode Kernel & `sk=1` Small-Grid Dispatch — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Close the remaining LPDDR5x bandwidth gap in the `NVFP4` decode/verify GEMMs on DGX Spark (`GB10`) — `ffn_gu` 187 -> 210+ GB/s via a 4-warp `BN=64` `W4A4` kernel, and `sk=1` (no Split-K reduce) on the `48 <= ctas < 144` small grids (`ffn_down`, `qkvg`, `w_o`) — with bit-exact parity and discrete-GPU isolation.

**Architecture:** One new CUDA kernel (`qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120`, `128` threads, 4 warps each owning 16 output rows, all reading the same `x_fp4` slice through L2 with no K-loop barrier) dispatched on `Sm::Sm121a` for `1 <= m <= 32`; a shared `sk` decision computed once per projection from its row count in `[sm_count, 3·sm_count)` and applied to both the `m<=32` and `33..=64` `W4A4` paths and the `W4A16` path (incl. `launch_nvfp4_w4a16_greedy_argmax_unpadded`).

**Tech Stack:** Rust, zero-`cuBLAS` CUDA Driver API, `nvcc` `sm_121a` cubins.

**Spec:** `docs/superpowers/specs/2026-12-24-gb10-glimmer-round3-w4a4-bandwidth-design.md`

## Global Constraints

- `0` `ptxas` stack/spill bytes on `-arch=sm_121a` for every entry point in `crates/cuda/cu/qsc_gemm_imma.cu`.
- `PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` clean; GPU tests with `-- --test-threads=1` on `sparky1`.
- New kernel is bit-exact vs `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` on identical inputs (same per-`K=64` `OMMA` order; only warp/CTA layout changes).
- `Sm::Sm120a` / `Sm::Sm86` dispatch and kernels unchanged; all new dispatch is gated on `kernels.sm == Sm::Sm121a`.
- Sub-1-wave grids (`ctas < sm_count`) keep the existing Split-K heuristic.
- Defaults pinned only by 3-trial fresh-process A/B on `sparky1` with `24/24` `glimmer_quality.py` and `16/16 32/32 64/64 --gpu-parity`; plain `M=1` must not regress.

## Review Focus

1. **`sk` divergence between `m<=32` and `33..=64` on the same projection:** `ffn_down` must get the same `sk` at every `M` (one `sk` per projection, chosen before the kernel pick). A mismatch changes the Split-K reduction tree and breaks `64/64 --gpu-parity`. (Task 2)
2. **Tail `mt` rows when `n % 64 != 0`:** `ffn_gate`/`ffn_up` merged rows (`39936`) and `w_qkvg` (`8704`) are multiples of 64, but the DFlash-2 split `w_k`/`w_v` (`256`/`1024` rows) and any `rows % 64 != 0` matrix must still guard `mt*16 < a.n` per warp and zero-fill or skip correctly in the epilogue. (Task 1)
3. **The `x_fp4` L2-shared read must not change which lane loads what:** every warp issues `__ldg(x_fp4 + ks*32 + lane)` and `__ldg(x_sf + ks*8 + g)` with the same `lane`/`g` as the 2-warp kernel; `x_outer` indexed by `m_pad8` of the whole `a.m`. (Task 1)
4. **`launch_nvfp4_w4a16_greedy_argmax_unpadded` must use the same `sk` band as the plain `W4A16` path**, otherwise the greedy head picks `sk=2` (and silently returns `Ok(false)`) while verify uses `sk=1`. (Task 2)
5. **Split-K scratch plane when `sk` drops to 1:** code that reserved `plane * want_sk` bytes must not leave `la.out` pointing at the partials buffer when `sk == 1`. (Task 2)

---

### Task 1: `qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120` kernel + bit-exact parity test

**Files:**
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu` (add kernel after `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120`, ~line 6300)
- Modify: `crates/cuda/cu/../build.rs` or cubin table only if the kernel-name list is explicit (check `crates/cuda/build.rs` for a names array; if kernels are discovered from the cubin symbol table, no change)
- Test: `crates/cuda/tests/qsc_parity.rs`

**Interfaces:**
- Produces: CUDA entry `qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120(grid = [ceil(n/64), 1, split_k], block = [128, 1, 1])`, same `QscLinearArgs` ABI, same `mode`/`split_k` encoding as `smallm_sm120`.
- Consumes: nothing new.

- [ ] **Step 1: Write the failing parity test `qsc_nvfp4_smallm64_bit_exact_vs_smallm` in `crates/cuda/tests/qsc_parity.rs`**

For `(rows, cols)` in `[(256, 256), (320, 256), (6656, 6656), (8704, 6656)]`, `tensor_scale = Some(0.03125)`, repacked `Canonical::Nvfp4` via `enable_nvfp4_rep_sm120`; prequantize `x` with `nvfp4_w4a4_prequant_layout` for each `m in [1, 8, 16, 32]`; launch reference `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` at `grid=[ceil(rows/32),1,1] blk=[64,1,1]` and new `qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120` at `grid=[ceil(rows/64),1,1] blk=[128,1,1]` (both `split_k=1`, `mode` per the existing `smallm128` test); assert `max_abs_diff == 0.0` over all `m*rows` outputs. Second check: `smallm64` at `split_k=2` vs `split_k=1` max abs diff `< 1e-3`. Assert the cubin symbol exists for every build target (same pattern as the `smallm128` test).

- [ ] **Step 2: Run it, confirm RED**

`cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity qsc_nvfp4_smallm64 -- --test-threads=1` -> fails: kernel symbol missing.

- [ ] **Step 3: Implement the kernel**

Copy `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` body. Changes: `__launch_bounds__(128, 4)`; `mt = blockIdx.x * 4 + (tid >> 5)`; per-warp early-out `if (mt * 16 >= a.n) return` is **not** allowed to skip the epilogue `__syncthreads()` — instead guard with `mt_ok = mt*16 < a.n` and keep the warp in the barrier (same `!mt_ok` pattern the `W4A16` kernel uses). Weight reads, `sfa`, `q_cur/q_nxt`, `OMMA` calls unchanged per warp. Epilogue: coalesced `float4` SMEM transpose with `__shared__ float s_ep4[16][69]` (one `__syncthreads()` after the K-loop, before stores), guarded by `mt_ok` and the `(a.n & 3) == 0` / `cta_n + 64 <= n_full` condition; scalar `qsc_write_out_elem` fallback otherwise.

- [ ] **Step 4: Spill gate + GREEN**

```
nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I <OUT_DIR> -Xptxas=-v crates/cuda/cu/qsc_gemm_imma.cu -o /tmp/q.cubin 2>&1 | grep "spill stores" | grep -v "0 bytes spill stores" || echo ZERO_SPILLS_OK
cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity qsc_nvfp4_smallm64 -- --test-threads=1
```
Expected `ZERO_SPILLS_OK`, `1 passed`.

- [ ] **Step 5: Commit** `perf(cuda,qsc): 4-warp BN=64 NVFP4 W4A4 smallm64 kernel (bit-exact vs smallm)`

---

### Task 2: `Sm::Sm121a` dispatch — `smallm64` for `m<=32`, shared `sk` band `[sm_count, 3·sm_count)`, `W4A16` `sk=1` + greedy-argmax parity

**Files:**
- Modify: `crates/cuda/src/qsc_cuda.rs` (`launch_prequant_w4a4` W4A4 branch ~1619–1760; W4A16 branch ~1836–1860; `launch_nvfp4_w4a16_greedy_argmax_unpadded` ~1446–1500)
- Test: `crates/cuda/tests/qsc_parity.rs`, `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces: `pub(crate) fn sm121a_sk_band(sm_count: u32, ctas: u32, max_sk: u32, sk_raw: u32) -> u32` returning `1` when `sm_count <= ctas && ctas < 3 * sm_count`, else `sk_raw`. Called from the W4A4 branch (with `ctas = gn64` for `m<=32`, `gn32` for `33..=64`), the W4A16 branch (`ctas = gn128 * gm`... use `gn128` only — `gm` is `1` for `m<=32`), and `launch_nvfp4_w4a16_greedy_argmax_unpadded` (`ctas = gn128 * gm`).

- [ ] **Step 1: Write failing tests**

`qsc_parity.rs::qsc_nvfp4_sm121a_sk_band_forces_sk1_on_48_to_143_ctas`: unit-test the helper directly: `(48, 48) -> 1`, `(48, 52) -> 1`, `(48, 68) -> 1`, `(48, 104) -> 1`, `(48, 143) -> 1`, `(48, 47, sk_raw=2) -> 2`, `(48, 144, sk_raw=2) -> 2`, `(170, 68, sk_raw=4) -> 4` (discrete unchanged).

`qsc_parity.rs::qsc_nvfp4_smallm64_dispatch_sk1_on_gb10_rows`: on `sparky1` only (skip if `sm != Sm121a`), for `rows in [6656, 8704]` with `m = 1` and `m = 32`, run `launch_prequant_w4a4` with `allow_w4a4 = false` and capture via a debug hook OR assert behaviorally: allocate a `d_splitk` that is exactly `plane * 1` bytes (too small for `sk=2` partials) and verify the launch succeeds and matches the `smallm` reference within `1e-3` — proves `sk=1` was chosen for `rows = 6656` (`gn64 = 104`) where the old code picked `sk=2`.

`glimmer_cuda_parity.rs`: extend `glimmer_tree64_uint64_bitmask_fused_nvfp4_argmax_and_short_pf_parity` to assert `eng.lm_head_argmax_fused()` (new `pub fn`) is `true` on `Sm121a` for a `w_output`-sized head where `gn128` lands in the band — or, if the synthetic vocab is too small to land in `[48,144)`, assert the helper unit test covers it and skip.

- [ ] **Step 2: RED** — helper missing.

- [ ] **Step 3: Implement**

Add `sm121a_sk_band`. In the W4A4 branch: compute `sk` once from the projection (`ctas_for_sk = if m <= 32 { gn64 } else { gn32 }`; `sk = if is_sm121a { sm121a_sk_band(sm_count, ctas_for_sk, max_sk, sk_raw) } else { existing want_sk }`); then pick kernel + grid by `m` (`m<=32` && `is_sm121a` -> `smallm64` `[gn64,1,sk] blk 128`; else existing `smallm`/`m64`). W4A16 branch and greedy-argmax: replace their `want_sk` with `if kernels.sm == Sm::Sm121a { sm121a_sk_band(sm_count, gn128.max(1), max_sk, sk_raw) } else { existing }`. Expose `GlimmerCuda::lm_head_argmax_fused(&self) -> bool` returning whether the last `LastArgmax`/`VerifyArgmaxAll` head used `launch_nvfp4_w4a16_greedy_argmax` (set a bool when it returns `Ok(true)`).

- [ ] **Step 4: GREEN + integration**

```
cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity -- --test-threads=1
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity -- --test-threads=1
PATH="/tmp/shim:$PATH" CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
```
Expected: all pass (29+3 new in `qsc_parity`, 14 in `glimmer_cuda_parity`).

- [ ] **Step 5: Commit** `perf(cuda,qsc): Sm121a smallm64 dispatch & sk=1 band for 48..144-CTA NVFP4 grids`

---

### Task 3: Live `sparky1` A/B, `nsys` confirmation, default pinning, docs

**Files:**
- Modify (only if A/B says so): `crates/cuda/src/qsc_cuda.rs` (band edges), `crates/cuda/src/glimmer_dflash2.rs` (n/a unless drafter grids land in band — check `w_o` `gn128=32` is below 48: stays Split-K)
- Modify: `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`, `README.md`

- [ ] **Step 1: Build + profile before/after**

```
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_glimmer
M=/home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4
GLIMMER_PROFILE=1 ./target/release/perf_glimmer --model $M --ctx 32768 --n-gen 256 | grep GLIMMER_PROFILE
```
Baseline (Round 2, `9d41333`): `verify 75.08 ms/rnd`. Then `nsys profile --trace=cuda --cuda-graph-trace=node --stats=true` on `--n-gen 256`; from the sqlite: `ffn_gu` (`grid=[624,1,1] blk=128`) avg µs must be `<= 630` (was `711` at `[1248]`), `ffn_down` must show `grid=[104,1,1]` (no `z=2`), and `qsc_splitk_reduce_f32` count per round must drop by `~104` (52 `ffn_down` + 52 `w_o`... verify from count delta). If `ffn_gu` is not `<= 630 µs`, stop and report — do not proceed to docs with a non-improvement.

- [ ] **Step 2: A/B pinning (3 fresh-process trials each, `--n-gen 512`)**

- `LUNATIC_NO_W4A4_SMALLM64=1` (add this opt-out env in Task 2 dispatch, mirroring `LUNATIC_NO_W4A4_SMALLM128`) vs default -> keep default only if median `tok/s` is higher and `24/24` quality holds.
- `ffn_down` band edge: if `nsys` shows `ffn_down` at `sk=1` is slower than `sk=2` (check its avg µs vs the `208,1,2` baseline `342 µs`), narrow `W4A4` band to `[48, 96)` and note it.
- Plain `M=1` (`LUNATIC_SUFFIX=0 --no-draft --n-gen 256`): must be `>= 14.77 tok/s`; record.
- `T=0.6`, `TREE=64`, `BurstEdit` 64-tok, `1M` ctx: record; `glimmer_quality.py 24/24`; `--gpu-parity` `16/16 32/32 64/64`.

- [ ] **Step 3: Docs + commit**

Update the Round-3 section of the DGX Spark recipe and the Glimmer row in `BENCHMARKS.md`/`AGENTS.md`/`README.md` with the measured numbers; run `qsc_parity` + `glimmer_cuda_parity` once more; commit `perf,docs(glimmer,dgx-spark): Round 3 W4A4 smallm64 & sk=1 dispatch, updated GB10 benchmarks`.

## Self-review notes

Spec coverage: §5.1 kernel -> Task 1; §5.2/5.3 dispatch + greedy-argmax -> Task 2; §5.4 verification split across all three (unit bit-exact T1, integration T2, live T3); §6 builder calls -> Task 3 Step 2 measures both. Review Focus #1 maps to Task 2's single-`sk`-per-projection design and the `plane*1` scratch test; #2/#3 to Task 1's test matrix (`320` rows, `8704` rows) and the `mt_ok` barrier rule; #4 to the greedy-argmax edit in Task 2; #5 to the `sk==1` -> `out_ptr` path already present in the existing `(1u32, out_ptr)` branches (Task 2 must keep them).
