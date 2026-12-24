# Muse Glimmer 1.5 30B on NVIDIA DGX Spark (`GB10`, `sm_121a`) — Round 3: `W4A4`/`W4A16` Decode-Kernel Bandwidth — Design

**Date:** 2026-12-24  
**Target Hardware:** NVIDIA DGX Spark (`sparky1` · `NVIDIA GB10`, `sm_121a`, `48` SMs, `121.69 GiB` unified LPDDR5x @ `233.5 GB/s` measured 48-SM streaming read)  
**Builds On:** branch `2026-12-22-gb10-glimmer-nvfp4` @ `9d41333` (Round 2)

---

## 1. Intent & Why

Round 2 left a `TREE=32` `DFlash-2` round at **`85.5 ms`** (`propose 9.4` + `verify 75.1` + `commit 1.0`) against a `70.9 ms` weight-stream floor, and plain `M = 1` at `94.4%` of the measured bus. An `nsys --cuda-graph-trace=node` profile of the Round-2 build (`NVFP4` HF, 37 rounds) shows where the gap is:

| Kernel (decode / verify path) | ms / round | Share | Measured bandwidth |
|---|---:|---:|---|
| `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` (`ffn_gu` + `ffn_down`) | `52.3` | `64%` | `ffn_gu` (`grid=[1248]`, `sk=1`) **`187 GB/s`**; `ffn_down` (`grid=[208,1,2]`, `sk=2`) **`130 GB/s`** incl. partials |
| `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` (`qkvg` + `w_o`) | `15.3` | `19%` | `qkvg` (`grid=[68,1,2]`, `sk=2`) `158 µs`; `w_o` (`grid=[52,1,2]`, `sk=2`) `78 µs` |
| attention, norms, SwiGLU-quant, Split-K reduce, drafter | `13.5` | `17%` | — |

Both GEMM kernels are below the `233.5 GB/s` streaming ceiling, and for the same reason: the 2-warp `BN = 32` `W4A4` kernel launches `1248` CTAs on `48` SMs = **26 waves**, and `w_o`/`ffn_down`-shaped grids (`52`/`104` CTAs) sit at `1.08–2.17` waves so the last wave runs with most SMs idle. The `W4A16` kernel has the same tail-wave problem at `52`/`68` CTAs, and both `sk=2` paths pay an extra `qsc_splitk_reduce_f32` launch (`~0.4 ms/round` total).

The 8-warp `smallm128` kernel tried in Round 2 fixed the wave count but added `416` `cp.async` + `__syncthreads()` barriers per layer and lost `-4.1 ms/round`. The fix is a kernel that widens each CTA **without** a K-loop barrier.

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **`qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120` (`W4A4`, `M <= 32`):** a 4-warp (`128`-thread) `BN = 64` variant of the existing zero-barrier 2-warp kernel. Four warps share one `x_fp4` read through registers (`__shfl_sync` broadcast, no SMEM, no K-loop `__syncthreads()`), each warp keeps its own `q_cur`/`q_nxt` weight prefetch. CTA count halves (`ffn_gu`: `1248 -> 624` = `13` waves; `ffn_down`: `208 -> 104`). Target: `ffn_gu` `187 -> 210+ GB/s`, `ffn_down` at `sk=1` (`104` CTAs = `2.17` waves; `104 = 48·2 + 8` still has a short tail, so `sk=1` is the default and `sk=2` is kept only if measured faster).
2. **`w_o` and `ffn_down` `sk=1` by default on `Sm::Sm121a`:** with half the CTAs, `want_sk` for `gn32 < 2·sm_count` drops from `4`/`2` to `1` unless the live A/B shows `sk=2` winning. Removes the `qsc_splitk_reduce_f32` launch and the `2×` partial-plane write on these two projections.
3. **`qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` (`W4A16`, `M <= 64`):** `qkvg` (`68` CTAs) and `w_o` (`52` CTAs) at `sk=2`. Same treatment at the dispatch level first: measure `sk=1` vs `sk=2` on `sparky1`; if `sk=1` is faster (likely, since `68` and `52` are both under `1.5` waves), make it the default and skip the reduce.
4. **Pin by measurement:** every default change in this spec is kept only if a 3-trial fresh-process A/B on `sparky1` shows a net `tok/s` gain at equal output (`24/24` `scripts/glimmer_quality.py`, `16/16` `32/32` `64/64` `--gpu-parity`).

### Non-Goals
- `.qsc` low-bit kernels (`iq3s`/`iq3xxs`/`iq2*`): `qsc_gemm_imma32_iq3s_m16_tc` at `624` CTAs takes `1.05 ms` and is compute-bound on grid-LUT dequantization. Fixing it is a separate unpack-schedule rewrite (per-superblock SMEM LUT instead of per-lane shuffles); it moves `UD-IQ2_M`/`UD-IQ4_XS`, not `NVFP4`.
- `128×128` prefill kernels (prefill is `2.7k tok/s`; not the bottleneck).
- Any change to `Sm::Sm120a` / `Sm::Sm86` dispatch or kernels.

### Anti-Goals
- `ptxas` stack or register spills on `-arch=sm_121a` (`0` required).
- Any change to numerics: the new kernel computes the same `OMMA.SF.16864` `m16n8k64` products in the same per-`K=64` order; the only change is how many warps cooperate on a CTA and how `x` reaches them. Parity is bit-exact vs `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` on identical inputs.
- Regressing `M = 1` plain decode (currently `14.77 tok/s` `NVFP4`).

## 3. Constraints

- `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` clean; `-- --test-threads=1` for GPU tests on `sparky1`.
- `0` `ptxas` spills on `sm_121a` for every entry point in `qsc_gemm_imma.cu`.
- Discrete `Sm::Sm120a`/`Sm::Sm86` keep the current `smallm` / `sk` dispatch.

## 4. Approaches Considered

1. **Selected — 4-warp `BN = 64` register-shared `W4A4` + `sk=1` dispatch on the small grids.** Halves CTA count (so `ffn_gu` fits `13` whole waves and `ffn_down`/`w_o` run `2.17`/`1.08` waves at `sk=1` with no reduce), adds zero K-loop barriers (`x` moves by warp shuffle), and keeps the exact MMA order so parity is bit-exact.
2. **Rejected — 8-warp `smallm128` with SMEM staging** (Round 2): `416` barriers/layer, measured `-4.1 ms/round`.
3. **Rejected — persistent-CTA kernel (`48` CTAs, each loops over tiles).** Would eliminate tail waves entirely but needs a different accumulator layout and a K-loop-carried epilogue; larger rewrite, and the `13`-wave `ffn_gu` case gains little from it.

## 5. Detailed Design

### 5.1 `qsc_gemm_nvfp4_w4a4_rep_smallm64_sm120` (`crates/cuda/cu/qsc_gemm_imma.cu`)

- `grid = [ceil(N / 64), 1, split_k]`, `block = [128, 1, 1]`, `__launch_bounds__(128, 4)`.
- `mt = blockIdx.x * 4 + wid` (`wid = 0..3`): each warp owns `16` output rows, as today; the CTA covers `64`.
- `x_fp4` + `x_sf`: lane `lane` of warp 0 issues the `__ldg` for `(ks, lane)`; the four warps exchange via `__shfl_sync` across a 32-lane group is not possible across warps, so instead: **all four warps issue the same `__ldg(x_fp4 + ks*32 + lane)`**. The loads hit L2 (the `x` tile is `≤ 4 KB` per `K=64` slice, resident after warp 0's fetch), so the extra three loads are L2 hits, not DRAM traffic. This is the key difference from the SMEM design: no barrier, and L2 absorbs the duplication. (`nsys` will confirm via unchanged DRAM bytes.)
- Weight path unchanged per warp: `q_cur`/`q_nxt` `ld.global.cs.v4.u32` + `sfa_cur`/`sfa_nxt` prefetch, `OMMA.SF.16864` on `acc[n_mb][4]`.
- Epilogue: reuse the existing coalesced `float4` SMEM transpose (`s_ep4[16][33]` per warp group; at `BN = 64` use `s_ep4[16][69]`, `4.4 KB`) with one `__syncthreads()` after the K-loop only — same as the current kernel's epilogue barrier count.
- Keep `qsc_gemm_nvfp4_w4a4_rep_smallm_sm120` as the `Sm::Sm120a`/`Sm::Sm86` default; new kernel dispatches on `Sm::Sm121a` for `1 <= m <= 32`.

### 5.2 Dispatch (`crates/cuda/src/qsc_cuda.rs`, `launch_prequant_w4a4`, `Sm::Sm121a` branch)

- **`sk = 1` band is `[sm_count, 3·sm_count)` CTA-count — i.e. `48 <= ctas < 144` on GB10 — for both `W4A4` and `W4A16`, keyed on the CTA count of the grid actually launched (`gn64` for `W4A4` `smallm64`, `gn128` for `W4A16`).** Sub-1-wave grids (`ctas < 48`) keep the existing Split-K heuristic unchanged (these are the `DFlash-2` `w_kv_commit` (`16`), `w_o` (`32`), `conv_proj` (`4`) and Qwen4 router/indexer projections — forcing `sk=1` there would idle `16–44` SMs). Grids `>= 144` CTAs keep the existing heuristic.
  - With `BN = 64`: `ffn_gu` `gn64 = 624` (`>= 144`, heuristic yields `sk=1` since `624 = 13·48` divides evenly), `ffn_down` `gn64 = 104` (`sk=1`).
  - `W4A16` (`gn128`): `qkvg` `68 -> sk=1`, `w_o` `52 -> sk=1`.
  - Apply the same rule in `launch_nvfp4_w4a16_greedy_argmax` (`qsc_cuda.rs:~1480`), which duplicates the `W4A16` `want_sk` check and currently disables fused argmax whenever `want_sk > 1`; with `w_o`-class heads at `sk=1` the fused argmax path becomes reachable on GB10 where it wasn't before.
- Launch `[gn64, 1, sk]` with `[128,1,1]`; `qsc_splitk_reduce_f32` only when `sk > 1`.
- **`33 <= m <= 64` stays on the existing 2-warp `qsc_gemm_nvfp4_w4a4_rep_m64_sm120` (`[gn32, 1, sk]`, `[64,1,1]`)** — not changed to `BN = 64` (a `BN=64` `m64` variant needs 32 FP32 accumulators/thread and separate spill tuning). It **shares the same `sk` decision** as the `m <= 32` path (compute `sk` once from the projection's row count, then pick `gn64`/`smallm64` or `gn32`/`m64` by `m`), so `ffn_down` runs the same Split-K reduction tree at `M=1` and `M=64`. This keeps `64/64 --gpu-parity` bit-exact and lets `TREE=64` / `BurstEdit` benefit from `sk=1` on `ffn_down` too.
- The fallback heuristic above the band tests the launched CTA count (`gn64` for `smallm64`, `gn32` for `m64`), not `gn32` for both.

### 5.3 `W4A16` `sk` on `qkvg` / `w_o` (`launch_prequant_w4a4`'s `W4A16` branch)

- Same `[sm_count, 3·sm_count)` band as §5.2, keyed on `gn128`: `qkvg` (`68`) and `w_o` (`52`) both land in it and go to `sk=1`; no kernel change. (`launch_nvfp4_w4a16_greedy_argmax` adopts the identical rule — see §5.2.)

### 5.4 Verification

- Unit: `qsc_parity` test `qsc_nvfp4_smallm64_bit_exact_vs_smallm_and_sk1` — for `rows in [256, 320, 6656]`, `cols in [256, 6656]`, `m in [1, 8, 16, 32]`: launch `smallm` (`sk=1`, `[gn32,1,1]`, `[64,1,1]`) and `smallm64` (`[gn64,1,1]`, `[128,1,1]`) on the same prequantized `x_fp4`; assert **max abs diff `== 0.0`** (bit-exact), and that `smallm64` at `sk=2` matches `sk=1` within `1e-3`.
- Integration: `glimmer_cuda_parity` `glimmer_tree32_zero_sync_greedy_parity` unchanged (64/64 etc.).
- Live (`sparky1`): `GLIMMER_PROFILE=1` before/after on `NVFP4` HF (`TREE=32`): target `verify` `75.1 -> ≤ 67 ms`; `perf_glimmer --n-gen 512` 3 trials median; plain `M=1` must not regress; `nsys` DRAM bytes unchanged and `ffn_gu` kernel time `711 -> ≤ 630 µs`.

## 6. Builder Calls Left Open

- Whether `ffn_down` (`104` CTAs at `BN=64`) is faster at `sk=1` (`2.17` waves, short tail) or `sk=2` (`208` CTAs = `4.33` waves, plus reduce). Measure both inside the `[48, 144)` band; if `sk=2` wins for `ffn_down` specifically, narrow the band to `[48, 96)` for `W4A4` and record why.
- Whether the `W4A16` kernel also wants a `BN = 256` variant (`w_o` at `26` CTAs) — out of scope unless `sk=1` alone doesn't close the `w_o` gap.
