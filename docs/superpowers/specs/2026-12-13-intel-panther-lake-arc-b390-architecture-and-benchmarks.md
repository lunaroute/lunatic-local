# Intel Panther Lake (Arc B390 / `Xe3`) Vulkan Qwen4, Swift-Qwen4, DFlash 2 & Qwen 3.5/3.6 Architecture, Fixes & Multi-Context Benchmarks

**Date:** 2026-12-13  
**Commits:** `99a6532` (PR #21 — Intel Panther Lake / Arc B390 fixes, explicit SIMD32, DFlash 2, Swift-Qwen4, FP16 GDN & BurstEdit) & `653eeee` (PR #25 — Arc B390 multi-context-length recipes)  
**Hardware:** Intel Core Ultra X7 358H / Arc B390 (`Xe3` iGPU, 35 W PL1 / 60 W PL2 laptop, 30 GiB unified RAM, `ttm.pages_limit=5997757` → `23.16 GiB` Vulkan `DEVICE_LOCAL` heap, `102 GB/s` streaming ceiling, Mesa 26.2.5 ANV Vulkan 1.4, `VK_KHR_cooperative_matrix` `8×16×16` SIMD16, 48 KiB SLM)  
**Models Tested Live:** `Qwen4-35B-A3B-UD-IQ4_XS` (+ shard-2 `IQ4_NL` Engram PLE + `blk.40` MTP), `Qwen3.5-35B-A3B-MTP` (`UD-IQ4_XS`), `Qwen3.6-35B-A3B` (`UD-IQ4_XS`), `Qwen3.5-4B` (`Q4_K_M`), `Flint-v1.1-NVFP4`, plus full synthetic GGUF end-to-end GPU test suites for **Qwen4 DFlash 2** (`block_size = 8`, `ReplaySSM`, `T > 0` rejection sampling) and **Swift-Qwen4** (`GSQ-RCO` `IQ3_S`, standalone `engram/*.gguf_file`, `Strata_mtp`, sparse QSA) across all 23 canonical formats.

---

## 1. Summary of Intel Panther Lake (`Xe3`) Fixes & Upgrades

### 1.1 Explicit SIMD32 Compute Default on Intel Xe2/Xe3 (`crates/vk/src/device.rs`)
- Intel ANV exposes variable compute subgroup sizes (`min_subgroup_size = 16`, `max_subgroup_size = 32`). Without an explicit `VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT` / `required_subgroup_size = 32`, heavy multi-token shaders (such as `M = 8` GEMVs with 128-bit loads) can silently compile as SIMD16, corrupting 32-lane butterfly reductions (`subgroupShuffleXor(..., 16u)`).
- **Fix:** When `has_ssc && ssc.min_subgroup_size < 32 && ssc.max_subgroup_size >= 32` (and `LUNATIC_VK_SUBGROUP_SIZE` is unset/auto), default `required_subgroup_size` to `32` (preserving native Wave64 on AMD RDNA 3/3.5 where `min_subgroup_size >= 32`).
- **Impact:** Eliminates silent SIMD16 corruption in `M=8` verify and boosts `Qwen4-35B-A3B` on Arc B390 from `31.37 → 32.44 t/s` (`M=1`) and `98.67 → 109.87 t/s` (`M=8`).

### 1.2 Narrow `8×16×16` XMX & `16×16×16` WMMA CoopMat Tiles (`crates/kernels/src/qwen4.rs`, `qwen4_dflash2_gpu.rs`, `dflash_gpu.rs`)
- `pipe_q4_mm_acc` previously hardcoded `wg = 128, sg_m = 2` (`SG_N = 4`) for small tiles like `(64, 16)` / `(32, 8)`, yielding `CN = (BN / 4) / 16 = 0` (silent zero-output GEMMs on Intel Xe3 and RDNA 3.5).
- **Fix:** Split Wave32 WMMA, macOS Metal, and Intel Xe SIMD16 paths with explicit tile divisibility assertions (`bm % 8 == 0 && bn % 16 == 0` for Xe3; `bm % 16 == 0 && bn % 16 == 0` for RDNA 3.5) and automatic `(wg, sg_m)` selection guaranteeing `RM >= 1 && CN >= 1`. Updated non-macOS `Qwen4DFlash2Gpu` (`bm = 64, bn = 16`) and `DFlashGpu` (reusing `p16` as `p8`) to avoid Metal-only `BN = 8` tiles.
- Added narrow-tile `(64×16)` and `(32×16)` parity checks to `crates/kernels/tests/qwen4_mm.rs`.

### 1.3 Qwen4 DFlash 2 & Swift-Qwen4 Shader/Runtime Fixes (`qwen4_ops.{comp,metal}`, `qwen4_pf_ops.{comp,metal}`, `qwen4_dflash2_gpu.rs`, `qwen4_gpu.rs`)
- **`Q4_OP_PACK_TAP_F16` ABI unification:** Standardized push constants to `(a0 = H, a1 = n_taps * H, a2 = tap_idx * H, a3 = src_f16)` across `qwen4_ops.comp`, `qwen4_gpu.rs`, `qwen4_prefill.rs`, and `qwen4_ops.metal` (eliminating OOB GPU writes during tap capture).
- **`PF_OP_RMS_NORM_F16` buffer bindings (`qwen4_dflash2_gpu.rs`):** Fixed shifted argument order so `i_enc_norm` binds at slot 2 and `i_ctx_f16` at slot 3 (previously wrote into 16-byte `i_dummy` on both Vulkan and Metal).
- **DFlash 2 kernels (`qwen4_ops.{comp,metal}`):**
  - Fixed `Q4_OP_DF2_CONV` reversed tap lag (`lag = ki` matching `qwen4_ops.metal`) and missing residual add when `side == 1 && has_norm == 0`.
  - Fixed `Q4_OP_DF2_ATTN_RING` and `Q4_OP_DF2_KV_COMMIT` sliding-window bounds (`[win_lo, ctx_len)`), `% win` ring indexing, `exp2` softmax, and `hd = 64 / 128` support.
  - Added `memoryBarrierBuffer()` before cross-thread `b3f` reads in `Q4_OP_DF2_INIT_BLOCK`.
  - Clamped `Q4_OP_DF2_SWIGLU_F16` output to finite FP16 (`[-65504.0, 65504.0]`) in both Vulkan and Metal to prevent `gate * up` FP16 `±Inf → NaN` blowups on outlier activations.
- **Swift-Qwen4 / Qwen4 MTP & dynamic-GQA fixes:**
  - Guarded `Q4_OP_HC_LO_SILU_Q` and `PF_OP_HC_LO_SILU_F16` inject reads with `stride >= lr + hc` (required for MTP blocks where `hc_attn_down_inject` has `rows == lr`).
  - Added missing `Item::Copy` of `i_mtp_tok_emb_a` (offset `e * 4`) → `i_mtp_tok_emb` in `Qwen4Gpu`'s sequential `cmd_mtp_acc_and_draft` path (restoring exact `M=2` MTP acceptance parity).
  - Fixed Intel XMX QSA decode split-K Y-grid (`m * nkv * (nh / nkv).div_ceil(8)`) for `gqa > 8`.

### 1.4 Qwen 3.5/3.6 & Flint Parity (`deltarule.comp`, `qwen35_gpu.rs`, `qwen35_prefill.rs`, `suffix.rs`, `flint_gpu.rs`, `serve/src/lib.rs`)
- Replaced hardcoded `48u` with `gl_NumWorkGroups.x` in `deltarule.comp` (fixing `GpuDecode` for models with `n_v_heads != 48`, raising Qwen3.5 Dense `GpuDecode` vs `Qwen35Gpu` cosine from `-0.099` to `0.999325`).
- Gated `Qwen35Gpu`'s Intel XMX `hd=256` attention path on `hd == 256` (fixing `qwen35_moe_all_23_quants_decode_and_prefill_parity`, `cos = 1.000000`).
- Enabled **FP16 GDN state (`gdn_f16`, opt-out `QWEN35_GDN_F32=1`)** across `Qwen35Gpu` and `Qwen35Prefill`, and wired **OpenAI `"prediction"` `BurstEdit`** (`SuffixDrafter::with_prediction`) for both `Qwen35Gpu` and `FlintGpu`.
- Fixed GPU test skip gates in `qwen4_q4km.rs` and `all_models_23_quants.rs` from `g.subgroup.1 >= 32` (min subgroup size = `16` on Intel Xe, which silently skipped tests!) to `g.subgroup.2 >= 32` (max subgroup size), and added a direct non-degenerate `DFlash2::propose_block` assertion.

---

## 2. Verified Multi-Context-Length Benchmarks (Arc B390, 35 W Laptop)

### 2.1 Qwen4-35B-A3B (`UD-IQ4_XS` + `IQ4_NL` PLE, `ctx=131072`, `20.90 GiB` GPU)

#### GPU Kernel Depth Scaling (`perf_qwen4 --ctx 131072 --pos <N> --profile`)

| Context Depth (`pos`) | `M=1` Full Step (GPU) | `M=8` Verify Step (GPU) | `qsa_idx_topk` (`M=1` / `M=8`) | `q6kp_lm_head` (`M=1` / `M=8`) | `gdn_deltarule` (`M=1` / `M=8`) |
|---|---:|---:|---:|---:|---:|
| **`0` (`ctx=8K`, `19.56 GiB`)** | **`30.82 ms` (`32.44 t/s`)** | **`72.81 ms` (`109.87 t/s`)** | `0.09 / 0.09 ms` | `2.90 / 4.40 ms` | `1.03 / 4.57 ms` |
| **`16,384` (`ctx=128K`, `20.90 GiB`)** | **`33.06 ms` (`30.24 t/s`)** | **`76.22 ms` (`104.96 t/s`)** | `0.79 / 2.67 ms` | `2.94 / 4.39 ms` | `1.09 / 4.93 ms` |
| **`32,768` (`ctx=128K`, `20.90 GiB`)** | **`32.69 ms` (`30.59 t/s`)** | **`78.32 ms` (`102.14 t/s`)** | `1.13 / 4.92 ms` | `2.96 / 4.35 ms` | `1.22 / 4.78 ms` |
| **`65,536` (`ctx=128K`, `20.90 GiB`)** | **`34.03 ms` (`29.39 t/s`)** | **`82.13 ms` (`97.41 t/s`)** | `1.81 / 9.53 ms` | `2.97 / 4.34 ms` | `1.10 / 4.76 ms` |
| **`125,000` (`ctx=128K`, `20.90 GiB`)** | **`34.51 ms` (`28.98 t/s`)** | **`91.11 ms` (`87.81 t/s`)** | `3.00 / 17.63 ms` | `2.93 / 4.34 ms` | `1.08 / 4.64 ms` |

#### End-to-End Prefill, Decode, NIAH & BurstEdit (`512 → 125K`)

| Prompt Length | Mode | Prefill (`pp`) | TTFT | Decode (`tg`) | Verification |
|---|---|---:|---:|---:|---|
| **`512` tok** | `perf_qwen4` / HTTP | **`928.5 t/s`** *(846.0 HTTP)* | `0.55 s` | **`47.51 t/s`** *(MTP `31/33`, `parity=true`)* | Warm serve prose: `40.43 t/s` wall |
| **`2,048` tok** | `perf_qwen4` / HTTP | **`1,297.0 t/s`** *(1,238.5 CLI)* | `1.56 s` | **`36.07 t/s`** *(thermal-soaked HTTP)* | NIAH PASS |
| **`8,177` tok** | HTTP SSE (`--ctx 131072`) | **`1,288.9 t/s`** | `6.34 s` | **`34.52 t/s`** *(128 tok)* | NIAH PASS |
| **`16,381` tok** | HTTP SSE (`--ctx 131072`) | **`1,299.7 t/s`** | `12.60 s` | **`37.57 t/s`** *(128 tok)* | NIAH PASS |
| **`32,781` tok** | HTTP SSE (`--ctx 131072`) | **`1,285.3 t/s`** | `25.50 s` | **`32.77 t/s`** *(128 tok)* | NIAH PASS |
| **`65,581` tok** | HTTP SSE (`--ctx 131072`) | **`1,268.9 t/s`** | `51.68 s` | **`31.45 t/s`** *(102 tok)* | README `@76.7K`: `851.3 t/s`, NIAH PASS |
| **`120,115` tok** | HTTP SSE (`--ctx 131072`) | **`1,239.4 t/s`** | `96.92 s` | **`33.37 t/s`** *(128 tok)* | NIAH PASS |
| **`125,000` tok** | `perf_qwen4 --long-test 125000` | **`719.2 t/s`** *(README)* | `173.81 s` | **`41.48 t/s`** *(MTP `acc=3/3`)* | `needle_582139=true`, `20.90 GiB` |
| **BurstEdit** | HTTP `"prediction"` (`129 tok`) | — | `0.30 s` | **`82.43 t/s`** *(69.44 wall)* | 100% lossless `M=8` `ReplaySSM` |
| **`/v1/systemone`** | HTTP (`noul` + `choice`, 2 Qs) | — | **`567.5 ms`** | — | `dup=0.9837`, `billing=0.9991` |

### 2.2 Qwen3.5-35B-A3B-MTP & Qwen3.6-35B-A3B (`ctx=131072`, `gdn_f16` + `Q8_0` KV + SIMD32)

| Prompt Depth | `Qwen3.5-35B-A3B-MTP` `pp` / TTFT | `Qwen3.5-35B-A3B-MTP` `tg` / NIAH | `Qwen3.6-35B-A3B` `pp` / TTFT | `Qwen3.6-35B-A3B` `tg` / NIAH |
|---|---:|---:|---:|---:|
| **`503` tok (`512`)** | **`1,040.6 t/s`** (`0.48 s`) | **`45.58 t/s`** (`PASS`) | **`956.3 t/s`** (`0.53 s`) | **`31.46 t/s`** (`PASS`) |
| **`2,057` tok (`2K`)** | **`1,267.7 t/s`** (`1.62 s`) | **`46.91 t/s`** (`PASS`) | **`1,135.7 t/s`** (`1.81 s`) | **`30.95 t/s`** (`PASS`) |
| **`8,289` tok (`8K`)** | **`1,207.9 t/s`** (`6.86 s`) | **`42.11 t/s`** (`PASS`) | **`1,073.5 t/s`** (`7.72 s`) | **`29.01 t/s`** (`PASS`) |
| **`16,616` tok (`16K`)** | **`1,038.1 t/s`** (`16.01 s`) | **`39.06 t/s`** (`PASS`) | **`901.2 t/s`** (`18.44 s`) | **`26.81 t/s`** (`PASS`) |
| **`33,221` tok (`32K`)** | **`781.9 t/s`** (`42.49 s`) | **`34.76 t/s`** (`PASS`) | **`645.4 t/s`** (`51.48 s`) | **`23.21 t/s`** (`PASS`) |
| **`66,472` tok (`64K`)** | **`462.7 t/s`** (`143.66 s`) | **`25.98 t/s`** (`PASS`) | **`400.7 t/s`** (`165.91 s`) | **`18.45 t/s`** (`PASS`) |
| **BurstEdit (`prediction`)** | — | **`100.73 t/s`** *(83.0–89.9 wall)* | — | **`87.59 t/s`** *(74.41 wall)* |

### 2.3 Dense Qwen 3.5 & Flint v1.1 Checks
- **`Qwen3.5-4B` (`Q4_K_M`, `gdn_f16` + `Q6KP`):** **`33.70 t/s`** end-to-end HTTP wall *(up from `33.48 t/s` pre-`gdn_f16` and `31.63 t/s` pre-`Q6KP`)*.
- **`Flint-v1.1-NVFP4` (OpenAI `"prediction"` BurstEdit):** **`90.26 t/s`** end-to-end HTTP wall *(warmed `160 tok`)*.

---

## 3. Verification
- Full `cargo test --release --workspace --locked -- --skip bench_` on Intel Arc B390 (Mesa 26.2.5 ANV): **0 failures** across all crates (`6/6 qwen4_q4km`, `4/4 all_models_23_quants`, `qwen4_mm` incl. `64×16`/`32×16`, `q6kp_screen`, `qwen35_ops`, `flint_ops`, `inkling_ops`, `vit_ops`).
- `cargo check --workspace --no-default-features --locked`: clean pass.
- GitHub Actions CI (`Linux x86_64 Vulkan + CUDA sm_120a + sm_86` and `macOS Apple Silicon Native Metal 4`): green on PR #21 (`99a6532`) and PR #25 (`653eeee`).

See [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md`](../../../recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md) and [`recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md`](../../../recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md) for runnable serving and profiling commands.
