# Inkling 2 Mini `sm_120a` Phase 2 Kernel Optimization Design

## Goal

Push `lunatic-local` on RTX 5090 (`sm_120a`) well past Phase 1 (`436.5 tok/s` `tg128`, `16,901 tok/s` `pp4096`, `11,752 tok/s` `128K` prefill on the 575W Vast card) by targeting the four largest remaining bottlenecks identified in Phase 1's RTX 5090 `nsys` kernel traces, with zero accuracy regression (`PPL ~ 3.40`, lossless `bs=8 == m=1` parity, `512K` NIAH `PASS=true`).

| Metric (same 575W Linux RTX 5090) | `v0.1.0` | Phase 1 (`4dddd1c`) | Phase 2 Target |
| --- | ---: | ---: | ---: |
| Decode (`tg128`, DSpark `bs=8`) | `361.3 tok/s` | `436.5 tok/s` | **`485–535+ tok/s`** *(~530–580 retail)* |
| Short prefill (`pp4096`) | `12,355 tok/s` | `16,901 tok/s` | **`19,000–21,500+ tok/s`** |
| Long prefill (`128K` = `131,072`) | `6,239 tok/s` | `11,752 tok/s` | **`14,000–15,800+ tok/s`** |

## Four Phase 2 Pillars

### 1. Load-Time Pre-Swizzled MoE Weights & Scales (`inkling2_moe_sm120.cu`, `weights.rs`, `runner.rs`)

- **Bottleneck (`nsys`):** MoE (`w13_swiglu` + `w2`) consumes 50% of `tg128` (`6.40 ms/round`) and 55% of `pp4096`. Each warp issues 4 strided 32-bit loads for `ra[0..3]` and reads `sfa` scales across 16 rows (`4B` per 32B GDDR7 sector in NVFP4 = 87.5% waste; `1B` per 32B sector in MXFP8 = 96.9% waste).
- **Design (0 extra VRAM, bit-identical math):**
  - Repack `w13` and `w2` codes on GPU at load time via `ink2_repack_moe_codes_mma` into `[n_experts, rows / 16, k_steps, 32] uint4` (`512B` contiguous per `(m_tile16, ks)`), turning `ra[0..3]` into **one 100%-coalesced `uint4` load per lane**.
  - Repack NVFP4 scales via `ink2_repack_nvfp4_scales_mma` into `[n_experts, rows / 16, k64_steps, 16] uint32_t` (`64B` = 2 contiguous 32B sectors vs 16 sectors = **8× less scale traffic**).
  - Repack MXFP8 scales via `ink2_repack_mxfp8_scales_mma` into `[n_experts, rows / 16, k32_steps / 2, 16] uint16_t` (`32B` = 1 contiguous sector per 2 `ks` steps = **32× less scale traffic**).
  - Gate repacked layout on `(a._pad & 1) != 0` in `Ink2MoeNvfp4Args` / `Ink2MoeMxfp8Args` so direct kernel tests with raw tensors keep working and repacked vs raw bit-identity is directly testable.

### 2. Coalesced `cp.async` `BF16` Small-`M` Kernel for `W_o` (`inkling2_mtp.cu`, `weights.rs`, `runner.rs`)

- **Bottleneck (`nsys`):** cuBLAS `m = 8` BF16 `W_o` (`[2304, 3072]`) runs at 386 GB/s (`18.4 µs × 48 = 0.88 ms/round`, 21% of GDDR7 peak).
- **Design:** Add `ink2_bf16_gemv_m1` (`M == 1`, 4-warp `uint4` coalesced BF16 GEMV) and `ink2_bf16_gemm_m16` (`2 <= M <= 16`, `N_TILE = 16, K_TILE = 64`, double-buffered `16B` `cp.async.cg` into `s_w[2][16][72]` + `HMMA.16816.BF16` with trailing WAR barrier; `M > 16` stays on cuBLAS). Keeps `W_o` 100% exact `BF16` while cutting `W_o` decode latency ~2×. Also add the Phase 1 deferred alignment guard in `LinearWeightRef::launch_w8a16`.

### 3. Fused `ink2_ctrl_up_rmsnorm_batched` & Audited `PDL` (`inkling2_norm_res.cu`, `inkling2_moe_sm120.cu`, `runner.rs`)

- **Fused Controller Epilogue:** Fuse `ink2_ctrl_up_batched` + `ink2_rms_norm_batched3` (`96` launches/round) into `ink2_ctrl_up_rmsnorm_batched` (`grid = [n_rows, 1, n_mods], block = [256, 1, 1]`), loading `s_lat[64]` once per `(tok, mi)` instead of 144×, keeping mixed gate outputs in registers (`float vals[9]`), and writing RMS-normed BF16 directly to `norm_outs[mi]` without touching global `ctrl_outs`.
- **Audited `PDL` (`CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION`):** Add `lf_pdl_wait()` / `lf_pdl_launch()` to `w13_swiglu` and `w2` (NVFP4 & MXFP8) and launch the audited 5-stage MoE + `moe_combine_sconv_2d` chain via `self.launch_pdl(...)` (`pdl: true`), overlapping CTA tail drain across all 48 visits (`240` transitions/step).

### 4. Double-Buffered `KT = 64` Key Tiles in `ink2_gqa_prefill_fp8_tc` (`inkling2_attn.cu`)

- Upgrade `ink2_gqa_prefill_fp8_tc` from `KT = 32` to **`KT = 64`** (`s_k[2][64][144]` + `s_v[2][64][128]` + `s_vt[128][72]` + `s_rp4[128][2]` = `48,128 B < 48 KiB` static smem):
  - Cuts CTA-wide `__syncthreads()` barriers and `64`-float `o[dp] *= alpha` online-softmax rescales in **half** across 128K–512K keys.
  - Runs 2 back-to-back `QMMA.SF.16832` `m16n8k32` steps per `dp` in `O += P V` (`32` consecutive Tensor-Core MMAs per tile).

## Validation Gates

1. **Local `sm_75` + `compute-sanitizer --tool racecheck`:**
   - Bit-exact parity between repacked (`_pad = 1`) and raw (`_pad = 0`) NVFP4 & MXFP8 MoE (`M = 1, 8, 220`).
   - `ink2_bf16_gemv_m1` & `ink2_bf16_gemm_m16` parity vs CPU F32/cuBLAS (`cos > 0.9999`) + `racecheck` `0 hazards`.
   - `ink2_ctrl_up_rmsnorm_batched` & `PDL` looped runner parity + `KT = 64` `ink2_gqa_prefill_fp8_tc` oracle parity + `racecheck` `0 hazards`.
2. **Rented US 575W Linux RTX 5090 (`sm_120a`, non-WSL2 `.02`/`.05`/`.07` driver, immediate teardown):**
   - `perf_inkling --verify-parity`, `--ppl`, `tg128`, `pp512`, `pp4096`, `128K` prefill, and `512K` NIAH (`739184` `PASS=true`), plus updated `README.md` & recipe.
