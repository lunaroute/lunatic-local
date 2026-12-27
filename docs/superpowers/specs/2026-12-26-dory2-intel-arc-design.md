# Dory 2.0 4B on Intel Arc Vulkan — design (2026-12-26)

## Intent

Make NVIDIA Dory 2.0 4B (`dory2`, BF16 GGUF) run correctly and as fast as the Intel Arc
Xe2/Xe3 iGPU allows through the existing Vulkan engine, and measure the result.

## Diagnosis (measured)

The engine is already correct on Intel Arc. With the engine's `DORY2_NO_WMMA=1` opt-out, all 29
`dory2_gpu` tests pass on an Arc B390, including the 576-token llama.cpp fixture parity. The seven
failures on `main` come from the engine selecting its cooperative-matrix prefill GEMM whenever
`gpu.coopmat.supported` is true. That is true on Intel, but the `DORY2_WMMA` shader path is written
for RDNA's 16×16×16 F16 fragments (`coopmat<float, …, 16, 16, …>`), while Intel XMX exposes
8×16×16. The mismatched fragment shape produces garbage (`max abs diff 3.4`) rather than an error.

The 32-lane subgroups the kernels require are granted by ANV through `subgroupSizeControl`.

## Approaches

1. **Gate the cooperative-matrix GEMM on the tile shape** (`coopmat.f16_m == 16`), the way
   `kernels::qwen4::use_qsa_wave32` gates RDNA-only paths elsewhere. One condition; Dory runs
   correctly on Intel with the scalar tiled GEMM (OP 13 without `DORY2_WMMA`).
2. **Write an XMX 8×16×16 OP 13 variant**, reusing the Intel XMX GEMM pattern already tuned on
   this chip in `crates/vk/shaders/qwen4_mm.comp` (SIMD16 subgroups, `SWAP_GRID` L2 reuse,
   zero-spill register budget). This accelerates multi-row prefill only; single-token decode is
   bandwidth-bound and unaffected.
3. **Reject Intel explicitly.** Rejected: the engine works once the GEMM selection is right.

## Decision

Approach 1 lands first as a correctness fix, with a unit test that fails on a device whose only F16
cooperative-matrix shape is not 16×16×16. Approach 2 is built only if the measured prefill on the
real checkpoint shows the scalar GEMM is the limiting stage; the design is then a Dory-specific
OP 13 variant compiled under a new define, selected by `coopmat.f16_m == 8`, and verified against
the scalar GEMM and the CPU reference. Decode speed is reported as measured, not promised.

## Non-goals

The Metal and CUDA engines, `dory2.metal`-only ops (16/17), model semantics, KV modes.

## Verification (measured on an Arc B390, Core Ultra X7 358H)

- `cargo test --release --locked -p model --test dory2_gpu`: **29/29 pass** without
  `DORY2_NO_WMMA` (7 failed before the gate). `wmma_gemm_is_selected_only_for_rdna_16x16x16_tiles`
  pins the selection rule with mocked caps, so CI covers it without a GPU.
- Real checkpoint (`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`, 8.31 GiB at 4K ctx),
  `dory2_real::dory2_gpu_matches_llama`: **48/48 exact steps at every loop count**, worst
  `|logprob err|` `0.0009`–`0.021` (RDNA 890M: `0.019`; GB10: `0.0099`).
- `tools/dory2_reference/bench.py` (900-token prompt, HTTP streaming, 3 runs per cell), `bf16`:

  | Loops | Decode | Prefill | TTFT |
  | ---: | ---: | ---: | ---: |
  | 1 | `18.5 tok/s` (`15.8–18.7`) | `115 tok/s` | `7.8 s` |
  | 2 | `13.1 tok/s` | `87.5 tok/s` | `10.3 s` |
  | 4 | `7.9 tok/s` | `50 tok/s` | `17.9 s` |

  Published comparison at 2 loops: Radeon 890M `9.4` / `535`, Apple M4 `9.3` / `476`. Decode is
  ahead of both (bandwidth-bound, scalar path at the memory floor); prefill is ~5–6× behind, which
  is the cooperative-matrix GEMM this GPU is not using. The llama.cpp Vulkan comparison the RDNA
  recipe reports was not run here: NVIDIA's `llama.cpp` fork is not on this machine and stock
  `llama.cpp` does not load `dory2`.

## Follow-up: Intel XMX `8×16×16` SIMD16 Prefill (`DORY2_XMX`, 2026-12-27)

### Root cause of the initial XMX probe mismatch

In the initial XMX prototype, `crates/kernels/src/dory2.rs::pipe()` picked the Vulkan pipeline's
required subgroup size via `if header.contains("DORY2_XMX") { 16 } else { 32 }`. Because
`-DDORY2_XMX=1` was a `glslc` compile-time flag in `crates/kernels/build.rs` and never appeared in
the runtime `header` string, the `SIMD16` `8×16×16` XMX SPIR-V blobs were always created with
`required_subgroup_size = 32` (`SIMD32`). In `SIMD32`, an `8×16` fragment's 128 elements split
4-per-lane (`e0..e3` reading even rows `0, 2, 4, 6` and `e4..e7 == 0`) while `gl_NumSubgroups`
halved (`4` instead of `8`), leaving half of the output buffer uninitialized.

Returning `(spv_blob, local_size, subgroup_size)` directly from `variant(header, engine)` (`sg = 16`
for `_xmx` blobs, `sg = 32` for `W_TRANS=0 && BN=8` streaming batched GEMV and all non-XMX kernels)
makes a blob/subgroup mismatch impossible. Moreover, hardware `gl_CooperativeMatrixLayoutColumnMajor`
`coopMatLoad` on `MatrixUseA` (`8×16`) works natively on Mesa ANV over `sh_a[BK * T_STRIDE2]`, so
transposed `[K, M]` `ffn_down` needs **zero extra VRAM** and zero `Proj` changes, and lane `0..15`
owns all 8 contiguous rows of its token column so packed-F16 epilogues (`RELU2_OUT`, `SCALE_OUT`,
`ADD_TO_Y`) emit 32-bit `packHalf2x16` stores with zero cross-lane shuffles.

### Measured with XMX (`tools/dory2_reference/bench.py`, 900-token prompt, 3 runs/cell, Arc B390)

| Precision (`--ctx 4096`) | Loops | Prefill (`tok/s`) | Speedup vs scalar | Decode (`tok/s`) | TTFT | `BurstEdit` (`K=2`) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bf16` (`8.31 GiB`) | 1 / 2 / 4 | **`1,181` / `837` / `519`** | **`9.6–10.3×`** | **`19.0` / `13.3` / `8.3`** | `0.76` / `1.08` / `1.73 s` | **`55.2 tok/s`** |
| `--quant q8_0` (`4.47 GiB`) | 1 / 2 / 4 | **`1,222` / `842` / `518`** | — | **`30.4` / `21.2` / `13.3`** | `0.74` / `1.07` / `1.74 s` | **`72.3 tok/s`** |
| `--quant q4_1` (`3.19 GiB`) | 1 / 2 / 4 | **`1,269` / `876` / `539`** | — | **`43.0` / `30.8` / `19.6`** | `0.71` / `1.03` / `1.67 s` | **`91.1 tok/s`** |

- `dory2_real::dory2_gpu_matches_llama`: **`576/576` exact** across all 12 fixture cases (`1–4` loops,
  `|d cpu| <= 0.00441`).
- `dory2_gpu` integration suite: **`30/30` pass** (including `xmx_prefill_matches_scalar_across_quants`),
  plus `xmx_op13_all_formats_layouts_and_epilogues_match_scalar` across `BF16`/`Q8_0`/`Q4_1`,
  `W_TRANS` 0/1, `SINGLE_MAT` 0/1, `BN` 8..128, and all 6 epilogue modes.
