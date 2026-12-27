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

## Follow-up

Approach 2 (an XMX 8×16×16 OP 13 inner kernel selected when `f16_m == 8`) is built as separate work
against these numbers; only prefill can move.
