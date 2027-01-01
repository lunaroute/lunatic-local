# Perplexity Decider v1.3 (27B) & Decider Flash v1.3 (5B) on NVIDIA DGX Spark (`GB10`, `sm_121a`)

`pplx-decider-v4` runs natively on CUDA through `cuda::PplxDeciderCuda`
(`crates/cuda/src/pplx_decider.rs` + `crates/cuda/cu/pplx_decider.cu`), the same
protocol-v4 decision surfaces as the Apple Silicon Metal / Linux Vulkan engine:
`/v1/systemone` and `/v1/decisions` only (`surfaces: ["decisions", "systemone"]`), chat /
completions / responses / messages return HTTP 400, and images work through the CUDA
`Qwen3Vl` vision encoder (lazy, `0 MiB` until the first image, up to 1.6 MP).

## What the engine does

- `.qsc` projections through `QscLinear` with batch-invariant prequant launches (every normed
  activation is rounded to BF16 / Q8 before its GEMM, so logits differ from the F32 CPU oracle
  by about `5e-3 .. 1e-2` on the synthetic toy; probabilities are unaffected at the
  `1e-4` level).
- GDN layers (3 of every 4) through the standalone Qwen3.5 GDN kernels
  (`q4_gdn_conv_silu*`, `q4_gdn_qk_norm_gb`, `q4_gdn_chunk16_tc`, `q4_gdn_norm_gate_q8`).
  `separate` mode (default) packs independent `(state + question)` units as read-only segments
  that all start from the zero state; `isolated` mode (`LUNATIC_PPLX_DECIDER_MODE=isolated`)
  runs the state once per layer into state slot 0 and restarts every question from it.
- Every 4th layer is non-causal output-gated full attention at `head_dim = 256`:
  `pplx_q_norm_mrope_gate_f16` / `pplx_kv_norm_mrope_f16` (per-head Q/K RMSNorm + partial
  interleaved 3D M-RoPE, gate split) feed `pplx_seg_fa_hmma_d256` (two-range segment
  FlashAttention-2, `BQ = 64`, `BK = 32`, 128 threads, 99 KiB dynamic shared memory, the
  `out * sigmoid(gate)` epilogue fused; 227 registers, 0 spills on `sm_121a`).
- Readout: `nd_gather_rmsnorm_f32` at the `<|fim_suffix|>` markers, then the `255 x n_embd`
  dot product on the host. No KV cache is allocated.

## Quick start

```bash
# 5B Flash (~9 GiB of safetensors) -> cached .gguf + .qsc + .mmproj.gguf next to the checkpoint
./lunatic-local serve ~/models/pplx-decider-flash-v1.3 --host 127.0.0.1 --port 8080 --quant q8_0
# 27B: bf16 fits the 128 GiB UMA; --quant q8_0 / q4_1 shrink it further
./lunatic-local serve ~/models/pplx-decider-v1.3 --host 127.0.0.1 --port 8080 --quant bf16

curl -fsS http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "default",
  "state": {"message": "Our card was charged $499 twice for the same invoice."},
  "questions": {"is_duplicate": {"type": "noul", "instructions": "Is the user reporting a duplicate charge?"}}
}'
```

`probe` lists both models on `nvidia-dgx-spark` (`Q8_0` recommended, `Q4_1 / IQ4_XS`, `BF16`).
HF safetensors directories and `pplx-decider-v4` GGUFs both load; `--mmproj` /
`--no-mmproj` and `LUNATIC_PPLX_PACK_MAX_TOKS` behave as on Metal/Vulkan.

## Measured on DGX Spark (`GB10`, `sm_121a`, 128 GiB UMA)

`pplx-decider-flash-v1.3` (5B, `--quant q8_0`, `--ctx 32768`), load `2.7 s` into
`32L (E=2560, 16H/4KV x 256D, 24 GDN, 255 codes)`, `/v1/systemone` over loopback:

| Request | Input tokens | Median wall |
|---|---|---|
| 3 questions (`noul`, 3-way `choice`, 3-level `score`) over a 2-sentence ticket | 360 | `119 ms` |
| 1 `noul` over a one-sentence state | ~40 | `45 ms` |
| 8 `noul` questions over a ~570-token ticket (each packed as its own unit) | 4,584 | `1.29 s` |
| 4 `noul` questions over a ~24K-token state | 24,120 | `5.2 s` |
| 2 questions over a 1280x720 JPEG (first image: cold vision encoder load + encode) | 458 + image | `1.14 s` |

Sample answers on the AGENTS.md ticket (`SUP-9042`): `is_duplicate` `0.998`, owner
`billing` `0.995` (sales `0.0005`, engineering `0.005`), urgency `High` `0.985`;
`/v1/decisions` on the PR example: `can_merge` `0.9989`, action `merge` `0.9994`.

## Verification

```bash
cargo test --release --locked --no-default-features --features cuda -p cuda --test pplx_decider_cuda -- --test-threads=1
nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I <OUT_DIR> -Xptxas=-v crates/cuda/cu/pplx_decider.cu
```

`crates/cuda/tests/pplx_decider_cuda.rs`: CPU F32 oracle vs CUDA on the synthetic 4-layer
checkpoint (`separate`, reversed-order invariance, `isolated` with `Q = 3` and `Q = 1`,
3D M-RoPE multimodal splice), all-attention and all-GDN toy variants, every GDN stage
(conv + SiLU + Q/K norm, `(g, beta)`, chunked scan, gated norm, `ssm_out`) against a direct
F32 port in both modes, and `pplx_seg_fa_hmma_d256` against naive FP32 attention with
two-range segments, tail tiles and `n_kv < n_head`.

## Limits

- The 27B (`pplx-decider-v1.3`) was not measured here (its weights were not downloaded). The
  engine covers its geometry through the same code paths the synthetic toy and the 5B exercise
  (48 GDN + 16 attention layers, `E = 5120`, 24H/4KV at `head_dim = 256`); `--quant bf16`
  (~54 GiB) fits the 128 GiB UMA, `--quant q8_0` (~27 GiB) and `q4_1` (~15 GiB) with room to spare.

- `locate` span extraction (`--locate`) is Metal/Vulkan-only; on CUDA the server logs a note
  and serves decisions without it.
- `prune_last` (last-layer K/V over all tokens but Q only at readout rows) is not implemented;
  the last attention layer runs over all tokens, which costs a little on very long states.
- The kernels are written for the generic `LF_ARCH >= 800` HMMA path and compile for `sm_86`,
  but only `sm_121a` (DGX Spark) is verified and listed.
