# Perplexity Decider v1.3 (27B) & Decider Flash v1.3 (5B) on NVIDIA DGX Spark (`GB10`, `sm_121a`)

`pplx-decider-v4` runs natively on CUDA through `cuda::PplxDeciderCuda`
(`crates/cuda/src/pplx_decider.rs` + `crates/cuda/cu/pplx_decider.cu`), the same
protocol-v4 decision surfaces as the Apple Silicon Metal / Linux Vulkan engine:
`/v1/systemone` and `/v1/decisions` only (`surfaces: ["decisions", "systemone"]`), chat /
completions / responses / messages return HTTP 400, and images work through the CUDA
`Qwen3Vl` vision encoder (lazy, `0 MiB` until the first image, up to 1.6 MP).

## What the engine does

- **Blackwell `MXFP8` (`QMMA.SF.16832`) on `Q8_0` weights:** at load on `sm_120a`/`sm_121a`
  (when free VRAM exceeds the shadow size + 4 GiB; `LUNATIC_NO_PPLX_MXFP8=1` opts out), `Q8_0`
  projections repack once into L2-swizzled `MXFP8` (`qsc_repack_q8_to_mxfp8_sm120`) and dispatch
  `qsc_gemm_mxfp8_w8a8_rep_128x128_sm120` at `m >= 65` (`LUNATIC_PPLX_MXFP8_MIN_M` overrides;
  ~157 TFLOPS on GB10's 48 SMs). Fused `pplx_res_add_rmsnorm_mxfp8` (with BF16 intra-forward
  residual stream `d_h`, `LUNATIC_NO_BF16_H=1` opt-out), `pplx_swiglu_bf16_mxfp8`, and
  `pplx_gdn_norm_gate_bf16` quantize directly into `(x_fp8, x_ue8)` with zero intermediate BF16
  round-trips.
- **Wave-aware `IMMA32` / `HMMA` for `Q4_1`, `BF16`, and small `m`:** `Q4_1` uses native
  `qsc_gemm_imma32_q4_1_{128x128,64x128,m8_tc,m16_tc,m32_tc}` + BF16-output Split-K; fused
  `[2 * n_ff, e]` `w_gate_up` and BF16 `d_sub` / `d_gate_up` / `d_qkv` / `d_z` / `d_q` / `d_k` /
  `d_v` halve intermediate LPDDR5x traffic across all quantizations.
- **GDN layers (3 of every 4):** `pplx_gdn_conv_silu_qk_norm_bf16` reads BF16 `d_qkv` and fuses
  per-head Q/K L2-norm in registers, followed by `pplx_gdn_gb_only` and `q4_gdn_chunk16_tc`
  (`q4_gdn_wy32` was A/B-tested on GB10 and measured 10.7% slower on 6K-token batches, so
  `chunk16_tc` stays the sole scan). `separate` mode (default) runs all units read-only from the
  permanently zeroed state; `isolated` mode (`LUNATIC_PPLX_DECIDER_MODE=isolated`) primes slot 0
  per layer on the shared context and restarts every question from it.
- **Non-causal output-gated full attention (`head_dim = 256`, every 4th layer):**
  `pplx_q_norm_mrope_gate_f16` / `pplx_kv_norm_mrope_f16` feed `pplx_seg_fa_hmma_d256` (two-range
  segment FlashAttention-2, `BQ = 64`, `BK = 32`, 128 threads, 99 KiB dynamic shared memory,
  fused `out * sigmoid(gate)` epilogue with direct BF16 output; 227 regs, 0 spills on `sm_121a`).
- **Final-layer readout pruning (`prune_last`, `LUNATIC_NO_PPLX_PRUNE_LAST=1` opt-out):** on the
  final full-attention layer, K/V run on all `n` tokens, then `pplx_gather_f32_rows` compacts
  `d_h` to only the `n_ro` readout rows so Q, attention, O, and MLP execute on `n_ro` rows only.
- **GPU `token_embd` lookup & CUDA packing cap:** text-only `/v1/systemone` and `/v1/decisions`
  batches upload `u32` token IDs directly to `pplx_embed_lookup` (zero CPU dequantization and
  zero `O(N * E)` host-to-device copy; `LUNATIC_NO_GPU_EMBED=1` opts out). CUDA defaults
  `LUNATIC_PPLX_PACK_MAX_TOKS` to `8192` (`4096` for `E >= 4096`) so multi-question requests
  pack into one forward pass. No KV cache is allocated.

## Quick start

```bash
# 5B Flash (~9 GiB safetensors) -> cached .gguf + .qsc + .mmproj.gguf next to the checkpoint
./lunatic-local serve ~/models/pplx-decider-flash-v1.3 --host 127.0.0.1 --port 8080 --quant q8_0
# 27B: bf16 (~54 GiB), q8_0 (~28.5 GiB), and q4_1 (~16 GiB) all fit the 128 GiB UMA
./lunatic-local serve ~/models/pplx-decider-v1.3 --host 127.0.0.1 --port 8080 --quant q8_0

curl -fsS http://127.0.0.1:8080/v1/systemone -H 'Content-Type: application/json' -d '{
  "model": "default",
  "state": {"message": "Our card was charged $499 twice for the same invoice."},
  "questions": {"is_duplicate": {"type": "noul", "instructions": "Is the user reporting a duplicate charge?"}}
}'
```

`probe` lists both models on `nvidia-dgx-spark` (`Q8_0` recommended, `Q4_1 / IQ4_XS`, `BF16`).
HF safetensors directories and `pplx-decider-v4` GGUFs both load; `--mmproj` / `--no-mmproj`
and `LUNATIC_PPLX_PACK_MAX_TOKS` behave as on Metal/Vulkan.

## Measured on DGX Spark (`GB10`, `sm_121a`, 128 GiB UMA)

`pplx-decider-flash-v1.3` (5B, `--ctx 32768`, `32L E=2560, 16H/4KV x 256D, 24 GDN, 255 codes`),
loopback HTTP medians over 3–5 runs (default `separate` mode unless noted):

| Workload | `q8_0` (`MXFP8`, rec.) | `q4_1` (`IMMA32`) | `bf16` (`HMMA`) |
|---|---:|---:|---:|
| `1Q` short `noul` (81 tok) | **`27.2 ms`** | `27.3 ms` | `76.0 ms` |
| `3Q` ticket (`noul`+`choice`+`score`, 360 tok) | **`37.8 ms`** | `61.5 ms` | `94.0 ms` |
| `/v1/decisions` 2Q PR check | **`33.8 ms`** | `55.7 ms` | `89.7 ms` |
| `Q=8` `noul` over ~570-tok ticket (4,584 tok) | **`375.4 ms` (`12,211 tok/s`)** | `734.1 ms` (`6,244 tok/s`) | `831.6 ms` (`5,512 tok/s`) |
| `Q=4` `noul` over ~6K-tok state (24,120 tok) | **`2,179.2 ms` (`11,068 tok/s`)** | `4,400.4 ms` (`5,481 tok/s`) | `5,280.3 ms` (`4,568 tok/s`) |
| 1280×720 JPEG (2Q): cold ViT load / warm | **`567.4 ms` / `178.2 ms`** | — | — |
| `isolated` mode (`Q=8` shared 570t / `Q=4` shared 6Kt) | **`74.5 ms` / `558.5 ms`** | — | — |

Calibration parity on the AGENTS.md ticket (`SUP-9042`) & PR check (`bf16` reference -> `q8_0`
`MXFP8` + `BF16 d_h` -> `q4_1`):
- `is_duplicate`: `0.99828` -> **`0.99813`** -> `0.99846`
- `owner = billing`: `0.99474` -> **`0.99504`** -> `0.99144`
- `urgency` score: `1.98212` -> **`1.98155`** -> `1.97969`
- `/v1/decisions` `can_merge` / `merge`: `0.99888 / 0.99935` -> **`0.99873 / 0.99933`** -> `0.99838 / 0.99945`

Proxy mode (`lunatic-local proxy`) on GB10: `pplx-decider-flash-v1.3` (`q8_0`) and
`nemotron-3.5-decision-8b-nvfp4` fit unpooled side by side (~25 GiB combined) with zero
eviction (`40.7 ms` warm `pplx-flash`, `62.4 ms` 2-request JSON-array `/v1/systemone` batch,
`176.2 ms` warm 1280×720 JPEG, `85.6 ms` warm `nemotron-decision`), or switch via an
`exclusive_pool` in `0.46 s` drain + `3.9–5.5 s` load.

## Verification

```bash
cargo test --release --locked --no-default-features --features cuda -p cuda --test pplx_decider_cuda -- --test-threads=1
cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity -- --test-threads=1
nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I <OUT_DIR> -Xptxas=-v crates/cuda/cu/pplx_decider.cu
```

`crates/cuda/tests/pplx_decider_cuda.rs`: CPU F32 oracle vs CUDA on the synthetic 4-layer
checkpoint (`separate`, reversed-order invariance, `eval_readouts_ids` exact equivalence,
`isolated` with `Q = 3` and `Q = 1`, 3D M-RoPE multimodal splice, `prune_last`), all-attention
and all-GDN toy variants, every GDN stage against a direct F32 port in both modes,
`pplx_seg_fa_hmma_d256` against naive FP32 attention, and `Q4_1` IMMA32 (`m = 6..160` + BF16
Split-K) plus fused `pplx_swiglu_bf16_mxfp8` E4M3/UE8M0 packing vs `qsc_quant_x_mxfp8_sm120`.
All 14 kernels in `pplx_decider.cu` and all 5 `Q4_1` kernels in `qsc_gemm_imma.cu` compile with
`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` on `sm_121a` (and `sm_86`).

## Limits

- The 27B (`pplx-decider-v1.3`) was not measured here (its weights were not downloaded). The
  engine covers its geometry through the same code paths the synthetic toy and the 5B exercise
  (48 GDN + 16 attention layers, `E = 5120`, 24H/4KV at `head_dim = 256`); `--quant bf16`
  (~54 GiB), `--quant q8_0` (~28.5 GiB + 28.5 GiB MXFP8 shadow), and `--quant q4_1` (~16 GiB)
  all fit the 128 GiB UMA.
- `locate` span extraction (`--locate`) is Metal/Vulkan-only; on CUDA the server logs a note
  and serves decisions without it.
- The kernels are written for the generic `LF_ARCH >= 800` HMMA path and compile for `sm_86`,
  but only `sm_121a` (DGX Spark) is verified and listed.
