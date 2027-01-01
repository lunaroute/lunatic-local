# Perplexity Decider v1.3 (27B) & Decider Flash v1.3 (5B) on NVIDIA RTX 3090 (`sm_86`)

`pplx-decider-v4` runs natively on NVIDIA Ampere / Ada (`sm_86` / `sm_89`) CUDA through
`cuda::PplxDeciderCuda` (`crates/cuda/src/pplx_decider.rs` + `crates/cuda/cu/pplx_decider.cu`),
serving `/v1/systemone` and `/v1/decisions` (`surfaces: ["decisions", "systemone"]`) plus lazy
CUDA `Qwen3Vl` multimodal vision (`0 MiB` VRAM until the first image, up to 1.6 MP).

## Ampere (`sm_86`) Optimizations

- **W8A8 `IMMA.16832` (3-stage XOR-swizzled `cp.async`, 2 CTAs/SM, 0 spills):** on `sm_86`/`sm_89`
  for quantized checkpoints that fit within VRAM headroom (`w8a8_bytes + 2 GiB < free_vram`;
  `LUNATIC_NO_PPLX_W8A8=1` / `LUNATIC_NO_DECIDER_W8A8=1` opt out), projections pack once at load
  into per-channel `int8` (`W8A8Linear`) and dispatch `pplx_gemm_imma32_w8a8_{64x128,128x128_gm2,128x128}`
  with pure `int32` Tensor-Core accumulation across K (~156 TOPS sustained on RTX 3090, 2 CTAs/SM
  via 100 KiB SMEM carveout) and exact `int32` Split-K (`pplx_w8a8_splitk_reduce_i32`) on small-M
  grids. Lossless BF16/F16/F32 checkpoints and oversized 27B quants automatically stay on
  `QscLinear` (`IMMA32` / `HMMA`).
- **Fused W8A8 activation producers + folded RMSNorm + BF16 residual stream:** `attn_norm` and
  `post_attention_norm` are folded directly into the `W8A8` weights at load time so
  `pplx_res_add_rmsnorm_w8a8` runs a single-pass, single-barrier register-cached add+norm+quant
  (with BF16 intra-forward `d_h`, `LUNATIC_NO_BF16_H=1` opt-out); `pplx_gdn_norm_gate_w8a8` fuses
  GDN head RMSNorm + `SiLU(z)` gate directly into per-token `int8` (zero `d_gdn_bf16` round-trip);
  and `pplx_swiglu_bf16_w8a8` reads BF16 `gate+up` once via 32 KiB SMEM for `dim <= 16384`.
- **Fused `attn_qkv_gate.weight` GGUF support:** `d_qkv` allocates `cap_tok * (cd + vd) * 2`
  bytes so public GGUF conversions with fused `attn_qkv_gate.weight` (e.g.
  `vblanco/pplx-decider-flash-v1.3-GGUF`) run at full batch lengths up to `--ctx 32768`.
- **256-thread `BQ = 128, BK = 16` FA2 (`pplx_seg_fa_hmma_d256`):** 8 Q-warps per CTA (2 warps per
  Tensor Core, `220` regs, `0` spills, `99 KiB` SMEM) with warp-uniform `__any_sync` skip-rescale
  when tile max does not advance, doubling K/V tile reuse over the original `BQ = 64` 128-thread
  kernel.
- **Final-layer readout pruning (`prune_last`) + GPU `token_embd` lookup (`pplx_embed_lookup`)**
  shared with the DGX Spark (`GB10`) path.

## Quick Start

```bash
# Build native sm_86 CUDA binary
CUDA_SM=sm_86 cargo build --release --locked --no-default-features --features cuda --bin lunatic-local

# Serve 5B Flash Q8_0 GGUF (+ sibling mmproj-pplx-decider-flash-v1.3-BF16.gguf auto-discovered)
./target/release/lunatic-local serve /path/to/pplx-decider-flash-v1.3-Q8_0.gguf \
  --host 127.0.0.1 --port 8080 --ctx 32768
```

`probe` lists `pplx-decider-flash-v1.3` (`Q8_0` recommended, `Q4_1 / IQ4_XS`, `BF16`) and
`pplx-decider-v1.3` (`Q4_1 / IQ4_XS` fits 24 GiB) on `nvidia-ampere`.

## Measured on `1×` RTX 3090 (`sm_86`, 24 GiB GDDR6X)

`pplx-decider-flash-v1.3-Q8_0.gguf` (`vblanco/pplx-decider-flash-v1.3-GGUF`, `--ctx 32768`,
`32L E=2560, 16H/4KV × 256D, 24 GDN, 68 codes`, `~5.0 GiB` VRAM), loopback HTTP medians over 3–5
runs:

| Workload | Baseline (`Q8_0` `IMMA32`) | **Ampere `W8A8` `IMMA32`** | Speedup |
|---|---:|---:|---:|
| `1Q` short `noul` | `18.84 ms` | **`13.75 ms`** | **1.37×** |
| `3Q` ticket (`noul`+`choice`+`score`) | `41.77 ms` | **`27.18 ms`** | **1.54×** |
| `/v1/decisions` 2Q PR check | `38.66 ms` | **`25.65 ms`** | **1.51×** |
| `Q=8` `noul` (~570-tok ticket, ~4.6K tok) | `696.40 ms` | **`365.91 ms`** (`12,528 tok/s`) | **1.90×** |
| `Q=4` `noul` (~6K-tok state, ~24.1K tok) | `3,728.04 ms` | **`2,149.79 ms`** (`11,220 tok/s`) | **1.73×** |
| `isolated` mode (`3Q` / `Q=8` / `Q=4`) | — | **`19.00 ms` / `72.53 ms` / `562.34 ms`** | — |
| `1280×720` JPEG 2Q (cold ViT / warm) | `1,402.8 ms` / `202.30 ms` | **`1,340.7 ms` / `121.74 ms`** | **1.66×** |

Calibration parity on the `SUP-9042` ticket (`Q8_0` baseline → `W8A8`):
- `is_duplicate`: `0.998336` → **`0.997840`**
- `owner = billing`: `0.998670` → **`0.998712`**
- `urgency` score: `1.981533` → **`1.977022`**

### Side-by-Side Unpooled Proxy Mode (`1×` RTX 3090, 24 GiB)

`pplx-decider-flash-v1.3` (`W8A8`, `~5.0 GiB`) and `Nemotron-3.5-Decision-8B` (`BF16 HMMA`,
`~14.4 GiB`) fit unpooled side by side on a single 24 GiB RTX 3090 (`18,926 MiB` used, `5,220 MiB`
free) with zero eviction:
- `pplx-flash` 3Q warm: **`27.8 ms`**
- `pplx-flash` 2-request JSON-array `/v1/systemone`: **`45.9 ms`**
- `pplx-flash` 1280×720 JPEG (1Q warm): **`68.8 ms`**
- `nemotron-decision` 3Q warm: **`93.8 ms`**

## Verification

```bash
CUDA_SM=sm_86 cargo test --release --locked --no-default-features --features cuda -p cuda --test pplx_decider_cuda -- --test-threads=1
```

All kernels in `crates/cuda/cu/pplx_decider.cu` compile with `0 bytes stack frame, 0 bytes spill
stores, 0 bytes spill loads` on both `sm_86` and `sm_121a`.
