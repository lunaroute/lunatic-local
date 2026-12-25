# NemoChonk GGUF (`.qsc`) on CUDA — RTX 3090 (`sm_86`) and Blackwell Design

**Date:** 2026-12-25
**Architecture:** `nemochonk` (Mistral 5 Nano, 95.2B total / 6.7B active): 40 folded blocks (32 GDP 3-Householder linear-attention + 8 DSA `fp8_ds_mla` sparse MQA), 28 Latent Shortcut-MoE `512 x 10` blocks with clamped-`relu^2` experts, depth-3 `mtp` drafter, Tekken v15 `262,144` vocab.
**Goal:** make the 5 GGUF quants that are currently Apple-Silicon-only (`DMix-IQ2_XXS`, `DMix-Q2_K`, `UD-Q2_K_XL`, `UD-IQ3_XXS`, `MXFP4_MOE`) runnable on CUDA (`sm_86` RTX 3090, `sm_120a` Blackwell) via resident `.qsc` sidecar weights, `--tp 1|2|4`.

---

## 1. Why

`crates/cli/src/catalog.rs` gates all NemoChonk GGUF quants with `APPLE_ONLY_HW`, and
`crates/serve/src/lib.rs` bails with `"NemoChonk GGUF is currently supported on Apple Silicon Metal"`.
The CUDA engine (`crates/cuda/src/nemochonk_*.rs`) only loads the native consolidated
`consolidated-*.safetensors` checkpoint (`51.9 GiB` MXFP4+MXFP8), which needs
`TP=2` on 48 GiB cards or `TP=4` on 4x 24 GiB RTX 3090.

The GGUF quants are much smaller and give 2x3090 users headroom:

| Quant | Weights | TP=2 (`48 GB`) | TP=4 (`96 GB`) |
|---|---:|---:|---:|
| `DMix-IQ2_XXS` | 24.9 GiB | ~13.4 GiB/card ✅ | ~7.0 GiB/card |
| `DMix-Q2_K` | 28.2 GiB | ~15.1 GiB/card ✅ | ~7.8 GiB/card |
| `UD-Q2_K_XL` | 35.7 GiB | ~18.9 GiB/card ✅ | ~9.7 GiB/card |
| `UD-IQ3_XXS` | 38.5 GiB | ~20.3 GiB/card (tight) | ~10.4 GiB/card ✅ |
| `MXFP4_MOE` | 49.7 GiB | ✗ | ~13.3 GiB/card ✅ |

NVMe expert streaming (`.moe.qsc` + `.moe.prof`, `ModelMoeStreamer`) stays Metal/UMA-Vulkan only;
CUDA loads the resident `.qsc` 3D expert tensors (same path Apple Silicon uses on `>= 48 GiB` Macs).

## 2. Architecture

The engine keeps its existing block graph (`nc_wide_write_read_rmsnorm_w`, GDP, DSA, wide residual,
MTP, `fp8_ds_mla` KV, prefix ring, DFlash-free depth-3 MTP). Only the **weight representation and
the GEMM/MoE launches** change. Two abstractions are introduced in `crates/cuda/src/nemochonk_weights.rs`:

```rust
pub enum NemoLinear {
    Dev(LinearWeight),   // Bf16 / Mxfp8 / Fp8 — existing consolidated HF path
    Qsc(QscLinear),      // GGUF `.qsc` canonical (all 23/24 formats)
}

pub enum NemoRoutedExpertsGpu {
    Mxfp4 { w1, w1_scale, w2, w2_scale },                     // existing `nc_moe_mxfp4_*` path
    Qsc { up: QscLinear, down: QscLinear,                     // flattened 3D `[E*rows, cols]`
          up_exp_scales: Option<DeviceBuffer>,
          down_exp_scales: Option<DeviceBuffer> },
}
```

### 2.1 Trunk / mixer / dense / shared linears

`launch_linear(...)` dispatches:

- `Dev`: unchanged (`nc_mxfp8_gemv_rows`, `ink2_bf16_gemv_m1`, `gemm_bf16_verify` / `gemm_bf16_ex`).
- `Qsc`: quantize the BF16 activation row-block to `q8/ds` with `qsc_quant_x_q8_1_16` (into new
  workspace scratch `d_xq8` / `d_xds`) and call `QscLinear::launch_prequant` (M=1 GEMV, IMMA32 prefill,
  all 23 canonical formats, `mode = 0` BF16 output). Uses the linear's own `rows`/`cols`
  (stacked GDP `[wq|wk|wv|wo_gate|w_decay|w_beta]`, DSA `[wq|wk|wv]`, indexer, dense FFN, shared expert,
  `routed_expert_up_proj`, MTP `eh_proj`).

Small tensors (`hc_*` logits, `ssm_conv1d`, `ssm_a`, `ssm_dt`, `o_norm`, `routed_expert_norm`,
`ffn_norm`, routers, biases) are dequantized on the host into BF16/F32 device buffers, exactly like
`crates/cuda/src/nemotron_h.rs`.

### 2.2 Router

GGUF stores `ffn_gate_inp.weight` and `ffn_latent_down.weight` as separate tensors; there is no
stacked `gate_and_down`. The QSC path therefore follows `nemotron_h`:

1. `w_router` = dequantized F32 `ffn_gate_inp.weight` `[512, dim]` → `nt_router_matmul_f32`
2. `nh_moe_router_topk` (sigmoid + additive `exp_probs_b.bias`, top-10, normalised by the sum of the
   selected sigmoids, `x routed_scale`) — identical semantics to `nc_moe_router_topk`
3. `w_lat_down: QscLinear` → latent `z` (`[m, 768]` BF16 → `q8/ds`)

### 2.3 Routed experts (clamped `relu^2`, `512 x 10`)

Reuse `nemotron_h`'s ungated `ReLU^2` `.qsc` MoE kernels (which already cover all canonical formats
through `qsc_unpack_sub16_s8` + `qsc_moe_w2_*`):

- Up: `nh_moe_up_relu2_<fmt>_m1` (M=1) / `nt_moe_up_relu2_<fmt>_batch` (M>1)
- Down: `qsc_moe_w2_<fmt>_m1_8l` / `qsc_moe_w2_<fmt>_dp4a` / `..._o1_8l_lpt` / `..._imma32`
- Reduce: `nc_moe_reduce_rmsnorm` (weighted sum over top-k + RMSNorm with `ffn_routed_norm.weight`)

**NemoChonk differs from Nemotron in the activation:** `relu(bf16(clamp * tanh(x / clamp)))^2` with
`clamp = squared_relu_tanh_clamp_scale` (16.0), not plain `relu^2`. `QscMoeArgs.gate_cap` (unused by the
ungated relu^2 kernels) carries `clamp_scale` (`0.0` = plain `relu^2`), and clamped kernel variants are
added for the generic path first (`nh_moe_up_relu2c_generic_m1`, `nt_moe_up_relu2c_generic_batch`) plus
specialised ones for the quants actually shipped (`IQ2_XXS`, `IQ2_S`, `Q2_K`, `IQ3_XXS`, `IQ4_XS`,
`IQ4_NL`, `MXFP4`, `Q8_0`, `Q4_K`, `Q6_K`).

New kernel support required:

| Item | Work |
|---|---|
| `QSC_FMT_MXFP4` (ggml type 39, 32-elem block, `1 B` `E8M0` + `16 B` `E2M1`) | add to `qsc_fmt_geom`, `qsc_unpack_sub16_s8`, `qsc_gemv`/`qsc_gemm_imma` dispatch tables, `canonical_to_u32` |
| clamped `relu^2` MoE up kernels | `nh_moe_up_relu2c_*_m1` / `nt_moe_up_relu2c_*_batch` using `a.gate_cap` as clamp |
| 2-bit / 3-bit MoE up specialisations | `IQ2_XXS`, `IQ2_S`, `Q2_K`, `IQ3_XXS` (performance; generic fallback works first) |

### 2.4 TP sharding (`crates/cuda/src/nemochonk_tp.rs`)

`NemoTpShard` already describes the slices; the QSC loader reuses them via
`QscLinear::upload_row_ranges` / `upload_submatrix`:

| Tensor | QSC upload |
|---|---|
| GDP `wq/wk/wv/wo_gate/w_decay/w_beta` | `upload_row_ranges` over the 6 tensors, head slice |
| DSA `wq`, `wk/wv`, indexer | `upload_row_ranges` |
| Dense FFN / shared `w1` / `w2` | row ranges / column submatrix |
| Routed `ffn_up_exps` | `upload_row_ranges` with per-expert `(e*hid + local_hidden0, local_hidden)` |
| Routed `ffn_down_exps` | `upload_submatrix(..., col0 = local_hidden0, cols = local_hidden)` |
| `output` LM head | `upload_row_ranges` `[rank*V/n, (rank+1)*V/n)` (vocabulary-parallel) |

### 2.5 Tokenizer / serve / CLI

- `serve`: route `general.architecture == "nemochonk"` GGUF to `NemoChonkEngine::open_gguf(...)`;
  tokenizer via `Tokenizer::from_gguf`, stops from Tekken control tokens (`[INST]`, `[THINK]`, …).
- `catalog.rs`: the 5 GGUF quants move from `APPLE_ONLY_HW` to `CUDA_HW`-style lists (Ampere + Blackwell).
- `probe.rs`: no structural change (nemochonk already allows `tp = 1|2|4`); hints updated for 2x/4x 3090.
- `info`: GGUF path in the NemoChonk estimator.

## 3. Milestones

1. **M1 — weight model + loader (TP=1)**: `NemoLinear` / `NemoRoutedExpertsGpu`, `load_gguf`,
   host dequant of small tensors, `QSC_FMT_MXFP4`.
2. **M2 — runner**: QSC linear dispatch + Q8 activation scratch; QSC router + clamped-`relu^2` MoE;
   LM head QSC argmax/GEMV (`eval_logits` + greedy decode).
3. **M3 — TP=2/4**: QSC row/column sharding, vocab-parallel head, fused shared AllReduce unchanged.
4. **M4 — correctness tests**: toy GGUF writer + CPU oracle, `crates/cuda/tests/nemochonk_gguf_parity.rs`
   (TP=1 vs CPU for representative formats; TP=2/4 vs TP=1; MTP depth-3 bit-exact greedy).
5. **M5 — serve/CLI/docs**: `serve` GGUF dispatch, `catalog`/`probe`/`info`, recipe
   `recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtx3090.md` GGUF section, `AGENTS.md`, `BENCHMARKS.md`.

## 3.1 As-built notes (implementation deltas)

The landed implementation follows the plan with these concrete decisions:

- **`NemoLinear`** (`crates/cuda/src/nemochonk_weights.rs`) has three variants: `Dev(LinearWeight)`
  (consolidated HF), `Qsc(QscLinear)` (one GGUF tensor) and `QscMulti { parts, rows, cols }`
  (stacked projections whose GGUF tensors use different canonical formats — GDP
  `[q|k|v|gate|alpha|beta]`, DSA `[q|k|v]`, indexer `[wk|weights_proj]`). `QscMulti` launches each
  part into a workspace temp and packs the BF16 rows with the new `nc_pack_bf16_rows` kernel.
- **`NemoRoutedExpertsGpu`**: `Mxfp4 { w1, w1_scale, w2, w2_scale }` (HF) or
  `Qsc { up, down, up_exp_scales, down_exp_scales }` (GGUF, flattened 3D `.qsc`).
- **Hyper-connections**: `NcWideResArgs.flags` bit 0 = pre-activated coefficients, bit 1 = F32
  coefficient buffers, bit 2 = **full `3x3` mix matrix** (`NcWideResArgs.mix3`). GGUF stores a full
  `hc_*_mix` matrix (`stream_s' = sum_k mix[s][k]*stream_k + write[s]*update`), not only a diagonal
  retention, so the diagonal-only model was wrong for GGUF (0.32 -> 0.001 relative drift after the fix).
- **GDP**: `NcGdpPrepArgs`/`NcGdpRecurArgs` carry `flags` (bit 0 u-major, bit 1 F32 `a_log`/`dt_bias`)
  and `decay_min`; the per-head TP slices of `attn_k`/`attn_v`/`ssm_beta`/`ssm_conv1d` are uploaded
  as per-`u` row ranges (`(u * H + h0, hl)`), and `NcWideResArgs` grew to 120 bytes.
- **Clamped `ReLU^2`**: `QscMoeArgs.gate_cap` carries `clamp_scale` for the new
  `{nh,nt}_moe_up_relu2c_*` kernels (`qsc_up_relu2_act<CLAMP>` reproduces the double BF16 rounding);
  `nt_moe_up_relu2c_*_batch` is used for all `m > 1` (the imma32 specialisations are not clamped yet).
- **`QSC_FMT_MXFP4 = 23`**: added to `qsc_common.cuh` (`qsc_fmt_geom`, `qsc_unpack_sub16_s8`,
  `qsc_e8m0_half`), so `MXFP4_MOE` GGUF experts decode through the generic `qsc_accum_b32_spec` /
  `qsc_moe_w2_imma` paths; covered by `qsc_parity` (`Canonical::Mxfp4` in the all-family test).
- **LM head**: `QscLinear::launch(..., mode = 1)` F32 logits + `q4_argmax_stage1/2` (TP=1) or
  `ep.launch_vocab_argmax_ex` / `launch_vocab_sample` over the rank-local rows (TP; `vocab_cap` is
  ignored for `.qsc` since proposals stay lossless).
- **Routing**: `serve` routes `general.architecture == "nemochonk"` GGUF files to
  `NemoChonkEngine::open_gguf` (`NemoChonkEngine::open` now auto-detects file vs directory);
  `perf_nemochonk` accepts a GGUF path and `--write-toy-gguf`; `catalog` uses `NEMO_GGUF_HW`
  (Apple + CUDA) for the five GGUF quants; `budget.rs` models the per-tensor TP sharding.
- **Tests**: `crates/cuda/tests/nemochonk_gguf_parity.rs` (CPU parity with a 5e-3 relative bound
  because `.qsc` quantizes activations to `q8_0`, exact greedy tokens, prefix cache, TP=2 vs TP=1
  with a 512-wide toy via `write_toy_nemochonk_gguf_tp`), `probe` test
  `rtx3090_tp2_runs_nemochonk_gguf_quants`, and the existing `nemochonk_parity` / `nemochonk_kernels` /
  `qsc_parity` suites still pass.
- **Not yet done**: real-weight RTX 3090 measurements (no GGUF downloaded here), clamped imma32
  MoE-up kernels for prefill throughput, and MTP (`blk.N.nextn`) parity on a real GGUF (the toy GGUF
  has no MTP block; the loader path mirrors the trunk).

## 3.2 Performance impact (measured on `sm_86`)

**Consolidated HF path — no regression.** `ptxas -v` register/spill counts for every kernel whose
code changed (`sm_86`, `qsc_gemv.cu` / `qsc_gemm_imma.cu` / `nemotron_h.cu` / `nemochonk_ops.cu`):

| Kernel | before | after | note |
|---|---:|---:|---|
| `nc_wide_write_read_rmsnorm_w` | 31 regs / 192 B | **31 regs / 192 B** | restored bit-for-bit; the GGUF variant is the separate `nc_wide_write_read_rmsnorm_w_mix3` (45 regs, GGUF only) |
| `nc_wide_write_read_rmsnorm` (dim > 4096) | 63 | 58 | pre-act + mix3 flags inline (both paths) |
| `nc_gdp_h3_recur_s8` | 99 | 90 | |
| `nc_gdp_h3_recur_s32` (TP) | 68 | 72 | same residency (16 dense 32-thread CTAs/SM) |
| `nc_gdp_prep_tokens` | 28 | 26 | |
| `nc_gdp_h3_recur` (legacy, unit tests) | 150 | 168 | not used by the engine |
| `qsc_moe_w13_act_imma` | 113 | 127 | `QSC_FMT_MXFP4` added to `qsc_fmt_geom` / `qsc_unpack_sub16_s8`; 0 spills, occupancy unchanged (4 CTAs/SM @128 thr) |
| `qsc_moe_w13_act_dp4a` | 114 | 109 | |
| `qsc_gemv_dp4a` | 92 | 90 | |
| `qsc_moe_w2_dp4a` | 72 | 75 | |
| `nt_moe_up_relu2_generic_batch` | 71 | 72 | `CLAMP=false` template default keeps the existing kernels identical; `+13` new `relu2c` kernels in the cubin |

The `_w` kernel first grew 31 -> 45 registers when the mix3/pre-activated logic was inline, which
halved CTA residency (2 -> 1 at 1024 threads) for prefill; splitting it into
`nc_wide_write_read_rmsnorm_w_mix3` restored the original kernel exactly. A `__noinline__` MXFP4
decoder was tried to recover the `qsc_moe_w13_act_imma` registers but made
`nt_moe_up_relu2_generic_batch` (79) and `qsc_gemv_dp4a` (92) worse, so the MXFP4 case stays inline.
HF-toy A/B (`perf_nemochonk --write-toy`, `tg128`, same SHA-256): pristine `5777 tok/s` vs
`5770 / 6526 tok/s` — within run-to-run noise (the toy kernels are microsecond-scale).

**GGUF path — measured and remaining headroom.**

- Sharing one `qsc_quant_x_q8_1_16` activation quant across `QscMulti` parts (GDP has 6) and
  merging homogeneous stacks into one `QscLinear` at load took the GGUF toy from `3193 -> 3579 tok/s`
  (`tg16`, TP=1) and `2899 -> 3236 tok/s` (TP=2), same SHA-256.
- Expert up-projection currently uses the **generic** clamped `relu2c` kernels for the shipped
  quants (`IQ2_XXS`, `IQ2_S`, `Q2_K`, `IQ3_XXS`, `MXFP4`), and IQ2/IQ3/MXFP4 trunk projections go
  through the generic `qsc_accum_b32_spec` path (K-quants / Q8 / Q6_K use the IMMA32 specialisations).
  Adding specialized clamped up kernels is the main decode headroom left.
- VRAM: resident `.qsc` ~= GGUF size; `token_embd` is dequantized to BF16 in VRAM (1.6 GiB for the
  `262,144 x 3,072` table) and a tied LM head adds another sharded `.qsc` copy.
- First load builds `<model>.qsc` (disk cost ~= the GGUF); later loads mmap + upload like the HF path.

## 4. Verification

- `cargo test --release --locked --no-default-features --features cuda -p cuda --test nemochonk_gguf_parity`
  (toy GGUF, all representative formats, TP=1/2/4, MTP parity).
- `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`.
- Real weights: `nvidia-smi` 2x/4x RTX 3090 with `DMix-IQ2_XXS` / `DMix-Q2_K` GGUF + `.qsc`:
  `perf_nemochonk --verify-parity`, greedy token match vs Metal GGUF on the same prompt, HTTP
  `/v1/chat/completions` smoke.
