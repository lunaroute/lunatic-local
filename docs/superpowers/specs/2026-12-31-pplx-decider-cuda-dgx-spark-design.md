# `pplx-decider-v4` CUDA Engine for DGX Spark (`GB10`, `sm_121a`) — Design

**Date:** 2026-12-31
**Scope:** Native CUDA decision-only engine for Perplexity `pplx-decider-v1.3` (27B) and
`pplx-decider-flash-v1.3` (5B) on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GiB UMA), so
`lunatic-local serve` answers `/v1/systemone` and `/v1/decisions` from these checkpoints on CUDA
builds exactly as the Apple Silicon Metal / Linux Vulkan engine does today.

Companion design (Metal + Vulkan engine, protocol v4, HF importer):
[`2026-12-31-pplx-decider-v4-design.md`](2026-12-31-pplx-decider-v4-design.md). That design deferred
the CUDA engine to a follow-up slice; this is it.

---

## 1. Intent & Why

`pplx-decider-v4` is the only decision-only model family that refuses CUDA today
(`crates/serve/src/lib.rs`: "CUDA engine not yet implemented"). The target machine is a DGX Spark:
`128 GiB` unified memory holds the 27B at lossless `bf16` (`~54 GiB` + vision + scratch), so no
forced 4-bit quantization is needed (`--quant bf16|q8_0|q4_1` all remain available). The work is a
port of the Metal/Vulkan forward pass onto the CUDA crate's existing building blocks; the
protocol, tokenization, packing, calibration and HTTP surfaces are backend-agnostic and unchanged.

## 2. Goals / Non-Goals

**Goals**
1. `serve <pplx hf dir | pplx gguf>` loads a `cuda::PplxDeciderCuda` engine on CUDA builds;
   `/v1/models` advertises `surfaces: ["decisions", "systemone"]`, `vision: true` with a projector;
   chat endpoints return HTTP 400 (as on Metal/Vulkan).
2. Exact protocol-v4 semantics: `separate` (default, `0.000000` question-order invariance) and
   opt-in `isolated` (`LUNATIC_PPLX_DECIDER_MODE=isolated`) modes; multi-question packing
   (`eval_pplx_decision_multi_units`, `eval_pplx_decision_batch`); calibrated temperature.
3. Image inputs through the existing CUDA `VisionEncoderCuda` (`VisionArch::Qwen3Vl`, the same 27L
   ViT + `qwen3vl_merger` the HF importer extracts as a sibling `.mmproj.gguf`).
4. CPU F32 oracle (`PplxDeciderCpu`) parity on synthetic checkpoints, run on the GB10.

**Non-goals (skipped in this slice)**
- `locate` span extraction (`--locate`): refused with a clear message on CUDA.
- Other NVIDIA targets (`sm_86` Ampere, `sm_120a` discrete Blackwell): the kernels are written
  against the generic `LF_ARCH >= 800` HMMA path and compile there, but nothing is verified or
  listed in `catalog`/`probe` for them.

**Anti-goals**
- No change to the generative `Qwen35Cuda` / `Qwen4` engines, their shaders or hot paths.
- No `cuBLAS`; zero `ptxas` stack spills on `sm_121a`.

## 3. Approaches

**A. Dedicated `PplxDeciderCuda` engine reusing CUDA kernels (chosen).** New
`crates/cuda/src/pplx_decider.rs` + `crates/cuda/cu/pplx_decider.cu`. Projections through
`QscLinear` (all `.qsc` formats); GDN layers through the existing standalone Qwen3.5 GDN kernels
(`q4_gdn_conv_silu`, `q4_gdn_qk_norm_gb`, `q4_gdn_chunk16_tc`, `q4_gdn_norm_gate*`); norms and FFN
through `fl_res_add_rmsnorm_q8` / `fl_swiglu_q8`; final gather through `nd_gather_rmsnorm_f32`;
the readout dot product stays on the host (`255 x n_embd`, `< 0.1 ms`, identical to Metal/Vulkan).
New CUDA code is limited to the bidirectional head-dim-256 attention the family needs and its
Q/K-norm + M-RoPE + gate helpers. Mirrors `NemotronDecisionCuda`'s structure. ~1.5K lines Rust,
~450 lines CUDA.

**B. Grow `NemotronDecisionCuda` to host this backbone.** Different backbone (GDN layers, gated
attention, M-RoPE, 255-way readout) — the only sharing is `QscLinear` + scratch scaffolding, which
option A already reuses. Two-headed engine for no saving. Rejected.

**C. Ride on `Qwen35Cuda`'s prefill.** Its attention is causal and it returns vocabulary logits;
the backbone needs bidirectional attention on every 4th layer and final hidden states at marker
positions. Adding that means editing the generative hot path — rejected by the original design.

## 4. Design

### 4.1 Engine contract (same as `PplxDeciderGpu`)
- `PplxDeciderCuda { pub cfg: PplxDeciderConfig, pub max_ctx, .. }`
- `embed_tokens(&Gguf, ids: &[u32]) -> Vec<f32>`: host lookup of `token_embd` rows.
- `eval_readouts(&mut self, packed_embeds: &[f32], batch: &PackedPplxBatch, readout: &[f32]) -> Result<Vec<Vec<f32>>>`
  — `packed_embeds` is `[batch.n_tokens()][n_embd]`; returns `[n_readouts][n_codes]` raw logits.
- `backend_summary() -> String`.

`PackedPplxBatch` semantics honoured exactly:
- `attn_segments: Vec<DecisionSegment>` — query rows `[q_start, q_end)` attend to keys in
  `[k0_start, k0_end) U [k1_start, k1_end)`; everything else is masked to `-inf`.
- `mrope_pos` — per-token `(t, y, x)` for the partial 3D M-RoPE (`rope_dims = 64`, sections
  `[11, 11, 10]`, `rope_base`).
- GDN: `gdn_ctx_len == 0` (Separate) — every range in `gdn_seg_starts` scans from zero
  `(gdn_state, gdn_conv)`; `gdn_ctx_len > 0` (Isolated) — scan `[0..gdn_ctx_len)` once per layer,
  then each question range restarts from a copy of that final state.
- `readout_positions` — gather + `output_norm`, then the readout matrix.

### 4.2 New kernels (`crates/cuda/cu/pplx_decider.cu`)
| Kernel | Purpose |
|---|---|
| `pplx_q_norm_mrope_gate_f16` | From `attn_q` output `[N, n_head * 2 * hd]` (per head `[Q_h, G_h]`): per-head RMSNorm (`attn_q_norm`, eps), partial interleaved 3D M-RoPE on the first `rope_dims` dims, pack F16 `Q [N, n_head, hd]` and F16 `gate [N, n_head, hd]`. Math identical to `ND_OP_Q35_Q_NORM_MROPE_F16`. |
| `pplx_kv_norm_mrope_f16` | Per-KV-head RMSNorm (`attn_k_norm`) + M-RoPE on K, V pass-through; pack F16 `K [N, n_kv, hd]`, `V [N, n_kv, hd]`. Math identical to `ND_OP_Q35_KV_NORM_MROPE_F16`. |
| `pplx_seg_fa_hmma_d256` | Bidirectional multi-segment FlashAttention-2, `D = 256`, `BQ = 32`, `BK = 32`, 128 threads, `grid = [q_tiles, n_head, n_segs]`, `DecisionSegment` mask from a `[n_segs * 8]` u32 buffer, F32 output `[N, n_head * hd]`. Modelled on `nd_seg_fa_hmma_d128` (cp.async double-buffered K/V, `mma.m16n8k16`, online softmax). |
| `pplx_attn_gate_f16` | `out[i] *= sigmoid(gate[i])` in place, F16 → feeds `attn_output`. |

Register budget at `D = 256, BQ = 32`: 64 accumulator registers per thread (same as the D=128
kernel); shared memory `Q 16 KiB + 2 x (K, V) 32 KiB = 48 KiB`. Verified with
`nvcc -arch=sm_121a -Xptxas=-v` (0 spills).

### 4.3 Per-layer forward (GDN layer, 3/4 of layers)
`fl_res_add_rmsnorm_q8` -> `QscLinear(attn_qkv)` -> (alpha/beta projections via `QscLinear`,
or fused from the same packed row when the GGUF stores them separately as the Vulkan engine does)
-> per GDN segment range: `q4_gdn_conv_silu` -> `q4_gdn_qk_norm_gb` -> `q4_gdn_chunk16_tc` (state
zero-init or copied from the Isolated context state) -> `q4_gdn_norm_gate*` -> `QscLinear(ssm_out)`
-> residual add. One transient `(ssm_state, conv_state)` scratch pair per layer visit.

### 4.4 Per-layer forward (full-attention layer, 1/4 of layers)
`fl_res_add_rmsnorm_q8` -> `QscLinear(attn_q)`, `QscLinear(attn_k)`, `QscLinear(attn_v)` ->
`pplx_q_norm_mrope_gate_f16` + `pplx_kv_norm_mrope_f16` -> `pplx_seg_fa_hmma_d256` ->
`pplx_attn_gate_f16` -> `QscLinear(attn_output)` -> residual add. FFN (all layers):
`fl_res_add_rmsnorm_q8` -> `QscLinear(ffn_gate|up)` -> `fl_swiglu_q8` -> `QscLinear(ffn_down)` ->
residual add. Final: `nd_gather_rmsnorm_f32` at `readout_positions` -> host readout dot product.

### 4.5 Serve wiring (`crates/serve/src/lib.rs`)
- `CudaGraph::PplxDecider(Box<cuda::PplxDeciderCuda>)` + the existing per-graph trait impls
  (`backend_summary`, `is_decision_only`, `trained_ctx_len`, ...).
- The five `pplx` sites (`embed_pplx_tokens`, `pplx_decision_meta`, `eval_pplx_decision_multi_units`,
  `eval_pplx_decision_batch`, `has_pplx_locate`) gain a `#[cfg(feature = "cuda")]` arm; the
  packing loops shared by both backends move into one helper so they are written once.
- Remove the two "CUDA engine not yet implemented" bails; refuse `--locate` on CUDA.
- Vision: when a sibling / `--mmproj` projector exists, open `VisionEncoderCuda` (`Qwen3Vl`) lazily
  as the generative CUDA engines do; `InputSegment::Image` rows flow into `packed_embeds` unchanged.

### 4.6 CLI
`catalog` / `probe`: `pplx-decider-v1.3` and `pplx-decider-flash-v1.3` rows on `nvidia-dgx-spark`
(`bf16` / `q8_0` / `q4_1`, `--ctx <= ctx_len`, one slot, decision-only, vision with projector).

## 5. Verification
1. `cargo check --locked --no-default-features --features cuda --workspace`.
2. `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v crates/cuda/cu/pplx_decider.cu`
   — 0 spills.
3. `crates/cuda/tests/pplx_decider_cuda.rs` (synthetic 4-layer checkpoint: 3 GDN + 1 attention,
   `hd = 256`, `rope_dims = 64`, 16 codes), `-- --test-threads=1` on the GB10:
   `PplxDeciderCpu` vs `PplxDeciderCuda` max-abs-diff `< 1e-3` in Separate (`Q = 3`) and Isolated
   (`Q = 2`, `Q = 1` equals Separate), reversed question order `0.000000`, image-embedding splice,
   and `pplx_seg_fa_hmma_d256` vs naive FP32 CPU attention (incl. two-range segments and wrap).
4. `serve` smoke on the GB10 with the 5B Flash HF directory (`hf download`), `/v1/systemone`
   `noul` + `choice` + `score` and an image request; `cargo test -p serve --features cuda pplx`
   for surface gating.
5. `AGENTS.md`: one bullet under the `pplx-decider-v4` family entry; recipe
   `recipes/pplx-decider/pplx-decider-dgx-spark.md` with the measured numbers.
