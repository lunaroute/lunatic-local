# Neutrino-2 CUDA (`sm_86` RTX 3090 `TP=1` / `TP=2`) design

**Status:** implementation in progress (replaces the "Apple Silicon only" gap in `docs/RTX3090.md` §2).

**Sources of truth**

- Checkpoint format / op semantics: `crates/model/src/neutrino.rs`, `crates/model/src/neutrino/metal.rs`,
  `crates/model/src/neutrino/fv51.metal`, `crates/model/src/neutrino/eagle.metal`,
  `crates/model/src/neutrino/metal/eagle.rs`.
- CPU oracle for shared math: `crates/model/src/inkling.rs` (`rms_norm_w`), `crates/model/src/sample.rs`.

## 1. Model facts (fixed by the checkpoint)

| Item | Value |
|---|---|
| Hidden `D` | `2304` (`HALF = 1152`, scratch row stride `4*D = 9216` floats) |
| Layers / visits | 24 parameter sets (`L0..L23`), visit schedule `0..18`, `6..18` ×2, `18..24` → **48 visits** |
| Experts | 128 per layer, top-8 router (`sigmoid(score) + router_bias`, weights normalized to `8/sum`) |
| Expert MLP per route | `gu`: `2304×2304` (output `[gate(1152) | up(1152)]`), gated + 9-block rotate-down → `dn`: `2304×1152` |
| Expert payload | packed cyclic bitstream, 4..8 bits per **4-weight symbol** (1.0–2.0 bits/weight); 3.81 GiB total |
| Attention | 24 q heads, 8 kv heads (GQA 3:1), head_dim 128; `rel` 24×16 relative bias; gated output (`og`); `o_in` 3×3 rotate mix; `eora` low-rank (rank 32) on q/o for layers 6..17 |
| Attention projections | NF4 (4-bit + per-128-col half scale); `k`/`v` of layers 6..17 are NF5 (5-bit) and are kept packed on CUDA |
| Loop middles | layers 6..17 repeat with message gates (`q/k/v/mlp`) and a 4-block Depth mixer |
| KV | FP16, per visit: `K(1024) + V(1024)` halfs = 4 KiB/token; local visits ring `1024 + BATCH(512)`, global visits (`ip % 6 == 5`) `ctx` |
| Embeddings | tiered CPU decode (`tier 0/1` NF4/NF3 bitslice, `tier 2` 7-bit trellis, `tier 3` direct 58 rows) + 256-block Hadamard + 9×9 mix + RMSNorm |
| Head | NF4 32768 rows, NF3 65536 rows, 7-bit trellis tail 101696 rows + 58 dense rows; `30*tanh(x/30)` softcap; vocabulary permutation (`inv_perm`) |
| Context | `1..=131_072`, one slot, FP16 KV, optional v4 EAGLE3 draft (widths 3/5/10) |

## 2. CUDA weight storage

- **Fused (packed) expert payloads only** on CUDA: each rank streams the stored 3.81 GiB bitstream and
  decodes LUT codes inline (`fused_block_apply` / `fused_half_block` port). Reading expanded u16 codes
  would cost ~3.2× the bytes (12.2 GiB) and on a 3090 the decode is bandwidth-bound, so fused wins in
  both VRAM and speed. `LUNATIC_NEUTRINO_FUSED=0` is rejected with a message on CUDA.
- **NF5 `k`/`v` (layers 6..17) stay packed**: decoding 5-bit weights inline in the projection GEMV reads
  1.47 MB per projection instead of the 4.72 MB unpacked `half` table Metal uses (−234 MB/token on
  RTX 3090). `UnpackKv` is therefore not needed on CUDA.
- Dense tensors are uploaded verbatim in their stored dtype (`f32` for norms/queries/signs/Q/tables,
  `half` for the `*_weight_proj`/`gate`/`eora_*` matrices); `vbook`/`ebook` LUTs are uploaded as
  `half` (`i8` exact).

## 3. Kernel inventory (`crates/cuda/cu/neutrino_ops.cu`)

All kernels take one `__grid_constant__` `#[repr(C)]` struct (`crates/cuda/src/params.rs`, checked with
`static_assert`). Named `neu_*`.

**Expert path (fused only)**

- `neu_expand` — test-only reference expander (packed bitstream → u16 codes, same index math as Metal).
- `neu_expert_gu_decode` — `M = 1`/verify (`W <= 4`): 8 route slots; grid = routes × 32-row groups;
  fused packed decode, FP32 accumulate; writes `gu[slot*D + col]`.
- `neu_expert_dn_decode` — same for `dn` (`1152` inputs), **fused with** the 8-route router-weighted
  sum, the 3-tap residual convolution (history + snapshot) and the residual add (`mid`) → `cur`.
- `neu_expert_gu_prefill` / `neu_expert_dn_prefill` — grouped by expert (up to `ROUTES=32` routes per
  group), `mma.sync.aligned.m16n8k16` FP16×FP16→FP32 with packed weights decoded into shared memory
  once per tile (unpack amortized over up to 32 rows), same `1/36 * sc` scaling.
- `neu_route` (sigmoid + bias + top-8 + normalize), `neu_link_routes` (deterministic per-expert
  grouping, single CTA, atomic counts), `neu_gather` (route input packing for prefill).

**Attention path**

- `neu_attn_proj` — fused `q/og/rel/k/v` (NF4 or NF5 inline) from `rot`; optional `eora_B` for `q`
  (layers 6..17); fused `UpdateKv` for the `k`/`v` head CTAs (conv history + 128-channel norm + FP16
  KV write, `extra` dyn params recomputed per head for global layers).
- `neu_attn_decode` — GQA-grouped (3 q heads per kv head), split-K over positions, FP32 online softmax
  with zero sink, `rproj` relative bias (`d < 1024`), `tau`, q correction for layers 6..17 in the
  prologue, sink bias from `sink_proj`; partials in `att_part`, reduced by `neu_attn_reduce` with the
  `og` sigmoid gate.
- `neu_attn_prefill` — FlashAttention-2 style tiled kernel (`BR=32, BC=32`, `mma.sync`), one CTA per
  (head, query tile), preserves causal mask, ring wrap, `rproj`, `tau`, sink and gate.
- `neu_o_proj` — fused `RotateOutput` (att → `rot` 3×1024) + NF4 `o` projection (`2304×3072`);
  `neu_eora_o_correct` adds the o low-rank correction (layers 6..17).

**Dense / elementwise**

- `neu_depth` (block mixer), `neu_rotate` (up: norm + 9×9/3×3 mix + 256 Hadamard + signs; down:
  gating + 9-block mix + 128 Hadamard), `neu_rotate_output`.
- `neu_normalize_pair`, `neu_gate_low` (64×4608 half matvec), `neu_message_gate`, `neu_dense`
  (half matrix, `VERIFY` widths 1/3/5/10), `neu_dense_float`, `neu_correction`, `neu_residual`
  (3-tap conv + history + snapshots + residual add), `neu_copy`.
- Head: `neu_nf4` (tier-1 + `p.x` extension to the tier-3 row range), `neu_nf3` (tier-2), `neu_tail`
  (7-bit trellis rows), `neu_dense` (58 rows), `neu_unpermute` (softcap + argmax winners + full scores).

**Draft (EAGLE3)**

- `neu_tap`, `neu_fuse`, `neu_draft_norm`, `neu_draft_input`, `neu_draft_kv`, `neu_draft_attention`,
  `neu_draft_add`, `neu_draft_silu`, `neu_draft_pick`, `neu_draft_nf` (`neu_nf4` with `VERIFY`),
  `neu_restore`.

## 4. `TP=2` layout (PCIe, no P2P on the 3090 host)

Host measurements (`/tmp` microbenchmarks, 2× RTX 3090, PCIe Gen4 x16):
kernel→host-mapped writes `3.2 GB/s`, host-mapped→GPU reads `25 GB/s`, CE D2H/H2D `26 GB/s`,
graph kernel gap `0.86 µs` (stream `2.8 µs`), device read bandwidth `843 GB/s`.

- **Attention is head-sharded by RotateOutput triples.** `RotateOutput` mixes blocks of 8 heads
  (`z`, `z+1024`, `z+2048` ↔ q heads `t`, `t+8`, `t+16`). Assigning rank 0 the triples `t ∈ {0,1,2,3}`
  (q heads `{0..3, 8..11, 16..19}`, `z ∈ [0..512)`) and rank 1 the triples `t ∈ {4..7}` makes
  `RotateOutput` local on each rank, so no `att` exchange is needed. Each rank owns the 6 KV heads its
  12 q heads need (`{0,1,2,3,5,6}` / `{1,2,4,5,6,7}`; 4 heads replicated) and a compact 6-head KV
  layout (`3 KiB/token`). `o_proj` is column-parallel over each rank's 1536 `rot` columns → partial
  `post` (2304 f32) + `eora_B` partial `low` (32 f32) → **exchange A**; both ranks then have full
  `post` and run the (cheap, replicated) Residual/Depth/Rotate/gates/Route on the full vector.
- **Experts are expert-parallel (64/128 per rank).** `Route` ids `< 64` run on rank 0, `>= 64` on rank 1;
  each rank runs its local routes through full-width `gu` + rotate-down + `dn` and sums its local
  router-weighted contributions into a partial `mixed` (2304 f32) → **exchange B**; both ranks add the
  partials and run the residual conv/residual add (replicated) → full `cur`.
  Exactly **2 exchanges per visit (96 per token)**. Every exchange is half-of-vector each way.
- **Comm (`NeutrinoTpComm`)**: per-direction pinned-mapped inboxes with a ring of `TP2_RING_SLOTS = 4`
  slots and monotonically increasing `seq = step_gen * syncs_per_step + sync_idx`.
  - Decode/small (`<= 8192` floats): one kernel per exchange — write own half to the peer inbox with
    `st.global.wt.v4` (posted PCIe), `st.release.sys` flag, `ld.acquire.sys` spin, read peer half from
    own inbox (25 GB/s) + own VRAM half → summed into `dst`.
  - Prefill/large: producer kernel writes partial to VRAM + a stream-ordered
    `cuMemcpyDtoHAsync_v2` into the own inbox (26 GB/s), then the flag/sum kernel spins and reads the
    peer inbox. Both paths are CUDA-graph capturable.
  - `syncs_per_step = 2 * 48 + 16` (A + B per visit plus head/draft margin).
- **Draft is replicated** on both ranks (138 MB weights, ~0.1 ms/round); its KV caches and `taps` are
  identical on both ranks, so proposed tokens need no comm.
- `--slots` stays 1 and `LUNATIC_PP` is refused (same as Metal); `--tp 3+` refused.

## 5. Engine, prefix reuse and graph capture

- `NeutrinoCuda` (in `crates/cuda/src/neutrino.rs`) mirrors `model::neutrino::metal::Engine`'s public
  surface (`open`, `reset`, `eval_logits`, `step_logits`, `generate`, `has_draft`, `reusable_prefix`,
  `next_base`, `last_prefix`, `pos`, `ctx`) so `serve` wires it exactly like the Metal engine.
- **Decode graph**: the 48-visit body + head for a single token is captured once (`cuStreamBeginCapture`
  relaxed, like `Graph::begin_capture_relaxed`) and replayed per token (`0.86 µs`/kernel gap). The
  position cursor lives in a device buffer (`pos`) written before replay. EAGLE3 verify graphs are
  captured per width (3/5/10) like Metal's `WIDTHS`.
- **Prefill** runs the same op list with `rows = chunk.len()` (`<= 512`) and dynamic grids; launches are
  issued directly (amortized over the chunk). Inter-chunk conv history checkpoints (every
  `CHECKPOINT_ROWS = 64` rows, up to `PROMPT_CHECKPOINTS = 16` snapshots) are ported from Metal.
- Prefix restoration is the Metal algorithm verbatim: exact extension reuses live state; edits restore
  the newest checkpoint `<= lcp` (conv history copy) and rewind `pos`/KV cursor; local rings invalidate
  the base once writes pass `1024 + BATCH`.
- Embeddings are decoded on the CPU (8 scoped threads for prefill chunks, like Metal) and staged into
  the `cur` rows; they stay in host RAM (126 MB per process).

## 6. RTX 3090 performance (measured)

Measured on 1× / 2× RTX 3090 (`sm_86`, 82 SMs, 24 GiB, CUDA UMX 13.5), `ctx 4096`, greedy decode,
96 steps best-of-3 (`cuda --test neutrino_cuda bench_decode_tp1_vs_tp2`): **`~113 tok/s`
(`8.8 ms/tok`) at `TP=1`** and **`~121 tok/s` (`8.3 ms/tok`) at `TP=2`**; EAGLE3 draft matches the
greedy text; TP=2 matches TP=1 greedy tokens (max logit diff `~0.007`).

Per-token kernel time (TP=1, ~8.4 ms): fused expert GEMV `3.0 ms` (2.1 GB/token of packed payloads at
~670 GB/s ≈ 80% of the 843 GB/s ceiling — the earlier `511 MB` estimate under-counted 8 active
experts × 48 visits), attention projections `0.85 ms`, depth `0.70 ms`, rotate `0.6 ms`, attention
decode `0.5 ms`, dense_h `0.52 ms`, nf4 (o_proj + head tier 1) `0.40 ms`, gate_route `0.30 ms`,
message_gate/normalize_pair/residual ~`0.2 ms` each, head tail+nf3 `0.25 ms`. On TP=2 the exchange
ring costs `~6.5 µs` × 96 = `0.6 ms` and the dense ops that mix all hidden dimensions every visit
(`rotate`, `depth`, `dense_h`, `nf4`, head) remain replicated, capping TP=2 at ~1.07× TP=1 here.
The tuning that produced these numbers (8-warp fused GEMV, `ld.global.cs` payload loads, packed 1D
`attn_proj` grid, dynamic splits, fused TP=2 router filter, rank-1 head/draft skip, single-barrier
block sums) is described in `recipes/neutrino-2/neutrino-2-rtx3090.md`.

## 7. Verification

- Synthetic checkpoints + CPU scalar references (ported from the Metal tests) for: packed decode,
  expert tiles/small routes, route grouping, causal conv/residual, attention (decode vs prefill),
  full tiny-model forward vs a scalar FP32 reference, TP=2 vs TP=1 parity.
- Real checkpoint (`NEUTRINO_MODEL_DIR`, `neutrino-2-mac.weights` + optional v4 draft): finite logits,
  greedy text sanity, fused-vs-expanded cross-check on a payload slice, prefix-cache causality tests,
  EAGLE3 rejection/restore tests, TP=1 vs TP=2 token agreement, and `perf_neutrino` timings.
- `0` `ptxas` spills on `sm_86`, `sm_120a`, `sm_121a`; `CUDA_ARCHS=sm_86,sm_120a,sm_121a cargo check`.
