# Qwen4 concurrent batched decode slots on Vulkan (AMD Strix / Intel Arc / Metal) — design

**Date:** 2026-12-27
**Scope:** `Qwen4Gpu` (`crates/model/src/qwen4_gpu.rs` + `crates/vk/{shaders,metal_shaders}`) and the
Vulkan batching loop in `crates/serve/src/lib.rs`.

## Intent

Let `serve --slots N` on a Vulkan Qwen4 (`qwen4exp`) run **N concurrent requests**, decoding one row
per active slot in a single `M = B` trunk pass (the behaviour CUDA `Qwen35Tp1` / `GlimmerCuda` already
have). Today `num_slots()` is 1 for `ModelGraph::Qwen4` (`crates/serve/src/lib.rs:3263`): `--slots N`
only allocates N prompt-history banks and `serve` serializes requests. Decode on a 60 GiB Strix box is
bandwidth-bound (`27 tok/s` at ~81 GB/s of the APU's ~83 GB/s), so the only way to serve several chats
faster is to read the 19 GiB of weights once per step for all of them.

Non-goals for v1: draft/speculation inside a batched wave (MTP, DFlash-2, `BurstEdit`), multimodal
rows, and history-bank prefix reuse while `slots > 1` (banks stay as they are for `--slots 1`).
`Q4_RMODE_MULTISLOT` is only set on the Linux Vulkan decode graphs, so macOS keeps reading the
`.metal` shader copies unchanged; mirroring the mode into `crates/vk/metal_shaders/` is a follow-up
(AGENTS invariant 6).

## Diagnosis (what blocks it today)

1. **Frame carries one position and one state slot.** `i_frame` is 16 `u32` words
   (`qwen4_gpu.rs:2255`), `frame[0] = pos0`, `frame[1] = live_slot`, `frame[2] = n_state_slots`. Every
   decode shader derives the row position as `pos0 + m` and reads the state slot from `frame[1]`:
   - `qwen4_qsa.comp`: `QSA_OP_PREP` (`pos = b7u.u[0] + tok_m`), `QSA_OP_IDX_PREP` (`pos = pos0 + m`),
     `QSA_OP_IDX_SCORE` / `IDX_TOPK` / `ATTN_GATE_Q`.
   - `qwen4_qsa_dec_wave32.comp` / `_xmx.comp`: `pos = fr[0]`, `lengthKV(tok)`, KV base
     `pc.layer*pc.ctx*stride`, pool `sel[tok*pc.top ...]`.
   - `qwen4_ops.comp`: `Q4_OP_GDN_CONV_SILU`, `Q4_OP_GDN_QK_NORM_GB`, `Q4_OP_PLE_CONV_ADD` read
     `b5u.u[1]` as the state slot and chain `h0..h8` across `m`.
   - `qwen4_gdn.comp`: one state slot (`st4[head_base4 + ...]`), chained across `m` and written to ring
     slots `(src_slot + m + 1) % n_slots`.
2. **KV / index pool have one region.** `i_kv_cache` is `[n_qsa, ctx]` and `i_idx_pool` is
   `[n_qsa, ctx/4]` (`qwen4_gpu.rs:2245-2250`); `i_idx_raw` is `[n_qsa, 4096]`. Every shader computes
   `layer*ctx + pos` with no per-slot base.
3. **State slots are the replay ring, not sequence slots.** `n_slots_state` is 1 with `replay_ssm`
   (`qwen4_gpu.rs:2222`), and `live_slot` is the commit ring cursor.
4. **Serve has no Qwen4 batched arm.** The Vulkan batching loop (`serve/src/lib.rs:5796`) matches only
   `ModelGraph::Inkling`; `Engine::num_slots`, `reset_seq_slot`, `prefill_ragged_slots` and
   `step_decode_slots` do not exist for `ModelGraph::Qwen4`.

## Design

### 1. Per-row addressing in the frame

`i_frame` is 32 `u32` words (`qwen4_gpu.rs`). Rows are fixed-offset so every `BATCH_M` specialization
reads the same words:

| words | single-slot (bit clear) | multislot (bit set) |
|---|---|---|
| `[0..13]` | pos0, live_slot, n_state_slots, flags, mrope, rmode, tree words | unchanged (`[0]`/`[1]` unused) |
| `[13..16]` | 0 | per-slot row strides: KV (`n_qsa * ctx`), index pool (`n_qsa * ctx/4`), raw ring (`n_qsa * 4096`) |
| `[16..24]` | 0 | row `m` logical position |
| `[24..32]` | 0 | row `m` sequence slot |

A mode bit in `frame[6]` (`rmode`, `0x0400_0000`) — `Q4_RMODE_MULTISLOT` — selects the per-row
layout; the low byte of `rmode` stays the active row count (`m_lim`), so padding rows `m >= m_lim`
must not write state, KV or the index pool. When clear, every shader keeps its current `pos0 + m` /
`frame[1]` arithmetic bit-for-bit, so single-slot decode, MTP, DFlash-2 and BurstEdit are untouched.

Shaders honouring the bit (Linux Vulkan `.comp` only; `.metal` copies are a follow-up):
`qwen4_ops.comp` (`Q4_OP_PLE_CONV_ADD`, `Q4_OP_GDN_CONV_SILU`), `qwen4_gdn.comp`,
`qwen4_qsa.comp` (`QSA_OP_PREP`, `IDX_PREP`, `IDX_SCORE`, `IDX_TOPK`, `ATTN_GATE_Q`) and both
decode-attention kernels (`qwen4_qsa_dec_wave32.comp`, `qwen4_qsa_dec_xmx.comp`).
`crates/kernels/tests/qwen4_multislot.rs` checks each against per-row single-sequence runs
(F16 and Q8 KV, dense and sparse attention, and `m_lim` gating).

### 2. KV and index pools per slot

(As implemented: no prefill shader changes.) The three caches are `[region][layer][...]`:
`i_kv_cache` = `[n_regions][n_qsa][ctx]`, `i_idx_pool` = `[n_regions][n_qsa][ctx/4]`,
`i_idx_raw` = `[n_regions][n_qsa][4096]`, with `n_regions = slots + 1` in concurrent mode (region 0 is
the single-sequence scratch). User slot `s` owns region and state slot `s + 1`, so the c=1 path and
per-slot prefill keep using region 0 exactly as the single-sequence engine does. `prefill_ragged_slots`
prefills one prompt at a time into region 0 and copies the region (KV, pool, raw ring) to `s + 1` with
one recorded `Copy` per buffer; the copy is ~0.1 GiB at 4K and ~0.7 GiB at 32K ctx per admission.
The per-slot strides go to `frame[13..16]` for the multislot decode frame, and `frame[24 + m]` carries
the region id of row `m`.

Size the slot count the way Inkling does (`inkling_gpu.rs:847`): cap by the Vulkan
`maxStorageBufferRange` (4 GiB) and by the UMA/discrete heap (`check_metal_slots`), at
`kv_bytes_per_tok` 49,152 B/token: 4K → 0.19 GiB/slot, 8K → 0.39, 32K → 1.5. Budget stays in
`budget.rs`/`info` (multiply `kv_gib` by `slots`, as the CUDA estimate already does).

### 3. State slots become sequence slots

With `slots > 1`, `n_slots_state = slots + 1` (regions, keeping any ring the c=1 path needs) for `i_gdn_state`, `i_gdn_conv`, `i_ple_conv`; prefill sets `live_slot` to the region so state lands in the slot directly (no state copy).
`Q4_RMODE_MULTISLOT` rows read state from `slot = frame[24 + m]`, run one recurrence step
for that one token and write back to the same slot (no ring advance). `replay_ssm` / commit stays the
single-slot path (`replay_ssm` is built for `m_cap > 1` verify; batched multi-slot decode commits
in place per row). `Q4_OP_PLE_CONV_ADD` and `Q4_OP_GDN_CONV_SILU` step each row from its own slot
in place (already implemented in phase 1).

### 4. Engine API and serve

On `Qwen4Gpu` (as implemented):
- `open(..., slots, ...)`: `slots == 1` = history banks (unchanged). `slots > 1` (Linux Vulkan) =
  `n_conc_slots = slots` concurrent sequence slots; history banks are skipped, prefix anchors and the
  c=1 path keep working on region 0. macOS keeps `slots > 1` as history banks (Metal shaders unchanged).
- `n_conc_slots()`, `ctx_cap()`; `reset_seq_slot(gpu, slot)` zeroes that slot's state and forgets its
  prompt history.
- `prefill_ragged_slots(gpu, &[(slot, ids)]) -> Result<Vec<u32>>`: sequential per slot, returns each
  slot's first greedy token; clears the single-sequence bookkeeping afterwards so a later c=1 request
  never restores a stale prefix.
- `step_decode_slots(gpu, slot_ids, toks, positions) -> Result<Vec<u32>>`: the smallest recorded trunk
  graph that fits the active rows (`cmd_m1` for B=1, `cmd_m2` for B<=2, `cmd_m4` for B<=4, else
  `cmd_batch` M=8; `m_lim = B`, padding rows repeat the last row and use a valid region) with the
  multislot frame, per-row PLE rows from each slot's own history, greedy argmax per row.

In `serve`: the Inkling batched loop was extracted into `drive_batched_slots` (`BatchedSlotCall`
Reset/Prefill/Step); Inkling and Qwen4 arms both call it. `num_slots()` = `q4.n_conc_slots()`. Sampled
or multimodal fronts take the c=1 path (greedy-only batcher). `batch_m = 8` is requested when
`slots > 1` even without a drafter so the batched graph exists.

## Phasing

1. **Kernels + frame plumbing** (landed, #247): `Q4_RMODE_MULTISLOT` in the decode shaders with
   per-row pos/slot; kernel tests in `crates/kernels/tests/qwen4_multislot.rs`.
2. **Per-slot KV/state/prefill + batched decode** (this change): `n_conc_slots`, per-region caches,
   `reset_seq_slot`, `prefill_ragged_slots` (region 0 + copy), `step_decode_slots`, `budget.rs`
   `slots + 1` accounting, engine test `crates/model/tests/qwen4_multislot.rs` (8/8 greedy tokens per
   slot vs single-sequence runs on Qwen4-35B-A3B-UD-IQ4_XS, Radeon 890M).
3. **Serve integration** (this change): shared `drive_batched_slots` driver + Qwen4 arm, HTTP check
   of three concurrent `/v1/chat/completions` streams against single-request baselines.

## Qwen35 coverage (same shaders, `Qwen35Gpu`)

`Qwen35Gpu` reuses the phase-1 multislot shader support (attention prep/dec/attn, GDN conv + deltarule
recurrence) with the same engine scheme: `n_conc_slots = min(slots, 8)` on Linux (`slots > 1`), KV
`[region][layer][ctx]` with `slots + 1` regions, `n_slots_state >= regions`, `prefill_ragged_slots`
(region-0 prefill with `live_slot = region`, then KV region copy), `step_decode_slots` over
`cmd_m1 / cmd_m2 / cmd_m4 / cmd_m8` (`m_cap = batch_m.max(8)` in conc mode, `cmd_m2/m4/m8` recorded
when `n_conc_slots > 0`), `reset_seq_slot`, and the shared `drive_batched_slots` serve arm (also
covers `ModelGraph::Qwen35`). `save_prefix_ckpt_ex` is skipped and Q6KP is disabled in conc mode.

Fix found while testing Qwen3.6-35B-A3B: the shared-expert SwiGLU wrote its f32 mirror into the
merged `i_sh_gate` (`[M, 2*n_ff_sh]`) at stride `n_ff_sh`, clobbering the neighbouring row's up-half
(a cross-slot race for `M > 1`, which made batched MoE output non-deterministic). The mirror now
writes a separate `i_sh_norm` buffer, also used as `sh.w_down`'s f32 activation.

## Verification

- Sequential parity: batched slot rows vs the same prompt+continuation run alone, per slot, with a
  near-tie margin policy like CUDA's `NEAR_TIE` (`crates/cuda/tests/qwen4_*.rs`) — batched GEMM/MoE
  reduction order flips near ties.
- State isolation: fill slot A, then slot B, re-run slot A's next step — must match A alone; then
  `reset_seq_slot(A)` and reuse it.
- `slots == 1` regression: existing `qwen4_batch_parity`, prefix-bank and KV-snapshot tests unchanged.
- Hardware: Radeon 890M (Strix Point) for the Wave32 path; one Intel Arc run for the XMX decode
  kernel; the Metal shader copies (`crates/vk/metal_shaders/`) must be updated in lockstep to compile.

## Risks

- `maxStorageBufferRange` (4 GiB) with `slots × ctx` KV and the MoE-streaming pool on the same heap —
  cap `slots` by free heap, not by `ctx` alone.
- Per-row `m_lim` gaps in kernels that currently loop `BATCH_M` unconditionally.
- `enable_auto_history_banks` / KV snapshot / streamed MoE plans assume one live bank (`slots == 1`);
  keep that path selected unless `--slots > 1` was passed explicitly.
