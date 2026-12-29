# Qwen4 GGUF on CUDA: `--slots N` batched decode (DGX Spark `GB10` first)

**Status:** draft for review
**Date:** 2026-12-28
**Scope:** `crates/cuda/src/qwen4.rs` (`qwen4::Qwen4Cuda`, the GGUF `qwen4exp` engine), `crates/serve/src/lib.rs` (`CudaEngine` routing), `crates/cuda/src/engine.rs` (`open_qwen4_pp_tp`).

## Intent and why

On DGX Spark `GB10` (128 GB UMA, 48 SMs, one die) the best-quality Qwen4-35B-A3B checkpoints are GGUF (`UD-Q4_K_M`, `UD-Q6_K`, `Q8_0`), and their `M=1` decode is at the LPDDR5x bus limit (`~94%` of `233.5 GB/s` at `Q8_0`). Single-stream decode cannot go faster; throughput can only come from decoding several requests in one weight pass. The HF engine (`crates/cuda/src/qwen4_runner.rs`, `runner::Qwen4Cuda`) already does this (`--slots 1..=64`, `762 tok/s` at `--slots 16` on NVFP4) and the GPU kernels it uses are shared with the GGUF engine. The GGUF engine is single-slot (`serve`'s `num_slots()` returns `1` for `Qwen4Tp1`; `--slots` is silently ignored). This closes that gap.

Goal: `lunatic-local serve <qwen4 gguf> --slots N` decodes up to `N` concurrent requests in one batched trunk pass on CUDA `TP=1`, measured on `GB10`, with the same admission, cancellation and streaming behaviour the HF engine gets from the existing `serve` scheduler.

Non-goals (follow-up PRs, listed so nobody scope-creeps this one):
- Ragged prefill with shared-prompt slot cloning (`prefill_ragged_slots` may simply prefill each request serially in its own slot).
- Per-bucket CUDA graphs for the batched step (`B ∈ {2,4,8,16,32,64}`) — the first version is graphless.
- Batched speculative decoding (`step_batched_spec_slots`): requests that need a drafter never join a batch (see Drafter policy).
- Multi-lane serving (`crates/serve/src/lanes.rs`), TP=2/PP, NVMe MoE streaming interplay (a streamed checkpoint keeps its single-slot path).
- Host-KV spill in the batched arena (`--host-kv` stays a single-slot feature).

Anti-goals: changing single-slot numerics or speed (the `--slots 1` arena must be byte-for-byte the code path it is today); any change to the shared kernels that alters single-slot results; silently running a request in a batch when its sampling config or drafter requires the single-slot path.

## Constraints (verified against the code; two independent reviews)

- **The GGUF engine's kernels are not the HF engine's batched kernels.** `q4_mslot_bind` and the `out_*` pointer tables are read only by the HF kernel family. The GGUF `launch_block_timed` (`crates/cuda/src/qwen4.rs:6582–7340`) launches `q4_gdn_*`, `q4_qsa_*`, `q4_qsc_ple_*` with `Q4GdnArgs` / `Q4QsaArgs` / `Q4QscPleArgs`; none has `batch_b` or pointer tables. This design does not use `q4_mslot_bind`.
- **Per-row kernels that exist and honour `row_slot[m]` / `row_pos[m]` / `kv_slot_stride`:** `q4_qsa_prep` (`cu/qwen4_ops.cu:3673`), `q4_qsa_decode_gqa_part_v3_impl<8|12|16>` (`5586`), `q4_qsa_attn_splitk_part` (`4299`), `q4_qsa_attn_reduce_gate_q8[_fast]` (row-wise), `q4_gdn_prep_m1` (`2680`) and `q4_gdn_state_norm_gate_m1` (`2744`, honours `fp16_state = d_state & 0x20000`). In these, row `m` uses slot `sl = row_slot[m]`, KV at `kv_cache + sl * kv_slot_stride + layer * ctx * (2 * n_kv * head_u32)` u32 (`head_u32 = 68` for `Q8_0` KV, `128` for FP16; selected by the existing `0x10000` flag), GDN state at `sl * snap_stride` where `snap_stride = n_gdn * n_v_heads * 128 * 32` **in 4-element vector units** (`uint2` → `128 * 64` u32 for FP16 state, `float4` → `128 * 128` u32 for FP32), and conv state at `sl * n_gdn * conv_dim * 3` u32. **One `row_slot` value feeds both GDN and QSA kernels**, so GDN and KV arenas must share the slot stride: `[slots]` for both, `row_slot[m] = slot`, batched slots never use the MTP/DFlash rollback ring (`banks` stays a single-slot concept; the ring's index is `frame[1]` with `frame[2] = banks`, which these kernels do not read).
- **`launch_block_timed` currently dispatches those kernels only at `m == 1`** (`qwen4.rs:6921`: `q4_gdn_prep_m1` / `q4_gdn_state_norm_gate_m1`; `nv <= 8` goes to `q4_gdn_state_step_256`, which ignores `row_slot`), `2 <= m <= 8` to `q4_gdn_prep_m4` / `q4_gdn_state_step_256`, `m > 8` to the prefill chunk kernels, QSA `m > 16` to `dense_tc` / `sparse_tc` prefill attention, and `LUNATIC_QSA_ATTN_V3=0` to `q4_qsa_decode_gqa_part` (no `row_slot`). A batched step therefore needs an **explicit batched mode** of `launch_block_timed` (a `BatchRows` flag like `Qwen35Arena`) that forces the per-row kernels at `m = B` regardless of those branches, and the frame must be freshly staged per step (`[0, 0, 1, 0, 0, 0, 0, 0]`) because `q4_qsa_prep` reads `frame[3] & 0x80000000` (M-RoPE) and `frame[1]` (bank) — a stale multimodal frame would override `row_pos` (AGENTS §5 invariant 1).
- **Kernels on the GGUF decode path without per-row support:** the sparse-indexer chain (`q4_qsa_idx_prep(_par)`, `_score`, `_score_fast`, `_score_fast_tc`, `_score_tc_fp16`, `_topk_stage1/2`, `_topk_fp16`; `cu/qwen4_ops.cu:3739–4935`) reads row 0 of `idx_q` / `idx_k_in`, uses `frame[0]` for the position and one `idx_raw` / `idx_pool` pointer, and writes `idx_sel + m * top_k` (row `m`); `q4_qsc_ple_conv_add` (`2061–2125`) advances one sequence's conv history over consecutive rows. These run **once per slot at `m = 1`** with their pointers offset per slot (see §4). No kernel changes in this PR. `d_idx_scores` aliases `d_exp_partials` (`Q4Scratch::allocate`, `qwen4.rs:2989–3028`), which is only used before `q4_qsa_prep` and after attention, so sequential per-slot indexer launches on one stream do not race.
- **`row_slot` is overloaded** as a tree/path scratch pointer in `q4_gdn_state_step_tree`, `q4_qsa_commit_tree_kv`, `q4_gdn_gather_replay_path`; batched steps never launch them.
- **LM head / sampling at `B > 1`:** `Q6KP`-repacked `output.weight` (active on `UD-IQ4_XS`, `UD-Q6_K`) is only decoded by `m <= 4` dispatch (`qsc_cuda.rs:2347–2350`), the `Q6KP` / `Q8P` screened argmax needs `1 <= m <= 16` (`qsc_cuda.rs:497, 682`), and `Q4Scratch` sizes the logit / argmax / per-row sampling buffers for 16 rows (`qwen4.rs:2975, 3123`). The GGUF engine already has `sample_logits_rows_gpu` (`qwen4.rs:10660`); the mixed greedy/sampled per-row pattern to follow is `Qwen35Cuda`'s `sample_logits_rows_per_row` over `ink2_sample_rows_f32` (`qwen35.rs:4442`) with its `max(16, n_batch_slots)` scratch sizing (`qwen35.rs:3310–3405`).
- **GDN state precision:** `Q4GdnArgs` supports FP32 or FP16 (`LUNATIC_GDN_FP16_STATE=1` path), not the HF engine's BF16. Measured on GB10 `Q8_0`: FP16 state is `+2.4%` decode at `PPL 4.9305 -> 4.9385`. `launch_block_timed` reads one `self.gdn_fp16` (`qwen4.rs:6894`); the batched arena's precision must travel with its pointers.
- **Scheduler semantics** (`serve/src/lib.rs:118`): `cuda_sampled_needs_batch(has_draft, batched_sampling_with_draft, queued_more) = !has_draft || (batched_sampling_with_draft && queued_more)`; `q_len == 1 -> c = 1` otherwise. Requests with `prediction_tokens` (BurstEdit) and decisions/`eval_logits`/`prime_prefix` run on the single-slot arena (the batched loop drops `prediction_tokens`, `serve/src/lib.rs:6470–6560`; decisions bypass the batcher). Routing arms live on `cuda::CudaEngine` (`engine.rs:3132–3145, 4609–4650`); `serve` forwards via `Self::Engine(r)`.
- `serve` passes `--slots` to CUDA engines via `LUNATIC_SLOTS` (`crates/cli/src/main.rs:1017`); `serve/src/lib.rs:2379` does not read it for Qwen4 GGUF today.
- Verification hardware is one DGX Spark (`sparky2`, `sm_121a`); CI compiles CUDA for `sm_121a` but has no GPU.
- `--slots` batched `M = B` GEMMs use a different reduction order than `M = 1`; near-tie greedy tokens can flip (Qwen35: `13/16` on a deterministic prompt). Accepted and measured.

## Approaches considered

1. **Full port of the HF slot machinery** (HF-style pointer-table kernels, ragged prefill with prompt sharing, per-bucket CUDA graphs, batched DFlash-2 for the first N slots). Largest throughput, ~2,500–3,000 lines, one giant PR, hard to review and to bisect if numbers regress.
2. **Minimal batched decode first (chosen).** Slot-indexed arenas using the GGUF kernels' existing `row_slot`/`row_pos` addressing, serial per-slot prefill through the existing prefill, graphless batched `M = B` step (trunk in one launch set; indexer and PLE-conv kernels per slot) for greedy and sampled rows, requests holding the drafter stay single-slot. ~1,200–1,500 lines, no kernel changes. Graphs and ragged prefill sharing are follow-ups once the arena exists.
3. **Drive the HF runner with GGUF weights.** Rejected: the HF engine is built around NVFP4/MXFP8 repacked `QscLinear` experts and FP8 KV; GGUF runs every `.qsc` format through different GEMV/GEMM dispatch. Unifying the two engines is a larger, riskier refactor with no batching-specific benefit.

Approach 2 was chosen by the user.

## Design

### 1. Opening the engine with slots

`serve/src/lib.rs:2379` reads `LUNATIC_SLOTS` for Qwen4 GGUF and passes `slots` through `open_qwen4_pp_tp_with_slots` (the existing `open_qwen4_pp_tp` keeps its signature and defaults to `1`). For `tp_size == 1 && pp_stages <= 1 && slots > 1`, `qwen4::Qwen4Cuda::open_on_device(..., slots)` allocates a **batched arena alongside the untouched single-slot arena** (Qwen35 pattern).

Shared: weights, projections, `Q6KP`/`Q8P` head, PLE table, `splitk_scratch`. Resized for `B`: scratch rows (`max_rows = max(chunk, slots)`), QSA split-K partials (`decode_rows = max(16, slots)` so `d_part_o` / `d_part_ml` keep `target_sk` at `B = 64`), head + sampling rows (`max(16, slots)` for `d_logits`, `d_am_vals`, `d_am_idxs`, `d_argmax`, `d_row_sample_temps`, `d_row_sample_seeds`).

Per slot (§2): GDN state, GDN conv, QSA KV (`n_qsa_trunk` layers; batched slots never run MTP), indexer raw ring + pool, PLE conv history.

Load error (non-zero exit, message naming the flag) for `slots > 1` with any of: `tp_size > 1`, `pp_stages > 1`, active NVMe MoE streaming sidecar, `use_host_kv` (explicit `--host-kv` **or** auto-enabled by `plan_gguf_kv_tier`), a `HostPread` or `HostMmap` PLE store (no PLE layer is fine), `d_state != 128` (the per-row GDN kernels are `d_state == 128` only), `slots > 64`. No silent clamping of `slots`: `serve` reads `LUNATIC_SLOTS` as a raw `usize` (error on `0`) and the policy (`batch_slots_policy`) runs before the TP/PP dispatch, so `--tp 2 --slots 4` errors instead of being ignored.

`budget.rs`, `catalog.rs` (`batches_slots_on`, `state_bytes_per_slot`, `estimate_mem_gib`), `probe.rs` (slot cap) and `info <gguf> --ctx N --slots M` are updated in the same PR to count both arenas, per-slot `idx_raw`/`idx_pool`, KV and FP16 batched GDN state (maintainer lockstep rule).

### 2. Slot arenas (layout the kernels already address; one slot stride for GDN and KV)

- KV: `[slots][n_qsa_trunk][ctx][2 * n_kv * head_u32]` u32, `kv_slot_stride: i64 = n_qsa_trunk * ctx * 2 * n_kv * head_u32` (`Q4QsaArgs.kv_slot_stride` is `i64`; the stride exceeds `u32` at 1M context); `ctx` is the aligned `ctx_len.next_multiple_of(32).max(64)` the engine uses; FP16 or `Q8_0` rows as the single-slot arena (`QWEN4_KV_Q8` / `default_qwen4_kv_q8`).
- GDN state: `[slots][n_gdn * n_v_heads * 128 * 128]` values in the `fp16_state` layout (FP16 or FP32, §7); conv state `[slots][n_gdn * conv_dim * 3]` u32. `row_slot[m] = slot`.
- Indexer: `idx_raw` ring and `idx_pool` as `[slots][single-slot layout]`; launched per slot with that slot's base pointer.
- PLE conv history: `[slots][hc_dim * ple_hist]` f32.
- Per-slot host state: position, `tok_hist` (for `full_cfg.ple_row_indices_into`), `d_ple_rows` staging.
- Single-slot-only, bypassed for batched slots: rollback ring, prefix anchors, host KV banks, `Q4DFlashState`, MTP state.
- `reset_seq_slot(slot)` zeroes that slot's GDN/conv/KV/indexer/PLE state and position (scheduler calls it on admission and cancellation).

### 3. Prefill into a slot

`prefill_slot(slot, ids, sample_cfg) -> first token` runs the existing chunked prefill with a `SlotPtrs { kv, kv_slot_stride, gdn_state, gdn_conv, ple_hist, idx_raw, idx_pool, gdn_fp16: bool }` passed down `launch_block_timed`; the single-slot arena passes its own `SlotPtrs` so its behaviour is unchanged. `row_slot` is null during prefill (one sequence), positions and `tok_hist` are the slot's, the frame is staged fresh per chunk (`[pos0, 0, 1, 0, 0, 0, 0, 0]`), `live_slot = 0`, `mrope_delta = 0`. MTP/DFlash priming, BurstEdit seeding and anchor saving are skipped in slots. Identical prompts arriving together are prefilled once per request in this PR.

### 4. Batched decode step

`step_batched_slots(slot_ids, toks, positions, samples) -> Vec<u32>`:

1. Upload `tok_ids [B]`, `row_slot [B] = slot`, `row_pos [B] = positions`, `d_ple_rows [B * ple_n_heads]` (from each slot's `tok_hist`), and the frame `[0, 0, 1, 0, 0, 0, 0, 0]`.
2. Trunk at `m = B` in the new batched mode of `launch_block_timed`: embeddings/HC as for any `m`; GDN layers always `q4_gdn_prep_m1` + `q4_gdn_state_norm_gate_m1` with `grid.y = B` and `row_slot` set (`q4_gdn_state_step_256` is never taken); QSA layers `q4_qsa_prep` with `row_slot`/`row_pos`/`kv_slot_stride`, attention always `q4_qsa_decode_gqa*_v3` (or `q4_qsa_attn_splitk_part` + reduce when `gqa_rep > 16`), never `dense_tc` / `sparse_tc` / `LUNATIC_QSA_ATTN_V3=0`; PLE inside `blk.ple` at its layer (`ple_layer`, Layer 1): `q4_ple_gather_vram`, `w_key`, `w_val`, `q4_qsc_ple_gate_norm` once at `m = B`, then `q4_qsc_ple_conv_add` once per row `bi` at `m = 1` with `res_hc` / `gated` / `normed` offset by `bi * hc_dim`, `conv_state` at `slot_ids[bi]`, frame `[0, 0, 1, 0]`; MoE, router, HC and norms exactly as the `m = B` prefill path runs them.
3. Indexer per slot, inside each QSA layer and before attention: for `bi in 0..B`, `m = 1`, frame `[positions[bi], 0, 1, 0]` (one small per-row frame array), `idx_q = d_idx_q + bi * idx_n_head * idx_hd`, `idx_k_in = d_idx_k + bi * idx_hd`, `idx_raw` / `idx_pool` at slot `slot_ids[bi]`, `idx_sel + bi * top_blk` (so row `bi` of the batched attention finds it), `idx_scores = d_idx_scores`. Sequential on the main stream (no race with `d_exp_partials` aliasing).
4. Head (`launch_head_batched`, following `Qwen35Cuda`, `crates/cuda/src/qwen35.rs:4425–4465`): writes only to the engine's own `d_logits`/`d_am_*`/`d_argmax` scratch — never to the DFlash-2 drafter's buffers, which today's `launch_output_head` redirects to when a drafter is loaded; runs `launch_hc_mix` per contiguous slab; an all-greedy wave uses `<= 16`-row slabs (`Q6KP`/`Q8P` screened argmax, or `launch_prequant` + `q4_argmax_stage1/2` for a plain head); a wave containing a sampled row uses `<= 4`-row slabs (`<= 16` when the head is not `Q6KP`-repacked) through `launch_prequant` + `ink2_sample_rows_f32` with per-row temperature/seed, greedy rows riding along at `temp = 0` (no row gather).
5. Each slot's position advances by one; one token per row returned.

`ensure!` on `B == 0`, `B > n_slots`, slot out of range, `positions[i] + 1 >= slot_ctx_cap`.

### 5. `cuda::CudaEngine` / `serve` wiring

`engine.rs`: `Qwen4Tp1` arms for `num_slots` (`runner.num_slots()`), `reset_seq_slot`, `prefill_ragged_slots` (serial `prefill_slot` per request), `step_batched_slots`, and `batched_sampling_with_draft()` → `runner.num_slots() > 1` (the Qwen35 rule). `slot_ctx_cap` already has an arm; `can_batched_spec*` / `step_batched_spec_slots*` live on `serve`'s `CudaGraph` wrapper and already return `false` / `bail!` for this variant. `serve` forwards through `Self::Engine(r)` unchanged.

### 6. Which arena a request uses (matches the scheduler as it is)

- `q_len == 1` at admission → single-slot `c = 1` path: lone requests (greedy **or** sampled when a drafter is loaded) run the single-slot arena with MTP / DFlash-2 / BurstEdit / prefix anchors exactly as today.
- Otherwise → batched arena, plain decode, prefix cache off (`x-lunatic-prefix-reason: disabled`, `cached_tokens = 0`).
- Consequence of `cuda_sampled_needs_batch`: **with no drafter (`--no-draft` or no drafter file), a sampled request (`T > 0`, which is the default when `temperature` is omitted) always takes the batched arena, even alone** — the Qwen35 semantics. Batched rows have no prefix snapshots in this PR, so such lone sampled turns re-prefill their prompt each turn; a follow-up adds `batched_slot_hint` snapshots as Qwen35 has.
- BurstEdit (`prediction_tokens`) is not excluded from batched admission (`serve/src/lib.rs:6099, 6475`): such a request in a batch decodes plainly and its `prediction` is ignored (`serve/src/lib.rs:6470–6560`). BurstEdit still applies on the single-slot `c = 1` path. Decisions never enter the batched loop.
- A request never migrates between arenas mid-stream.

### 7. Numerics and defaults

- Batched GDN state: **FP16** by default (`LUNATIC_GDN_FP16_STATE=0` → FP32 for A/B); `gdn_fp16` is a property of the arena and travels in `SlotPtrs`, so the single-slot arena keeps FP32 unless its own flag is set.
- KV format in slots follows `QWEN4_KV_Q8` / `default_qwen4_kv_q8`.
- `--slots N` does not change prefill chunk, prefill kernels or `M = 1` kernels.

## Verification (on `sparky2`, `Qwen4-35B-A3B UD-IQ4_XS` and `Q8_0`)

1. `--slots 2`, two identical greedy prompts: both streams produce the single-slot greedy tokens; report match count over 256 tokens (FP16 batched state plus `M = B` reduction order: expect the large majority, document the real number and the same comparison with `LUNATIC_GDN_FP16_STATE=0`).
2. `--slots 2`, two different prompts (one greedy, one `T = 0.6` seeded): each stream equals a single-slot run with the same seed config within the near-tie tolerance above; sampled seeds reproducible across runs.
3. Isolation: a 4K-token prompt in slot 0 and a 20-token prompt in slot 1 interleaved; outputs match single-slot runs (same tolerance); `cached_tokens`/prefix headers report `disabled`/`0` for batched rows.
4. Cancellation mid-decode of one slot leaves the other slot's stream intact (`reset_seq_slot` on the freed slot; re-admit a new request into it).
5. `--slots 1` byte-for-byte unchanged: `perf_qwen4 --parity`, `--long-test 12000` NIAH, 600-token PPL identical to before the change on `UD-IQ4_XS`.
6. Throughput: `C = 1, 2, 4, 8, 16` concurrent 128-token greedy requests over `/v1/completions` (`temperature: 0`, `max_tokens`), aggregate `tok/s` and per-request `tok/s`, interleaved runs. Expected: aggregate roughly `2×` at `C = 8` on `UD-IQ4_XS` (bus-bound decode shares one weight read); publish measured numbers in the recipe.
7. Memory: `info <gguf> --ctx 32768 --slots 8` estimate within 10% of `serve`'s reported VRAM; `probe`/`catalog` rows agree with `info`.
7b. Sampled-only workload with `--no-draft --slots 4` (default temperature, four concurrent 128-token requests) runs in the batched arena and matches single-slot `--no-draft` seeded output for the same seeds.
8. `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_kernels` (chunk/slot policy and arena-stride assertions added), plus the existing `qsc_parity` suite.
9. A GPU test on a synthetic `qwen4_toy` checkpoint (reuse `crates/model/tests/common/qwen4_toy.rs` shapes): `step_batched_slots` with `B = 3` rows in three slots equals three single-slot `step_m1` runs on the same tokens (logit tolerance `1e-3`, greedy tokens identical unless the top-two margin is below `1e-2`), and `reset_seq_slot(1)` leaves slots 0 and 2 bit-identical to an uninterrupted run.

Docs: `recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md` (new §: GGUF `--slots`), `AGENTS.md` (`--slots 1..64` on GGUF CUDA `TP=1`, limits), `docs/BENCHMARKS.md`, `catalog`/`probe` rows.

## Left to the builder

- Exact arena offsets in kernel units (state stride in 4-element vectors, conv and KV strides in u32, `idx_raw` ring `IDX_RAW_RING`, `idx_pool` layer stride); a unit test asserts the host-side sizes against the kernel constants so a kernel stride change breaks the build's test.
- The `BatchRows` mode inside `launch_block_timed`: where it must bypass the `m == 1` / `m <= 8` / `m > 16` / `nv <= 8` / `LUNATIC_QSA_ATTN_V3` branches, and the `SlotPtrs` plumbing replacing direct `self.d_gdn_state` / `d_gdn_conv` / `d_ple_conv` / `d_idx_*` / `tok_hist` reads.
- Head/sampling slab helper following `qwen35.rs:3310–3405, 4442`.
- The `cuda::CudaEngine` arm list (`engine.rs:3132–3145, 4609–4650`) and the `LUNATIC_SLOTS` read at `serve/src/lib.rs:2379`.

## Open questions

- Memory at `--slots 64 --ctx 131072`: QSA KV is `160 GiB` (FP16) / `85 GiB` (`Q8_0`) and the indexer pool `~5 GiB`; `info`/`probe` refuse combinations over the budget rather than clamp silently (the budget table lands with the `budget.rs`/`catalog.rs` update).
