# GB10 CUDA Multi-Slot Continuous Batching for `Qwen35Cuda` (Qwen 3.5/3.6/3.8 dense + MoE, Qwen4exp GGUF) — Design

## 1. Intent & Why

`--slots 2..64` multi-request batching on `sm_121a` (`NVIDIA GB10`) works only for the engines that
have it ported: `Qwen4Cuda` (HF NVFP4 safetensors, `crates/cuda/src/qwen4_runner.rs`), `GlimmerCuda`
(`--slots 2..64`, paged KV), `NemoChonk`, and `InklingCuda`. Every Qwen 3.5/3.6/3.8 model (dense or
MoE, GGUF or the HF→`.lunatic-qwen35-v1` cache) and Qwen4exp GGUF runs on `Qwen35Cuda`
(`crates/cuda/src/qwen35.rs`), which is single-slot: `CudaEngine::num_slots()` returns `1`
(`crates/cuda/src/engine.rs:2936`), so `serve`'s continuous batcher (`drain_generation_queue`,
`crates/serve/src/lib.rs:5163`) serialises requests and a 128 GiB GB10 is left idle for concurrent
traffic. This is the single biggest gap against Metal / Vulkan / discrete-CUDA engines on this box.

## 2. Goals, Non-Goals, Anti-Goals

### Goals
1. `--slots 1..=64` on `Qwen35Cuda` (`TP=1`, `--pp 1`): per-slot recurrent state and per-slot KV,
   `prefill_ragged_slots` + `step_batched_slots` with `M = B` independent single-token rows, greedy
   and sampled (`sample_logits_rows_gpu` already exists).
2. **Zero change for `--slots 1`**: the existing single-slot path (MTP, DFlash-2, prefix anchors,
   `Q35_STATE_SLOTS` spec ring, `m <= 4` PDL fast path) stays byte-identical in behaviour.
3. Ship in three phases, each independently verifiable on `sparky1`:
   - **P1 (correctness):** per-slot state + per-slot KV + independent-row batched decode for
     `qwen35moe` (the MoE models where batching pays most), no CUDA graphs, no speculation, no
     prefix anchors; verified token-for-token against `C = 1` on `ggml-org-Qwen3.6-35B-A3B`.
   - **P2 (speed + breadth):** per-bucket CUDA graphs (`B ∈ {2,4,8,16,32,64}`), dense `qwen35`,
     `qwen4exp` GGUF (`Qwen4Cuda` in `crates/cuda/src/qwen4.rs` shares the `Q4GdnArgs`/`Q4QsaArgs`
     kernels), `serve`/`cli`/`catalog`/`probe` wiring and numbers for `C = 1..64`.
   - **P3 (deferred, separate design):** batched MTP/DFlash speculation, GPU prefix anchors in
     multi-slot mode, paged KV if a user wants `--slots 64` at `128K`/slot, and segmented
     `eval_logits_batch` (`Qwen35Cuda::eval_logits_batch`) on the same per-row plumbing.

### Non-Goals
- `TP > 1` / `PP > 1` multi-slot; Metal/Vulkan shaders; MTP or DFlash-2 speculation on batched
  waves (`B >= 2`) — a loaded draft stays active on the c=1 path only (§4.1).
- Paged KV in P1/P2 (see §4.4 for the trade-off).

### Anti-Goals
- Zero cross-slot KV or recurrent-state leakage; shuffling slot ids yields `0` token differences.
- `0` `ptxas` stack spills on `sm_121a`; clean `CUDA_ARCHS=sm_120a,sm_86,sm_121a` check; no new
  external libraries; all `#[repr(C)]` size asserts updated.

## 3. Approaches Considered

1. **A (selected) — Per-row slot/pos indirection inside `Qwen35Cuda`'s existing kernels.** The
   kernels already take a 4-word `frame = [pos0, live_slot, n_slots, commit_ring]` and `m` rows;
   GEMM/MoE/norm/rope kernels are already row-independent. Add two optional per-row arrays
   (`row_slot`, `row_pos`) plus a KV slot stride to `Q4GdnArgs`/`Q4QsaArgs`, and reinterpret
   `row_slot != nullptr` as "each of the `B` rows is an independent single-token step in its own
   slot". Prefill stays the existing single-sequence path, just with `frame[1] = slot` and a KV
   slot base. This is the same pattern `qwen4_runner.rs` (`q4_mslot_bind` + tabled pointers) and
   `glimmer.rs` (`row_slots[r]`/`row_positions[r]`) already use on this hardware, so the host half
   is a known shape and all weight-reading GEMM/MoE kernels are reused untouched.
2. **B — Teach `qwen4_runner::Qwen4Cuda` (safetensors, multi-slot) to load `.qsc` GGUF.** Gives
   Qwen4exp GGUF multi-slot with no new kernels, but duplicates a 23-quant weight loader, and gives
   nothing for Qwen 3.5/3.6/3.8, which are the models the GB10 recipe recommends. Rejected.
3. **C — Time-slice / round-robin single-token stepping across slots (no batched GEMM).** Cheap
   but each decode token still streams the full weight payload per slot, so there is no throughput
   gain over serial serving — only latency sharing. Rejected as a goal (it is what `--slots 1`
   already does, one request at a time).

## 4. Technical Architecture

### 4.1 Slot model (`crates/cuda/src/qwen35.rs`)

- `n_slots` read from `LUNATIC_SLOTS` (same as Inkling/Glimmer; `cli --slots` already sets it) in
  `Qwen35Cuda::open_on_device_with_path`. `n_slots == 1` ⇒ today's code path unchanged.
- `n_slots >= 2`:
  - `state_slots = max(n_slots, Q35_STATE_SLOTS)` — the 5-slot speculation ring stays available so
    the lone-request `M = 1` path keeps working unchanged (my call: two extra GDN/conv state slots
    cost < 1 MiB).
  - `d_conv_state` / `d_gdn_state` sized `[layer][state_slot]` (existing `frame[2] = state_slots`).
  - `d_kv_cache` sized `n_slots * kv_bytes` with layout `[slot][layer][ctx][2*nkv][kv_head_u32]`;
    `frame[1]`/`kv_slot` selects the slot base.
  - `scratch` row capacity `M = max(chunk, 64)` (largest batch bucket).
  - `reset_seq_slot(slot)`: zero that slot's conv/gdn state, reset `pos`/`tok_hist`/prefix hints.
    KV is gated causally by `pos`, so it need not be zeroed.
  - Per-slot bookkeeping vector `slot_pos: Vec<usize>` replaces the single implicit cursor; `pos`
    passed to `step_batched_slots` is authoritative (as in Glimmer/Qwen4).
  - **The lone-request (`q_len == 1`) fast path stays alive in multi-slot mode** (my call, same
    split as `GlimmerCuda`): it keeps KV base 0, the GDN ring, prefix anchors, and a loaded draft
    (MTP / DFlash-2) — but the draft and GPU prefix anchors are used **only** by that single-stream
    path, never by a batched wave (`B >= 2`). Admission: `serve`'s engine lock already serialises
    the single-stream path against the batcher, so the one cross-over rule is that
    `reset_seq_slot(0)` (and any batched admission of slot 0) invalidates the c=1 prefix anchors.
    A log line states `multi-slot: draft active on C=1 only` when a draft is loaded with
    `--slots >= 2`.

### 4.2 ABI: per-row slot/pos (`crates/cuda/src/params.rs` + `crates/cuda/cu/qwen4_ops.cu`)

Add to `Q4GdnArgs` and `Q4QsaArgs` (update both `const _: () = assert!(size_of == N)`):
- `const int32_t* row_slot;` — `nullptr` ⇒ current behaviour (`frame[1]`/`frame[2]`).
- `const int32_t* row_pos;` — `nullptr` ⇒ current behaviour (`frame[0] + m`).
- `int64_t kv_slot_stride;` (in `u32` elements) — `0` ⇒ current layout. KV base becomes
  `kv_cache + slot * kv_slot_stride + layer * ctx * slot_stride`.

Kernel edits (all in `crates/cuda/cu/qwen4_ops.cu`; each is a 2–5 line pick + base offset):

| kernel | change |
|---|---|
| `q4_qsa_prep` | `sl = row_slot ? row_slot[m] : frame[1]`; `pos = row_pos ? row_pos[m] : frame[0] + m`; KV base += `sl * kv_slot_stride` |
| `q4_qsa_decode_gqa_part_v3`, `q4_qsa_attn_splitk_part` | same `sl`/`pos`, causal bound `kp <= pos`, KV base += `sl * kv_slot_stride` |
| `q4_qsa_prefill_tc` | KV base += `frame[1] * kv_slot_stride` only (one sequence, rows consecutive) |
| `q4_gdn_prep_m1`, `q4_gdn_state_norm_gate_m1` | drop the `a.m != 1` guard when `row_slot != nullptr`; launch with `grid.y = B`; `sl = row_slot[m]` selects the conv-state snapshot and GDN state |
| `q4_gdn_conv_silu`, `q4_gdn_state_step`, `q4_gdn_norm_gate_q8` | `row_slot != nullptr` ⇒ `ring = false`, each row is an independent 1-token step in `sl = row_slot[m]` (conv tail read/write and GDN state both indexed by `sl`) |
| `q4_qsc_ple_conv_add`, `q4_gdn_prep_m4`, `q4_gdn_state_step_256` (qwen4exp only) | same per-row `sl` pick; **in P2 scope** (my call: without these `qwen4exp` would produce wrong outputs, so they convert with the rest) |
| `q4_qsa_attn_reduce_gate_q8`, all `launch_prequant` GEMM/MoE/norm/rope/DFlash-free kernels | **unchanged** (already row-independent) |

### 4.2b Batched-wave dispatch, buffers and heads (my calls)

- **Attention dispatch switches on `row_slot != nullptr`, not on `m`**: independent-row waves use
  the decode split-K kernels (`q4_qsa_decode_gqa_part_v3` / `q4_qsa_attn_splitk_part`) at every
  bucket size; `q4_qsa_prefill_tc` keeps the single-sequence prefill path only (it assumes
  consecutive positions and reads `frame[0]`/`frame[1]`). Split-K shrinks with `B` to keep total
  CTAs near ~128 (`sk = max(1, 128 / (n_kv * B))`).
- **Buffer caps grown from 4/16 to `max_rows` (64)**: `d_part_o`/`d_part_ml` (indexed
  `[m][split_k][head]`), `d_am_vals`/`d_am_idxs`, `d_argmax`, and `d_logits` (`max_rows * vocab * 4`
  ≈ 39 MB at `B = 64`, needed for sampled rows anyway).
- **New `Head::AllArgmax`**: per-row greedy argmax without writing full-vocab logits. The screened
  `Q6KP`/`Q8P` argmax head stays gated on `head_m <= 16`; rows above that use the unscreened argmax
  (same rule as today). `Head::LastArgmax` keeps `head_m = 1` for the single-stream path only.
- **`sample_logits_rows_gpu` `m <= 16` cap raised to `max_rows`**: P1 ships greedy + sampled up to
  `B = 8`; P2 raises the cap to 64 (sampled `B = 64` is a P2 acceptance item, not P1).

### 4.3 Host methods (`crates/cuda/src/qwen35.rs`, `crates/cuda/src/engine.rs`)

- `Qwen35Cuda::num_slots()`, `slot_ctx_cap()`, `reset_seq_slot(slot)`.
- `prefill_ragged_slots(reqs)`: for each `(slot, ids, sample)` set `frame[1] = slot`, KV slot base,
  run the existing `prefill_slot` logic, return the first token (`sample_logits_rows_gpu` with
  `m = 1` for sampled slots). Duplicate-prompt slot cloning is **not** in P1 (P2 if cheap).
- `step_batched_slots(slot_ids, toks, positions, samples)`: write `d_row_slot[B]`,
  `d_row_pos[B]`, `d_tokens[B]`, set `frame = [0, 0, state_slots, 0]`, call
  `launch_trunk_body_ex(B, Head::LastArgmax | Head::AllLogits, false, false, false, false)` with
  `row_slot`/`row_pos` populated, then `sample_logits_rows_gpu(logits_ptr, B, samples)`.
- `CudaEngine::num_slots()/prefill_ragged_slots()/step_batched_slots()` gain the `Qwen35Tp1` and
  `Qwen4Tp1` arms (`engine.rs:2936`, `4340`, `4361`); `CudaGraph` already delegates. No `serve`
  changes are expected beyond what `num_slots()` advertises — `drain_generation_queue` already
  drives `prefill_ragged_slots`/`step_batched_slots`.
- P2 only: capture `graph_batch[B]` per bucket `B ∈ {2,4,8,16,32,64}` with device-resident
  `row_slot`/`row_pos`/`tokens` (CUDA-Graph safe, mirroring `Q4MslotBindArgs`).

### 4.4 Memory & fit (static KV, P1/P2)

`--ctx` is per slot and `--slots N` multiplies KV by `N` (per-token per-layer `2*nkv*kv_head_u32*4`
bytes across `n_attn` layers). At `--ctx 32768` on a Qwen3.6-35B-A3B GGUF this is ≈`0.65 GiB/slot`,
so `--slots 16` ≈ `10.5 GiB` KV — fine beside `~20 GiB` weights on 128 GiB. `--slots 64 --ctx 128K`
does not fit statically (≈`168 GiB`), which is why paged KV is explicitly deferred to P3 (it needs
the page table in the attention kernels, i.e. a second kernel change on top of this one).
`crates/cli/src/budget.rs` already multiplies `kv_gib`/`state_gib` by `slots` for Qwen35; `info`
must be checked to report the same multiplication and reject a zero-fit combination rather than
OOM at load.

## 5. Verification Gates

1. **Compile / spills:** `0` `ptxas` stack spills in `crates/cuda/cu/qwen4_ops.cu` on `sm_121a`;
   `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`;
   all `params.rs` size asserts pass.
2. **GPU parity test (`crates/cuda/tests/qwen35_multislot.rs`):**
   - `step_batched_slots` over `B = 3` heterogeneous prompts (`[7, 129, 1040]` tokens, crossing the
     `chunk`-size boundary) matches `C = 1` greedy decode token-for-token for each slot.
   - Reversing/permuting slot ids produces `0` differences (zero cross-slot leakage).
   - `reset_seq_slot` then reuse of a slot matches a fresh `C = 1` run.
   - Sampled decode (`T > 0`, fixed seeds) is deterministic under fixed seed and runs without
     errors across slot retirement/re-admission.
   - `--slots 1` (default) regression: existing `qwen35_nvfp4_and_spec` suite unchanged and green.
3. **Lone-request regression under `--slots 8`:** a single `C = 1` request on a `--slots 8` server
   must still take the c=1 path (prefix anchor hit on turn 2, draft active when a draft is loaded)
   and match a `--slots 1` run token-for-token; a following batched wave must start from clean
   slot-0 state (anchors invalidated).
4. **Live `sparky1` (GB10) check on `ggml-org-Qwen3.6-35B-A3B`:** `lunatic-local serve --slots 8
   --ctx 32768`, concurrent `C = 1, 2, 4, 8` requests with `temperature: 0` and explicit
   `max_tokens`; record TTFT and aggregate `tok/s` (P1: correctness only; P2: numbers into
   `recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`).
   Update `crates/cli/src/catalog.rs` and `probe.rs` in lockstep (slots note on `qwen35`/`qwen35moe`/
   `qwen4exp`) per the repo parity rule.

## 6. What's Left to the Builder

- Whether `qwen4exp` GGUF `Qwen4Cuda` (`crates/cuda/src/qwen4.rs`) shares the same `Q4GdnArgs`/
  `Q4QsaArgs` launch sites as `Qwen35Cuda` (P2), or needs its own host wrapper.
- Exact per-slot memory accounting inside `Qwen35Cuda::open_on_device_with_path` (KV, state, scratch)
  and the `--slots` cap check on 128 GiB.
- Which `serve` path sets `positions` per slot (confirm `drain_generation_queue` passes the
  per-request cursor the way Glimmer/Qwen4 expect).
- Graph bucket set and whether `m <= 4` PDL paths should stay enabled in batched mode.
- Exact split-K schedule per bucket (`B = 2..64`) once measured on GB10.
- Whether duplicate-prompt slot cloning (a cheap `DtoD` copy of one slot's KV + state, as in
  `Qwen4Cuda::clone_seq_slot`) is worth adding in P2.
