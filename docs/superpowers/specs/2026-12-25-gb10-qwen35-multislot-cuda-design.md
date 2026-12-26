# GB10 CUDA Multi-Slot Continuous Batching for `Qwen35Cuda` (Qwen 3.5/3.6/3.8 dense + MoE GGUF / HF cache) — Design (rev 2)

Rev 2 incorporates a fresh-eyes review. Changes vs rev 1: corrected the qwen4exp claim, split the
c=1 and batched state arenas, fixed the MTP ring hazard, replaced "2–5 line kernel edits" with a
concrete GDN/head/prefill plan, and made slot count a measured parameter (start `B <= 16`).

## 1. Intent & Why

`--slots 2..64` multi-request batching on `sm_121a` (GB10) exists only for `Qwen4Cuda` HF NVFP4
(`crates/cuda/src/qwen4_runner.rs`), `GlimmerCuda`, `NemoChonk` and `InklingCuda`. Qwen 3.5/3.6/3.8
GGUF + the HF→`.lunatic-qwen35-v1` cache run on `Qwen35Cuda` (`crates/cuda/src/qwen35.rs`), which is
single-slot (`CudaEngine::num_slots()` → 1, `crates/cuda/src/engine.rs:2936`), so `serve`'s batcher
(`crates/serve/src/lib.rs:5163`) serialises requests. Qwen4exp GGUF is a **separate** engine
(`crate::qwen4::Qwen4Cuda`, `crates/cuda/src/qwen4.rs`) with its own PLE conv, DSA indexer rings and
hyper-connection state; it is **not** in this scope (rev 1 was wrong about that).

## 2. Goals, Non-Goals, Anti-Goals

### Goals
1. Batched decode (`M = B` independent single-token rows) on `Qwen35Cuda` for `TP = 1`: greedy and
   per-row sampled, `B <= 16` initially (buckets `{2,4,8,16}`), optional 32/64 only if measured.
2. **Zero behaviour change for `--slots 1`** and for the lone-request (`q_len == 1`) fast path,
   including its draft (MTP / DFlash-2), prefix anchors and 5-slot GDN ring.

### Non-Goals
- `qwen4exp` (`Qwen4Cuda`) multi-slot — separate design.
- `TP > 1` / `PP > 1`; batched MTP/DFlash speculation; batched prefix anchors; paged KV; segmented
  `eval_logits_batch`; prefill batching (prefills stay serial per slot, so TTFT for a B-way burst is
  the sum of B prefills — the win is decode throughput).

### Anti-Goals
- Zero cross-slot leakage; `0` `ptxas` spills on `sm_121a`; clean 3-arch check; size asserts updated.

## 3. Approaches

1. **A (selected) — per-row `row_slot`/`row_pos` pointers + separate batched arena.** Reuses every
   row-independent GEMM/MoE/norm kernel; only attention prep/read and GDN state carry the indirection
   (same shape as `GlimmerCuda`'s `row_slots`/`row_positions`).
2. **B — Port the safetensors multi-slot engine's weight loader to `.qsc` GGUF.** Duplicates a
   23-quant loader, gives nothing for Qwen 3.5/3.6/3.8. Rejected.
3. **C — Time-slice single-token steps across slots.** No throughput gain over `--slots 1` (each
   token still streams the full weight payload). Rejected.

## 4. Architecture

### 4.1 Two arenas: c=1 untouched, batched separate

- **c=1 arena unchanged**: `n_state_slots = Q35_STATE_SLOTS` (5), KV at base 0, the existing
  `tok_hist` / `live_slot` / `gpu_kv_tokens` / `prefix_slots` / MTP / DFlash state.
- **Batched arena** (`n_slots = LUNATIC_SLOTS`, only when `LUNATIC_SLOTS > 1` **and `TP = 1`**):
  - KV: `d_kv_cache_batch` of `n_slots * kv_bytes` (not sharing base 0);
  - state: `d_conv_state_batch` / `d_gdn_state_batch` of `[layer][n_slots]`;
  - batcher slots are numbered `0..n_slots-1` in their own index space and never touch c=1 state.
  - `LUNATIC_SLOTS` is **ignored** (with a log) for `TP = 2` — `finish_open` is shared with
    `open_tp2` and `num_slots()` stays 1 there.
- Why not share slot 0 (rev 1): `serve` allocates slots lowest-first
  (`crates/serve/src/lib.rs:5767-5770`), so every batched wave would use slot 0 and invalidate the
  c=1 prefix anchors — the recipe measures 13–32× TTFT from anchor replay
  (`recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md:75`). Sharing also breaks the MTP ring: the host
  advances `live_slot` modulo the constant 5 (`qwen35.rs:4288`, `:4399`) while `write_frame_1d` puts
  `n_state_slots` in `frame[2]`. Separate arenas delete that whole bug class for one extra KV slot.
- `eff_chunk` stays the prefill scratch size. A separate `MAX_BATCH_ROWS = 64` constant sizes only
  the decode-wave scratch (see §4.4).

### 4.2 ABI (`params.rs`, `crates/cuda/cu/qwen4_ops.cu`)

Add to `Q4QsaArgs` (attention) and `Q4GdnArgs` (GDN m1 pair): `const int32_t* row_slot`,
`const int32_t* row_pos`, `int64_t kv_slot_stride` (u32 elements). `nullptr`/`0` ⇒ today's path.
Update the `const _: () = assert!(size_of::<…>() == N)` lines.

- `q4_qsa_prep`, `q4_qsa_decode_gqa_part_v3`, `q4_qsa_attn_splitk_part`: pick `sl = row_slot[m]`,
  `pos = row_pos[m]`, base += `sl * kv_slot_stride`. `q4_qsa_prefill_tc` only adds
  `frame[1] * kv_slot_stride` (single sequence, consecutive rows).
- **GDN: one explicit choice** — batched decode always runs the fused m1 pair
  (`q4_gdn_prep_m1` + `q4_gdn_state_norm_gate_m1`) with `grid.y = B`. Both currently hard-guard
  `a.m != 1` (`qwen4_ops.cu:2548`, `:2599`) and read/write row 0 (`ba[tid]`, `qkvz[c]`,
  `qkv_silu[c]`, `gb[h]`, output) — they need **row offsets** for every activation buffer plus the
  per-row conv/state slot, not just a guard removal. The m>1 kernels (`q4_gdn_conv_silu`,
  `q4_gdn_state_step`, `q4_gdn_prep_m4`, `q4_gdn_conv_silu_par` / `chunk16_tc`) stay single-sequence
  prefill only: they load state once outside the row loop (`:2312-2325`, `:2158-2184`) and
  `conv_silu_par` reads `qkvz[m0-3..m0-1]` (consecutive-token assumption). `q4_gdn_norm_gate_q8` is
  already row-independent.
- Attention dispatch switches on `row_slot != nullptr`, not `m`. Split-K shrinks with `B`
  (`sk = max(1, 128 / (n_kv * B))`), measured per bucket.

### 4.3 Heads and sampling (per format, not "unscreened argmax")

- `Q6KP`/`Q8P` **greedy**: screened argmax runs in chunks of `<= 16` rows (pointer offsets per chunk);
  there is no unscreened `M > 4` Q6KP path today (`launch_prequant_w4a4` refuses repacked Q6KP/Q4KP
  for `m > 4`, `crates/cuda/src/qsc_cuda.rs:1648-1653`).
- `Q6KP` **full logits** (sampled): either keep an unpacked LM-head copy when multi-slot is enabled,
  or evaluate in chunks of `<= 4` rows through the existing path. Pick after measuring the unpacked
  copy's memory on the 35B/122B configs.
- Batched waves **must never** route into `Q35DFlashState` buffers (`use_df_buf`, `qwen35.rs:2452`:
  `df.d_logits`/`df.d_am_*` are only `max_b = block_size.max(16)` rows, `:1718-1725`). Add an
  explicit "batched ⇒ scratch buffers only" rule to `launch_trunk_body_ex`.
- New per-row sampler: `serve` passes per-row `(CudaSampleCfg, seed)` and advances seeds per slot
  (`lib.rs:5824-5840`, `:5958-5963`). `sample_logits_rows_gpu` today takes one config + one base
  seed and caps `m <= 16` with stack arrays [`qwen35.rs:3370-3386`]. Add a per-row entry point with
  `MAX_BATCH_ROWS` buffers.
- Add `Head::AllArgmax` (per-row greedy argmax, no full-vocab write); `Head::LastArgmax` stays
  `head_m = 1` for c=1.

### 4.4 Buffers (`Qwen35Scratch`, `qwen35.rs:1019-1073`)

- Separate `MAX_BATCH_ROWS = 64`: `d_part_o`/`d_part_ml` (indexed `[m][split_k][head]`),
  `d_am_vals`/`d_am_idxs`, `d_argmax`, `d_logits` (`64 * local_vocab * 4` ≈ `60.6 MiB` at vocab
  248320). Do **not** size these by `max_rows` (chunk up to 2048) — that is ~4 GiB for `d_part_o`.
- Load-time fit check in `Qwen35Cuda::finish_open` using `q35_effective_free`, counting c=1 state,
  batched KV + state, prefix slots, MTP KV, scratch and the 64-row buffers. `info` today mismatches:
  HF `info` does not multiply state by slots (`crates/cuda/src/qwen35_hf.rs:456-462`), GGUF `info`
  uses `state_per_slot * slots` which is wrong for the fixed 5-slot c=1 ring
  (`crates/cli/src/budget.rs:116-124`). Fix both to the two-arena model.

### 4.5 Prefill and host methods

- `Qwen35Cuda` has **no** `prefill_slot` (that is `qwen4_runner.rs:2645`), and
  `prefill_with_last_head` is single-stream (`tok_hist` cursor `:3266/3283/3309`, `gpu_kv_tokens`,
  MTP priming `:3313-3348`, prefix anchors `:3352-3356`, DFlash taps `:3290-3295`, `live_slot` +
  `mrope_delta` in `write_frame_1d`). Write a new slot-aware prefill: `(slot, ids)` → local cursor,
  `frame = [pos0, slot, 5, 0]`, force 1D RoPE, skip MTP/DFlash/prefix/`gpu_kv_tokens`, return first
  token. Real host work, not a wrapper.
- `step_batched_slots(slot_ids, toks, positions, samples)`: fill batched `row_slot`/`row_pos`/tokens,
  one `launch_trunk_body_ex(B, Head::AllArgmax | AllLogits, …)` on the batched arena, then the
  per-row sampler. `CudaEngine::num_slots/prefill_ragged_slots/step_batched_slots` gain the
  `Qwen35Tp1` arm (`engine.rs:2936`, `4340`, `4361`).
- `serve` change is needed for one thing: sampled batching with a loaded draft — `front_is_sampled_cuda`
  requires `!eng.has_draft()` (`lib.rs:5218-5232`). Add a capability check (batched waves never use
  the draft; the draft stays on c=1).

## 5. Verification Gates

1. **Compile / spills**: `0` `ptxas` spills in `qwen4_ops.cu` on `sm_121a`; `CUDA_ARCHS=sm_120a,sm_86,sm_121a
   cargo check --locked --no-default-features --features cuda --workspace`; size asserts.
2. **GPU parity (`crates/cuda/tests/qwen35_multislot.rs`)**, using logit tolerances, not
   token-for-token (batched GEMM/MoE reduction order flips near-ties — documented at
   `recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md:74`):
   - batched logits vs `C = 1` within tolerance for B=2/4/8/16, greedy short generations with an
     explicit near-tie policy;
   - permutation invariance (`0` token diffs) and slot reset/re-admission;
   - **35B (Q6KP head) and 122B** (`gqa_rep > 8` ⇒ `q4_qsa_attn_splitk_part`, `qwen35.rs:2280-2284`);
   - mixed per-row sampling configs (greedy + sampled rows) with fixed seeds;
   - c=1 after a batched wave: prefix anchor hit and draft still work; `--slots 1` suite green.
3. **Slot count is measured, not memory-derived.** First measure the knee using the existing
   multi-slot engine (Qwen4 HF NVFP4) on GB10 at ~1K and ~32K context for `C = 1,2,4,8,16,32,64`.
   Rough floor: at full 32K, 35B does ~44 GiB of KV reads + ~7.5 GiB GDN state at B=64 per step
   (~250 tok/s aggregate) vs ~11 GiB + 1.9 GiB at B=16 (~230 tok/s) — 64 slots only pays at short
   context. Add 32/64 buckets only if that measurement supports them.
4. **Live `sparky1`:** `serve --slots 8 --ctx 32768` on `Qwen3.6-35B-A3B` + `Qwen3.5-122B-A10B`,
   `C = 1,2,4,8,16`, record TTFT and aggregate `tok/s`, then update
   `recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`,
   `catalog.rs`, `probe.rs`.

## 6. Phasing

- **P0 (measure, done 2026-12-25 on `sparky1`):** `--no-draft --slots 64 --ctx 4096` and
  `--slots 16 --ctx 32768` on `~/models/Qwen4-35B-A3B-NVFP4` (35B-A3B MoE, the class of
  Qwen3.6-35B-A3B), 128/100 output tokens, `temperature: 0`, distinct prompts per request:

  | ctx | C=1 | C=2 | C=4 | C=8 | C=16 | C=32 | C=64 |
  |---|---|---|---|---|---|---|---|
  | `4K` (short prompt) | 62 | 100 | 159 | 238 | 318 | 370 | 482 tok/s aggregate |
  | `15.6K` prompt | 62 | 100 | 178 | 272 | 381 | — | — |

  Findings: (a) batched decode scales to **C=16 (6.1× on 15.6K, 5.1× on 4K)** and still climbs to
  C=64 at short context (+51% over 16); there is no knee below 16, so the bucket set
  `{2,4,8,16}` with 32/64 added in P2 is justified; (b) **prefill is serial per slot** — TTFT for a
  16-request burst of 15.6K prompts was `72.4 s` (≈ 16 × 4.5 s), so a 16-slot server makes long-prompt
  bursts *slower to first token* than a 1-slot one. This does not block the design (prefill batching
  is out of scope) but must be documented in the recipe, and the fit/build work must not assume
  TTFT improves with slots.

  Also measured: `--slots 16` caps concurrency (`serve` queues beyond slot count) — a C=32 burst ran
  in two `~16`-request waves (TTFT `72.8 s` then `149.6 s`).
- **P1 (correctness):** two arenas, per-row ABI (attention + fused GDN m1 pair), new slot-aware
  prefill, per-row sampler, Q6KP-safe chunked heads, `MAX_BATCH_ROWS` buffers, `B <= 16`, no graphs,
  dense + MoE on `Qwen35Cuda`, load-time fit check. Tests in §5.2. 35B + 122B.
- **P2 (speed + wiring):** per-bucket CUDA graphs, 32/64 buckets (P0 says they pay at short context),
  `serve` sampled-with-draft capability, `info`/`catalog`/`probe` accounting, recipe/benchmarks.
- **P3 (separate designs):** qwen4exp (`Qwen4Cuda`) multi-slot, batched MTP/DFlash, batched prefix
  anchors, `eval_logits_batch`, paged KV only if a workload needs it.

## 7. Implementation Status (2026-12-25)

- **P1 landed** in `docs/superpowers/plans/2026-12-25-gb10-qwen35-multislot-cuda.md` (branch
  `2026-12-25-gb10-qwen35-multislot-cuda`, commits up to `04b9df3`): two arenas, per-row
  `row_slot`/`row_pos`/`kv_slot_stride` ABI, slot-aware serial prefill, per-row sampler, chunked
  `Q6KP`/`Q8P` heads, `MAX_BATCH_ROWS = 64`, `serve` sampled-with-draft capability, fit check and
  `info` accounting. Measured 35B-A3B `UD-IQ4_XS` at `--slots 16`: `82.4 → 123.9 → 189.8 → 258.8 →
  269.1 tok/s` (C=1..16); 122B-A10B `--slots 8`: `19.4 → 67.7 tok/s`. The advertised range in P1 was
  `1..16`.
- **P2 landed** in `docs/superpowers/plans/2026-12-25-gb10-qwen35-multislot-p2.md` (commits
  `016735c..1081d42`):
  - per-bucket CUDA graphs for `step_batched_slots` (`B ∈ {2,4,8,16,32,64}`, one graphless warm-up,
    `Q35_NO_GRAPH=1`/`INK_NO_GRAPH=1` opt-out);
  - FP16 GDN state for the batched arena (`LUNATIC_GDN_FP16_STATE` overrides both arenas);
  - advertised `--slots 1..64` (`QWEN35_MAX_SLOTS = 64` mirrors `MAX_BATCH_ROWS`) with the
    two-arena `info`/`probe` accounting (5 c=1 banks + arena slots at FP16 + per-slot snapshots);
  - **per-slot prompt reuse** (lifted from P3): `Q35BatchSlotCache` snapshots of conv+GDN per slot,
    reused only when a new prompt exactly extends the slot's cached tokens (`ids.starts_with(cached)`,
    cached ≥ 16 tokens, strictly longer; `LUNATIC_NO_BATCH_PREFIX=1` opts out), placed by
    `batched_slot_hint` + `serve::pick_batched_slot`.
  - Measured 35B at `--slots 16`: `81.9 → 131.2 → 204.4 → 293.3 → 301.6 tok/s` (`Q35_NO_GRAPH=1`
    294.6, `LUNATIC_GDN_FP16_STATE=0` 276.4 at C=16); `--slots 32` C=32 `365.0`; `--slots 64
    --ctx 16384` C=64 `469.9`. Batched prefix reuse drops turn-2/3 TTFT of two interleaved 3.8K-token
    conversations from `1,863 ms` to `~100 ms` (lone sampled `939 → 55 ms`).
- **Still deferred (out of scope):** qwen4exp (`Qwen4Cuda`) multi-slot, batched MTP/DFlash
  speculation and burst editing, batched prefill (prompt packing), `eval_logits_batch` on
  `Qwen35Cuda`, paged KV, and reporting batched `cached_tokens` / prefix status in the HTTP usage
  block (batched rows keep reporting `disabled` / `0`). `info` still approximates
  `ctx_aligned`/`Q35_KV_Q8` and the catalog's static `kv_bytes_per_tok` constants stay conservative
  (~1.8× above `info` at `--slots 64`).
