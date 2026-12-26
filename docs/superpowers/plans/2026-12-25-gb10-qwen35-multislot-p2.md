# GB10 `Qwen35Cuda` Multi-Slot Phase 2 (CUDA graphs, FP16 batched GDN state, advertised slot range, per-slot prefix reuse) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** speed up and complete the multi-slot batching that landed in `docs/superpowers/plans/2026-12-25-gb10-qwen35-multislot-cuda.md`: graph-captured batched decode per bucket, FP16 GDN state for the batched arena, advertised `--slots` range matching the engine (`1..64`) with `info`/`probe` two-arena accounting, and per-slot prompt reuse so batched multi-turn turns warm-start like the c=1 path.

**Architecture:** all on the branch `2026-12-25-gb10-qwen35-multislot-cuda`, on top of `04b9df3`. No new files except test additions; changes stay inside `crates/cuda/src/qwen35.rs`, `-hf.rs`, `engine.rs`, `crates/serve/src/lib.rs` (and `tests/pure.rs`), `crates/cli/src/{catalog,probe,budget}.rs`, and the docs.

**Tech Stack:** Rust + CUDA C++ (no new CUDA kernels in this plan), no new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-25-gb10-qwen35-multislot-cuda-design.md` (rev 2). P2 lists "per-bucket CUDA graphs"; P3's "batched prefix anchors" is lifted here by the human partner.

## Global Constraints

- `--slots 1` (default) behaves byte-identically: c=1 arena, `row_slot = row_pos = 0`, `kv_slot_stride = 0`, `gdn_fp16` unchanged, `reset_seq_slot(0)` = `reset()`.
- Batched waves never touch c=1 state (`d_kv_cache`, `d_conv_state`, `d_gdn_state`, `tok_hist`, `live_slot`, `gpu_kv_tokens`, `prefix_slots`, `dflash`, MTP KV).
- `MAX_BATCH_ROWS = 64`; `num_slots() = n_batch_slots.min(chunk).max(1)`.
- No new CUDA kernels; `0` new `ptxas` spills is a given (nothing under `crates/cuda/cu/` changes).
- No new dependencies. `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace --tests` passes.
- Build/test environment: `PATH=/tmp/shim:$PATH` for `glslc`; do not run the whole `qwen35_nvfp4_and_spec` file (one heavy HF test hangs).
- `--slots 1` unaffected by new env switches unless stated.

## Review Focus

1. A CUDA-graph replay must pick up the *new* `d_row_slot`/`d_row_pos`/`d_tokens` values written by the host between steps (same device pointers, host writes before the graph launch) and must never be captured with pointers to temporaries.
2. A slot whose arena state was zeroed by `reset_seq_slot` and then reused for a *different* prompt must not see the previous prompt's KV or state (the `[0..lcp)` KV is only valid when the cached tokens are an exact prefix of the new prompt).
3. Batched FP16 GDN state (`0x20000`) must not leak into the c=1 arena or into Qwen4's `Q4GdnArgs` launches (the flag bit is shared with `qwen4.rs`).
4. `probe --slots N` and `info --slots N` must agree with the real allocation (c=1 arena + active batched arena + per-slot prefix-cache snapshots), and a `--slots N` that does not fit must still fail at load with the numbers.
5. Graph capture must be skipped cleanly if capture fails (fallback to the non-graph launch, as `try_capture_graph` already does) and must not be attempted for buckets that are not `{2,4,8,16,32,64}`.

---

### Task 1: Per-bucket CUDA graphs for `step_batched_slots`

**Files:**
- Modify: `crates/cuda/src/qwen35.rs`
- Test: `crates/cuda/tests/qwen35_multislot.rs`

**Interfaces:**
- `const BATCH_GRAPH_BUCKETS: [usize; 6] = [2, 4, 8, 16, 32, 64];`
- New fields on `Qwen35Cuda`: `graph_batch: std::collections::HashMap<(usize, bool), GraphExec>` (key `(b, greedy)` where `greedy == true` is the `Head::AllArgmax` wave and `false` the `Head::AllLogits` wave), `graph_batch_seen: std::collections::HashSet<(usize, bool)>`.
- `fn try_launch_batched_graph(&mut self, b: usize, greedy: bool) -> Result<bool>`:
  - returns `false` when `env_flag("Q35_NO_GRAPH")`, when `b` is not in `BATCH_GRAPH_BUCKETS`, or when the `(b, greedy)` graph has not been captured yet;
  - first call for a key records it in `graph_batch_seen` and returns `false` (one graphless warm-up, mirroring `m1_warmed` / `verify_warmed`);
  - second call for a key: `self.graph_batch.insert((b, greedy), try_capture_graph(&self.stream, || { let head = if greedy { Head::AllArgmax } else { Head::AllLogits }; self.launch_trunk_body_ex(b, head, false, false, false, false, Q35Arena::BatchRows) })?.ok_or_else(...)?)` and returns `true` when the insert yields `Some(exec)` (a failed capture is logged once with `eprintln!` and leaves the key un-graphed so later calls keep using the direct launch);
  - subsequent calls: `self.graph_batch.get(&(b, greedy)).unwrap().launch(&self.stream)?;` → `true`.
- `pub fn batch_graph_count(&self) -> usize { self.graph_batch.len() }` — test accessor.
- `step_batched_slots`: after `write_row_slots`, `d_tokens` write and `write_frame_slot(0, 0, 0)`, replace the direct `launch_trunk_body_ex(...)` call with `if !self.try_launch_batched_graph(b, greedy)? { self.launch_trunk_body_ex(b, head, false, false, false, false, Q35Arena::BatchRows)?; }` (head computed as today).
  - Capture must happen **after** the host writes (same order as today) so the captured graph contains only the trunk launches; the per-step host writes stay outside the graph so a replay reads fresh values from the same device pointers.

- [ ] **Step 1: Write the failing test** `batched_wave_uses_graph_bucket`: toy `build_dense_qwen35_toy(&path, 512, 0)` (see `qwen35_multislot.rs` helpers), `LUNATIC_SLOTS=4` + `SLOTS_ENV_LOCK`, two prompts, `prefill_ragged_slots` for slots 0/1, then 6 steps of `step_batched_slots(&[0, 1], …)`; assert (a) tokens equal the c=1 `generate_stream` reference for 6 steps, (b) `eng.batch_graph_count() == 1` after the second step (one greedy bucket `(2, true)`), (c) a mixed wave `[None, Some((temp 0.8, …))]` for 6 steps also matches its `AllLogits` reference and makes `batch_graph_count() == 2`. Run: `PATH=/tmp/shim:$PATH LUNATIC_REQUIRE_GPU=1 cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen35_multislot batched_wave_uses_graph_bucket -- --test-threads=1`. Expected: FAIL (`batch_graph_count` missing).
- [ ] **Step 2: Implement** the fields, `try_launch_batched_graph`, `batch_graph_count`, and the `step_batched_slots` change. Re-run the test: PASS. Run the whole `qwen35_multislot` file (`--test-threads=1`): PASS.
- [ ] **Step 3: Commit** `git add crates/cuda/src/qwen35.rs crates/cuda/tests/qwen35_multislot.rs && git commit -m "perf(cuda,qwen35): capture batched decode wave in per-bucket CUDA graphs"`

---

### Task 2: FP16 GDN state for the batched arena

**Files:**
- Modify: `crates/cuda/src/qwen35.rs`, `crates/cuda/src/qwen35_hf.rs`, `crates/cli/src/budget.rs`
- Test: `crates/cuda/tests/qwen35_multislot.rs`, `crates/cuda/src/qwen35_hf.rs` (`mod tests`), `crates/cli/src/budget.rs` (unit test)

**Interfaces:**
- In `finish_open` after `gdn_fp16`:
  `let gdn_fp16_batch = match env LUNATIC_GDN_FP16_STATE { Some("1")|Some("true") => true, Some("0")|Some("false") => false, _ => n_batch_slots > 0 };`
  `let gdn_slot_bytes_batch = (n_gdn * nv * ds * ds * if gdn_fp16_batch { 2 } else { 4 }).max(16);`
  `d_gdn_batch` allocated with `gdn_slot_bytes_batch * n_batch_slots`; new fields `gdn_fp16_batch: bool`, `gdn_slot_bytes_batch: usize` (c=1 `gdn_fp16` / `gdn_slot_bytes` unchanged).
- In `launch_trunk_body_ex`: `let gdn_fp16 = if arena == Q35Arena::Batch || arena == Q35Arena::BatchRows { self.gdn_fp16_batch } else { self.gdn_fp16 }; let fp16_flag = if gdn_fp16 { 0x20000 } else { 0 };` (replace the `let fp16_flag = if self.gdn_fp16 …` at ~2309; the `replay_gdn_accepted` site stays c=1). Verify the m>1 GDN prefill kernels in the `Batch` arm also receive that flag (grep every `0x20000` in `launch_trunk_body_ex` and make them all use the same local).
- `reset_seq_slot` zeroes `gdn_slot_bytes_batch` for the batched arena; `ensure_batch_fits` `need` uses `gdn_slot_bytes_batch`.
- `info`: in `qwen35_hf.rs::hf_arena_bytes` and `budget.rs` qwen35 branch, batched state banks count at 2 bytes (`state_per_bank/2`) and the c=1 banks at 4 bytes: `state_bytes = 4 * c1_banks * ...` equivalent — concretely pass `state_per_bank_fp32` and compute `c1_banks * s + arena_slots * s / 2` where `s` is the FP32 per-bank bytes. Update the existing unit tests (they assert bank counts; keep the bank-count assertions and add a byte-level assertion for the FP16 batched arena).
- Tests: in `qwen35_multislot.rs`, set `LUNATIC_GDN_FP16_STATE=1` (env guard) in the exact token-for-token parity tests (`batched_decode_matches_c1_greedy`, `batched_decode_permutation_invariance`, `slot_reset_and_reuse`, `mixed_greedy_and_sampled_rows`, `screened_q8p_and_q6kp_batched_head_matches_m1`, `c1_prefix_and_draft_survive_batched_wave`, `batched_wave_uses_graph_bucket`) so both arenas are FP16 and the comparisons stay exact; add `batched_fp16_state_default_runs` which leaves the env unset (c=1 FP32, batched FP16), opens `--slots 2`, prefills two prompts and runs 4 batched steps, asserting it completes with 2 valid tokens per step (no error) — the FP16 kernel path itself is covered exactly by the env=1 parity tests.

- [ ] **Step 1: Write the failing tests** (the new `batched_fp16_state_default_runs`, plus the new byte-level assertions in `qwen35_hf.rs` / `budget.rs`); run them: FAIL (env flag / byte assertion mismatch).
- [ ] **Step 2: Implement** and re-run: `cargo test --locked -p lunatic-local --lib`, `cargo test --locked --no-default-features --features cuda -p cuda --lib qwen35`, `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen35_multislot -- --test-threads=1` → all PASS.
- [ ] **Step 3: Commit** `git add -A && git commit -m "perf(cuda,qwen35): FP16 GDN state for the batched arena"`

---

### Task 3: Advertised slot range `1..64` + probe/info two-arena parity

**Files:**
- Modify: `crates/cli/src/catalog.rs` (`QWEN35_MAX_SLOTS`, `estimate_mem_gib`, 5 `qwen35*` `features` strings), `crates/cli/src/probe.rs` (hint text + parity test), `docs/BENCHMARKS.md`, `AGENTS.md`, `recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md`

**Interfaces:**
- `pub const QWEN35_MAX_SLOTS: u32 = 64;` (mirrors `cuda::qwen35::MAX_BATCH_ROWS`; comment says so).
- `estimate_mem_gib` for `arch == "qwen35" | "qwen35moe"` with `tp == 1`: `arena = if slots > 1 { slots } else { 0 }`; `kv_slots = 1 + arena`; `state_banks = 5 + arena`; keep the existing divide-by-`tp.min(2)` for tp>1 with `arena = 0`.
- probe/catalog parity test (`qwen35_dgx_spark_multislot_1_to_16_probe_and_catalog_parity`, rename to `..._1_to_64_...`): slots `1, 2, 8, 16, 32, 64` runnable with the hint; `65` dropped; Apple Silicon dropped at `2`; `tp > 1` excluded at `2`; and assert every `qwen35`/`qwen35moe` catalog entry's `features` contains `--slots 1..64`.
- Docs: change the `--slots 1..16` wording to `1..64` everywhere it was introduced in the previous phase, and the arena wording "2..16" → "2..64"; drop the `TP=2` mention from the two `supports_tp: false` catalog entries (9B, 4B) while editing them; state `--slots 32` measured 327 tok/s.

- [ ] **Step 1: Write/update the failing tests** in `probe.rs` and `catalog.rs` (range 1..64, `estimate_mem_gib` at slots 1 vs 8 equals the two-arena delta `8 * kv_per_tok*ctx + (8 * state/2)` etc.), run them: FAIL.
- [ ] **Step 2: Implement** the const, `estimate_mem_gib` branch, hint text, `features` strings, parity test, docs. Re-run `cargo test --locked -p lunatic-local --lib` and `probe --slots 64 --ctx 32768` / `--slots 65` on this box (no serve needed).
- [ ] **Step 3: Commit** `git add -A && git commit -m "feat(cli): advertise qwen35 --slots 1..64 and align probe/info two-arena accounting"`

---

### Task 4: Per-slot prefix reuse for batched rows

**Files:**
- Modify: `crates/cuda/src/qwen35.rs`, `crates/cuda/src/engine.rs`, `crates/serve/src/lib.rs`, `crates/cuda/src/qwen35_hf.rs`, `crates/cli/src/budget.rs`
- Test: `crates/cuda/tests/qwen35_multislot.rs`, `crates/serve/tests/pure.rs`

**Interfaces:**
- `const Q35_BATCH_PREFIX_MIN: usize = 16;`
- `struct Q35BatchSlotCache { tokens: Vec<u32>, conv_copy: DeviceBuffer, gdn_copy: DeviceBuffer }`; `Qwen35Cuda` field `batch_cache: Vec<Q35BatchSlotCache>` — one per batched slot, allocated at open when `n_batch_slots > 0` unless `LUNATIC_NO_BATCH_PREFIX=1` (then empty ⇒ reuse disabled). Snapshot sizes: `conv_slot_bytes` + `gdn_slot_bytes_batch`.
- `pub fn last_batch_prefix_hit(&self) -> usize` — LCP length used by the most recent batched prefill (0 = full prefill).
- `pub fn batched_slot_hint(&self, ids: &[u32], candidates: &[usize]) -> Option<usize>` — the candidate in `candidates` whose `batch_cache.tokens` is a **proper, non-empty prefix** of `ids` (`!tokens.is_empty() && ids.len() > tokens.len() && ids.starts_with(tokens)` with `tokens.len() >= Q35_BATCH_PREFIX_MIN`), longest such; `None` otherwise.
- `prefill_batched_slot_head`:
  1. If the cache is enabled and `slot < batch_cache.len()` and `ids` starts with `batch_cache[slot].tokens` (non-empty, length ≥ `Q35_BATCH_PREFIX_MIN`, and `ids.len() > tokens.len()`): restore `conv_copy → arena conv[slot]`, `gdn_copy → arena gdn[slot]` via `copy_dtod_async`, set `pos0 = tokens.len()`, `self.last_batch_prefix_hit = pos0`; otherwise `pos0 = 0`, `last_batch_prefix_hit = 0`, and zero the slot's conv+gdn arena state (`memset_zero_async` on that slot's slices) before the loop.
  2. Loop `off` from `pos0` while `off < ids.len()` as today (chunks of `self.chunk`, `write_frame_slot(off, slot, 0)`).
  3. After the last chunk (before reading the head result), save the snapshot: `conv[slot] → conv_copy`, `gdn[slot] → gdn_copy` (`copy_dtod_async` + `stream.synchronize()`), `tokens = ids.to_vec()`.
  - Under `LUNATIC_GDN_FP16_STATE` both arenas are FP16 or both FP32; the snapshot copies `gdn_slot_bytes_batch` bytes either way.
- `reset_seq_slot(slot)`: zeroes the slot's arena state as today and **keeps** `batch_cache[slot]` (tokens + copies) so the next turn on that slot can reuse it; on a different prompt the prefill path zeroes the slot state and overwrites the cache.
- `engine.rs` / `serve` plumbing: `Qwen35Cuda::batched_slot_hint` → `CudaEngine::batched_slot_hint(ids, candidates) -> Option<usize>` (Qwen35Tp1 arm, else `None`) → `CudaGraph::batched_slot_hint` (`Engine` arm, else `None`) → `ServeEngine::batched_slot_hint`. In the CUDA batcher admission (~`crates/serve/src/lib.rs:5816`), replace `let sl = free_slots.pop().unwrap();` with: `let sl = match runner.batched_slot_hint(req.ids.as_slice(), &free_slots) { Some(s) => { let i = free_slots.iter().position(|&x| x == s).expect("hint in free_slots"); free_slots.remove(i) }, None => free_slots.pop().unwrap() };`
- Accounting: `ensure_batch_fits` `need += n_batch_slots * (conv_slot_bytes + gdn_slot_bytes_batch)` when the cache is enabled; `info` (`hf_arena_bytes`, `budget.rs`) state adds `arena_slots * (conv + gdn)/slot` for the snapshots (bank-count test updated: batched state counts `2 × arena_slots` at half bytes).

- [ ] **Step 1: Write the failing tests** in `qwen35_multislot.rs` (with `LUNATIC_GDN_FP16_STATE=1` and `SLOTS_ENV_LOCK`):
  - `batch_prefix_reuse_matches_full_prefill`: `--slots 2`; prompt A (e.g. 24 tokens), `prefill_ragged_slots`, 3 `step_batched_slots`, `reset_seq_slot(0)`; prompt B = `A ++ 8 extra tokens`; `prefill_ragged_slots([(0, B, None)])`; assert `eng.last_batch_prefix_hit() == A.len()` and the returned first token equals a fresh c=1 `generate_stream(B, 1, …)` token; then 4 more batched steps also match the c=1 continuation.
  - `batch_prefix_miss_on_different_prompt`: same setup, prompt C differing at token 3; assert `last_batch_prefix_hit() == 0` and the result matches c=1.
  - `batched_slot_hint_picks_prefix_slot`: fill slot 0 with A and slot 1 with a distinct prompt D; `batched_slot_hint(B, &[0, 1]) == Some(0)`, `batched_slot_hint(D ++ extra, &[0, 1]) == Some(1)`, `batched_slot_hint(C, &[0, 1]) == None`, and a short (< 16 tokens) prefix returns `None`.
  - `serve/tests/pure.rs`: a pure test for the admission choice (`pick_slot_with_hint(free_slots, hint)` helper extracted in `serve/src/lib.rs`, or assert the existing helper shape) — `hint Some(1)` removes index of 1; `hint None` pops the last.
- [ ] **Step 2: Implement**, re-run the new tests, the full `qwen35_multislot` file, `cargo test --locked -p serve --test pure cuda_batched_sampling` (+ the new pure test), `cargo test --locked -p lunatic-local --lib`, `cargo test --locked --no-default-features --features cuda -p cuda --lib qwen35`, and the 3-arch CUDA workspace check.
- [ ] **Step 3: Commit** `git add -A && git commit -m "perf(cuda,serve,qwen35): per-slot prompt reuse for batched waves"`

---

### Task 5: Live GB10 measurement and docs

**Files:**
- Modify: `recipes/qwen35-qwen36/qwen35-qwen36-dgx-spark.md`, `docs/BENCHMARKS.md`, `AGENTS.md`

- [ ] **Step 1: Rebuild** `PATH=/tmp/shim:$PATH cargo build --release --locked --no-default-features --features cuda --bin lunatic-local` and re-run the 35B sweep (`Qwen3.6-35B-A3B-UD-IQ4_XS.gguf`, `--slots 16 --ctx 32768 --no-draft`, `C = 1,2,4,8,16`, `max_tokens 128`, `temperature 0`) with `/tmp/p0_sweep.py`; compare against the previous phase's `82.4 / 123.9 / 189.8 / 258.8 / 269.1 tok/s` (graphs + FP16 state).
- [ ] **Step 2: Measure batched prefix reuse** on the same server: one conversation (prompt A, then turn-2 = A ++ suffix, then turn-3) sent alone, and the same conversation repeated with 2-4 concurrent conversations, with `stream: false` or the decode time; record TTFT and whether `last_batch_prefix_hit` kicked in (log line on reuse: add an `eprintln!` when `last_batch_prefix_hit > 0` is only for the test? — use the measured TTFT and a temporary log line if needed; keep the log line only under `LUNATIC_Q35_DEBUG=1`). Also verify a `--slots 64 --ctx 16384` serve starts and `info` matches.
- [ ] **Step 3: Update the three docs** with the new numbers (graphs/FP16 state effect), the prefix-reuse behaviour (exact-prefix only, ≥16 tokens, needs the conversation to land on the slot holding its prefix via `batched_slot_hint`, disabled by `LUNATIC_NO_BATCH_PREFIX=1`), and the `--slots 1..64` range.
- [ ] **Step 4: Commit** `git add -A && git commit -m "docs(gb10): Qwen35Cuda multi-slot phase 2 measurements"`

---

## Deferred (do not implement in this plan)

- Batched MTP/DFlash speculation and burst editing.
- Batched prefill (packing the wave's prompts into one pass).
- Reporting batched `cached_tokens` / prefix status in the HTTP usage block (serve currently publishes `disabled` for batched rows).
- Paged KV; `eval_logits_batch` on `Qwen35Cuda`; `qwen4exp` multi-slot.
