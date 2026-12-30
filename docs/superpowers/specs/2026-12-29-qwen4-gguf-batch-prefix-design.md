# Qwen4 GGUF CUDA `--slots N`: per-slot batched prefix snapshots

**Status:** approved (small follow-up to PR #277)
**Date:** 2026-12-29
**Scope:** `crates/cuda/src/qwen4_slots.rs`, `crates/cuda/src/qwen4.rs`, `crates/cuda/src/engine.rs`, `crates/cli/src/budget.rs`, `crates/cuda/tests/qwen4_slots_parity.rs`.

## Intent and why

In PR #277 (`--slots N` batched decode for Qwen4 GGUF), every request admitted to a batched slot cold-prefills its full prompt even when it extends the previous turn in that slot. In particular, with `--no-draft` a lone sampled request (the default when `temperature` is omitted) enters the batched arena and re-prefills its whole conversation on every turn. `serve` already calls `runner.batched_slot_hint(ids, &free_slots)` (`crates/serve/src/lib.rs:6672`) before calling `reset_seq_slot(sl)` and `prefill_ragged_slots(...)`, and `Qwen35Cuda` already uses this hook for per-slot prefix snapshots (`LUNATIC_NO_BATCH_PREFIX=1` opts out). Mirroring that pattern in `Qwen4Cuda` eliminates cold re-prefills on multi-turn batched conversations and lone `--no-draft` sampled turns.

## Design (mirrors `Qwen35Cuda`, `crates/cuda/src/qwen35.rs:2157, 4035–4100`)

1. **Per-slot snapshot (`SlotPrefixSnap` in `BatchArena`, `qwen4_slots.rs`):**
   - Allocated when `!env_flag("LUNATIC_NO_BATCH_PREFIX")` (one per slot, ~63 MiB/slot on Qwen4-35B at FP16 GDN state):
     - `gdn_state: DeviceBuffer` (1 slot's GDN state, FP16 or FP32 matching `arena.gdn_fp16`)
     - `gdn_conv: DeviceBuffer` (1 slot's GDN conv state)
     - `ple_hist: DeviceBuffer` (1 slot's PLE conv history)
     - `idx_raw_tail: DeviceBuffer` (`n_qsa * 3 * (idx_head_dim / 2) * 4` bytes, ~7.5 KiB/slot — holds the `<= 3` trailing raw indexer rows `[(len & !3) .. len)` so a long decode that wraps the 4096-entry `idx_raw` ring cannot clobber the partial pool block at the end of the cached prompt)
     - `tokens: Vec<u32>` (host tag; empty = invalid)
   - Minimum cached prompt length: `Q4_BATCH_PREFIX_MIN = 16` (same as `Q35_BATCH_PREFIX_MIN`).
2. **`reset_seq_slot(slot)`:**
   - Zeroes only the slot's live working recurrent state (`gdn_state`, `gdn_conv`, `ple_hist`) and resets `slots[slot] = Default::default()`. Leaves `kv`, `idx_pool`, `idx_raw`, and `prefix_snaps[slot]` intact (since `serve` calls `reset_seq_slot` *after* `batched_slot_hint` and *before* `prefill_ragged_slots`, matching `qwen35.rs:2175`).
3. **`batched_slot_hint(ids, candidates) -> Option<usize>`:**
   - Returns the candidate slot whose `prefix_snaps[slot].tokens` is the longest strict proper prefix of `ids` with `cached.len() >= Q4_BATCH_PREFIX_MIN` (`ids.len() > cached.len() && ids.starts_with(cached)`). Wired in `CudaEngine::batched_slot_hint` (`crates/cuda/src/engine.rs:3123`).
4. **`prefill_slot_inner(slot, ids, sample)`:**
   - When `hist_len == 0` (freshly reset slot): check `prefix_snaps[slot]` for a strict proper prefix hit. Clear `prefix_snaps[slot].tokens` **before** modifying the arena so an error/cancel mid-prefill never leaves a half-overwritten tag.
   - On hit (`pos0 = cached.len()`): copy `gdn_state`, `gdn_conv`, `ple_hist` from snapshot into the slot's live buffers, restore the `pos0 & 3` trailing `idx_raw` rows per QSA layer at `(pos0 & !3) & 4095`, seed `slots[slot].tok_hist = cached` and `slots[slot].pos = pos0`, then prefill only `&ids[pos0..]` (preserving chunk boundaries and per-chunk `tok_hist` updates).
   - On miss: zero the slot's live `gdn_state`, `gdn_conv`, `ple_hist` and prefill `&ids[0..]` from `pos = 0` (causal attention and indexer `n_pool = (pos+1)>>2` overwrite KV/pool before reading).
   - After successful prefill (if `ids.len() >= Q4_BATCH_PREFIX_MIN` and snapshots are enabled): copy the post-prefill `gdn_state`, `gdn_conv`, `ple_hist`, and the `ids.len() & 3` trailing `idx_raw` rows per QSA layer into `prefix_snaps[slot]`, synchronize, and record `prefix_snaps[slot].tokens = ids.to_vec()`.
   - Record `self.last_batch_prefix_hit = pos0` (`pub fn last_batch_prefix_hit(&self) -> usize`).
5. **Memory accounting (`crates/cli/src/budget.rs`):**
   - Count the per-slot snapshot (`gdn_state + gdn_conv + ple_hist + idx_raw_tail`) in `BatchArenaBytes` (when `prefix_cache == true`) and mirror it in `budget.rs` (`LUNATIC_NO_BATCH_PREFIX != 1`), keeping `info` within ~3% of engine VRAM.

## Verification

- Toy GPU tests (`crates/cuda/tests/qwen4_slots_parity.rs`):
  1. Turn-2 prefix hit across a non-multiple-of-4 prompt length (`39` tokens, `tail = 3`) after decoding 6 steps and calling `reset_seq_slot`: `last_batch_prefix_hit() == 39`, first token + 4 decode steps + logits match cold prefill (`max |diff| < 1e-2`).
  2. `batched_slot_hint` routes two interleaved conversations to their matching free slots and ignores busy slots not in `candidates`; exact-same-length retry misses cleanly (`hit == 0`).
  3. `LUNATIC_NO_BATCH_PREFIX=1` disables snapshot allocation and reuse (`hit == 0`).
  4. All existing `qwen4_slots_parity` tests (incl. `reset_seq_slot_leaves_other_slots_untouched`) stay green.
- Real GB10 HTTP benchmark (`UD-IQ4_XS --slots 4 --no-draft --ctx 8192`):
  - Two interleaved ~3.8K-token conversations: turn-2 TTFT with vs without `LUNATIC_NO_BATCH_PREFIX=1`.
  - Lone sampled (`T = 0.6`) turn-2 TTFT with vs without `LUNATIC_NO_BATCH_PREFIX=1`.
  - `info --slots 16` vs engine VRAM.
