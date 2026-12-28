# CUDA `--kv-snapshot` (Qwen4 GGUF + HF) — Design

Date: 2026-12-27
Status: approved (short design)

## Intent

`serve --kv-snapshot <file>` (and the proxy's `kv_cache_dir` / `kv_cache: true`) saves the active
conversation's KV cache at shutdown and reloads it at startup, so the next request that extends that
conversation gets a prefix-cache hit instead of re-prefilling. Today this works only for Qwen4 on
Metal/Vulkan (`crates/model/src/qwen4_gpu.rs`). On CUDA (`nvidia-dgx-spark` / GB10, Blackwell, Ampere)
the flag is accepted and the proxy passes it to every text child, but `serve` returns `Ok(false)`
(`crates/serve/src/lib.rs`, `save_kv_snapshot`) and nothing is restored. The point is carrying a main
agent's conversation across restarts and `exclusive_pool` model switches on a DGX Spark.

## Scope decided in conversation

Both **Qwen4 CUDA engines**, `TP = 1`:

- GGUF `qwen4` / `qwen4exp`: `cuda::qwen4::Qwen4Cuda` (`crates/cuda/src/qwen4.rs`), reached through
  `CudaGraph::Engine(CudaEngine::Qwen4Tp1 { runner, .. })`.
- HF `NVFP4` / `FP8` directory: `cuda::Qwen4Cuda` (`crates/cuda/src/qwen4_runner.rs`), reached through
  `CudaGraph::Qwen4Hf(..)`.

## Goals / non-goals / anti-goals

Goals:
- Dump at graceful shutdown (`SIGTERM` path in `serve`), restore at startup, same CLI/env contract as
  Metal/Vulkan: `--kv-snapshot <file>` / `LUNATIC_KV_SNAPSHOT`, `off` disables.
- A restored snapshot makes the next request that extends the saved conversation report
  `cached_tokens` (header `X-Lunatic-Prefix-Status: hit|partial`), byte-identical recurrent state.
- Missing file = ordinary cold start; mismatched header (different model file, ctx, KV quant,
  geometry, MTP presence), corrupt or truncated file = one warning line, then a cold start. Never
  fails startup.
- Atomic write (`<file>.tmp` then rename), parent directory created on demand.
- Other CUDA engines (`Qwen35*`, Glimmer, Flint, Inkling, Nemotron-H, Hunyuan, Dory2, `TP = 2` and
  PP variants) keep skipping, but `serve` logs one line saying the snapshot was ignored for that
  engine instead of failing silently.

Non-goals (unchanged from the Metal/Vulkan shortcut unless asked later):
- Qwen3.5 / 3.6 (`crates/cuda/src/qwen35.rs`) — follow-up with the same pattern.
- DFlash / DFlash-2 drafter KV (`df_kv_copy`) and exact-prompt logits are not persisted; a restored
  anchor has no drafter copy and runs the first draft round cold.
- Multi-slot HF (`--slots > 1`): only the most recently used slot is saved; restore lands in slot 0.
- Snapshot files are not portable between Metal/Vulkan and CUDA or between the GGUF and HF engines.

Anti-goals:
- A snapshot that restores into a differently-shaped cache (must be rejected by the header).
- A restore that leaves `tok_hist` and the live KV rows inconsistent (would produce wrong tokens
  silently).

## Constraints

- Keep `0` `ptxas` spills on `sm_121a`; no new kernels needed (host-side copies only).
- Zero `cuBLAS`; reuse `crates/cuda/src/runtime.rs` device→host copy helpers
  (`copy_dtoh_raw_async` + `Stream::synchronize`); `KvBuf` may be device or UVA host memory depending
  on `--host-kv`, both are device-addressable so the same copy path serves both.
- On integrated UMA (GB10) host-KV spill is auto-off; host history banks (`host_kv_banks`,
  `PinnedBase` anchors backed by a bank) may not exist. Anchors whose restore needs a bank are skipped
  on save, exactly like anchors carrying a DFlash copy.

## Approaches considered

1. **GGUF engine only.** Smallest. Mirrors the Metal/Vulkan scope. Rejected: the HF NVFP4 path is
   the GB10 recipe's headline Qwen4 engine and would stay a silent no-op.
2. **Both Qwen4 CUDA engines** (chosen). Two engine-specific dump/restore bodies sharing one file
   container and header. "Qwen4 supports snapshots" becomes true on CUDA for both checkpoint forms.
3. **Also Qwen3.5/3.6.** Covers GB10's other headline models but roughly doubles the work and the
   verification matrix. Deferred as a follow-up; the container below is meant to be reusable.

## Design

### File container (new, CUDA-only; magic `QKC1`, version 1)

Header (validated on restore, byte-for-byte):
magic|version, engine id (`0` = GGUF `Qwen4Cuda`, `1` = HF `Qwen4Cuda`), model ident
(file-name FNV-1a hash, size, mtime seconds — reuse `prefix_cache::fnv1a64`), context capacity,
KV quant flag (`kv_q8` / FP8 KV), layer counts (`n_qsa_trunk`, `n_qsa_total` or HF equivalent),
per-token KV bytes, MTP KV presence. A snapshot from the other engine or another model/ctx is
rejected with a message naming the mismatching field.

Body: the live conversation, then anchors.

### GGUF engine (`crates/cuda/src/qwen4.rs`)

The live cache is linear: rows `[0..len)` of `tok_hist` are always current, so one KV dump serves the
conversation and every anchor.

Save (newest live conversation, `len = tok_hist.len()`, skipped with a log line if
`len < prefix_cache::MIN_ANCHOR_LEN`):
- `tok_hist[..len]`, `mtp_kv_len`, tick.
- Per QSA layer, trunk KV rows `[0..len)` from `d_kv_cache`; MTP KV rows `[0..mtp_kv_len)` from
  `d_mtp_kv_cache` when `mtp_kv_len == len`.
- `d_idx_pool` blocks `[0..len/4)`; per-layer `d_idx_raw` tails (4 blocks per layer at the live
  tail base).
- Live recurrent state at `live_slot`: `d_gdn_state`, `d_gdn_conv`, `d_ple_conv`; MTP hidden
  (`scratch.d_mtp_h_in`) when MTP KV is current.
- Up to 3 anchors from `prefix_index` / `prefix_slots` (one per kind, newest first:
  `PinnedBase`, `PromptEnd`, `Structural`, `GenEnd`, `Periodic`), each with kind, tokens,
  `has_aux`, session key, tick, `tail_base_slot` and its slot buffers
  (`[gdn | gconv | pconv | idx tail | mtp_h]`, read from the slot's VRAM or host storage). Anchors
  whose tokens are not a prefix of `tok_hist[..len]`, whose backing is a host history bank, or that
  carry a `df_kv_copy` are skipped.

Restore (after the engine is opened, before the first request):
- Validate header, parse with bounds checks (`truncated snapshot`, `anchor kind`, trailing bytes).
- Write KV rows, pool blocks and tails into the live cache at `[0..len)`; copy recurrent state into
  slot `live_slot`; set `tok_hist`, `mtp_kv_len`, `last_prefix_hit`/tick.
- Recreate each anchor in a fresh prefix slot (`push`-style path next to
  `save_prefix_ckpt_kind` / `commit_save`) with `df_kv_copy = None`.
- Log `Qwen4(CUDA): restored kv snapshot <path> (N tokens, K anchors, X MiB) in Y ms`.

### HF engine (`crates/cuda/src/qwen4_runner.rs`)

Save the most recently used slot (`pos > 0`): its token history (the per-slot tokens used for
prefix matching), `pos`, `k_cache` / `v_cache` / `kv_scales` rows `[0..pos)`, `idx_k_pool_and_sc`
blocks `[0..pos/4)`, `idx_k_tail`, `ssm_state`, `conv_state`, `ple_hist`, `ple_prev`, plus the
`PromptCache` boundary/end checkpoints that are prefixes of those tokens (recurrent + aux buffers).
Restore writes them into slot 0, sets its `pos` and token history, and reinstates the checkpoints.
`hot_k`/`hot_v` rings are refilled from the restored rows on the next prefill, not persisted.

### `serve` wiring (`crates/serve/src/lib.rs`)

- `save_kv_snapshot`: `CudaGraph::Engine(CudaEngine::Qwen4Tp1 { runner, .. })` and
  `CudaGraph::Qwen4Hf(r)` call `runner.save_kv_snapshot()`; every other CUDA arm logs
  `kv snapshot ignored: <engine> does not support snapshots` once and returns `Ok(false)`.
- Restore: call `restore_kv_snapshot()` right after the engine is opened in the CUDA load paths for
  both engines (same place Metal calls it), logging failures without aborting.
- Engines read `LUNATIC_KV_SNAPSHOT` (already set by the CLI from `--kv-snapshot`; empty = off) at
  open time, like `qwen4_gpu.rs`, storing `(PathBuf, ident)`.

### Documentation

- `AGENTS.md` "KV Snapshot Across Proxy Model Switches" section: replace "Qwen4 GPU banks only …
  CUDA and other engines need their own dump/restore" with the CUDA Qwen4 GGUF + HF support and the
  GB10 numbers once measured; keep the Metal/Vulkan `shortcut:` note for other engines.
- `crates/cli/src/lib.rs` help text for `--kv-snapshot`: "Qwen4 GPU" → "Qwen4 Metal/Vulkan/CUDA".

## Verification (on this GB10 host)

1. `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p cuda -p serve --tests`.
2. In-crate test for the GGUF engine's dump/restore against a real checkpoint
   (`QWEN4_GGUF_PATH=/home/eran/models/Qwen4-35B-A3B-GGUF/UD-IQ2_M/…-00001-of-00002.gguf`,
   `--ignored`): prefill a prompt, save, `reset()`, restore, assert `tok_hist`/`mtp_kv_len`/anchor
   tokens equal, then assert a greedy continuation from the restored state matches the un-interrupted
   continuation (or differs only where a near-tie flip occurs, reported as counts).
3. Same test for the HF engine with `RadixArk/Qwen4-35B-A3B-NVFP4` (or `Qwen/Qwen4-35B-A3B-FP8`).
4. End-to-end: `python3 scripts/bench_kv_snapshot.py --port 8080 --tokens 8000 --restart --snapshot /dev/shm/q4.kv`
   against `serve` for one GGUF and one HF checkpoint: the restarted server logs a restore and the
   next request reports `cached_tokens`.
5. Negative paths: wrong model (copy the snapshot next to another GGUF), truncated file, missing
   file — each starts cold with at most one warning.

## Left to the builder

- Exact per-slot token-history field in the HF `SeqSlot` and the `PromptCache` checkpoint API to
  re-register restored checkpoints.
- Whether `prefix_index` exposes a direct "insert anchor with these tokens/buffers" entry point or
  the restore must go through `plan_save`-style bookkeeping; pick the one that keeps
  `PrefixCacheIndex` invariants (eviction order, `MIN_ANCHOR_LEN`).
