# CUDA `--kv-snapshot` (Qwen4 GGUF + HF) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Make `serve --kv-snapshot <file>` save and reload the active Qwen4 conversation on the CUDA backend (GB10 / Blackwell / Ampere, `TP = 1`) for both the GGUF engine (`cuda::qwen4::Qwen4Cuda`) and the HF NVFP4/FP8 engine (`cuda::Qwen4Cuda` in `qwen4_runner.rs`).

**Architecture:** A small CUDA-only file container (`crates/cuda/src/kv_snapshot.rs`: header + cursor) shared by two engine-specific dump/restore bodies. The GGUF engine dumps its linear live KV cache `[0..len)` (trunk + MTP KV, index pool, index tails), the live recurrent state and up to 3 prefix anchors; the HF engine dumps slot 0's KV rows, index pool/tail and the two prompt-cache checkpoints. `serve` calls save at shutdown and restore right after either engine opens; other CUDA engines log that the snapshot is ignored.

**Tech Stack:** Rust, zero-`cuBLAS` CUDA runtime helpers already in `crates/cuda/src/runtime.rs` (`copy_dtoh_raw_async`, `copy_htod_raw_async`, `copy_uva_async`, `copy_dtod_async`, `Stream::synchronize`), `crates/prefix-cache` (`AnchorKind`, `AnchorBacking`, `AnchorMeta`, `MIN_ANCHOR_LEN = 16`, `fnv1a64`).

**Spec:** `docs/superpowers/specs/2026-12-27-cuda-kv-snapshot-design.md`

## Global Constraints

- No new CUDA kernels; host-side copies only. Keep `0` `ptxas` stack spills on `sm_121a`.
- Build check: `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p cuda -p serve --tests`.
- Tests on integrated GB10 run with `-- --test-threads=1`.
- A missing snapshot file is a cold start; a mismatched, corrupt or truncated file logs exactly one warning line (`<engine>: kv snapshot <path> ignored: <reason>`) and starts cold. Startup never fails because of a snapshot.
- Snapshots are written atomically (`<file>.tmp`, then rename); a shutdown with no populated conversation writes nothing and leaves an existing older file untouched.
- Files are not portable across engines (GGUF vs HF), models, context sizes or KV formats; the header rejects every such mix by naming the field.
- Snapshot files hold prompts; `serve`/proxy logs never print their contents.

## Review Focus

1. Restart with a smaller `--ctx` than the snapshot was written with: the header's context-capacity check must reject it with one warning and a cold start, never write past the live cache. (Task 2 step 7, Task 3 step 6)
2. Snapshot file truncated mid-body (partial write, full disk): the reader must stop at the first out-of-range read with `truncated snapshot`, not panic or restore half a conversation. (Task 1 step 4, Task 2 step 7)
3. `--kv-snapshot off` (what the proxy sends to models without `kv_cache`) or an empty `LUNATIC_KV_SNAPSHOT`: no file is read or written and nothing is logged. (Task 1 step 4)
4. Shutdown while no conversation reached `MIN_ANCHOR_LEN` tokens: nothing is written and the previous good snapshot stays intact. (Task 2 step 7, Task 3 step 6)
5. A saved conversation longer than the engine's live rows, or an anchor whose tokens are not a prefix of the saved tokens: dropped at save or skipped with a warning at restore, and the rest of the snapshot still restores. (Task 2 step 1 asserts the restored anchor count; the restore-time prefix check is code-reviewed, no adversarial-file test)

---

### Task 1: Snapshot file container (`crates/cuda/src/kv_snapshot.rs`)

**Files:**
- Create: `crates/cuda/src/kv_snapshot.rs`
- Modify: `crates/cuda/src/lib.rs` (add `pub mod kv_snapshot;` next to the other modules)

**Interfaces:**
- Produces:
  - `pub const MAX_ANCHORS: usize = 3;`
  - `pub fn ident(model_path: &std::path::Path) -> [u64; 3]` — `[fnv1a64(file name bytes), file len, mtime secs]` (same recipe as `crates/model/src/qwen4_gpu.rs::kv_snapshot_ident`; `0` when metadata is unavailable).
  - `pub fn env_path(model_path: &Path) -> Option<(std::path::PathBuf, [u64; 3])>` — reads `LUNATIC_KV_SNAPSHOT`; `None` when unset, empty, or one of `off`, `false`, `none`, `0`.
  - `pub struct Header { pub engine: Engine, pub ident: [u64; 3], pub ctx_cap: usize, pub kv_q8: bool, pub n_layers: usize, pub kv_tok_bytes: usize, pub mtp: bool }` with `pub enum Engine { Gguf = 0, Hf = 1 }`, `pub const HEADER_BYTES: usize = 64;`, `fn encode(&self) -> [u8; 64]` (magic `0x3152_4B43` `"QKC1"` + version `1`, then the fields as LE `u64`s), `fn parse(bytes: &[u8]) -> Result<Header>` (errors: `not a kv snapshot`, `unsupported kv snapshot version N`), `fn check(&self, other: &Header) -> Result<()>` returning `Err("written for a different <field>")` naming the first differing field.
  - `pub struct Reader<'a>` with `fn new(bytes: &'a [u8]) -> Result<Reader<'a>>` (consumes+validates the header), `header(&self) -> &Header`, `fn u64(&mut self) -> Result<u64>`, `fn usize(&mut self) -> Result<usize>`, `fn bool(&mut self) -> Result<bool>`, `fn tokens(&mut self, n: usize) -> Result<Vec<u32>>`, `fn bytes(&mut self, n: usize) -> Result<&'a [u8]>`, `fn finish(&self) -> Result<()>` (`Err("{n} trailing bytes")`). Every read past the end is `Err("truncated snapshot")`.
  - `pub struct Writer` over `Vec<u8>`: `fn new(header: &Header) -> Writer`, `fn u64(&mut self, v: u64)`, `fn usize(&mut self, v: usize)`, `fn bool(&mut self, v: bool)`, `fn tokens(&mut self, t: &[u32])`, `fn bytes(&mut self, b: &[u8])`, `fn finish(self) -> Vec<u8>`.
  - `pub fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()>` — create parent dirs, write `path.with_extension("tmp")`, `std::fs::rename` onto `path`.
  - `pub fn load(path: &Path, expect: &Header) -> Result<Option<Vec<u8>>>` — `Ok(None)` when the file does not exist (silent cold start); otherwise `std::fs::read`, parse the header, `check(expect)`, return `Some(bytes)` (caller builds the `Reader`).
  - `pub fn disabled(value: &str) -> bool` — shared sentinel check (same list as `env_path`).

- [ ] **Step 1: Write the failing unit tests** in `kv_snapshot.rs` (`#[cfg(test)] mod tests`):
  - `header_round_trip_and_field_mismatch_is_named`: encode → parse gives equal fields; changing only `ctx_cap` in `check` yields `Err` whose message contains `context`; changing `engine` yields a message containing `engine`.
  - `reader_rejects_truncation_and_trailing_bytes`: a `Writer` with 3 tokens + 1 bool; a reader over `bytes[..len-1]` fails at `finish`/last read with `truncated snapshot`; a reader over `bytes ++ [0]` fails `finish` with `trailing bytes`.
  - `env_path_honors_disabled_sentinels`: with `LUNATIC_KV_SNAPSHOT` unset, empty, `off`, `false`, `0` → `None`; with a path → `Some` whose ident equals `ident(model)`.
  - `write_atomic_leaves_no_tmp_and_overwrites`: write twice to a temp dir path; file has the second contents and no `.tmp` remains.
- [ ] **Step 2: Run `cargo test --locked -p cuda --lib kv_snapshot -- --test-threads=1`** — Expected: compile error (module missing).
- [ ] **Step 3: Implement `kv_snapshot.rs`** exactly as the Interfaces block. For the field names in `check` use, in order: `engine`, `model`, `context`, `kv quant`, `layer count`, `kv geometry`, `mtp`.
- [ ] **Step 4: Run the tests** — Expected: 4 passed.
- [ ] **Step 5: Commit** `cargo fmt` + `git add crates/cuda/src/kv_snapshot.rs crates/cuda/src/lib.rs && git commit -m "cuda: kv snapshot file container"`.

### Task 2: GGUF engine dump/restore (`crates/cuda/src/qwen4.rs`)

**Files:**
- Modify: `crates/cuda/src/qwen4.rs`
- Create: `crates/cuda/tests/qwen4_kv_snapshot.rs`

**Interfaces:**
- Consumes: Task 1 (`kv_snapshot::*`).
- Produces on `Qwen4Cuda`:
  - field `kv_snapshot: Option<(PathBuf, [u64; 3])>`, set in `open` from `kv_snapshot::env_path(path)`.
  - `pub fn restore_kv_snapshot(&mut self) -> Result<bool>`
  - `pub fn save_kv_snapshot(&mut self) -> Result<bool>`
  - `pub fn tok_hist(&self) -> &[u32]` (test/serve read access; add next to `last_prefix_hit`).

- [ ] **Step 1: Write the failing test** `crates/cuda/tests/qwen4_kv_snapshot.rs`, one `#[ignore]` test `gguf_kv_snapshot_round_trip_restores_conversation` reading `QWEN4_GGUF_PATH` (skip with a clear message when unset). Open the engine exactly as `crates/cuda/tests/qwen4_uva_kv_parity.rs` does (`cuda::Qwen4Cuda::open(path, None, 8192, 512, opts)` with `LUNATIC_KV_SNAPSHOT` set to a temp file path before `open`). Build a `~600`-token prompt (repeat a numbered list so it is not degenerate), prefill it and generate `32` greedy tokens; record `tok_hist()` (prompt + generated) and the generated ids. Call `save_kv_snapshot()` → assert `true` and the file exists. `reset()`; assert `tok_hist().is_empty()`. `restore_kv_snapshot()` → assert `true`, `tok_hist()` equals the saved list, and `prefix_index` anchor count ≥ 1 (`restore_prefix_or_reset(&prompt_without_last_token_id, true)` returns `len - 1` or `len` as a prefix hit — assert `> 0`). Then prefill the saved prompt and generate `32` greedy tokens again; assert the ids equal the uninterrupted run (if they differ, print both and the first differing index and fail with that message).
- [ ] **Step 2: Run** `QWEN4_GGUF_PATH=/home/eran/models/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf CUDA_SM=sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_kv_snapshot -- --ignored --test-threads=1 --nocapture` — Expected: compile error (`save_kv_snapshot` missing).
- [ ] **Step 3: Implement save.** `len = tok_hist.len()`; if `len < MIN_ANCHOR_LEN` print `Qwen4: kv snapshot skipped: no conversation is populated` and return `Ok(false)`. Header from `self.ctx_cap`, `self.kv_q8`, `self.n_qsa_total`, `self.kv_tok_bytes`, `self.has_mtp`. Body, in order: `len`, `mtp_kv_len`, `tick` (`prefix_index` tick; expose `pub fn tick(&self) -> u64` on `PrefixCacheIndex` if no getter exists), tokens; per trunk layer `0..n_qsa_trunk` KV rows `[0..len)` (`d_kv_cache.ptr() + (layer * ctx_cap) * kv_tok_bytes`, `len * kv_tok_bytes` bytes); MTP rows `[0..mtp_kv_len)` from `d_mtp_kv_cache` when `mtp_kv_len == len`; index-pool blocks `[0..len/4)` for the layers `q4_qsa_layer_ranges(n_qsa_trunk, n_qsa_total, true, mtp_ok)` returns (`d_idx_pool.ptr() + (layer * (ctx_cap/4) + 0) * idx_hd_bytes`, `(len/4) * idx_hd_bytes`); per-layer index tails (4 rows at `tail_base = (len & !3) & (IDX_RAW_RING - 1)`, same addressing as `write_q4_anchor_snapshot`) for the same layer ranges; `gdn_state_bytes`, `gdn_conv_bytes`, `ple_conv_bytes` of `live_slot`; `hc_dim*4` bytes of `scratch.d_mtp_h_in` when MTP KV is current. Then `n_anchors` and up to `MAX_ANCHORS` anchors chosen one per kind in the order `PinnedBase, PromptEnd, Structural, GenEnd, Periodic` (newest `last_used_tick` first) from `prefix_index.anchors()` whose `tokens.len() >= MIN_ANCHOR_LEN`, `tokens` is a prefix of `tok_hist`, `backing` is `LiveOnly` or `PendingLive`, and whose `prefix_slots[slot]` has `df_kv_copy.is_none()`; each anchor writes `kind as u64`, `has_aux`, `session_key` (0 = none), `last_used_tick`, `tail_base_slot`, token count, tokens, then the slot storage bytes in the order `[gdn | gconv | pconv | idx tail | mtp_h]` (`q4_anchor_host_offsets()` for sizes; VRAM storage uses `copy_dtoh_raw_async` per buffer, host storage copies from the `HostMappedBuffer` slice). `stream.synchronize()` before reading; `kv_snapshot::write_atomic`.
- [ ] **Step 4: Implement restore.** `kv_snapshot::load` against the engine's header; `Reader`; read `len`, `mtp_kv_len`, tick, tokens; validate `len >= MIN_ANCHOR_LEN`, `len <= ctx_cap`, `mtp_kv_len <= len` (else `Err` → one warning, `Ok(false)`). `reset_live()`, `live_slot = 0`; write KV rows, MTP rows, pool blocks, tails, recurrent state with `copy_htod_raw_async` (or the host slice for `Q4AnchorStorage::Host` on the live side is not needed — live state is always VRAM); set `tok_hist = tokens`, `mtp_kv_len`; call `prefix_index.record_live_written(0, &tok_hist, mtp_ok)`. For each anchor: `starts_with` check against `tok_hist`, else skip with a warning; `prefix_index.plan_save(&tok_hist[..anchor.len], kind, has_aux, session_key, false)` → `None` means skip; copy the anchor's five buffers into `prefix_slots[plan.anchor_slot]` storage, set `tail_base_slot`, then the same `commit_save(plan, &tok_hist, kind, session_key, is_prompt_end = kind == PromptEnd, has_exact_logits = false)` call `save_prefix_ckpt_kind` makes. Restore the tick (`set_tick(saved.max(current))` — add `pub fn set_tick` if no setter exists). Log `Qwen4: restored kv snapshot {path} ({len} tokens, {n} anchors, {MiB} MiB) in {ms} ms`.
- [ ] **Step 5: Run the test** (command from step 2) — Expected: PASS with the restore log line.
- [ ] **Step 6: Run** `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p cuda -p serve --tests` — Expected: clean.
- [ ] **Step 7: Add the Review Focus checks to the same test file** as separate `#[ignore]` tests sharing a helper that produces a saved snapshot: `gguf_kv_snapshot_rejects_other_model_ctx_and_truncation` (restore with the file copied next to a differently named GGUF path → `Ok(false)` + no panic; truncate the file to half → `Ok(false)`; open a second engine on the same GGUF with `ctx 2048` while the snapshot was written at `8192` → `Ok(false)`, warning names the context), `gguf_kv_snapshot_ignores_disabled_and_missing` (`LUNATIC_KV_SNAPSHOT=off` → `save`/`restore` both `Ok(false)`, no file; a nonexistent path → `restore` is `Ok(false)` with no warning). Run — Expected: PASS.
- [ ] **Step 8: Commit** `git add crates/cuda/src/qwen4.rs crates/prefix-cache/src/lib.rs crates/cuda/tests/qwen4_kv_snapshot.rs && git commit -m "cuda(qwen4): save/restore --kv-snapshot"`.

### Task 3: HF engine dump/restore (`crates/cuda/src/qwen4_runner.rs`)

**Files:**
- Modify: `crates/cuda/src/qwen4_runner.rs`
- Create: `crates/cuda/tests/qwen4_hf_kv_snapshot.rs`

**Interfaces:**
- Consumes: Task 1.
- Produces on `cuda::Qwen4Cuda` (HF): field `kv_snapshot: Option<(PathBuf, [u64; 3])>` set in `open_with_device`; `pub fn restore_kv_snapshot(&mut self) -> Result<bool>`; `pub fn save_kv_snapshot(&mut self) -> Result<bool>`; `pub fn prefix_hit(&self) -> usize` (the `hit` returned by the last `begin_prompt`, for the test).

- [ ] **Step 1: Write the failing test** `crates/cuda/tests/qwen4_hf_kv_snapshot.rs`: `#[ignore]` test `hf_kv_snapshot_round_trip_restores_conversation` reading `QWEN4_HF_DIR` (skip when unset). Open as `crates/cuda/tests/qwen4_hf_fused3d.rs:392` does (`open_with_device(&dir, None, 8192, 512, opts, Some("0"))`) with `LUNATIC_KV_SNAPSHOT` set to a temp path. Generate `32` greedy tokens from a `~600`-token prompt; record the output ids. `save_kv_snapshot()` → `true`, file exists. `reset()`; `restore_kv_snapshot()` → `true`. Send the saved prompt + generated ids as a new prompt: assert `prefix_hit() >= saved_len - 1`; generate `16` greedy tokens from the saved prompt again and assert equality with the uninterrupted ids (same failure message style as Task 2).
- [ ] **Step 2: Run** `QWEN4_HF_DIR=<HF snapshot dir of RadixArk/Qwen4-35B-A3B-NVFP4> CUDA_SM=sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_hf_kv_snapshot -- --ignored --test-threads=1 --nocapture` — Expected: compile error.
- [ ] **Step 3: Implement save.** `len` = length of the longest of `prefix.keys.boundary` / `prefix.keys.end` (skip when `len < 16` or the matching `PromptCheckpoint.state` is `None`). Header: `Engine::Hf`, `ctx_cap = slot_ctx_cap`, `kv_q8 = opts.kv_fp8`, `n_layers = cfg.n_layers` (the QSA layer count the slot `qsa` vector has), `kv_tok_bytes = cfg.qsa_kv_dim() * (1 | 2)`, `mtp = has_draft()`. Body: `len`, tokens of the longest key; per QSA layer the `k_cache`, `v_cache`, `kv_scales` rows `[0..len)` (row strides exactly as the hot-ring refresh in `begin_prompt` computes them), `idx_k_pool_and_sc` blocks `[0..len/4)`, `idx_k_tail`; then for each of (`boundary`, `end`) with a populated `state` and `ids.len() <= len`: `which`, `previous`, `ids`, `state.len()`, state bytes (`copy_dtoh_raw_async(state.ptr())`). `write_atomic`.
- [ ] **Step 4: Implement restore.** `load` + `Reader`; validate `len <= slot_ctx_cap`, `len/4` pool blocks; write slot 0 rows/blocks/tails with `copy_htod_raw_async`; for each checkpoint: `DeviceBuffer::alloc(ctx, n)` + `copy_htod_raw_async`, set `prefix.keys.boundary/end = ids`, `checkpoint.previous`, `checkpoint.state`, `vram_used += n`. `slot.pos` is set by `begin_prompt` on the hit. Log `Qwen4(HF): restored kv snapshot ...` in the same shape as Task 2.
- [ ] **Step 5: Run the test** — Expected: PASS.
- [ ] **Step 6: Review Focus checks** in the same file: `hf_kv_snapshot_rejects_truncation_and_cold_when_disabled` (truncate → `Ok(false)`; `off` → `Ok(false)`), and assert an empty-engine `save_kv_snapshot()` returns `Ok(false)` and leaves a pre-existing file's bytes unchanged (Review Focus 4). Run — Expected: PASS.
- [ ] **Step 7: Commit** `git add crates/cuda/src/qwen4_runner.rs crates/cuda/tests/qwen4_hf_kv_snapshot.rs && git commit -m "cuda(qwen4-hf): save/restore --kv-snapshot"`.

### Task 4: `serve` wiring, docs, end-to-end on GB10

**Files:**
- Modify: `crates/serve/src/lib.rs` (`save_kv_snapshot`, the two CUDA open paths)
- Modify: `crates/cli/src/lib.rs` (`--kv-snapshot` help text)
- Modify: `AGENTS.md` ("KV Snapshot Across Proxy Model Switches" section)

**Interfaces:**
- Consumes: `Qwen4Cuda::{save,restore}_kv_snapshot` (GGUF, Task 2) and HF `Qwen4Cuda::{save,restore}_kv_snapshot` (Task 3).

- [ ] **Step 1: Wire `save_kv_snapshot`**: replace `Backend::Cuda { .. } => Ok(false)` with a match: `CudaGraph::Engine(CudaEngine::Qwen4Tp1 { runner, .. }) => runner.save_kv_snapshot()`, `CudaGraph::Qwen4Hf(r) => r.save_kv_snapshot()`, other arms → log once per process (`kv snapshot ignored: {engine} does not support snapshots`, engine = the variant name) and `Ok(false)`. Call `restore_kv_snapshot()` right after each of the two engines is opened in the CUDA load paths (where `CudaGraph::Engine(..)` and `CudaGraph::Qwen4Hf(..)` are constructed), logging failures like the Metal path does. No new serve unit test: the arms are trivial and steps 3–4 exercise the real wiring through `serve`.
- [ ] **Step 2: Run** the Global Constraints check command — Expected: clean.
- [ ] **Step 3: End-to-end on GB10, GGUF**: `./target/release/lunatic-local serve /home/eran/models/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf --ctx 16384 --port 8080 --kv-snapshot /dev/shm/q4.kv` and run `python3 scripts/bench_kv_snapshot.py --port 8080 --tokens 8000 --restart --snapshot /dev/shm/q4.kv` — Expected: the restarted server logs `Qwen4: restored kv snapshot`, and the next request reports `cached_tokens > 0` / `X-Lunatic-Prefix-Status: hit|partial`. Record dump size, dump ms, restore ms and the next-turn TTFT.
- [ ] **Step 4: End-to-end on GB10, HF**: same with the HF directory (`--kv-snapshot /dev/shm/q4hf.kv`) — Expected: `Qwen4(HF): restored kv snapshot` and a cache hit. Record the same numbers.
- [ ] **Step 5: Docs**: update the `AGENTS.md` KV-snapshot section (CUDA column: GGUF + HF, GB10 numbers from steps 5–6, keep the Metal/Vulkan shortcut note and list the engines still unsupported), and the `--kv-snapshot` help line in `crates/cli/src/lib.rs` to `Qwen4 Metal/Vulkan/CUDA: ...`.
- [ ] **Step 6: Commit** `git add crates/serve/src/lib.rs crates/cli/src/lib.rs AGENTS.md && git commit -m "serve: honor --kv-snapshot on CUDA Qwen4 (GGUF + HF)"`.
