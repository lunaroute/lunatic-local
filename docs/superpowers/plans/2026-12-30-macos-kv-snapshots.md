# macOS Metal KV Snapshot Persistence Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement `--kv-snapshot` / `LUNATIC_KV_SNAPSHOT` persistence on macOS Metal for `ModelGraph::Glimmer` (`crates/model/src/glimmer.rs`) and `ModelGraph::Qwen35Metal` (`crates/model/src/qwen35_metal.rs`, covering both dense Qwen3.5/3.8 `--slots 1` and Hy-MT3), and wire them into `serve`.

**Architecture:** Add atomic `.tmp`-then-rename `save_kv_snapshot` / `restore_kv_snapshot` methods with strict header validation (`GLMS` v1 for `Glimmer`, `Q3MS` v1 for `Qwen35MetalEngine`) matching the existing Metal/Vulkan snapshot convention, wire them in `crates/serve/src/lib.rs`, and verify round-trip logit parity + corrupt/mismatch rejection on Apple Silicon Metal.

**Tech Stack:** Rust, Metal (`vk::Gpu`), `crates/model`, `crates/serve`, `AGENTS.md`.

**Spec:** `docs/superpowers/specs/2026-12-30-macos-kv-snapshots-design.md`

## Global Constraints

- Follow existing atomic write (`<path>.tmp` -> `fs::rename`) and fail-soft restore (missing/corrupt/mismatched header logs a warning and returns `Ok(false)`) semantics.
- Keep `Glimmer` multi-slot (`n_slots > 1`) snapshot saves/restores as a safe no-op (`Ok(false)`).
- Keep Linux Vulkan and CUDA builds cleanly compiling with zero behavior changes.
- Do not add external dependencies.

## Review Focus

- **`Glimmer` `kv_paged` 32-row alignment & SWA wrap:** When `kv_paged` is true, paged KV blocks are 32 rows; saving/restoring `len` or `swa_ring` rows must copy `rows.next_multiple_of(32).min(buf_rows)` bytes (or full `swa_ring` when `len >= swa_ring`) so partial trailing pages are not truncated. Covered by Task 1.
- **`Glimmer` `draft` KV consistency:** When `draft` is present, saving/restoring must include the draft KV buffers (and reject a snapshot written without draft when opened with draft, or vice versa, via `draft_kv_count` in the header). Covered by Task 1.
- **`Qwen35MetalEngine` Hy-MT3 vs dense Qwen3.5 separation:** Header encodes `cfg.hunyuan as u64`, preventing cross-mode restore; Hy-MT3 dumps/restores `self.dec` + `self.live_tokens`, while dense Qwen3.5 dumps/restores `cache.banks` + `GpuRecAnchor`s (and skips if `cache.banks` has no populated anchor). Covered by Task 2.
- **`Qwen35MetalEngine` `dflash` KV buffer round-trip:** Header pins `df_kv_layers` and `df_row_bytes`; when `dflash` is loaded, bank `df_kv_bufs` are saved and restored alongside trunk `kv_bufs`. Covered by Task 2.
- **Server wiring (`crates/serve/src/lib.rs`):** Both `ModelGraph::Glimmer` and both `ModelGraph::Qwen35Metal` open sites (`hunyuan-dense` and `qwen35`) call `restore_kv_snapshot`, and `ModelEngine::save_kv_snapshot` dispatches both variants under `#[cfg(target_os = "macos")]`. Covered by Task 3.

---

### Task 1: Implement KV Snapshot Persistence for `Glimmer` (`crates/model/src/glimmer.rs`)

**Files:**
- Modify: `crates/model/src/glimmer.rs`
- Test: `crates/model/src/glimmer/tests.rs` (or unit test module in `crates/model/src/glimmer.rs`)

**Interfaces:**
- Consumes: `Glimmer::{target_kv_specs, draft, buffers, history, oldest, bank_cache, kv_q8, kv_paged, swa_ring, ctx, n_slots}`.
- Produces:
  - `Glimmer::set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path)`
  - `Glimmer::save_kv_snapshot(&self, gpu: &Gpu) -> Result<bool>`
  - `Glimmer::restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool>`

- [ ] **Step 1: Add `kv_snapshot` field, `set_kv_snapshot`, `save_kv_snapshot`, and `restore_kv_snapshot` to `Glimmer`**

1. Add `kv_snapshot: Option<(PathBuf, [u64; 3])>` initialized from `std::env::var("LUNATIC_KV_SNAPSHOT")` using `kv_snapshot_ident(&g.path)` (file name hash, size, mtime).
2. Implement `kv_snapshot_header` (`GLMS` v1: `[magic|ver, ident[0..3], ctx, swa_ring, kv_q8, kv_paged, target_kv_specs.len(), draft_kv_specs.len(), n_slots]`).
3. Implement `save_kv_snapshot(&self, gpu: &Gpu) -> Result<bool>`:
   - Return `Ok(false)` if `kv_snapshot.is_none()`, `n_slots > 1`, or `history.len() < MIN_ANCHOR_LEN` (16).
   - Write header + `[len, oldest]` + `history[..len]` + each target KV slice (SWA: `min(len, swa_ring)` rows, rounded up to 32 when `kv_paged`, capped at `swa_ring`; Global: `len` rows, rounded up to 32 when `kv_paged`, capped at `ctx`) + each draft KV slice (if `draft.is_some()`), via `<path>.tmp` + atomic rename.
4. Implement `restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool>`:
   - Return `Ok(false)` if `kv_snapshot.is_none()`, `n_slots > 1`, file missing, or header/size mismatch (logging a warning on mismatch/corruption).
   - Write target & draft KV slices back into `self.buffers` / `draft` buffers, set `self.history`, `self.oldest`, clear `live_saved_logits` / `cached_plain` / `bank_cache`, and call `sync_active_bank` if `bank_cache.max_banks > 0`.

- [ ] **Step 2: Write and run `Glimmer` KV snapshot round-trip test on macOS Metal**

Add a `#[test] fn glimmer_metal_kv_snapshot_round_trip()` test in `crates/model/src/glimmer/tests.rs` (using the existing synthetic toy `Glimmer` builder) that:
1. Prefills a 24-token prompt, saves snapshot, opens a fresh `Glimmer`, restores snapshot, and verifies extending with a 4-token suffix matches an in-memory continuation (`max_diff < 1e-4`, identical argmax).
2. Verifies corrupt bytes and mismatched-ctx headers return `Ok(false)` cleanly.

Run: `cargo test --release --locked --features metal -p model --lib glimmer::tests::glimmer_metal_kv_snapshot_round_trip -- --test-threads=1`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add crates/model/src/glimmer.rs crates/model/src/glimmer/tests.rs
git commit -m "model: add KV snapshot persistence to macOS Metal Glimmer engine"
```

---

### Task 2: Implement KV Snapshot Persistence for `Qwen35MetalEngine` (`crates/model/src/qwen35_metal.rs`)

**Files:**
- Modify: `crates/model/src/qwen35_metal.rs`

**Interfaces:**
- Consumes: `Qwen35MetalEngine::{cfg, dec, dflash, cache, live_tokens}`.
- Produces:
  - `Qwen35MetalEngine::set_kv_snapshot(&mut self, path: Option<PathBuf>, gguf_path: &Path)`
  - `Qwen35MetalEngine::save_kv_snapshot(&self, gpu: &Gpu) -> Result<bool>`
  - `Qwen35MetalEngine::restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool>`

- [ ] **Step 1: Add `kv_snapshot`, `set_kv_snapshot`, `save_kv_snapshot`, and `restore_kv_snapshot` to `Qwen35MetalEngine`**

1. Add `kv_snapshot: Option<(PathBuf, [u64; 3])>` initialized from `LUNATIC_KV_SNAPSHOT` in `Qwen35MetalEngine::open`.
2. Implement `kv_snapshot_header` (`Q3MS` v1: `[magic|ver, ident[0..3], ctx, cfg.hunyuan as u64, dec.kv_idx.len(), kv_row_bytes, df_kv_layers, df_row_bytes, ssm_bytes, conv_bytes]`).
3. Implement `save_kv_snapshot`:
   - If `cfg.hunyuan`: skip if `live_tokens.len() < 1`; write header + `len` + `live_tokens[..len]` + per-layer `(K, V)` slices `[0..len * kv_row_bytes)` from `self.dec.keep`.
   - Else (dense Qwen3.5/3.8): pick newest populated `GpuHistoryBank` with `tokens.len() >= MIN_ANCHOR_LEN` and `!anchors.is_empty()`; write header + `len` + `n_anchors` (up to 4: newest/longest + base) + `bank.tokens[..len]` + per-layer `(K, V)` + optional DFlash `(K, V)` + each anchor's `(a.len, ssm, conv)`.
4. Implement `restore_kv_snapshot`:
   - Validate header and payload bounds; fail soft (`Ok(false)`) with warning on mismatch/corruption.
   - If `cfg.hunyuan`: write `(K, V)` slices into `self.dec.keep`, set `self.live_tokens`, clear `live_logits`/`live_prompt`.
   - Else: allocate a `GpuHistoryBank` (`cap_rows = len.next_multiple_of(BANK_GROW_STRIDE)`), upload `(K, V)` + optional DFlash `(K, V)` + `GpuRecAnchor`s, insert as `self.cache.banks = vec![bank]`, recompute bytes, and clear `live_tokens`/`active_bank`.

- [ ] **Step 2: Write and run `Qwen35MetalEngine` KV snapshot round-trip tests (dense `qwen35` + `hunyuan-dense`)**

Add unit tests in `crates/model/src/qwen35_metal.rs` (or `crates/model/tests/qwen_multislot_metal.rs`) testing:
1. Dense `qwen35` (`Qwen35MetalEngine`): prefill 24 tokens -> save snapshot -> open fresh engine -> restore -> extend by 4 tokens -> verify exact/near-zero logit parity (`max_diff < 1e-4`) vs in-memory continuation + corrupt/mismatch rejection.
2. `hunyuan-dense` (`Qwen35MetalEngine`): prefill 20 tokens -> save snapshot -> open fresh engine -> restore -> extend by 4 tokens -> verify exact/near-zero logit parity (`max_diff < 1e-4`) + corrupt rejection.

Run: `cargo test --release --locked --features metal -p model --test qwen_multislot_metal -- --test-threads=1`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add crates/model/src/qwen35_metal.rs crates/model/tests/qwen_multislot_metal.rs
git commit -m "model: add KV snapshot persistence to Qwen35MetalEngine (dense Qwen3.5 and Hy-MT3)"
```

---

### Task 3: Wire `Glimmer` & `Qwen35Metal` KV Snapshots in `serve` & Update `AGENTS.md`

**Files:**
- Modify: `crates/serve/src/lib.rs`
- Modify: `AGENTS.md`

**Interfaces:**
- Consumes: `Glimmer::{save_kv_snapshot, restore_kv_snapshot}`, `Qwen35MetalEngine::{save_kv_snapshot, restore_kv_snapshot}`.
- Produces: `serve --kv-snapshot` / proxy `kv_cache: true` working end-to-end on macOS Metal for `Glimmer`, dense `qwen35`, and `hunyuan-dense`.

- [ ] **Step 1: Wire restore & save in `crates/serve/src/lib.rs` and update `AGENTS.md`**

1. In `crates/serve/src/lib.rs`:
   - On `ModelGraph::Glimmer` open (around line 3120): call `if let Err(e) = glimmer.restore_kv_snapshot(&gpu) { eprintln!("Glimmer: kv snapshot restore failed: {e:#}"); }`.
   - On `hunyuan-dense` macOS open (around line 3525) and `use_qwen35_metal_dense` open (around line 3545): call `if let Err(e) = qm.restore_kv_snapshot(&gpu) { eprintln!("Qwen35Metal: kv snapshot restore failed: {e:#}"); }`.
   - In `ModelEngine::save_kv_snapshot` (around line 3946): add `#[cfg(target_os = "macos")] ModelGraph::Glimmer(gl) => gl.save_kv_snapshot(gpu),` and `ModelGraph::Qwen35Metal(qm) => qm.save_kv_snapshot(gpu),`.
2. In `AGENTS.md`: update the KV Snapshot section and "macOS (Apple Silicon) limitations" to note that `ModelGraph::Glimmer` and `ModelGraph::Qwen35Metal` (dense Qwen3.5/3.8 and Hy-MT3) now persist KV snapshots on macOS Metal.

- [ ] **Step 2: Run `serve` tests and full workspace check**

Run:
- `cargo test --release --locked --features metal -p serve --lib -- --test-threads=1`
- `cargo check --workspace --tests --locked --features metal`
Expected: PASS with 0 errors.

- [ ] **Step 3: Commit**

```bash
git add crates/serve/src/lib.rs AGENTS.md
git commit -m "serve: wire macOS Metal KV snapshots for Glimmer and Qwen35MetalEngine"
```
