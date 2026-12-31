# macOS Metal KV Snapshot Persistence (`Glimmer` & `Qwen35MetalEngine`) — Short Design

## Intent & Goal

Bring macOS Apple Silicon Metal to full parity with Linux Vulkan and CUDA for `--kv-snapshot` / `LUNATIC_KV_SNAPSHOT` / proxy `kv_cache: true` across the two remaining Metal-specific engines:
1. **`ModelGraph::Glimmer`** (`crates/model/src/glimmer.rs`) — Muse Glimmer 1.5 30B (SWA + Global KV, FP16/Q8/paged, optional DFlash-2 draft KV).
2. **`ModelGraph::Qwen35Metal`** (`crates/model/src/qwen35_metal.rs`) — Dense Qwen3.5 / 3.8 (`--slots 1`, non-NVFP4, KV + optional DFlash KV + GDN/conv recurrent anchors) and Hy-MT3 (`cfg.hunyuan`, live per-layer K/V).

## Current State & Constraints

- Every other Metal/Vulkan engine (`Qwen4`, `Qwen35`, `Inkling`, `Dory2`, `Flint`, `NemotronH`) already implements atomic `.tmp`-then-rename `save_kv_snapshot` / `restore_kv_snapshot` with strict header validation and graceful cold-start on missing/mismatched/corrupt files.
- `ModelGraph::Glimmer` and `ModelGraph::Qwen35Metal` currently fall into `_ => Ok(false)` in `crates/serve/src/lib.rs:3946` and never restore snapshots on startup.
- **Non-goals:**
  - Persisting `NemoChonk` or `Neutrino` KV snapshots (neither Metal nor CUDA implements them).
  - Multi-slot (`n_slots > 1`) snapshot persistence for `Glimmer` (single-slot live history only, matching `GlimmerGpu` on Vulkan and `GlimmerCuda` on CUDA).

## Approaches Considered

1. **Engine-native binary snapshot containers (`GLMS` v1 for `Glimmer`, `Q3MS` v1 for `Qwen35MetalEngine`) following the exact pattern of `GlimmerGpu` / `Qwen35Gpu` / `HunyuanGpu` (chosen):** Zero new dependencies, atomic `.tmp` rename, strict model/ctx/geometry/quant header validation, fail-soft cold start on mismatch/corruption.
2. **Route dense `qwen35` and `Hy-MT3` away from `Qwen35MetalEngine`:** Loses `Qwen35MetalEngine`'s Metal 4 DFlash+Weaver and Hy-MT3 translation batching optimizations; rejected.

## Design

1. **`Glimmer` (`crates/model/src/glimmer.rs`):**
   - Add `kv_snapshot: Option<(PathBuf, [u64; 3])>` (populated from `LUNATIC_KV_SNAPSHOT` at open, overridable via `set_kv_snapshot`), `save_kv_snapshot(&self, gpu: &Gpu) -> Result<bool>`, and `restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool>`.
   - Header (`GLMS` v1): `[ident[0..3], ctx, swa_ring, kv_q8, kv_paged, target_kv_specs.len(), draft_kv_count, n_slots]`.
   - Payload: `len`, `oldest`, `history[..len]`, each target KV buffer slice (SWA: `min(len, swa_ring)` aligned to 32 when `kv_paged`; Global: `len` aligned to 32 when `kv_paged`), and each draft KV buffer slice when `draft` is present.
   - On restore: loads into live KV buffers, sets `history` and `oldest`, clears `live_saved_logits` and `cached_plain`, and syncs active history bank if `bank_cache.max_banks > 0`. Skips save/restore when `n_slots > 1` or `history.len() < MIN_ANCHOR_LEN`.
2. **`Qwen35MetalEngine` (`crates/model/src/qwen35_metal.rs`):**
   - Add `kv_snapshot: Option<(PathBuf, [u64; 3])>`, `set_kv_snapshot`, `save_kv_snapshot(&self, gpu: &Gpu) -> Result<bool>`, and `restore_kv_snapshot(&mut self, gpu: &Gpu) -> Result<bool>`.
   - Header (`Q3MS` v1): `[ident[0..3], ctx, hunyuan, n_kv_layers, kv_row_bytes, df_kv_layers, df_row_bytes, ssm_bytes, conv_bytes]`.
   - **Hy-MT3 (`cfg.hunyuan`):** Dumps `live_tokens[..len]` and each `(ik, iv)` K/V buffer slice `[0..len * kv_row_bytes)` from `self.dec`; restores directly into `self.dec` and sets `self.live_tokens`.
   - **Dense Qwen3.5/3.8 (`!cfg.hunyuan`):** Dumps the newest populated `GpuHistoryBank` (`tokens`, per-layer K/V `[0..len)`, optional DFlash K/V `[0..len)`, and up to 4 `GpuRecAnchor`s `(len, ssm, conv)` sorted by newest/longest + base); restores into `cache.banks[0]` (leaving `live_tokens` empty so the next request cleanly restores from bank 0 via `restore_best_prefix`).
3. **Server wiring & docs (`crates/serve/src/lib.rs`, `AGENTS.md`):**
   - Call `restore_kv_snapshot` during `ModelEngine::open` for `ModelGraph::Glimmer` and both `ModelGraph::Qwen35Metal` branches (`hunyuan-dense` and `qwen35`).
   - Wire `ModelGraph::Glimmer(gl)` and `ModelGraph::Qwen35Metal(qm)` into `ModelEngine::save_kv_snapshot`.
   - Update `AGENTS.md` KV snapshot & macOS limitations sections.
4. **Verification:** Real-Metal round-trip tests (save -> restore -> exact/near-zero logit parity + corrupt/mismatch rejection) for `Glimmer`, dense `qwen35` (`Qwen35MetalEngine`), and `hy-mt3` (`Qwen35MetalEngine` with `hunyuan-dense`).
