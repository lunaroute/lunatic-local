# Glimmer Metal Calibrated DFlash-2 Tree Speculation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add calibrated best-first DFlash-2 tree speculation (`Tree-8`/`Tree-16`/`Tree-32`, greedy and `T > 0` sampled, FP16 and `--kv-q8` KV) to the Apple Silicon Metal `Glimmer` engine.

**Architecture:** Build the calibrated best-first `DraftTree` on CPU in `crates/model/src/glimmer/dflash.rs` from the existing UMA `gates`/`pairs` readback, verify it in a single GPU pass using `f.flags == 2u` logical-depth attention (`OP == 17` / `OP == 3`) and logical-depth draft NeoX RoPE (`OP == 9`) over `FRAME_WORDS`, walk the tree on CPU (sampling only along the accepted path for exact `T > 0` RNG parity), and compact non-identity accepted paths in ascending depth order via `Item::Copy`.

**Tech Stack:** Rust (`crates/model`), Apple Silicon Metal 3/4 Shading Language (`crates/model/src/glimmer.metal`, `crates/model/src/glimmer/dflash.metal`).

**Spec:** `docs/superpowers/specs/2026-12-27-glimmer-metal-calibrated-tree-design.md`

## Global Constraints
- Single-slot Metal engine only (`Tree-32` max using `u32` ancestor bitmasks inside existing `FRAME_WORDS`).
- Env vars and defaults must match GB10 CUDA: `LUNATIC_GLIMMER_TREE` (`auto` default ON, `0`/`off`/`false` linear Viterbi, `8`/`16`/`32` fixed), `LUNATIC_GLIMMER_TREE_TEMP` (`inv_temp`, default `0.65`, clamped `0.1..=10.0`), optional `LUNATIC_GLIMMER_TREE_TAU` (`tau = 1/inv_temp`, clamped `0.1..=10.0`, used when `TREE_TEMP` is unset), `LUNATIC_GLIMMER_TREE_BETA0` (`1.0`, clamped `0.0..=10.0`), `LUNATIC_GLIMMER_TREE_BETA_DEEP` (`1.0`, clamped `0.0..=10.0`), `LUNATIC_GLIMMER_TREE_GAMMA` (`1.0`, clamped `0.1..=1.0`).
- Zero regressions on `f.flags == 0` linear decode/prefill/Viterbi/BurstEdit and `f.flags == 1` segmented `/v1/decisions` (`eval_logits_batch`).
- All Metal unit & hardware GPU tests must pass via `cargo test --locked --features metal -p model --lib glimmer`.

## Review Focus
1. **Explicit `beta0 = 0.0` or `beta_deep = 0.0`:** must scale transition edges by `0.0` (pure unary scores), never silently defaulting back to `1.0`.
2. **Unused `-2` tree slots:** when fewer than `tree_size - 1` valid edges exist, unused slots must carry `parent = -2`, `depth = 1`, `token = anchor` (valid for `embed_tokens`), `anc_mask = 1 | (1 << step)`, and must never be accepted during greedy or sampled tree walk.
3. **`SampledDecode` (`--kv-q8` + `T > 0`) under `f.flags == 2u`:** `OP == 0` in `glimmer.metal` must check `f.flags == 1u` (not `f.flags != 0`) so tree verification scores row `t = group.y` instead of reading `f_ext[520 + group.y]`.
4. **`Frame.flags` reset (Invariant 1):** `run_tree_verify` must clear `frame[2] = 0` immediately after verification (including on error) so follow-up `propose`, `run_token`, `BurstEdit`, or `eval_logits_batch` dispatches never read stale tree metadata.
5. **Ring-wrap KV compaction (`compact_tree_kv`):** compacting a non-identity path (`0 < path[1] < ... < path[emitted - 1]`) straddling the SWA `ring` wrap boundary must copy every slot cleanly in ascending order without overwriting unread source slots.

---

### Task 1: Calibrated Best-First Tree Builder & Tree Rejection Samplers

**Files:**
- Modify: `crates/model/src/glimmer/dflash.rs`

**Interfaces:**
- Produces in `crates/model/src/glimmer/dflash.rs`:
  - `pub(super) const UNUSED_TREE_PARENT: i32 = -2;`
  - `pub(super) struct TreeConfig { pub enabled: bool, pub fixed_size: Option<usize>, pub inv_temp: f32, pub beta0: f32, pub beta_deep: f32, pub gamma: f32 }` with `TreeConfig::from_env() -> Self`
  - `pub(super) struct DraftTree { pub tokens: Vec<u32>, pub parents: Vec<i32>, pub depths: Vec<u32>, pub anc_masks: Vec<u32>, pub node_probs: Vec<f32> }` with `DraftTree::truncate(&mut self, new_len: usize)`
  - `fn build_calibrated_tree(anchor: u32, tree_size: usize, vocab: u32, cand_ids: &[[u32; TOP_K]], unary_vals: &[[f32; TOP_K]], trans_edges: &[[[f32; TOP_K]; TOP_K]], cfg: &TreeConfig) -> DraftTree`
  - `impl Draft { fn tree_select(&self, anchor: u32, draft_n: usize, tree_size: usize, gates: &[f32], pairs: &[[f32; 2]], cfg: &TreeConfig) -> DraftTree }`
  - `fn verify_tree_greedy(tree: &DraftTree, target: impl FnMut(usize) -> Result<u32>, sink: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<usize>, usize, usize, u32, bool)>`
  - `fn verify_tree_sampled(tree: &DraftTree, logits_buf: &mut [f32], vocab: usize, scale: f32, cap: f32, cfg: &SampleCfg, rng: &mut Rng, sink: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<usize>, usize, usize, u32, bool)>`

- [ ] **Step 1: Write failing unit tests in `crates/model/src/glimmer/dflash.rs`**

Add unit tests covering:
1. `calibrated_tree_matches_pr78331_and_respects_beta_zero`: verifies exact softmax-lattice best-first expansion, tie-breaking (smaller parent `u`, then smaller `cand_id`), branching when root splits mass across 2 children, `beta0 = 0.0` ignoring `trans_edges[0]` completely, `gamma < 1.0` favoring breadth over depth, `Tree-32` setting bit 31 in `anc_masks`, and `DraftTree::truncate(8)` matching a direct `tree_size = 8` build identically.
2. `calibrated_tree_handles_unused_slots_safely`: feeds non-finite scores so only 3 valid edges exist for `tree_size = 8`; asserts slots `4..8` have `parent == UNUSED_TREE_PARENT`, `depth == 1`, `token == anchor`, `anc_mask == 1 | (1 << s)`, `node_prob == 0.0`, and `verify_tree_greedy` never accepts an unused slot even if target predicts `anchor`.
3. `verify_tree_greedy_walks_branch_and_stops_cleanly`: tests a branching tree (`parents = [-1, 0, 0, 1, 2]`), verifying a target matching branch `0 -> 2 -> 4` returns `path = [0, 2, 4]`, `emitted = 3`, `accepted = 2`, plus early sink stop.
4. `verify_tree_sampled_matches_plain_rng_for_rng`: tests a branching tree with `SampleCfg { temp: 0.7, top_k: 8, top_p: 0.9, min_p: 0.0 }`, confirming that walking the accepted branch calls `sample::sample` once per emitted token and matches sequential `sample::sample` token-for-token and post-round `rng.next_f64().to_bits()` identically.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --locked --features metal -p model --lib glimmer::dflash::calibrated_tree`
Expected: FAIL to compile (`TreeConfig`, `DraftTree`, `build_calibrated_tree`, `verify_tree_greedy`, `verify_tree_sampled` undefined).

- [ ] **Step 3: Implement `TreeConfig`, `DraftTree`, `build_calibrated_tree`, `Draft::tree_select`, `verify_tree_greedy`, and `verify_tree_sampled` in `crates/model/src/glimmer/dflash.rs`**

- `TreeConfig::from_env()` reads `LUNATIC_GLIMMER_TREE` (`0`/`false`/`off` -> `enabled = false`; `8`/`16`/`32` -> `fixed_size = Some(v)`; unset/`auto` -> `enabled = true, fixed_size = None`), `LUNATIC_GLIMMER_TREE_TEMP` (default `0.65`, clamped `0.1..=10.0`; if unset and `LUNATIC_GLIMMER_TREE_TAU` is finite, `inv_temp = (1.0 / tau.clamp(0.1, 10.0)).clamp(0.1, 10.0)`), `LUNATIC_GLIMMER_TREE_BETA0` (`1.0`, `0.0..=10.0`), `LUNATIC_GLIMMER_TREE_BETA_DEEP` (`1.0`, `0.0..=10.0`), `LUNATIC_GLIMMER_TREE_GAMMA` (`1.0`, `0.1..=1.0`).
- `build_calibrated_tree` mirrors PR #78331 `build_calibrated_tree_cpu` in FP32 with `anc_masks: Vec<u32>` (`tree_size.clamp(1, 32)`).
- `Draft::tree_select` extracts `top16` per step `0..eff_steps`, computes FP32 `trans_edges` via `decode_sel_row` (same `q_mat` dot product as `viterbi_select`), and delegates to `build_calibrated_tree`.
- `verify_tree_greedy` / `verify_tree_sampled` walk `cur = 0`, emit `tok`, search `c in 1..tree.tokens.len()` for the first `tree.parents[c] == cur as i32 && tree.tokens[c] == tok`; if found and `!stop`, push `c` to `path` and advance `cur = c`; else return `(path, emitted, accepted, tok, stop)`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cargo test --locked --features metal -p model --lib glimmer::dflash::`
Expected: PASS (all new + existing `dflash` unit tests).

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/glimmer/dflash.rs
git commit -m "feat(metal,glimmer): add calibrated DFlash-2 best-first tree builder and tree verifiers"
```

---

### Task 2: Logical-Depth Metal Tree Attention & Draft NeoX RoPE

**Files:**
- Modify: `crates/model/src/glimmer.metal`
- Modify: `crates/model/src/glimmer/dflash.metal`
- Test: `crates/model/src/glimmer/tests.rs`

**Interfaces:**
- Consumes: `Frame` layout (`frame[0] = pos0`, `frame[1] = n`, `frame[2] = flags` where `2u` = tree mode, `f_ext[8 + i] = pos0 + depth[i]`, `f_ext[264 + i] = anc_mask[i]`).
- Produces: Metal shader support for `f.flags == 2u` in `OP == 0` (guard `f.flags == 1u`), `OP == 3`, `OP == 17` (both `KV_Q8 == 0` and `KV_Q8 == 1`), and `OP == 9` (`dflash.metal`).

- [ ] **Step 1: Write failing Metal GPU tests in `crates/model/src/glimmer/tests.rs`**

Add hardware Metal tests (using `hardware_gpu(Gpu::new())?`):
1. `tree_attention_op3_and_op17_match_fp32_ref`: tests both `kv_q8 = false` and `kv_q8 = true`, with a branching 16-node tree including sibling branches and an unused `-2` slot (`anc_mask = 1 | (1 << 15)`), across two geometries:
   - tight sliding window (`ring = 24, window = 3, pos0 = 20`) straddling ring wrap so flattened-index vs logical-depth window bugs fail immediately;
   - global layer (`window = 0, ring = 64, pos0 = 19`).
   Compares `OP == 3` and `OP == 17` against a dense FP32 reference (`atol < 1e-4` for FP16 KV; `OP == 17` vs `OP == 3` `< 1e-5` and vs FP32 ref `< 3e-2` for Q8 KV).
2. `tree_op0_head_ignores_segmented_table_when_flags_is_2`: runs `OP == 0` with `p.ring = 1`, `grid.y = 4`, `f.flags = 2`, and non-zero garbage in `f_ext[520..524]`; asserts output matches `f.flags = 0` row-for-row.
3. `tree_draft_rope_op9_uses_logical_depth`: runs `OP == 9` (`k = 0` inject mode) on a 4-node branching tree (`depths = [0, 1, 1, 2]`, `pos0 = 17`) with `f.flags = 2` and compares each physical slot `(17 + c) % ring` against running `OP == 9` with `f.flags = 0` at `f.pos = 17 + depths[c]` (bit-exact `u16` match).

- [ ] **Step 2: Run new GPU tests to verify failure**

Run: `cargo test --locked --features metal -p model --lib glimmer::tests::tree_`
Expected: FAIL (shader assertions fail on `f.flags == 2`).

- [ ] **Step 3: Update `crates/model/src/glimmer.metal` and `crates/model/src/glimmer/dflash.metal`**

- `glimmer.metal`:
  - `OP == 0`: change `(p.ring && f.flags)` to `(p.ring && f.flags == 1u)`.
  - `OP == 3`: when `f.flags == 2u`, read `anc = f_ext[264u + g.y]`, iterate prefix keys `j = begin + sg; j < f.pos; j += 8` (slot `j % p.ring`), then iterate tree keys `c = sg; c < f.n; c += 8` attending iff `((anc >> c) & 1u) != 0u && f_ext[8u + c] >= begin` (slot `(f.pos + c) % p.ring`). Keep `f.flags == 0u` and `f.flags == 1u` paths unchanged.
  - `OP == 17`: same `f.flags == 2u` two-loop prefix + ancestor-mask split across `hl = 0..4` for both `KV_Q8 == 0` and `KV_Q8 == 1`.
- `dflash.metal`:
  - `OP == 9`: read `constant uint *f_ext = reinterpret_cast<constant uint *>(&f); uint pos = (f.flags == 2u) ? f_ext[8u + g.y] : (f.pos + g.y); uint phys = f.pos + g.y;` — use `pos` for `angle = float(pos) * inv_freq[i]` and `phys` for `slot = ((phys % p.ring) * p.m + h) * 128 + i`.

- [ ] **Step 4: Run Metal GPU tests to verify pass**

Run: `cargo test --locked --features metal -p model --lib glimmer::tests::`
Expected: PASS (all new tree shader tests + all existing Glimmer Metal shader/graph tests).

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/glimmer.metal crates/model/src/glimmer/dflash.metal crates/model/src/glimmer/tests.rs
git commit -m "feat(metal,glimmer): add logical-depth tree attention and draft RoPE shaders"
```

---

### Task 3: Wire Tree Proposal, Verification, Compaction & End-to-End Integration

**Files:**
- Modify: `crates/model/src/glimmer.rs`
- Modify: `crates/model/src/glimmer/dflash.rs`
- Modify: `crates/model/src/glimmer/tests.rs`

**Interfaces:**
- Consumes: `TreeConfig`, `DraftTree`, `Draft::tree_select`, `verify_tree_greedy`, `verify_tree_sampled` (Task 1) and `f.flags == 2u` shaders (Task 2).
- Produces:
  - `Glimmer::run_tree_verify(&mut self, gpu: &Gpu, tree: &DraftTree, verify: VerifyMode) -> Result<()>`
  - `Glimmer::compact_tree_kv(&mut self, gpu: &Gpu, start: usize, path: &[usize], emitted: usize) -> Result<()>`
  - `Glimmer::propose_tree(&mut self, gpu: &Gpu, anchor: u32, draft_n: usize, tree_size: usize, cfg: &TreeConfig) -> Result<DraftTree>`
  - Default-ON calibrated tree speculation in `Glimmer::speculate` (greedy + sampled, adaptive `8`/`16` + `LUNATIC_GLIMMER_TREE=32`, with `LUNATIC_GLIMMER_TREE=0` reverting cleanly to Viterbi linear chain).

- [ ] **Step 1: Write failing compaction test in `crates/model/src/glimmer/tests.rs`**

Add `compact_tree_kv_ascending_ring_wrap` testing ascending `Item::Copy` compaction helper (`compact_ring_kv_items`) on a GPU buffer with `ring = 12`, `row_bytes = 256`, `start = 9`, `path = [0, 2, 5, 7]` (straddling wrap across indices `9, 10, 11, 0, 1, 2, 3, 4`): verifies slots `(9 + r) % 12` for `r = 0..4` equal the original values at `(9 + path[r]) % 12` with zero clobbering, and that identity paths `[0, 1, 2, 3]` emit zero copy items.

- [ ] **Step 2: Run test to verify failure**

Run: `cargo test --locked --features metal -p model --lib glimmer::tests::compact_tree_kv`
Expected: FAIL to compile (`compact_ring_kv_items` undefined).

- [ ] **Step 3: Implement `run_tree_verify`, `compact_ring_kv_items` / `compact_tree_kv`, `propose_tree`, and wire `Glimmer::speculate` in `crates/model/src/glimmer.rs` and `crates/model/src/glimmer/dflash.rs`**

- `glimmer.rs`:
  - Add `tree_safe: bool` to `VerifyMode::push_target_items` so `verify_cmds` (`n = 8, 16`, plus optional `verify_cmds_32: Option<[RecordedCmd; 2]>` when `TreeConfig::from_env().fixed_size == Some(32)`) records `OP == 17` (`segmented = true` for attention selection only) instead of `OP == 18`, while non-verify prefill keeps `OP == 18`.
  - Add `run_tree_verify(&mut self, gpu, tree, verify)`: writes `frame` (`FRAME_WORDS` zeroed, `frame[0] = start`, `frame[1] = n`, `frame[2] = 2`, `frame[8 + i] = start + tree.depths[i]`, `frame[264 + i] = tree.anc_masks[i]`), runs `embed_tokens(&tree.tokens)`, executes recorded (`8`, `16`, or `32`) or dynamic verify + streaming `d.inject_streaming`, updates `self.oldest = self.oldest.max((start + n).saturating_sub(self.swa_ring as usize))`, and **always** clears `frame[2] = 0` (`gpu.write_buf(&self.buffers[0], &[start, 0, 0, 0])`) before returning (including on error!). Does NOT push `tree.tokens` into `self.history`.
  - Add pure `compact_ring_kv_items<'a>(buf: &'a Buf, ring: usize, row_bytes: usize, start: usize, path: &[usize], emitted: usize, out: &mut Vec<Item<'a>>)` and `compact_tree_kv(&mut self, gpu, start, path, emitted)`: short-circuits if `(1..emitted).all(|r| path[r] == r)`, otherwise emits ascending `r = 1..emitted` `Item::Copy` across all `target_kv_specs` (`ring = if is_local { self.swa_ring } else { self.ctx }`) and `draft.kv_specs()` (`ring = self.swa_ring`) in one `gpu.run_items(&copies, 1)`.
- `dflash.rs`:
  - Add `Glimmer::propose_tree(&mut self, gpu, anchor, draft_n, tree_size, cfg) -> Result<DraftTree>` reusing the draft forward pass (`draft_n = 8` when `tree_size <= 8`, else `16`) and calling `d.tree_select`.
  - In `Glimmer::speculate`: load `tree_cfg = TreeConfig::from_env()`. When `tree_cfg.enabled` and `!copying`:
    - Choose `req_tree = match tree_cfg.fixed_size { Some(sz) => sz.min(max_ver_rows).min(32).min(left + 1), None => left.min(width + 1).min(max_ver_rows).min(32) }` (clamped so `start + req_tree <= self.ctx`).
    - Propose `tree = self.propose_tree(gpu, anchor, if req_tree <= 8 { 8 } else { 16 }, req_tree, &tree_cfg)?`.
    - Preserve M4/M5 cost-line `16 -> 8` truncation when `sampled_cfg.is_none() && dyn_verify && tree_cfg.fixed_size.is_none() && tree.tokens.len() == 16`: compute `exp7 = sum(node_probs[1..8])`, `exp15 = sum(node_probs[1..16])`, and `tree.truncate(8)` when `(1.0 + exp7 * alpha) / 2.38 >= (1.0 + exp15 * alpha) / 4.06`.
    - Run `self.run_tree_verify(gpu, &tree, mode)?`.
    - Verify via `verify_tree_sampled` (`T > 0`) or `verify_tree_greedy` (`T = 0`), producing `(path, emitted, accepted, last, stop)`.
    - Call `self.compact_tree_kv(gpu, start, &path, emitted)?`.
    - Push accepted path tokens (`path[..emitted].iter().map(|&p| tree.tokens[p])`) to `self.history` and `burst`; observe `[last]` in draft shortlist.
  - Update startup log in `Glimmer::open_opts` to print `calibrated tree` when `TreeConfig::from_env().enabled`, else `Viterbi DP`.
- `tests.rs`:
  - Extend ignored `dflash_propose_and_verify_parity` to verify default tree mode AND check `TreeConfig` fallback cleanly.

- [ ] **Step 4: Run full Glimmer Metal test suite & workspace check**

Run:
```bash
cargo test --locked --features metal -p model --lib glimmer
cargo check --workspace --tests --locked --features metal
```
Expected: All `glimmer` unit + Metal GPU tests PASS and full workspace builds cleanly with zero warnings/errors.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/glimmer.rs crates/model/src/glimmer/dflash.rs crates/model/src/glimmer/tests.rs
git commit -m "feat(metal,glimmer): enable calibrated DFlash-2 tree speculation for greedy and sampled decode"
```
