# Qwen4 GGUF CUDA DFlash-2 Tree Verification — PR 1 (dense range, greedy) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `serve <qwen4 gguf> --draft <dflash gguf>` on CUDA `TP=1` verifies a calibrated best-first DFlash-2 tree of up to 16 nodes per greedy round (exact, dense attention range), accepting more target-verified tokens per weight pass than today's linear chain.

**Architecture:** The DFlash-2 selector drafter emits up to 16 nodes with parents; the shared Qwen3.5 tree builder DFS-orders them. The Qwen4 engine's layer launch gains a tree mode (tree frame words, read-only tree-aware GDN kernels, a new read-only tree-aware PLE conv-add kernel, the attention kernels' existing dense tree path) and an all-node greedy verify; commit compacts KV, replays GDN/conv/PLE along the accepted path in place (never advancing `live_slot`), repairs the indexer raw/pool state, and commits DFlash taps. Linear trees (`save_mask == 0`) go through the existing chain path unchanged.

**Tech Stack:** Rust (`crates/cuda`), CUDA kernels (`crates/cuda/cu/qwen4_ops.cu`, `dflash_ops.cu`), `cargo test --release --locked --no-default-features --features cuda`, GB10 (`sparky2`) for GPU tests.

**Spec:** `docs/superpowers/specs/2026-12-29-qwen4-gguf-cuda-dflash-tree-design.md` (PR 1 sections; "build requirements" are binding).

## Global Constraints

- Chain (`LUNATIC_Q4_TREE=0`), plain decode, batched `--slots`, sampled (`T > 0`) and BurstEdit rounds keep today's behaviour and numerics; every existing test keeps passing; `UD-IQ4_XS` `24/24` llama.cpp parity, 12K NIAH and 600-token PPL unchanged.
- Trees only when: `draft_sync.is_none() && tp_ep.is_none() && pp_stages == 1`, `mrope_delta == 0`, `d_state == 128`, `n_v_heads <= 128`, `gqa_rep <= 16`, no BurstEdit round, drafter returned ≥ 2 tokens, `pos0 + m <= top_blk * 4` (`m` = tree rows), request greedy. Otherwise the chain (one log line per request when the context budget excludes trees).
- `tree: Option<&TreeFrame>` is a **parameter** of `launch_trunk_body_dflash`/`launch_block_timed` (like `capture_taps`), never a field that can leak across calls.
- GDN tree sequence: `q4_gdn_conv_silu_tree` → `q4_gdn_qk_norm_gb` → `q4_gdn_state_step_tree` (`row_slot = d_tree_gdn_scratch`, `flags = 0`, `gb` from `qk_norm_gb`) → `q4_gdn_norm_gate_q8` with **positive `eps`** (Qwen4 sigmoid gate). Split-layout flags stay 0.
- Attention: `q4_qsa_decode_gqa*_v3` forced in tree mode (never the `LUNATIC_QSA_ATTN_V3=0` kernel); dense branch tree path.
- After every tree commit `live_slot` is **not** advanced; GDN/PLE replays run in place with `frame = [pos0, live_slot, n_state_slots, 0, …]`.
- Tree verify writes the full 56-word frame (`[pos0, live_slot, n_state_slots, 2 | 8, parent[16] @4, depth[16] @20, anc_mask[16] @36, save_mask @52]`).
- Drafter: edge count (15) is separate from chain-row count (`block_size - 1`); depth cap applied before the `h_proj`/`top_i` read; `bs`-sized buffers never overrun; `0` ptxas spills on `sm_121a` for changed kernels.
- No dense attention beyond the dense range; no approximate tails (PR 2 scope).
- Each task ends with a commit on `feat/qwen4-gguf-cuda-dflash-tree`.

## Review Focus

- A request that starts in the dense range and crosses `top_blk * 4` mid-generation: the driver must switch to the chain exactly when `pos0 + m > top_blk * 4`, and the state left by the last tree round must be what the chain expects — tested in Task 5 (`tree_to_chain_handoff_at_dense_boundary`).
- A tree round whose accepted path is the full DFS prefix: commit must still replay (never swap `live_slot`) — tested in Task 4 (`commit_full_prefix_path_replays_in_place`).
- A drafter round with `selector_top_k == 2` that exhausts the frontier at depth 7: the walk must not create a garbage node — tested in Task 1 (`selector_tree_exhaustion_yields_fewer_valid_nodes`).
- Tree verify when the tree frame words from a previous multimodal request linger in `d_frame[20..56]`: the tree entry writes all 56 words and the chain path zeroes bits it does not use — tested in Task 3 (`chain_step_after_tree_verify_is_unchanged`).
- `LUNATIC_Q4_TREE=0` mid-session semantics: tree off must reproduce the chain byte-for-byte including the DFlash stats — tested in Task 5 (`tree_disabled_matches_chain_tokens_and_stats`).

---

### Task 1: 16-node selector trees in the DFlash-2 drafter

**Files:**
- Modify: `crates/cuda/src/dflash.rs` (`DFlashCuda::propose_block_tree`, `read_proposal_host`, buffer sizing `d_out_toks`/`d_out_p1`, tree open/`tree_inv_temp`, env names), `crates/cuda/cu/dflash_ops.cu` (`df_selector_tree`: `max_depth` cap before the `h_proj`/`top_i` read, edge count 15)
- Modify: `crates/cuda/src/qwen35.rs` (`build_q35_tree_from_selector_parents`, `dfs_reorder_q35_tree`, `Q35DraftTree` → `pub(crate)`), new shared module `crates/cuda/src/draft_tree.rs` holding the builders (moved from `qwen35.rs`; `qwen35.rs` imports them)
- Test: `crates/cuda/tests/dflash_cuda_parity.rs` (extend)

**Interfaces:**
- Produces in `draft_tree.rs`: `pub(crate) struct DraftTree { pub tokens: Vec<u32>, pub parent: [i32; 16], pub depth: [u32; 16], pub anc_mask: [u32; 16], pub save_mask: u32 }`; `pub(crate) fn tree_from_selector_parents(anchor_tok: u32, draft_toks: &[u32], raw_parents: &[u32; 16], max_nodes: usize) -> DraftTree`; `pub(crate) fn best_first_tree(anchor_tok: u32, prop: &DFlashProposal, max_nodes: usize, max_depth: usize, max_branches: usize) -> DraftTree`; `pub(crate) fn tree_max_nodes() -> usize` (env `LUNATIC_Q4_TREE_MAXNODES`, default 16), `pub(crate) fn tree_enabled() -> bool` (`LUNATIC_Q4_TREE`, default on), `tree_inv_temp()`/calibration (`LUNATIC_DFLASH_TREE_{TEMP,BETA0,BETA_DEEP,GAMMA}` with `LUNATIC_GLIMMER_TREE_*` as aliases, `LUNATIC_Q4_TREE_*` aliases too).
- `DFlashCuda::propose_block_tree(..)` returns `(DFlashProposal, Some(parents))` with up to 16 nodes for selector drafters; `DFlashCuda::open_from_path_with_tree(path, ..., tree_inv_temp: Option<f32>)`; `attach_dflash` uses it.

- [ ] **Step 1: Write the failing tests** (extend the DFlash CUDA parity test's toy drafter; if its builder lacks a selector, add `common::build_toy_dflash2_selector(block_size: 8, top_k: 2|3)`):
```rust
#[test]
fn selector_tree_emits_up_to_16_nodes_within_depth_cap() -> Result<()> {
    // propose_block_tree(.., block_len = 8) on the toy drafter: parents.len() tokens <= 16, every
    // parent[i] < i, depth (via parents) <= block_size - 1 = 7, tokens distinct along any path.
}
#[test]
fn selector_tree_exhaustion_yields_fewer_valid_nodes() -> Result<()> {
    // toy drafter with selector_top_k == 2: the walk must return only nodes whose parent chain is
    // complete (no node with parent == -1 except the root, no garbage token ids), count in 2..=16.
}
```
- [ ] **Step 2: Run** → fail (≤ 8 nodes / out of range).
- [ ] **Step 3: Implement** per the binding drafter requirements; keep `df_selector_walk` (non-tree) untouched.
- [ ] **Step 4: Run** → pass; `cargo test ... --test dflash_cuda_parity` all green (GPU); `nvcc -arch=sm_121a -Xptxas=-v` for `dflash_ops.cu` shows 0 spills for `df_selector_tree`.
- [ ] **Step 5: Commit** `feat(cuda,dflash): 16-node selector trees for DFlash-2 drafters`

### Task 2: Read-only tree-aware PLE conv-add kernel

**Files:**
- Modify: `crates/cuda/cu/qwen4_ops.cu` (new `LF_KERNEL(q4_qsc_ple_conv_add_tree, Q4QscPleArgs)`)
- Test: `crates/cuda/tests/qwen4_tree_parity.rs` (new; toy Qwen4 GGUF via `common::build_toy_qwen4`)

**Interfaces:** kernel `q4_qsc_ple_conv_add_tree` (same args struct; reads `parent[]` from `frame[4..20]`; node at depth `d`, tap offset `off ∈ {0,3,6,9}`: ancestor `off` hops up when `off <= d` reading that node's `normed` row, else `conv_state[frame[1]]` slot `9 - (off - d)`; writes `res_hc[node] += gated[node] + silu(acc)`; never writes `conv_state`).

- [ ] **Step 1: Write the failing test:**
```rust
#[test]
fn ple_tree_conv_add_matches_sequential_for_chain_and_paths() -> Result<()> {
    // Open the toy engine; prefill a prompt; for a chain tree of 8 hand-picked tokens, run gate_norm for the
    // 8 nodes then q4_qsc_ple_conv_add_tree; compare res_hc rows 0..8 with 8 sequential step_m1 rows
    // (bitwise per row). Then a 3-way tree whose leftmost path is the same 8 tokens: rows along that path
    // must equal the sequential rows bitwise (ancestor taps identical); a sibling at depth 2 differs.
}
```
- [ ] **Step 2: Run** → fails (kernel missing).
- [ ] **Step 3: Implement** mirroring `q4_gdn_conv_silu_tree`'s parent walk; 0 spills.
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** `feat(cuda,qwen4): read-only tree-aware PLE conv-add kernel`

### Task 3: Tree frame and all-node verify in the Qwen4 engine

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`struct TreeFrame { tokens: Vec<u32>, parent: [i32;16], depth: [u32;16], anc_mask: [u32;16], save_mask: u32 }`; `write_frame_tree`; `launch_trunk_body_dflash(.., tree: Option<&TreeFrame>)` → `launch_block_timed(.., tree)`; GDN tree sequence; PLE: per-node host n-gram rows, gate_norm at `m`, tree conv-add, `save_replay` saves `d_replay_ple_norm` + `d_replay_idx_k` rows; attention dense tree path; `verify_dflash_tree(tree, pos0) -> Vec<u32>`), `Q4DFlashState` gains `d_tree_gdn_scratch: DeviceBuffer` (16 × n_v_heads × 128 × 128 × state bytes), `d_tree_path: DeviceBuffer` (256 B), `d_replay_idx_k: DeviceBuffer` (n_qsa_trunk × 16 × idx_head_dim × 4 B)
- Test: `crates/cuda/tests/qwen4_tree_parity.rs`

**Interfaces:** `fn verify_dflash_tree(&mut self, tree: &TreeFrame, pos0: usize) -> Result<Vec<u32>>` (per-node greedy argmax); `TreeFrame::from_draft_tree(&DraftTree) -> TreeFrame`.

- [ ] **Step 1: Write the failing tests:**
```rust
#[test]
fn chain_tree_verify_matches_sequential_tokens() -> Result<()> {
    // pos0 = 8 (dense): 16-node chain tree from the toy engine's own greedy stream; per-node argmax
    // equals sequential step_m1 tokens (16/16); report max |logit diff|.
}
#[test]
fn branched_tree_nodes_match_sequential_along_each_path() -> Result<()> {
    // 3-way tree; for each root-to-leaf path, run a fresh engine sequentially along that path and
    // assert the tree's per-node argmax on that path equals the sequential tokens.
}
#[test]
fn chain_step_after_tree_verify_is_unchanged() -> Result<()> {
    // After a tree verify (no commit), the engine's step_m1 at pos0 on the anchor must still equal a
    // fresh engine's step (tree verify touched no live state; frame words are re-staged).
}
```
- [ ] **Step 2: Run** → fail (methods missing).
- [ ] **Step 3: Implement**; stage the full 56-word frame; force `_v3` attention; `ensure!(pos0 + m <= top_blk * 4)`.
- [ ] **Step 4: Run** → pass; `qsc_parity`, `tp2_qwen4_parity`, `qwen4_slots_parity` unchanged.
- [ ] **Step 5: Commit** `feat(cuda,qwen4): tree frame and all-node greedy verify`

### Task 4: Tree commit — KV compaction, in-place GDN/PLE replay, indexer repair, taps

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`fn accept_tree_path(tree, preds) -> (Vec<usize> path, Vec<u32> accepted_toks)`; `fn commit_dflash_tree_path(&mut self, pos0, path, accepted_toks)`)
- Test: `crates/cuda/tests/qwen4_tree_parity.rs`

**Interfaces:** `fn accept_tree_path(tree: &TreeFrame, preds: &[u32]) -> (Vec<usize>, Vec<u32>)` (pure; any child matching `preds[cur]`, highest drafter prob first; bonus token = `preds[last]`); `commit_dflash_tree_path`.

- [ ] **Step 1: Write the failing tests:**
```rust
#[test]
fn accept_tree_path_walks_matching_children() {
    // pure test: hand-built tree + preds -> path/accepted tokens; mismatch stops; bonus token.
}
#[test]
fn branched_tree_commit_matches_fresh_sequential_engine() -> Result<()> {
    // 3-way tree accepted partially (path not DFS-prefix): after commit, compare with a fresh engine that
    // decoded the accepted tokens sequentially from the same prompt: KV bytes (n_qsa layers), GDN state,
    // conv, d_ple_conv, idx_raw rows and completed idx_pool blocks equal; next 4 step_m1 tokens equal.
}
#[test]
fn commit_full_prefix_path_replays_in_place() -> Result<()> {
    // accepted path == DFS prefix: live_slot unchanged; state equals fresh sequential engine.
}
```
- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement** per spec §PR1-4 (a)–(e); GDN gather into `scratch.d_qkvz/d_ba` then `prep_m4` + `state_step_256` (`flags = 1`, positive `eps`, `frame[3] = 0`); PLE gather + `conv_add(k, res_hc = 0, gated = 0)`; indexer gather + `q4_qsa_idx_prep(m = k, kv_only, layer)`; `ensure_shortlist_tokens_async`, `commit_taps_async(pos0 + r, node, 1)`, `record_kv_written`, `tok_hist`, `suffix.push_tokens`.
- [ ] **Step 4: Run** → pass.
- [ ] **Step 5: Commit** `feat(cuda,qwen4): tree commit with in-place replay and indexer repair`

### Task 5: Driver — tree rounds in `generate_stream_dflash_ex`

**Files:**
- Modify: `crates/cuda/src/qwen4.rs` (`generate_stream_dflash_ex` greedy branch; `dflash_summary()`; `LUNATIC_Q4_TREE`), `crates/cli/src/bin/perf_qwen4.rs` (print `tree=` marker and accepted/round)
- Test: `crates/cuda/tests/qwen4_tree_parity.rs` (engine-level with a toy DFlash-2 drafter attached — add `common::build_toy_dflash2_qwen4drafter` if the Task 1 builder does not attach to the Qwen4 engine)

**Interfaces:** `fn tree_round_allowed(&self, pos0: usize, rows: usize, burst: bool) -> bool` (pure gates); the round: `propose_block_tree` → `DraftTree` → linear (`save_mask == 0`) ? chain path : `verify_dflash_tree` → `accept_tree_path` → `commit_dflash_tree_path`.

- [ ] **Step 1: Write the failing tests:**
```rust
#[test]
fn tree_round_allowed_gates() { /* pure: TP/PP/mrope/d_state/gqa/burst/context budget */ }
#[test]
fn tree_disabled_matches_chain_tokens_and_stats() -> Result<()> { /* LUNATIC_Q4_TREE=0 vs tree on: same tokens; stats.rounds/accepted comparable */ }
#[test]
fn tree_to_chain_handoff_at_dense_boundary() -> Result<()> {
    // toy with top_blk*4 = 16: generate 40 tokens from a 6-token prompt; the first rounds are tree rounds,
    // later rounds chain; the output equals plain greedy generate_stream token-for-token.
}
```
- [ ] **Step 2: Run** → fail.
- [ ] **Step 3: Implement**.
- [ ] **Step 4: Run** → pass; `qsc_parity`, `tp2_qwen4_parity`, `qwen4_slots_parity`, `qwen4_kernels` (no new failures).
- [ ] **Step 5: Commit** `feat(cuda,qwen4): calibrated DFlash-2 tree rounds in the greedy driver`

### Task 6: On-hardware verification and docs

**Files:** `recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md` (§4d), `docs/BENCHMARKS.md`, `AGENTS.md`

- [ ] **Step 1:** On `sparky2` with `UD-IQ4_XS` + `dflash-Q4_K_M`: `perf_qwen4 --gen 256 --parity` tree on/off identical tokens (prompt ≤ 2K); acceptance/round and decode tok/s tree vs chain on the recipe's JSON/code/math `--text` prompts (3 interleaved rounds); 12K NIAH and 600-token PPL unchanged; `cargo test ... --test qwen4_tree_parity --test qsc_parity --test tp2_qwen4_parity --test qwen4_slots_parity -- --test-threads=1`; `nvcc -arch=sm_121a -Xptxas=-v` 0 spills for the changed kernels.
- [ ] **Step 2:** Docs: default on below the context budget, `LUNATIC_Q4_TREE=0`, dense-range limit (chain beyond 2048 context until PR 2), greedy-only until PR 2.
- [ ] **Step 3: Commit** `docs(qwen4): exact DFlash-2 tree verification on GB10 (dense range)`, push, PR.
