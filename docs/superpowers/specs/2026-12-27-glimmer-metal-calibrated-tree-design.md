# Glimmer Metal Calibrated DFlash-2 Tree Speculation Design

## Intent & Why
On Apple Silicon Metal, `Glimmer` (`crates/model/src/glimmer.rs`, `glimmer/dflash.rs`) currently drafts only a linear chain via 16×16 Viterbi DP (`viterbi_select`) for both greedy (`T = 0`) and sampled (`T > 0`) decoding. vLLM PR #78331 and the GB10 CUDA port (`a192db0`) showed that calibrated best-first tree drafting (`beta0`, `beta_deep`, `inv_temp` / `tau`, `gamma`) with logical-depth tree verification and lossless tree rejection sampling substantially improves acceptance length and throughput—especially at `T > 0` and on medium-confidence prose/code steps.

## Goals
1. **Calibrated best-first tree selector on CPU (`glimmer/dflash.rs`):** build an optimal best-first `DraftTree` (`Tree-8`, `Tree-16`, or `Tree-32`) from the draft model's `gates` + `pairs` lattice using calibrated edge scoring `unary[step][c] + beta * dot(pred * g, succ)` (`beta0` at `step == 0`, `beta_deep` at `step >= 1`), temperature-scaled row-wise softmax (`inv_temp = 1 / tau`), and depth factor `gamma`, matching PR #78331's exact tie-breaking (smaller parent index, then smaller token ID, then smaller candidate index).
2. **Logical-depth Metal tree attention & draft RoPE (`glimmer.metal`, `glimmer/dflash.metal`):** add `f.flags == 2u` tree mode reusing `FRAME_WORDS` (`f_ext[8 + i] = pos0 + depth[i]`, `f_ext[264 + i] = u32 anc_mask[i]`) across `OP == 17` (GQA-4), `OP == 3` (fallback & `SampledDecode`), and `OP == 9` (draft NeoX RoPE) for both FP16 and `--kv-q8` KV caches, while scoping `OP == 0` segmented indexing to `f.flags == 1u`.
3. **Lossless greedy (`T = 0`) and sampled (`T > 0`) tree verification + KV compaction (`glimmer.rs`, `glimmer/dflash.rs`):** walk the verified tree from root (`0`), sampling on CPU *only* along the accepted path for `T > 0` (exact RNG-for-RNG parity with plain non-spec decode), then compact all 52 target KV buffers and 5 draft KV buffers in ascending depth order when the accepted path is non-identity (`path[r] != r`), keeping `history`, `oldest`, `ShadowBurstDrafter`, and multi-conversation KV history banks consistent.
4. **Adaptive M4/M5 pacing & shared tuning knobs:** enable calibrated trees by default whenever DFlash-2 is active, preserve M4/M5 cost-line `N = 16 -> N = 8` truncation using best-first prefix optimality (`sum(node_probs[1..8])` vs `sum(node_probs[1..16])`), and share GB10's env vars:
   - `LUNATIC_GLIMMER_TREE`: `auto` (default ON: adaptive `8`/`16` when `--n-draft` is auto, or `n + 1` when fixed), `0`/`off`/`false` (linear Viterbi fallback), or `8`/`16`/`32` (clamped to `max_ver_rows.min(32)`).
   - `LUNATIC_GLIMMER_TREE_TEMP`: `inv_temp` (default `0.65`, clamped `0.1..=10.0`, matching GB10 CUDA).
   - `LUNATIC_GLIMMER_TREE_TAU`: optional `tau = 1 / inv_temp` (clamped `0.1..=10.0`), read when `LUNATIC_GLIMMER_TREE_TEMP` is unset.
   - `LUNATIC_GLIMMER_TREE_BETA0`, `LUNATIC_GLIMMER_TREE_BETA_DEEP` (default `1.0`, clamped `0.0..=10.0`), `LUNATIC_GLIMMER_TREE_GAMMA` (default `1.0`, clamped `0.1..=1.0`).

## Non-Goals & Constraints
- Single-slot Metal engine only (Metal Glimmer is single-slot); no multi-slot batching.
- `Tree-64` (`u64` ancestor masks) is out of scope for Metal (32-bit `anc_masks` covers up to `Tree-32`, matching `FRAME_WORDS` layout without growing `Frame`).
- Zero regressions on `f.flags == 0` linear decode/prefill/Viterbi/BurstEdit and `f.flags == 1` segmented `/v1/decisions` (`eval_logits_batch`).
- Keep `cargo test --locked --features metal -p model --lib glimmer` green on Apple Silicon hardware.

## Approaches Considered
1. **GPU Metal tree-selection shader + GPU sampling:** adds new draft-side Metal pipelines and GPU RNG seed plumbing even though `propose_viterbi` already reads `gates`/`pairs` to host memory and `embed_tokens` runs on CPU. Rejected as unnecessary complexity on UMA.
2. **CPU calibrated best-first tree builder + `f.flags == 2` logical-depth Metal verification + ascending `Item::Copy` KV compaction (Selected):** reuses the existing UMA readback and `FRAME_WORDS` buffer, gives exact RNG-for-RNG `T > 0` parity by sampling only along the accepted path on CPU, works for both FP16 and `--kv-q8` and both resident Metal 4 and streaming Metal 3, and skips compaction whenever the accepted path is identity.
3. **Re-running `d.encode` after verification on only accepted taps:** avoids changing `OP == 9` in `dflash.metal` but adds a second non-recorded GPU submission per round. Rejected because logical-depth RoPE in `OP == 9` is 2 lines and keeps `verify_cmds` a single recorded submission.

## Builder Details
- `crates/model/src/glimmer/dflash.rs`: add `TreeConfig`, `DraftTree`, `build_calibrated_tree`, `Draft::tree_select`, `Glimmer::propose_tree`, `verify_tree_greedy`, `verify_tree_sampled`, and wire tree mode into `Glimmer::speculate` (with `DraftPacer`, cost-line `16 -> 8` truncation, and `LUNATIC_GLIMMER_TREE=0` Viterbi fallback).
- `crates/model/src/glimmer.metal`: scope `OP == 0` segmented head lookup to `f.flags == 1u`; add `f.flags == 2u` logical-depth prefix + ancestor-bitmask attention loop to `OP == 17` and `OP == 3` (both `KV_Q8 == 0` and `KV_Q8 == 1`).
- `crates/model/src/glimmer/dflash.metal`: in `OP == 9`, read `pos = (f.flags == 2u) ? f_ext[8u + g.y] : (f.pos + g.y)` for NeoX RoPE while writing to physical `phys = f.pos + g.y`.
- `crates/model/src/glimmer.rs`: record `verify_cmds` with `OP == 17` (`allow_tree = true`, plus optional `n = 32` when `LUNATIC_GLIMMER_TREE=32`), add `run_tree_verify` (populating `frame[0..FRAME_WORDS]` with `flags = 2`, clearing `flags = 0` afterward), and add `compact_tree_kv` (ascending `Item::Copy` across `target_kv_specs` and `draft.kv_specs()` when any `path[r] != r`).
- `crates/model/src/glimmer/tests.rs`: unit tests for `build_calibrated_tree` (exact calibration, `beta=0`, tie-breaking, truncation prefix optimality, unused `-2` slot), `verify_tree_greedy` & `verify_tree_sampled` (exact RNG-for-RNG parity with plain `sample::sample`), GPU Metal tests for `OP == 17` / `OP == 3` tree attention (FP16 & Q8 KV, SWA ring wrap, tight window = 3) and `OP == 9` logical-depth draft RoPE + compaction, and extend ignored real-checkpoint `dflash_propose_and_verify_parity` for tree mode.
