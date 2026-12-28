# Glimmer CUDA (GB10) Sampled Tree Verification & Calibrated Edge Scoring Design

## Intent & Why
On NVIDIA GB10 (`sm_121a`), `GlimmerCuda` already runs zero-sync CUDA-graphed 16/32/48/64-node DFlash-2 trees for greedy (`T = 0`) single-slot and multi-slot decoding, but falls back to linear-chain Viterbi whenever `T > 0` (including the OpenAI/Anthropic default `T = 1.0` and `T = 0.6`). Additionally, `gl_df2_transitions` + `gl_df2_selector_tree*` combine unary logits and Markov transition edges with implicit `beta0 = beta_deep = 1.0` and `gamma = 1.0`, whereas vLLM PR #78331 showed calibrated edge scaling (`beta0`, `beta_deep`, `gamma`) and depth-seeded lossless tree rejection sampling deliver +15.6% acceptance length / 1.16–1.25× tok/s at `T > 0` on Muse-Glimmer-1.5-30B.

## Goals
1. **Zero-sync depth-seeded `T > 0` tree verification (single-slot, `TP = 1`)**: lift the `greedy` gate on `use_tree` in `GlimmerCuda::generate_stream`, verify preloaded trees with `AllLogitsScaled` (CUDA-graphed for `M = 16`, `32`, `64`), derive per-node logical-depth RNG seeds on GPU from `d_frame` ancestor bitmasks via a 1-CTA helper kernel (`gl_fill_tree_sample_seeds`), sample on GPU via `ink2_sample_rows_f32`, walk `tree_parents`, and reuse `compact_tree_path` + `df2.commit_taps`. Exact seeded parity with non-spec `step_sampled_gpu` on Blackwell.
2. **Multi-slot `T > 0` batched tree verification (`--slots 2..64`, `TP = 1`)**: lift `!all_greedy` in `select_batched_tree_v` (capping `verify_w <= 16` when `!all_greedy`), map each node's `d_row_tree_masks` depth to its slot's depth-indexed RNG seed on GPU via `gl_fill_tree_sample_seeds`, run `ink2_sample_rows_f32` (which handles both greedy `temp <= 0` and sampled `temp > 0` rows in one pass), and reuse the existing tree walk + `gl_commit_path_paged_batched` compaction.
3. **Calibrated edge scaling (`beta0`, `beta_deep`, `gamma`)**: support `beta0` / `beta_deep` transition scaling in `gl_df2_transitions` and log-space depth discount `log(gamma)` in `gl_df2_selector_tree*`, configured via `LUNATIC_GLIMMER_TREE_BETA0`, `LUNATIC_GLIMMER_TREE_BETA_DEEP`, and `LUNATIC_GLIMMER_TREE_GAMMA` (all defaulting to `1.0` until validated on a real checkpoint).

## Non-Goals & Constraints
- No `--kv-q8` tree compaction (FP16 KV already fits 1M context on GB10).
- No `TP = 2` sampled tree path (`TP = 2` keeps linear chain).
- Zero `ptxas` stack spills on `-arch=sm_121a` across all `crates/cuda/cu/*.cu`.
- Zero `GlimmerDf2Args` struct ABI size change (`static_assert(sizeof == 112)` preserved).
- All GB10 GPU tests run with `-- --test-threads=1`.

## Approaches Considered
1. **Host-side sync after proposal to compute depth seeds**: adds a second GPU→CPU sync per round before target verify/sample. Rejected because it breaks zero-sync pipelining.
2. **GPU depth-seed gather kernel (`gl_fill_tree_sample_seeds`) + existing `ink2_sample_rows_f32` (Selected)**: uploads `[B, 16]` depth seeds async (128 B single-slot, ≤8 KiB multi-slot), resolves `depth = popc(mask) - 1` on GPU into `d_sample_seeds`, and runs `ink2_sample_rows_f32` with zero extra syncs and zero changes to `ink2_sample_rows_f32`.
3. **Fused Gumbel-max inside NVFP4 LM head**: avoids `d_logits` DRAM traffic for `T > 0` but requires rewriting the 2-stage NVFP4 head for `top_p`/`min_p`/`top_k` filtering. Deferred as a follow-up if `d_logits` bandwidth proves measurable on a real checkpoint.

## Builder Details
- `crates/cuda/cu/glimmer_ops.cu`:
  - `gl_df2_transitions`: when `block_w == 0` and `frame[7] == 0x54524545u`, read `beta0 = __uint_as_float(frame[4])`, `beta_deep = __uint_as_float(frame[5])`; when `block_w > 0` and `a.i4 != 0`, read `beta0 = a.f0`, `beta_deep = a.f1`; otherwise `1.0f`. Multiply `dot` by `(step == 0 ? beta0 : beta_deep)`.
  - `gl_df2_selector_tree` / `gl_df2_selector_tree_batched`: read `log_gamma` from `frame[6]` (when `frame[7] == 0x54524545u`, single-slot) or `a.f1` (batched, `0.0f` default) and add `log_gamma` to `s_cutoff`.
  - `gl_fill_tree_sample_seeds`: reads `d_frame` (`frame[2] == 1` u32 masks or `frame[2] == 2` u64 masks) when `a.i1 == 0` (single-slot, `m = a.i0`), or `d_row_tree_masks` u32 masks when `a.i1 > 0` (multi-slot, `B = a.i0`, `verify_w = a.i1`), computes `depth = min(15, popc(mask) - 1)`, and writes `out_seeds[row] = depth_seeds[slot * 16 + depth]`.
- `crates/cuda/src/glimmer_dflash2.rs`: parse `LUNATIC_GLIMMER_TREE_BETA0` (`[0.0, 10.0]`), `LUNATIC_GLIMMER_TREE_BETA_DEEP` (`[0.0, 10.0]`), `LUNATIC_GLIMMER_TREE_GAMMA` (`[0.1, 1.0]`); populate `d_frame[4..8]` in `enqueue_propose_tree_block_with_temp` / `propose_tree_block` and `trans_args`/`stree` in `enqueue_propose_tree_batch`.
- `crates/cuda/src/glimmer.rs`: add `d_tree_depth_seeds` to `GlimmerScratch`, `graph_verify32_logits` / `graph_verify64_logits` to `GlimmerCuda`, `enqueue_verify_tree_logits_scaled_tp1` and `enqueue_sample_tree_logits_rows_gpu`, lift `greedy` gate for `TP = 1` single-slot and `!all_greedy` gate for `TP = 1` multi-slot (`verify_w <= 16` when `!all_greedy`).
