# Muse Glimmer 1.5 (`NVFP4`, Multi-Quant & Full `DFlash-2` / Tree / Sampled Suite) on NVIDIA DGX Spark (`GB10`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Push Meta Muse Glimmer 1.5 30B (`muse-glimmer`) and its 5-layer block-16 `DFlash-2` multi-token drafter to the physical `233.5 GB/s` LPDDR5x / 48-SM `sm_121a` ceiling on NVIDIA DGX Spark (`GB10`), supporting both official Hugging Face `NVFP4`/`BF16` safetensors checkpoints (`Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant` / `-assistant`) and all GGUF quantizations across zero-sync `16`/`32`-node tree verify, exact `16×16` Viterbi linear `DFlash-2`, on-GPU `T > 0` speculative sampling, `Q6KP`/`Q8P` screened 202k heads, `BurstEdit`, and `/v1/decisions` prefix reuse.

**Architecture:** Unify all GB10 memory admission in `GlimmerCuda` / `GlimmerDFlash2Cuda` on cgroup-aware `Context::memory_for_slots()`, retune 48-SM `W4A16`/`W4A4` & GQA Split-K waves, retain an unpacked `df2_w_output` alongside `Q6KP`/`Q8P` screened `w_output` (`M = 1..32` chunked `<= 16`), precompute the `[15, 16, 16]` Markov transition lattice on GPU (`gl_df2_transitions`) to drive both exact 15-step Viterbi DP (`gl_df2_selector_viterbi`) and zero-sync GPU-pipelined `16`/`32`-node best-first tree verification (`gl_df2_selector_tree`), switch `TP = 1` `T > 0` sampling to on-GPU `ink2_sample_rows_f32`, and add a byte-exact HF `MuseGlimmerForConditionalGeneration` + `DFlash2DraftModel` safetensors -> cached `.qsc` importer (`crates/cuda/src/glimmer_hf.rs`).

**Tech Stack:** Rust (`edition = 2021`), zero-`cuBLAS`/zero-`NCCL` CUDA Driver API (`dlopen("libcuda.so.1")`), `nvcc` `sm_121a` / `sm_120a` / `sm_86` cubins (`crates/cuda`), Hugging Face `hf` CLI.

**Spec:** `docs/superpowers/specs/2026-12-22-gb10-glimmer-nvfp4-design.md`

## Global Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` linkage (`dlopen("libcuda.so.1")` only).
- `0` `ptxas` stack spills (`0 bytes stack frame, 0 spill stores, 0 spill loads`) on `-arch=sm_121a` across `glimmer_ops.cu`, `qsc_gemv.cu`, `qsc_gemm_imma.cu`, and `dflash_ops.cu`.
- `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` must pass cleanly.
- All GPU unit and integration tests on integrated `GB10` (`sparky1`, 2 hardware compute queues) must run with `-- --test-threads=1`.
- `Q6KP` and `Q8P` greedy argmax screening must remain 100% mathematically sound and bit-exact with unscreened `gl_logit_softcap_argmax` across `M = 1..32`.
- Do not modify Metal (`.metal`) or Vulkan (`.comp`) shaders, and do not regress discrete `sm_120a` (`170–188` SMs) or `sm_86` behavior.
- Keep `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` in strict lockstep.

## Review Focus

1. **Linux page-cache `MemFree` starvation on integrated `Sm121a`:** After reading an 18–30 GiB checkpoint on `sparky1`, `cuMemGetInfo` (`ctx.mem_info()`) reports `< 7 GiB` `MemFree` even with `> 90 GiB` reclaimable page cache; `GlimmerCuda` and `GlimmerDFlash2Cuda` must subtract engine allocations from initial `ctx.memory_for_slots()` on integrated `Sm121a` so `FP16` Global KV, `8` prefix slots, `102,400`-row shortlist, and tree verification stay enabled (pinned in Task 1).
2. **`Q6KP`/`Q8P` `w_output` breaking `Df2QscShortlist` or missing `Q8_1_16` final norm activations (`M = 1..32`):** When `output.weight` is `Q6_K` or `Q8_0`, `GlimmerWeights` must retain an unpacked `df2_w_output` (`eff_free >= 1 GiB`) for shortlist row copies and `T > 0` full-logit projection, `launch_trunk_body_ex` must emit `Q8_1_16` (`d_xn_q8`, `d_xn_ds`) on the final `output_norm` even when trunk layers use `nvfp4_rep_sm120`, and `M = 17..32` screened argmax must split cleanly into two `<= 16`-row launches (pinned in Task 1).
3. **Ephemeral `/v1/decisions` & `/v1/systemone` `eval_logits_batch` evicting warm chat prefix slots or leaking suffix Global KV:** `prime_prefix_with_policy(..., ephemeral = true)` must reserve/reuse only the lowest-priority slot when `prefix_slots.len() >= 2`, `eval_logits_batch` must reject empty suffixes with `Err("empty suffix in eval_logits_batch")`, and reversing suffix order must yield `0.000000` max abs logit delta (pinned in Task 1).
4. **`32`-node tree bitmask/compaction bounds when accepted depth `< 16` sits at physical indices `>= 16`:** In `32`-node tree verify, `anc_mask` uses all 32 bits of `uint32_t` (`1u32 << node_idx` for `node_idx in 0..32`), `path` holds up to `16` accepted physical indices (`0..32`) because `DFlash-2` horizon is `1 + 15 = 16`, and `compact_tree_path` must gather from physical offsets `[pos + 0 .. pos + 32)` into `[pos + 0 .. pos + count)` without assuming `path[k] < 16` (pinned in Task 2).
5. **Target vs `DFlash-2` RoPE & RMSNorm divergence in `glimmer_hf.rs` + read-only HF directories (`0o555`):** Target `MuseGlimmerForConditionalGeneration` uses `1.0 + w` RMSNorm, synthesized `attn_q_norm = [qk_scale_factor; 128]` / `attn_k_norm = [1.0; 128]`, and NeoX->interleaved `(0, 64, 1, 65, ...)` row permutation on `q_proj`/`k_proj`, whereas `DFlash2DraftModel` uses unshifted `w` RMSNorm and **unpermuted** NeoX `q_proj`/`k_proj`; read-only directories must fall back to `$LUNATIC_QSC_CACHE_DIR` / `$XDG_CACHE_HOME` / `/tmp` and reject `weight_scale_2 <= 0` or non-finite scales (pinned in Task 3).

---

### File Map

- `crates/cuda/src/runtime.rs` — Make `should_prefer_device_embed` use `ctx.memory_for_slots()` on integrated `Sm121a` so `2.51 GiB` BF16 `embed_w` stays in device/UMA memory on 128 GB GB10.
- `crates/cuda/src/qsc_cuda.rs` — Wave-aware `gn128` Split-K selection in `qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` for `< 128`-SM Blackwell (`48`-SM `Sm121a`).
- `crates/cuda/cu/glimmer_ops.cu` — Add `gl_df2_transitions` (`[15, 16, 16]` Markov table), `gl_df2_selector_viterbi` (exact `16×16` Viterbi DP), 2-edge/thread `16`/`32`-node `gl_df2_selector_tree` writing target `tokens` + `frame` directly on GPU, `tree_m <= 32` (`gx = 2`) support in `gl_qk_norm_rope_kv` & `gl_attn_gqa16_tc_part`, and `apply_in_place == 2` scale+softcap-only mode in `gl_logit_softcap_argmax`.
- `crates/cuda/src/glimmer_dflash2.rs` — Inherit target `logit_scale` & `final_logit_softcapping` when omitted in `DFlash-2` GGUF, `Sm121a` `memory_for_slots()` + `102,400`-row default shortlist, 48-SM `df2_sk` wave alignment, Viterbi linear walk, and zero-sync `enqueue_propose_tree_block(16 | 32)`.
- `crates/cuda/src/glimmer.rs` — `Sm121a` `memory_for_slots()` tracking, 48-SM `select_decode_split_k`, `M = 1..32` `Q6KP`/`Q8P` screened argmax + unpacked `df2_w_output`, zero-sync `16`/`32`-node tree verify + compaction, on-GPU `T > 0` `ink2_sample_rows_f32` sampling & speculative verification, `ephemeral` prefix slots, and `eval_logits_batch`.
- `crates/cuda/src/glimmer_hf.rs` *(new)* & `crates/cuda/src/lib.rs` — Direct HF `MuseGlimmerForConditionalGeneration` (`NVFP4` / `BF16`) and `DFlash2DraftModel` (`NVFP4` / `BF16`) safetensors -> cached `.qsc` + `.gguf` importer, budget estimator, and HF/GGUF `DFlash-2` auto-discovery.
- `crates/serve/src/lib.rs`, `crates/cli/src/main.rs`, `crates/cli/src/budget.rs`, `crates/cli/src/bin/perf_glimmer.rs` — Route Glimmer HF directories + `eval_logits_batch` in `serve` / `info` / `perf_glimmer`, allow `--bf16` on Glimmer, and add `--sampled`, `--verify-spec-parity`, `--prefix-test`, and `--niah` to `perf_glimmer`.
- `crates/cli/src/catalog.rs` & `crates/cli/src/probe.rs` — Document direct HF `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`+ -NVFP4-assistant`) & GB10 `DFlash-2` tree/sampled capabilities on `muse-glimmer-1.5-30b`.
- `crates/cuda/tests/glimmer_cuda_parity.rs` — Add unit/GPU tests covering Tasks 1–3.
- `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md` *(new)*, `docs/BENCHMARKS.md`, `AGENTS.md`, `README.md` — Live `sparky1` benchmark matrix, roofline accounting, and quick-start guide.

---

### Task 1: GB10 UMA `memory_for_slots()`, 48-SM Split-K Waves, `M = 1..32` `Q6KP`/`Q8P` Screened Head + Unpacked `DFlash-2` Shortlist & Ephemeral `eval_logits_batch`

**Files:**
- Modify: `crates/cuda/src/runtime.rs`
- Modify: `crates/cuda/src/qsc_cuda.rs`
- Modify: `crates/cuda/src/glimmer.rs`
- Modify: `crates/cuda/src/glimmer_dflash2.rs`
- Modify: `crates/serve/src/lib.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces:
  - `GlimmerCuda::prime_prefix_with_policy(&mut self, prefix: &[u32], ephemeral: bool) -> Result<usize>`
  - `GlimmerCuda::eval_logits_batch(&mut self, prefix: &[u32], suffixes: &[&[u32]]) -> Result<Vec<Vec<f32>>>`
  - `GlimmerCuda::is_glob_kv_q8(&self) -> bool` and `GlimmerCuda::prefix_slot_count(&self) -> usize`

- [ ] **Step 1: Write failing GPU tests in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add two GPU tests to `crates/cuda/tests/glimmer_cuda_parity.rs`:
1. `glimmer_q6kp_and_q8p_screened_head_keep_dflash2_shortlist_and_verify32_parity`:
   - Build a synthetic 4-layer `muse-glimmer` (`H = 256`, `FF = 512`, `nh = 4`, `nkv = 2`, `hd = 128` -> `H = 512` or `H = 256, nh = 2, nkv = 2, hd = 128` matching `glimmer_cuda_parity.rs`'s existing toy geometry, `vocab = 2048`) + synthetic `dflash` GGUF (`selector_rank = 256`, `selector_top_k = 16`, `block_size = 16`), testing both `Canonical::Q6K` and `Canonical::Q8` `output.weight` with `LUNATIC_DFLASH2_VOCAB=512`.
   - Assert `eng.has_draft()` has an active shortlist (`shortlist_len() == 512`, **not** `None`!), `step_m1` matches `step_logits` argmax, and `verify_batch_greedy` on a `24`-token block (`17 <= M <= 32` two-chunk `Q6KP`/`Q8P` path!) matches `24` sequential `step_m1` tokens `24/24` bit-for-bit.
2. `glimmer_eval_logits_batch_invariance_and_ephemeral_slot_preservation`:
   - On the synthetic `GlimmerCuda`, prime a warm chat prefix `chat_pfx` (`ephemeral = false`), then call `eval_logits_batch(&decision_pfx, &[&[11, 12], &[13, 14, 15], &[16]])`.
   - Assert: (a) empty suffix `&[]` returns `Err` containing `"empty suffix in eval_logits_batch"`; (b) batched logits match sequential `eval_logits(decision_pfx ++ suf_i)` within `< 1e-4`; (c) reversing suffix order produces `0.000000` max abs delta; (d) `restore_prefix_or_reset(&chat_pfx)` still hits `chat_pfx.len()` (ephemeral decision evaluation did not evict the warm chat slot!).

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity glimmer_q6kp -- --test-threads=1`
Expected: FAIL (`shortlist_len` missing / `None` on `Q6KP` head and `eval_logits_batch` undefined).

- [ ] **Step 3: Implement UMA `memory_for_slots()`, 48-SM Split-K waves, `M = 1..32` `Q6KP`/`Q8P` + unpacked `df2_w_output`, and `eval_logits_batch`**

1. **`crates/cuda/src/runtime.rs` (`should_prefer_device_embed`):** On integrated `Sm::Sm121a`, query `ctx.memory_for_slots()` for `free` (instead of raw `cuMemGetInfo` `MemFree`) so `embed_w` (`2.51 GiB`) uses `DeviceBuffer` when `total >= 40 GiB && eff_free >= embed_bytes + 24 GiB`.
2. **`crates/cuda/src/qsc_cuda.rs` (`qsc_gemm_nvfp4_w4a16_rep_smallm_sm120` around line 1611):** Replace the `if kernels.sm_count >= 128` Split-K branch with a unified wave-filling calculation across all `has_nvfp4_hw()` SMs: compute `sk = kernels.sm_count.saturating_mul(2).div_ceil(gn128.max(1)).clamp(1, max_sk)`; when `kernels.sm_count >= 128` keep `.max(2.min(max_sk))`, and when `kernels.sm_count < 128` use `2` if `gn128 > kernels.sm_count && !gn128.is_multiple_of(kernels.sm_count) && max_sk >= 2` (so `w_qkvg` `gn128=68` and `w_o` `gn128=52` launch `136` / `104` CTAs across 48 SMs instead of leaving wave 2 nearly empty).
3. **`crates/cuda/src/glimmer.rs` & `crates/cuda/src/glimmer_dflash2.rs`:**
   - Track remaining UMA budget on integrated `Sm::Sm121a` starting from `let eff_budget0 = ctx.memory_for_slots();` (subtracting uploaded weights, KV buffers, scratch, and `dflash2` buffers as allocated; using `ctx.mem_info()` on discrete GPUs) for `auto_fp16_fits`, `n_prefix_slots` (`8` when `total_vram >= 48 GiB && eff_free >= 8 GiB`), `unpacked_df2_w_out`, and `Df2QscShortlist::try_build` (`default_sl = 102_400` on `Sm::Sm121a` with `total_vram >= 48 GiB`, `81_920` on `>= 30 GiB` discrete, `49_152` below).
   - In `select_decode_split_k`: when `sm_count < 128`, set `is_swa` Split-K to `if sm_count >= 48 { 8 } else { 4 }`, `m == 1` Global Split-K to `((sm_count as usize) / nkv).clamp(16, GLIMMER_MAX_SPLIT_K)` (`24` on 48-SM GB10 = 48 CTAs), and `wide_q256` Global Split-K to `((sm_count as usize) / nkv).clamp(16, GLIMMER_MAX_SPLIT_K)` (`24` on 48-SM GB10 = 48 CTAs instead of `8` = 16 CTAs!).
   - In `glimmer_dflash2.rs` (`df2_sk`): set `let df2_sk = if kernels.sm_count >= 128 { ((kernels.sm_count as usize) / nkv.max(1)).clamp(20, 24) } else { ((kernels.sm_count as usize * 2) / nkv.max(1)).clamp(6, 24) };` (`12 × 8 = 96` CTAs = exact 2 waves on 48-SM GB10).
   - In `GlimmerWeights::load` (`local.n == 1`): enable `w_output.enable_q6kp_screen(ctx)` else `w_output.enable_q8p_screen(ctx, kernels, stream)`; if `(w_output.is_q6kp() || w_output.is_q8p()) && (want_df2_unpacked || eff_free >= (1usize << 30))`, also load `df2_w_output = Some(QscLinear::upload_full(ctx, sc, "output.weight", out_sc, false)?)`. Expose `shortlist_len(&self) -> Option<usize>` on `GlimmerDFlash2Cuda` / `GlimmerCuda`.
   - In `GlimmerScratch`: allocate `d_q6kp_xabs` (`16 * (h / 16) * 4`) and `d_q6kp_meta` (`16 * 32`). In `launch_trunk_body_ex`, force `final_need_q8 = need_q8 || ((self.weights.w_output.is_q6kp() || self.weights.w_output.is_q8p()) && matches!(head, GlimmerHeadMode::ArgmaxM1 | GlimmerHeadMode::VerifyArgmaxAll))` on the last layer's `gl_postnorm_res_tap_prenorm_q8`; dispatch `launch_q6kp_screened_argmax` / `launch_q8p_screened_argmax` for `ArgmaxM1` (`m = 1`) and `VerifyArgmaxAll` (`m = 1..=16` in 1 call, `m = 17..=32` in 2 calls of `16` and `m - 16` advancing `d_xn_q8`, `d_xn_ds`, and `d_next_ids` offsets), and use `self.weights.df2_target_w_out()` whenever full unscreened logits (`LastLogits` / `AllLogits`) are requested on a `Q6KP`-repacked `w_output`.
   - Add `ephemeral: bool` to `GlimmerPrefixSlot` + `prime_prefix_with_policy(&mut self, prefix: &[u32], ephemeral: bool) -> Result<usize>` (evicting an existing `ephemeral` or empty slot before any non-ephemeral chat slot when `ephemeral == true` and `prefix_slots.len() >= 2`) and `eval_logits_batch(&mut self, prefix: &[u32], suffixes: &[&[u32]]) -> Result<Vec<Vec<f32>>>` (handling `suffixes.is_empty() -> Ok(vec![])`, rejecting empty suffix with `bail!("empty suffix in eval_logits_batch")`, priming `prefix` once when `!prefix.is_empty() && suffixes.len() >= 2`, restoring `allow_exact = true` before each suffix while truncating `gpu_kv_tokens`/`tok_hist` to `prefix.len()`, and evaluating `suffix`). Wire `CudaGraph::Glimmer` in `crates/serve/src/lib.rs` to call `prime_prefix_with_policy` and `eval_logits_batch`.

- [ ] **Step 4: Run tests and 3-arch compile check**

Run:
```bash
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity -- --test-threads=1
CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
```
Expected: PASS (`0` failures, clean 3-arch compile).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/runtime.rs crates/cuda/src/qsc_cuda.rs crates/cuda/src/glimmer.rs crates/cuda/src/glimmer_dflash2.rs crates/serve/src/lib.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "perf(cuda,glimmer): GB10 UMA memory_for_slots, 48-SM Split-K, Q6KP/Q8P M<=32 screen & eval_logits_batch"
```

---

### Task 2: `DFlash-2` Scale Calibration, `[15, 16, 16]` Markov Transition Table, Exact `16×16` Viterbi DP, Zero-Sync `16`/`32`-Node GPU Tree & On-GPU `T > 0` Seeded Speculative Sampling

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/glimmer_dflash2.rs`
- Modify: `crates/cuda/src/glimmer.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Consumes: `ink2_sample_rows_f32` (`crates/cuda/cu/inkling2_mtp.cu`), `crate::runner::inkling_sample_seed(seed: u64, out_idx: usize) -> u64` (expose `pub(crate)` if currently private in `runner.rs`).
- Produces:
  - `GlimmerDFlash2Config::from_gguf_with_target(dg: &Gguf, g_tgt: Option<&Gguf>, target_vocab: usize) -> Result<Self>`
  - `GlimmerDFlash2Cuda::enqueue_propose_tree_block(&mut self, kernels: &Kernels, stream: &Stream, target_embed: &MemBuffer, target_w_out: &QscLinear, anchor: u32, cur_pos: usize, tree_nodes: usize, dst_tokens_ptr: u64, dst_frame_ptr: u64) -> Result<usize>`
  - `GlimmerDFlash2Cuda::read_proposed_tree(&self, tree_nodes: usize, out_block: &mut Vec<u32>, out_parents: &mut [u32; 32]) -> Result<()>`
  - `GlimmerCuda::verify_block_check_n(&mut self, toks: &[u32]) -> Result<Vec<u32>>` (supports `1..=32` tokens for `--gpu-parity` `16/16` & `32/32`)

- [ ] **Step 1: Write failing GPU tests in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add three GPU tests to `crates/cuda/tests/glimmer_cuda_parity.rs`:
1. `glimmer_dflash2_inherits_target_logit_scale_and_viterbi_beats_greedy_trap`:
   - Build a synthetic `muse-glimmer` (`muse-glimmer.logit_scale = 0.19611613`, `muse-glimmer.final_logit_softcapping = 20.0`) + `dflash` GGUF that **omits** `dflash.logit_scale` / `dflash.final_logit_softcapping`; assert `GlimmerDFlash2Config::from_gguf_with_target` inherits `(0.19611613, 20.0)`.
   - Also test a 3-step `DFlash-2` synthetic Markov codebook where step 0 candidate `A` has slightly higher unary score `5.0` than `B` (`4.5`), but `A`'s best step-1 transition is `-10.0` while `B -> C` has transition `+8.0` (classic Viterbi trap!): assert default `propose_block` (`LUNATIC_GLIMMER_VITERBI != 0`) picks `[anchor, B, C, ...]` whereas `LUNATIC_GLIMMER_VITERBI=0` picks `[anchor, A, ...]`.
2. `glimmer_tree16_and_tree32_zero_sync_greedy_parity`:
   - Run 24-token greedy generation on the synthetic target + `DFlash-2` model with `--no-draft` (`M = 1`), `LUNATIC_GLIMMER_TREE=0` (Viterbi linear), `LUNATIC_GLIMMER_TREE=16` (16-node zero-sync tree), and `LUNATIC_GLIMMER_TREE=32` (32-node zero-sync tree, including a branch whose accepted leaf sits at physical node index `>= 16`!). Assert all four produce identical 24-token sequences and identical post-compaction follow-up `step_m1` token!
3. `glimmer_sampled_t06_on_gpu_dflash2_and_burst_exact_seeded_parity`:
   - With wide-margin synthetic weights (`T = 0.6, top_k = 20, top_p = 0.95, seed = 424242`), generate 32 tokens with `n_draft = 0` (`LUNATIC_SUFFIX=0`, on-GPU `M = 1` `ink2_sample_rows_f32`) vs `n_draft = 15` (`DFlash-2` + `SuffixDrafter` on-GPU speculative `ink2_sample_rows_f32`), asserting `32/32` exact token match.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity glimmer_tree16_and_tree32 -- --test-threads=1`
Expected: FAIL (`from_gguf_with_target` / `32`-node tree / Viterbi / on-GPU `T > 0` not implemented).

- [ ] **Step 3: Implement `gl_df2_transitions`, `gl_df2_selector_viterbi`, zero-sync `16`/`32`-node `gl_df2_selector_tree`, `M <= 32` tree attention/compaction, and on-GPU `T > 0` `ink2_sample_rows_f32`**

1. **`crates/cuda/cu/glimmer_ops.cu`:**
   - **`gl_df2_transitions` (`grid = [16, steps, 1], block = [256, 1, 1]`):** For `(col = blockIdx.x, step = blockIdx.y)`: when `step == 0` and `col == 0`, compute the `16` anchor->step-0 bilinear scores `<pred[frame[1]] * h_proj[0], succ[top_i[0, k]]>` into `trans_out[0..16]`; when `step >= 1 && col < top_k`, compute the `16` step-(s-1)->step-s scores `<pred[top_i[step-1, col]] * h_proj[step], succ[top_i[step, k]]>` into `trans_out[16 + ((step - 1) * 16 + col) * 16 + k]`. (`0` spills, `15.1 KiB` total buffer!)
   - **`gl_df2_selector_viterbi` (`grid = [1, 1, 1], block = [256, 1, 1]`):** Reads `top_vals`, `top_ids`, and `trans_out`; computes `dp[0, k] = top_vals[0, k] + trans_out[k]` and for `s = 1..steps-1`: `dp[s, k] = top_vals[s, k] + max_{p < K} (dp[s-1, p] + trans_out[16 + ((s - 1) * 16 + p) * 16 + k])` (tie-breaking by lower token ID), records `backptr[s][k]`, and backtracks from `argmax_k dp[steps-1, k]` into `out_block[1..=steps]` (`out_block[0] = frame[1]`).
   - **2-slot-per-thread `16`/`32`-node `gl_df2_selector_tree` (`grid = [1, 1, 1], block = [256, 1, 1]`):** Reads `trans_out` (with `pred_col[node]` tracking which top-K column `0..15` produced each tree node `1..31`, and node `0` using `trans_out[0..16]`) so **zero** codebook global loads happen inside the 31-step selection loop! Each thread holds `float frontier[2]` (`512` frontier edges = up to `32` parents × `16` children). Accepts `tree_nodes` (`16` or `32` in `a.i3`) and `pos0 = frame[2]`; writes `out_toks[0..tree_nodes]` (`int32`/`uint32`), `out_parent[0..tree_nodes]`, and target verify frame `out_frame[0] = pos0`, `out_frame[1] = tree_nodes`, `out_frame[2] = 1`, `out_frame[3 + i] = anc_mask[i]` (`uint32_t` bitmask `1u32 << i | anc_mask[parent]`) directly on GPU!
   - **`M <= 32` Tree Verify in `gl_qk_norm_rope_kv` & `gl_attn_gqa16_tc_part`:** Verify `frame[2] == 1` reads `uint32_t mask = a.frame[3 + tok]` for `tok < 32` (`__popc(mask) - 1` logical RoPE offset in `gl_qk_norm_rope_kv`; in `gl_attn_gqa16_tc_part`, support `tree_mode` across both `gx = 1` (`m <= 16`, `wide_q256`) and `gx = 2` (`m = 32`, `wide_q256`: `blockIdx.x in {0, 1}` handling query tokens `[0..16)` and `[16..32)` respectively, checking `(q_mask >> (key_pos - pos0)) & 1u` for `key_pos >= pos0`!)).
   - **In-place Scale+Softcap Only (`gl_logit_softcap_argmax`):** When `a.apply_in_place == 2`, scale and softcap `a.logits[0 .. m * vocab]` in-place (`grid = [ceil(m * vocab / 1024), 1, 1], block = [256, 1, 1]`) and return immediately without writing `part_vals` / `out_ids`.
2. **`crates/cuda/src/glimmer_dflash2.rs`:**
   - Add `GlimmerDFlash2Config::from_gguf_with_target(dg, Some(g_tgt), vocab)` inheriting `muse-glimmer.logit_scale` and `muse-glimmer.final_logit_softcapping` when `dflash.*` omits them; scale default `LUNATIC_GLIMMER_TREE_TEMP` appropriately (`2.0` when `logit_scale < 0.5`, `0.5` when `logit_scale >= 0.5`, overridable via `LUNATIC_GLIMMER_TREE_TEMP`).
   - Allocate `d_trans` (`16 * 1024` B) and `d_tree_frame` (`256` B); capture `propose16_graph` / `propose8_graph` (using `gl_df2_transitions` + `gl_df2_selector_viterbi` unless `LUNATIC_GLIMMER_VITERBI=0`) and `propose16_tree_graph` / `propose32_tree_graph` (`enqueue_propose_tree_block` + `copy_dtod_async` into target `d_tokens` & `d_frame`).
3. **`crates/cuda/src/glimmer.rs`:**
   - Support `LUNATIC_GLIMMER_TREE=0|1|16|32` (parsing `"32"` -> 32 nodes, `"16"` -> 16 nodes, `"0"` -> linear Viterbi; default `16` initially until Task 5 A/B on live `sparky1` confirms whether `16` or `32` wins wall-clock `tok/s` on 48-SM `Sm121a`, then set `Sm121a` default to the measured winner!).
   - Pipeline greedy tree rounds with **zero** mid-round host sync: `df2.enqueue_propose_tree_block(..., tree_m, d_tokens, d_frame)` -> `enqueue_verify_tree_preloaded(tree_m)` (`graph_verify16` or `graph_verify32`) -> single `stream.synchronize()` -> read `tree_m` proposed tokens, `tree_m` parents, and `tree_m` `preds`, extract accepted root-to-leaf `path[0..=n]` (`n <= 15`, entries in `0..tree_m`), and call `compact_tree_path(cur_pos, &path, kv_consumed)` (allowing `path` values in `0..32`!).
   - For `TP = 1` `T > 0` (`sample.is_some()`): allocate `d_sample_ids` (`[32] u32`) + `ink2_sample_rows_f32` workspace in `GlimmerScratch`; sample `M = 1` (`LastLogits`) and speculative blocks (`SuffixDrafter` `M <= 32` or GPU-pipelined Viterbi `DFlash-2` `M <= 16` via `AllLogitsScaled`) on GPU using `ink2_sample_rows_f32` with per-position `inkling_sample_seed(seed, emitted_count + j)` (`0` host logit DtoH!).

- [ ] **Step 4: Verify `0` `ptxas` stack spills on `sm_121a` and run GPU parity tests**

Run:
```bash
nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I target/release/build/cuda*/out -Xptxas=-v crates/cuda/cu/glimmer_ops.cu -o /tmp/glimmer_ops.cubin 2>&1 | grep "bytes spill"
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity -- --test-threads=1
```
Expected: Every kernel in `glimmer_ops.cu` reports `0 bytes spill stores, 0 bytes spill loads`, and all `glimmer_cuda_parity` tests PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/src/glimmer_dflash2.rs crates/cuda/src/glimmer.rs crates/cuda/src/runner.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "perf(cuda,glimmer): Viterbi DP, zero-sync 16/32-node DFlash-2 tree, scale fix & on-GPU T>0 sampling"
```

---

### Task 3: Direct Hugging Face `NVFP4` & `BF16` Safetensors Importer (`MuseGlimmerForConditionalGeneration` + `DFlash2DraftModel`) & CLI / Serve / `perf_glimmer` Integration

**Files:**
- Create: `crates/cuda/src/glimmer_hf.rs`
- Modify: `crates/cuda/src/lib.rs`, `crates/cuda/src/glimmer_dflash2.rs`, `crates/cuda/src/engine.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/main.rs`, `crates/cli/src/budget.rs`, `crates/cli/src/bin/perf_glimmer.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces:
  - `cuda::glimmer_hf::is_glimmer_hf_dir(dir: &Path) -> bool`
  - `cuda::glimmer_hf::is_glimmer_dflash2_hf_dir(dir: &Path) -> bool`
  - `cuda::glimmer_hf::glimmer_hf_budget(dir: &Path, ctx: u32, slots: u32, kv_q8_override: bool, bf16: bool) -> Result<GlimmerHfBudget>`
  - `cuda::glimmer_hf::open_or_build_glimmer_hf_cache(dir: &Path, bf16: bool) -> Result<(Gguf, Sidecar)>`
  - `cuda::glimmer_hf::open_or_build_dflash2_hf_cache(dir: &Path, bf16: bool) -> Result<(Gguf, Sidecar)>`
  - `cuda::glimmer_hf::discover_glimmer_drafter_any(model_path: &Path, explicit_draft: Option<&Path>) -> Option<PathBuf>` (returns either a `.gguf` file or an HF `DFlash2DraftModel` directory!)

- [ ] **Step 1: Write failing HF import + read-only fallback + byte-parity GPU test in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add `glimmer_hf_nvfp4_target_and_dflash2_assistant_match_gguf_oracle` to `crates/cuda/tests/glimmer_cuda_parity.rs`:
- Construct a synthetic HF `MuseGlimmerForConditionalGeneration` directory (`config.json` with `text_config.model_type = "muse_glimmer_text"`, `qk_scale_factor = 3.87`, `output_multiplier = 0.19611613`, `final_logit_softcapping = 20.0`, ModelOpt `NVFP4` `.weight` + `.weight_scale` + `.weight_scale_2` on all projections & `embed_tokens` / `lm_head`, NeoX-ordered `q_proj`/`k_proj`, and Gemma-shifted `w = gguf_norm - 1.0` norms) **and** a sibling `Muse-Glimmer-assistant` HF `DFlash2DraftModel` directory (ModelOpt `NVFP4` linears, unshifted `w` norms, unpermuted NeoX `q_proj`/`k_proj`, `BF16` conv projections & codebooks, 0-based `target_layer_ids = [0, 1, 2, 3]`), alongside an equivalent reference GGUF pair built from the exact same unpermuted/shifted values.
- Assert:
  1. `open_or_build_glimmer_hf_cache` + `open_or_build_dflash2_hf_cache` produce **bit-identical** prefill logits (`max_abs == 0.0`) and 16-token greedy + `T = 0.6` `DFlash-2` generations vs the reference GGUF pair!
  2. When the HF directory is `chmod 0o555` (read-only) with `LUNATIC_QSC_CACHE_DIR` set to a temp dir, cache creation succeeds in `LUNATIC_QSC_CACHE_DIR` without `EACCES`.
  3. Non-positive or `NaN` `weight_scale_2` returns `Err` instead of silent `NaN` weights.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity glimmer_hf_nvfp4 -- --test-threads=1`
Expected: FAIL (`cuda::glimmer_hf` module does not exist).

- [ ] **Step 3: Implement `crates/cuda/src/glimmer_hf.rs` and wire `info`, `serve`, `CudaEngine`, and `perf_glimmer`**

1. **`crates/cuda/src/glimmer_hf.rs`:**
   - Reuse the atomic pid-unique `.tmp` + writable/fallback cache-dir architecture from `crates/cuda/src/qwen35_hf.rs` (`.lunatic-glimmer-v1[-bf16].{qsc,gguf}` and `.lunatic-glimmer-dflash2-v1[-bf16].{qsc,gguf}`).
   - Implement exact target conversion per Spec §5.1.2 (`1.0 + w` F64->F32 norms, `[qk_scale_factor; hd]` `attn_q_norm` & `[1.0; hd]` `attn_k_norm` when `self_attn.{q,k}_norm` absent, per-head NeoX->interleaved `[0, 64, 1, 65, ...]` row permutation on `q_proj` and `k_proj`, ModelOpt `NVFP4` split-8 nibble packing + validated `weight_scale_2 > 0`, `BF16 -> Q8_0` default / `BF16` with `bf16 == true` for unquantized HF checkpoints, `embed_tokens` -> `BF16` `token_embd.weight`, and `tokenizer.json` vocab token strings written to `tokenizer.ggml.tokens` when present).
   - Implement exact `DFlash2DraftModel` conversion per Spec §5.1.3 (unshifted `w` norms, unpermuted `q_proj`/`k_proj`, `base_kernel` -> `F32`, `NVFP4` or `BF16 -> Q8_0`/`BF16` linears, `BF16` conv/selector projections & codebooks, 0-based `target_layer_ids` `+ 1` -> `dflash.target_layers`).
   - Implement `discover_glimmer_drafter_any(model_path, explicit_draft)` discovering either GGUF `dflash*.gguf` or HF `DFlash2DraftModel` directories in `./`, `./dflash*`, `./*assistant*`, `../*NVFP4-assistant*`, `../*assistant*`, `../*DFlash2*`.
2. **CLI, `serve` & `perf_glimmer` wiring:**
   - `crates/cli/src/main.rs`: route `is_glimmer_hf_dir(model)` in `info` (via `budget.rs`) and `serve`, and relax line 604 to `anyhow::ensure!(!kv_fp8 && !kv_bf16, "Glimmer supports FP16 or --kv-q8 KV (pass --bf16 only for HF BF16 import)")` so `--bf16` is allowed.
   - `crates/serve/src/lib.rs`: add `is_glimmer_hf_dir(model)` branch loading `Tokenizer::from_hf_dir(model)`, `open_or_build_glimmer_hf_cache(model, bf16)`, auto-discovered GGUF or HF `DFlash-2` drafter (`discover_glimmer_drafter_any`), and `GlimmerCuda::open_with_tp` (`def_chunk = 4096` when `memory_for_slots() >= 30 GiB`!). Also allow HF `DFlash2DraftModel` `--draft <dir>` when serving a GGUF target!
   - `crates/cli/src/bin/perf_glimmer.rs`: accept HF target directories & HF `DFlash-2` drafter directories, and add `--bf16`, `--sampled` (`T = 0.6, top_k = 64, top_p = 0.95, seed = 42`), `--verify-spec-parity` (3 diverse prompts: structured JSON, Python code, analytical prose/math — reporting greedy & sampled tok/s, acceptance rate, and exact-token match counts vs `--no-draft`), `--prefix-test` (cold vs warm `4096`-token prefix TTFT & 16-token parity), and `--niah <ctx>` (`32768` / `131072` needle-in-a-haystack pass/fail + prefill/decode tok/s).

- [ ] **Step 4: Run GPU & CLI tests**

Run:
```bash
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity -- --test-threads=1
cargo check --release --locked --no-default-features --features cuda --bins
```
Expected: PASS (`0` failures, all binaries compile cleanly).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/glimmer_hf.rs crates/cuda/src/lib.rs crates/cuda/src/glimmer_dflash2.rs crates/cuda/src/engine.rs crates/serve/src/lib.rs crates/cli/src/main.rs crates/cli/src/budget.rs crates/cli/src/bin/perf_glimmer.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "feat(cuda,glimmer): direct HF NVFP4/BF16 target + DFlash-2 safetensors importer & perf_glimmer harness"
```

---

### Task 4: `catalog` & `probe` Alignment for DGX Spark (`GB10`) & `N1X`

**Files:**
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`

**Interfaces:**
- Preserves all existing `QuantEntry` names and `min_tp` rules on `muse-glimmer-1.5-30b` while updating `features` and `NVFP4` notes and adding DGX Spark fit unit assertions in `probe.rs`.

- [ ] **Step 1: Write failing unit test in `crates/cli/src/probe.rs`**

Add `dgx_spark_glimmer_nvfp4_and_multiquant_catalog_parity` in `crates/cli/src/probe.rs` asserting that on `mock_sm121_host("NVIDIA GB10", 128.0, 115.2, "nvidia-dgx-spark")` at `ctx = 32768` and `ctx = 131072`, `muse-glimmer-1.5-30b` recommends `"NVFP4"` (`runnable == true`, `tp == 1`), marks `IQ2_M`, `IQ4_XS`, `Q4_K`, and `Q8_0` runnable, and mentions direct HF `meta-models/Muse-Glimmer-1.5-30B-NVFP4` in the `NVFP4` notes.

- [ ] **Step 2: Run the test to verify it fails**

Run: `cargo test --locked --no-default-features --features cuda -p lunatic-local dgx_spark_glimmer_nvfp4`
Expected: FAIL on `meta-models/Muse-Glimmer-1.5-30B-NVFP4` note assertion.

- [ ] **Step 3: Update `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs`**

Update `muse-glimmer-1.5-30b` `features` and `"NVFP4"` `QuantEntry::notes` in `crates/cli/src/catalog.rs` to document direct HF `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `Muse-Glimmer-1.5-30B-NVFP4-assistant` alongside `unsloth/Muse-Glimmer-1.5-30B-GGUF`, tree-verified + `T >= 0` on-GPU `DFlash-2`, and `1M` context on DGX Spark `GB10`.

- [ ] **Step 4: Run all CLI `catalog` & `probe` tests**

Run: `cargo test --locked --no-default-features --features cuda -p lunatic-local`
Expected: PASS (`0` failures across all `probe` and `catalog` unit tests).

- [ ] **Step 5: Commit**

```bash
git add crates/cli/src/catalog.rs crates/cli/src/probe.rs
git commit -m "feat(cli): update catalog & probe notes for HF/GGUF Muse Glimmer 1.5 NVFP4 on DGX Spark"
```

---

### Task 5: Live `sparky1` (`NVIDIA GB10`) Silicon Roofline Optimization Sweep, Multi-Quant & HF `NVFP4` Benchmarks, and DGX Spark Recipe

**Files:**
- Modify (if live A/B profiling reveals a faster default tree width `16` vs `32`, Split-K count, or `tree_temp` on 48-SM `GB10`): `crates/cuda/src/{glimmer.rs, glimmer_dflash2.rs, qsc_cuda.rs}`, `crates/cuda/cu/glimmer_ops.cu`
- Create: `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`
- Modify: `docs/BENCHMARKS.md`, `AGENTS.md`, `README.md`

**Interfaces:**
- Consumes: Release `lunatic-local` and `perf_glimmer` binaries built natively on `sparky1` (`aarch64-unknown-linux-gnu`, `sm_121a`).

- [ ] **Step 1: Build release binaries & verify `0` `ptxas` spills + full CUDA test suite on `sparky1`**

Run:
```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_glimmer
for f in glimmer_ops glimmer_q4k_ops qsc_gemv qsc_gemm_imma dflash_ops; do
  nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -I target/release/build/cuda*/out -Xptxas=-v \
    crates/cuda/cu/$f.cu -o /tmp/$f.cubin
done 2>&1 | grep "bytes spill stores"
cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity --test glimmer_smoke -- --test-threads=1
```
Expected: `0 bytes spill stores, 0 bytes spill loads` on every kernel; all tests PASS.

- [ ] **Step 2: Download official HF `NVFP4` + GGUF Target & Multi-Quant `DFlash-2` Checkpoints on `sparky1` (`~/models/glimmer-gb10`)**

Download using `hf download`:
1. **Official Meta HF `NVFP4` pair:** `meta-models/Muse-Glimmer-1.5-30B-NVFP4` + `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (plus `meta-models/Muse-Glimmer-1.5-30B-assistant` BF16 drafter -> `Q8_0` HF import check).
2. **GGUF Targets (`unsloth` & `meta-models`):**
   - `unsloth/Muse-Glimmer-1.5-30B-GGUF`: `Muse-Glimmer-1.5-30B-NVFP4.gguf`, `Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf`, `Muse-Glimmer-1.5-30B-UD-IQ4_XS.gguf`, `Muse-Glimmer-1.5-30B-Q8_0.gguf`
   - `meta-models/Muse-Glimmer-1.5-30B-GGUF`: `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
3. **GGUF `DFlash-2` Drafters (all variants):**
   - `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`, `dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf`, `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (`unsloth`), and `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`meta-models`).

- [ ] **Step 3: Physical-Edge Roofline Audit & Live A/B Tuning on `sparky1`**

1. Measure plain `M = 1` (`--no-draft` with `LUNATIC_SUFFIX=0`) byte efficiency `%` of GB10's `233.5 GB/s` measured 48-SM streaming read across `UD-IQ2_M`, `NVFP4` (HF & GGUF), `UD-IQ4_XS`, `INT4-Q4_K`, and `Q8_0`; profile and tighten any projection or attention Split-K gap so plain `M = 1` reaches `85–97%` of physical LPDDR5x roofline!
2. Run controlled 3-trial A/Bs on `NVFP4` + `DFlash-2` (`perf_glimmer --n-gen 512`, `--verify-spec-parity`, and live HTTP `scripts/glimmer_quality.py` + `scripts/compare_glimmer.py`):
   - Selector scale calibration `(0.196116, 20.0)` vs unscaled `(1.0, 0.0)` + `tree_temp` sweep
   - Shortlist size (`49,152` vs `81,920` vs `102,400` vs `131,072`)
   - Speculative mode comparison: **Plain `M = 1`** vs **Greedy Markov Linear `DFlash-2`** vs **Exact `16×16` Viterbi Linear `DFlash-2`** vs **Zero-Sync `16`-Node Tree** vs **Zero-Sync `32`-Node Tree** vs **`T = 0.6` On-GPU Sampled `DFlash-2`** vs **`BurstEdit`**
   - Cross-quant target × drafter matrix (e.g. `UD-IQ2_M` + `NVFP4`/`Q4_K_M`/`Q8_0` `DFlash-2`, `UD-IQ4_XS` + `Q8_0`/`NVFP4` `DFlash-2`, HF `NVFP4` + HF `-NVFP4-assistant` vs HF `-assistant` `Q8_0`)
3. Pin the winning parity-verified defaults (`24/24` `glimmer_quality.py`, `16/16` & `32/32` `--gpu-parity`) in `glimmer.rs` / `glimmer_dflash2.rs` and re-run `glimmer_cuda_parity`.

- [ ] **Step 4: Full Context, Live HTTP (`compare_glimmer.py`, `BurstEdit`, `32K` Multi-Turn, `/v1/decisions`, Recipient Reasoning) & `1M` Context Verification**

Verify and record on live `sparky1`:
- `perf_glimmer`: `--gpu-parity`, `--context-sweep 128,512,2048,8192,32768,131072`, `--prefix-test`, `--niah 32768` & `--niah 131072`, and `--ctx 1048576` (`1M` active context both `FP16` Global KV in 128 GB UMA and `--kv-q8`!).
- `lunatic-local serve`: `scripts/glimmer_quality.py` (`24` prompts), `scripts/compare_glimmer.py` (`code` / `prose` / `copy`, 5 trials), `T = 0.6` SSE streaming, OpenAI `"prediction"` `BurstEdit`, warm `32K` 2-turn TTFT (`cached_tokens`), `reasoning_effort: "medium"` (`to=self` -> `reasoning_content`, `to=user` -> `content`), and multi-question `POST /v1/decisions` (`cached_tokens` + order invariance).

- [ ] **Step 5: Write `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`, update `docs/BENCHMARKS.md`, `AGENTS.md` & `README.md`, run final 3-arch + workspace check, and commit**

```bash
CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace
cargo test --release --locked --no-default-features --features cuda -p lunatic-local -p cuda --test glimmer_cuda_parity -- --test-threads=1
git add recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md docs/BENCHMARKS.md AGENTS.md README.md crates/
git commit -m "docs(glimmer,dgx-spark): add GB10 NVFP4 & multi-quant DFlash-2 recipe and roofline benchmarks"
```
