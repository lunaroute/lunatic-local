# NemoChonk 95B `sm_120a` Speed Push & Cold/Hit Long Agentic Context Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Push `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`) decode and prefill throughput further on `NVIDIA RTX PRO 6000` (`sm_120a`, 96 GB GDDR7) and optimize + benchmark **both cold and warm prefix-cache HIT multi-turn long agentic contexts (`16K`, `32K`, `64K`, `128K`)**.

**Architecture:**
1. **GPU-Resident 16-Slot `GDP` Checkpoint Ring & Full Agentic Turn Continuation (`NemoPrefixRing`)**: Track `active_tokens` across both prefill AND generated assistant tokens so append-only multi-turn agentic tool loops (`prompt + assistant_tool_call + tool_result`) resume in-place in `0.00 ms` (prefilling only the new `[TOOL_RESULTS]` delta), while branched/retried requests snap back via `15 us` `DtoD` copies to the highest cached checkpoint `<= LCP` (periodic `4K` boundaries + prompt-end + turn-end).
2. **Long-Context (`16K–128K`) Cold Prefill & Decode `DSA` Acceleration + Blackwell `PDL` + 2-Row Vectorized `MXFP4` MoE**:
   - Parallel multi-CTA `DSA` top-`2048` selector (`nc_dsa_topk_par_hist` + `nc_dsa_topk_par_compact`) across `64` SMs for `valid_len > 4096 && m <= 4` so `64K–128K` decode suffers zero single-SM top-k bottleneck.
   - `sm_120a` `QMMA.SF.16832` FP8 Tensor-Core `DSA` indexer scoring (`nc_dsa_indexer_scores_tc`) for `m >= 16` prefill (`8x` fewer `idx_cache` reads + hardware FP8 Tensor Cores) + tail-window (`4,096`-token) MTP KV prefill warming.
   - Blackwell `PDL` (`griddepcontrol.wait` / `launch_dependents`) across hot `nc_*` decode kernels, `LDS.128` 2-row-per-8-thread `nc_moe_mxfp4_decode`, `MXFP8` `routed_expert_down_proj` (keeping `gate` in exact `BF16->FP32`), and zero-cost `5`-gram agentic context burst drafting ahead of GPU `MTP`.
3. **Live `RTX PRO 6000` (`sm_120a`) Verification & Cold vs Hit Long Agentic Context (`16K / 32K / 64K / 128K`) Benchmark Report**: Verify `0` `ptxas` spills, `0` `compute-sanitizer` `memcheck`/`racecheck` errors, 100% SHA-256 `M=1` vs `MTP` parity, and measure cold TTFT, warm append-hit TTFT, warm branch-hit TTFT, and decode `tok/s` across `16K`, `32K`, `64K`, and `128K` multi-turn agentic workloads on a rented `RTX PRO 6000` (destroying **only** the rented instance immediately after log retrieval).

---

### Task 1: GPU-Resident Agentic Prefix-Checkpoint Ring, Post-Turn Continuation & `5`-Gram Context Bursting

**Files:**
- Modify: `crates/cuda/src/nemochonk_runner.rs`
- Modify: `crates/cuda/tests/nemochonk_parity.rs`

- [ ] **Step 1: Write failing GPU tests in `crates/cuda/tests/nemochonk_parity.rs`** verifying:
  - Multi-turn agentic append (`Turn 1` generates `8` assistant tokens -> `Turn 2` passes `[Turn 1 prompt + 8 generated assistant tokens + 5 tool-result tokens]` and hits `last_prefix_hit() == turn1_prompt.len() + 8` with bit-identical output to a cold uncached run!).
  - Divergent branch LCP snapback (`Req A` runs `40` tokens -> `Req B` shares the first `24` tokens and diverges at `24..36`, hitting `last_prefix_hit() > 0` and matching a cold uncached run!).
  - Strict `5`-gram context burst drafting (`no_draft` / hybrid `MTP`) on repeated agentic spans is 100% bit-identical to plain `M = 1` decode.
- [ ] **Step 2: Implement `NemoPrefixRing` (`16` GPU-resident `DtoD` `GDP` slots + `active_tokens` in-place continuation + periodic `4096`/prompt-end/turn-end checkpoints) and strict `5`-gram context lookup in `crates/cuda/src/nemochonk_runner.rs`.**
- [ ] **Step 3: Run `nemochonk_parity` on GPU and verify GREEN.**

### Task 2: `sm_120a` `QMMA` Tensor-Core `DSA` Indexer, 64-SM Parallel Long-Context `Top-2048`, Blackwell `PDL` & 2-Row `LDS.128` `MXFP4` MoE

**Files:**
- Modify: `crates/cuda/cu/nemochonk_ops.cu`
- Modify: `crates/cuda/src/params.rs`
- Modify: `crates/cuda/src/nemochonk_weights.rs`
- Modify: `crates/cuda/src/nemochonk_runner.rs`
- Modify: `crates/cuda/tests/nemochonk_kernels.rs`
- Modify: `crates/cli/src/bin/perf_nemochonk.rs`

- [ ] **Step 1: Add failing GPU kernel parity tests in `crates/cuda/tests/nemochonk_kernels.rs`** for:
  - `nc_dsa_indexer_scores_tc` (`m = 24`, `seq >= 64`) matching scalar `nc_dsa_indexer_scores` / CPU reference.
  - 64-SM parallel `nc_dsa_topk_par_hist` + `nc_dsa_topk_par_select` (`valid_len = 8,192 > 4,096`, `topk = 64`) matching exact deterministic lower-index tie-broken top-k.
  - 2-row `LDS.128` `nc_moe_mxfp4_decode` + `PDL` matching CPU reference.
- [ ] **Step 2: Implement the kernels in `crates/cuda/cu/nemochonk_ops.cu`, split `gate` (`BF16`) + `routed_expert_down_proj` (`MXFP8`) or keep stacked fast path, add tail-window (`4,096`) MTP prefill warming, and add `--agentic-bench <16384,32768,65536,131072>` to `perf_nemochonk.rs`.**
- [ ] **Step 3: Verify `0` register spills, `0` `memcheck` errors, and GREEN local GPU tests.**

### Task 3: Live `RTX PRO 6000` (`sm_120a`) Silicon Verification & `16K–128K` Cold vs Hit Agentic Context Benchmarks

**Files:**
- Modify: `docs/superpowers/specs/2026-12-18-nemochonk-rtxpro6000-benchmarks.md`
- Modify: `recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtxpro6000.md`
- Modify: `README.md`

- [ ] **Step 1: Snapshot pre-existing Vast.ai instances (never touch any pre-existing instance!), rent 1 dedicated `RTX PRO 6000` (`sm_120a`), verify `0` `sm_120a` stack/spill bytes and `0` `compute-sanitizer` `memcheck`/`racecheck` errors.**
- [ ] **Step 2: Run full `95.2B` benchmarks (`pp4096`, `tg256` plain & MTP + SHA-256 parity, and `--agentic-bench` + live HTTP `/v1/chat/completions` multi-turn tool-use agentic loop across `16K`, `32K`, `64K`, and `128K` context measuring Cold TTFT, Warm Append-Hit TTFT, Warm Branch-Hit TTFT, and Long-Context Decode `tok/s`).**
- [ ] **Step 3: Sync logs locally, immediately destroy ONLY the rented `RTX PRO 6000` instance (verifying pre-existing instance list is unchanged), and update the benchmark spec + recipe + `README.md`.**
