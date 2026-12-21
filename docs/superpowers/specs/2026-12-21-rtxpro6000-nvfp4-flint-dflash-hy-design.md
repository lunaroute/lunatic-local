# RTX PRO 6000 Follow-Ups: `NVFP4` Speculative Parity, `Flint-DFlash2` CUDA & `Hy-MT3-1.8B` Benchmarks

**Date:** 2026-12-21
**Target Hardware:** `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`96 GB` GDDR7, `600 W`, `sm_120a`) + all supported `sm_120a` / `sm_86` CUDA GPUs

## 1. Intent & Why

PR #135 optimized and memorialized `lunatic-local` across 600 W `RTX PRO 6000` silicon, leaving three explicit gaps noted at merge time:
1. `Nemotron-3.5-Lightning-30B-A3B-NVFP4` drifted under `perf_nemotron --verify-mtp-parity` because dense and MoE `NVFP4` kernels used different FMA accumulation trees at `M = 1` vs `M > 1`.
2. `FlintCuda` (`Flint-v1.1-NVFP4`) lacked external `incoai/Flint-DFlash2-GGUF` block-8 `DFlash-2` speculative decoding on CUDA (capping greedy decode at its `~434.5 tok/s` `M = 1` rate while Vulkan already supported `Flint-DFlash2`).
3. `Hy-MT3-1.8B` native CUDA (`#131`) merged into `main` after the 600 W `RTX PRO 6000` contract had been destroyed, so 600 W `RTX PRO 6000` numbers were not yet measured or recorded.

Closing all three ensures bit-exact speculative parity and out-of-the-box speculative acceleration across every supported CUDA model on `RTX PRO 6000`.

## 2. Goals, Non-Goals & Anti-Goals

- **Goals:**
  - Achieve bit-exact `M = 1` vs `M = 2..8` `NVFP4` dense and MoE accumulation parity so `Nemotron-3.5-Lightning-NVFP4` passes `perf_nemotron --verify-mtp-parity` (`128/128 × 3` exact) and `Flint-v1.1-NVFP4` `M = 1` vs `M = 2..8` verification matches bit-for-bit.
  - Wire `DFlashCuda` (`crates/cuda/src/dflash.rs`, block-8 `DFlash-2`, target layer inputs `[6, 16, 27, 37, 47]`) into `FlintCuda` (`TP = 1`), auto-discovered in `lunatic-local serve` and selectable via `--dflash <gguf>` in `perf_flint`, supporting both `T = 0` greedy and `T > 0` exact Leviathan/Chen speculative rejection sampling plus `FlintPrefixSlot` drafter snapshots.
  - Benchmark `Nemotron-3.5-Lightning-NVFP4` (`+ MTP`), `Flint-v1.1-NVFP4 + Flint-DFlash2`, and `Hy-MT3-1.8B` (`Q4_K_M` & `Q8_0`) on a rented 600 W `RTX PRO 6000`, destroy **only** that newly rented Vast.ai contract immediately after harvesting logs, memorialize the results in docs/recipes, and squash-merge after green CI.
- **Non-Goals:**
  - Multi-GPU `TP = 2` `Flint-DFlash2` (multi-rank `Flint` cleanly keeps `BurstEdit` / `M = 1`, matching `Qwen35Cuda`).
  - Changing `M > 8` Tensor-Core prefill kernels (`IMMA` / `HMMA` / `OMMA`).
- **Anti-Goals:**
  - Any `cuBLAS`, `NCCL`, or `libcudart` linkage; any `ptxas` register spill (`STACK > 0` or `LOCAL > 0`); any `compute-sanitizer` `memcheck` / `racecheck` hazard; any regression on 16–48 GiB GPUs; or touching pre-existing Vast.ai contracts.

## 3. Constraints

- Dual-arch embedded cubins (`CUDA_ARCHS=sm_120a,sm_86`, plus CI `sm_121a`) with `0` stack/spill bytes.
- Out-of-the-box defaults (`0` required environment flags).
- Exact `M = 1` vs `M = 2..8` greedy token equivalence verified by automated unit/GPU parity tests (`qsc_parity`, `perf_nemotron --verify-mtp-parity`, `perf_flint --dflash --verify-dflash-parity`).

## 4. Approaches Considered

- **Approach A (Selected): Single-pass `m = 8` CUDA-graphed `FlintCuda` verification + unified `b32` 32-lane `NVFP4` `M = 1..8` kernels**
  - Aligns dense `NVFP4` (`qsc_gemv_nvfp4_m1_4row`, `qsc_gemv_2row_m1_impl<QSC_FMT_NVFP4>`, `qsc_gemv_nvfp4_2r_m{2,3,4}_pf`, `qsc_gemv_nvfp4_m8_coal`, and `qsc_accum_b32_spec<QSC_FMT_NVFP4>` over a full 32-lane warp) on a single canonical per-`b32` FMA expression, adds `nt_moe_up_relu2_nvfp4_batch` (`b32` loop matching `nh_moe_up_relu2_nvfp4_m1`) and `qsc_moe_w13_nvfp4_o1_16_lpt` + O(1) LPT active-expert metadata in `fl_router_topk`, and extends `FlintCuda` verification to `m = 2..=8` with GQA-8 `fl_attn_decode_gqa8_part` (`grid.z = m`) and pre-layer residual tap capture.
  - *Trade-off:* Slightly larger CUDA/Rust diff than Approach B, but verifies all 8 `Flint-DFlash2` tokens in one trunk pass with exact `M = 1` FMA equivalence.
- **Approach B (Rejected): Two `m = 4` sub-batches per 8-token `Flint-DFlash2` block**
  - Reuses existing `m <= 4` `FlintCuda` verify graphs twice per draft block.
  - *Why rejected:* Pays 2× `49`-layer trunk launches per full block, giving up ~30–40% speculative decode throughput.

## 5. Approved Design

1. **Canonical `NVFP4` `M = 1..8` FMA Parity (`qsc_gemv.cu`, `nemotron_h.cu`, `flint_ops.cu`, `qsc_cuda.rs`, `nemotron_h.rs`)**:
   - Standardize dense `NVFP4` `b32` accumulation across `M = 1` (`4row` & `2row`), `M = 2..4` (`qsc_gemv_nvfp4_2r_m{2,3,4}` / `qsc_gemv_dp4a_impl<QSC_FMT_NVFP4, 4>` with 32-lane warps), and `M = 5..8` (`qsc_gemv_nvfp4_m8_coal`) on:
     `dl0 = ue4m3_half(s0) * tsc; dl1 = ue4m3_half(s1) * tsc; acc = fmaf(dl0 * ds0.x, (float)id0, fmaf(dl1 * ds1.x, (float)id1, acc))` (properly honoring distinct 16-element `ds0.x` and `ds1.x` scales as well as 32-element scales!).
   - Add `nt_moe_up_relu2_nvfp4_batch` (`nemotron_h.cu` + `nemotron_h.rs`) using the exact `b32` loop of `nh_moe_up_relu2_nvfp4_m1`.
   - Extend `fl_router_topk` (`flint_ops.cu`) + `QscMoeScratch` (`qsc_cuda.rs`) to emit the `m = 2..8` O(1) LPT active-expert list (`expert_offsets[ne + 1 .. ne + 2 + 128]`), add `qsc_moe_w13_nvfp4_o1_16_lpt`, and wire `Canonical::Nvfp4` into `use_w13_16_spec` and `use_w2_8l_lpt` in `QscMoeExperts::launch_prequant`.
2. **`FlintCuda` + `DFlashCuda` Speculative Decoding (`flint.rs`, `flint_ops.cu`, `engine.rs`, `serve/src/lib.rs`, `perf_flint.rs`)**:
   - Generalize `fl_attn_decode_gqa8_part` (`flint_ops.cu`) to `grid = [n_kv, split_k, m]` (`q_pos = frame[0] + m`) so `FlintCuda` runs the exact same GQA-8 FP32 Split-K attention kernel for `m = 1` and `m = 2..=8`.
   - Add `FlintCuda::attach_dflash(&mut self, draft_path, g_tgt, sc_tgt)` (`TP = 1` only): reloads `w_output` as standard `Q6_K` if `Q6KP`-repacked (matching `Qwen35Cuda::attach_dflash`), opens `DFlashCuda` (`block_size = 8`, `target_layers = [6, 16, 27, 37, 47]`), allocates `m <= 8` verify buffers/graphs, and packs pre-layer `d_h` taps before `il in target_layers` during prefill, `M = 1` fallback, and `m = 2..=8` verification.
   - Because `FlintCuda` allocates `swa_ring_len = 513 + chunk` (`chunk >= 16 >= 8`) and global KV is causal, rejected draft positions `[pos + eff_keep .. pos + m)` are overwritten on the next step without corrupting the 513-token SWA window; `DFlashCuda::commit_taps_async` commits only the `eff_keep` accepted rows, and `FlintPrefixSlot` snapshots/restores `DFlashKvSnapshot` + boundary tap + boundary token.
   - Support both `T = 0` greedy verification and `T > 0` exact Leviathan/Chen speculative rejection sampling (`model::sample::speculative_accept` over target `d_logits [m, vocab]` vs `DFlashProposal::probs`), falling back to `ShadowBurstDrafter` when no `DFlash` drafter is attached.
   - Wire `CudaEngine::attach_dflash` / `has_dflash` for `FlintTp1`, auto-discover sibling/`dflash/` `*dflash*.gguf` in `crates/serve/src/lib.rs` when `is_flint && n_draft > 0 && tp_size == 1`, and support `--dflash <gguf>` + `--verify-dflash-parity` in `perf_flint` on CUDA.
3. **600 W `RTX PRO 6000` Validation & Documentation**:
   - Rent one verified 600 W `RTX PRO 6000` via `vastai`, verify `Nemotron-3.5-Lightning-NVFP4` `--verify-mtp-parity` + throughput, `Flint-v1.1-NVFP4 + Flint-DFlash2-Q8_0` parity + CLI/HTTP throughput, and `Hy-MT3-1.8B` (`Q4_K_M` & `Q8_0`, `perf_hy` + single/concurrent HTTP translation), harvest logs, and immediately destroy **only** that rented contract.
   - Update `docs/superpowers/specs/2026-12-21-rtxpro6000-allmodels-benchmarks.md`, `docs/BENCHMARKS.md`, `README.md`, `AGENTS.md`, and relevant recipes (`hy-mt3-1.8b`, `flint`), open a PR, wait for green CI, and squash-merge.
