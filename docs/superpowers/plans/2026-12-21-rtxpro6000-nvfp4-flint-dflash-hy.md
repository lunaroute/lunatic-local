# RTX PRO 6000 `NVFP4` Parity, `Flint-DFlash2` CUDA & `Hy-MT3-1.8B` Benchmarks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Align `NVFP4` `M = 1..8` dense/MoE accumulation for bit-exact `Nemotron-3.5-Lightning-NVFP4` MTP and `Flint-NVFP4` verification, wire block-8 `DFlashCuda` (`incoai/Flint-DFlash2-GGUF`) into `FlintCuda` (`serve` + `perf_flint`), and benchmark + memorialize `Nemotron-Lightning-NVFP4`, `Flint + Flint-DFlash2`, and `Hy-MT3-1.8B` on a rented 600 W `RTX PRO 6000` before squash-merging after green CI.

**Architecture:** All `NVFP4` GEMV/MoE paths for `1 <= m <= 8` share one 32-lane `b32` FMA reduction tree (`fmaf(dl0 * ds0.x, (float)id0, fmaf(dl1 * ds1.x, (float)id1, acc))`), eliminating `M = 1` vs `M = 2..8` rounding drift across `NemotronHCuda` and `FlintCuda`. `FlintCuda` (`TP = 1`) reuses `DFlashCuda` (`crates/cuda/src/dflash.rs`) with single-pass `m = 2..=8` CUDA-graphed verification (`fl_attn_decode_gqa8_part` with `grid.z = m` + O(1) LPT MoE), pre-layer `[6, 16, 27, 37, 47]` tap capture, `FlintPrefixSlot` drafter snapshots, and `T >= 0` speculative rejection sampling.

**Tech Stack:** Rust workspace (`crates/cuda`, `crates/serve`, `crates/cli`), CUDA C++ (`nvcc 13.1`, `CUDA_ARCHS=sm_120a,sm_86,sm_121a`, zero `cuBLAS`/`NCCL`), `vastai` CLI, GitHub CLI (`gh`).

**Spec:** `docs/superpowers/specs/2026-12-21-rtxpro6000-nvfp4-flint-dflash-hy-design.md`

## Global Constraints

- Dual-arch embedded cubins (`CUDA_ARCHS=sm_120a,sm_86`, plus CI `sm_121a`) with `0` stack/spill bytes (`ptxas -v`: `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`).
- Zero `cuBLAS`, `NCCL`, or `libcudart` runtime linkage (`scripts/package-linux-release.sh "v0.6.0"` must pass).
- Out-of-the-box defaults (`0` required environment flags) and zero regressions on 16–48 GiB GPUs or `TP = 2`.
- `0` `compute-sanitizer` `memcheck` / `racecheck` errors on live `sm_120a` silicon.
- Vast.ai safety: rent one verified 600 W `RTX PRO 6000`, record its new contract ID, and destroy **only** that contract ID immediately after harvesting logs (never touch pre-existing Vast.ai contracts).

## Review Focus

1. **Distinct 16-element `Q8_1_16` activation scales (`ds0.x != ds1.x`) in `NVFP4` GEMV:** Dense `NVFP4` kernels must multiply the first 16 elements by `ds0.x` and the second 16 elements by `ds1.x` rather than assuming 32-element shared scales (`ds0.x == ds1.x`).
2. **Narrow `K` (`cols <= 512`) `NVFP4` projections at `M = 2..4` (`TP = 2` LatentMoE `w_lat_up`):** `QscLinear::launch_prequant_w4a4` must keep `rows_per_cta = 4` (32-lane warp) on `Canonical::Nvfp4` so `M = 1` and `M = 2..4` never use different warp reduction widths.
3. **`QscMoeScratch` `expert_offsets` bounds when `m = 2..8` O(1) LPT is enabled:** `QscMoeScratch::allocate` must allocate `(n_exp + 2 + 128) * 4` bytes before `fl_router_topk` writes `expert_offsets[ne + 1 .. ne + 2 + 128]` and `launch_routed` passes `0x200`.
4. **`FlintCuda` `Q6KP`-repacked `w_output` + partial / terminal draft blocks (`cap < 7` or stop token mid-block):** `attach_dflash` must reload `w_output` as standard `Q6_K` (clearing `Q6KP`) so `m = 2..=8` verify works for all block lengths `2..=8`, and `commit_taps_async` must commit only the `eff_keep` accepted tokens.
5. **`FlintCuda` `TP = 2` / missing drafter / non-matching drafter fallback:** `TP = 2` and `--no-draft` (`--n-draft 0`) must cleanly skip `DFlash` and preserve `ShadowBurstDrafter` / `M = 1` decode; `attach_dflash` must reject mismatched `n_embd`, `vocab_size`, or out-of-range `target_layers` with a clear `Err`.

---

### Task 1: Canonical `NVFP4` `M = 1..8` Dense & MoE Bit-Exact Accumulation Parity

**Files:**
- Modify: `crates/cuda/cu/qsc_gemv.cu`
- Modify: `crates/cuda/cu/nemotron_h.cu`
- Modify: `crates/cuda/cu/flint_ops.cu`
- Modify: `crates/cuda/src/qsc_cuda.rs`
- Modify: `crates/cuda/src/nemotron_h.rs`
- Test: `crates/cuda/tests/qsc_parity.rs`
- Test: `crates/cuda/tests/kernels_smoke.rs`

**Interfaces:**
- Produces CUDA kernel symbols:
  - `qsc_gemv_nvfp4_2r_m2_pf`, `qsc_gemv_nvfp4_2r_m3_pf`, `qsc_gemv_nvfp4_2r_m4_pf`
  - `qsc_gemv_nvfp4_m8_coal`, `qsc_gemv_nvfp4_m16_coal`
  - `qsc_moe_w13_nvfp4_o1_16_lpt`
  - `nt_moe_up_relu2_nvfp4_batch`
- Updates `QscLinear::launch_prequant_w4a4`, `QscMoeScratch::{allocate, launch_routed}`, `QscMoeExperts::launch_prequant`, and `NemotronHCuda::launch_moe_ffn`.

- [ ] **Step 1: Add ELF symbol checks & `NVFP4` `M = 1` vs `M = 2..8` bit-exact parity tests**

In `crates/cuda/tests/kernels_smoke.rs`, assert presence of `"qsc_gemv_nvfp4_2r_m2_pf"`, `"qsc_gemv_nvfp4_2r_m3_pf"`, `"qsc_gemv_nvfp4_2r_m4_pf"`, `"qsc_gemv_nvfp4_m8_coal"`, `"qsc_gemv_nvfp4_m16_coal"`, `"qsc_moe_w13_nvfp4_o1_16_lpt"`, and `"nt_moe_up_relu2_nvfp4_batch"` in both `sm_120a` and `sm_86` cubins.

In `crates/cuda/tests/qsc_parity.rs`, add GPU test `nvfp4_m1_vs_m2_to_m8_bit_exact_dense_and_moe` covering:
- Dense `QscLinear` (`Canonical::Nvfp4`, `Some(0.37f32)` tensor scale) across `(rows, cols) = (1536, 2048)` (`4row` at `M = 1`), `(640, 2048)` (`2row` at `M = 1`), and `(1024, 512)` (narrow-`K` `TP = 2` LatentMoE shape!) with distinct 16-element `Q8_1_16` scales (`ds0.x != ds1.x`), asserting `0.0f32` max abs diff between `m = 1` row-by-row launches and batched `m in [2, 3, 4, 5, 8]`.
- Routed `QscMoeExperts` (`Canonical::Nvfp4`, `n_exp = 32, top_k = 6, inter = 256, hidden = 512`, `fl_router_topk` + `launch_routed`) asserting `0.0f32` max abs diff between `m = 1` and `m in [2, 4, 8]`.
- Ungated `ReLU²` MoE (`nh_moe_up_relu2_nvfp4_m1` vs `nt_moe_up_relu2_nvfp4_batch`) asserting `0.0f32` max abs diff on `mid_q8` / `mid_ds` between `m = 1` and `m = 2`.

- [ ] **Step 2: Run host ELF test to verify it fails**

Run: `CUDA_VISIBLE_DEVICES="" NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_ARCHS=sm_120a,sm_86 cargo test --release --locked --no-default-features --features cuda -p cuda --test kernels_smoke`
Expected: FAIL (`missing kernel qsc_gemv_nvfp4_2r_m2_pf`).

- [ ] **Step 3: Implement canonical `NVFP4` `M = 1..8` dense & MoE kernels and dispatches**

1. In `crates/cuda/cu/qsc_gemv.cu`:
   - Update `qsc_accum_b32_spec<QSC_FMT_NVFP4>`, `qsc_gemv_2row_m1_impl<QSC_FMT_NVFP4>`, and `qsc_gemv_nvfp4_m1_4row` to read both `ds0 = xds[s0].x` and `ds1 = xds[s0 + 1].x`, compute `dl0 = qsc_ue4m3_half(pp[0]) * tsc` and `dl1 = qsc_ue4m3_half(pp[1]) * tsc`, and accumulate `acc = fmaf(dl0 * ds0, (float)id0, fmaf(dl1 * ds1, (float)id1, acc))`.
   - Add `FMT == QSC_FMT_NVFP4` branches with the identical `fmaf(dl0 * ds0, (float)id0, fmaf(dl1 * ds1, (float)id1, acc))` tree to `qsc_gemv_spec_2r_impl` (exporting `qsc_gemv_nvfp4_2r_m{2,3,4}_pf`) and `qsc_gemv_coal_m_impl` (exporting `qsc_gemv_nvfp4_m8_coal` and `qsc_gemv_nvfp4_m16_coal`).
   - Export `qsc_moe_w13_nvfp4_o1_16_lpt` (`qsc_moe_w13_o1_16_spec_impl<QSC_FMT_NVFP4, true>`), and align both `qsc_moe_w13_m1_impl<QSC_FMT_NVFP4>` and `qsc_moe_w13_o1_16_spec_impl<QSC_FMT_NVFP4, true>` on `fmaf(dl0 * ds0.x, (float)id0, fmaf(dl1 * ds1.x, (float)id1, acc))`.
2. In `crates/cuda/cu/nemotron_h.cu` and `crates/cuda/src/nemotron_h.rs`:
   - Add `FMT == QSC_FMT_NVFP4` to the `b32` branch of `nt_moe_up_relu2_batch_impl` using `qsc_nvfp4_sub32` + `acc_ref += fmaf(dl0 * ds0.x, (float)id0, dl1 * ds1.x * (float)id1)` (matching `nh_moe_up_relu2_m1_32_impl<QSC_FMT_NVFP4>` bit-for-bit), export `nt_moe_up_relu2_nvfp4_batch`, and dispatch `Canonical::Nvfp4 => "nt_moe_up_relu2_nvfp4_batch"` in `NemotronHCuda::launch_moe_ffn`.
3. In `crates/cuda/cu/flint_ops.cu` and `crates/cuda/src/qsc_cuda.rs`:
   - In `fl_router_topk` (`flint_ops.cu`), keep `if (a.m == 1) a.expert_offsets[ne + 1 + r] = best_e;` intact and add an `else if (wid == 1 && a.m > 1)` LPT descending-count (`cnt >= 4, 3, 2, 1`) active-expert compaction into `a.expert_offsets[ne + 1] = n_act` and `a.expert_offsets[ne + 2 + pos] = ex` (`pos < 128`), matching `q4_router_top8_softmax`.
   - In `QscMoeScratch::allocate`, grow `offsets` to `alloc((n_exp + 2 + 128.max(top_k)) * 4)?;`; in `QscMoeScratch::launch_routed`, pass `if m == 1 { 1 | 0x100 } else if m <= 8 { 1 | 0x200 } else { 1 }`.
   - In `QscMoeExperts::launch_prequant` (`total_pairs <= 128`), add `(self.hidden & 63) == 0 && self.w13_canonical == Canonical::Nvfp4` to `use_w13_16_spec` (`"qsc_moe_w13_nvfp4_o1_16_lpt"`) and `(self.inter & 63) == 0 && self.w2_canonical == Canonical::Nvfp4` to `use_w2_8l_lpt` (`"qsc_moe_w2_nvfp4_o1_8l_lpt"`).
   - In `QscLinear::launch_prequant_w4a4`, wire `Canonical::Nvfp4 if (self.cols & 63) == 0` into `qsc_gemv_nvfp4_m8_coal` / `qsc_gemv_nvfp4_m16_coal` (`5 <= m <= 16`), `qsc_gemv_nvfp4_2r_m{2,3,4}_pf` (`m in 2..=4`), and force `rows_per_cta = 4` (32-lane warp) when `self.canonical == Canonical::Nvfp4`.

- [ ] **Step 4: Verify `0` `ptxas` spills and pass `kernels_smoke`**

Run: `CUDA_VISIBLE_DEVICES="" NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --test kernels_smoke -- --nocapture`
Expected: PASS (`0` stack/spill bytes across `sm_120a`, `sm_86`, `sm_121a`).

- [ ] **Step 5: Commit Task 1**

```bash
git add crates/cuda/cu/qsc_gemv.cu crates/cuda/cu/nemotron_h.cu crates/cuda/cu/flint_ops.cu \
  crates/cuda/src/qsc_cuda.rs crates/cuda/src/nemotron_h.rs \
  crates/cuda/tests/kernels_smoke.rs crates/cuda/tests/qsc_parity.rs
git commit -m "fix,perf(cuda): align NVFP4 M=1..8 dense & MoE FMA accumulation for exact MTP/DFlash verify"
```

---

### Task 2: Wire `DFlashCuda` (`Flint-DFlash2`) into `FlintCuda`, `CudaEngine`, `serve`, and `perf_flint`

**Files:**
- Modify: `crates/cuda/cu/flint_ops.cu`
- Modify: `crates/cuda/src/flint.rs`
- Modify: `crates/cuda/src/engine.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/bin/perf_flint.rs`
- Test: `crates/cuda/tests/kernels_smoke.rs`
- Test: `crates/cli/tests/flint_dflash_cli.rs`

**Interfaces:**
- Consumes Task 1 `NVFP4` `M = 1..8` parity and `crates/cuda/src/dflash.rs` (`DFlashCuda`, `DFlashKvSnapshot`, `discover_dflash_gguf`).
- Produces:
  - `FlintCuda::attach_dflash(&mut self, draft_path: &Path, g_tgt: &Gguf, sc_tgt: &Sidecar) -> Result<()>`
  - `FlintCuda::has_dflash(&self) -> bool`
  - `FlintCuda::verify_batch(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>>` supporting `m in 2..=8`
  - `CudaEngine::attach_dflash` / `CudaEngine::has_dflash` support for `CudaEngine::FlintTp1`
  - `perf_flint` CUDA flags: `--dflash <path>`, `--no-draft`, `--verify-dflash-parity`

- [ ] **Step 1: Write CLI flag & validation tests for `perf_flint --dflash`**

Create `crates/cli/tests/flint_dflash_cli.rs` (unconditional on `--features cuda` / `--features vulkan` so it runs in host CI!) and unit-test `FlintCuda::validate_dflash_cfg` in `crates/cuda/src/flint.rs`:
- `perf_flint --model nonexistent.gguf --dflash` (missing path argument) exits non-zero with `"--dflash requires"`.
- `perf_flint --model nonexistent.gguf --dflash nonexistent_draft.gguf --tp 2` exits non-zero with `"TP=1"`.
- `validate_dflash_cfg(n_embd, n_layer, draft_embd, block_size, &target_layers)` rejects mismatched `n_embd`, `block_size > 8`, or any `tl >= n_layer` with `Err`, and accepts `(2048, 49, 2048, 8, &[6, 16, 27, 37, 47])`.

- [ ] **Step 2: Run the CLI test to verify it fails on `--features cuda`**

Run: `CUDA_VISIBLE_DEVICES="" NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_ARCHS=sm_120a,sm_86 cargo test --release --locked --no-default-features --features cuda -p lunatic-local --test flint_dflash_cli`
Expected: FAIL (`perf_flint` CUDA path does not yet validate `--dflash`).

- [ ] **Step 3: Generalize `fl_attn_decode_gqa8_part` to `m = 1..=8` and implement `FlintCuda` + `DFlashCuda` speculative decoding**

1. In `crates/cuda/cu/flint_ops.cu`:
   - Update `fl_attn_decode_gqa8_part` (`grid = [n_kv, split_k, m]`) to index token `int m_idx = (int)blockIdx.z;` (`if (m_idx >= a.m) { lf_pdl_launch(); return; }`), `uint32_t q_pos = a.frame[0] + (uint32_t)m_idx;`, `a.q + ((int64_t)m_idx * a.n_head + h) * 128 + lane * 4`, and `int64_t pidx = ((int64_t)m_idx * split_k + sk) * a.n_head + h;`.
2. In `crates/cuda/src/flint.rs`:
   - Expand `FlintScratch` argmax buffers (`d_am_vals`, `d_am_idxs`, `d_argmax`) from `4` rows to `8` rows and `graph_verify` / `verify_warmed` from `3` slots (`m = 2..=4`) to `7` slots (`m = 2..=8`), and route `m <= 8 && gqa_rep <= 8` in `launch_trunk_body` through `fl_attn_decode_gqa8_part` (`[nkv as u32, split_k as u32, m as u32]`) + `fl_attn_reduce_sink_q8` (`[nh as u32, m as u32, 1]`).
   - Add `FlintDFlashState { dflash: DFlashCuda, max_b: usize, d_logits: DeviceBuffer, graph_m1_tap: Option<GraphExec>, m1_tap_warmed: bool, graph_verify_tap: [Option<GraphExec>; 7], verify_tap_warmed: [bool; 7], graph_verify_logits: [Option<GraphExec>; 7], verify_logits_warmed: [bool; 7] }` and optional `dflash_snap: Option<(DFlashKvSnapshot, Vec<u8>, u32)>` on `FlintPrefixSlot`.
   - Implement `FlintCuda::attach_dflash(&mut self, draft_path: &Path, g_tgt: &Gguf, sc_tgt: &Sidecar) -> Result<()>`:
     - Require `self.tp_ep.is_none()`; if `self.weights.w_output.is_q6kp()`, reload `w_output` as standard `Q6_K` and clear cached graphs.
     - Open `DFlashCuda::open_from_path`, validate `dflash.cfg.n_embd == self.full_cfg.n_embd as usize`, `dflash.cfg.block_size <= 8`, and all `tl < self.full_cfg.n_layer as usize`.
   - In `launch_trunk_body_inner(m, head, capture_taps)`, when `capture_taps` is true, before layer `il` (`for (il, lw) in self.weights.layers.iter().enumerate()`), pack `self.scratch.d_h` (`is_bf16 = false`) into `dflash.tap_pack_async(&self.kernels, &self.stream, self.scratch.d_h.ptr(), false, m, ti)?` for each matching `ti` in `dflash.cfg.target_layers` (matching `flint_gpu.rs:1316` pre-layer input convention!).
   - Commit prompt taps during `prefill` (saving the final prompt token's tap row for the first `propose_block` and snapshotting `DFlashKvSnapshot` in `save_prefix_ckpt` / restoring in `restore_prefix_or_reset`).
   - In `generate_stream_with_burst`, when `self.dflash.is_some()` and `!env_flag("LUNATIC_NO_DFLASH")`:
     - Run `dflash.ensure_shortlist_tokens_async` + `dflash.propose_block` (`block_size = 8`, clamped to remaining `max_new` and `ctx_cap`, falling back to tapped `M = 1` when `cap == 0`).
     - Verify `[next_tok, d_1, ..., d_k]` (`m = 1 + k <= 8`) in one pass (`FlintHead::VerifyAll` for `T = 0` greedy; `FlintHead::VerifyLogits` into `df.d_logits` + `model::sample::speculative_accept` for `T > 0`), commit only `eff_keep` taps via `dflash.commit_taps_async`, copy row `n_acc` tap to row `0` via `dflash.copy_taps_async` when `bonus` continues to the next `propose_block`, and record `stats.{rounds, drafted, accepted, draft_secs, verify_secs}`.
3. In `crates/cuda/src/engine.rs` and `crates/serve/src/lib.rs`:
   - Add `Self::FlintTp1(r) => { r.attach_dflash(draft_path, g, sc)?; Ok(true) }` to `CudaEngine::attach_dflash` and `Self::FlintTp1(r) => r.has_dflash()` to `CudaEngine::has_dflash`, plus report `+DFlash` in `FlintCuda` / `CudaEngine::backend_summary`.
   - In `crates/serve/src/lib.rs` (`else if is_flint`), auto-discover `cuda::dflash::discover_dflash_gguf(model, draft_path)` when `n_draft > 0 && tp_size == 1` and call `eng.attach_dflash(&df_path, &g_df, &sc_df)` (logging and continuing cleanly on error, matching `Qwen35` and `Inkling`).
4. In `crates/cli/src/bin/perf_flint.rs`:
   - Parse `--dflash <path>`, `--no-draft`, and `--verify-dflash-parity` across both CUDA and Vulkan entrypoints (rejecting missing `--dflash` value or `--dflash` with `--tp > 1`), attach `DFlash` on CUDA (`--dflash` or auto-discovered unless `--no-draft`), print `accepted/drafted` & `tok/s`, and when `--verify-dflash-parity` is passed compare `iters` greedy tokens with `DFlash` enabled against a fresh `--no-draft` greedy baseline token-for-token across 3 diverse prompts (code, JSON, prose), bailing on any mismatch.

- [ ] **Step 4: Run CLI & workspace host tests to verify everything compiles and passes**

Run: `export PATH="/tmp/shaderc2025/usr/bin:$PATH" && CUDA_VISIBLE_DEVICES="" NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo test --release --locked --features vulkan,cuda -p lunatic-local -p cuda -p serve`
Expected: PASS (`0` warnings/errors in modified crates, `flint_dflash_cli` + `kernels_smoke` pass).

- [ ] **Step 5: Commit Task 2**

```bash
git add crates/cuda/cu/flint_ops.cu crates/cuda/src/flint.rs crates/cuda/src/engine.rs \
  crates/serve/src/lib.rs crates/cli/src/bin/perf_flint.rs crates/cli/tests/flint_dflash_cli.rs
git commit -m "feat(cuda,flint): wire block-8 Flint-DFlash2 speculative decoding into FlintCuda, serve & perf_flint"
```

---

### Task 3: Live 600 W `RTX PRO 6000` Silicon Verification, Benchmarks & Memorialization

**Files:**
- Modify: `docs/superpowers/specs/2026-12-21-rtxpro6000-allmodels-benchmarks.md`
- Modify: `docs/BENCHMARKS.md`
- Modify: `README.md`
- Modify: `AGENTS.md`
- Modify: `recipes/hy-mt3-1.8b/hy-mt3-1.8b-rtx3090.md` (or add `recipes/hy-mt3-1.8b/hy-mt3-1.8b-rtxpro6000.md` if appropriate; prefer updating existing docs + `2026-12-21-rtxpro6000-allmodels-benchmarks.md` cleanly)

**Interfaces:**
- Consumes release binaries (`lunatic-local`, `perf_nemotron`, `perf_flint`, `perf_hy`) and test binaries (`qsc_parity`, `kernels_smoke`) built from Tasks 1–2.
- Produces verified 600 W `RTX PRO 6000` logs in `/tmp/rtxpro6000-benchmarks/pass3/logs/` and updated documentation + merged PR on `main`.

- [ ] **Step 1: Build release binaries & GPU parity test binary locally**

Run: `export PATH="/tmp/shaderc2025/usr/bin:$PATH" && NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_ARCHS=sm_120a,sm_86 cargo build --release --locked --features vulkan,cuda --bin lunatic-local --bin perf_nemotron --bin perf_flint --bin perf_hy && NVCC=/usr/local/cuda-13.1/bin/nvcc CUDA_ARCHS=sm_120a,sm_86 cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity --no-run`
Expected: `Finished release` and `OUT_DIR=/tmp/rtxpro6000-benchmarks/pkg bash scripts/package-linux-release.sh "v0.6.0"` succeeds.

- [ ] **Step 2: Rent one verified 600 W `RTX PRO 6000` on Vast.ai (recording pre-existing contract IDs first)**

1. Record `vastai show instances --raw` before renting so pre-existing contracts are explicitly allowlisted as DO-NOT-TOUCH.
2. Search `vastai search offers 'gpu_name=RTX_PRO_6000 num_gpus=1 verified=true inet_down>800 disk_space>=150'` and rent a single 1-GPU instance, verifying `nvidia-smi -q -d POWER,CLOCK,ECC` confirms **`Max Power Limit : 600.00 W`**.

- [ ] **Step 3: Run GPU unit tests, `compute-sanitizer`, and the 3 missing model benchmarks on 600 W `RTX PRO 6000`**

1. Run `qsc_parity` (including `nvfp4_m1_vs_m2_to_m8_bit_exact_dense_and_moe`) + `compute-sanitizer --tool memcheck` & `--tool racecheck` -> require `0 errors, 0 hazards`.
2. **`Nemotron-3.5-Lightning-30B-A3B-NVFP4` (`nvidia/NVIDIA-Nemotron-3-Super` / `Lightning-30B-A3B-GGUF` `NVFP4`)**:
   - Run `perf_nemotron --model ...NVFP4.gguf --ctx 32768 --pp 4096 --n-gen 128 --verify-mtp-parity` -> require **`128/128 × 3` exact MTP parity PASS** and record `pp4096` & `tg128` (`+ MTP` vs `--no-mtp`).
3. **`Flint-v1.1-NVFP4` + `incoai/Flint-DFlash2-GGUF` (`Flint-DFlash2-Q8_0.gguf`)**:
   - Run `perf_flint --model ...Flint-v1.1-NVFP4.gguf --dflash ...Flint-DFlash2-Q8_0.gguf --ctx 32768 --iters 256 --verify-dflash-parity` -> require **`3/3` exact greedy parity PASS** + `compute-sanitizer memcheck` `0 errors`.
   - Benchmark CLI (`code`, `JSON`, `prose`) and HTTP `lunatic-local serve` (`T = 0` greedy + `T = 0.6` sampled + prefix cache TTFT) with auto-discovered `Flint-DFlash2-Q8_0.gguf`.
4. **`Tencent Hy-MT3-1.8B` (`tencent/Hy-MT3-1.8B-GGUF` `Q4_K_M` & `Q8_0`)**:
   - Run `perf_hy --parity`, `--no-burst` `M = 1` decode, `BurstEdit` decode, `--prefill` (`pp512`, `pp2048`, `pp4096`), `--ctx-sweep`, `--niah`, `--prefix-test`, plus live HTTP `/v1/chat/completions` ZH->EN / EN->ZH translation verification.

- [ ] **Step 4: Harvest all logs to `/tmp/rtxpro6000-benchmarks/pass3/logs/` and immediately destroy ONLY the newly rented Vast.ai contract**

Run `scp` to `/tmp/rtxpro6000-benchmarks/pass3/logs/`, run `vastai destroy instance <NEW_CONTRACT_ID>`, and verify via `vastai show instances` that `<NEW_CONTRACT_ID>` is gone and all pre-existing instances remain untouched.

- [ ] **Step 5: Memorialize results in docs, commit, push, open PR, wait for green CI, and squash-merge**

Update `docs/superpowers/specs/2026-12-21-rtxpro6000-allmodels-benchmarks.md`, `docs/BENCHMARKS.md`, `README.md`, `AGENTS.md`, and `recipes/hy-mt3-1.8b/hy-mt3-1.8b-rtx3090.md` with the verified 600 W `RTX PRO 6000` results; run local verification (`git diff --check`, host tests, `package-linux-release.sh "v0.6.0"`); commit, push `feat/rtxpro6000-nvfp4-flint-dflash-hy`, open a PR with `gh pr create`, monitor `gh pr checks --watch` until all checks pass, and squash-merge (`gh pr merge --squash --delete-branch`).
