# GB10 Qwen4 Multi-Quantization Optimization Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable out-of-the-box unified-memory GPU PLE, `Q8P`/`NVFP4` GGUF kernel fast paths, on-GPU `T > 0` GGUF speculative verification (`DFlash-2` + `MTP`), and `NVFP4`/`MXFP8` HF tuning for Qwen4 (`Qwen4-35B-A3B`) on NVIDIA DGX Spark (`GB10`, `sm_121a`), verified with a live multi-quantization benchmark recipe.

**Architecture:** Unify GB10's reclaimable-cache UMA memory budget (`Context::memory_for_slots`) across both HF (`Qwen4Cuda` in `qwen4_runner.rs`) and GGUF (`Qwen4Cuda` in `qwen4.rs`) PLE admission so 20.5B Engram PLE uploads automatically whenever headroom permits. Wire `QscLinear::enable_q8p_screen` (`Q8_0` LM head), `QscLinear::enable_nvfp4_rep_sm120` (`NVFP4` GGUF projections), and position-seeded `ink2_sample_rows_f32` (`T > 0` `M=1`, `MTP`, and `DFlash-2`) into GGUF `Qwen4Cuda`, tune `Sm121a` `shexp_stream` / `MXFP8` MoE on HF `Qwen4Cuda`, and record live `sparky1` benchmarks across HF + GGUF tiers.

**Tech Stack:** Rust (`edition = 2021`), zero-`cuBLAS`/zero-`NCCL` CUDA Driver API (`dlopen("libcuda.so.1")`), `nvcc` `sm_121a` Blackwell PTX/cubin kernels (`crates/cuda`), Hugging Face `hf` CLI.

**Spec:** `docs/superpowers/specs/2026-12-21-gb10-qwen4-multi-quant-design.md`

## Global Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` linkage (`dlopen("libcuda.so.1")` only).
- `0` `ptxas` stack spills on hot decode/verify kernels (`-arch=sm_121a`) and `100%` greedy + seeded (`T=0.6, top_k=20, top_p=0.95`) speculative parity vs `M=1`.
- Preserve `LUNATIC_NO_DEVICE_PLE=1` and `--ple-cpu` (`PleModePref::CpuPread`) opt-outs and fail-closed cgroup/UMA fallback when reclaimable memory headroom is below budget.
- Update `crates/cli/src/catalog.rs` notes alongside runtime capability changes (`AGENTS.md` Catalog & Probe Parity rule).
- Do not regress discrete `sm_120a` / `sm_86` throughput or touch Vulkan/Metal shaders.

## Review Focus

1. **Tight cgroup / low-memory UMA container with auto-enabled integrated device PLE:** When `is_integrated == true` and `available_bytes < ple_bytes + 16 GiB`, `should_upload_device_ple` must still return `false` so integrated hosts never OOM after `device_ple_enabled` defaults on (pinned in Task 1).
2. **GGUF `VramSharded` PLE admission after heavy OS page-cache reads on GB10:** When `cuMemGetInfo` `free_before` is low (`8 GiB`) due to cached GGUF pages while `Context::memory_for_slots()` reports `110 GiB` reclaimable UMA, `effective_auto_ple_free_bytes` must use the `memory_for_slots()` budget on integrated `Sm121a` and keep raw `free_before` on discrete GPUs (pinned in Task 1).
3. **`DFlashCuda` dynamic shortlist row copies when `head.w_output` uses `Q8P` or `NVFP4` MMA repacking:** `Q8P` preserves `head.w_output.codes` row-major layout, whereas `enable_nvfp4_rep_sm120` permutes `head.w_output.codes` into `16×64` MMA tiles; `dflash_needs_unpacked_lm_head` must return `true` for both `is_q6kp()` and `nvfp4_rep_sm120` so `attach_dflash` uploads an unpacked `dflash_w_out` for `df_gather_shortlist_rows` (pinned in Task 2).
4. **GGUF `T > 0` DFlash-2 / MTP early stop (`max_new` or stop sink mid-block) and RNG position alignment:** If `sink` stops or `emitted == max_new` after `k < n_acc` accepted draft tokens, KV/GDN/PLE state and `DFlashCuda` committed taps must advance by `eff_keep = k + 1` (never committing unemitted tail drafts), and `inkling_sample_seed(base_seed, emitted_pos)` must align 1:1 with `M=1` output indices across rounds (pinned in Task 3).
5. **Sampled requests with `temp <= 0.0` or invalid `top_k` (`top_k == 0` vs `top_k > vocab`):** `temp <= 0.0` must stay on the greedy `Q6KP`/`Q8P`/argmax path, while `temp > 0.0` with `top_k == 0` (OpenAI default) or `top_k = 20` (Qwen4 default) must take on-GPU `ink2_sample_rows_f32` without clamping `top_k` to `4` (pinned in Task 3).

---

### Task 1: Out-of-the-Box UMA GPU-Resident 20.5B PLE for HF & GGUF Qwen4

**Files:**
- Modify: `crates/cuda/src/host.rs`
- Modify: `crates/cuda/src/qwen4.rs`
- Test: `crates/cuda/tests/kernels_smoke.rs`
- Test: `crates/cuda/tests/tp2_qwen4_parity.rs`

**Interfaces:**
- Consumes: `Context::memory_for_slots(&self) -> Result<usize>` (`crates/cuda/src/runtime.rs`)
- Produces:
  - `pub fn device_ple_enabled(is_integrated: bool, force_on: bool, force_off: bool) -> bool` (`crates/cuda/src/host.rs`: returns `!force_off`; `is_integrated` and `force_on` retained for signature stability)
  - `pub fn effective_auto_ple_free_bytes(is_integrated_sm121: bool, cu_free_bytes: usize, reclaimable_slot_bytes: Option<usize>) -> usize` (`crates/cuda/src/qwen4.rs`)

- [ ] **Step 1: Write the failing tests in `crates/cuda/tests/kernels_smoke.rs` and `crates/cuda/tests/tp2_qwen4_parity.rs`**

In `crates/cuda/tests/kernels_smoke.rs` (updating `device_ple_gate_and_budget` around line 1909):
```rust
    assert!(cuda::host::device_ple_enabled(false, false, false));
    assert!(!cuda::host::device_ple_enabled(false, false, true));
    assert!(cuda::host::device_ple_enabled(true, false, false));
    assert!(cuda::host::device_ple_enabled(true, true, false));
    assert!(!cuda::host::device_ple_enabled(true, false, true));
    assert!(!cuda::host::device_ple_enabled(true, true, true));
    // Tight UMA container (< ple_bytes + 16 GiB) still rejects upload even with integrated auto-enable:
    let ple_20b_fp8 = 20usize << 30;
    assert!(!cuda::host::should_upload_device_ple(30usize << 30, ple_20b_fp8, 1, 1, cuda::host::device_ple_enabled(true, false, false)));
    assert!(cuda::host::should_upload_device_ple(80usize << 30, ple_20b_fp8, 1, 1, cuda::host::device_ple_enabled(true, false, false)));
```

In `crates/cuda/tests/tp2_qwen4_parity.rs` (inside `auto_vram_ple_tp1_budget_guards_Quant_and_ctx`):
```rust
    use cuda::qwen4::{effective_auto_ple_free_bytes, should_auto_vram_ple_tp1};
    // Integrated GB10 with 8 GiB raw cuMemGetInfo free (102 GiB page cache) but 110 GiB reclaimable UMA:
    let eff_gb10 = effective_auto_ple_free_bytes(true, 8 * GIB, Some(110 * GIB));
    assert_eq!(eff_gb10, 110 * GIB);
    assert!(should_auto_vram_ple_tp1(121 * GIB, eff_gb10, 37 * GIB as u64, 21 * GIB as u64, 32_768));
    // Tight cgroup GB10 container (28 GiB reclaimable < 37 + 21 + KV + 2 GiB):
    let eff_tight = effective_auto_ple_free_bytes(true, 24 * GIB, Some(28 * GIB));
    assert_eq!(eff_tight, 28 * GIB);
    assert!(!should_auto_vram_ple_tp1(121 * GIB, eff_tight, 37 * GIB as u64, 21 * GIB as u64, 32_768));
    // Discrete GPU ignores reclaimable_slot_bytes override and uses raw cuMemGetInfo free:
    assert_eq!(effective_auto_ple_free_bytes(false, 23 * GIB, Some(110 * GIB)), 23 * GIB);
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test kernels_smoke device_ple -- --nocapture && cargo test --release --locked --no-default-features --features cuda -p cuda --test tp2_qwen4_parity auto_vram_ple -- --nocapture`
Expected: FAIL (`effective_auto_ple_free_bytes` unresolved and `device_ple_enabled(true, false, false)` returns `false`).

- [ ] **Step 3: Implement integrated auto-GPU PLE in `crates/cuda/src/host.rs` and `crates/cuda/src/qwen4.rs`**

In `crates/cuda/src/host.rs`:
- Update `pub fn device_ple_enabled(_is_integrated: bool, _force_on: bool, force_off: bool) -> bool { !force_off }`.

In `crates/cuda/src/qwen4.rs`:
- Define `pub fn effective_auto_ple_free_bytes(is_integrated_sm121: bool, cu_free_bytes: usize, reclaimable_slot_bytes: Option<usize>) -> usize` returning `reclaimable_slot_bytes.unwrap_or(cu_free_bytes)` when `is_integrated_sm121` and `cu_free_bytes` otherwise.
- In `Qwen4Cuda::open_on_device` (and single-card `PP=1, TP=1` path in `open_pp_tp` around line 3375), compute `is_int_sm121 = sm == Sm::Sm121a && dev.is_integrated().unwrap_or(false)` and pass `effective_auto_ple_free_bytes(is_int_sm121, free_before, ctx.memory_for_slots().ok())` into `should_auto_vram_ple_tp1` (and the `PP=1, TP=1` `want_dist_vram_ple` budget check in `open_pp_tp`!).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test kernels_smoke -- --nocapture && cargo test --release --locked --no-default-features --features cuda -p cuda --test tp2_qwen4_parity auto_vram_ple -- --nocapture`
Expected: PASS (`0` failures).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/host.rs crates/cuda/src/qwen4.rs crates/cuda/tests/kernels_smoke.rs crates/cuda/tests/tp2_qwen4_parity.rs
git commit -m "perf(cuda,qwen4): auto-enable UMA GPU PLE on GB10 across HF and GGUF"
```

---

### Task 2: GGUF Qwen4 `Q8P` Screened LM Head & Blackwell `NVFP4` Linear Tile Repacking

**Files:**
- Modify: `crates/cuda/src/qwen4.rs`
- Test: `crates/cuda/tests/qsc_parity.rs`

**Interfaces:**
- Consumes: `QscLinear::enable_q8p_screen`, `QscLinear::launch_q8p_screened_argmax`, `QscLinear::enable_nvfp4_rep_sm120` (`crates/cuda/src/qsc_cuda.rs`)
- Produces:
  - `pub fn dflash_needs_unpacked_lm_head(is_q6kp: bool, is_nvfp4_rep: bool) -> bool` (`crates/cuda/src/qwen4.rs`)
  - Automatic `Q8P` screening on `Q8_0` `head.w_output` (and `mtp.w_mtp_output`) when `tail_rows == 1` (`TP=1` & `TP=2`), plus `enable_nvfp4_rep_sm120` across all `Qwen4Weights` `QscLinear` projections on `Sm::has_nvfp4_hw()`.

- [ ] **Step 1: Write the failing unit & GPU parity tests**

In `crates/cuda/src/qwen4.rs` (`mod tests`):
```rust
    #[test]
    fn qwen4_dflash_unpacked_lm_head_guard_covers_q6kp_and_nvfp4_rep_not_q8p() {
        assert!(!super::dflash_needs_unpacked_lm_head(false, false)); // plain or Q8P (codes untouched)
        assert!(super::dflash_needs_unpacked_lm_head(true, false));   // Q6KP splits hi4/lo2
        assert!(super::dflash_needs_unpacked_lm_head(false, true));   // NVFP4 MMA tile repack
    }
```

In `crates/cuda/tests/qsc_parity.rs`, add `qwen4_vocab_shape_q8p_screen_matches_unscreened_argmax`:
- Construct a synthetic `[16384, 2048]` `Canonical::Q8` `QscLinear` (matching Qwen4 `n_embd = 2048`, `rows >= 16384`, `cols % 256 == 0`), run `launch_prequant` (`m = 1`) + host argmax across 8 distinct input vectors, then call `enable_q8p_screen`, run `launch_q8p_screened_argmax` (`m = 1`), and assert `assert!(w.is_q8p())` and exact token ID equality across all 8 inputs AND assert `launch_prequant` (`m = 4`) still matches unscreened logits bit-identically after `enable_q8p_screen`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --lib qwen4_dflash_unpacked_lm_head_guard && cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity qwen4_vocab_shape_q8p_screen`
Expected: FAIL (`dflash_needs_unpacked_lm_head` not found).

- [ ] **Step 3: Implement `Q8P` head screening & `NVFP4` linear repacking in `crates/cuda/src/qwen4.rs`**

In `crates/cuda/src/qwen4.rs`:
- Add `pub fn dflash_needs_unpacked_lm_head(is_q6kp: bool, is_nvfp4_rep: bool) -> bool { is_q6kp || is_nvfp4_rep }`.
- Add `Qwen4Weights::enable_nvfp4_rep_sm120(&mut self, ctx: &Context, kernels: &Kernels, stream: &Stream) -> Result<()>` calling `enable_nvfp4_rep_sm120` on every `QscLinear` in `blocks` (`w_hc_*`, `ple.{w_key, w_val}`, `Gdn.{w_qkvz, w_ba, w_ssm_out}`, `Qsa.{w_q, w_k, w_v, w_attn_out, w_wq_b, w_wk}`, `w_sh_gate`, `w_sh_up`, `w_sh_down`), `head.{w_out_hc_down, w_out_hc_up, w_output}`, and `mtp` projections.
- In `Qwen4Cuda::finish_open` (right after `head.w_output.enable_q6kp_screen`): call `head.w_output.enable_q8p_screen(&ctx, &kernels, &stream)?;`, call `enable_q8p_screen` on `mtp.w_mtp_output` when not already `is_q4kp()`/`is_q6kp()`, and call `weights.enable_nvfp4_rep_sm120(&ctx, &kernels, &stream)?;`. Also update `d_logits` minimal sizing check at line 3734 only where `is_q6kp()` applies (`Q8P` only screens `tail_rows == 1` and still needs `[max_logit_rows, local_vocab]` `d_logits` for `M > 1` verify / `upper_ptr`).
- In `prepare_dflash_rank_state` and `attach_dflash`: replace `head.w_output.is_q6kp()` / `full_wo.is_q6kp()` checks with `dflash_needs_unpacked_lm_head(w.is_q6kp(), w.nvfp4_rep_sm120)` so `DFlashCuda` always receives a row-major `dflash_w_out` when `head.w_output` was tile-repacked.
- In `launch_output_head` (and `mtp` draft argmax at line 7000): when `!head.w_output.is_q6kp() && head.w_output.is_q8p() && tail_rows == 1`, dispatch `head.w_output.launch_q8p_screened_argmax(...)` (with `ep.launch_vocab_argmax_ex` on `TP=2` and direct `self.scratch.d_argmax.ptr()` on `TP=1`, mirroring the `is_q6kp()` branch).

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --lib qwen4_dflash && cargo test --release --locked --no-default-features --features cuda -p cuda --test qsc_parity qwen4_vocab_shape_q8p_screen -- --nocapture`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/qwen4.rs crates/cuda/tests/qsc_parity.rs
git commit -m "perf(cuda,qwen4): enable Q8P LM head screening and NVFP4 GGUF tile repack"
```

---

### Task 3: On-GPU `T > 0` Sampling & Sampled `DFlash-2` / `MTP` Speculative Decoding for GGUF Qwen4

**Files:**
- Modify: `crates/cuda/src/qwen4.rs`
- Modify: `crates/cuda/src/engine.rs`
- Modify: `crates/cli/src/bin/perf_qwen4.rs`
- Test: `crates/cuda/tests/qwen4_kernels.rs`

**Interfaces:**
- Consumes: `ink2_sample_rows_f32` (`crates/cuda/cu/inkling2_mtp.cu`), `Ink2VocabRedArgs` (`crates/cuda/src/params.rs`), `cuda::host::inkling_sample_seed(base_seed: u64, out_idx: usize) -> u64` (`crates/cuda/src/host.rs`)
- Produces:
  - `pub fn can_gpu_row_sample(tp_is_single: bool, pp_stages: usize, cfg: &CudaSampleCfg) -> bool` (`crates/cuda/src/qwen4.rs`: `true` when `tp_is_single && pp_stages == 1 && cfg.temp > 0.0`)
  - `Qwen4Cuda::generate_stream_dflash_sampled(&mut self, prompt: &[u32], max_new: usize, sample: Option<(&CudaSampleCfg, u64)>, sink: &mut dyn FnMut(u32) -> bool) -> Result<CudaSpecStats>`
  - `perf_qwen4 --sampled` CLI flag verifying bit-exact `T=0.6, top_k=20, top_p=0.95` parity between plain `M=1` and `DFlash-2` / `MTP` on GGUF checkpoints.

- [ ] **Step 1: Write the failing unit tests in `crates/cuda/src/qwen4.rs` and `crates/cuda/tests/qwen4_kernels.rs`**

In `crates/cuda/src/qwen4.rs` (`mod tests`):
```rust
    #[test]
    fn qwen4_gpu_row_sample_accepts_default_qwen4_and_openai_sampling_on_tp1() {
        let qwen_def = CudaSampleCfg { temp: 0.6, top_k: 20, top_p: 0.95, min_p: 0.0 };
        let oai_def = CudaSampleCfg { temp: 0.7, top_k: 0, top_p: 0.95, min_p: 0.0 };
        let greedy = CudaSampleCfg { temp: 0.0, top_k: 20, top_p: 0.95, min_p: 0.0 };
        assert!(super::can_gpu_row_sample(true, 1, &qwen_def));
        assert!(super::can_gpu_row_sample(true, 1, &oai_def));
        assert!(!super::can_gpu_row_sample(true, 1, &greedy));
        assert!(!super::can_gpu_row_sample(false, 1, &qwen_def)); // TP=2 uses tp2_sample_topk
        assert!(!super::can_gpu_row_sample(true, 2, &qwen_def));  // PP>1 excluded
    }
```

In `crates/cuda/tests/qwen4_kernels.rs`, add `ink2_sample_rows_f32_multi_row_matches_single_row_position_seeds`:
- Allocate `[8, 4096]` deterministic device logits, draw 8 rows at once (`m = 8`) with `inkling_sample_seed(seed, j)` for `j in 0..8` (`temp = 0.6, top_k = 20, top_p = 0.95` and `temp = 0.8, top_k = 0, top_p = 0.9, min_p = 0.05`), then draw each row individually (`m = 1` at `logits + j * 4096` with `inkling_sample_seed(seed, j)`), and assert all 8 drawn token IDs match 100% identically for both configs.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --lib qwen4_gpu_row_sample && cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_kernels ink2_sample_rows_f32_multi_row`
Expected: FAIL (`can_gpu_row_sample` not defined).

- [ ] **Step 3: Implement position-seeded on-GPU `ink2_sample_rows_f32` for `TP=1` GGUF `M=1`, `MTP`, and `DFlash-2`**

In `crates/cuda/src/qwen4.rs`:
- Add `d_row_sample_temps: DeviceBuffer` (`16 * 16` bytes: `[16][4] f32` `[temp, top_p, min_p, top_k as f32]`) and `d_row_sample_seeds: DeviceBuffer` (`16 * 8` bytes: `[16] u64`) to `Qwen4Scratch`.
- Implement `fn sample_logits_rows_gpu(&self, logits_ptr: u64, out_tok_ptr: u64, m: usize, cfg: &CudaSampleCfg, base_seed: u64, start_out_idx: usize) -> Result<()>` staging `m` rows of `[cfg.temp, cfg.top_p, cfg.min_p, cfg.top_k as f32]` and `crate::host::inkling_sample_seed(base_seed, start_out_idx + j)` and launching `ink2_sample_rows_f32` (`[m as u32, 1, 1], [256, 1, 1]`, `vocab_size = self.weights.local_vocab as i32`, `unpadded_vocab = self.full_cfg.vocab_size as i32`).
- Route `TP=1, PP=1` `T > 0`:
  1. `generate_stream` (`M=1` plain): when `can_gpu_row_sample(self.tp_ep.is_none(), self.pp.pp_stages, sc)`, draw prefill token at `out_idx = 0` and each decode step `k` at `out_idx = k` on GPU via `sample_logits_rows_gpu` (`0` host `logits` readback!).
  2. `generate_stream_mtp_sampled_synced` (`TP=1` MTP): when `self.tp_ep.is_none() && can_gpu_row_sample(true, self.pp.pp_stages, cfg)`, verify `[anchor, d0..]` (`m <= 4`) by computing `[m, vocab]` logits into `d_logits` and running `sample_logits_rows_gpu(..., start_out_idx = emitted)` -> accept prefix where `preds[j] == batch[j + 1]`, emit `bonus = preds[n_acc]`, replay state on partial accept (`eff_keep`), matching `M=1` `out_idx` 1:1.
  3. `verify_dflash_sampled(&mut self, toks: &[u32], pos0: usize, cfg: &CudaSampleCfg, seed: u64, start_out_idx: usize) -> Result<Vec<u32>>` + `generate_stream_dflash_sampled`: run `launch_trunk_body_dflash(m, m, ...)` (using `df.d_logits` + `sample_logits_rows_gpu` into `df.d_argmax`), accept matching drafts `preds[j] == batch[j + 1]`, respect early `sink` stop / `max_new` via `eff_keep = stopped_at.unwrap_or(n_acc + 1)` before `replay_state_accepted` and `commit_taps_async`.

In `crates/cuda/src/engine.rs`:
- In `CudaEngine::generate_stream` (`Self::Qwen4Tp1` arm, line 3608): when `!greedy`, dispatch `runner.generate_stream_dflash_sampled(ids, max_new, sample, &mut wrapped)` if `runner.has_dflash() && runner.dflash_is_synced()`, else `runner.generate_stream_mtp_sampled_synced(...)` if `runner.has_mtp && *n_draft > 0 && can_gpu_row_sample(true, 1, sc)`.

In `crates/cli/src/bin/perf_qwen4.rs`:
- Add `--sampled` flag on `--features cuda`: run `T = 0.6, top_k = 20, top_p = 0.95` (`seed = 7632647173703958409`) across `math`, `python`, and `json` prompts with plain `M=1` vs active `DFlash-2` / `MTP`, printing tok/s, acceptance rate, and asserting `exact == op.len()` when `--parity` is also passed.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --lib qwen4_gpu_row_sample && cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_kernels ink2_sample_rows_f32_multi_row -- --nocapture && cargo check --release --locked --no-default-features --features cuda --bin perf_qwen4`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/qwen4.rs crates/cuda/src/engine.rs crates/cli/src/bin/perf_qwen4.rs crates/cuda/tests/qwen4_kernels.rs
git commit -m "perf(cuda,qwen4): add on-GPU T>0 sampling and DFlash-2/MTP verification for GGUF"
```

---

### Task 4: HF Qwen4 `MXFP8` (`FP8`) & 48-SM Integrated `Sm121a` Overlap Tuning

**Files:**
- Modify: `crates/cuda/src/qwen4_runner.rs`
- Test: `crates/cuda/tests/qwen4_mxfp8.rs`

**Interfaces:**
- Consumes: `ink2_mxfp8_mlp_persistent` (`crates/cuda/cu/inkling2_moe_sm120.cu`), `Kernels::persistent_cta_grid` (`crates/cuda/src/runtime.rs`)
- Produces:
  - `pub fn should_overlap_shexp_aux(is_integrated: bool, m: usize, has_mxfp8_scratch: bool, run_persist_mxfp8: bool, force_on: bool, force_off: bool) -> bool` (`crates/cuda/src/qwen4_runner.rs`)
  - Opt-in / auto-gated `ink2_mxfp8_mlp_persistent` (`m <= 16`, `inter % 32 == 0`, zeroing `expert_offsets[e + 2 .. e + 6]` sync words in `ink2_moe_prep_fused` via bit 4 `is_mxfp8 |= 16`) tested against `ink2_mxfp8_w13_m8 + ink2_mxfp8_w2_m8` on synthetic `MXFP8` toy checkpoints (`qwen4_mxfp8.rs`) and benchmarked on live GB10 in Task 5.

- [ ] **Step 1: Write the failing test in `crates/cuda/tests/qwen4_mxfp8.rs`**

Add a test in `crates/cuda/tests/qwen4_mxfp8.rs`:
- Verify `should_overlap_shexp_aux` disables `shexp_stream` when `run_persist_mxfp8` is active (preventing 2-queue persistent grid-sync starvation) and honors `Q4_SHEXP_AUX` / `Q4_NO_SHEXP_AUX` overrides.
- Run a toy `MXFP8` Qwen4 checkpoint (`toy_ckpt`) at `m = 1` and `m = 8` with `Q4_MXFP8_PERSIST=1` vs `Q4_MXFP8_PERSIST=0` and assert max abs logit diff `< 1e-2` and identical greedy token sequence.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_mxfp8 -- --nocapture`
Expected: FAIL (`should_overlap_shexp_aux` / persistent MXFP8 path not yet wired in `qwen4_runner.rs`).

- [ ] **Step 3: Implement `should_overlap_shexp_aux` and `ink2_mxfp8_mlp_persistent` support in `crates/cuda/src/qwen4_runner.rs`**

In `crates/cuda/src/qwen4_runner.rs`:
- Store `is_integrated: bool` and `mxfp8_persist_ctas: u32` (`kernels.persistent_cta_grid("ink2_mxfp8_mlp_persistent", 128, 3)`) on `Qwen4Cuda`.
- Ensure `scratch.moe_offsets` has `(cfg.num_experts + 8) * 4` bytes so `sync_u32 = expert_offsets + n_experts + 2` (`4` `u32` words) is in-bounds and zeroed by `ink2_moe_prep_fused` (`pf.is_mxfp8 |= 16` when `run_persist_mxfp8`, matching `runner.rs:6495`).
- Add `pub fn should_overlap_shexp_aux(...)` (defaulting `!is_integrated || force_on` when `!force_off && !run_persist_mxfp8 && m <= 16 && !has_mxfp8_scratch`, so 2-queue integrated GB10 avoids fork/join event overhead unless `Q4_SHEXP_AUX=1` wins in Task 5's live A/B, and never deadlocks persistent grid sync).
- When `run_persist_mxfp8` (`is_mxfp8 && use_m8 && m <= 16 && inter % 32 == 0 && self.mxfp8_persist_ctas > 0 && env_flag_default("Q4_MXFP8_PERSIST", !self.is_integrated)` — tuned in Task 5), launch `ink2_mxfp8_mlp_persistent` (`[self.mxfp8_persist_ctas, 1, 1], [128, 1, 1]`).
- Verify `ptxas -v` reports `0` stack spills on `sm_121a`.

- [ ] **Step 4: Run test to verify it passes**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_mxfp8 -- --nocapture`
Expected: PASS (`0` failures).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/qwen4_runner.rs crates/cuda/tests/qwen4_mxfp8.rs
git commit -m "perf(cuda,qwen4): tune integrated Sm121a overlap and persistent MXFP8 MoE"
```

---

### Task 5: Live DGX Spark (`GB10`) Multi-Quantization Sweep, Tuning, Catalog Parity & Recipe

**Files:**
- Modify: `crates/cuda/src/qwen4_runner.rs` *(lock winning `Sm121a` defaults if live A/B flips `Q4_SHEXP_AUX` or `Q4_MXFP8_PERSIST`)*
- Modify: `crates/cli/src/catalog.rs`
- Modify: `AGENTS.md`
- Create: `recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md`

**Interfaces:**
- Consumes: Tasks 1–4 (`lunatic-local`, `perf_qwen4`, `perf_qwen4_cuda`), `/home/eran/.local/bin/hf`
- Produces: Verified GB10 benchmark matrix across HF (`NVFP4`, `FP8/MXFP8` + `DFlash2`) and GGUF (`UD-IQ3_XXS`, `UD-IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0` + `dflash-Qwen4-35B-A3B-Q8_0.gguf`), updated `catalog.rs` notes, and `recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md`.

- [ ] **Step 1: Build release binaries for `sm_121a` and run full CUDA test + `ptxas` spill gate on `sparky1`**

Run:
```bash
cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_qwen4 --bin perf_qwen4_cuda
LUNATIC_REQUIRE_GPU=1 cargo test --release --locked --no-default-features --features cuda -p quant -p gguf -p sidecar -p tokenizer -p model -p serve -p lunatic-local -p cuda -- --test-threads=1
./target/release/lunatic-local probe --ctx 32768
```
Expected: All release tests PASS; `probe` matches `nvidia-dgx-spark` with ~121 GiB unified memory.

- [ ] **Step 2: Download HF (`NVFP4`, `FP8`, `Dflash2`) & GGUF (`UD-IQ3_XXS`, `UD-IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0`, `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`) checkpoints into `./models/` (gitignored / `/tmp` or `~/models`)**

Use `/home/eran/.local/bin/hf download` into `/home/eran/models/` (outside the git repo so working tree stays clean):
- `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`
- `Qwen/Qwen4-35B-A3B-FP8` (Verify exact HF repo ID via `hf` search first if needed)
- `unsloth/Qwen4-35B-A3B-GGUF`: `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf`, `UD-IQ3_XXS`, `UD-IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0`

- [ ] **Step 3: Run live GB10 parity & A/B optimization benchmarks across all downloaded tiers**

For HF `NVFP4` and `FP8` (`MXFP8`):
- Confirm `dev_ple=true` automatically with zero env flags.
- Run `--verify-parity` (greedy `3/3`) and `--verify-sampled` (`T=0.6` `3/3`).
- A/B test `Q4_SHEXP_AUX=0` vs `1` and (on `FP8`) `Q4_MXFP8_PERSIST=0` vs `1`; lock the faster default for `Sm::Sm121a` in `qwen4_runner.rs` if different and re-verify parity.
- Measure `pp4096`, `c=1` (`T=0` & `T=0.6` across JSON / code / prose + plain `M=1`), and `lunatic-local serve --slots 16 --ctx 4096` concurrent SSE throughput.

For GGUF `UD-IQ3_XXS`, `UD-IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0` (+ `dflash-Qwen4-35B-A3B-Q8_0.gguf`):
- Confirm `VramSharded` GPU PLE activates automatically on GB10 (`lunatic-local info` & startup summary) even with populated OS file cache, and verify `Q6KP` (`Q6_K`) / `Q8P` (`Q8_0` — A/B vs `LUNATIC_NO_Q8P=1`) speedup.
- Run `perf_qwen4 --parity`, `perf_qwen4 --parity --sampled` (`T=0.6` exactness!), `perf_qwen4 --pp 4096`, and `perf_qwen4 --gen 256` (`T=0` & `T=0.6` across math / python / JSON / prose + plain `M=1`).
- Verify live HTTP `/v1/chat/completions` (`T=0` & `T=0.6`, `"prediction"` `BurstEdit`, and 2-turn prefix cache) on `lunatic-local serve`.

- [ ] **Step 4: Update `crates/cli/src/catalog.rs`, `AGENTS.md`, and write `recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md`**

- Update `qwen4-35b-a3b` quantization notes in `crates/cli/src/catalog.rs` (`NVFP4`, `MXFP8`, `Q6_K`, `Q8_0`) to reflect auto GPU 20.5B PLE on DGX Spark (`GB10`) & 96 GB Blackwell and CUDA `Q6KP`/`Q8P` screened LM heads.
- Write `recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md` with exact commands, memory footprints, `T=0` / `T=0.6` throughput table across all tested quantizations, batching numbers, and when to choose each quantization on 128 GB GB10.
- Add a one-line cross-reference in `AGENTS.md` under Step 2 (`Qwen4` PLE / GB10 note).
- Run `cargo test --release --locked --no-default-features --features cuda -p lunatic-local` to verify catalog/probe/budget tests pass.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/qwen4_runner.rs crates/cli/src/catalog.rs AGENTS.md recipes/qwen4-35b-a3b/qwen4-35b-a3b-dgx-spark.md
git commit -m "docs,perf(gb10,qwen4): add DGX Spark multi-quantization benchmarks, tuning & catalog updates"
```
