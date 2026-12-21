# Meta Muse Glimmer 1.5 30B (`muse-glimmer`) Native `RTX PRO 6000` (`sm_120a`) CUDA Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, verify, and tune a native zero-`cuBLAS` Blackwell `sm_120a` CUDA inference engine and block-16 `DFlash-2` speculative decoder for Meta Muse Glimmer 1.5 30B (`Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` and all 23 `.qsc` formats) that beats Meta's `muse-inference` (`cuda-nvfp4-text` + Helion + DFlash-2) head-to-head across prefill, decode, TTFT, and end-to-end tasks on `NVIDIA RTX PRO 6000` (`96 GB`).

**Architecture:** Extend `QscLinear` with `4`-row `L2::evict_first` `M = 1` NVFP4 GEMV, Swap-AB `BM = 16, BN = 64` `IMMA.16832` (`5 <= M <= 16`) verify/drafter kernels, and caller-scoped `sm_120a` `OMMA.SF.16864` W4A4 FFN prefill (keeping attention and `lm_head` on lossless W4A8/W4A16 per Meta's QAT recipe); implement fused Glimmer kernels (`glimmer_ops.cu`), `GlimmerCuda` (`glimmer.rs`), and non-causal block-16 `GlimmerDFlash2Cuda` (`glimmer_dflash2.rs`) with `16:1` GQA Tensor-Core attention, hybrid FP16 SWA-2048 / `Q8_0` Global NoPE KV, `gpu_kv_tokens`-guarded SWA `PrefixSlot`s, and `SuffixHashTable`/`BurstEdit`; wire `CudaGraph::Glimmer` + Glimmer 1.5 recipient reasoning into `serve`/`cli` and benchmark head-to-head against `muse-inference` on a dedicated rented Vast.ai `RTX PRO 6000`.

**Tech Stack:** Rust (`crates/cuda`, `crates/model`, `crates/serve`, `crates/cli`), CUDA C++17 (`nvcc 13+`, `CUDA_ARCHS=sm_120a,sm_86`, PTX `mxf4nvf4.block_scale` / `mma.sync.m16n8k32.s32.s8.s8.s32` / `mma.sync.m16n8k16.f32.bf16.bf16.f32`), `compute-sanitizer`, `vastai` CLI.

**Spec:** `docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-cuda-design.md`

## Global Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` linkage (`dlopen("libcuda.so.1")` only; compatible with Linux runtime hosts running `glibc >= 2.35`, requiring no symbol newer than `GLIBC_2.35`).
- `CUDA_ARCHS=sm_120a,sm_86` (plus `sm_121a` `#if LF_ARCH` portability) compiles cleanly with **`0` stack frame, `0` spill stores, `0` spill loads** (`STACK:0, LOCAL:0` under `ptxas -v`) across `glimmer_ops.cu`, `qsc_gemm_imma.cu`, and `qsc_gemv.cu`, and **`0` `compute-sanitizer` `memcheck`/`racecheck` errors**.
- Deterministic `temperature = 0` execution: zero `atomicAdd` reductions on Split-K or prefill GEMMs, and deterministic lowest-token-ID tie-breaking on softcapped argmax.
- Unified VRAM placement: reuse `MemBuffer::upload_host_mapped_or_device` (`total_vram >= 40 GiB && free_vram >= embed_bytes + 24 GiB`, honoring engine-wide `INK_DEVICE_EMBED`/`INK_HOST_EMBED`) and `4` `PrefixSlot`s (`~203.5 MiB` each) when `total_vram >= 40 GiB && free_vram >= 4 GiB` (else `2`, or `0` if `< 1 GiB`).
- Never touch, stop, or modify any pre-existing Vast.ai instance on the account; snapshot existing IDs before renting **1** dedicated `RTX PRO 6000` (`--label lunatic-glimmer-rtxpro6000-bench`) and destroy **only** that exact contract ID immediately after retrieving logs.
- Local builds must use `CARGO_PROFILE_DEV_DEBUG=0` to keep `/mnt/work` (`37 GiB` free) clean.

## Review Focus

- **`NVFP4` `.scale` folding in CPU oracles (`GlimmerCpu` / `dequant_gguf_row`) and merged-vs-split `QscLinear` projections:** Forgetting `blk.l.*.scale` (`~7.5e-5`) scales activations by `2688×` per layer, while merging sibling tensors whose `.scale` scalars differ corrupts outputs — pin both shared-scale merged `[q;k;v;gate]`/`[gate;up]` and distinct-scale split `NVFP4` fixtures against `GlimmerCpu` (Task 1 & Task 2).
- **SWA-2048 ring wrap (`pos > 2048`) and `gpu_kv_tokens` Global-KV `PrefixSlot` invalidation across interleaved conversations (`A → B → A`):** Restoring conversation A's SWA ring after divergent conversation B overwrote Global NoPE KV `[pos_div..)` would mix A's local KV with B's global KV unless `gpu_kv_tokens[..l] == slot.tokens[..l]` rejects the stale slot — pin both `pos > 2048` wrap restore and `A → B → A` invalidation vs cold evaluation (Task 2).
- **Non-causal Block-16 DFlash-2 zero-based indexing (`0..=15`) & partial-acceptance KV/tap rollback:** Row `0` is raw unnormalized `token_embd[anchor]`, rows `1..=15` are masked slots (`MASK = 201818`), and rejecting at `n_acc < n_draft` must advance target `pos` and DFlash-2 committed taps by `1 + n_acc` so unaccepted tail slots (`1 + n_acc .. M_verify`) are overwritten cleanly on the next step — pin `0`-accept, partial-accept, and full-`15`-accept greedy `DFlash-2 == M=1` and `SuffixHashTable == M=1` equivalence (Task 3).
- **Point-mass `q(x) = 1[x == d_k]` `T > 0` rejection sampling boundary cases (`p_target(d_k) == 1.0` or `0.0`):** When `top_k = 1` / `min_p` collapses `p_target(d_k)` to `1.0`, `u < 1.0` always accepts and residual division-by-zero must never occur; when `d_k` is filtered out (`p_target(d_k) == 0.0`), it rejects cleanly and samples from `p_target` — pin boundary cases + empirical chi-square distribution parity against plain `M = 1` sampling (Task 3).
- **Glimmer 1.5 multi-recipient streaming BPE chunk boundaries (`to=self`, `to=commentary`, `to=user`, `<|message|>`, `<|eom|>`, `<|eot|>`):** Recipient headers arrive split across multiple tokens during SSE streaming; header buffering until `<|message|>` must never leak `" to=self"` / `" to=user"` into visible text or drop `to=commentary` segments — pin multi-token streaming & buffered turns containing `self` + `commentary` + `user` (Task 4).

---

### Task 1: Shared `QscLinear` NVFP4 Upgrades (`m1_4row`, `m8`/`m16` Swap-AB `IMMA.16832`, Scoped `W4A4`) & NVFP4 CPU Oracle `.scale` Fix (Milestone M1)

**Files:**
- Modify: `crates/model/src/flint.rs`
- Modify: `crates/model/src/glimmer_vk.rs`
- Modify: `crates/cuda/cu/qsc_gemv.cu`
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu`
- Modify: `crates/cuda/src/qsc_cuda.rs`
- Test: `crates/cuda/tests/qsc_parity.rs`

**Interfaces:**
- Produces:
  - `model::flint::dequant_gguf_row` and `model::glimmer_vk::GlimmerCpu::step` applying optional F32 `<prefix>.scale` (`read_weight_scale_scalar`).
  - CUDA kernels:
    - `qsc_gemv_nvfp4_m1_4row` (`4` rows/warp, `16` rows/CTA, `L2::evict_first` on `sm_120a`)
    - `qsc_gemm_imma32_nvfp4_m8` (`5 <= M <= 8`, `BN = 64, BK = 64`)
    - `qsc_gemm_imma32_{nvfp4,q4k,q8,iq4xs}_m16` (`9 <= M <= 16`, `BM = 16, BN = 64, BK = 64`, `0x4B400000` magic seed, deterministic `split_k = 1`)
  - `QscLinear::launch_prequant_w4a4(&self, kernels: &Kernels, stream: &Stream, x_bf16_ptr: u64, x_q8_ptr: u64, x_ds_ptr: u64, out_ptr: u64, m: usize, mode: i32, softcap: f32, unpadded_n: usize, allow_w4a4_sm120: bool, splitk_scratch: Option<(u64, usize)>) -> Result<()>` (routes `M > 16` `Canonical::Nvfp4` to `qsc_gemm_nvfp4_sm120_128x128` when `allow_w4a4_sm120 && kernels.sm.has_nvfp4_hw()`, while `allow_w4a4_sm120 = false` keeps lossless `IMMA.16832` / `HMMA.16816`).

- [ ] **Step 1: Write failing `NVFP4` `.scale` CPU-oracle test and `QscLinear` `M ∈ {1, 8, 16, 128}` (`m1_4row`, `m8`, `m16`, `allow_w4a4_sm120`) parity & cubin-symbol tests in `crates/cuda/tests/qsc_parity.rs`**

Assert `qsc_gemv_nvfp4_m1_4row`, `qsc_gemm_imma32_nvfp4_m8`, and `qsc_gemm_imma32_{nvfp4,q4k,q8,iq4xs}_m16` exist in every target cubin table; test `[1536, 2048]` `NVFP4` (with non-unit `scalar_scale = Some(7.52e-5)`) + `Q4_K`/`Q8`/`IQ4_XS` across `M ∈ {1, 6, 8, 9, 15, 16, 128}` against `gemv_ref_f32 * scale` (both `allow_w4a4_sm120 = false` and `true`); and test `dequant_gguf_row` with `token_embd.scale = 2.5e-4`.

- [ ] **Step 2: Run test to verify RED**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features --features cuda -p cuda --test qsc_parity nvfp4_m16`
Expected: FAIL (`launch_prequant_w4a4` / `m16` cubin symbols missing).

- [ ] **Step 3: Implement `.scale` folding in `flint.rs`/`glimmer_vk.rs`, new `m1_4row` & `m8`/`m16` kernels in `qsc_gemv.cu`/`qsc_gemm_imma.cu`, and `launch_prequant_w4a4` dispatch in `qsc_cuda.rs`**

In `qsc_gemm_imma.cu`, parameterize Swap-AB small-batch verify as `qsc_gemm_imma32_smallm_impl<FMT, MAX_M>` (`MAX_M ∈ {8, 16}`, `s_w[64][80]`, `s_x[MAX_M][80]`, issuing one `m16n8k32` for `MAX_M = 8` and two `m16n8k32` across `n = 0..7, 8..15` for `MAX_M = 16`). Verify `ptxas -v` on `sm_120a` and `sm_86` shows `0` stack/spill bytes.

- [ ] **Step 4: Run M1 unit, cubin, `ptxas -v`, and existing `QscLinear` consumer suites to verify GREEN**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features --features cuda -p model -p cuda --test qsc_parity --test all_models_23_quants --test tp2_flint_parity --test nemotron_cuda_parity`
Expected: PASS (with `0` spills on `sm_120a` and `sm_86`).

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/flint.rs crates/model/src/glimmer_vk.rs crates/cuda/cu/qsc_gemv.cu crates/cuda/cu/qsc_gemm_imma.cu crates/cuda/src/qsc_cuda.rs crates/cuda/tests/qsc_parity.rs
git commit -m "perf(cuda,model): add NVFP4 4-row M=1, M=8/16 Swap-AB IMMA32, scoped W4A4 & GGUF .scale CPU oracle"
```

---

### Task 2: `GlimmerCuda` Trunk Engine, Tensor-Core GQA-16 Attention, Hybrid SWA/Global KV & `gpu_kv_tokens`-Guarded `PrefixSlot`s (Milestone M2)

**Files:**
- Create: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/params.rs`
- Create: `crates/cuda/src/glimmer.rs`
- Modify: `crates/cuda/src/lib.rs`
- Create: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Consumes: `model::glimmer_vk::{GlimmerConfig, GlimmerCpu}`, `QscLinear::{upload_full, upload_merged_rows, launch_prequant, launch_prequant_w4a4}`, `MemBuffer::upload_host_mapped_or_device`.
- Produces:
  - `cuda::params::{GlimmerElemArgs, GlimmerAttnArgs, GlimmerHeadArgs}` (`#[repr(C)]` matching `static_assert` in `glimmer_ops.cu`).
  - `cuda::glimmer::GlimmerCuda` with:
    - `open_default(g: &Gguf, sc: &Sidecar, ctx_len: usize, chunk: usize, kv_bf16: bool, draft_gguf: Option<(&Gguf, &Sidecar)>, n_draft: usize, device_ordinal: Option<usize>) -> Result<Self>`
    - `reset(&mut self) -> Result<()>`, `pos(&self) -> usize`, `ctx_cap(&self) -> usize`, `kv_q8(&self) -> bool`, `has_draft(&self) -> bool`, `backend_summary(&self) -> String`, `device_name(&self) -> String`, `vram_used_bytes(&self) -> usize`, `last_prefix_hit(&self) -> usize`
    - `prime_prefix(&mut self, prefix: &[u32]) -> Result<usize>`
    - `restore_prefix_or_reset(&mut self, prompt: &[u32]) -> Result<usize>`
    - `prefill(&mut self, prompt: &[u32]) -> Result<u32>`
    - `step_m1(&mut self, tok: u32, pos: usize) -> Result<u32>`
    - `step_logits(&mut self, tok: u32, pos: usize) -> Result<(u32, Vec<f32>)>`
    - `verify_batch_greedy(&mut self, toks: &[u32], pos0: usize) -> Result<Vec<u32>>` (`1 <= toks.len() <= 16`)
    - `eval_logits(&mut self, ids: &[u32]) -> Result<(Vec<f32>, usize)>`
    - `generate_stream(&mut self, prompt: &[u32], max_new: usize, sample: Option<(&CudaSampleCfg, u64)>, sink: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, CudaSpecStats)>`

- [ ] **Step 1: Write failing `GlimmerCuda` cubin, `NVFP4` (merged & split `.scale`) / `Q4_K` CPU-oracle parity, `M = 16` verify, `pos > 2048` SWA ring-wrap, and interleaved `A → B → A` `PrefixSlot` invalidation tests in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Build synthetic `muse-glimmer` GGUF + `.qsc` fixtures (`n_layer = 8` `[SWA, SWA, SWA, Global] × 2` and `52`-layer smoke, `H = 256`, `FFN = 512`, `nh = 32, nkv = 2, hd = 128`, `n_swa = 64`, `logit_scale = 0.19611613`, `final_logit_softcapping = 20.0`, including dummy `ffn_*.input_scale` tensors) for both shared-scale merged `NVFP4`, distinct-scale split `NVFP4`, and `Q4_K`. Assert:
1. All `gl_*` kernel names are embedded in `sm_120a` and `sm_86` cubins.
2. `step_logits` (`M = 1`), `verify_batch_greedy` (`M = 16`, `16/16` exact argmax match vs sequential `step_m1`), and `prefill` (`M = 96 > n_swa`) match `GlimmerCpu` F32 oracle (`kv_bf16 = true` `< 5e-2`, `kv_q8 = default` `< 8e-2`, 100% top-1 argmax match).
3. Multi-turn `PrefixSlot` hit past SWA wrap (`pos > n_swa`) matches cold `eval_logits` (`< 1e-4`), AND interleaved divergent conversation `A (len 80) → B (diverges at tok 16, len 80) → A_cont (len 96)` invalidates A's stale global-KV slot and matches cold `eval_logits(A_cont)` (`< 1e-4`).

- [ ] **Step 2: Run test to verify RED**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity`
Expected: FAIL (`cuda::glimmer` undefined).

- [ ] **Step 3: Implement `crates/cuda/cu/glimmer_ops.cu`, `crates/cuda/src/params.rs`, and `crates/cuda/src/glimmer.rs`**

Implement the 7 trunk kernels specified in Spec Section 5.3 (`gl_embed_unweighted_rmsnorm_prenorm_q8`, `gl_postnorm_res_tap_prenorm_q8` capturing `target_layers = [2, 14, 26, 38, 50]` after FFN of `l + 1 == tl`, `gl_qk_norm_rope_kv` with normal interleaved RoPE on SWA layers + FP16 SWA ring / `Q8_0` or FP16 Global NoPE KV, `gl_attn_gqa16_tc_part` + `gl_attn_reduce_gate_q8` with `HMMA.16816` `16:1` GQA and inline `sigmoid(gate)`, `gl_attn_prefill_tc` FA2 with inline `sigmoid(gate)`, `gl_swiglu_q8`, and `gl_logit_softcap_argmax`). Capture CUDA Graphs for `M = 1` decode and `M ∈ {8, 16}` verify; route FFN (`M > 16`) via `launch_prequant_w4a4(..., true, splitk)` and Attention/`lm_head` via `launch_prequant_w4a4(..., false, splitk)`; enforce `gpu_kv_tokens[..l] == slot.tokens[..l]` in `restore_prefix_or_reset`.

- [ ] **Step 4: Run `ptxas -v` spill check and `glimmer_cuda_parity` tests to verify GREEN**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity`
Expected: PASS (`0` stack/spill bytes on `sm_120a` and `sm_86`).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/src/params.rs crates/cuda/src/glimmer.rs crates/cuda/src/lib.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "feat(cuda): add GlimmerCuda trunk engine, TC GQA-16 gated attention, hybrid KV & PrefixSlots"
```

---

### Task 3: Native CUDA Block-16 `GlimmerDFlash2Cuda`, `SuffixHashTable`/`BurstEdit` & Exact `T >= 0` Speculation (Milestone M3)

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/params.rs`
- Create: `crates/cuda/src/glimmer_dflash2.rs`
- Modify: `crates/cuda/src/glimmer.rs`
- Modify: `crates/cuda/src/lib.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Consumes: Task 1 `m16` Swap-AB `QscLinear` kernels, Task 2 `GlimmerCuda` (`d_taps_bf16 [max_rows, 5 * H]`, target `embed_w`, target `w_output.{codes, params, tensor_scale}`, `logit_scale`, `final_logit_softcapping`), `model::suffix::SuffixHashTable`.
- Produces:
  - `cuda::glimmer_dflash2::{GlimmerDFlash2Config, GlimmerDFlash2Cuda, discover_glimmer_dflash2(model_path: &Path, explicit_draft: Option<&Path>) -> Option<PathBuf>}`:
    - `open(dg: &Gguf, dsc: &Sidecar, g_tgt: &Gguf, ctx: &Context, stream: &Stream, kernels: &Kernels, target_embed: &MemBuffer, target_w_out: &QscLinear, logit_scale: f32, softcap: f32, max_commit: usize) -> Result<Self>`
    - `reset(&mut self, stream: &Stream) -> Result<()>`
    - `observe_tokens(&mut self, stream: &Stream, target_w_out: &QscLinear, toks: &[u32]) -> Result<()>` (updates `4,096`-row dynamic `.qsc` shortlist ring via `copy_dtod_async` from `target_w_out`)
    - `commit_taps(&mut self, kernels: &Kernels, stream: &Stream, taps_bf16_ptr: u64, count: usize, start_pos: usize) -> Result<()>` (CUDA-graphed for `count ∈ 1..=16`, chunked for prefill)
    - `propose_block(&mut self, kernels: &Kernels, stream: &Stream, anchor: u32, pos: usize, n_draft: usize, out_block: &mut Vec<u32>) -> Result<()>` (writes `1 + n_draft <= 16` tokens: `out_block[0] = anchor`, `out_block[1..=n_draft]` = proposals)
  - `GlimmerCuda::chat_stream_with_prediction(&mut self, prompt: &[u32], max_new: usize, sample: Option<(&CudaSampleCfg, u64)>, prediction_tokens: Option<&[u32]>, shadow_views: &[Vec<u32>], sink: &mut dyn FnMut(u32) -> bool) -> Result<(Vec<u32>, CudaSpecStats)>` (with `set_n_draft(&mut self, n_draft: usize)` defaulting provisionally to `15`, `PrefixSlot` snapshotting DFlash-2's `5 * 2048 * 8 * 128 * 2 * 2` K+V rings alongside target SWA, `SuffixHashTable`/`prediction` 16-row bypass, and exact point-mass `q(x) = 1[x == d_k]` `T > 0` rejection sampling).

- [ ] **Step 1: Write failing `GlimmerDFlash2Cuda` non-causal block-16, partial-rollback, `SuffixHashTable`/`prediction`, `PrefixSlot`+DFlash-2, and `T > 0` point-mass rejection-sampling tests in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add a synthetic `general.architecture = "dflash"` `NVFP4` GGUF (`5` layers, `block_size = 16`, `dflash.attention.causal = false`, `target_layers = [2, 14, 26, 38, 50]` / `[1, 3, 5, 7, 8]` for 8-layer toy, `mask_token_id`, `selector_{hidden,predecessor,successor}.weight`). Assert:
1. Greedy (`T = 0`) generation with `GlimmerDFlash2Cuda` (`n_draft = 15` and `n_draft = 7`) produces **bit-exact identical token IDs** to plain `M = 1` `GlimmerCuda` across 48 generated tokens (exercising `0`-accept, partial `1..14`-accept, and multi-turn `PrefixSlot` restore with DFlash-2 active).
2. `prediction_tokens` (`BurstEdit`) matching a 20-token span achieves `accepted >= 14` in one `M = 16` verify round with bit-exact `M = 1` token parity and warm DFlash-2 continuation after the span ends.
3. Point-mass `T > 0` rejection sampler unit check: handles `p_target(d_k) == 1.0` (`top_k = 1`, zero NaN/div-by-zero), `p_target(d_k) == 0.0` (`top_k` excludes `d_k`, 100% reject), and matches `p_target` empirical frequencies over 4,000 draws within `< 0.025` max TV distance across distinct `d_k`.

- [ ] **Step 2: Run test to verify RED**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity dflash2`
Expected: FAIL (`glimmer_dflash2` undefined).

- [ ] **Step 3: Implement DFlash-2 kernels in `glimmer_ops.cu`, `crates/cuda/src/glimmer_dflash2.rs`, and speculative `chat_stream_with_prediction` in `crates/cuda/src/glimmer.rs`**

Implement `gl_df2_init_block`, `gl_df2_dyn_conv2_q8`, `gl_df2_kv_commit` (normal interleaved RoPE `theta = 500_000.0`), `gl_df2_attn_prep_noncausal` (attending to `[max(0, pos - win)..pos)` ring keys ∪ all `16` noise keys `0..=15`), `gl_df2_topk16_softcap`, and `gl_df2_selector_walk`; fuse `[attn_q; attn_k; attn_v]`, `[attn_k; attn_v]`, and `[ffn_gate; ffn_up]` when `.scale` matches; include DFlash-2 K+V rings in `PrefixSlot` `DtoD` snapshots; implement exact point-mass `q(x) = 1[x == d_k]` `T > 0` rejection/residual sampling.

- [ ] **Step 4: Run `ptxas -v` spill check and `glimmer_cuda_parity` tests to verify GREEN**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity`
Expected: PASS (`0` stack/spill bytes on `sm_120a` and `sm_86`).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/src/params.rs crates/cuda/src/glimmer_dflash2.rs crates/cuda/src/glimmer.rs crates/cuda/src/lib.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "feat(cuda): add non-causal block-16 GlimmerDFlash2Cuda, BurstEdit & exact T>0 speculation"
```

---

### Task 4: `serve`, CLI, `perf_glimmer` CUDA Mode, Glimmer 1.5 Recipient Reasoning Protocol, `catalog` & `probe` Integration (Milestone M4)

**Files:**
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/serve/src/http.rs`
- Test: `crates/serve/tests/pure.rs`
- Modify: `crates/cli/Cargo.toml`
- Modify: `crates/cli/src/bin/perf_glimmer.rs`
- Modify: `crates/cli/src/budget.rs`
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`
- Modify: `crates/cli/src/lib.rs`

**Interfaces:**
- Consumes: `cuda::GlimmerCuda`, `cuda::glimmer_dflash2::discover_glimmer_dflash2`, `model::glimmer_vk::{GlimmerConfig, GlimmerCpu}`.
- Produces:
  - `serve::CudaGraph::Glimmer(Box<cuda::GlimmerCuda>)` opened in `Engine::open` when `arch == "muse-glimmer"` under `#[cfg(feature = "cuda")]` (`tp_size == 1`, `vision: None`, auto-building `<model>.qsc` and `<dflash>.qsc`, `extra_stops` = `[<|eot|>]` in recipient-reasoning mode or `[<|eot|>, <|eom|>]` in direct `"none"` mode).
  - `Engine::render_chat_glimmer_effort(system: Option<&str>, messages: &[(String, String)], reasoning_effort: Option<&str>) -> String` + streaming/buffered Glimmer recipient parser (`GlimmerStreamParser`):
    - `None` / `Some("none" | "off" | "0" | "0.0")` → delegates to existing `Engine::render_chat_glimmer` (`to=user<|message|>`, `0` thinking overhead, preserving `glimmer_direct_chat_delimiters`).
    - `Some("low" | "medium" | "high" | "xhigh" | "max")` → `Reasoning strength: 8 | 32 | 256 | 512.`, `# Valid recipients: "self", "commentary", "user".`, `<|start|>assistant`; `GlimmerStreamParser` buffers `<|start|>assistant to=<recipient><|message|>` across arbitrary token boundaries, routing `recipient == "self"` to `reasoning_content` (`thinking` / `reasoning`) and `recipient == "commentary" | "user"` (or unknown fallback) to visible `content` (inserting `\n\n` if `commentary` precedes `user`, continuing across `<|eom|>`, and terminating on `<|eot|>` / `<|end_of_text|>`).
  - `perf_glimmer` compiling under both `--features cuda` (driving `cuda::GlimmerCuda`, adding `--context-sweep 128,512,2048,8192,32768,131072`, `--kv-bf16`, `--n-draft`) and `--features vulkan`.
  - `budget.rs`, `catalog.rs` (adding `NVFP4` `15.24 GiB` on `["nvidia-blackwell", "nvidia-dgx-spark"]` + CUDA targets on `Q4_K`/`IQ4_XS`/`Q8_0`), and `probe.rs` updated in lockstep.

- [ ] **Step 1: Write failing Glimmer recipient-protocol streaming/buffered tests in `crates/serve/tests/pure.rs` and `budget` / `catalog` / `probe` tests in `crates/cli/src/{budget.rs, probe.rs}`**

Test:
1. `Engine::render_chat_glimmer_effort(..., Some("none"))` equals `Engine::render_chat_glimmer(...)`, while `Some("low" | "medium" | "high" | "xhigh")` emits `Reasoning strength: 8 | 32 | 256 | 512.`, `# Valid recipients: "self", "commentary", "user".`, and ends with `<|start|>assistant`.
2. `GlimmerStreamParser` fed character-by-character and multi-token chunks across `" to=self<|message|>plan step<|eom|><|start|>assistant to=commentary<|message|>checking<|eom|><|start|>assistant to=user<|message|>done"` emits `reasoning = "plan step"` and `content = "checking\n\ndone"` with zero leaked header text.
3. `probe` on a mocked `96 GiB` `nvidia-blackwell` (`RTX PRO 6000`) host lists `muse-glimmer-1.5-30b` `NVFP4` as runnable and recommended, while keeping `glimmer_mac_fit_and_window` green.
4. `budget::Hparams::from_model` on a `muse-glimmer` GGUF counts only the 13 global layers (`[3, 7, ..., 51]`) as context-scaling `full_attn` layers (plus fixed SWA-2048 ring), not all 52 layers.

- [ ] **Step 2: Run tests to verify RED**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features -p serve -p lunatic-local`
Expected: FAIL (`render_chat_glimmer_effort` / `GlimmerStreamParser` / Blackwell Glimmer `NVFP4` catalog entry missing).

- [ ] **Step 3: Implement `CudaGraph::Glimmer` & `GlimmerStreamParser` in `crates/serve`, and `perf_glimmer` CUDA + `budget`/`catalog`/`probe` updates in `crates/cli`**

Wire `CudaGraph::Glimmer` across `Engine` (`is_glimmer`, `model_dialect`, `has_draft`, `prime_prefix`, `eval_logits`, `generate`, `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decisions`, `/v1/systemone`). Drop `required-features = ["vulkan"]` on `perf_glimmer` in `crates/cli/Cargo.toml` and dispatch `#[cfg(feature = "cuda")]` vs `#[cfg(all(feature = "vulkan", not(target_os = "macos")))]`.

- [ ] **Step 4: Verify both `--features cuda` and default `--features vulkan` workspace builds & tests pass**

Run:
- `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features --features cuda -p tokenizer -p quant -p gguf -p sidecar -p model -p serve -p lunatic-local -p cuda`
- `CARGO_PROFILE_DEV_DEBUG=0 cargo check --workspace --tests --locked`
Expected: PASS on both feature configurations.

- [ ] **Step 5: Commit**

```bash
git add crates/serve/src/lib.rs crates/serve/src/http.rs crates/serve/tests/pure.rs crates/cli/Cargo.toml crates/cli/src/bin/perf_glimmer.rs crates/cli/src/budget.rs crates/cli/src/catalog.rs crates/cli/src/probe.rs crates/cli/src/lib.rs
git commit -m "feat(serve,cli): wire GlimmerCuda, Glimmer 1.5 recipient reasoning, perf_glimmer CUDA & NVFP4 catalog"
```

---

### Task 5: Live Vast.ai `RTX PRO 6000` (`96 GB`, `sm_120a`) Sanitizer, Head-to-Head vs `muse-inference`, Silicon Tuning, Teardown & Docs (Milestone M5)

**Files:**
- Create: `docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-benchmarks.md`
- Create: `recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md`
- Modify: `docs/BENCHMARKS.md`
- Modify: `README.md`
- Modify: `AGENTS.md`
- (Plus any kernel/Split-K/`n_draft` default tuning in `crates/cuda/` uncovered by live `RTX PRO 6000` profiling, committed with tests.)

**Interfaces:**
- Consumes: Tasks 1–4 commits on `feat/glimmer-cuda`.
- Produces: Verified `RTX PRO 6000` test/spill/`compute-sanitizer` logs, `24/24` `glimmer_quality.py` plain-vs-DFlash-2 parity, `128..128K` + `1M` active-context `perf_glimmer` & HTTP sweeps, 5-trial `AB`/`BA` head-to-head victory over `muse-inference` (`cuda-nvfp4-text` + Helion + DFlash-2) across every throughput (`tok/s` higher) and latency (`ms`/`s` lower) metric in Spec Goal 1, confirmed teardown of **only** the rented Vast.ai instance, and benchmark/recipe docs.

- [ ] **Step 1: Snapshot pre-existing Vast.ai instances (read-only!), rent 1 dedicated `RTX PRO 6000` (`96 GB`, `cuda_max_good >= 13.2`, `--disk 300 --ssh --direct --label lunatic-glimmer-rtxpro6000-bench`), and run full GPU parity + `ptxas -v` + `compute-sanitizer` (`memcheck` & `racecheck`)**

Save pre-existing contract IDs to `/tmp/glimmer-preexisting-vast-ids.txt` before creating the rental. On the rented `RTX PRO 6000`, verify `0` `ptxas` stack/spill bytes, run `LUNATIC_REQUIRE_GPU=1 cargo test --release --locked --no-default-features --features cuda -p cuda -p serve -p lunatic-local -- --test-threads=1`, and run `compute-sanitizer --tool memcheck` and `--tool racecheck` on `glimmer_cuda_parity` (`0` errors).

- [ ] **Step 2: Download `NVFP4` Glimmer 1.5 + DFlash-2 GGUFs and install `muse-inference` (`cuda-nvfp4-text`), verify real-checkpoint parity & `glimmer_quality.py`, then run 5-trial `AB`/`BA` head-to-head benchmarks and tune hotspots**

On the idle `RTX PRO 6000` (running **one** server at a time):
1. Verify `perf_glimmer --gpu-parity` (`16/16` verify == decode) and `scripts/glimmer_quality.py` (`24/24` plain == DFlash-2).
2. Measure `muse-inference serve` (`cuda-nvfp4-text`, `--concurrency 1`, Helion kernels ON, DFlash-2 `n_draft = 15`) vs `lunatic-local serve` (`Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`, `--slots 1`):
   - `scripts/compare_glimmer.py` (`--trials 5`, `AB` and `BA` order across `code`, `prose`, `copy`).
   - Cold prefill `tok/s` & TTFT `ms` + decode `tok/s` across `128`, `512`, `2K`, `8K`, `32K`, `128K` (`X-Muse-Inference-Timings: 1` + SSE wall timings), plus warm multi-turn prefix-cache hit TTFT `ms`, plus `1M` (`1,048,576`) context fit & decode check on `lunatic-local`.
3. Compare `n_draft ∈ {15, 7, adaptive}` and tune any kernel/Split-K hotspot in `glimmer_ops.cu` / `qsc_gemm_imma.cu` / `glimmer.rs` until `lunatic-local` wins **every** median throughput (`cand_tok_s > ref_tok_s`) and latency (`cand_ms < ref_ms`) point in Spec Goal 1; lock the winning `n_draft` default per Spec Section 5.4.

- [ ] **Step 3: Pull all benchmark artifacts to `/tmp/glimmer-rtxpro6000-benchmarks/` and immediately destroy ONLY the rented Vast.ai contract ID**

Run `yes | vastai destroy instance <RENTED_CONTRACT_ID>` and diff `vastai show instances --raw` against `/tmp/glimmer-preexisting-vast-ids.txt` to confirm `<RENTED_CONTRACT_ID>` is gone and every pre-existing instance is untouched.

- [ ] **Step 4: Write benchmark report, recipe & doc updates, verify local tests, and commit**

Write `docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-benchmarks.md` and `recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md`, update `docs/BENCHMARKS.md`, `README.md`, and `AGENTS.md` with verified numbers only, re-run local `cargo test --locked --no-default-features --features cuda -p serve -p lunatic-local`, and commit:

```bash
git add docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-benchmarks.md recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md docs/BENCHMARKS.md README.md AGENTS.md
git commit -m "docs(cuda): add Muse Glimmer 1.5 NVFP4 RTX PRO 6000 vs muse-inference benchmarks and recipe"
```
