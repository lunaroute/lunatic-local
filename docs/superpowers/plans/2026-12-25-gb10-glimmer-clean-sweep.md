# GB10 Glimmer 1.5 Full Clean-Sweep Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Beat TensorFold `release-v2` on all 8 headline `Muse-Glimmer-1.5-30B-NVFP4` metrics (`Code ×1`, `Chat ×1`, `16× Code`, `16× Chat`, and `4K`/`32K`/`106K`/`450K` cold prefill) on 1× NVIDIA DGX Spark (`GB10`, `sm_121a`) while keeping lossless `FP16` Global KV and `0` `ptxas` spills.

**Architecture:** Five orthogonal, test-gated deliverables: (1) OpenAI/vLLM `"ignore_eos"` across `/v1/completions` and `/v1/chat/completions`; (2) `<= 128`-register `2-CTA/SM` single-launch L2-Group-M `W4A16` fused greedy LM-head argmax (`1 <= M <= 512`) plus `C = 1` Split-K / `tree = 64` tuning; (3) drafter-scoped `DFlash-2` `Q8_0` Split-K, `m >= 128` `W4A4` batched drafter projections, and `float4` top-k stage 1; (4) multi-slot batched `DFlash-2` tree proposal, paged tree-masked attention, and race-free paged KV path compaction (`C = 2..32`); and (5) L2-slabbed (`65,536`-key = `16.5 MiB/head`) `MXFP8` FlashAttention-3 for `> 96K` cold prefill plus the live 8/8 receipt run.

**Tech Stack:** Rust (`crates/cuda`, `crates/serve`), zero-`cuBLAS` CUDA C++ / PTX (`sm_121a`, `sm_120a`, `sm_86`), Python 3 HTTP/SSE benchmark harnesses (`scripts/`).

**Spec:** `docs/superpowers/specs/2026-12-25-gb10-glimmer-decode-overtake-design.md`

## Global Constraints

- **Target hardware & resource caps (`GB10`, `sm_121a`):** `48` SMs, `65,536` 32-bit registers/SM (`256`-thread `2 CTAs/SM` requires `REG <= 128`, `SHARED <= 49,152` B), `32 MiB` L2 cache, **`STACK: 0` (`0` `ptxas` spills)** across all compiled `.cubin`s (`sm_121a`, `sm_120a`, `sm_86`).
- **GB10 test concurrency:** Every `cargo test` run on `sparky1` MUST pass `-- --test-threads=1` (`sm_121a` exposes 2 hardware compute queues).
- **Build check without `glslc`:** Validate CUDA workspace crates with `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p cuda -p serve -p lunatic-cli --tests` (plus `CUDA_SM=sm_121a` for fast local test/bench builds).
- **Target greedy parity & `/v1/decisions` invariance:** Keep lossless `FP16` Global KV (`kv=swa_f16+glob_f16`) by default; never change global `QscLinear` `Q8_0` Split-K selection across `m` (preserve `/v1/decisions` `0.00000000` batch invariance across all `Q8_0` target models); `C = 1` `W4A16` argmax across `M = 1..512` must be bit-identical to `M = 1`.
- **CUDA graph capture safety:** Dynamic per-step values (positions, tree masks, slot counts) must be read from device buffers, never baked into captured `C = 1` launch scalars.

## Review Focus

1. **Slab boundary straddling inside a single `8`-token FA3 CTA after a non-multiple-of-8 prefix-cache hit (`known_pos0 = 131_069`, `K_SLAB = 65_536`):** Within one `8`-token CTA, early query rows (`qpos < 131_072`) finish on `slab 1` while later rows (`qpos >= 131_072`) continue to `slab 2`; `row_active = (slab_lo <= qpos)` and `is_last_slab = (slab_hi >= qpos)` must be evaluated per query row (`q_idx_a`, `q_idx_b`), never per CTA. *(Pinned in Task 5 Step 1.)*
2. **Paged tree KV compaction crossing a `256`-token Global KV page boundary (`p0 = 250, tree_w = 16 -> positions 250..265`):** `gl_commit_path_paged_batched` must look up `page_table[slot, (p0 + src) >> 8]` and `page_table[slot, (p0 + r) >> 8]` independently per warp `r`, never assuming `p0 + src` and `p0 + r` share one physical `256`-token page. *(Pinned in Task 4 Step 1.)*
3. **SWA Split-K count mismatch between `gl_attn_paged_batched_gqa16_tc_part` and `gl_attn_reduce_gate_q8` on tree rows (`q_pos = rt + wi`):** `part` spans `[max(0, rt + 1 - n_swa) .. q_pos]` (up to `n_swa + 31` keys), which can allocate one more `sk` tile than `q_pos` alone; `part` must zero-init `part_ml = (-INFINITY, 0.f)` for `sk >= active_sk` and `reduce` must bound `active_sk` from `q_pos + 1 - n_swa - 31` on `GL_ATTN_FLAG_PAGED_BATCHED`. *(Pinned in Task 4 Step 1.)*
4. **Mixed greedy + sampled requests in one multi-slot batch (`samples` containing both `None`/`temp <= 0` and `Some(temp > 0)`):** `step_batched_spec_slots_with_samples` must only take the batched tree path when `all_greedy == true` (falling back cleanly to linear Viterbi when any active slot is stochastic or `glob_kv_q8` is active). *(Pinned in Task 4 Step 1.)*
5. **Non-boolean `"ignore_eos"` or explicit `"stop"` strings combined with `"ignore_eos": true`:** `"ignore_eos": "yes"` must return HTTP `400`; `"ignore_eos": true` with `"stop": ["STOP_HERE"]` must ignore model EOS/EOT tokens while still stopping on `"STOP_HERE"` with `finish_reason: "stop"`. *(Pinned in Task 1 Step 1.)*

---

### File Map

- `crates/serve/src/http.rs`: Parse/validate `"ignore_eos"`, advertise in `supported_parameters`, suppress EOS/EOT in `PreparedPrompt::stops`, `drive_openai_chat_stream_inner`, `GlimmerStreamParser`, and buffered `Inkling`/`Mistral` loops.
- `crates/cuda/cu/qsc_gemm_imma.cu`: Trim `qsc_gemm_nvfp4_w4a16_rep_m64_sm120` to `__launch_bounds__(256, 2)` (`<= 128` regs, `0` spills) and add `mode & 0x10000` L2 Group-M CTA swizzling (`base_mode == 5` and `base_mode == 1`); add `sk > 1` K-range partitioning support if missing on `_m16_tc` / `_m32_tc` / `_64x128` `Q8_0` kernels.
- `crates/cuda/src/qsc_cuda.rs`: Lift `launch_nvfp4_w4a16_greedy_argmax_unpadded` to single-launch `1 <= m <= 512` (`gm = m.div_ceil(64)` with `mode |= 0x10000` L2 Group-M swizzle); add `QscLinear::launch_df2_q8_splitk` (drafter-only Split-K helper); trim redundant `sk = 2` on `Sm121a` `smallm` when `ctas_for_sk >= sm_count * 4`.
- `crates/cuda/cu/glimmer_ops.cu`: Vectorize `gl_df2_topk16_stage1`; add `gl_df2_selector_tree_batched` and `gl_commit_path_paged_batched`; extend `GlimmerPagedAttnArgs` (`144` B) + `gl_qk_norm_rope_kv_paged_batched` + `gl_attn_paged_batched_gqa16_tc_part` + `gl_attn_reduce_gate_q8` for per-row `uint32_t` tree masks; add `gl_attn_prefill_mxfp8_slab_sm120`.
- `crates/cuda/src/params.rs`: Add `pub row_tree_masks: DPtr` to `GlimmerPagedAttnArgs` (`size_of == 144`) and `GlimmerPagedTreeCompactRec` (`32` B `#[repr(C)]`).
- `crates/cuda/src/glimmer_dflash2.rs`: Use `launch_df2_q8_splitk` on conv/selector projections; enable `W4A4` on `m >= 128` batched `w_qkv`/`w_o` + `c0` `gl_df2_dyn_conv2_nvfp4_sm120`; add `enqueue_propose_tree_batch` + `read_proposed_tree_batch`.
- `crates/cuda/src/glimmer.rs`: Remove `64`-row `w_output` chunking loop when single-launch succeeds; wire batched tree verification + `gl_commit_path_paged_batched` into `step_batched_spec_slots_with_samples`; dispatch `gl_attn_prefill_mxfp8_slab_sm120` for `known_pos0 + m > 98_304`; A/B `C = 1` `PDL` & `tree = 64` vs `32`.
- `crates/cuda/tests/glimmer_cuda_parity.rs` & `crates/cuda/tests/glimmer_multislot_parity.rs`: Unit and GPU parity tests for Tasks 2–5.
- `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md` & `docs/BENCHMARKS.md`: Record verified 8/8 receipts.

---

### Task 1: OpenAI / vLLM `"ignore_eos"` Support on `/v1/completions` and `/v1/chat/completions`

**Files:**
- Modify: `crates/serve/src/http.rs`
- Test: `crates/serve/src/http.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Produces:
  - `fn parse_ignore_eos(v: &Value) -> Result<bool, String>` in `crates/serve/src/http.rs` (`None | Null => Ok(false)`, `Bool(b) => Ok(b)`, anything else `=> Err("ignore_eos must be a boolean")`).
  - `Job::ignore_eos: bool` in `crates/serve/src/http.rs`, clearing model EOS/EOM/EOT stop IDs from `PreparedPrompt::stops` when `true` while keeping explicit client `"stop"` sequences active, and streaming post-`<|eot|>` tokens through `drive_openai_chat_stream_inner` / `GlimmerStreamParser` until `max_tokens` (`finish_reason: "length"`) or explicit `"stop"` (`finish_reason: "stop"`).

- [ ] **Step 1: Write the failing HTTP & stream-parser tests in `crates/serve/src/http.rs`**

Add unit tests in `crates/serve/src/http.rs`'s test module covering:
1. `ignore_eos_rejects_non_boolean`: `parse_ignore_eos(&json!({"ignore_eos": "yes"}))` returns `Err`, `json!({})` returns `Ok(false)`, `json!({"ignore_eos": true})` returns `Ok(true)`.
2. `glimmer_stream_parser_ignore_eos_streams_past_eot_and_honors_explicit_stop`: Feed token sequence `[<|start|>, "assistant to=user", <|message|>, "Hi", <|eot|>, <|start|>, "assistant to=user", <|message|>, " more STOP_HERE tail"]` through `drive_openai_chat_stream_inner` with `ignore_eos = false` (stops at `"Hi"`, `finish == "stop"`) vs `ignore_eos = true, stop_seqs = vec![]` (`max_new = 12` -> emits both `"Hi"` and `" more..."`, `finish == "length"`) vs `ignore_eos = true, stop_seqs = vec!["STOP_HERE".into()]` (emits up to `" more "`, `finish == "stop"`).
3. `glimmer_stream_parser_ignore_eos_flushes_unclosed_post_eot_tail`: Feed `[..., "Hi", <|eot|>, "raw tail without message tag"]` with `ignore_eos = true` and assert `"raw tail without message tag"` is emitted as `OpenAiDelta::Content` rather than dropped on flush.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --locked --no-default-features --features cuda -p serve --lib ignore_eos -- --test-threads=1`
Expected: FAIL (missing `parse_ignore_eos` / `ignore_eos` parameter on `drive_openai_chat_stream_inner`).

- [ ] **Step 3: Implement `"ignore_eos"` in `crates/serve/src/http.rs`**

- Advertise `"ignore_eos"` in `supported_parameters` (`http.rs:619`).
- Parse `let ignore_eos = parse_ignore_eos(&v).map_err(|m| bad_req(&m))?;` in both `/v1/completions` and `/v1/chat/completions` handlers; return HTTP `400` on error.
- When `ignore_eos` is `true`, clear `prepared.stops.clear()` before `ctx.engine.lock()...submit(...)` and store `ignore_eos` on `Job`.
- Thread `ignore_eos: bool` into `drive_openai_chat_stream_inner` (callers `/v1/messages` and `/v1/responses` pass `false`) and buffered `job.is_inkling || job.is_mistral` (`http.rs:3902`):
  - When `ignore_eos` is `true`, do not break on `InklingStep::Done` / `MistralStep::Done` / `tok.eos()` / `qwen4` `<|im_end|>`, and in `GlimmerStreamParser` (`GlimmerStreamParser::new(..., ignore_eos)`): on `<|eot|>`, transition to `in_header = true` (like `<|eom|>`) instead of `self.done = true`, and if `in_header` sees text that cannot start `<|start|>` or reaches final flush (`finish()`), emit the buffered text as `OpenAiDelta::Content` instead of discarding `self.buf`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `cargo test --locked --no-default-features --features cuda -p serve --lib -- --test-threads=1`
Expected: PASS (all existing `serve` unit tests + 3 new `ignore_eos` tests pass).

- [ ] **Step 5: Commit**

```bash
git add crates/serve/src/http.rs
git commit -m "feat(serve): support OpenAI/vLLM ignore_eos on completions and chat"
```

---

### Task 2: Single-Launch `2-CTA/SM` L2-Group-M `W4A16` Greedy Argmax (`M = 1..512`) & `C = 1` Latency Trim

**Files:**
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu`
- Modify: `crates/cuda/src/qsc_cuda.rs`
- Modify: `crates/cuda/src/glimmer.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces:
  - `qsc_gemm_nvfp4_w4a16_rep_m64_sm120` in `crates/cuda/cu/qsc_gemm_imma.cu`: `__launch_bounds__(256, 2)` (`REG <= 128, STACK == 0` on `sm_121a` and `sm_120a`), supporting `mode & 0x10000` L2 Group-M CTA swizzling (`GROUP_N = 8`) for both `base_mode == 5` (`out_off = (m_base + mr) * gn128 + n_blk`) and `base_mode == 1`.
  - `QscLinear::launch_nvfp4_w4a16_greedy_argmax_unpadded(..., m: usize, ...)` in `crates/cuda/src/qsc_cuda.rs`: accepts `1 <= m <= 512` in **one** kernel launch (`use_m64 = m > 32`, `gm = m.div_ceil(64)`, `sk = 1`, `mode = 5 | (1 << 8) | if gm > 1 { 0x10000 } else { 0 }`).

- [ ] **Step 1: Write the failing single-launch `M > 64` argmax & resource test in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add `nvfp4_w4a16_greedy_argmax_single_launch_m256_matches_m1_row_by_row` in `crates/cuda/tests/glimmer_cuda_parity.rs`:
- Build a repacked `NVFP4` `QscLinear` (`rows = 4096, cols = 512`, `unpadded_n = 4021` non-multiple-of-128) and random `BF16` activations `x` for `M = 256`.
- For each `m` in `[1, 32, 33, 64, 130, 256]`, assert `w_out.launch_nvfp4_w4a16_greedy_argmax_unpadded(..., m, ..., 4021)? == true` in **a single call** and that every row `0..m` produces the **exact same `u32` token ID** as calling `m = 1` on that row alone.

- [ ] **Step 2: Run test to verify it fails**

Run: `CUDA_SM=sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity nvfp4_w4a16_greedy_argmax_single_launch_m256_matches_m1_row_by_row -- --test-threads=1`
Expected: FAIL (`launch_nvfp4_w4a16_greedy_argmax_unpadded` returns `false` for `m = 130` and `m = 256` due to `m > w4a16_max_m`).

- [ ] **Step 3: Implement `<= 128`-reg `2-CTA/SM` `qsc_gemm_nvfp4_w4a16_rep_m64_sm120`, single-launch L2-Group-M `launch_nvfp4_w4a16_greedy_argmax_unpadded`, and `C = 1` Split-K / `PDL` / `tree` A/B**

1. In `crates/cuda/cu/qsc_gemm_imma.cu:7167`:
   - Change `LF_LB_SM121(256, 2, 1)` to `__launch_bounds__(256, 2)` and replace the triple-register weight prefetch (`q_cur`, `q_nxt`, `q_nxt2` + `sfa_cur`, `sfa_nxt`, `sfa_nxt2`) with 2-stage prefetch (`q_cur`, `q_nxt` + `sfa_cur`, `sfa_nxt`) so `ptxas` compiles to `REG <= 128, STACK: 0` on `sm_121a` and `sm_120a`.
   - When `(a.mode & 0x10000) != 0 && gridDim.y > 1`: decode `(n_blk, m_blk)` from `linear = (int)blockIdx.y * (int)gridDim.x + (int)blockIdx.x` using `GROUP_N = 8` (`tiles_per_grp = GROUP_N * gm`, mapping `m_blk` as the fast inner index within each `GROUP_N` band of `gn128`), use `m_base = m_blk * 64`, `mt = n_blk * 8 + wid`, `cta_n128 = n_blk * 128`, and in `base_mode == 5` write `out_off = (int64_t)(m_base + mr) * (int64_t)gridDim.x + (int64_t)n_blk`.
2. In `crates/cuda/src/qsc_cuda.rs:1745`:
   - Set `w4a16_argmax_max_m = 512usize` (for `launch_nvfp4_w4a16_greedy_argmax_unpadded` only); for `m > 32` set `use_m64 = true`, `gm = (m as u32).div_ceil(64)`, force `want_sk = 1` when `gn128 * gm >= kernels.sm_count * 2` (or `m > 64`), and pass `l2_swizzle = if use_m64 && gm > 1 && !env_flag("LUNATIC_NO_L2_SWIZZLE") { 0x10000 } else { 0 }` in `la.mode`.
   - Remove the redundant `chunk_cap` fallback loop in `glimmer.rs:3398` whenever single-launch `head_m` returns `Ok(true)` (keeping the loop only if `head_m > 512`).
3. In `crates/cuda/src/qsc_cuda.rs:2026`:
   - On `is_sm121a` `smallm` (`m <= 64`), do not force `sk = 2` when `ctas_for_sk >= kernels.sm_count.saturating_mul(4)` (`>= 192` CTAs, e.g. `ffn_down` `gn32 = 208`, gated with opt-out `LUNATIC_SM121_WIDE_SK2=1`).
   - Run a live `sparky1` A/B on `perf_glimmer` (`fibonacci` + `gpu-chat`) testing (a) this `sk = 1` trim, (b) `LUNATIC_GLIMMER_TREE=64` vs `32` now that `w4a16_rep_m64` is `2 CTAs/SM`, and (c) `PDL` (`use_pdl = true` gated on `Sm121a`); keep only defaults that preserve `64/64` `--gpu-parity` and improve wall-clock tok/s.

- [ ] **Step 4: Verify `0` spills, `REG <= 128`, parity tests, and live `C = 1` / `C = 16` round drop**

Run:
```bash
CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity nvfp4_w4a16_greedy_argmax -- --test-threads=1
/usr/local/cuda/bin/cuobjdump --dump-resource-usage $(find target/release/build -path "*sm_121a/qsc_gemm_imma.cubin" | head -1) | grep -A3 "qsc_gemm_nvfp4_w4a16_rep_m64_sm120"
```
Expected: Test PASS; `cuobjdump` shows `REG:` `<= 128` and `STACK:0`.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/qsc_gemm_imma.cu crates/cuda/src/qsc_cuda.rs crates/cuda/src/glimmer.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "perf(cuda,glimmer): 2-CTA/SM single-launch L2-Group-M W4A16 argmax up to M=512"
```

---

### Task 3: Drafter-Scoped `DFlash-2` `Q8_0` Split-K, Batched `W4A4` Projections & `float4` `gl_df2_topk16_stage1`

**Files:**
- Modify: `crates/cuda/cu/qsc_gemm_imma.cu`
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/qsc_cuda.rs`
- Modify: `crates/cuda/src/glimmer_dflash2.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`

**Interfaces:**
- Produces:
  - `QscLinear::launch_df2_q8_splitk(&self, kernels: &Kernels, stream: &Stream, x_bf16_ptr: u64, x_q8_ptr: u64, x_ds_ptr: u64, out_ptr: u64, m: usize, splitk_scratch: Option<(u64, usize)>) -> Result<()>` in `crates/cuda/src/qsc_cuda.rs`: drafter-only helper that splits `Q8_0` K-blocks (`cols % 256 == 0`, `sk ∈ {2, 4, 8}` into `splitk_scratch` + `qsc_splitk_reduce_f32`) when `ctas < kernels.sm_count * 2`, delegating to `launch_prequant_ex` otherwise (leaving global `QscLinear::launch_prequant_ex` untouched!).
  - Vectorized `gl_df2_topk16_stage1` in `crates/cuda/cu/glimmer_ops.cu` (`float4` global loads + dynamic `n_chunks` scaling up to `DF2_TOPK_CHUNKS`).

- [ ] **Step 1: Write failing parity tests for `launch_df2_q8_splitk` and vectorized `gl_df2_topk16_stage1` in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add two tests in `crates/cuda/tests/glimmer_cuda_parity.rs`:
1. `df2_q8_splitk_matches_unsplit_at_m16_and_m256`: Test `Q8_0` `QscLinear` at `(rows = 1664, cols = 6656)` and `(rows = 256, cols = 6656)` for `m = 16` and `m = 256`; assert `max_abs_diff < 1e-3` against `launch_prequant_ex(..., None)` (`sk = 1`).
2. `df2_topk16_stage1_vectorized_matches_cpu_reference`: Test `[B * steps, sl_len]` with `B = 16, steps = 15` (`block_w = 16`, row 0 anchor skipped via `i4 = block_w`) on both `sl_len = 102_400` (`% 4 == 0`) and `sl_len = 1_013` (`% 4 != 0`), with `sl_ids` mapping, `logit_scale = 0.19611613`, `softcap = 20.0`; assert exact top-16 IDs and `< 1e-4` values vs CPU sort.

- [ ] **Step 2: Run tests to verify they fail**

Run: `CUDA_SM=sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity df2_q8_splitk -- --test-threads=1`
Expected: FAIL (`launch_df2_q8_splitk` not yet defined).

- [ ] **Step 3: Implement `launch_df2_q8_splitk`, batched `DFlash-2` `W4A4` (`w_qkv`/`w_o` + `c0`), and `float4` `gl_df2_topk16_stage1`**

1. Verify/wire `blockIdx.z` Split-K range `[b_lo .. b_hi)` (multiple of `8` `Q8_0` blocks = `256` cols) in `qsc_gemm_imma32_q8_64x128` (already uses `split_k = (a.mode >> 8) & 0xFF`? Check `qsc_gemm_imma.cu`; wire if `sk == 1`-only) and `qsc_gemm_imma32_q8_m16_tc`, and implement `QscLinear::launch_df2_q8_splitk` in `crates/cuda/src/qsc_cuda.rs`. Call it on `w_attn_conv_proj`, `w_ffn_conv_proj`, and `w_sel_hidden` in `crates/cuda/src/glimmer_dflash2.rs`.
2. In `crates/cuda/src/glimmer_dflash2.rs` (`enqueue_propose_viterbi_batch`, and shared helper for Task 4's `enqueue_propose_tree_batch`):
   - Set `let allow_w4a4_df2_attn = kernels.sm == Sm::Sm121a && total_m >= 128 && !env_flag("LUNATIC_NO_W4A4_DF2_ATTN");`.
   - Fuse `c0` into `gl_df2_dyn_conv2_nvfp4_sm120` when `allow_w4a4_df2_attn` is true and `lw.w_qkv` is `Df2Qkv::Fused` with `nvfp4_w4a4_prequant_layout`, passing `u64::MAX` (`already_nvfp4`) to `w_qkv.launch_prequant_w4a4(..., true, sk_scratch)`, and pass `allow_w4a4_df2_attn` to `lw.w_o.launch_prequant_w4a4`.
3. In `crates/cuda/cu/glimmer_ops.cu:7549` (`gl_df2_topk16_stage1`): use aligned `float4` `__ldg` loads across `chunk` when `(row_base & 3) == 0` with scalar tail cleanup for `sl_len % 4 != 0`. Verify `STACK: 0` via `cuobjdump`.

- [ ] **Step 4: Run tests to verify they pass**

Run: `CUDA_SM=sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity df2_ -- --test-threads=1`
Expected: PASS; `cuobjdump` shows `STACK:0`.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/qsc_gemm_imma.cu crates/cuda/cu/glimmer_ops.cu crates/cuda/src/qsc_cuda.rs crates/cuda/src/glimmer_dflash2.rs crates/cuda/tests/glimmer_cuda_parity.rs
git commit -m "perf(cuda,dflash2): drafter-scoped Q8 Split-K, batched W4A4 attn, and float4 topk16"
```

---

### Task 4: Batched Multi-Slot `DFlash-2` Tree Proposal, Paged Tree-Masked Attention & Paged KV Path Compaction (`C = 2..32`)

**Files:**
- Modify: `crates/cuda/src/params.rs`
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/glimmer_dflash2.rs`
- Modify: `crates/cuda/src/glimmer.rs`
- Test: `crates/cuda/tests/glimmer_multislot_parity.rs`

**Interfaces:**
- Consumes: Task 2 single-launch `VerifyArgmaxAll` up to `M = 512`; Task 3 batched `DFlash-2` trunk helper.
- Produces:
  - `GlimmerPagedAttnArgs` in `crates/cuda/src/params.rs` & `crates/cuda/cu/glimmer_ops.cu`: adds `pub row_tree_masks: DPtr` (`const uint32_t*`, `0` = non-tree; `sizeof == 144`).
  - `GlimmerPagedTreeCompactRec` (`#[repr(C)]`, `32` B: `pub slot_id: i32, pub p0: i32, pub count: i32, pub _pad: i32, pub packed_lo: u64, pub packed_hi: u64`) in `crates/cuda/src/params.rs` & `glimmer_ops.cu`.
  - `gl_df2_selector_tree_batched` (`grid = [b, 1, 1], block = [256, 1, 1]`) and `gl_commit_path_paged_batched` (`grid = [n_layer * nkv, n_compact_slots, 1], block = [512, 1, 1]`) in `crates/cuda/cu/glimmer_ops.cu`.
  - `GlimmerDFlash2Cuda::enqueue_propose_tree_batch(&mut self, kernels: &Kernels, stream: &Stream, target_embed: &MemBuffer, target_w_out: &QscLinear, slot_ids: &[usize], anchors: &[u32], positions: &[usize], tree_w: usize, dst_tree_masks_ptr: u64) -> Result<u64>` and `read_proposed_tree_batch(&self, total_m: usize, out_cand: &mut Vec<u32>, out_parents: &mut Vec<u32>) -> Result<()>` in `crates/cuda/src/glimmer_dflash2.rs`.

- [ ] **Step 1: Write failing multi-slot tree parity tests in `crates/cuda/tests/glimmer_multislot_parity.rs`**

Add tests in `crates/cuda/tests/glimmer_multislot_parity.rs` covering all 3 Review Focus items owned by this task:
1. `glimmer_multislot_batched_tree_matches_single_slot_across_page_and_swa_boundaries`:
   - Synthetic Glimmer + `DFlash-2` pair (`n_swa = 64`, `n_slots = 16`, `ctx = 1024`).
   - Prefill 4 slots (`[0, 3, 7, 11]`, and reversed `[11, 7, 3, 0]`) to lengths `[248, 251, 259, 262]` so `step_batched_spec_slots_with_samples` (`tree_w = 16`) simultaneously crosses **both** the `256`-token Global KV page boundary (`251..266`) in `gl_commit_path_paged_batched` **and** the `SWA = 64` Split-K tile boundary (`pos = 262, split_k >= 3`).
   - Run 6 speculative rounds (`greedy`) and assert: (a) batched tree actually executed (not linear fallback), (b) output tokens for every slot match single-slot `M = 1` greedy decode **bit-for-bit**, and (c) reversed slot order produces **identical** tokens.
2. `glimmer_multislot_batched_tree_c16_wave_matches_single_slot`:
   - `16` concurrent active slots (`B = 16, tree_w = 16 -> M = 256`) with `LUNATIC_NO_W4A4_ATTN_PREFILL=1 LUNATIC_NO_BF16_PREFILL_H=1`; assert every slot's generated sequence matches single-slot greedy bit-for-bit.
3. `glimmer_multislot_mixed_greedy_and_sampled_falls_back_cleanly`:
   - Pass `samples` with slot 0 greedy (`None`) and slot 1 stochastic (`Some(temp = 0.7, seed = 42)`); assert `step_batched_spec_slots_with_samples` succeeds via linear Viterbi without setting `row_tree_masks` and matches slot 0's greedy prefix.

- [ ] **Step 2: Run tests to verify they fail**

Run: `CUDA_SM=sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_multislot_parity glimmer_multislot_batched_tree -- --test-threads=1`
Expected: FAIL (test / batched tree methods do not exist yet).

- [ ] **Step 3: Implement batched tree selector, paged tree-masked RoPE + attention, and paged KV compaction**

1. **ABI & buffers (`params.rs`, `glimmer.rs`, `glimmer_dflash2.rs`):**
   - Add `pub row_tree_masks: DPtr` to `GlimmerPagedAttnArgs` (`144` B in `params.rs` and `glimmer_ops.cu`; all existing non-tree callers pass `0`).
   - Allocate `d_row_tree_masks: DeviceBuffer` (`max_rows * 4` B) and `d_tree_compact_recs: DeviceBuffer` (`n_slots * 32` B) on `GlimmerMultiSlotPool`, and `d_batch_tree_parents: DeviceBuffer` (`max_batch_rows * 4` B) on `GlimmerDFlash2Cuda`.
2. **CUDA kernels (`crates/cuda/cu/glimmer_ops.cu`):**
   - `gl_df2_selector_tree_batched`: `bi = blockIdx.x`; runs `gl_df2_selector_tree` best-first selection (`tree_nodes = tree_w <= 32`, `steps = tree_w - 1`, `K <= 16`) on slot `bi`'s `[steps, K]` `top_vals`/`top_ids` and `trans_out[bi * trans_stride ..]`, writing `out_toks[bi * tree_w + wi]`, `out_parents[bi * tree_w + wi]`, and `out_masks32[bi * tree_w + wi]` (`uint32_t`, root `wi = 0` has `mask = 1u`).
   - `gl_qk_norm_rope_kv_paged_batched` (both `bf16_io` `4`-tok/CTA and general paths): keep physical KV write at `pos = (uint32_t)pos_i`; when `a.row_tree_masks != nullptr`, compute `uint32_t mask = a.row_tree_masks[tok]; uint32_t rope_pos = (pos - (31u - __clz(mask))) + (uint32_t)__popc(mask) - 1u;` and use `rope_pos` for `__sincosf`.
   - `gl_attn_paged_batched_gqa16_tc_part`:
     - When `a.row_tree_masks != nullptr`, `uint32_t mask = a.row_tree_masks[row_r]; int wi = 31 - __clz(mask); int rt = q_pos - wi; int logical = rt + __popc(mask) - 1;`, else `rt = q_pos; logical = q_pos;`.
     - Compute `k_lo_all = (a.n_swa > 0 && rt + 1 > a.n_swa) ? (rt + 1 - a.n_swa) : 0; k_hi_all = q_pos;`. On `sk >= active_sk`, write `a.part_ml[pidx] = make_float2(-INFINITY, 0.f)` for all `qi < group` before returning!
     - In the 32-key tile loop, gate `full_interior` on `!is_tree ? ... : (k0 + 31 < rt && (a.n_swa <= 0 || (logical - k0 < a.n_swa)))`, and in the masked branch set `visible = !is_tree ? (kp <= q_pos) : (kp < rt || ((uint32_t)(kp - rt) < 32u && ((mask >> (uint32_t)(kp - rt)) & 1u) != 0u))` and SWA check `(a.n_swa <= 0 || (logical - kp < a.n_swa))`.
   - `gl_attn_reduce_gate_q8` (`glimmer_ops.cu:1848`): when `GL_ATTN_FLAG_PAGED_BATCHED` is set, compute `k_lo_bound = (a.n_swa > 0 && q_pos + 1 > a.n_swa + 31) ? (q_pos + 1 - a.n_swa - 31) : 0` so `active_sk` is guaranteed `>= part_active_sk` (empty trailing splits have `ml = (-INFINITY, 0.f)` and contribute `0`).
   - `gl_commit_path_paged_batched`: `grid = [n_layer * nkv, n_compact_slots, 1], block = [512, 1, 1]`; warp `r = threadIdx.x >> 5` (`0..15`), `lane = threadIdx.x & 31` (`0..31` = `32 × uint4` = `512 B` = K + V of one FP16 KV head!). Reads `rec = recs[blockIdx.y]`, `src = ((rec.packed_lo >> (4*r)) & 15) | (((rec.packed_hi >> (4*r)) & 15) << 4)`. Resolves `in_ptr` at `rec.p0 + src` and `out_ptr` at `rec.p0 + r` independently (SWA modulo `swa_ring_len`, Global via `page_table[rec.slot_id * max_pages_per_slot + (pos >> 8)]` + `(pos & 255)`!), loads `uint4 v` into register if `r < rec.count`, `__syncthreads()`, writes `v` to `out_ptr` if `r < rec.count && src != r`.
3. **Host wiring (`glimmer.rs:6065`):**
   - In `step_batched_spec_slots_with_samples`, enable `use_batch_tree = all_greedy && !self.glob_kv_q8 && self.kernels.sm.has_nvfp4_hw() && matches!(w, 8 | 16) && self.n_draft >= w - 1 && self.tree_decode_nodes() > 0 && !env_flag("LUNATIC_NO_BATCH_TREE");`.
   - When `use_batch_tree` is true: call `enqueue_propose_tree_batch(..., ms.d_row_tree_masks.ptr())`, pass `row_tree_masks_ptr = ms.d_row_tree_masks.ptr()` into `launch_trunk_body_core` (resetting to `0` on all other calls!), read `preds` + `(cand_flat, parents_flat)`, walk each slot's accepted tree path `path[0..=n_acc]`, launch `gl_commit_path_paged_batched` for any slots with `path[r] != r`, and pass `commit_src_rows` (`base + path[k]`) to `commit_taps_paged_rows`.

- [ ] **Step 4: Verify `0` spills, `REG <= 128`, and full `glimmer_multislot_parity` suite**

Run:
```bash
CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_multislot_parity -- --test-threads=1
/usr/local/cuda/bin/cuobjdump --dump-resource-usage $(find target/release/build -path "*sm_121a/glimmer_ops.cubin" | head -1) | grep -A3 -E "gl_attn_paged_batched_gqa16_tc_part|gl_df2_selector_tree_batched|gl_commit_path_paged_batched"
```
Expected: All `glimmer_multislot_parity` tests PASS; `STACK:0` on all kernels and `REG <= 128` on `gl_attn_paged_batched_gqa16_tc_part`.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/params.rs crates/cuda/cu/glimmer_ops.cu crates/cuda/src/glimmer_dflash2.rs crates/cuda/src/glimmer.rs crates/cuda/tests/glimmer_multislot_parity.rs
git commit -m "perf(cuda,glimmer): batched multi-slot DFlash-2 tree verification and paged KV compaction"
```

---

### Task 5: L2-Slabbed (`65,536`-Key) `MXFP8` FlashAttention-3 for `> 96K` Cold Prefill & 8/8 Receipt Verification

**Files:**
- Modify: `crates/cuda/cu/glimmer_ops.cu`
- Modify: `crates/cuda/src/glimmer.rs`
- Test: `crates/cuda/tests/glimmer_cuda_parity.rs`
- Modify: `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md`
- Modify: `docs/BENCHMARKS.md`

**Interfaces:**
- Produces:
  - `gl_attn_prefill_mxfp8_slab_sm120(const __grid_constant__ GlimmerAttnArgs a)` in `crates/cuda/cu/glimmer_ops.cu`: `__launch_bounds__(256, 2)` (`REG <= 128, STACK == 0`), processing one `(kh, slab_idx)` `65,536`-key (`16.50 MiB`) slab per launch (`a._pad = ((slab_idx as i32) << 8) | (kh as i32)`, `slab_lo = slab_idx * 65_536`, `slab_hi = slab_lo + 65_535`, keeping `a.gate_row_stride` and `sizeof(GlimmerAttnArgs) == 152` untouched!), merging running `(M, l, O)` in `a.part_ml` (`[m, n_head]`) and `a.part_o` (`[m, n_head, 128]`), and writing gated `a.out_bf16` (+ optional `a.out_q8`/`a.out_ds`) on each query row's final slab (`slab_hi >= qpos`).

- [ ] **Step 1: Write failing multi-slab `MXFP8` FA3 parity test (including non-multiple-of-8 straddling `known_pos0`) in `crates/cuda/tests/glimmer_cuda_parity.rs`**

Add `mxfp8_fa3_slabbed_matches_single_pass_across_unaligned_slab_boundaries` in `crates/cuda/tests/glimmer_cuda_parity.rs`:
- Allocate a 1-layer Global NoPE MXFP8 KV shadow covering `135,168` keys (`3` `65,536`-key slabs: `[0..65535]`, `[65536..131071]`, `[131072..135167]`), populate random `FP16 -> MXFP8` KV blocks + random Q and sigmoid gate inputs, and test `known_pos0 = 131_069, m = 256` (`qpos ∈ 131_069..131_324`, so **CTA `q_blk = 0` straddles `131_071 -> 131_072` mid-CTA!**).
- Compare `gl_attn_prefill_mxfp8_slab_sm120` `out_bf16` against single-pass `gl_attn_prefill_mxfp8_sm120`; assert `max_abs_diff < 1e-2` in BF16 (`0` NaNs/zeros, proving rows `0..2` were neither omitted nor overwritten on `slab 2`).

- [ ] **Step 2: Run test to verify it fails**

Run: `CUDA_SM=sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --test glimmer_cuda_parity mxfp8_fa3_slabbed -- --test-threads=1`
Expected: FAIL (`gl_attn_prefill_mxfp8_slab_sm120` not found).

- [ ] **Step 3: Implement `gl_attn_prefill_mxfp8_slab_sm120` and `> 96K` dispatch in `glimmer.rs`**

1. In `crates/cuda/cu/glimmer_ops.cu`:
   - Implement `gl_attn_prefill_mxfp8_slab_sm120` (`__launch_bounds__(256, 2)`): unpack `kh = a._pad & 0xFF`, `slab_idx = a._pad >> 8`, `slab_lo = slab_idx * 65536`, `slab_hi = slab_lo + 65535` (preserving `a.gate_row_stride` for the sigmoid gate epilogue!).
   - If `s_inv.q_pos_max < slab_lo`, exit CTA immediately (`0` work for upper-triangle CTAs).
   - Run the exact `gl_attn_prefill_mxfp8_sm120` `k0` loop over `[slab_lo .. min(slab_hi, s_inv.q_pos_max)]` (keeping inner-loop registers identical at `<= 128`!).
   - In the epilogue, evaluate **per query row** (`q_idx_a`, `q_idx_b`) with `qpos = base_pos_init + (q_idx / group)`:
     - Skip row completely if `q_idx >= total_q` or `qpos < slab_lo` (that row already finalized on an earlier slab — **do not touch `out_bf16`, `out_q8`, or `part_o`!**).
     - Merge `(M_slab, l_slab, o_slab)` with `(M_prev, l_prev, O_prev)` from `a.part_ml` / `a.part_o` when `slab_lo > 0`.
     - If `slab_hi >= qpos` (this row's final slab!), normalize `/ l_combined`, apply sigmoid gate from `a.gate_in` (`goff = tok_i * a.gate_row_stride + head_i * 128`), and write `a.out_bf16` (+ optional `a.out_q8`/`a.out_ds`); else store `(M_combined, l_combined)` and unnormalized `O_combined` to `a.part_ml` / `a.part_o`.
2. In `crates/cuda/src/glimmer.rs:2944`:
   - When `self.kernels.sm == Sm::Sm121a && !lw.is_swa && !use_mxfp8_fa3_q256 && known_pos0 + m > 98_304 && m <= self.scratch.part_rows_cap && !env_flag("LUNATIC_NO_MXFP8_FA3_SLAB")`, loop `for kh in 0..nkv` outer and `for slab_idx in 0..total_keys.div_ceil(65_536)` inner, launching `gl_attn_prefill_mxfp8_slab_sm120` with `grid = [gx, 1, 1], block = [256, 1, 1]`. (A/B threshold `98_304` vs `114_688` at `105,990` tokens and pick whichever is faster.)

- [ ] **Step 4: Run parity tests, `0`-spill audit, full quality/NIAH gates, and all 8 TensorFold comparison cells on `sparky1`**

Run:
```bash
CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda -p cuda -p serve -p lunatic-cli --tests
CUDA_SM=sm_121a cargo test --release --locked --no-default-features --features cuda -p cuda --lib --test qsc_parity --test glimmer_cuda_parity --test glimmer_multislot_parity -- --test-threads=1
/usr/local/cuda/bin/cuobjdump --dump-resource-usage $(find target/release/build -path "*sm_121a/*.cubin") | grep -E "Function |STACK:" | grep -B1 "STACK:[1-9]" || echo "0 SPILLS VERIFIED"
CUDA_SM=sm_121a cargo build --release --locked --no-default-features --features cuda --bin lunatic-local --bin perf_glimmer
```
Then run and verify on `sparky1` (`M=/home/eran/models/glimmer-gb10/Muse-Glimmer-1.5-30B-NVFP4`):
1. `perf_glimmer --model $M --gpu-parity` (`64/64`) and `--niah 32768` + `--niah 131072` (`PASS`).
2. Cold prefill cells: `--pp 4125`, `--pp 32823`, `--pp 105990`, and `--ctx 462848 --pp 449777` (verify all 4 beat `3,324 / 3,279 / 2,512 / 1,542 tok/s`).
3. Live HTTP `serve --ctx 460800 --slots 16`:
   - `Code ×1` (`fibonacci-raw` on `/v1/completions` with `"ignore_eos": true`, `256` tok, `T = 0`, 3 reps median `> 103.9 tok/s`).
   - `Chat ×1` (`gpu-chat` on `/v1/chat/completions`, `256` tok, `T = 0`, 3 reps median `> 59.3 tok/s`).
   - `16× Concurrent Code` & `16× Concurrent Chat` (`16` simultaneous streams, `256` tok, `T = 0`, `"ignore_eos": true`: verify `> 1,090 agg / > 1,192 steady` on Code and `> 694 agg` on Chat).
   - `scripts/glimmer_quality.py` (`24 / 24` vs `--no-draft` both solo and under 16-way concurrency), `scripts/compare_glimmer.py`, and `scripts/bench_glimmer_concurrency.py` (`C = 1..64` on `--slots 64`).
4. Update `recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md` and `docs/BENCHMARKS.md` with the measured numbers.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/glimmer_ops.cu crates/cuda/src/glimmer.rs crates/cuda/tests/glimmer_cuda_parity.rs recipes/muse-glimmer-1.5/muse-glimmer-1.5-dgx-spark.md docs/BENCHMARKS.md
git commit -m "perf(cuda,glimmer): L2-slabbed MXFP8 FA3 for >96K prefill and 8/8 GB10 benchmarks"
```
