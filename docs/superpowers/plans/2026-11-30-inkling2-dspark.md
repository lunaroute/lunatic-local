# Inkling 2 Mini DSpark Speculative Decoding + Batched Verify Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task natively in this session. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add official 3-layer DSpark speculative decoding (`dspark-Inkling-2-Mini-Q8_0.gguf`) and batched `M`-token Inkling verification (with MoE expert deduplication and exact `conv_state` rollback) to `lunatic local` to push Inkling 2 Mini decode past Arc B390's ~27 tok/s single-token bandwidth wall.

**Architecture:** First download `models/dspark-Inkling-2-Mini-Q8_0.gguf` and benchmark clean upstream `llama.cpp` `779b413` (`--spec-type draft-dspark`) as our exact parity oracle and speed baseline. Second, implement a CPU reference DSpark drafter (`crates/model/src/dspark.rs`) verified against `llama.cpp`'s drafted tokens on real target taps `[5, 23, 41, 48]`. Third, extend `InklingGpu` with batched `M`-token forward (`M = 3..4`, spec-const `M` in `gemv_q8`, static-grid MoE expert deduplication in `gemv_nvfp4_id`/`gemv_id_misc`, target tap capture `[5, 23, 41, 48]`, and per-slot `conv_state` snapshot rollback). Fourth, build the GPU DSpark runtime (`crates/model/src/dspark_gpu.rs`) borrowing target `token_embd` (host) and `lm_head` (GPU), wire greedy lossless speculative decode + batched prefill into `perf_inkling` and `lunatic serve`, verify 24/24 exact greedy parity vs non-speculative `InklingGpu`, and benchmark cool on Arc B390.

**Tech Stack:** Rust (`crates/{gguf,quant,vk,kernels,model,serve,cli}`), Vulkan/GLSL compute (`ash`, `glslc`), upstream `llama.cpp` `779b413` (`build-vulkan/bin/llama-completion`, unmodified).

**Spec:** `docs/superpowers/specs/2026-11-30-inkling2-dspark-design.md`

## Global Constraints

- Never modify `llama.cpp/` — keep it on clean `779b413` as the parity/speed reference.
- Weights never change values; GGUF is authoritative; total GPU allocation must stay inside Arc B390's `~15.4 GiB` GTT limit (`~14.8 GiB` target: `14.41 GiB` Inkling + `~0.39 GiB` DSpark, with `markov_w1` pinned in host RAM).
- Mesa/ANV rules: butterfly `subgroupShuffleXor` (no `subgroupAdd` after divergent loops), spec-const `M` (probe `M = 4` vs `M = 3` for ANV scratch faults), no `barrier()` after early return, complete descriptor bindings, no integer `/` or `%` in hot loops.
- `cargo test --workspace` must stay green without models on disk; hardware tests are `#[ignore]`d.
- Greedy speculative verification must produce **bit-identical** tokens to non-speculative `InklingGpu` on all 3 fixtures (`inkling_llama_parity.json`).

## Review Focus

- **0-accepted / all-accepted draft edge cases:** When 0 drafts match (`accepted = 1`, bonus token from slot 0), `conv_state` rolls back to slot 0 and `pos` advances by 1; when all `n_draft` match (`accepted = M`), `conv_state` keeps slot `M - 1`, `pos` advances by `M`, and the bonus token from slot `M - 1` becomes the next anchor. Pinned in Task 5 & Task 6 tests.
- **Draft KV + `f_rnn` injection alignment after partial acceptance:** Target taps `[5, 23, 41, 48]` must be injected into DSpark's 3-layer KV cache for EVERY accepted token `[pos_base .. pos_base + accepted)` (not rejected ones, and not skipped on prompt prefill), and `f_rnn` must come from the last committed token `pos_next - 1`. Pinned in Task 2 & Task 5 tests.
- **SWA-1025 ring wrap & non-causal block attention in DSpark:** DSpark layers `[0, 2]` are SWA (`window = 1025`), layer `1` is full, and block slots `[0..block_drafts]` attend non-causally to each other plus causally to injected context `< anchor_pos`. Pinned in Task 2 & Task 4 tests.
- **MoE expert deduplication when a single token or multiple tokens share experts:** Verify batched `gemv_nvfp4_id` / `gemv_id_misc` with dedup matches `M` sequential `M=1` calls bit-identically (within `<1e-4`), including when 2, 3, or `M` tokens hit the same expert ID and when all `M * 8` are distinct. Pinned in Task 3 tests.
- **Context boundary & short remaining `max_new`:** Never overrun `max_ctx` or `max_new` when drafting `n_draft` tokens (fall back cleanly to `M=1` near `ctx` end or final token). Pinned in Task 6 tests.

---

## File Map

- Create: `crates/model/src/dspark.rs` — `DsparkConfig` + CPU reference DSpark (3-layer Q8_0/BF16 + `ctx_mix` KV injection + RoPE + non-causal SWA/full attn + Markov RNN head).
- Create: `crates/model/tests/dspark_cpu.rs` — `#[ignore]` CPU parity test comparing `DsparkCpu` drafts against `llama.cpp` `779b413` on real Inkling target taps.
- Create: `crates/vk/shaders/dspark_ops.comp` — DSpark fused GPU ops (`ctx_mix` + RMSNorm + Q8 quant, RoPE + Q/K norm + KV append, non-causal block+ctx attention, SwiGLU + Q8 quant, Markov RNN `joint_proj` + BF16 `markov_w2` + softcap + argmax).
- Create: `crates/model/src/dspark_gpu.rs` — `DsparkGpu` (loads `dspark-Inkling-2-Mini-Q8_0.gguf`, pins `markov_w1` in host RAM, borrows target `token_embd`/`lm_head`, runs `inject_batch` + `draft_block`).
- Modify: `crates/vk/shaders/gemv_q8.comp`, `crates/vk/shaders/gemv_nvfp4_id.comp`, `crates/vk/shaders/gemv_id_misc.comp`, `crates/vk/shaders/ink_ops.comp`, `crates/vk/shaders/ink_kv_prep.comp`, `crates/vk/shaders/ink_attn.comp` — add spec-const `M` batched paths + MoE expert dedup + per-slot `conv_state` snapshot + tap copy.
- Modify: `crates/kernels/build.rs`, `crates/kernels/src/inkling.rs`, `crates/kernels/tests/inkling_ops.rs` — compile `dspark_ops.comp`, expose batched + DSpark pipe builders, add GPU-vs-CPU parity tests for batched `M=3/4` ops & dedup.
- Modify: `crates/model/src/inkling_gpu.rs`, `crates/model/src/lib.rs`, `crates/model/tests/inkling_gpu.rs` — add `step_batch(M)`, tap buffer `[5, 23, 41, 48]`, `commit_conv(accepted)`, `InklingDspark` speculative loop, and batched prefill.
- Modify: `crates/cli/src/bin/perf_inkling.rs`, `crates/cli/src/main.rs`, `crates/serve/src/lib.rs`, `README.md` — wire optional `--draft <gguf>` (and `--n-draft <k>`), benchmark, and document results.

---

### Task 1: Download DSpark Drafter & Measure Upstream `llama.cpp` Baseline

**Files:**
- Artifact: `models/dspark-Inkling-2-Mini-Q8_0.gguf` (gitignored, 504 MB)
- Artifact: `crates/model/tests/fixtures/inkling_dspark_parity.json` (golden draft + verify fixture from clean `llama.cpp` `779b413`)
- Modify: `README.md` (record upstream `llama.cpp` DSpark baseline)

**Interfaces:**
- Produces: `models/dspark-Inkling-2-Mini-Q8_0.gguf` on disk and `inkling_dspark_parity.json` (prompt tokens, greedy output tokens, acceptance stats, upstream tok/s).

- [ ] **Step 1: Download `models/dspark-Inkling-2-Mini-Q8_0.gguf` from `unsloth/Inkling-2-Mini-GGUF`**

Run: `curl -L -o models/dspark-Inkling-2-Mini-Q8_0.gguf "https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/dspark/../../dspark-Inkling-2-Mini-Q8_0.gguf"` (use exact root URL `https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/resolve/main/dspark-Inkling-2-Mini-Q8_0.gguf`) and verify size ~503.9 MB and valid GGUF header via `gguf::Gguf::open`.

- [ ] **Step 2: Run clean upstream `llama.cpp` `779b413` with `--spec-type draft-dspark`**

Run `./build-vulkan/bin/llama-completion` with `-m models/Inkling-2-Mini-UD-IQ4_XS.gguf -md models/dspark-Inkling-2-Mini-Q8_0.gguf --spec-type draft-dspark --spec-draft-n-max 2` (and `3`, `4`) `-ngl 99 -ngld 99 -fa 1 --temp 0 --spec-draft-p-min 0 -n 128` on cooled GPU (`~42 °C`) to record:
- Acceptance rate & mean accepted tokens/step for `n_max = 2, 3, 4`
- Generation tok/s for `llama.cpp` `779b413` + DSpark
- Golden greedy continuation tokens on the 3 fixtures saved to `crates/model/tests/fixtures/inkling_dspark_parity.json`.

- [ ] **Step 3: Commit fixture**

```bash
git add crates/model/tests/fixtures/inkling_dspark_parity.json
git commit -m "test(model): add upstream llama.cpp Inkling 2 Mini DSpark baseline fixture"
```

---

### Task 2: DSpark CPU Reference Oracle (`crates/model/src/dspark.rs`)

**Files:**
- Create: `crates/model/src/dspark.rs`
- Modify: `crates/model/src/lib.rs` (export `pub mod dspark;`)
- Create: `crates/model/tests/dspark_cpu.rs`

**Interfaces:**
- Consumes: `gguf::Gguf`, `quant::dequant_tensor` (Q8_0, BF16, F32), `model::inkling::{InklingConfig, forward_token_cpu}` (extended to optionally return `[5, 23, 41, 48]` target taps).
- Produces:
  - `pub struct DsparkConfig` (parsed from `dflash.*` GGUF metadata: `n_layer=3`, `n_embd=2304`, `n_ff=9216`, `n_head=24`, `n_head_kv=8`, `head_dim=128`, `rope_freq_base=1e6`, `rms_eps=1e-6`, `n_swa=1025`, `is_swa=[true,false,true]`, `block_size=8`, `target_layers=[5,23,41,48]`, `markov_rank=256`, `vocab_unpadded=200058`, `softcap=30.0`, `has_markov_context=true`).
  - `pub struct DsparkCpuState` (3-layer KV cache + `f_rnn_ring`).
  - `pub fn dspark_inject_cpu(g_dft: &Gguf, cfg: &DsparkConfig, st: &mut DsparkCpuState, pos: usize, taps: &[&[f32]; 4]) -> Result<()>` (computes `f_rnn` via `markov_ctx_mix/norm` and injects per-layer `ctx_mix -> ctx_norm -> attn_k_ctx/v_ctx -> k_ctx_norm -> RoPE` into draft KV).
  - `pub fn dspark_draft_cpu(g_tgt: &Gguf, g_dft: &Gguf, cfg: &DsparkConfig, st: &DsparkCpuState, anchor_tok: u32, anchor_pos: usize, n_draft: usize) -> Result<Vec<u32>>` (builds `[norm(tok_embd[anchor]), mask_embd[0..n_draft]]`, runs 3 non-causal layers attending over injected KV `[start..anchor_pos)` + self block `[0..n_draft+1]`, target `lm_head`, then chained Markov RNN head `markov_w1 -> joint_proj -> gate/cand/markov -> markov_w2 + bias -> softcap -> argmax` for slots `1..=n_draft`).

- [ ] **Step 1: Write unit + `#[ignore]` hardware parity tests in `crates/model/tests/dspark_cpu.rs`**

Unit test `dspark_rope_and_markov_rnn_math` (pure synthetic small tensors, runs in `cargo test --workspace` without model files): pins NeoX/normal RoPE rotation, SWA-1025 window clamp + non-causal block mask, and Markov RNN `state = gate * state + (1 - gate) * cand` update.  
Hardware test `#[ignore] dspark_cpu_accepts_on_inkling_fixture`: runs `forward_token_cpu` (capturing `[5, 23, 41, 48]` taps) + `dspark_inject_cpu` + `dspark_draft_cpu(n_draft=3)` on fixture 1 and asserts high draft acceptance (≥ 2/3 drafted tokens match target greedy output on the fixture, matching `llama.cpp`'s acceptance).

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test -p model --test dspark_cpu`
Expected: FAIL (`dspark` module does not exist).

- [ ] **Step 3: Implement `crates/model/src/dspark.rs` and tap hook in `crates/model/src/inkling.rs`**

Add `pub fn forward_token_cpu_with_taps(...)` in `crates/model/src/inkling.rs` returning `([Vec<f32>; 4], Vec<f32>)` for logical visits `[5, 23, 41, 48]` (`48` = `cur` immediately before `build_output`, matching `inkling2.cpp:445`).  
Implement `DsparkConfig`, `DsparkCpuState`, `dspark_inject_cpu`, and `dspark_draft_cpu` in `crates/model/src/dspark.rs` matching `llama.cpp/src/models/{dflash,dspark}.cpp` verbatim (note `ctx_mix` is a weighted linear combination `sum_i w[i] * tap[i]` followed by RMSNorm × `ctx_norm`, `attn_k/q` use per-head 128-dim RMSNorm + standard RoPE, FFN is SiLU SwiGLU `silu(gate) * up -> down`).

- [ ] **Step 4: Run unit + hardware tests**

Run: `cargo test --workspace` and `cargo test --release -p model --test dspark_cpu -- --ignored --nocapture`
Expected: PASS (44+ workspace tests; hardware test confirms DSpark drafts match target tokens at expected rate).

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/dspark.rs crates/model/src/inkling.rs crates/model/src/lib.rs crates/model/tests/dspark_cpu.rs
git commit -m "feat(model): add DSpark CPU reference oracle + Inkling [5,23,41,48] tap hook"
```

---

### Task 3: Batched `M`-Token Vulkan Kernels + MoE Expert Deduplication

**Files:**
- Modify: `crates/vk/shaders/gemv_q8.comp`
- Modify: `crates/vk/shaders/gemv_nvfp4_id.comp`
- Modify: `crates/vk/shaders/gemv_id_misc.comp`
- Modify: `crates/vk/shaders/ink_ops.comp`
- Modify: `crates/vk/shaders/ink_kv_prep.comp`
- Modify: `crates/vk/shaders/ink_attn.comp`
- Modify: `crates/kernels/src/inkling.rs`
- Modify: `crates/kernels/tests/inkling_ops.rs`

**Interfaces:**
- Produces:
  - `gemv_q8.comp` with `layout(constant_id = 0) const uint M = 1;` (`pipe_gemv_q8_m(gpu, M, ...)`): sweeps `codes`/`params` once for `M` contiguous token slices in `(q8, sa)` -> `out[m * n_rows + row]`.
  - `OP_ROUTER_DEDUP` in `ink_ops.comp`: 1-WG kernel taking `exp_ids[M * 8]` -> compact unique expert table `uniq_count` + `uniq_eid[u]` + `uniq_cnt[u]` + `uniq_slots[u * M + c]` (each slot `0..M*8` encodes `(tok, k)`).
  - `gemv_nvfp4_id.comp` and `gemv_id_misc.comp` with `layout(constant_id = 0/1) const uint M = 1;`: when `M > 1`, `gl_WorkGroupID.y` indexes `u = 0..M*8`, returns early if `u >= uniq_count`, sweeps expert `uniq_eid[u]` ONCE for all `cnt = uniq_cnt[u]` slots sharing that expert, and scatters each output to `out[slot * n_rows + row]`.
  - Batched `M`-token variants in `ink_ops.comp` (`gl_WorkGroupID.y = tok_m` for `OP_RMS_NORM_W_QUANT`, `OP_DEPTH_MIX`, `OP_DEPTH_MIX_NORM_Q`, `OP_LOOP_CTRL_UP`, `OP_GEMV_F32`, `OP_L2_CLIP`, `OP_ROUTER_TOP8`, `OP_SITU_QUANT`, `OP_SOFTCAP_ARGMAX`, `OP_ARGMAX_REDUCE`, and causal `M`-step `OP_SHORT_CONV` writing per-slot post-conv state snapshots to `conv_snap[m]`).
  - Batched `M`-token `ink_kv_prep.comp` (causal `M`-step K/V conv writing `conv_snap[m]` + appending KV rows `pos..pos+M`) and batched `ink_attn.comp` (`gl_WorkGroupID.y = tok_m`, attending causally up to `pos + tok_m`, writing `(q8_attn[tok_m], sa_attn[tok_m])`).

- [ ] **Step 1: Add GPU-vs-CPU parity tests in `crates/kernels/tests/inkling_ops.rs`**

Add test `batched_m4_kernels_and_moe_dedup_match_cpu_ref` exercising:
- `gemv_q8` at `M = 3` and `M = 4` vs `M` single-token `gemv_ref` calls (`< 1e-4`), verifying no ANV scratch fault on `M = 4`.
- `OP_ROUTER_DEDUP` + `gemv_nvfp4_id` (`M = 4`, with forced duplicate experts across 2, 3, and 4 tokens AND all-unique case) vs `M` sequential `M=1` calls (`< 1e-4`).
- `gemv_id_misc` (`M = 4`, Q5_0/IQ4_XS/Q4_K with dedup) vs `M=1` (`< 1e-4`).
- Causal `M = 4` `OP_SHORT_CONV` + `conv_snap[m]` rollback check (snapshot `m = 0, 1, 2, 3` matches running `m + 1` sequential `M=1` conv steps bit-identically).
- Batched `M = 4` `ink_kv_prep` + `ink_attn` causal mask check (`tok_m = 0..3` sees KV `0..pos+tok_m`, matching 4 sequential `M=1` steps `< 1e-4`).

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --release -p kernels --test inkling_ops`
Expected: FAIL (batched pipe builders do not exist yet).

- [ ] **Step 3: Implement batched `M` shaders and pipe builders**

Keep `M = 1` fast path completely untouched in codegen (all `M > 1` logic gated on spec-const `M > 1` so single-token decode has zero regression).

- [ ] **Step 4: Run kernel tests**

Run: `cargo test --release -p kernels --test inkling_ops -- --nocapture`
Expected: PASS (all existing + new `M=3` & `M=4` tests green).

- [ ] **Step 5: Commit**

```bash
git add crates/vk/shaders/ crates/kernels/
git commit -m "feat(vk,kernels): add spec-const M batched Inkling shaders + MoE expert dedup"
```

---

### Task 4: Batched `InklingGpu::step_batch` + Tap Capture + Conv Rollback + Batched Prefill

**Files:**
- Modify: `crates/model/src/inkling_gpu.rs`
- Modify: `crates/model/tests/inkling_gpu.rs`

**Interfaces:**
- Consumes: Task 3 batched shaders & `pipe_ink_*_m` builders.
- Produces on `InklingGpu`:
  - `pub fn step_batch(&self, gpu: &Gpu, g: &Gguf, tokens: &[u32], pos0: u32) -> Result<(Vec<u32>, f64)>` (for `tokens.len() == self.batch_m`, runs pre-recorded `cmd_batch` in one Vulkan submit, returns `M` greedy next-tokens + GPU seconds, and captures `[5, 23, 41, 48]` taps in GPU buffer `self.i_taps` (`[M][4][2304]` f32)).
  - `pub fn commit_conv(&self, gpu: &Gpu, n_accepted: usize) -> Result<()>` (copies `conv_snap[n_accepted - 1]` -> `i_conv_state`, 3.71 MB GPU-to-GPU copy ~36 µs).
  - `pub fn taps_buf(&self) -> &vk::Buf` and `pub fn lm_head_bufs(&self) -> (&vk::Buf, &vk::Buf, Canonical)` and `pub fn embed_token_f32(&self, tok: u32, out: &mut [f32])` (zero-copy sharing with `DsparkGpu`!).
  - Batched prefill in `generate_stream` (consumes prompt in chunks of `batch_m` then tail `M=1`).

- [ ] **Step 1: Add hardware test `inkling_gpu_batch_matches_sequential_and_rollback` in `crates/model/tests/inkling_gpu.rs`**

Test asserts:
1. Running `step_batch` (`M = 3` and `M = 4`) on the prompt + golden tokens produces **exact bit-identical** greedy tokens as `step` (`M = 1`) on all 3 fixtures.
2. Capturing GPU `i_taps` at `[5, 23, 41, 48]` matches `forward_token_cpu_with_taps` (`< 1e-3`).
3. Rolling back after partial acceptance (`commit_conv(1)`, `commit_conv(2)`) followed by continuing from `pos0 + accepted` produces exact bit-identical continuation vs never having run the rejected tokens.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --release -p model --test inkling_gpu inkling_gpu_batch -- --ignored`
Expected: FAIL (`step_batch` not implemented).

- [ ] **Step 3: Implement batched graph builder, tap capture, `commit_conv`, and batched prefill in `crates/model/src/inkling_gpu.rs`**

Build `BatchPlan` (for configurable `batch_m`, default 3 or 4, reusing all weight buffers — ~35 MB extra scratch for `M=4` activations + `4 × 3.71 MB = 14.8 MB` `conv_snap`), pre-recorded as `cmd_batch: RecordedCmd`.  
Benchmark `step_batch` at `M = 3` and `M = 4` vs `M = 1` (confirm ANV does not spill at `M = 4`, and verify MoE dedup speedup!).

- [ ] **Step 4: Run parity & workspace tests**

Run: `cargo test --workspace` and `cargo test --release -p model --test inkling_gpu -- --ignored --nocapture`
Expected: PASS (both existing 24/24 parity and new batch + rollback + tap parity exact).

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/inkling_gpu.rs crates/model/tests/inkling_gpu.rs
git commit -m "feat(model): add batched M-token InklingGpu forward, tap capture, conv rollback, and batched prefill"
```

---

### Task 5: GPU DSpark Drafter (`crates/vk/shaders/dspark_ops.comp` + `crates/model/src/dspark_gpu.rs`)

**Files:**
- Create: `crates/vk/shaders/dspark_ops.comp`
- Modify: `crates/kernels/build.rs`, `crates/kernels/src/inkling.rs`, `crates/kernels/tests/inkling_ops.rs`
- Create: `crates/model/src/dspark_gpu.rs`
- Modify: `crates/model/src/lib.rs`
- Create: `crates/model/tests/dspark_gpu.rs`

**Interfaces:**
- Consumes: `InklingGpu::{taps_buf, lm_head_bufs, embed_token_f32}`, `gemv_q8.comp` (spec-const `M`), `gemv_kq.comp` (spec-const `M`, reusing target `lm_head`).
- Produces:
  - `pub struct DsparkGpu` (~415 MB GPU + 103 MB pinned host `markov_w1`):
    - `pub fn new(g_dft: &Gguf, target: &InklingGpu, gpu: &Gpu, max_ctx: u32, n_draft: usize) -> Result<Self>`
    - `pub fn reset(&mut self, gpu: &Gpu) -> Result<()>`
    - `pub fn inject(&mut self, gpu: &Gpu, pos0: u32, n_tok: usize) -> Result<f64>` (reads `target.taps_buf()[0..n_tok]` directly on GPU: computes `f_rnn` for each token into ring + injects per-layer `ctx_mix -> ctx_norm -> attn_k_ctx/v_ctx -> k_ctx_norm -> RoPE -> f16 draft KV` for all 3 layers).
    - `pub fn draft(&mut self, gpu: &Gpu, target: &InklingGpu, anchor_tok: u32, anchor_pos: usize) -> Result<(Vec<u32>, f64)>` (builds `[norm(tok_embd[anchor]), mask_embd[0..n_draft]]`, runs 3 non-causal layers with `M = n_draft + 1` in one pre-recorded submit, projects base logits via target `lm_head` (`M = n_draft` on mask slots `1..=n_draft`), then chains Markov RNN head `n_draft` steps using host `markov_w1[prev]` + GPU `joint_proj` + BF16 `markov_w2` + softcap + argmax -> returns `n_draft` drafted token IDs + GPU seconds).

- [ ] **Step 1: Write kernel + end-to-end GPU-vs-CPU parity tests (`crates/model/tests/dspark_gpu.rs`)**

Test `#[ignore] dspark_gpu_matches_dspark_cpu_and_target_exact`:
1. Injects target taps for fixture 1 prompt and asserts `DsparkGpu::draft` produces the **exact same** `n_draft` drafted token IDs as `dspark_draft_cpu`.
2. Runs full speculative greedy decode (`InklingGpu` + `DsparkGpu`) across all 3 fixtures (`inkling_llama_parity.json`) and asserts **24/24 bit-identical greedy output** vs non-speculative `InklingGpu`, plus verifies both 0-accepted and all-accepted draft steps occurred cleanly and GPU footprint `< 15.1 GiB`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --release -p model --test dspark_gpu -- --ignored`
Expected: FAIL (`dspark_gpu` module does not exist).

- [ ] **Step 3: Implement `dspark_ops.comp` and `crates/model/src/dspark_gpu.rs`**

Split Q8_0 weights into `(codes, params)` on load so `gemv_q8.comp` (`M = n_draft + 1` and `M = 1..batch_m` for inject) is reused directly with zero new Q8 GEMV shader; add a lean BF16 matvec op in `dspark_ops.comp` for `joint_proj` (`[768, 5120]`) and `markov_w2` (`[200058, 256]`, fused with `+ bias + base_logits -> softcap -> argmax` in one pass — **eliminating writing 200k logits back to memory**!!).

- [ ] **Step 4: Run tests**

Run: `cargo test --workspace` and `cargo test --release -p model --test dspark_gpu -- --ignored --nocapture`
Expected: PASS (exact draft match vs CPU oracle, 24/24 exact greedy target match, total GPU alloc `< 15.1 GiB`).

- [ ] **Step 5: Commit**

```bash
git add crates/vk/shaders/dspark_ops.comp crates/kernels/ crates/model/src/dspark_gpu.rs crates/model/src/lib.rs crates/model/tests/dspark_gpu.rs
git commit -m "feat(model,vk): implement GPU 3-layer DSpark drafter + fused Markov RNN head"
```

---

### Task 6: Wire Speculative Loop into `perf_inkling` & `lunatic serve`, Tune `n_draft`, Benchmark & Document

**Files:**
- Modify: `crates/model/src/inkling_gpu.rs` (add `generate_stream_spec` helper handling prompt batched prefill + inject + draft/verify/commit loop + `max_ctx`/`max_new` boundary guards)
- Modify: `crates/cli/src/bin/perf_inkling.rs` (add `--draft <path>` and `--n-draft <k>` + report acceptance rate, draft ms, verify ms, effective tok/s, and batched prefill `pp512` tok/s)
- Modify: `crates/cli/src/main.rs` and `crates/serve/src/lib.rs` (optional `--draft <path>` on `lunatic serve`, auto-used on greedy requests and gracefully bypassed on sampled requests or ctx boundary)
- Modify: `README.md` (record final cooled `pp512`, `tg128` plain, and `tg128` DSpark numbers vs upstream `llama.cpp` `779b413`)

**Interfaces:**
- Consumes: `InklingGpu::{step_batch, commit_conv}` + `DsparkGpu::{inject, draft, reset}`.
- Produces: `lunatic serve models/Inkling-2-Mini-UD-IQ4_XS.gguf --draft models/dspark-Inkling-2-Mini-Q8_0.gguf` and `./target/release/perf_inkling --draft models/dspark-Inkling-2-Mini-Q8_0.gguf --iters 128`.

- [ ] **Step 1: Add boundary-condition unit/integration test for `max_new` / `max_ctx` truncation and `0`/`M` acceptance**

Add test in `crates/model/tests/dspark_gpu.rs` covering: `max_new = 1`, `max_new = 2`, `max_new = 7` (non-multiple of `n_draft`), and stopping cleanly on `<|end_message|>` / `eos` mid-block without emitting extra tokens past EOS.

- [ ] **Step 2: Implement `generate_stream_spec`, CLI `--draft` flags, and `serve` integration**

- [ ] **Step 3: Run full test suite + cooled benchmark matrix (`n_draft = 2, 3, 4` + batched `pp512`)**

Run:
- `cargo test --workspace` (all pass)
- `cargo test --release -p model --test inkling_gpu -- --ignored --nocapture` (24/24 exact)
- `cargo test --release -p model --test dspark_gpu -- --ignored --nocapture` (24/24 exact + edge cases)
- Cool GPU to `~42 °C`, benchmark `./target/release/perf_inkling --draft models/dspark-Inkling-2-Mini-Q8_0.gguf --n-draft 2` and `3` (`--iters 128`) and compare directly against Task 1's upstream `llama.cpp` `779b413` DSpark baseline.
- Live-verify `lunatic serve ... --draft models/dspark-Inkling-2-Mini-Q8_0.gguf` with `/v1/chat/completions` and `/v1/messages` SSE streaming.

- [ ] **Step 4: Update `README.md` and commit**

```bash
git add crates/model/ crates/cli/ crates/serve/ README.md
git commit -m "feat(cli,serve): wire Inkling 2 Mini DSpark speculative decode + batched prefill"
```
