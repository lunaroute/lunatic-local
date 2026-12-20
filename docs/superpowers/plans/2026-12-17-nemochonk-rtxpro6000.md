# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Native `RTX PRO 6000` (`sm_120a`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build, verify, and push to the silicon roofline a native zero-`cuBLAS` `sm_120a` CUDA inference engine and Tekken v15 HTTP server for `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`, `95.2B` total / `6.7B` active, `MXFP4` + `MXFP8` + depth-3 `MTP`) on a single NVIDIA RTX PRO 6000 (`96 GB` GDDR7), benchmarked head-to-head against Mistral's vLLM fork.

**Architecture:** Add direct `tekken.json` v15 BPE + Mistral v15 chat/reasoning/tool parsing in `crates/tokenizer` and `crates/serve`; map `params.json`'s 72 Megatron sublayers (`M`, `*`, `-`, `E`) into 40 fused wide-residual decoder blocks + `mtp_layers.0` in `crates/cuda`, converting `.qscale_weight` pairs on load to `1×32` `MXFP8` and keeping 512-expert `MXFP4` weights in native `E2M1` + `UE8M0`; implement fused `sm_120a` kernels (`nemochonk_ops.cu`) for 3-stream `wide_residual`, `mxf8f6f4` Tensor-Core latent-`768` Shortcut-MoE (`clamped_relu2`), register-resident 3-Householder `GDP`, and FP8 `DSA` `top-2048` sparse MQA; capture dual-stream `ShortcutMoE || Mixer` overlap and depth-3 `MTP` (`T >= 0`) inside CUDA Graphs and validate on a dedicated rented Vast.ai `RTX PRO 6000`.

**Tech Stack:** Rust (`crates/tokenizer`, `crates/cuda`, `crates/serve`, `crates/cli`), CUDA C++17 (`nvcc 13+`, `sm_120a` PTX `mxf8f6f4` / `mxf4nvf4` block-scaled MMA + `sm_86`/`sm_121a` portable fallback), `compute-sanitizer`, `vastai` CLI.

**Spec:** `docs/superpowers/specs/2026-12-17-nemochonk-rtxpro6000-design.md`

## Global Constraints

- Zero `cuBLAS`, zero `NCCL`, zero `libcudart` linkage (`dlopen("libcuda.so.1")` only; `GLIBC <= 2.35`).
- `CUDA_ARCHS=sm_120a,sm_86,sm_121a` compiles cleanly across every `.cu` file so Linux CI passes without error.
- `0` `ptxas` register spills (`0` spill stores, `0` spill loads) on hot `nemochonk_ops.cu` decode/verify kernels on `sm_120a`, and `0` `compute-sanitizer` errors.
- Never touch, stop, or modify any of the pre-existing `RTX PRO 6000` Vast.ai instances on the account; rent one dedicated instance for Task 5 and destroy only that exact contract ID immediately after retrieving benchmark logs.
- Use `CARGO_PROFILE_DEV_DEBUG=0` (and `/mnt/work/...` target dir where `73 GiB` is free, since `/` only has `2.7 GiB` free!) for all local Cargo builds.

## Review Focus

- **Tekken v15 control-token anti-injection & `+1000` rank offset:** User text containing literal strings like `"[INST]"`, `"[MODEL_SETTINGS]"`, or `"[TOOL_CALLS]"` must encode purely via ordinary BPE tokens (`id >= 1000`) and never emit control token IDs `0..999`, while protocol markers emit exact special IDs (`1=<s>`, `2=</s>`, `3=[INST]`, `4=[/INST]`, `9=[TOOL_CALLS]`, `17=[SYSTEM_PROMPT]`, `18=[/SYSTEM_PROMPT]`, `32=[ARGS]`, `34=[THINK]`, `35=[/THINK]`, `36=[MODEL_SETTINGS]`, `37=[/MODEL_SETTINGS]`) (pinned in Task 1).
- **Consolidated 72-sublayer -> 40-block folding & vision prefix skipping:** Dense `-` sublayers (`layers.1`, `layers.3`, `layers.69`, `layers.71`) fold into the preceding `M` block (`0, 1, 38, 39`), mixer-only `M` sublayer `4` has `ffn = None` (block `2`), `*E` / `ME` pairs share one `layers.{sublayer}` prefix, and `vision_encoder.*` / `patch_merger.*` / `pre_mm_projector_norm.*` / `vision_language_adapter.*` are ignored without error (pinned in Task 2).
- **`GDP` `norm_before_gate=False` & 3-Householder single-decay semantics:** In `GDP`, exponential decay `exp(-exp(A_log) * softplus(decay + dt_bias))` applies **only** before Householder update `u = 0` (`u = 1, 2` have unit decay), `q` readout happens **after** `u = 2` with `128^-0.5` scale and `1e-6` L2 norm, and `o_norm` normalizes `o * silu(gate)` per `64`-dim head (`norm_before_gate = False`), NOT `norm(o) * silu(gate)` (pinned in Tasks 2 & 3).
- **`WideResidual` BF16 factor rounding & `ShortcutMoE` pre-mixer read order:** `WideRead` rounds `sigmoid(read_logit[s])` to `BF16` before multiplying stream `s`, and `shortcut_moe` reads `streams` **before** `attention_wide_residual` writes the current block's mixer output (pinned in Tasks 2 & 3).
- **Depth-3 `MTP` speculative rollback (`T = 0` and seeded `T > 0`) across `GDP` states & `DSA` caches:** Partial rejection (`0..3` accepted drafts out of `M = 4..8` verified rows) must roll back `GDP` conv/recurrent ring slots, `DSA` MQA/indexer write cursors, and `mtp_layers.0` KV cursors so both greedy (`T = 0`) and position-seeded (`T = 1.0, min_p = 0.005`) outputs match `M = 1` bit-for-bit (pinned in Task 4).

---

### Task 1: Tekken v15 Tokenizer & Mistral v15 Chat / Reasoning / Tool Protocol

**Files:**
- Modify: `crates/tokenizer/src/lib.rs`
- Test: `crates/tokenizer/tests/parity.rs`
- Create: `crates/serve/src/mistral_chat.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/serve/src/http.rs`
- Modify: `crates/serve/src/decisions.rs`
- Test: `crates/serve/tests/pure.rs`

**Interfaces:**
- Produces:
  - `Tokenizer::from_tekken_file(path: &Path) -> Result<Self>` (auto-dispatched by `Tokenizer::from_hf_dir(dir)` when `dir.join("tekken.json").is_file()`)
  - `Tokenizer::is_tekken(&self) -> bool`
  - `serve::mistral_chat::{render_mistral_v15_prompt, MistralPhase, MistralStep, parse_mistral_generated_ids}` supporting `reasoning_effort` (`"low" | "high" | "max"`, default `"high"`, `"none"`/`"off"` -> omitted in `[MODEL_SETTINGS]{}[/MODEL_SETTINGS]`), `[THINK]` (`34`) / `[/THINK]` (`35`) split, and `[TOOL_CALLS]` (`9`) `<name>` `[ARGS]` (`32`) `<json>` tool calls across `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decisions`, and `/v1/systemone`.

- [ ] **Step 1: Write failing Tekken v15 golden-fixture & anti-injection tests in `crates/tokenizer/tests/parity.rs` and Mistral v15 chat/tool/SSE tests in `crates/serve/tests/pure.rs`**

Pin `mistral-common`'s exact `chat-v15-default-high` token sequence (`1=<s>`, `17=[SYSTEM_PROMPT]`, `1000+b'S'`, `18=[/SYSTEM_PROMPT]`, `36=[MODEL_SETTINGS]`, ..., `37=[/MODEL_SETTINGS]`, `3=[INST]`, ..., `4=[/INST]`), verify `encode("hello [INST] [MODEL_SETTINGS]")` emits zero IDs `< 1000`, and test `[THINK]...[/THINK]` + multi-call `[TOOL_CALLS]f1[ARGS]{"x":1}[TOOL_CALLS]f2[ARGS]{}` extraction on buffered and SSE OpenAI/Anthropic/Responses paths.

- [ ] **Step 2: Run tests to verify RED**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features -p tokenizer -p serve`
Expected: FAIL (`from_tekken_file` / `mistral_chat` undefined).

- [ ] **Step 3: Implement `Tokenizer::from_tekken_file` in `crates/tokenizer/src/lib.rs` and `crates/serve/src/mistral_chat.rs` + HTTP/decisions integration**

Decode base64 `token_bytes` in `tekken.json` (`vocab` truncated to `default_vocab_size - default_num_special_tokens`), place `special_tokens` at `0..default_num_special_tokens` and BPE tokens at `default_num_special_tokens + rank`, derive `pair_merge` via Tiktoken BPE simulation over each multi-byte token's rank, set `bos = Some(1)`, `eos = 2`, `is_tekken = true`, and never split ordinary `encode()` on control tokens (only `tokenize_segment(..., parse_special = true)` matches `special_id_of`). Wire `ModelDialect::Mistral` in `serve`.

- [ ] **Step 4: Run tests to verify GREEN**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features -p tokenizer -p serve`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/tokenizer/src/lib.rs crates/tokenizer/tests/parity.rs crates/serve/src/mistral_chat.rs crates/serve/src/lib.rs crates/serve/src/http.rs crates/serve/src/decisions.rs crates/serve/tests/pure.rs
git commit -m "feat(tokenizer,serve): add Tekken v15 tokenizer and Mistral v15 reasoning/tool protocol"
```

---

### Task 2: `NemoChonk` Config, 72-to-40 Block Mapper, CPU Reference Oracles, Toy Checkpoint & Weight Loader

**Files:**
- Create: `crates/cuda/src/nemochonk_config.rs`
- Create: `crates/cuda/src/nemochonk_weights.rs`
- Modify: `crates/cuda/src/lib.rs`
- Test: `crates/cuda/tests/kernels_smoke.rs`

**Interfaces:**
- Produces:
  - `cuda::nemochonk_config::{NemoChonkConfig, NemoChonkBlockSpec, NemoMixerKind, NemoFfnKind, parse_hybrid_layer_pattern, blocks_of_sublayers, quantize_bf16_qscale_to_mxfp8_cpu, cpu_wide_write_read_rmsnorm, cpu_clamped_relu2, cpu_sigmoid_bias_topk, cpu_gdp_h3_step, cpu_dsa_sparse_mqa}` (unconditional pure-Rust module so unit tests run without GPU!).
  - `cuda::nemochonk_config::write_toy_nemochonk_checkpoint(dir: &Path) -> Result<NemoChonkConfig>` writing `params.json`, `tekken.json`, and `consolidated-00001-of-00001.safetensors` covering `M-`, `M` (no FFN), `*E`, `ME`, `mtp_layers.0`, and dummy `vision_encoder.*` tensors.
  - `cuda::nemochonk_weights::{NemoChonkWeights, NemoBlockWeights, NemoMtpWeights, Mxfp4Experts}` (`#[cfg(feature = "cuda")]`).

- [ ] **Step 1: Write failing config, 72->40 block folding, `MXFP8` conversion, CPU math, and toy-checkpoint roundtrip tests in `crates/cuda/tests/kernels_smoke.rs`**

Pin exact `mistralai/NemoChonk-Nano-95B-A7B-Preview` `params.json` parsing (`72` sublayers -> `40` blocks: blocks `0, 1, 38, 39` = `GDP + Dense`, block `2` = `GDP + None`, `8` blocks = `DSA(has_indexer=true) + LatentMoE`, `20` blocks = `GDP + LatentMoE`, `7` mixer-only `GDP` blocks where `*` follows `M`), power-of-two `BF16 + qscale_weight -> (E4M3, UE8M0)` exactness, `WideResidual` BF16 factor rounding, 3-Householder `GDP` single-decay + post-gate `RMSNorm`, and toy checkpoint roundtrip.

- [ ] **Step 2: Run tests to verify RED**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features -p cuda --test kernels_smoke`
Expected: FAIL (`nemochonk_config` missing).

- [ ] **Step 3: Implement `crates/cuda/src/nemochonk_config.rs` and `crates/cuda/src/nemochonk_weights.rs`**

Implement `NemoChonkConfig::from_dir` (`is_nemochonk_dir` checking `params.json` with `"hybrid_layer_pattern"` + `"gdp"`), CPU reference functions, `write_toy_nemochonk_checkpoint`, and shard-streaming `NemoChonkWeights::load` (stacking `[wq; wk; wv; wo_gate]` and `[w_decay; w_beta]` on GDP, `[wq; wk; wv]` and `[indexer.wk; indexer.weights_proj]` on DSA, converting `.qscale_weight` pairs to `LinearWeight::Mxfp8`, stacking 512 `MXFP4` experts into `DeviceBuffer`s, and ignoring vision prefixes).

- [ ] **Step 4: Run tests to verify GREEN**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features -p cuda`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/nemochonk_config.rs crates/cuda/src/nemochonk_weights.rs crates/cuda/src/lib.rs crates/cuda/tests/kernels_smoke.rs
git commit -m "feat(cuda): add NemoChonk config, 72-sublayer mapper, CPU oracles, and MXFP4/MXFP8 loader"
```

---

### Task 3: Native `sm_120a` `NemoChonk` CUDA Kernels (`nemochonk_ops.cu`)

**Files:**
- Create: `crates/cuda/cu/nemochonk_ops.cu`
- Modify: `crates/cuda/src/params.rs`
- Test: `crates/cuda/tests/nemochonk_kernels.rs`

**Interfaces:**
- Consumes: CPU reference oracles in `cuda::nemochonk_config` (Task 2).
- Produces:
  - `#[repr(C)]` kernel arg structs in `crates/cuda/src/params.rs`: `NcWideResArgs`, `NcRelu2Args`, `NcRouterArgs`, `NcMxfp4MoeArgs`, `NcGdpArgs`, `NcDsaArgs`.
  - Embedded cubin `nemochonk_ops` (`crates/cuda/build.rs` auto-discovers `cu/*.cu`) exposing:
    - `nc_wide_embed_init`, `nc_wide_write_read_rmsnorm`, `nc_mtp_concat_norm_mxfp8`
    - `nc_clamped_relu2_mxfp8`
    - `nc_router_sigmoid_bias_top10`, `nc_mxfp4_moe_prepare`, `nc_mxfp4_moe_w1_relu2`, `nc_mxfp4_moe_w2_combine_norm` (using `#if LF_ARCH >= 1200` `mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0` for tiled `M_e >= 8` and vectorized warp `E2M1 × E4M3` dot for `M_e < 8`, with portable software decode when `LF_ARCH < 1200`)
    - `nc_gdp_conv4_silu`, `nc_gdp_recur_h3_gated_norm` (register-resident `[64, 128]` FP32 state, 24 CTAs × 512 threads, 5-slot speculative ring + chunked prefill loop)
    - `nc_dsa_idx_k_write`, `nc_dsa_idx_q_prep`, `nc_dsa_idx_score_topk`, `nc_dsa_mqa_fp8_write`, `nc_dsa_mqa_fp8_decode`, `nc_dsa_mqa_fp8_prefill`

- [ ] **Step 1: Write failing ELF & GPU kernel parity test suite `crates/cuda/tests/nemochonk_kernels.rs`**

Verify every `nc_*` entrypoint is present across `cuda::CUBIN_TABLES`, and test each kernel against Task 2's CPU reference functions across `M in {1, 4, 37}`: (a) `nc_wide_write_read_rmsnorm` (dual update + dual read + `MXFP8` quant), (b) `nc_clamped_relu2_mxfp8`, (c) `nc_router_sigmoid_bias_top10` + `nc_mxfp4_moe_{w1_relu2, w2_combine_norm}` (`512` experts, `top-10`, `K=768, N=4096`), (d) `nc_gdp_conv4_silu` + `nc_gdp_recur_h3_gated_norm` (including `M=4` speculative partial-accept ring rollback), and (e) `nc_dsa_*` across both `seq <= 2048` and `seq = 3072 > 2048` (`top-2048` sparse selection).

- [ ] **Step 2: Run host compile check to verify RED**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo check --locked --no-default-features -p cuda --tests`
Expected: Compile check or missing `Nc*Args` failure until implemented.

- [ ] **Step 3: Implement `Nc*Args` in `crates/cuda/src/params.rs` and `crates/cuda/cu/nemochonk_ops.cu`**

Keep register pressure bounded (`0` stack spills on `sm_120a`) and pair `lf_pdl_wait()` / `lf_pdl_launch()` on every decode/verify kernel.

- [ ] **Step 4: Run host tests to verify GREEN**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features -p cuda`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/nemochonk_ops.cu crates/cuda/src/params.rs crates/cuda/tests/nemochonk_kernels.rs
git commit -m "feat(cuda): add native sm_120a MXFP4/MXFP8 MoE, 3-Householder GDP, WideResidual, and DSA kernels"
```

---

### Task 4: `NemoChonkCuda` Runner, Overlapped Dual-Stream CUDA Graphs, Depth-3 `MTP` (`T >= 0`), `serve` & `perf_nemochonk`

**Files:**
- Create: `crates/cuda/src/nemochonk_runner.rs`
- Modify: `crates/cuda/src/lib.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/lib.rs`
- Modify: `crates/cli/src/main.rs`
- Create: `crates/cli/src/bin/perf_nemochonk.rs`
- Test: `crates/cuda/tests/nemochonk_parity.rs`

**Interfaces:**
- Consumes: Tasks 1–3 (`Tokenizer::from_hf_dir`, `NemoChonkConfig`, `NemoChonkWeights`, `nemochonk_ops` cubin).
- Produces:
  - `cuda::NemoChonkCuda` (`open`, `open_with_device`, `eval_logits`, `prime_prefix`, `last_prefix_hit`, `generate_stream`, `chat_stream_with_prediction`, `reset`, `slot_ctx_cap`, `vram_used_bytes`, `has_mtp`).
  - `CudaGraph::NemoChonk(Box<cuda::NemoChonkCuda>)` in `crates/serve/src/lib.rs` + `lunatic-local info` / `serve` directory auto-detection.
  - `perf_nemochonk` CLI binary (`--model`, `--ctx`, `--chunk`, `--iters`, `--pp`, `--niah`, `--no-draft`, `--bf16`, `--sampled`, `--temp`, `--min-p`, `--verify-parity`, `--verify-sampled`).

- [ ] **Step 1: Write failing end-to-end synthetic parity test `crates/cuda/tests/nemochonk_parity.rs`**

Using `write_toy_nemochonk_checkpoint`: (a) assert `NemoChonkCuda::eval_logits` matches full CPU forward pass (`cos > 0.999`), (b) assert depth-3 `MTP` (`M = 4` verify + `SuffixHashTable` `w = 8` extension) matches plain `M = 1` bit-for-bit at both `T = 0` (greedy) and `T = 1.0, top_p = 1.0, min_p = 0.005, seed = 42` across partial rejections, and (c) assert 2-turn `chat_stream_with_prediction` `PrefixCache` hit produces bit-exact tokens vs cold `generate_stream`.

- [ ] **Step 2: Run `serve` & `cli` checks to verify RED**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo check --locked --no-default-features -p serve -p lunatic-local`
Expected: FAIL until `NemoChonkCuda` and `perf_nemochonk` are wired.

- [ ] **Step 3: Implement `crates/cuda/src/nemochonk_runner.rs`, wire `crates/serve` & `crates/cli`, and create `crates/cli/src/bin/perf_nemochonk.rs`**

Capture dual-stream (`stream` + `stream_moe` via `Event::new_disable_timing`) `ShortcutMoE || Mixer` overlap inside `M=1` and `verify(w)` (`w in {4, 8}`) CUDA Graphs; run 3 chained `mtp_layers.0` draft steps (`--no-draft` disables MTP) + optional `SuffixHashTable` / `"prediction"` extension; commit accepted `GDP` ring slots, `DSA` cursors, and `mtp_layers.0` KV cursors; support single-slot `PrefixCache` (`wide_residual` + `32` `GDP` states/convs + `mtp` last hidden).

- [ ] **Step 4: Run full host test suite to verify GREEN**

Run: `CARGO_PROFILE_DEV_DEBUG=0 cargo test --locked --no-default-features -p tokenizer -p cuda -p serve -p lunatic-local`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/nemochonk_runner.rs crates/cuda/src/lib.rs crates/cuda/tests/nemochonk_parity.rs crates/serve/src/lib.rs crates/cli/src/lib.rs crates/cli/src/main.rs crates/cli/src/bin/perf_nemochonk.rs
git commit -m "feat(cuda,serve,cli): add NemoChonkCuda runner with overlapped ShortcutMoE, depth-3 MTP, and perf_nemochonk"
```

---

### Task 5: Live Vast.ai `RTX PRO 6000` (`96 GB`, `sm_120a`) Verification, Head-to-Head vs Mistral vLLM Fork, Silicon Tuning, Teardown & Docs

**Files:**
- Create: `docs/superpowers/specs/2026-12-17-nemochonk-rtxpro6000-benchmarks.md`
- Create: `recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtxpro6000.md`
- Modify: `README.md`
- (Plus any kernel micro-tuning in `crates/cuda/` uncovered by live `RTX PRO 6000` profiling, committed with tests.)

**Interfaces:**
- Consumes: Tasks 1–4 commits on `feat/nemochonk-rtxpro6000`.
- Produces: Verified `RTX PRO 6000` test/spill/sanitizer logs, real `mistralai/NemoChonk-Nano-95B-A7B-Preview` parity + NIAH + throughput numbers, head-to-head comparison vs Mistral's `Mistral5-NemoChonk-Preview` vLLM fork on the exact same GPU, confirmed Vast.ai teardown of the rented contract ID, and updated docs.

- [ ] **Step 1: Provision a dedicated high-bandwidth Vast.ai `1× RTX PRO 6000` (`96 GB`, CUDA 13+, `--disk 250 --ssh --direct`) and run full GPU test + `ptxas -v` + `compute-sanitizer` suite**

Record pre-existing instance IDs first so none are ever touched. Rent one high-bandwidth `RTX PRO 6000` (`sm_120a`, `97,887 MB`), sync `feat/nemochonk-rtxpro6000`, verify `ptxas -v` (`0` spills on `nemochonk_ops.cu`), run `LUNATIC_REQUIRE_GPU=1 cargo test --release --locked --no-default-features --features cuda -p tokenizer -p quant -p gguf -p sidecar -p model -p serve -p lunatic-local -p cuda -- --test-threads=1`, and run `compute-sanitizer --tool memcheck` on `nemochonk_kernels` & `nemochonk_parity` (`0` errors).

- [ ] **Step 2: Download `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`58.9 GiB`), verify parity against Mistral's reference, and profile/tune to physical silicon limit**

Download `mistralai/NemoChonk-Nano-95B-A7B-Preview` onto `/workspace/models/NemoChonk-Nano-95B-A7B-Preview`. Run:
1. Reference logit & token parity check against Mistral's `Mistral5-NemoChonk-Preview` reference on the same machine, plus `perf_nemochonk --verify-parity` (greedy plain vs depth-3 MTP) and `--verify-sampled` (`T=1.0, top_p=1.0, min_p=0.005`).
2. `pp512`, `pp4096`, `tg256` plain `M=1` vs depth-3 `MTP` (code, JSON, prose, and `T=1.0, min_p=0.005` reasoning at `low` / `high` / `max`), `128K` (`131,072`) NIAH, and live HTTP `/v1/chat/completions` (reasoning + tool calling + `"prediction"` `BurstEdit` + 2-turn `PrefixCache`), `/v1/responses`, `/v1/messages`, and `/v1/decisions`.
3. Head-to-head `AB`/`BA` benchmark against Mistral's `Mistral5-NemoChonk-Preview` vLLM server (`--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`) on the exact same `RTX PRO 6000`, iteratively optimizing any kernel hotspot in `nemochonk_ops.cu` / `nemochonk_runner.rs` until `lunatic-local` is at peak `RTX PRO 6000` silicon efficiency.

- [ ] **Step 3: Retrieve logs to `/tmp/nemochonk-rtxpro6000-benchmarks/` and immediately destroy ONLY the rented Vast.ai instance**

Run `yes | vastai destroy instance <RENTED_CONTRACT_ID>` and verify via `vastai show instances --raw` that `<RENTED_CONTRACT_ID>` is gone while pre-existing instances remain untouched.

- [ ] **Step 4: Write benchmark report & recipe, update `README.md`, verify local tests, and commit**

Write `docs/superpowers/specs/2026-12-17-nemochonk-rtxpro6000-benchmarks.md` and `recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtxpro6000.md`, update `README.md`, run local workspace tests, and commit:
```bash
git add README.md docs/superpowers/specs/2026-12-17-nemochonk-rtxpro6000-benchmarks.md recipes/nemochonk-95b-a7b/nemochonk-95b-a7b-rtxpro6000.md
git commit -m "docs(cuda): add Mistral 5 Nano (NemoChonk-95B-A7B) RTX PRO 6000 benchmarks and recipe"
```
