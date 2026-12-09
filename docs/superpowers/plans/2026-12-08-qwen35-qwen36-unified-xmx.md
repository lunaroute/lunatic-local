# Unified Vulkan XMX Qwen 3.5 & Qwen 3.6 Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one unified Vulkan XMX engine (`Qwen35Gpu`) supporting every Qwen 3.5 (0.8B / 2B / 4B / 9B / 27B dense; 35B-A3B / 122B-A10B MoE), Qwen 3.6 (27B dense; 35B-A3B MoE), and Qwen 3.8-27B model across chat, vision (`mmproj`), `/v1/decisions`, and `/v1/systemone`.

**Architecture:** Share one unified config (`crates/model/src/qwen35.rs`) and Vulkan XMX engine (`crates/model/src/qwen35_gpu.rs` + `qwen35_prefill.rs`) across `general.architecture ∈ {"qwen35", "qwen35moe"}`, reusing the proven `qwen4_*` XMX CoopMat GEMM/MoE, chunkwise GDN, Split-K GQA decode, FlashAttention-2 prefill, `Q8_0` KV, prefix cache, and `qwen3vl` `VisionEncoder` with small backward-compatible shader generalizations. Legacy `GpuDecode` (`crates/model/src/gpu.rs`) remains intact as non-XMX Vulkan fallback.

**Tech Stack:** Rust workspace (`model`, `kernels`, `serve`, `cli`), Vulkan 1.3 + `VK_KHR_cooperative_matrix` (`8×16×16` SIMD16 GLSL compute shaders compiled via `glslc`), `gguf`, `sidecar`, `quant`.

**Spec:** `docs/superpowers/specs/2026-12-08-qwen35-qwen36-unified-xmx-design.md`

## Global Constraints

- Target hardware: Intel Core Ultra X7 358H / Arc B390 iGPU (30 GiB UMA / 23.16 GiB Vulkan heap, `xe` DRM ~3s single-submit timeout, 48 KiB SLM). Never run two ~20 GiB server processes concurrently (`pkill -9 -x lunatic-local` between runs).
- Work inside isolated git worktree `.worktrees/qwen35-intel` on branch `feat/qwen35-intel` off `main`.
- Keep all existing `qwen4_*`, `flint_*`, `inkling_*`, `vit_*`, and `gpu_decode` tests passing with zero regressions.
- Keep `cargo check -p serve -p lunatic-local -p model --no-default-features --locked` green for CUDA-only CI; keep `cargo test --workspace --locked` green.
- All `qwen35`/`qwen35moe` checkpoints have `head_dim = 256`, `d_state = 128`, `conv_kernel = 4`, and `mrope_sections = [11, 11, 10, 0]`.

## Review Focus

1. **Models without MTP (`nextn_layers == 0`, common in community Qwen3.5/3.6 GGUFs):** must load cleanly with `has_mtp = false`, skip MTP buffers/steps, and serve plain decode + XMX prefill without panic (pinned in Task 1 & Task 4).
2. **Tied word embeddings (`output.weight` absent, e.g. Qwen3.5-0.8B / 2B / 4B):** must alias LM head to `token_embd.weight` in both decode and prefill without duplicate VRAM upload (pinned in Task 1 & Task 4).
3. **Unsloth Dynamic exotic quant tensors (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ4_NL`, `Q3_K`, `Q2_K`) in dense `UD-IQ4_XS` GGUFs:** must prefill bit-exact via `gemv.comp` `gl_WorkGroupID.y` fallback with 0 extra VRAM rather than failing unsupported format (pinned in Task 2 & Task 4).
4. **Fused `ffn_gate_up_exps.weight` vs split `ffn_gate_exps`/`ffn_up_exps` in `qwen35moe`:** both layouts must yield bit-exact SwiGLU outputs in decode and XMX prefill (pinned in Task 2 & Task 4).
5. **Variable GQA ratios (`4:1`, `6:1`, `8:1`, `16:1`) and GDN head counts (`16/16`, `16/32`, `16/48`, `16/64`) + `0x8000_0000` M-RoPE frame flag:** Split-K XMX decode, FA2 prefill, and GDN chunk prefill must all handle non-8 GQA ratios and ignore bit 31 of `frame[3]` when computing `N` (pinned in Task 2 & Task 3).

---

### Task 1: Unified `Qwen35Config` & CPU Reference Oracle

**Files:**
- Create: `crates/model/src/qwen35.rs`
- Modify: `crates/model/src/lib.rs` (export `pub mod qwen35;`)

**Interfaces:**
- Consumes: `gguf::Gguf`, `quant::{dequant_row, Canonical}`
- Produces:
  - `pub enum Qwen35Ffn { Dense { n_ff: u32 }, Moe { n_expert: u32, n_expert_used: u32, n_ff_exp: u32, n_ff_shexp: u32, expert_weights_scale: f32, fused_gate_up: bool } }`
  - `pub struct Qwen35Config` with `from_gguf(g: &Gguf) -> Result<Self>`, `n_layer(&self) -> u32`, `is_moe(&self) -> bool`, `n_gdn(&self) -> u32`, `n_attn(&self) -> u32`, `key_dim(&self) -> u32`, `val_dim(&self) -> u32`, `conv_dim(&self) -> u32`, `output_weight_name(&self) -> &'static str`, `has_mtp_block(&self) -> bool`
  - `pub fn qwen35_cpu_step(g: &Gguf, cfg: &Qwen35Config, state: &mut Qwen35CpuState, tok: u32, pos: u32) -> Result<Vec<f32>>` (pure-Rust F32 reference oracle for both dense & MoE!)

- [ ] **Step 1: Write unit tests in `crates/model/src/qwen35.rs`** covering:
  - `qwen35` dense config parsing (`tie_word_embeddings` when `output.weight` missing, `nextn_layers == 0`, explicit `attention.recurrent_layers` mask).
  - `qwen35moe` config parsing (auto-detecting `fused_gate_up` vs split `ffn_gate_exps`/`ffn_up_exps`, `full_attention_interval = 4`, `n_gdn = 30`, `n_attn = 10`).
- [ ] **Step 2: Run `cargo test -p model --lib qwen35 --offline` and verify it fails (module missing).**
- [ ] **Step 3: Implement `crates/model/src/qwen35.rs` and export `pub mod qwen35;` in `crates/model/src/lib.rs`.**
  - Match `llama.cpp/src/models/qwen35.cpp` & `qwen35moe.cpp` exactly: `LLM_NORM_RMS`, split `attn_qkv` + `attn_gate`, `ssm_conv1d` + SiLU + L2-norm + `g = -exp(a) * softplus(alpha + dt)` (note: GGUF `ssm_a` is already `-exp(A_log)`), DeltaNet `khead = h % n_k_heads`, gated RMSNorm `rms(o, ssm_norm) * silu(z)`, gated attention `attn_q` `[Q | gate]` + `q_norm`/`k_norm` + partial NeoX RoPE (`rope_dims = 64`), dense SwiGLU OR softmax top-k renorm MoE + sigmoid `ffn_gate_inp_shexp` shared expert.
- [ ] **Step 4: Run `cargo test -p model --lib qwen35 --offline` and verify PASS.**
- [ ] **Step 5: Commit** (`feat(model): add unified Qwen35Config and CPU oracle for qwen35 + qwen35moe`).

---

### Task 2: Backward-Compatible Shader Generalizations & Kernel Parity Tests

**Files:**
- Modify: `crates/vk/shaders/qwen4_mm.comp` (add `FMT = 8` `Q4_MM_IQ4XS`)
- Modify: `crates/vk/shaders/qwen4_moe_mm.comp` (add `FMT = 4` `Q4_MOE_Q6K`, `FMT = 5` `Q4_MOE_Q8`)
- Modify: `crates/vk/shaders/gemv.comp` (add 3-line `uint tok = gl_WorkGroupID.y;` batch offset for exotic dense UD quant prefill fallback)
- Modify: `crates/vk/shaders/qwen4_qsa_dec_xmx.comp` (generalize `SPEC_OP = 0` to dynamic `gqa = pc.n_head / pc.n_kv` across `q_blk = 0..ceil(gqa/8)`)
- Modify: `crates/vk/shaders/qwen4_qsa_fa.comp` & `crates/vk/shaders/qwen4_gdn_chunk.comp` (mask `fr.u[3] & 0x7FFFFFFFu`)
- Modify: `crates/vk/shaders/qwen4_ops.comp` & `crates/vk/shaders/qwen4_pf_ops.comp` (add `Q4_OP_RMS_NORM_Q`, `PF_OP_RMS_NORM_F16`, fused `gate_up` flag on `SWIGLU`, split-QKV flag on `GDN_CONV_SILU`)
- Modify: `crates/kernels/src/qwen4.rs` (export `Q4_MM_IQ4XS`, `Q4_MOE_Q6K`, `Q4_MOE_Q8`, `Q4_OP_RMS_NORM_Q`, `PF_OP_RMS_NORM_F16`)
- Create: `crates/kernels/tests/qwen35_ops.rs`

**Interfaces:**
- Consumes: existing `qwen4_*` + `gemv` Vulkan pipelines in `crates/kernels/src/qwen4.rs` and `crates/kernels/src/lib.rs`
- Produces:
  - `Q4_MM_IQ4XS = 8`, `Q4_MOE_Q6K = 4`, `Q4_MOE_Q8 = 5`
  - `Q4_OP_RMS_NORM_Q = 16` (`b0=h [M, E]`, `b1=norm_w [E]`, `b2=out_f32 [M, E]`, `b3=out_q8`, `b4=out_sa`, `b5=res_add_opt`; `a0=E`, `a1=add_res_before_norm(0|1)`, `f0=eps`)
  - `PF_OP_RMS_NORM_F16 = 14` (`b0=h [N, E]`, `b1=sub_opt [N, E]`, `b2=norm_w [E]`, `b3=out_f16 [N, E/2 u32]`, `b4=out_f32_opt [N, E]`; `a0=E`, `a1=add_sub(0|1)`, `a2=write_f32(0|1)`, `f0=eps`)
  - `Q4_OP_SWIGLU_Q` & `PF_OP_SWIGLU_F16`: `a2 == 1` selects fused contiguous `[gate[n_ff] | up[n_ff]]` in `b0`
  - `Q4_OP_GDN_CONV_SILU` & `PF_OP_GDN_CONV_SILU`: `a4 == 1` reads contiguous `qkv[conv_dim]` directly (skipping `qkvz` de-interleave)
  - `qwen4_qsa_dec_xmx.comp`: `Dispatch: (split_k, M * n_kv * ceil(gqa / 8), 1)` where `gqa = n_head / n_kv`; `top_blk = 0x7FFFFFFF` runs dense causal attention.

- [ ] **Step 1: Write GPU-vs-CPU parity tests in `crates/kernels/tests/qwen35_ops.rs`** testing:
  - `Q4_MM_IQ4XS` (`M=128, N=77, K=512`), `Q4_MOE_Q6K`, `Q4_MOE_Q8` (`max_abs < 1e-2` vs CPU f64)
  - `gemv.comp` batched `gy = 5` (`IQ3_S`, `Q3_K`, `IQ4_NL`, `max_abs < 1e-3`)
  - `qwen4_qsa_dec_xmx` dense (`top_blk = 0x7FFFFFFF`, `KV_Q8 = 1`) for **all 4 GQA ratios**: `8/2 (4:1)`, `24/4 (6:1)`, `16/2 (8:1)`, `32/2 (16:1)` (`max_abs < 2e-2`)
  - `Q4_OP_RMS_NORM_Q`, `PF_OP_RMS_NORM_F16`, fused `gate_up` SwiGLU, and split-QKV `GDN_CONV_SILU` (`max_abs < 1e-3`)
- [ ] **Step 2: Run `cargo test --release -p kernels --test qwen35_ops --offline` and verify it fails to compile.**
- [ ] **Step 3: Implement the minimal shader & wrapper changes in `crates/vk/shaders/` and `crates/kernels/src/qwen4.rs`.**
- [ ] **Step 4: Run `cargo test --release -p kernels --test qwen35_ops --test qwen4_ops --test qwen4_mm --test flint_ops --test vit_ops --offline` and verify ALL pass.**
- [ ] **Step 5: Commit** (`feat(kernels): generalize XMX GEMM/MoE, Split-K GQA decode, and RMS/GDN/SwiGLU ops for Qwen3.5/3.6`).

---

### Task 3: Unified `Qwen35Gpu` Decode + Batched XMX Prefill + Prefix Cache + MTP + Vision

**Files:**
- Create: `crates/model/src/qwen35_gpu.rs`
- Create: `crates/model/src/qwen35_prefill.rs`
- Modify: `crates/model/src/lib.rs` (add `#[cfg(feature = "vulkan")] pub mod qwen35_gpu; #[cfg(feature = "vulkan")] mod qwen35_prefill;`)

**Interfaces:**
- Consumes: `Qwen35Config`, `qwen4_*` kernels (Task 2), `crate::vision::InputSegment`, `crate::sample::{SampleCfg, Rng, sample_logits}`
- Produces: `pub struct Qwen35Gpu` with:
  - `pub cfg: Qwen35Config`, `pub has_mtp: bool`, `pub kv_q8: bool`
  - `pub fn new(g: &Gguf, cfg: &Qwen35Config, sc: &Sidecar, gpu: &Gpu, ctx: u32, batch_m: usize, load_mtp: bool) -> Result<Self>`
  - `pub fn reset_state(&mut self, gpu: &Gpu) -> Result<()>`
  - `pub fn restore_prefix_or_reset(&mut self, gpu: &Gpu, tokens: &[u32], with_mtp: bool) -> Result<usize>`
  - `pub fn prime_prefix(&mut self, gpu: &Gpu, prefix: &[u32]) -> Result<usize>`
  - `pub fn step(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, f64)>`
  - `pub fn step_logits(&mut self, gpu: &Gpu, tok: u32, pos: u32) -> Result<(u32, Vec<f32>, f64)>`
  - `pub fn eval_logits(&mut self, gpu: &Gpu, ids: &[u32]) -> Result<(Vec<f32>, usize)>`
  - `pub fn generate_stream(&mut self, gpu: &Gpu, prompt: &[u32], max_new: usize, sample: Option<(&SampleCfg, u64)>, sink: &mut dyn FnMut(u32) -> bool) -> Result<usize>`
  - `pub fn generate_stream_mtp(&mut self, gpu: &Gpu, prompt: &[u32], max_new: usize, n_draft: usize, sink: &mut dyn FnMut(u32) -> bool) -> Result<usize>`
  - `pub fn eval_logits_mm(&mut self, gpu: &Gpu, segs: &[crate::vision::InputSegment<'_>]) -> Result<(Vec<f32>, usize)>`
  - `pub fn generate_stream_mm(&mut self, gpu: &Gpu, segs: &[crate::vision::InputSegment<'_>], max_new: usize, sample: Option<(&SampleCfg, u64)>, sink: &mut dyn FnMut(u32) -> bool) -> Result<usize>`

- [ ] **Step 1: Implement `crates/model/src/qwen35_prefill.rs`** (batched XMX CoopMat prefill graph `Qwen35Prefill`, `PF_CHUNK = 2048` adaptive cap for long ctx, supporting dense SwiGLU + MoE split/fused `gate_up` + exotic `gemv.comp` fallback + XMX `qwen4_gdn_chunk` + XMX `qwen4_qsa_fa` + 3D M-RoPE `frame[8..]` table + optional MTP KV warm-up).
- [ ] **Step 2: Implement `crates/model/src/qwen35_gpu.rs`** (`Qwen35Gpu` decode graph `M=1`/`M=2`, auto `Q8_0` KV when `ctx > 8192` or `n_embd >= 4096` or MoE, tied-embedding support, optional MTP `nextn` block with fallback `shared_head_norm`/`output`, 4-slot GPU-resident GDN+conv prefix cache, and multimodal `eval_logits_mm`/`generate_stream_mm` with `mrope_delta`).
- [ ] **Step 3: Write hardware parity test `crates/model/tests/qwen35_gpu.rs`** (`#[ignore]`):
  - Dense test on on-disk `models/Qwen3.8-27B-UD-IQ4_XS.gguf`: verify 24/24 bit-exact greedy parity vs `GpuDecode`, XMX prefill vs serial `M=1` exact match, prefix-cache Turn-2 exact match, and `M=2` MTP exact match vs plain `M=1`!
  - MoE test on `models/Qwen3.6-35B-A3B-*.gguf` (skipped cleanly if absent): verify GPU logits vs `qwen35_cpu_step` (`cos > 0.9999`), XMX prefill vs `M=1` exact match, prefix-cache Turn-2 exact match, and MTP exact match if `nextn_layers == 1`.
- [ ] **Step 4: Run `cargo check -p model --offline` and `cargo check -p model --no-default-features --offline`, then run `Qwen3.8-27B` parity test on Arc B390 and confirm 24/24 bit-exact PASS!**
- [ ] **Step 5: Commit** (`feat(model): implement unified Vulkan XMX Qwen35Gpu engine for dense and MoE`).

---

### Task 4: Wire `Qwen35Gpu` into `serve` & `cli` + Fix `--no-mmproj` Flag Parsing

**Files:**
- Modify: `crates/serve/src/lib.rs` (add `ModelGraph::Qwen35(model::qwen35_gpu::Qwen35Gpu, usize)`, route `"qwen35"` & `"qwen35moe"` to `Qwen35Gpu` when `gpu.coopmat.supported`, keep `GpuDecode` fallback for non-XMX dense `"qwen35"`)
- Modify: `crates/cli/src/main.rs` (add `"--no-mmproj"` to `parse_positional` bool-flags + update `usage()` with `[--mmproj <path>] [--no-mmproj]`; update `budget.rs` / `info` if `qwen35moe` metadata needed)
- Modify: `crates/cli/src/budget.rs` (support `qwen35moe` in `lunatic-local info`)
- Test: `crates/serve/tests/pure.rs` (add CLI positional test verifying `--no-mmproj` before `<model.gguf>` parses cleanly)

**Interfaces:**
- Consumes: `model::qwen35::Qwen35Config`, `model::qwen35_gpu::Qwen35Gpu` (Task 3)
- Produces: HTTP serving of `qwen35` and `qwen35moe` across `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, `/v1/systemone`, and `/v1/models` (`vision: true` when `mmproj` loaded)

- [ ] **Step 1: Add `--no-mmproj` positional parsing test in `crates/cli/src/lib.rs` (or `serve/tests/pure.rs`), verify it fails before fix.**
- [ ] **Step 2: Wire `ModelGraph::Qwen35` in `crates/serve/src/lib.rs`, fix `--no-mmproj` in `crates/cli/src/main.rs`, and support `qwen35moe` in `crates/cli/src/budget.rs`.**
- [ ] **Step 3: Run `cargo test --workspace --locked --offline` and `cargo check -p serve -p lunatic-local -p model --no-default-features --locked --offline` and verify ALL pass.**
- [ ] **Step 4: Commit** (`feat(serve,cli): wire unified Qwen35Gpu for qwen35/qwen35moe and fix --no-mmproj flag`).

---

### Task 5: Live Arc B390 E2E Verification, Benchmarks (Dense + MoE + Vision) & Docs

**Files:**
- Modify: `README.md` (add Qwen3.6-35B-A3B & Qwen3.5 dense/MoE Arc B390 benchmarks, XMX dense 27B speedup, and serve quick-start examples)

- [ ] **Step 1: Download real test checkpoints into `models/`** (one-time, disk has 747 GB free):
  - **MoE:** `unsloth/Qwen3.6-35B-A3B-GGUF` (`UD-IQ4_XS` or `Q4_K_M`, ~19–21 GB) + `mmproj-F16.gguf` (~0.9 GB)
  - **Small dense (tied embd + `nextn_layers == 0` / `GQA 4:1`):** `unsloth/Qwen3.5-4B-GGUF` (`Q4_K_M`, ~2.7 GB) + `mmproj-F16.gguf` (~0.8 GB)
- [ ] **Step 2: Run hardware parity & perf checks (ONE process at a time, `pkill -9 -x lunatic-local` between runs!):**
  - `Qwen3.8-27B` (dense `qwen35`, `6:1` GQA, `IQ4_XS` + UD exotic quants, `mmproj`): verify 24/24 parity + measure XMX `/v1/decisions` speedup (was `26.3 s`, target `~1.5–3 s`!) + vision `/v1/systemone` incl. `box`.
  - `Qwen3.5-4B` (dense `qwen35`, `4:1` GQA, tied embeddings, `mmproj`): verify CPU oracle parity + live `/v1/chat/completions`, `/v1/decisions`, `/v1/systemone` (text + vision `box`).
  - `Qwen3.6-35B-A3B` (MoE `qwen35moe`, `8:1` GQA, 256 experts + shared expert, `mmproj`): verify CPU oracle parity + `pp512`/`pp2048`/`tg128`/prefix-cache perf + live multimodal `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, `/v1/systemone` (incl. `box`).
- [ ] **Step 3: Update `README.md` with measured Arc B390 numbers, run final `cargo test --workspace --locked`, commit, push PR, watch Vulkan + CUDA `sm_120a` CI to green, merge, and clean up worktree.**
