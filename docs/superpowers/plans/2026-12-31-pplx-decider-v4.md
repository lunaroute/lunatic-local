# Pure Decision Stack (`pplx-decider-v4`) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add native Apple Silicon Metal + Linux Vulkan pure decision stack support for Perplexity's `pplx-decider-v1.3` (27B) and `pplx-decider-flash-v1.3` (5B) checkpoints (protocol v4 `noul`/`choice`/`score`, text + multimodal images up to 1.6 MP), loadable from either HF safetensors directories (with optional `bf16`/`q8_0`/`q4_1` on-load quantization) or converted `pplx-decider-v4` GGUF files.

**Architecture:** Mirrors `NemotronDecision` (`nemotron_decision.rs` / `nemotron_decision_gpu.rs` / `ModelGraph::NemotronDecision`): a dedicated decision-only `PplxDeciderGpu` engine with zero KV cache that reuses `qwen4_mm` (all 24 `.qsc` formats), `qwen4_pf_ops` + `qwen4_gdn_chunk` (causal Gated DeltaNet with bit-30 segmented context-restart), `nemotron_decision_attn` (extended cleanly to `HD = 256` bidirectional segment FA2), 2 new fused Qwen3.5 full-attention ops in `nemotron_decision_ops`, and `VisionEncoder` (`qwen3vl_merger` with GGUF `min_pixels`/`max_pixels`). HF safetensors directories import once into a local `.gguf` + `.qsc` (+ optional `.mmproj.gguf`) cache following `dory2_hf.rs`.

**Tech Stack:** Rust workspace (`crates/model`, `crates/kernels`, `crates/vk`, `crates/serve`, `crates/cli`), Apple Silicon Metal 3/4 (`.metal`), Vulkan 1.3 GLSL (`.comp`), GGUF + `.qsc` sidecar, `safetensors`.

**Spec:** `docs/superpowers/specs/2026-12-31-pplx-decider-v4-design.md`

## Global Constraints

- macOS Metal threadgroup memory per kernel must remain strictly `< 32,768` bytes (`BR = 16, BC = 32` at `HD = 256` = `28.5 KiB`).
- Keep Metal (`.metal`) and Vulkan (`.comp`) shaders in strict lockstep with identical push-constant ABIs and specialization constant IDs; verify via `cargo check --workspace --tests --locked --features metal` (which validates GLSL syntax in `crates/kernels/build.rs`).
- Zero regressions to existing generative `qwen35`/`qwen35moe` or `NemotronDecision` (`HD <= 128`) paths.
- Never silently route a `pplx-decider-v4` GGUF through a generative chat engine; `serve` and `proxy` must treat it as decision-only (`surfaces: ["decisions", "systemone"]`, HTTP 400 on chat/responses/messages/completions).
- No new Cargo dependencies; reuse existing `gguf`, `quant`, `sidecar`, `tokenizer`, `serde_json`, `sha2`, `half`, `bytemuck`, `image`.
- Update `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` in lockstep whenever adding model rows.

## Review Focus

1. **Special-token injection in untrusted state/question text:** If user text contains literal `<|fim_suffix|>`, `<|fim_middle|>`, or `<|im_end|>`, it must be escaped with full-width brackets (`＜`/`＞`) before tokenization so it never creates spurious readout markers or breaks chunk boundaries (pinned in Task 5).
2. **HF RMSNorm `+1.0` offset & `A_log` sign:** Qwen3.5 HF `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, and `model.norm` store `w - 1` (requiring `+1.0` on import), while `linear_attn.norm` does NOT add `1.0`, and `ssm_a = -exp(A_log)` (pinned in Task 4).
3. **`Separate` order invariance & `Isolated` GDN restart isolation:** Reversing question order in `Separate` mode must produce `0.000000` logit delta; in `Isolated` mode, question `i > 0` must restart GDN from context's final `(gdn_state, gdn_conv)` without leaking question `i - 1`'s recurrent state (pinned in Tasks 1 and 3).
4. **Null state, default instructions & `noul` option order (`[false, true]`):** `state: null` (image-only questions) must render as `"null"` without 400; omitted `instructions` defaults to `"Choose the best matching option."`; `noul` maps `A = false`, `B = true` and returns `noul = P(B)` after single-temperature softmax over `[0, 1]` only (pinned in Task 5).
5. **1.6 MP vision scratch bounds without regressing 768×768 projectors:** `VisionConfig::from_gguf` must keep `768×768` default when `clip.vision.image_max_pixels` is absent and scale `max_pos` safely up to `1,638,400` pixels (`6,400` patches / `1,600` tokens) when present (pinned in Task 3).

---

### Task 1: Config, Detection, Batch Packing & CPU F32 Oracle

**Files:**
- Create: `crates/model/src/pplx_decider.rs`
- Modify: `crates/model/src/lib.rs`
- Test: `crates/model/tests/pplx_decider.rs`

**Interfaces:**
- Consumes: `crate::qwen35::{Qwen35Config, Qwen35Ffn}`, `crate::nemotron_decision::DecisionSegment`, `gguf::Gguf`, `quant::{Canonical, dequant_row}`.
- Produces:
  - `pub enum PplxDeciderMode { Separate, Isolated }` (`from_env() -> Self`)
  - `pub struct PplxDeciderConfig { pub qwen35: Qwen35Config, pub temperature: f32, pub codes: Vec<String>, pub min_pixels: usize, pub max_pixels: usize, pub marker_token: String, pub separator_token: String, pub has_compact_readout: bool }`
  - `pub fn is_pplx_decider_v4_gguf(g: &Gguf) -> bool`
  - `pub fn canonical_pplx_codes() -> Vec<String>` (255 codes: `A..Z`, `AA..` matching Perplexity's `decision_config.json`)
  - `pub fn read_pplx_readout_weights_f32(g: &Gguf, cfg: &PplxDeciderConfig, code_token_ids: &[u32]) -> Result<Vec<f32>>` (returns `[n_codes * n_embd]` F32 from `readout.weight` if present, else rows of `output.weight` at `code_token_ids`)
  - `pub struct PackedPplxBatch { pub token_indices: Vec<usize>, pub mrope_pos: Vec<[u32; 3]>, pub attn_segments: Vec<DecisionSegment>, pub gdn_ctx_len: usize, pub gdn_seg_starts: Vec<usize>, pub readout_positions: Vec<u32>, pub isolated: bool }`
  - `pub fn pack_pplx_batch(mode: PplxDeciderMode, ctx_len: usize, ctx_mrope: &[[u32; 3]], suffix_lens: &[usize]) -> PackedPplxBatch`
  - `pub struct PplxDeciderCpu` with `eval_readouts(&self, g: &Gguf, embeds_f32: &[f32], batch: &PackedPplxBatch, readout_weights_f32: &[f32]) -> Result<Vec<Vec<f32>>>`

- [ ] **Step 1: Write failing tests in `crates/model/tests/pplx_decider.rs`**

Add a synthetic tiny `pplx-decider-v4` GGUF builder (`n_layer = 4`: layers 0,1,2 GDN + layer 3 noncausal full attention with `n_embd = 64, n_ff = 128, n_head = 2, n_kv = 1, head_dim = 256, rope_dims = 64, rope_sections = [11, 11, 10, 0], d_state = 16, n_group = 2, dt_rank = 4, conv_kernel = 4, n_codes = 8`) and test:
- `pplx_decider_detects_v4_and_rejects_causal_qwen35`
- `pplx_decider_cpu_separate_order_invariance_and_isolated_q1_equivalence`:
  - `Separate` with `[s0, s1, s2]` vs reversed `[s2, s1, s0]` yields exact `0.0` diff per question.
  - `Q = 1` in `Separate` vs `Isolated` yields `max_abs_diff < 1e-6`.
  - `Isolated` with `[s0, s1]` vs `[s0, s2]` keeps `s0`'s GDN recurrence independent of `s1`/`s2` (differing only through bidirectional full-attention context-to-question coupling).
  - Non-trivial 3D M-RoPE positions (`[t, y, x]` with `y != t` / `x != t`) produce finite, deterministic readouts distinct from 1D positions.

- [ ] **Step 2: Run test to verify failure**

Run: `cargo test --locked -p model --test pplx_decider`
Expected: FAIL (module `pplx_decider` does not exist).

- [ ] **Step 3: Implement `crates/model/src/pplx_decider.rs` and export in `crates/model/src/lib.rs`**

Implement detection, config parsing (handling both `qwen35.decision.type = "pplx-decider-v4"` and `!causal` + `readout.weight`), canonical 255-code generator (`A..Z`, `AA..`, stopping at 255), readout weight extraction (`readout.weight` or sparse rows of `output.weight`), `pack_pplx_batch`, and `PplxDeciderCpu` (embedding slice input, causal GDN with `Separate` zero-start per sequence and `Isolated` context-restart per question block, noncausal output-gated full attention with Q/K RMSNorm + partial interleaved 3D M-RoPE + `DecisionSegment` mask, SwiGLU MLP, final RMSNorm + readout dot product).

- [ ] **Step 4: Run test to verify pass**

Run: `cargo test --locked -p model --test pplx_decider`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/pplx_decider.rs crates/model/src/lib.rs crates/model/tests/pplx_decider.rs
git commit -m "model: add pplx-decider-v4 config, packing, and CPU F32 oracle"
```

---

### Task 2: GPU Shaders for `HD = 256` Bidirectional Attention & Qwen3.5 Full-Attention Prep/Gate

**Files:**
- Modify: `crates/vk/metal_shaders/nemotron_decision_attn.metal`
- Modify: `crates/vk/shaders/nemotron_decision_attn.comp`
- Modify: `crates/vk/metal_shaders/nemotron_decision_ops.metal`
- Modify: `crates/vk/shaders/nemotron_decision_ops.comp`
- Modify: `crates/kernels/src/nemotron_decision.rs`
- Modify: `crates/model/src/nemotron_decision_gpu.rs` (update `attn_br` call if signature changes)
- Test: `crates/model/tests/pplx_decider.rs` (GPU kernel unit tests)

**Interfaces:**
- Consumes: `vk::{Buf, Gpu, Pipe}`, existing `PcNdOp` / `PcNdAttn` ABIs.
- Produces in `crates/kernels/src/nemotron_decision.rs`:
  - `pub const ND_OP_Q35_Q_NORM_MROPE_F16: u32 = 5;` (`a0=n_head, a1=head_dim, a2=rope_dims, a3=packed_sections (s0 | s1<<8 | s2<<16), a4=n_tok, f0=eps, f1=rope_base`; bindings: `b0=q_full (f32)`, `b1=q_norm (f32)`, `b2=mrope_pos (u32[n_tok*3])`, `b3=q_f16 (u32)`, `b4=gate_f16 (u32)`)
  - `pub const ND_OP_Q35_KV_NORM_MROPE_F16: u32 = 6;` (`a0=n_kv, a1=head_dim, a2=rope_dims, a3=packed_sections, a4=n_tok, f0=eps, f1=rope_base`; bindings: `b0=k_in (f32)`, `b1=v_in (f32)`, `b2=k_norm (f32)`, `b3=mrope_pos (u32[n_tok*3])`, `b4=k_f16 (u32)`, `b5=v_f16 (u32)`)
  - `pub const ND_OP_Q35_ATTN_GATE_F16: u32 = 7;` (`a0=total_half2_pairs`; bindings: `b0=attn_f16 (u32)`, `b1=gate_f16 (u32)`, `b2=out_f16 (u32)`)
  - `pub fn attn_br_for_hd(head_dim: u32) -> u32` (macOS: `16` when `head_dim > 128`, else `32`; Vulkan: `16`)
  - `pub fn pipe_nd_attn(gpu: &Gpu, head_dim: u32, q_f16: &Buf, k_f16: &Buf, v_f16: &Buf, out_f16: &Buf, seg_table: &Buf) -> Result<Pipe>` (passes `(0, head_dim)` and `(1, br)` specialization constants on Metal, `(0, head_dim)` on Vulkan).

- [ ] **Step 1: Write failing kernel parity test in `crates/model/tests/pplx_decider.rs`**

Add `pplx_decider_nd_attn_hd256_matches_cpu` (tests `pipe_nd_attn` at `head_dim = 256` with multi-segment `DecisionSegment` including both `k0` and `k1` spans, `n_head = 4, n_kv = 2, n_tok = 41` — non-multiple of tile size — against naive F32 CPU attention, asserting `max_abs_diff < 5e-3`). Also add `pplx_decider_q35_mrope_and_gate_ops_match_cpu` testing ops 5, 6, 7 with 3D M-RoPE `[11, 11, 10]` at `head_dim = 256, rope_dims = 64`.

- [ ] **Step 2: Run test to verify failure**

Run: `cargo test --locked --features metal -p model --test pplx_decider pplx_decider_nd_attn_hd256`
Expected: FAIL (missing ops 5/6/7 and `HD = 256` shader overflow/compile failure).

- [ ] **Step 3: Update Metal + Vulkan shaders and `crates/kernels/src/nemotron_decision.rs`**

- `nemotron_decision_attn.metal`: parameterize `BR` via `SPEC_1` (`32u` default, `16u` when `HD == 256u`). For `BR == 16u`, map 8 simdgroups as `sg_m = sg & 1u`, `sg_d = sg >> 1u` (`4` d-slices of `HD / 4`, `D_TILES = (HD >> 2u) >> 3u`), keeping `threadgroup` memory at `28.5 KiB < 32 KiB`. Keep `BR == 32u` unchanged for `HD <= 128`.
- `nemotron_decision_attn.comp`: support `HD <= 256` by using `BC = (HD > 128u) ? 16u : 32u`, `shared uint sh_K[16][128]` / `sh_V[16][128]` when `HD > 128u` (or `const uint P_MAX = 4u` with `BC = 16u` at `HD > 128u`, staying within `16 KiB` shared memory).
- `nemotron_decision_ops.metal` & `nemotron_decision_ops.comp`: add ops 5 (`Q_NORM_MROPE_F16`), 6 (`KV_NORM_MROPE_F16`), 7 (`ATTN_GATE_F16`) with exact interleaved 3D M-RoPE section mapping (`sections = [11, 11, 10]`, matching `crates/vk/metal_shaders/qwen4_qsa.metal`!).
- Update `crates/kernels/src/nemotron_decision.rs` and `crates/model/src/nemotron_decision_gpu.rs` to use `attn_br_for_hd`.

- [ ] **Step 4: Run kernel tests & existing `nemotron_decision` tests**

Run: `cargo test --locked --features metal -p model --test pplx_decider --test nemotron_decision`
Expected: PASS (both new `HD = 256` / M-RoPE tests and all existing NemotronDecision tests pass).

- [ ] **Step 5: Commit**

```bash
git add crates/vk/metal_shaders/nemotron_decision_attn.metal crates/vk/shaders/nemotron_decision_attn.comp crates/vk/metal_shaders/nemotron_decision_ops.metal crates/vk/shaders/nemotron_decision_ops.comp crates/kernels/src/nemotron_decision.rs crates/model/src/nemotron_decision_gpu.rs crates/model/tests/pplx_decider.rs
git commit -m "kernels: extend bidirectional decision attention to HD=256 and add Qwen3.5 M-RoPE/gate ops"
```

---

### Task 3: Vision 1.6 MP Bounds & `PplxDeciderGpu` Engine (Metal + Vulkan)

**Files:**
- Modify: `crates/model/src/vision.rs`
- Create: `crates/model/src/pplx_decider_gpu.rs`
- Modify: `crates/model/src/lib.rs`
- Test: `crates/model/tests/pplx_decider.rs`

**Interfaces:**
- Consumes: Task 1 (`PplxDeciderConfig`, `PackedPplxBatch`, `PplxDeciderCpu`, `read_pplx_readout_weights_f32`), Task 2 (`pipe_nd_attn`, `pipe_nd_op`, `attn_br_for_hd`, ops 0..7), `kernels::qwen4::{canonical_mm_fmt, pipe_q4_mm_acc, pipe_q4_pf_op, pipe_q4_gdn_chunk, PF_OP_GDN_CONV_SILU, PF_OP_GDN_AB, PF_OP_GDN_NORM_GATE_F16}`, `sidecar::Sidecar`.
- Produces:
  - `crates/model/src/vision.rs`: `VisionConfig::from_gguf` reads optional `clip.vision.image_min_pixels` / `clip.vision.image_max_pixels` for `VisionArch::Qwen3Vl` and scales `max_pos` accordingly.
  - `crates/model/src/pplx_decider_gpu.rs`:
    - `pub struct PplxDeciderGpu`
    - `pub fn new(g: &Gguf, cfg: &PplxDeciderConfig, sc: &Sidecar, gpu: &Gpu, max_ctx: usize) -> Result<Self>`
    - `pub fn eval_readouts(&mut self, gpu: &Gpu, embeds_f32: &[f32], batch: &PackedPplxBatch, readout_weights_f32: &[f32]) -> Result<Vec<Vec<f32>>>`
    - `pub fn embed_tokens(&self, g: &Gguf, ids: &[u32]) -> Result<Vec<f32>>` (or embeds from pre-uploaded / GGUF `token_embd.weight` and splices optional `EncodedImage` slices).
    - `pub fn backend_summary(&self) -> &'static str`

- [ ] **Step 1: Write failing GPU vs CPU parity tests in `crates/model/tests/pplx_decider.rs`**

Add:
- `pplx_decider_gpu_matches_cpu_separate_and_isolated`: builds sidecar from the synthetic 4-layer `pplx-decider-v4` GGUF (`n_embd = 64, head_dim = 256, rope_dims = 64, d_state = 16, conv_kernel = 4`), runs `PplxDeciderGpu::eval_readouts` vs `PplxDeciderCpu::eval_readouts` in:
  1. `Separate` with 3 questions (`max_abs_diff < 5e-3`, reversed question order delta == `0.0`),
  2. `Isolated` with 1 question (`max_abs_diff < 5e-3` vs `Separate`) and 3 questions (`max_abs_diff < 5e-3` vs CPU `Isolated`),
  3. 3D M-RoPE multimodal embeddings spliced into context (`max_abs_diff < 5e-3` vs CPU).
- `vision_qwen3vl_respects_gguf_min_max_pixels`: verifies `VisionConfig::from_gguf` keeps `64*64..768*768` default when keys are absent, and honors `clip.vision.image_min_pixels = 65536` / `clip.vision.image_max_pixels = 1_638_400` when present.

- [ ] **Step 2: Run test to verify failure**

Run: `cargo test --locked --features metal -p model --test pplx_decider pplx_decider_gpu`
Expected: FAIL (`pplx_decider_gpu` does not exist).

- [ ] **Step 3: Implement `VisionConfig` pixel bounds in `crates/model/src/vision.rs` and `PplxDeciderGpu` in `crates/model/src/pplx_decider_gpu.rs`**

Key design details for `PplxDeciderGpu`:
- Upload trunk projections via `qwen4_mm` (`pipe_q4_mm_acc`), mirroring `NemotronDecisionGpu::NdDenseW`.
- Allocate **one** shared transient `(gdn_state, gdn_conv)` scratch pair (reused layer-by-layer) — zero per-layer KV or SSM cache!
- In each GDN layer:
  - `Separate` (or single sequence): zero `(gdn_state, gdn_conv)` before each sequence, run `PF_OP_GDN_CONV_SILU` + `PF_OP_GDN_AB` + `qwen4_gdn_chunk` + `PF_OP_GDN_NORM_GATE_F16` + `ssm_out` matmul (pack all separate sequences with bit-30 segmented mode starting from zero state, OR loop per sequence if `total > max_batch`).
  - `Isolated`: zero `(gdn_state, gdn_conv)`, run context `[0..gdn_ctx_len)` (writing context's final recurrent state into the single scratch pair), then run `[gdn_ctx_len..total)` with bit-30 segmented read-only mode so every question block reads context's `(gdn_state, gdn_conv)` without modifying it!
- In each full-attention layer:
  - `attn_q` -> `ND_OP_Q35_Q_NORM_MROPE_F16` -> `q_f16, gate_f16`; `attn_k`, `attn_v` -> `ND_OP_Q35_KV_NORM_MROPE_F16` -> `k_f16, v_f16`; `pipe_nd_attn` (`HD = 256`, `DecisionSegment` table) -> `attn_f16`; `ND_OP_Q35_ATTN_GATE_F16` -> `attn_gated_f16`; `attn_output` matmul.
- Final `ND_OP_GATHER_NORM_F16` at `readout_positions` -> read back `[n_readouts, n_embd]` F32 -> host matmul against `readout_weights_f32` `[n_codes, n_embd]`.
- On Linux Vulkan, split submissions cleanly (`<= 128` dispatches per submit) to stay under compute lockup timeouts.

- [ ] **Step 4: Run test to verify pass**

Run: `cargo test --locked --features metal -p model --test pplx_decider`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/vision.rs crates/model/src/pplx_decider_gpu.rs crates/model/src/lib.rs crates/model/tests/pplx_decider.rs
git commit -m "model: add PplxDeciderGpu engine and 1.6MP Qwen3VL vision pixel bounds"
```

---

### Task 4: HF Safetensors Importer (`bf16` / `q8_0` / `q4_1` + Optional `.mmproj.gguf`)

**Files:**
- Create: `crates/model/src/pplx_decider_hf.rs`
- Modify: `crates/model/src/lib.rs`
- Test: `crates/model/tests/pplx_decider.rs`

**Interfaces:**
- Consumes: `crate::safetensors::{Dtype, Safetensors}`, `crate::dory2_hf` (cache dir / GGUF writer conventions), `quant::{Canonical, quantize_q8_0_rows, quantize_q4_1_rows}` (or existing workspace quantizers), `sidecar`.
- Produces:
  - `pub enum PplxDeciderQuant { Bf16, Q8_0, Q4_1 }` (`parse(&str) -> Result<Self>`)
  - `pub struct PplxDeciderHfCache { pub gguf_path: PathBuf, pub qsc_path: PathBuf, pub mmproj_path: Option<PathBuf> }`
  - `pub fn is_pplx_decider_v4_hf_dir(dir: &Path) -> bool`
  - `pub fn inspect_pplx_decider_v4_hf_dir(dir: &Path) -> Result<PplxDeciderHfSummary>` (header-only fast inspection for `info` and `proxy` — zero weight loading!)
  - `pub fn ensure_pplx_decider_hf_cache(dir: &Path, quant: PplxDeciderQuant, page_align: usize) -> Result<PplxDeciderHfCache>`

- [ ] **Step 1: Write failing HF importer test in `crates/model/tests/pplx_decider.rs`**

Add `pplx_decider_hf_import_round_trip_bf16_q8_q4_and_vision`:
- Creates a temporary HF directory with synthetic `config.json`, `decision_config.json`, `joint_config.json`, `tokenizer.json`, `readout.safetensors`, `model.safetensors` (with HF tensor names including `input_layernorm.weight` pre-shifted by `-1.0`, `linear_attn.norm.weight` unshifted, `A_log`, `dt_bias`, `conv1d.weight`, `in_proj_qkv/z/a/b`, `self_attn.{q,k,v,o}_proj`, `q_norm`/`k_norm`, `mlp.{gate,up,down}_proj`, and minimal `model.visual.*` tensors).
- Asserts `is_pplx_decider_v4_hf_dir(dir)` is true and `inspect_pplx_decider_v4_hf_dir(dir)` succeeds without loading weights.
- Runs `ensure_pplx_decider_hf_cache` for `Bf16`, `Q8_0`, and `Q4_1`.
- Opens the resulting `.gguf` + `.qsc` in `PplxDeciderGpu` and verifies:
  - `Bf16` matches `PplxDeciderCpu` (`max_abs_diff < 5e-3`, confirming RMSNorm `+1.0` and `ssm_a = -exp(A_log)` transforms!).
  - `Q8_0` and `Q4_1` produce finite logits close to `Bf16` and smaller `.qsc` sizes.
  - Cache hit on second call reuses files without rewriting.
  - Optional `.mmproj.gguf` passes `VisionConfig::from_gguf` + `validate_contract`.

- [ ] **Step 2: Run test to verify failure**

Run: `cargo test --locked --features metal -p model --test pplx_decider pplx_decider_hf_import`
Expected: FAIL (`pplx_decider_hf` does not exist).

- [ ] **Step 3: Implement `crates/model/src/pplx_decider_hf.rs`**

Implement:
- `is_pplx_decider_v4_hf_dir` & `inspect_pplx_decider_v4_hf_dir`.
- Tensor mapping from HF `model.language_model.*` (and `model.*` fallback) to canonical `qwen35` GGUF names, applying `+1.0` on `input_layernorm`, `post_attention_layernorm`, `q_norm`, `k_norm`, `model.norm`, keeping `linear_attn.norm` unshifted, and transforming `ssm_a = -exp(A_log)` and `ssm_conv1d` `[cd, 1, ck]` -> `[ck, cd]`.
- Compact `readout.weight` `[n_embd, n_codes]` in F32 (saving ~2.5 GiB vs sparse 248K-row `output.weight`!).
- Tokenizer serialization from `tokenizer.json` + `tokenizer_config.json` into GGUF metadata (reusing the pattern in `dory2_hf.rs` / `qwen35_hf.rs`).
- On-load quantization (`Bf16` lossless, `Q8_0`, `Q4_1`) for 2D trunk projections into `.qsc` (keeping `token_embd` as BF16/Q8_0 and `readout.weight` as F32).
- Optional extraction of `model.visual.*` tensors into sibling cached `.mmproj.gguf` (`clip.projector_type = "qwen3vl_merger"`, `clip.vision.image_min_pixels = 65536`, `clip.vision.image_max_pixels = max_pixels`).

- [ ] **Step 4: Run test to verify pass**

Run: `cargo test --locked --features metal -p model --test pplx_decider`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/model/src/pplx_decider_hf.rs crates/model/src/lib.rs crates/model/tests/pplx_decider.rs
git commit -m "model: add pplx-decider-v4 HF safetensors importer with bf16/q8_0/q4_1 and mmproj cache"
```

---

### Task 5: Server Protocol v4, HTTP `/v1/systemone` & `/v1/decisions` Wiring

**Files:**
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/serve/src/http.rs`
- Modify: `crates/serve/src/decisions.rs`
- Test: `crates/serve/src/decisions.rs` (unit tests) & `crates/serve/tests/pplx_decider_serve.rs`

**Interfaces:**
- Consumes: Tasks 1, 3, 4 (`PplxDeciderConfig`, `PplxDeciderMode`, `PplxDeciderGpu`, `pack_pplx_batch`, `is_pplx_decider_v4_gguf`, `is_pplx_decider_v4_hf_dir`, `ensure_pplx_decider_hf_cache`, `read_pplx_readout_weights_f32`).
- Produces:
  - `ModelDialect::PplxDeciderV4`
  - `ModelGraph::PplxDecider { engine: Box<model::pplx_decider_gpu::PplxDeciderGpu>, readout_weights_f32: Vec<f32>, cfg: model::pplx_decider::PplxDeciderConfig, marker_id: u32, separator_id: u32, escape_tokens: Vec<String> }`
  - `Engine::eval_pplx_decision_batch(&mut self, ...) -> Result<(Vec<Vec<f32>>, usize, f32)>`
  - `build_pplx_decider_v4_prompt_tokens(...)` in `crates/serve/src/decisions.rs`

- [ ] **Step 1: Write failing protocol v4 & HTTP integration tests**

In `crates/serve/src/decisions.rs` (unit tests):
- `pplx_v4_prompt_escapes_special_tokens_and_formats_exact_protocol`: asserts `<|fim_suffix|>`, `<|fim_middle|>`, `<|im_end|>` in state/question/option text become `＜|fim_suffix|＞` etc., exact system prompt, `State:\n`, `<|fim_middle|>`, `Question:\n`, `Options:\nA: ...`, trailing `<|fim_suffix|>`, `null` state -> `"null"`, omitted instructions -> `"Choose the best matching option."`, `noul` maps `A = false` and `B = true` (`P(true) = softmax(logits / temp)[1]`), `choice` up to 255 options, `score` 2..=255 levels.

In `crates/serve/tests/pplx_decider_serve.rs`:
- Loads a synthetic `pplx-decider-v4` GGUF and a synthetic HF dir through `serve::Engine::load(...)` (including `--quant q8_0` via `LUNATIC_PPLX_QUANT` / `ServeOpts`).
- Verifies `GET /v1/models` returns `surfaces: ["decisions", "systemone"]`, `POST /v1/chat/completions` returns HTTP 400, `POST /v1/systemone` (with `noul`, `choice`, `score`, `state: null`, missing `instructions`) returns calibrated answers matching `PplxDeciderCpu`, and `POST /v1/decisions` returns matching answers.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --locked --features metal -p serve pplx_v4`
Expected: FAIL.

- [ ] **Step 3: Wire `PplxDecider` into `crates/serve/src/{lib.rs, http.rs, decisions.rs}`**

- `lib.rs`: detect `is_pplx_decider_v4_hf_dir(model)` (importing via `ensure_pplx_decider_hf_cache` with `--quant` / `LUNATIC_PPLX_QUANT` defaulting to `bf16`, auto-attaching extracted `.mmproj.gguf` unless `--no-mmproj`) and `is_pplx_decider_v4_gguf(&g)` (auto-attaching sibling/`--mmproj` `qwen3vl_merger` projector). On CUDA-only builds, return a clear error noting `pplx-decider-v4` is currently Metal/Vulkan-only. Mark `is_decision_only() -> true` and `model_dialect() -> ModelDialect::PplxDeciderV4`.
- `http.rs`: ensure `ModelDialect::PplxDeciderV4` advertises `surfaces: ["decisions", "systemone"]` and `capabilities.image_input.supported = vision` and rejects chat/completions/responses/messages with HTTP 400.
- `decisions.rs`: allow `state: null`, optional `instructions`, `choice` up to 255 options, and `score` `2..=255` levels when `dialect == ModelDialect::PplxDeciderV4`; implement `build_pplx_decider_v4_prompt_tokens` (text + multimodal `<|vision_start|><|image_pad|>...<|vision_end|>` + 3D M-RoPE coordinates); evaluate via `Engine::eval_pplx_decision_batch` and apply `softmax(logits[0..n_opts] / temperature)`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cargo test --locked --features metal -p serve --lib decisions::tests --test pplx_decider_serve`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/serve/src/lib.rs crates/serve/src/http.rs crates/serve/src/decisions.rs crates/serve/tests/pplx_decider_serve.rs
git commit -m "serve: wire pplx-decider-v4 protocol v4 on /v1/systemone and /v1/decisions"
```

---

### Task 6: CLI (`info`, `catalog`, `probe`, `proxy`), `AGENTS.md` & Full Verification

**Files:**
- Modify: `crates/cli/src/budget.rs`
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`
- Modify: `crates/cli/src/lib.rs`
- Modify: `crates/cli/src/proxy/registry.rs`
- Modify: `AGENTS.md`

**Interfaces:**
- Consumes: `model::pplx_decider::is_pplx_decider_v4_gguf`, `model::pplx_decider_hf::{is_pplx_decider_v4_hf_dir, inspect_pplx_decider_v4_hf_dir}`.
- Produces: accurate `info` memory budget (zero KV cache), `catalog` + `probe` rows for `pplx-decider-v1.3` (27B) and `pplx-decider-flash-v1.3` (5B) across `apple-silicon`, `amd-rdna-apu`, `amd-rdna-dgpu`, `intel-arc`, and `proxy --check` / discovery support for both GGUF and HF-dir `pplx-decider-v4` models (`Facts::Decision`).

- [ ] **Step 1: Write failing CLI tests**

- In `crates/cli/src/budget.rs`: test `budget` on synthetic `pplx-decider-v4` GGUF reports `kv_bytes == 0` and non-zero weights + scratch.
- In `crates/cli/src/catalog.rs`: assert `catalog` includes `pplx-decider-v1.3` and `pplx-decider-flash-v1.3` on `apple-silicon`, `amd-rdna-apu`, `amd-rdna-dgpu`, `intel-arc`.
- In `crates/cli/src/proxy/registry.rs`: test `inspect_model` recognizes both a synthetic `pplx-decider-v4` GGUF and HF directory as `Facts::Decision` (and exposes vision capability when visual weights or `--mmproj` exist).

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --locked --features metal -p lunatic-local pplx_decider`
Expected: FAIL.

- [ ] **Step 3: Implement CLI (`budget.rs`, `catalog.rs`, `probe.rs`, `lib.rs`, `proxy/registry.rs`) and document in `AGENTS.md`**

- `budget.rs`: branch on `is_pplx_decider_v4_gguf` (zero KV/SSM cache, activation scratch for batch) and handle `is_pplx_decider_v4_hf_dir` in `info`.
- `catalog.rs` & `probe.rs`: add `pplx-decider-v1.3` (27B: BF16 ~49 GiB, Q8_0 ~28.5 GiB, Q4_1/IQ4_XS ~16 GiB) and `pplx-decider-flash-v1.3` (5B: BF16 ~9.7 GiB, Q8_0 ~5.2 GiB, Q4_1/IQ4_XS ~2.9 GiB) as decision-only (`max_slots: 1`) on `apple-silicon`, `amd-rdna-apu`, `amd-rdna-dgpu`, `intel-arc`.
- `lib.rs`: allow `--quant bf16|q8_0|q4_1` on `serve` for `pplx-decider-v4` HF dirs (reusing the existing `--quant` flag).
- `proxy/registry.rs`: recognize `is_pplx_decider_v4_hf_dir` and GGUF `qwen35.decision.type == "pplx-decider-v4"` as `Facts::Decision` with vision metadata.
- `AGENTS.md`: document `pplx-decider-v1.3` / `pplx-decider-flash-v1.3` capabilities, flags (`--quant`, `LUNATIC_PPLX_DECIDER_MODE`), and limitations (`locate` & CUDA deferred).

- [ ] **Step 4: Run full workspace check & tests**

Run:
```bash
cargo check --workspace --tests --locked --features metal
cargo test --locked --features metal -p model --test pplx_decider --test nemotron_decision
cargo test --locked --features metal -p serve --lib decisions::tests --test pplx_decider_serve
cargo test --locked --features metal -p lunatic-local --lib
```
Expected: ALL PASS with zero warnings/errors.

- [ ] **Step 5: Commit**

```bash
git add crates/cli/src/budget.rs crates/cli/src/catalog.rs crates/cli/src/probe.rs crates/cli/src/lib.rs crates/cli/src/proxy/registry.rs AGENTS.md
git commit -m "cli: integrate pplx-decider-v4 into info, catalog, probe, proxy, and docs"
```
