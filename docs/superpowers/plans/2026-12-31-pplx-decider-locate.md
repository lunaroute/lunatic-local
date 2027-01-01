# `pplx-decider-v4` Locate Verbatim Span Extraction Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add native Metal + Vulkan `"type": "locate"` verbatim span extraction (lazy runtime F16 LoRA + CPU `SpanHead` v3) to `pplx-decider-v4` across `model`, `kernels`, `serve`, `cli`, and `proxy`.

**Architecture:** Mirrors `VisionSlot` lazy loading: `LocateSlot` stays `0 MiB` until the first `"type": "locate"` request, uploads rank-64 `lora_a`/`lora_b` in F16 (with HF→GGUF GDN V-head permutation), applies `y += (x @ A^T) @ B^T * scale` via `qwen4_mm` + `ND_OP_LORA_ADD`, gathers final RMSNorm hidden states for document tokens and `<|locate|>` markers, and scores `SpanHead` v3 in F32 on CPU to emit exact Unicode char-offset spans.

**Tech Stack:** Rust (`crates/model`, `crates/kernels`, `crates/vk`, `crates/serve`, `crates/cli`), Metal `.metal`, Vulkan `.comp`, `safetensors`.

**Spec:** `docs/superpowers/specs/2026-12-31-pplx-decider-locate-design.md`

## Global Constraints
- Keep `.metal` and `.comp` shaders in strict lockstep (`ND_OP_LORA_ADD = 9`), verified by `cargo check --workspace --tests --locked --features metal`.
- Zero RAM or latency overhead on non-Locate (`noul`/`choice`/`score`) requests; base decision outputs must stay bit-exact.
- No new Cargo dependencies.

## Review Focus
1. **GDN V-head permutation on LoRA tensors:** `in_proj_qkv/z/a/b` (`lora_b` rows) and `out_proj` (`lora_a` columns) must be permuted with `gdn_hf_from_gguf(hv, nk, nv)` for `nk > 1` (pinned in Task 1 & Task 3).
2. **Fused `attn_qkv_gate` & `ssm_beta_alpha` LoRA column offsets:** Community GGUFs fuse `qkv+z` and `b+a`; `ND_OP_LORA_ADD` must add `lora_qkv` to `[0..cd)` and `lora_z` to `[cd..cd+vd)` cleanly without clobbering the other half (pinned in Task 2 & Task 3).
3. **Unicode multi-byte UTF-8 char offsets & special-token escaping:** `escape_pplx_v4_text` replaces `<`/`>` with 1-char `＜`/`＞` (char-length preserving, NOT byte-length preserving!); token offsets must map back to Unicode scalar (`char`) indices in `state` so `state.chars()[start..end] == text` (pinned in Task 1 & Task 4).
4. **Mixed decision + locate requests & validation:** Mixed requests must run decision questions with LoRA disabled and locate questions with LoRA enabled; Locate rejects non-string/empty `state`, `images`, `> 128` questions, or missing adapter with HTTP 400 (pinned in Task 4).
5. **Recursive splitting on `max_ctx`:** Locate requests with many questions exceeding `max_ctx` split questions in half preserving full `state` and order; an oversized singleton returns HTTP 400 (pinned in Task 4).

---

### Task 1: `pplx_locate` Config, `SpanHead` v3, Unicode Char-Offset Mapper & CPU Oracle

**Files:**
- Create: `crates/model/src/pplx_locate.rs`
- Modify: `crates/model/src/lib.rs`
- Test: `crates/model/tests/pplx_locate.rs`

**Interfaces:**
- Produces:
  - `pub struct LocateConfig` (`from_dir(dir: &Path) -> Result<Self>`)
  - `pub fn is_locate_adapter_dir(dir: &Path) -> bool`
  - `pub fn discover_locate_dir(model_path: &Path) -> Option<PathBuf>`
  - `pub struct SpanHead` (`from_safetensors(path: &Path, hidden: usize, width: usize, max_span: usize) -> Result<Self>`, `predict(&self, document: &[f32], n_doc: usize, labels: &[f32], n_labels: usize, threshold: f32, proposals: usize) -> Vec<Vec<(usize, usize, f32)>>`)
  - `pub struct LocateSpan { pub start: usize, pub end: usize, pub text: String, pub score: f32 }`
  - `pub fn map_token_char_offsets(escaped_state: &str, token_bytes: &[&[u8]]) -> Vec<(usize, usize)>`
  - `pub fn resolve_spans(state: &str, token_offsets: &[(usize, usize)], raw_spans: &[(usize, usize, f32)]) -> Vec<LocateSpan>`
  - `pub struct PplxLocateCpu` (`eval_hidden_with_lora(...) -> Result<Vec<f32>>`)

- [ ] **Step 1: Write failing tests in `crates/model/tests/pplx_locate.rs`** (config, `SpanHead::predict` exact math, Unicode multi-byte char offsets + whitespace trimming + dedup/sort, `PplxLocateCpu` with `nk = 2, nv = 4` LoRA).
- [ ] **Step 2: Run test to verify failure** (`cargo test --locked -p model --test pplx_locate`).
- [ ] **Step 3: Implement `crates/model/src/pplx_locate.rs` and export in `crates/model/src/lib.rs`**.
- [ ] **Step 4: Run tests to verify pass** (`cargo test --locked -p model --test pplx_locate`).
- [ ] **Step 5: Commit**.

---

### Task 2: `ND_OP_LORA_ADD` Shader Op (Metal + Vulkan) & Kernel Parity

**Files:**
- Modify: `crates/vk/metal_shaders/nemotron_decision_ops.metal`
- Modify: `crates/vk/shaders/nemotron_decision_ops.comp`
- Modify: `crates/kernels/src/nemotron_decision.rs`
- Test: `crates/model/tests/pplx_locate.rs`

**Interfaces:**
- Produces: `pub const ND_OP_LORA_ADD: u32 = 9;` (`a0 = delta_cols`, `a1 = out_stride`, `a2 = col_off`, `a3 = is_f16 (0=F32, 1=packed F16)`, `f0 = scale`; bindings: `b0 = out (rw)`, `b1 = delta (ro)`).

- [ ] **Step 1: Write failing GPU test `nd_op_lora_add_f32_and_f16_with_col_offset_matches_cpu`**.
- [ ] **Step 2: Run test to verify failure**.
- [ ] **Step 3: Implement `ND_OP_LORA_ADD` in `.metal`, `.comp`, and `crates/kernels/src/nemotron_decision.rs`**.
- [ ] **Step 4: Run tests to verify pass** (`cargo test --locked --features metal -p model --test pplx_locate`).
- [ ] **Step 5: Commit**.

---

### Task 3: Lazy `LocateAdapterGpu` & `eval_locate_hidden` in `PplxDeciderGpu`

**Files:**
- Modify: `crates/model/src/pplx_decider_gpu.rs`
- Test: `crates/model/tests/pplx_locate.rs`

**Interfaces:**
- Produces on `PplxDeciderGpu`:
  - `pub struct LocateAdapterGpu` (`load(dir: &Path, cfg: &PplxDeciderConfig, gpu: &Gpu, fused_qkv_gate: &[bool], fused_ba: &[bool]) -> Result<Self>`)
  - `pub fn eval_locate_hidden(&mut self, gpu: &Gpu, adapter: &LocateAdapterGpu, embeds_f32: &[f32], batch: &PackedPplxBatch, gather_positions: &[u32]) -> Result<Vec<f32>>` (runs Isolated forward pass with LoRA active on all linears and `prune_last = false`, returns `[gather_positions.len() * n_embd]` F32 post-`output_norm`).

- [ ] **Step 1: Write failing GPU vs CPU Locate parity tests** (split GDN `nk=2, nv=4` AND fused `attn_qkv_gate` + `ssm_beta_alpha`, plus verifying plain `eval_readouts` before & after Locate is bit-identical).
- [ ] **Step 2: Run test to verify failure**.
- [ ] **Step 3: Implement `LocateAdapterGpu` and `eval_locate_hidden` in `crates/model/src/pplx_decider_gpu.rs`**.
- [ ] **Step 4: Run tests to verify pass** (`cargo test --locked --features metal -p model --test pplx_locate --test pplx_decider`).
- [ ] **Step 5: Commit**.

---

### Task 4: Server `/v1/systemone` `"type": "locate"`, CLI `--locate`/`--no-locate`, Proxy & Docs

**Files:**
- Modify: `crates/serve/src/{lib.rs, http.rs, decisions.rs}`
- Modify: `crates/cli/src/{main.rs, proxy/{config.rs, registry.rs}}`
- Modify: `README.md`, `AGENTS.md`, `recipes/proxy/README.md`
- Test: `crates/serve/tests/pplx_decider_serve.rs`

- [ ] **Step 1: Write failing Locate HTTP/server & proxy tests** (standalone Locate, mixed `noul`+`choice`+`locate`, validation 400s on empty/non-string state, images, >128 questions, missing adapter, recursive split on `max_ctx`, `capabilities.locate` in `/v1/models` and proxy).
- [ ] **Step 2: Run tests to verify failure**.
- [ ] **Step 3: Wire `LocateSlot` lazy loading, `QuestionKind::Locate` / `DecisionAnswer::Locate`, mixed dispatch, CLI `--locate`/`--no-locate`, proxy `PATH_FLAGS`/`capabilities.locate`, and docs**.
- [ ] **Step 4: Run full workspace check & test suite** (`cargo check --workspace --tests --locked --features metal`, `model`, `serve`, `lunatic-local`).
- [ ] **Step 5: Commit**.
