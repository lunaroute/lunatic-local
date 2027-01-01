# Pure Decision Stack Support (`pplx-decider-v4`) Design

**Date:** 2026-12-31
**Scope:** Native Metal + Vulkan decision-only engine for Perplexity's `pplx-decider-v1.3` (27B, Qwen3.8-27B backbone) and `pplx-decider-flash-v1.3` (5B, Qwen3.5-4B backbone) — protocol v4 (`noul` / `choice` / `score`, text + multimodal images), from either HF safetensors directories or converted GGUF checkpoints.

---

## 1. Intent & Why

`lunatic-local` currently runs `/v1/systemone` and `/v1/decisions` over generative LLMs (via LM-head label prompting) plus one dedicated bidirectional decision encoder (`Nemotron-3.5-Decision-8B`, `mistral3`). Perplexity's `pplx-decider-v1.3` (27B) and `pplx-decider-flash-v1.3` (5B) are Apache-2.0 multimodal decision models built on the dense `Qwen3.5` / `Qwen3.8` hybrid Gated DeltaNet + Full Attention architecture, using:
- **Hybrid attention:** causal Gated DeltaNet on 3/4 layers, **non-causal (bidirectional) full attention** on every 4th layer (`head_dim = 256`, output-gated `attn_q`, per-head Q/K RMSNorm, partial 3D interleaved M-RoPE `rope_dims = 64`).
- **255-way linear readout head** (`readout.safetensors`, `Linear(n_embd, 255, bias=False)`) applied to final RMSNorm hidden states at `<|fim_suffix|>` marker positions, calibrated with a saved temperature (`decision_config.json`).
- **Chunked protocol v4 (`joint-chunked-readout-v1`):** `<|im_start|>system ... State:\n...<|fim_middle|>Question:\n...Options:\nA: ...<|fim_suffix|>`, with full-width bracket escaping of special tokens in untrusted text.
- **Multimodal vision (`qwen3_5_vision` / `qwen3vl_merger`):** 27-layer ViT (`1152`, 16H×72D, 2D M-RoPE, 2×2 merger) supporting `min_pixels = 65,536` up to `max_pixels = 1,638,400` (1.6 MP).

We want `lunatic-local` on Apple Silicon Metal (and Linux Vulkan via the shared shader stack) to load and serve these checkpoints natively with exact protocol-v4 semantics, zero Python runtime dependency, and optional on-load quantization so the 27B checkpoint fits comfortably on Macs with <64 GiB RAM.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **First-class decision-only model family (`PplxDeciderV4`):**
   - Auto-detect both:
     - **HF safetensors directories** (`config.json` + `decision_config.json` + `joint_config.json` with `version == 4` and `template == "joint-chunked-readout-v1"` + `readout.safetensors` + `model*.safetensors`), imported once into a local `.lunatic-pplx-decider-v1[-<quant>].{gguf,qsc}` cache (plus optional cached `.mmproj.gguf` extracted from `model.visual.*` tensors when present), with `--quant bf16|q8_0|q4_1` support (mirroring `dory2` / `dory2_hf.rs`).
     - **Converted `pplx-decider-v4` GGUF files** (`general.architecture == "qwen35"` with `qwen35.decision.type == "pplx-decider-v4"`, or `qwen35.attention.causal == false` + `readout.weight` / decision metadata), alongside sibling or `--mmproj` `qwen3vl_merger` projector GGUFs.
   - Advertise `surfaces: ["decisions", "systemone"]` and `capabilities.image_input` (when vision is attached); refuse `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, and `/v1/completions` with HTTP 400.
2. **Exact protocol v4 formatting & calibration:**
   - Exact `protocol.py` system prompt, `State:\n`, `<|fim_middle|>`, `Question:\n`, `Options:\n`, codes `A..Z, AA..` (up to 255 options), `<|fim_suffix|>` readout marker, special-token full-width bracket escaping (`<` -> `＜`, `>` -> `＞`), `null` state allowed (for image-only questions), optional `instructions` (default `"Choose the best matching option."`), `noul` option ordering (`[false, true]` at codes `A`, `B`), and single-temperature softmax over valid options only.
   - Works across both `/v1/systemone` and `/v1/decisions`.
3. **Both reference execution modes:**
   - `separate` (default): one independent sequence per question (`context + question`), giving exact `0.000000` order invariance matching Perplexity's evaluated scores.
   - `isolated` (opt-in via `LUNATIC_PPLX_DECIDER_MODE=isolated`): single shared-state sequence (`context + q_0 + q_1 + ...`) where full-attention layers use the `StateSeesAllQuestions` segment mask (`context -> all`, `q_i -> context ∪ q_i`), GDN layers run `context` once and restart each `q_i` from context's saved `(gdn_state, gdn_conv)`, and question positions restart at `last_ctx_pos + 1 + offset`.
4. **Multimodal image inputs (up to 1.6 MP):**
   - Extend `crates/model/src/vision.rs` (`VisionArch::Qwen3Vl`) to read optional `clip.vision.image_min_pixels` / `clip.vision.image_max_pixels` (defaulting to existing `64×64`..`768×768` when absent) and support up to `1,638,400` pixels (`6,400` patches / `1,600` merged tokens) with 3D M-RoPE positions in full-attention layers.
5. **CLI & ecosystem integration:**
   - `serve`, `info`, `probe`, `catalog`, and `proxy` recognize `pplx-decider-v4` checkpoints (both HF dirs and GGUFs) and accurately budget memory (zero KV cache, only activation scratch + weights + optional vision tower).
6. **CPU F32 oracle & GPU parity tests:**
   - Pure-Rust CPU F32 oracle (`PplxDeciderCpu`) verifying `separate` vs `isolated`, `0.0` order invariance, GDN restart isolation, bidirectional `HD = 256` attention, output-gated Q/K RMSNorm + partial 3D M-RoPE, readout projection, and HF-import round-trip on synthetic checkpoints.

### Non-Goals (Deferred to Follow-Up Slices)
- `locate` span extraction (`locate-span/adapter.safetensors` rank-64 LoRA across all linears + span head + `"type": "locate"` HTTP schema).
- Dedicated NVIDIA CUDA `PplxDeciderCuda` engine (Metal + Vulkan share the `vk` shader stack first).
- MACaQ runtime per-linear `pre_scale` + Hadamard transforms (standard GGUF quants and HF `bf16`/`q8_0`/`q4_1` cover all practical footprints).
- Earlier `pplx-decider-v1` / `v1.1` / `v1.2` causal protocols (v4 is the current release; v1–v1.2 can be added trivially later if needed).

### Anti-Goals
- Never break or regress existing generative `qwen35` / `qwen35moe` or `NemotronDecision` paths or their shaders.
- Never silently run a `pplx-decider-v4` GGUF through the generative chat engine (which would treat it as causal + LM head and silently return garbage).

---

## 3. Approaches Considered

### Approach A: Dedicated `PplxDeciderGpu` Engine Reusing Shared `qwen4_mm`, `qwen4_gdn_chunk`, `nemotron_decision_attn` (Chosen)
- **How it works:** Follow the exact modular design of `NemotronDecisionGpu` (`crates/model/src/nemotron_decision_gpu.rs`): a clean, self-contained `crates/model/src/pplx_decider.rs` (config, protocol helpers, CPU F32 oracle), `crates/model/src/pplx_decider_hf.rs` (HF safetensors -> cached `.gguf` + `.qsc` + optional `.mmproj.gguf` importer with optional `q8_0`/`q4_1` quantization), and `crates/model/src/pplx_decider_gpu.rs` (Metal + Vulkan forward engine).
- Reuses existing kernels directly:
  - `qwen4_mm` (all 24 `.qsc` formats, Metal 4 NAX / Vulkan WMMA / XMX),
  - `qwen4_pf_ops` (`PF_OP_GDN_CONV_SILU`, `PF_OP_GDN_AB`, `PF_OP_GDN_NORM_GATE`) + `qwen4_gdn_chunk` (chunkwise parallel Gated DeltaNet, already supporting bit-30 read-only segmented restart!),
  - `nemotron_decision_attn.{metal,comp}` extended cleanly to `HD = 256` (`BR = 16` on Metal so threadgroup memory is `28.5 KiB < 32 KiB`; `BC = 16` on Vulkan so shared memory is `16 KiB`),
  - 2 new tiny fused ops in `nemotron_decision_ops.{metal,comp}` (or `pplx_decider_ops`): `ND_OP_Q35_QK_MROPE_F16` (de-interleave `[Q, gate]`, per-head Q/K RMSNorm, partial 3D M-RoPE `rope_dims=64` -> packed F16 Q/K/V/gate) and `ND_OP_Q35_ATTN_GATE_F16` (`attn_out * sigmoid(gate)` -> packed F16).
  - Existing `VisionEncoder` (`qwen3vl_merger`) with GGUF `min_pixels`/`max_pixels`.
- **Trade-offs:** Zero risk to generative `Qwen35Gpu` / `Qwen35MetalEngine` (which carry complex decode/MTP/DFlash/multi-bank KV caches), zero wasted KV cache VRAM, and clean `ModelGraph::PplxDecider` wiring parallel to `ModelGraph::NemotronDecision`.

### Approach B: Bolt Bidirectional Mode onto `Qwen35Gpu`
- **Trade-offs:** `Qwen35Gpu` is >6,500 lines built around incremental KV caching, decode slots, MTP, DFlash, and causal `qwen4_qsa_fa`. Decision-only models have no KV cache and no generation loop; bolting noncausal full-sequence attention + 255-row readout onto `Qwen35Gpu` would pollute critical hot paths and still waste KV buffer allocations. Rejected.

### Approach C: Pure-CPU / PyTorch Subprocess Wrapper
- **Trade-offs:** Violates `lunatic-local`'s zero-dependency native GPU architecture and would be ~50× slower on Apple Silicon. Rejected.

---

## 4. Detailed Architecture & Component Design

### 4.1 Config & Detection (`crates/model/src/pplx_decider.rs`)
- **Detection helpers:**
  - `is_pplx_decider_v4_gguf(g: &Gguf) -> bool`: true when `general.architecture == "qwen35"` AND (`qwen35.decision.type == "pplx-decider-v4"` OR (`qwen35.attention.causal == false` AND `g.tensors` contains `"readout.weight"` or `qwen35.decision.type` starts with `"pplx-decider"` )).
  - `is_pplx_decider_v4_hf_dir(dir: &Path) -> bool`: true when `dir` contains `config.json` (`model_type == "qwen3_5"`), `decision_config.json`, `joint_config.json` (`version == 4`, `template == "joint-chunked-readout-v1"`), and `readout.safetensors`.
- **`PplxDeciderConfig`:**
  - Backbone geometry parsed from `Qwen35Config` (dense only; validates `n_layer`, `n_embd`, `n_ff`, `head_count`, `head_count_kv`, `head_dim`, `rms_eps`, `rope_dims`, `rope_base`, `rope_sections`, `d_inner`, `d_state`, `conv_kernel`, `n_group`, `dt_rank`, `is_recr`, `vocab_size`, `ctx_len`).
  - Decision metadata: `temperature: f32` (default `1.0`, from `qwen35.decision.temperature.choice` / `decision_config.json`), `codes: Vec<String>` (default canonical 255 single-token codes `A..Z, AA..`), `max_pixels: usize` (default `1_638_400`), `min_pixels: usize` (default `65_536`), `marker_token: String` (`"<|fim_suffix|>"`), `separator_token: String` (`"<|fim_middle|>"`), `has_compact_readout: bool` (`true` when GGUF has `readout.weight` `[n_embd, n_codes]`; `false` when readout rows are packed into `output.weight` at the label token IDs).
- **`PplxDeciderMode`:** `Separate` (default) | `Isolated` (via `LUNATIC_PPLX_DECIDER_MODE=isolated`).
- **Batch packing (`pack_pplx_decider_batch`):**
  - Given `ctx_len` (tokens in `[0..ctx_len)`) with optional 3D M-RoPE positions `ctx_mrope: &[(u32, u32, u32)]` and `suffix_lens: &[usize]`:
    - `Separate`: each question `i` is packed as an independent sequence (either one forward pass per question when total tokens exceed buffer capacity, or packed with disjoint `DecisionSegment(q_start, q_end, q_start, q_end, 0, 0)` and zeroed GDN state at each sequence boundary).
    - `Isolated`: `[0..ctx_len)` followed by `[b_0..e_0), [b_1..e_1), ...`; full-attention segments are `DecisionSegment(0, ctx_len, 0, total_len, 0, 0)` plus `DecisionSegment(b_i, e_i, 0, ctx_len, b_i, e_i)`; question positions start at `last_ctx_pos + 1 + offset` (for all 3 M-RoPE axes); GDN runs `[0..ctx_len)` first to populate the layer's context `(gdn_state, gdn_conv)` and then runs `[ctx_len..total_len)` in read-only segmented mode so every question starts from context's final recurrent state.
- **CPU F32 oracle (`PplxDeciderCpu`):**
  - Full pure-Rust F32 forward pass supporting dense embeddings (both text token IDs and pre-computed vision embedding rows), causal GDN (with zero-start for `separate` and context-restart for `isolated`), non-causal full attention (output-gated `attn_q`, QK RMSNorm, partial 3D M-RoPE, `DecisionSegment` mask), SwiGLU MLP, final `output_norm`, and `readout` projection (`[n_readouts][n_codes]`).

### 4.2 HF Safetensors Importer (`crates/model/src/pplx_decider_hf.rs`)
- Mirrors `crates/model/src/dory2_hf.rs`:
  - Scans `*.safetensors` + `readout.safetensors` headers + `config.json` + `decision_config.json` + `joint_config.json` + `tokenizer.json` + `tokenizer_config.json`.
  - Resolves cache directory (checkpoint-local if writable, else `$LUNATIC_QSC_CACHE_DIR` / `$XDG_CACHE_HOME/lunatic-local/qsc-cache` / `/tmp`).
  - Fingerprint keyed on shard sizes/mtimes + `config.json` + `decision_config.json` + `joint_config.json` + `readout.safetensors` + requested quant (`bf16` | `q8_0` | `q4_1`).
  - Writes compact cached GGUF (`general.architecture = "qwen35"`, `qwen35.decision.type = "pplx-decider-v4"`, `qwen35.attention.causal = false`, tokenizer vocab/merges/special tokens from `tokenizer.json`, `readout.weight` `[n_embd, 255]` in F32/BF16 — avoiding a 2.5 GiB sparse `output.weight`!) + `.qsc` sidecar (quantizing trunk 2D projections to `BF16` / `Q8_0` / `Q4_1` on the fly during import, keeping norms, `ssm_conv1d`, `ssm_a`, `ssm_dt.bias`, `token_embd` as appropriate, and `readout.weight` in high precision `F32`/`BF16`).
  - Weight name mapping (verified against `Qwen3.5` HF -> GGUF conventions in `qwen35_hf.rs` and `llama.cpp` `conversion/qwen.py`):
    - `model.language_model.embed_tokens.weight` -> `token_embd.weight`
    - `model.language_model.norm.weight` -> `output_norm.weight` (NOTE: Qwen3.5 RMSNorm weights are stored as `1 + w` in HF `Qwen3_5RMSNorm`, vs direct `w` in GGUF — verify exact `+1.0` convention against `qwen35_hf.rs` during implementation!)
    - GDN layers: `linear_attn.in_proj_qkv.weight` -> `blk.L.attn_qkv.weight`, `in_proj_z.weight` -> `attn_gate.weight`, `in_proj_a.weight` -> `ssm_alpha.weight`, `in_proj_b.weight` -> `ssm_beta.weight`, `conv1d.weight` -> `ssm_conv1d.weight`, `A_log` -> `ssm_a` (`-exp(A_log)`), `dt_bias` -> `ssm_dt.bias`, `norm.weight` -> `ssm_norm.weight`, `out_proj.weight` -> `ssm_out.weight`.
    - Full-attention layers: `self_attn.q_proj.weight` -> `blk.L.attn_q.weight`, `k_proj.weight` -> `attn_k.weight`, `v_proj.weight` -> `attn_v.weight`, `o_proj.weight` -> `attn_output.weight`, `q_norm.weight` -> `attn_q_norm.weight` (`+1.0`), `k_norm.weight` -> `attn_k_norm.weight` (`+1.0`).
    - MLP: `mlp.gate_proj` -> `ffn_gate`, `up_proj` -> `ffn_up`, `down_proj` -> `ffn_down`.
  - **Vision extraction (when `model.visual.*` exists in the HF shards):** writes a sibling cached `.mmproj.gguf` (`clip.projector_type = "qwen3vl_merger"`, `clip.vision.image_min_pixels = 65536`, `clip.vision.image_max_pixels = max_pixels`, plus all `v.*` / `mm.*` tensors) so `VisionEncoder` opens it lazily with zero extra code paths!

### 4.3 GPU Shaders & Kernels (`crates/vk/{metal_shaders,shaders}/`, `crates/kernels/`)
1. **Extend `nemotron_decision_attn.{metal,comp}` for `HD = 256`:**
   - Metal (`nemotron_decision_attn.metal`): add `SPEC_1` (`BR`, default `32u`; set to `16u` when `HD == 256u`). When `BR == 16u`, 8 simdgroups map as `sg_m = sg & 1u` (`2` 8-row groups = 16 rows) and `sg_d = sg >> 1u` (`4` d-slices × `HD/4` = 64 dims -> `D_TILES = 8`). Shared memory at `HD = 256, BR = 16, BC = 32` is `28.5 KiB < 32 KiB`. Keep existing `BR = 32` path untouched for `HD <= 128`.
   - Vulkan (`nemotron_decision_attn.comp`): support `HD` up to `256` (`p < 4`, `BC = 16` when `HD > 128`, `sh_K[16][128]` + `sh_V[16][128]` = `16 KiB` shared memory).
   - Update `crates/kernels/src/nemotron_decision.rs` (`pipe_nd_attn`, `attn_br_for_hd(head_dim)`).
2. **Extend `nemotron_decision_ops.{metal,comp}` with 2 Qwen3.5 full-attention ops:**
   - `ND_OP_Q35_QK_MROPE_F16` (`op = 5`): reads `q_full [N, n_head * 2 * head_dim]` (F32, interleaved `[Q_h, G_h]` per head), `k_in [N, n_kv * head_dim]` (F32), `v_in [N, n_kv * head_dim]` (F32), `q_norm [head_dim]` (F32), `k_norm [head_dim]` (F32), and `mrope_pos [N * 3]` (`(pt, py, px)` u32); writes `q_f16 [N, n_head, head_dim]`, `k_f16 [N, n_kv, head_dim]`, `v_f16 [N, n_kv, head_dim]`, and `gate_f16 [N, n_head, head_dim]` (all packed F16), applying per-head RMSNorm and partial interleaved 3D M-RoPE (`rope_dims = 64`, `sections = [11, 11, 10]`, `rope_base`).
   - `ND_OP_Q35_ATTN_GATE_F16` (`op = 6`): computes `out_f16[i] = attn_f16[i] * sigmoid(gate_f16[i])` in place / into packed F16 buffer for `attn_output` matmul.
3. **Reuse existing `qwen4` kernels untouched:**
   - `pipe_q4_mm_acc` (`qwen4_mm` F32-accum matmul across all 24 `.qsc` formats, Metal 4 NAX & Vulkan WMMA/XMX),
   - `pipe_q4_pf_op` (`PF_OP_GDN_CONV_SILU`, `PF_OP_GDN_AB`, `PF_OP_GDN_NORM_GATE`),
   - `pipe_q4_gdn_chunk` (chunkwise parallel Gated DeltaNet with zero-init and bit-30 segmented context-restart!).

### 4.4 GPU Engine (`crates/model/src/pplx_decider_gpu.rs`)
- `PplxDeciderGpu`:
  - Uploads all trunk layer weights (`.qsc` via `qwen4_mm`), norms, GDN params (`ssm_conv1d`, `ssm_a`, `ssm_dt.bias`, `ssm_norm`), and the `255 × n_embd` readout matrix (`F32` on host, just like `NemotronDecision`'s `label_weights_f32` — `255 × 5120 × 4 B = 5.2 MB`, evaluated in `<0.1 ms` on CPU over the gathered readout hidden states!).
  - **No KV cache buffers allocated.** Only bounded scratch buffers sized for `max_batch` tokens (dynamically reallocated/capped cleanly up to `ctx_len`), plus one transient `(gdn_state, gdn_conv)` scratch pair reused across layers (NOT per-layer persistent KV/SSM!), keeping runtime RAM tiny!
    - Wait — double-check that! In `isolated` mode, we execute layer-by-layer (`for il in 0..n_layer`), and within a single GDN layer `il`, we run `context` `[0..ctx_len)` -> populates the single scratch `(gdn_state, gdn_conv)` -> immediately run all question blocks `[ctx_len..total)` reading that scratch -> done with layer `il`! So we only ever need **1 layer's worth** of `(gdn_state, gdn_conv)` scratch (`~6 MiB` total for 27B), NOT 48 layers! That saves ~300 MiB of scratch and makes `PplxDeciderGpu` even leaner!
  - `eval_readouts(&mut self, gpu, embeds_f32, mrope_pos, segments, gdn_layout, readout_positions) -> Result<Vec<Vec<f32>>>`:
    - Accepts pre-embedded `[total_tokens, n_embd]` F32 (so text-only looks up `token_embd` rows, and multimodal splices `VisionEncoder` merged image embeddings at `<|image_pad|>` positions seamlessly!).
    - Runs all `n_layer` layers in a single recorded submission (chunking submissions cleanly on Linux Vulkan to stay under amdgpu/Xe compute timeouts).
    - Applies `ND_OP_GATHER_NORM_F16` (or gathers `readout_positions` through `output_norm`), reads back `[n_readouts, n_embd]` F32, and multiplies by `readout_weights_f32` `[n_codes, n_embd]` -> returns `[n_readouts][n_codes]` raw logits.

### 4.5 Vision Extension (`crates/model/src/vision.rs`)
- In `VisionConfig::from_gguf`: read optional `clip.vision.image_min_pixels` and `clip.vision.image_max_pixels` for `VisionArch::Qwen3Vl` (falling back to `64*64` and `768*768` when absent).
- In `VisionEncoder::open`: compute `max_pos = (cfg.max_pixels / (cfg.patch_size * cfg.patch_size)).max((768 / cfg.patch_size).pow(2))` for `VisionArch::Qwen3Vl` so 1.6 MP (`6,400` patches -> `1,600` merged tokens) fits cleanly in scratch buffers without breaking existing `768×768` Qwen3VL projectors.

### 4.6 Server, HTTP Protocol v4, CLI, Catalog, Probe & Proxy
- **`crates/serve/src/lib.rs` & `http.rs`:**
  - Add `ModelDialect::PplxDeciderV4` and `ModelGraph::PplxDecider { engine, readout_weights_f32, cfg, vision }`.
  - Detect HF dir (`is_pplx_decider_v4_hf_dir`) or GGUF (`is_pplx_decider_v4_gguf`) on macOS Metal and Linux Vulkan (and return a clear error on CUDA until CUDA support is added).
  - Support `--quant bf16|q8_0|q4_1` (already parsed for `dory2`!) for HF dir import.
  - Auto-discover sibling/`--mmproj` GGUF or use the HF-extracted `.mmproj.gguf` (lazily registered, `0 MiB` until first image).
  - `is_decision_only() -> true` (`surfaces: ["decisions", "systemone"]`, `capabilities.image_input.supported = has_vision`).
- **`crates/serve/src/decisions.rs`:**
  - Implement exact protocol v4 formatter (`build_pplx_decider_v4_prompt_tokens`):
    - Neutralizes all tokenizer special tokens + `<|fim_middle|>` + `<|fim_suffix|>` in untrusted text (`<` -> `＜`, `>` -> `＞`).
    - Allows `null` state (rendered as `"null"` per `protocol.py`), optional `instructions` (default `"Choose the best matching option."`), up to 255 `choice` options or `score` levels (`2..=255`), and `noul` with `[false, true]` mapped to codes `A`, `B`.
    - Places images (if any) before `State:\n`, emits `<|vision_start|><|image_pad|>...<|vision_end|>` + exact 3D M-RoPE `(t, y, x)` grid coordinates matching `Qwen3.5` / `Qwen3VL`.
    - Applies calibrated `temperature` from `PplxDeciderConfig` once, then softmax over the valid option count `0..n_opts`.
    - Dispatches `Separate` (default) or `Isolated` (`LUNATIC_PPLX_DECIDER_MODE=isolated`).
- **`crates/cli/src/{budget.rs, catalog.rs, probe.rs, lib.rs, proxy/registry.rs}`:**
  - `info`: handles `pplx-decider-v4` GGUFs and HF directories (zero KV cache, weights + scratch).
  - `catalog` & `probe`: adds `pplx-decider-v1.3` (27B) and `pplx-decider-flash-v1.3` (5B) rows for `apple-silicon`, `amd-rdna-apu`, `amd-rdna-dgpu`, `intel-arc`.
  - `proxy`: recognizes `pplx-decider-v4` HF directories and GGUFs in `registry.rs` as `Facts::Decision` (with vision capability when projector/visual weights are present).

---

## 5. Verification Plan

1. **Unit & CPU oracle tests (`crates/model/tests/pplx_decider.rs`):**
   - Synthetic tiny `pplx-decider-v4` GGUF (`n_layer = 4`: 3 GDN + 1 noncausal full-attention with `head_dim = 256`, `rope_dims = 64`, `n_codes = 16`):
     - `PplxDeciderCpu` vs `PplxDeciderGpu` parity (`max_abs_diff < 1e-3`) in both `Separate` and `Isolated` modes (including multi-question `Q = 3`, reversed question order `0.000000` invariance in `Separate`, and `Q = 1` exact equivalence between `Separate` and `Isolated`).
     - 3D M-RoPE image-embedding splice parity (`PplxDeciderCpu` vs `PplxDeciderGpu`).
     - `nemotron_decision_attn` `HD = 256` bidirectional segment kernel parity against naive FP32 CPU attention.
     - HF safetensors directory import round-trip (`bf16`, `q8_0`, `q4_1`) matching CPU oracle on synthetic safetensors dir (including embedded `model.visual.*` extraction).
2. **Server & HTTP protocol tests (`crates/serve/src/decisions.rs` + integration tests):**
   - Protocol v4 formatting tests: special-token escaping, `null` state, default instructions, `noul` `[false, true]` order, `choice` (1..255 options), `score` (2..255 levels), calibrated softmax.
   - HTTP surface gating: `/v1/models` advertises `["decisions", "systemone"]`, `/v1/chat/completions` returns 400, `/v1/systemone` and `/v1/decisions` succeed.
3. **CLI / proxy / catalog / probe tests:**
   - `catalog`, `probe`, `budget`, and `proxy::registry` unit tests covering both GGUF and HF-dir `pplx-decider-v4` checkpoints.
4. **Full workspace check:**
   - `cargo check --workspace --tests --locked --features metal` (macOS Metal + GLSL syntax validation) and `cargo test --locked --features metal` on affected crates.
