# Unified Vulkan XMX Engine for Qwen 3.5 & Qwen 3.6 (Dense `qwen35` + MoE `qwen35moe`)

**Date:** 2026-12-08  
**Target hardware:** Intel Core Ultra X7 358H / Arc B390 iGPU (`xe`, Mesa ANV Vulkan 1.4, `VK_KHR_cooperative_matrix` 8×16×16 SIMD16, 48 KiB SLM, 30 GiB UMA / 23.16 GiB Vulkan heap), with clean fallback on non-XMX Vulkan GPUs and zero impact on CUDA `sm_120a` CI.

---

## 1. Intent & Why

Upstream Qwen 3.5 (0.8B, 2B, 4B, 9B, 27B dense; 35B-A3B, 122B-A10B MoE) and Qwen 3.6 (27B dense; 35B-A3B MoE) — as well as Qwen 3.8-27B — share a single architectural family across two GGUF `general.architecture` tags:

- **`qwen35`** (dense): hybrid Gated DeltaNet (`d_state = 128`, `conv_kernel = 4`) + gated full attention (`head_dim = 256`, interleaved 3D M-RoPE `sections = [11, 11, 10, 0]`) + dense SwiGLU FFN + optional 1-layer MTP (`nextn_layers ∈ {0, 1}`).
- **`qwen35moe`** (MoE): identical hybrid GDN + gated full attention + optional 1-layer MTP, with 256-expert top-8 softmax MoE + sigmoid-gated shared expert (either split `ffn_gate_exps`/`ffn_up_exps` or fused `ffn_gate_up_exps`).

Today, `qwen35moe` is unsupported, and `qwen35` runs through `GpuDecode` (`crates/model/src/gpu.rs`), which requires `nextn_layers == 1`, requires untied `output.weight`, lacks `Q8_0` KV / prefix caching, and prefills via `B=4` verify graphs (`~26 s` for 3 `/v1/decisions` questions on 27B).

Building one unified XMX engine (**`Qwen35Gpu`**) for both `qwen35` and `qwen35moe` brings `PF_CHUNK=2048` XMX CoopMat prefill, chunkwise XMX GDN prefill, Split-K GQA XMX decode, `Q8_0` KV (up to 128K ctx on 32 GB UMA), GPU-resident prefix caching, optional MTP, `qwen3vl` vision (`mmproj`), and fast `/v1/decisions` + `/v1/systemone` to **every** Qwen 3.5, Qwen 3.6, and Qwen 3.8 model.

## 2. Goals, Non-Goals & Anti-Goals

### Goals
- **Full family coverage:** Load and run any `qwen35` (0.8B / 2B / 4B / 9B / 27B) and `qwen35moe` (35B-A3B, 122B-A10B) GGUF regardless of:
  - `nextn_layers == 0` (no MTP) or `nextn_layers == 1` (native MTP speculative decode),
  - tied `output.weight` fallback to `token_embd.weight` (0.8B / 2B / 4B),
  - explicit `*.attention.recurrent_layers` masks or `full_attention_interval`,
  - split (`ffn_gate_exps` + `ffn_up_exps`) or fused (`ffn_gate_up_exps`) MoE weights,
  - mixed quant types (`IQ4_XS`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`, `IQ4_NL`, `IQ3_XXS`, `IQ3_S`).
- **XMX-first performance:** Batched `PF_CHUNK` XMX CoopMat prefill (dense + MoE), XMX chunkwise GDN prefill, XMX FlashAttention-2 prefill, Split-K GQA XMX decode across all GQA ratios (`4:1`, `6:1`, `8:1`, `16:1`), `Q8_0` KV cache default for long context, and GPU-resident multi-turn prefix caching.
- **Full serving & multimodal parity:** `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, and `/v1/systemone` (including `box` grounding) with automatic sibling `mmproj-F16.gguf` `qwen3vl` vision support and 3D interleaved M-RoPE.
- **Verified accuracy:** Exact greedy token parity against clean upstream `llama.cpp` / CPU reference oracles for both a dense `qwen35` model (`Qwen3.8-27B` already on disk, plus a small Qwen3.5 dense checkpoint) and a `qwen35moe` model (`Qwen3.6-35B-A3B` / `Qwen3.5-35B-A3B`), plus live multimodal chat & decision E2E.

### Non-Goals
- No CUDA `sm_120a` `qwen35moe` kernel implementation in this PR (CUDA builds must stay green via `--no-default-features`).
- No removal of existing `GpuDecode` (`crates/model/src/gpu.rs`); keep it intact as fallback when a Vulkan device lacks `VK_KHR_cooperative_matrix`, and preserve existing `gpu_decode` tests.
- No modifications to `Qwen4Gpu` or `FlintGpu` hot paths beyond backward-compatible shader generalizations verified by their existing parity tests.

### Anti-Goals
- Do not break `Qwen4-35B-A3B`, `Flint v1.1`, or `Inkling-2-Mini` accuracy or speed.
- Do not double-allocate ~20 GiB processes concurrently on the 30 GiB UMA laptop.

## 3. Approaches Considered

1. **Approach A — Dedicated `Qwen35MoeGpu` (XMX) + Surgical `GpuDecode` Dense Fixes:** Fastest path for 35B-A3B MoE, but leaves dense Qwen3.5/3.6/3.8 (4B/9B/27B) on slow `B=4` prefill without `Q8_0` KV or prefix caching.
2. **Approach B — Unified XMX `Qwen35Gpu` Engine for Both Dense (`qwen35`) and MoE (`qwen35moe`) *(Chosen)*:** One clean engine serving the entire `qwen35` + `qwen35moe` matrix, sharing 90% of its graph (RMSNorm, split `attn_qkv`/`attn_gate` GDN, gated full attention, `Q8_0` KV, 3D M-RoPE, prefix cache, optional MTP) and branching cleanly only on the FFN block (dense SwiGLU vs 256-expert MoE + sigmoid-gated shared expert).
3. **Approach C — Branch `Qwen4Gpu` in place (`hc_mult = 1`):** Smaller file count, but risks regressions across `Qwen4Gpu`'s 4-stream Hyper-Connections, SSD PLE, and sparse QSA paths.

**Decision:** Approach B, chosen by the user so both dense and MoE models get full XMX prefill, `Q8_0` KV, prefix caching, vision, and fast decisions.

## 4. Technical Design

### 4.1 Unified Config (`crates/model/src/qwen35.rs`)
`Qwen35Config::from_gguf(g: &Gguf)`:
- Accepts `general.architecture` in `{"qwen35", "qwen35moe"}` and resolves keys with prefix `{arch}.*`.
- Parses: `n_embd`, `block_count`, `nextn_layers` (default `0`), `head_count`, `head_count_kv`, `head_dim` (`256`), `rms_eps`, `rope_dims` (`64`), `rope_base` (`1e7`), `rope_sections` (`[11, 11, 10, 0]`), GDN (`d_inner`, `d_state = 128`, `conv_kernel = 4`, `n_group`, `dt_rank`), `is_recr: Vec<bool>` (from `{arch}.attention.recurrent_layers` when present, else `(i < n_layer) && (i + 1) % full_attn_interval != 0`), `vocab_size`, `ctx_len`, `tie_word_embeddings` (`!has_tensor("output.weight")`).
- FFN config enum:
  - `FfnKind::Dense { n_ff: u32 }` (`qwen35`)
  - `FfnKind::Moe { n_expert: u32, n_expert_used: u32, n_ff_exp: u32, n_ff_shexp: u32, expert_weights_scale: f32, fused_gate_up: bool }` (`qwen35moe`, auto-detecting `blk.0.ffn_gate_up_exps.weight` vs split `ffn_gate_exps`/`ffn_up_exps`).
- Pure-Rust CPU F32 single-token reference oracle (`qwen35_cpu_step`) for both dense and MoE blocks to gate GPU parity tests.

### 4.2 Minimal Shader Generalizations (Backward-Compatible)
All existing `qwen4_*` tests must continue passing unchanged:
1. **`crates/vk/shaders/qwen4_mm.comp`:** Add `FMT = 8` (`Q4_MM_IQ4XS`, ~15 lines using `KVALUES_IQ4NL`, exact match to `qwen4_moe_mm.comp` `FMT=0`) so the hot 90%+ dense matrices (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K`, `BF16`, `F32`, `F16`, `NVFP4`, `IQ4_XS`) run at full XMX CoopMat speed.
2. **Exotic UD quant fallback (`gemv_iq3.comp`, `gemv_l4t.comp`, `gemv_kq.comp`):** Add a 4-line `uint tok = gl_WorkGroupID.y;` batching index (no-op when dispatched with `gy = 1`) so rare Unsloth Dynamic tensors (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ4_NL`, `Q3_K`, `Q2_K`) in dense prefill run bit-exact with **0 bytes** of extra VRAM.
3. **`crates/vk/shaders/qwen4_moe_mm.comp`:** Add `FMT = 4` (`Q4_MOE_Q6K`) and `FMT = 5` (`Q4_MOE_Q8`) so `Q4_K_M` / `Q6_K` / `Q8_0` MoE checkpoints also run full XMX prefill (alongside `IQ4_XS`, `Q4_K`, `Q5_K`, `NVFP4`).
4. **`crates/vk/shaders/qwen4_qsa_dec_xmx.comp`:** Generalize `SPEC_OP = 0` from hardcoded `8` GQA heads per KV head to dynamic `gqa = pc.n_head / pc.n_kv` across `q_blk = 0..ceil(gqa / 8)` (`Dispatch: (split_k, M * n_kv * ceil(gqa/8), 1)`):
   - `gqa_n = min(8u, gqa - q_blk * 8u)`, bounds-check `sg < gqa_n` when loading `sh_q` and writing `part_o` / `part_ml`.
   - Handles `4:1` (0.8B–9B), `6:1` (27B), `8:1` (35B-A3B & Qwen4), and `16:1` (122B-A10B) in one kernel. Passing `top_blk = 0x7FFFFFFF` runs pure dense causal Split-K=8 XMX decode with zero sparse overhead.
5. **`crates/vk/shaders/qwen4_qsa_fa.comp` & `qwen4_gdn_chunk.comp`:** Mask `N = (pc.n_tokens > 0u) ? pc.n_tokens : (fr.u[3] & 0x7FFFFFFFu);` so the `0x8000_0000` M-RoPE flag in `frame[3]` is safely ignored during multimodal prefill.
6. **`crates/vk/shaders/qwen4_ops.comp` & `qwen4_pf_ops.comp`:**
   - Add a 1-flag fused `gate_up` layout option (`pc.a2 != 0u`: contiguous `[gate[n_ff] | up[n_ff]]` per slot) to `Q4_OP_SWIGLU_Q` and `PF_OP_SWIGLU_F16` for both dense SwiGLU and fused `ffn_gate_up_exps` MoE.
   - Add `Q4_OP_RMS_NORM_Q` (plain 1-stream RMSNorm -> F32 + Q8_0 quantize for decode) and `PF_OP_RMS_NORM_F16` (plain 1-stream RMSNorm -> packed F16 for prefill + residual add `h += sub`).
   - Support split `attn_qkv` (`conv_dim`) + `attn_gate` (`val_dim`) directly in GDN prep (flag `pc.a4 != 0` reading `qkv_in` directly without de-interleaving `z`).

### 4.3 Unified GPU Engine (`crates/model/src/qwen35_gpu.rs`)
One clean struct `Qwen35Gpu` handling both dense and MoE:
- **Decode graph (`M = 1` plain, `M = 2` when `has_mtp`):**
  - Pre-recorded Vulkan command buffer (`cmd_m1`, `cmd_m2`, `cmd_out_head`, `cmd_mtp_draft` when `has_mtp`).
  - Per layer:
    - `RMSNorm + Q8` (`attn_norm.weight`)
    - **GDN layer:** `attn_qkv` + `attn_gate` (`z`) + `ssm_alpha` + `ssm_beta` -> conv1d + SiLU + L2-norm + `g`/`beta` -> `qwen4_gdn.comp` (circular ring state slots for 0-copy MTP rollback) -> gated RMSNorm (`ssm_norm * silu(z)`) + Q8 -> `ssm_out` -> residual add.
    - **Full Attn layer:** `attn_q` (`2*H*256`, Q + gate) + `attn_k` + `attn_v` -> `QSA_OP_PREP` (RMSNorm Q/K + partial 3D interleaved M-RoPE + `Q8_0`/`F16` KV append) -> `qwen4_qsa_dec_xmx` (`SPEC_OP=0` Split-K=8 + `SPEC_OP=1` reduce + sigmoid gate + Q8) -> `attn_output` -> residual add.
    - `RMSNorm + Q8` (`post_attention_norm.weight`)
    - **Dense FFN (`qwen35`):** `ffn_gate` + `ffn_up` -> `Q4_OP_SWIGLU_Q` -> `ffn_down` -> residual add.
    - **MoE FFN (`qwen35moe`):** `ffn_gate_inp` (router) -> `Q4_OP_ROUTER_TOP8` (softmax top-8 renorm + dedup) -> `ffn_gate_exps`/`ffn_up_exps` (or fused `ffn_gate_up_exps`) -> `Q4_OP_SWIGLU_Q` -> `ffn_down_exps` + shared expert (`ffn_gate_shexp`, `ffn_up_shexp`, `ffn_down_shexp`) -> `Q4_OP_MOE_SHEXP_COMBINE` (`hc=1`, sigmoid `ffn_gate_inp_shexp` gate + residual add).
  - Final `output_norm` + LM head (`output.weight`, or `token_embd.weight` when tied) + argmax.
- **Batched XMX Prefill (`PF_CHUNK = 2048` adaptive cap for long ctx, `Q8_0` KV auto-enabled when `ctx > 8192` or total VRAM > 16 GiB):**
  - Uses `qwen4_mm.comp` (`128×128` / `64×64` XMX CoopMat) for all dense projections (`attn_qkv`, `attn_gate`, `attn_q/k/v/out`, `ssm_out`, dense `ffn_gate/up/down`, shared expert).
  - Uses `qwen4_gdn_chunk.comp` (`C=32` XMX chunkwise parallel DeltaNet) on every GDN layer.
  - Uses `qwen4_qsa_fa.comp` (`SPARSE=0`, `KV_Q8`) on every full-attention layer.
  - Uses `PF_OP_MOE_SORT_TILES` + `qwen4_moe_mm.comp` (`mode=0/1`) on MoE layers (both split and fused `gate_up`).
- **GPU-Resident Multi-Turn Prefix Cache:**
  - Snapshots GDN states + GDN conv windows at end of prefill (2–4 circular slots, matching `Qwen4Gpu` / `FlintGpu`), paired with `gpu_kv_tokens` tracking so repeated prefixes and multi-question `/v1/decisions` / `/v1/systemone` calls skip redundant prefill in `~1 ms` state copy.
- **Optional Native MTP (`nextn_layers == 1`):**
  - Exact match to `llama.cpp/src/models/qwen35.cpp` & `qwen35moe.cpp` `graph_mtp` (`eh_proj`, `enorm`, `hnorm`, full-attention block + dense or MoE FFN; `shared_head_norm` / `shared_head_head` / `embed_tokens` fall back cleanly to trunk `output_norm` / `output` / `token_embd` when omitted). Runs `n_draft = 1` (`M = 2` verify) when present and `--no-draft` is not passed; cleanly skipped (`has_mtp = false`) when `nextn_layers == 0`.
- **Multimodal Vision (`eval_logits_mm` & `generate_stream_mm`):**
  - Identical 3D interleaved M-RoPE `(t, y, x)` `frame[8..]` table and `mrope_delta` offset-adjusted decode already proven in `Qwen4Gpu`, reusing `VisionEncoder` (`qwen3vl` `mmproj-F16.gguf`) for any `proj_dim` (`1024`–`5120`).

### 4.4 Serving & CLI Wiring (`crates/serve/src/lib.rs`, `crates/cli/src/main.rs`)
- Add `ModelGraph::Qwen35(model::qwen35_gpu::Qwen35Gpu, usize)` in `crates/serve/src/lib.rs`.
- Route BOTH `"qwen35"` and `"qwen35moe"` to `Qwen35Gpu` whenever `gpu.coopmat.supported` (falling back to legacy `GpuDecode` on non-XMX Vulkan GPUs for dense `"qwen35"` with `nextn_layers == 1`).
- Also add `"--no-mmproj"` to `parse_positional`'s bool-flag list and `usage()` in `crates/cli/src/main.rs` so `--no-mmproj` works in any argument position.
- Vision auto-discovery (`discover_mmproj`) already matches `<stem>-mmproj-F16.gguf` and sibling `mmproj-F16.gguf` and checks `v.cfg.proj_dim == n_embd`, so Qwen3.5/3.6 `mmproj-F16.gguf` files load automatically.
- `ModelDialect::Qwen` (`<|im_start|>`/`<|im_end|>`, `<|vision_start|>`/`<|vision_end|>`, `<think>` skip in decisions) applies identically to Qwen3.5, Qwen3.6, and Qwen3.8.

## 5. Memory Budget on Intel Arc B390 (30 GiB UMA / 23.16 GiB Vulkan Heap)

- **Qwen3.5/3.6-35B-A3B (`UD-IQ4_XS`, ~19.5 GiB GGUF, no PLE!):**
  - Weights: `~19.5 GiB` GPU (zero SSD PLE!).
  - `Q8_0` KV cache (10 full-attn layers, `2 KV × 256`, `68 u32/head` = `10.6 KiB/tok`): `ctx=32768` = `0.34 GiB`, **`ctx=131072` = `1.36 GiB`**.
  - GDN state (30 layers × 32 heads × 128×128 F32 = `60 MiB/slot`) + prefill scratch (`~0.35 GiB`): fits **128K context in ~21.5 GiB** with `mmproj` (~0.9 GiB) fitting cleanly at `ctx=32K–64K`!
- **Qwen3.5/3.6/3.8-27B (`UD-IQ4_XS`, ~14.3 GiB GGUF):**
  - Weights: `~14.3 GiB`, `Q8_0` KV (16 full-attn layers, `4 KV × 256` = `34 KiB/tok`): `ctx=32768` = `1.1 GiB`, `ctx=131072` = `4.3 GiB`, plus `mmproj` (`0.9 GiB`) fits effortlessly inside `23.16 GiB`.
- **Qwen3.5-0.8B / 2B / 4B / 9B:** `0.6–6.5 GiB` total; fits `128K–262K` context + `mmproj` easily.

## 6. Verification & Parity Plan

1. **Kernel parity tests (`crates/kernels/tests/`):**
   - Extend `qwen4_mm` / `qwen4_ops` tests for `Q4_MM_IQ4XS`, `Q4_MOE_Q6K`/`Q8`, generalized `qwen4_qsa_dec_xmx` (`GQA = 4, 6, 8, 16`), fused `gate_up` SwiGLU, and split-QKV GDN conv+SiLU against CPU FP64 oracles.
2. **Dense `qwen35` verification (on-disk `Qwen3.8-27B-UD-IQ4_XS.gguf` + small Qwen3.5 dense checkpoint e.g. `Qwen3.5-4B` or `0.8B`):**
   - 24/24 bit-exact greedy parity vs `GpuDecode` / `llama.cpp` fixtures, XMX prefill speedup vs legacy `B=4` prefill, prefix cache exactness, tied embeddings + `nextn_layers == 0`, live `/v1/chat/completions`, `/v1/decisions`, `/v1/systemone` (text + vision `box`).
3. **MoE `qwen35moe` verification (download `Qwen3.6-35B-A3B` GGUF + `mmproj-F16.gguf` — one model process at a time!):**
   - Exact greedy token parity vs CPU reference oracle / `llama.cpp`, `pp512`/`pp2048`/`tg128` + prefix-cache benchmark on Arc B390, live multimodal `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, and `/v1/systemone` (incl. `box`).
4. **Workspace & CI gates:**
   - `cargo test --workspace --locked`, `cargo check --no-default-features --locked`, and GitHub Actions `Vulkan + CUDA sm_120a` CI green before merge.
