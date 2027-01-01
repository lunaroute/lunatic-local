# `pplx-decider-v4` Locate Verbatim Span Extraction Design

**Date:** 2026-12-31
**Scope:** Lazy runtime F16 LoRA + CPU `SpanHead` v3 verbatim span extraction (`"type": "locate"`) for `pplx-decider-v1.3` (27B) and `pplx-decider-flash-v1.3` (5B) across Apple Silicon Metal, Linux Vulkan, `/v1/systemone`, CLI (`serve --locate` / `--no-locate`), and `proxy`.

---

## 1. Intent & Why

Perplexity's `pplx-decider-v1.3` and `pplx-decider-flash-v1.3` ship a `locate-span/` adapter enabling `"type": "locate"` questions that extract verbatim character-offset spans (`{"start", "end", "text", "score"}`) from a text `state` in a single forward pass — standalone or mixed with `noul`/`choice`/`score` questions. Adding lazy runtime LoRA support lets both HF directories and community GGUFs answer Locate questions natively on Metal and Vulkan with `0 MiB` idle overhead when unused.

---

## 2. Goals, Non-Goals & Anti-Goals

### Goals
1. **Auto-discovery & CLI/proxy flags:** Auto-discover `<model_dir>/locate-span/` (containing `locate_config.json`, `adapter.safetensors`, `head.safetensors`) for both HF dirs and GGUFs; accept `--locate <dir>` override and `--no-locate` opt-out on `serve` and `proxy` YAML `args`. Advertise `capabilities.locate: { "supported": true/false }` on `/v1/models` (including cold proxy entries).
2. **Lazy runtime F16 LoRA (`0 MiB` idle):** Load `adapter.safetensors` + `head.safetensors` lazily on first `"type": "locate"` request (`~260 MiB` Flash 5B, `~934 MiB` 27B in F16). Permute GDN LoRA tensors (`in_proj_qkv/z/a/b` `lora_b` rows, `out_proj` `lora_a` columns) from HF grouped to GGUF modulo V-head layout via `gdn_hf_from_gguf`. Support both split (`attn_qkv` + `attn_gate`, `ssm_beta` + `ssm_alpha`) and fused (`attn_qkv_gate`, `ssm_beta_alpha`) trunk layouts.
3. **Exact `joint-v4-locate` prompt, `Isolated` layout & `SpanHead` v3:**
   - Prompt: protocol v4 context (`<|im_start|>system\n...State:\n{escaped}<|fim_middle|>`) + per-question chunks `Question:\nLocate verbatim spans:\n{escaped_instructions}<|locate|>` (missing/blank `instructions` defaults to question key; `<|locate|>` uses trained `language_model.embed_tokens.locate` row directly, never requiring `<|locate|>` in older GGUF vocabularies).
   - Always runs `Isolated` layout; recursively splits question list in half if `len > max_ctx` (returning HTTP 400 on oversized singleton).
   - Exact `SpanHead` v3 (`ts/te/qs/qe/qp`, `start_bias`, `end_bias`, `width_bias[32]`, `thresholds[3]` col 2, `max_span = 128`, `proposals = 128`, default cutoff `0.5`) on CPU F32 over final RMSNorm hidden states of `[document_tokens, marker_tokens]`.
   - Exact Unicode character offset mapping (`state[start:end] == text`), whitespace trimming, `(start, end)` max-score deduplication, sorted by `(start, end)`.
4. **Mixed requests & strict validation:** Mixed decision + locate requests run decision questions with LoRA disabled (`0.000000` impact) and locate questions with LoRA enabled, returning one merged `answers` object. Validate per `locate.py`: nonempty string `state`, no `images`, `<= 128` questions per request (HTTP 400 otherwise, or HTTP 400 if no `locate-span/` adapter is configured).

### Non-Goals
- Merged Locate trunk sidecars (runtime F16 LoRA works on both quantized GGUFs and HF dirs with zero extra disk cache).
- CUDA `PplxDeciderCuda` Locate path.

### Anti-Goals
- Never alter `noul`/`choice`/`score` probabilities or latency when Locate is unused.

---

## 3. Approaches Considered

- **Approach A: Lazy runtime F16 LoRA + `ND_OP_LORA_ADD` + CPU `SpanHead` v3 (Chosen).** Reuses `qwen4_mm` (`F16` weights) for `x @ A^T` (`[N, 64]`) and `tmp @ B^T` (`[N, out]`), adds one 12-line `ND_OP_LORA_ADD` (`y += scale * delta` for F32 or F16 with optional column offset/stride for fused `attn_qkv_gate`/`ssm_beta_alpha`) in `nemotron_decision_ops.{metal,comp}`, and gathers final RMSNorm hidden states for `[doc_positions, marker_positions]` to run `SpanHead` v3 in F32 on CPU. Works on Metal & Vulkan, GGUFs & HF dirs, `0 MiB` idle.
- **Approach B: Merged 8-bit sidecar.** Duplicates entire 3–16 GB trunk on disk and RAM and cannot merge cleanly into quantized `IQ4_XS`/`Q4_K_M` GGUFs. Rejected.

---

## 4. Architecture & Verification

- **`crates/model/src/pplx_locate.rs`:** `LocateConfig`, `LocateHead` (`SpanHead::predict` in F32), `discover_locate_dir`, `extract_token_char_offsets` (Unicode char offsets from `Tokenizer::token_bytes_slice`), `PplxLocateCpu` F32 oracle (applying LoRA on every linear + marker embedding + `SpanHead`).
- **`crates/vk/{metal_shaders,shaders}/nemotron_decision_ops.{metal,comp}` + `crates/kernels/src/nemotron_decision.rs`:** Add `ND_OP_LORA_ADD = 9` (`y[tok * out_stride + col_off + col] += scale * delta[tok * delta_cols + col]` for F32 (`a3 == 0`) or packed F16 (`a3 == 1`)).
- **`crates/model/src/pplx_decider_gpu.rs`:** `LocateAdapterGpu` (lazy F16 upload of `lora_a`/`lora_b` with GDN V-head permutation, `marker_embed_f32`, `LocateHead`), `eval_locate_hidden(&mut self, gpu, embeds_f32, batch, gather_positions)` running with LoRA enabled and `prune_last = false`, gathering `[doc_positions ++ marker_positions]` through `output_norm`.
- **`crates/serve/src/{lib.rs, http.rs, decisions.rs}`:** `QuestionKind::Locate`, `DecisionAnswer::Locate`, mixed decision + locate dispatch in `evaluate_decisions`, recursive splitting on `max_ctx`, `capabilities.locate` in `/v1/models`, `--locate` / `--no-locate` wiring.
- **`crates/cli/src/{main.rs, proxy/{config.rs, registry.rs}}` + docs:** `--locate` / `--no-locate` flags, cold proxy `capabilities.locate`, `AGENTS.md` & `README.md`.
- **Verification:** Synthetic 4-layer CPU-vs-GPU Locate parity tests (`nk = 2, nv = 4` GDN V-head perm + split & fused `attn_qkv_gate`/`ssm_beta_alpha` + `SpanHead` + UTF-8 char offset mapping + mixed decision/locate HTTP test + live M4 test if disk permits).
