# Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Native `RTX PRO 6000` (`sm_120a`) CUDA Engine Design

## 1. Intent & Why

`mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano Preview`, `95.2B` total / `6.7B` active parameters, `58.94 GiB` across `consolidated-00001..00004.safetensors` + `params.json` + `tekken.json`) is a hybrid frontier reasoning and tool-calling checkpoint built around 3-stream `wide_residual`, 3-Householder `GDP` linear attention, `DSA` `top-2048` sparse MQA, `MXFP4` (`E2M1` + `UE8M0`) latent-`768` Shortcut-MoE with `tanh`-clamped `squared_relu`, and a bundled depth-3 `mtp_layers.0` drafter. Mistral's vLLM fork targets `SM100` (`B200`) FlashMLA/CuTeDSL and falls back to generic Triton kernels on `sm_120a`.

A single **NVIDIA RTX PRO 6000 Blackwell (`sm_120a`, 96 GB GDDR7 @ `1,792 GB/s`, 188 SMs, 128 MB L2)** holds all `~53–56 GiB` of trunk + MTP weights in VRAM with `~39–42 GiB` left over for `256K–1M` context (`5.4 KB/tok` across 8 FP8 MQA + indexer layers) while reading only `~5.3 GB` of active weights per step (`~260–295 tok/s` plain `M=1` roofline; `~500–800+ tok/s` with depth-3 MTP + `SuffixHashTable`). Building a zero-`cuBLAS`, `dlopen`-only native `sm_120a` runner in `lunatic-local` loads the unmodified Hugging Face directory directly and drives `RTX PRO 6000` to its physical silicon limit.

## 2. Goals, Non-Goals & Constraints

- **Goals:**
  - Load `mistralai/NemoChonk-Nano-95B-A7B-Preview` directly (`params.json`, `tekken.json` v15, `consolidated-00001..00004.safetensors`) with zero offline conversion.
  - Implement exact Tekken v15 tokenization (`1,000` special tokens `0..999` + `261,144` base64 BPE ranks `1000..262143`) and Mistral v15 chat/reasoning/tool protocol (`[SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]`, `[MODEL_SETTINGS]{"reasoning_effort": "low"|"high"|"max"}[/MODEL_SETTINGS]`, `[INST]`, `[THINK]...[/THINK]`, `[TOOL_CALLS]name[ARGS]{...}`, `[TOOL_RESULTS]`).
  - Achieve maximum single-GPU `RTX PRO 6000` (`sm_120a`) prefill (`pp4096`), decode (`T = 0` and recommended `T = 1.0, top_p = 1.0, min_p = 0.005`), long-context (`128K–256K+` NIAH), and depth-3 `MTP` (`M = 4`, extendable to `w <= 8` via `SuffixHashTable` / `"prediction"` `BurstEdit`) throughput with 100% speculative-vs-`M=1` parity.
  - Benchmark head-to-head against Mistral's `Mistral5-NemoChonk-Preview` vLLM fork on a dedicated rented Vast.ai `RTX PRO 6000` and destroy the rental immediately after log retrieval.
- **Non-Goals / Anti-Goals:**
  - Multimodal `vision_encoder` (`patch_conv` / Pixtral ViT) and multi-GPU `TP > 1` are out of scope for Phase 1 (`vision_encoder.*` tensors in `consolidated-*.safetensors` are skipped cleanly at load time, saving `~3.1 GiB` VRAM).
  - Never touch any of the 10 existing active `RTX PRO 6000` Vast.ai instances on the account.
- **Constraints:**
  - Zero `cuBLAS`, zero `NCCL`, zero `libcudart` linkage (`dlopen("libcuda.so.1")` only; `GLIBC <= 2.35`).
  - `CUDA_ARCHS=sm_120a,sm_86,sm_121a` compiles cleanly (`#if LF_ARCH >= 1200` hardware `mxf8f6f4` / `mxf4nvf4` block-scaled MMA with portable fallback on `sm_86`).
  - `0` `ptxas` register spills on hot decode/verify kernels and `0` `compute-sanitizer` errors.

## 3. Approaches Considered

1. **Selected — Direct Consolidated Loader + Native `sm_120a` `MXFP8 × MXFP4` Block-Scaled MMA + Overlapped Shortcut-MoE + CUDA-Graphed Depth-3 MTP:** Converts `.qscale_weight`-paired BF16 weights on load to native `1×32` `MXFP8` (`E4M3` + `UE8M0`), keeps `512`-expert `MXFP4` weights in native `E2M1` + `UE8M0`, overlaps `shortcut_moe_pos1` routed MoE with `GDP`/`DSA` mixers on a graph-captured side stream, and pipelines `verify(4..8) -> commit -> 3-step MTP draft` on GPU.
2. **Rejected — Offline GGUF Conversion:** `llama.cpp` does not support `NemoChonk` (#35027), and repacking `59 GiB` on disk doubles storage and breaks zero-setup HF directory serving.
3. **Rejected — Dequantizing `MXFP4` Experts or `.qscale_weight` Projections to BF16:** Would bloat VRAM above `190 GiB` (exceeding 96 GB `RTX PRO 6000`) and forfeit Blackwell `sm_120a` block-scaled Tensor Core throughput.

## 4. Exact Architecture & Kernel Design

1. **Tekken v15 Tokenizer & Chat Protocol (`crates/tokenizer/src/lib.rs`, `crates/serve/src/mistral_chat.rs`):**
   - `Tokenizer::from_tekken_file` / `from_hf_dir` fallback when `tekken.json` is present: special IDs `0..default_num_special_tokens` (`1000`), ordinary BPE IDs `1000 + rank` decoded from base64 `token_bytes` with integer pair-merge table derived directly from `rank` order (`O(N)` Tiktoken byte-BPE, zero control-token injection).
   - `mistral_chat`: renders `<s>` + optional `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]` + optional `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]` + `[MODEL_SETTINGS]{"reasoning_effort": "<low|high|max>"}[/MODEL_SETTINGS]` + `[INST]...[/INST]` turns, splits `[THINK]` (`34`) .. `[/THINK]` (`35`) into `reasoning_content` / Anthropic `thinking` / Responses `reasoning`, and parses `[TOOL_CALLS]` (`9`) `<name>` `[ARGS]` (`32`) `<json>` tool calls across buffered and SSE endpoints.
2. **Sublayer-to-Block Loader & On-Load `MXFP8` Compression (`crates/cuda/src/{nemochonk_config.rs, nemochonk_weights.rs}`):**
   - Parses `params.json` (`hybrid_layer_pattern` of `72` sublayers -> `40` `DecoderBlock`s via `blocks_of_sublayers`: `32` `GDP` + `8` `DSA` mixers, paired with `4` dense `ClampedReLU2` FFNs, `28` `LatentShortcutMoE`s, and `8` `None` FFN blocks) plus `mtp_layers.0` (`depth = 3`).
   - Converts any `.weight` paired with `.qscale_weight` (`F32` power-of-two `[N, K/32]`) on load into `LinearWeight::Mxfp8` (`E4M3` `[N, K]` + `UE8M0` `[N, K/32]`). Stacks `512` `experts.{e}.{w1,w2}.{weight,weight_scale}` contiguously into `[512, 4096, 384]` / `[512, 768, 2048]` `U8` + `UE8M0` scale buffers (`46.22 GiB` total across 29 MoE layers, uploaded shard-by-shard with zero duplicate host peak). Skips `vision_encoder.*`, `patch_merger.*`, `pre_mm_projector_norm.*`, and `vision_language_adapter.*`.
3. **Fused `sm_120a` CUDA Kernels (`crates/cuda/cu/nemochonk_ops.cu`):**
   - **`nc_wide_embed_init` & `nc_wide_write_read_rmsnorm`:** Initializes `[M, 3, 3072]` from `tok_embeddings`; fuses `retention = 1 - 0.1 * sigmoid(-ret_logit)`, `write = 2 * sigmoid(write_logit)`, dual update `routed_out + shared_out`, and 1 or 2 `WideRead`s (`bf16(sigmoid(read_logit))` weighted sum -> `RMSNorm` -> BF16 + optional `1×32` `MXFP8` `[E4M3, UE8M0]`).
   - **`nc_clamped_relu2_mxfp8`:** Non-gated `y = relu(bf16(16 * tanh(x / 16)))^2` fused with `1×32` `MXFP8` quantization for dense FFNs, shared experts, and routed experts.
   - **`nc_router_sigmoid_bias_top10` & `nc_mxfp4_moe_{w1_relu2, w2_combine}`:** Exact `scores = sigmoid(logits)`, `keys = scores + router_biases` (`score` space), deterministic `top-10` selection, `weights = (scores_top10 / sum) * 3.16`, LPT-sorted `sm_120a` `mxf8f6f4` (`E4M3 × E2M1`, `UE8M0` scales) Tensor-Core tiles for `M >= 4` / prefill and warp-vectorized `MXFP4 × MXFP8` GEMV for `M = 1..4` decode, ending in fused `RMSNorm(768)` (`routed_expert_norm`).
   - **`nc_gdp_conv4_silu` & `nc_gdp_recur_h3_gated_norm`:** Width-4 causal depthwise conv1d + SiLU over `16,896` `[q|k|v]` channels (with `3 + MAX_SPEC` history ring) + 24-CTA register-resident FP32 `[64, 128]` 3-Householder delta-rule update (`decay` on `u=0` only, L2-norm `eps=1e-6` on `k_{0..2}` and `q`, `q * 128^-0.5` readout on `u=2`, `5`-slot ring state for instant speculative rollback, and fused post-gate `RMSNormGated` `rms_norm_64(o * silu(gate)) * o_norm_w`). Chunked `3-step` expanded WY/block recurrence accelerates large-`M` prefill.
   - **`nc_dsa_idx_{k_write, q_prep, score_topk2048}` & `nc_dsa_mqa_fp8_{write, attn}`:** Fused LayerNorm (`1e-6`) + power-of-two FP8 `132 B` indexer key cache & `528 B` `fp8_ds_mla` MQA `[K(256)|V(256)|4×f32]` cache; zero-sort direct causal range when `seq_len <= 2048` and parallel FP8 ReLU-dot + histogram/radix `top-2048` when `seq_len > 2048`; shared-KV 16-head `hd=256` split-K decode & Tensor-Core prefill MQA (`scale = 1/16`).
4. **Runner, Overlapped CUDA Graphs, Depth-3 MTP (`M = 4..8`) & Serving (`crates/cuda/src/nemochonk_runner.rs`, `crates/serve/src/lib.rs`, `crates/cli/src/bin/perf_nemochonk.rs`):**
   - Dual-stream (`stream` + `stream_moe`) event-synchronized `ShortcutMoE || Mixer` overlap captured inside `M=1` and `verify(w)` (`w in {4, 8}`) CUDA Graphs.
   - Depth-3 sequential `mtp_layers.0` drafting (`3` draft tokens + optional `SuffixHashTable` / `"prediction"` extension to `w = 8`), verified in one target pass for both greedy (`T = 0`) and position-seeded on-GPU sampling (`T > 0`, `ink2_sample_rows_f32` supporting `min_p = 0.005`), plus single-slot multi-turn `PrefixCache` (GDP states + conv tails + last hidden).
