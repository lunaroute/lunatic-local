# GLM-5.3-Flash NVFP4 on 2× DGX Spark (`TP=2` RoCEv2 RDMA) — Design

## Intent & Scope

Run `nvidia/GLM-5.3-Flash-NVFP4` (`Glm5NextForConditionalGeneration`, 321B / ~18B active MoE, 190.4 GiB across 33 safetensors shards, MIT) natively on **2× NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GiB UMA each)** over `lunatic-local`'s existing dual-rail RoCEv2 RDMA `TP=2` transport (`--peer sparky2`), with zero cuBLAS/NCCL dependencies.

### v1 Goals
- **Text-only LLM engine (`Glm5Cuda`)** on CUDA `sm_121a` (and `sm_120a` / `sm_86` where compatible), supporting `TP=1` (for miniature/synthetic parity tests) and `TP=2` (for 2× DGX Spark via `--peer` or local 2-GPU).
- **Direct sharded HF safetensors loader** streaming per-rank slices directly to GPU buffers without staging full 190 GiB weights in host RAM, keeping each Spark under ~95 GiB peak UMA.
- **Exact architectural fidelity** to `transformers`' `Glm5NextTextModel`:
  - 4-stream **mHC** (`hc_mult=4`, Sinkhorn-Knopp 20 iterations, unweighted mean `HyperHead`).
  - **34 KDA** (Kimi Delta Attention) linear-attention layers (`64` heads × `128` dim, per-`k_dim` exponential decay `g = -5 * sigmoid(exp(A_log) * (f_b(f_a(x)) + dt_bias))`, causal depthwise conv1d `k=4` + SiLU, L2-normalized Q/K, sigmoid-gated `RMSNorm`).
  - **11 NoPE MLA / DSA** sparse-attention layers (`64` heads, `qk_nope_head_dim=256`, `qk_rope_head_dim=0`, `v_head_dim=256`, `kv_lora_rank=512`, `q_lora_rank=1536`, `index_n_heads=32`, `index_head_dim=128`, `index_kpool=4` learned key-pool compression with `index_kpool_compress_ape`/`gate`, `index_topk=2048` + tail).
  - **3 dense NVFP4 MLPs** (`intermediate_size=12288`) + **42 NVFP4 MoE layers** (`288` routed experts × `2048`, `1` BF16 shared expert × `2048`, top-8 FP32 sigmoid router with `e_score_correction_bias`, `norm_topk_prob=true`, `routed_scaling_factor=2.5`, clamped SwiGLU `swiglu_limit=10.0`).
- **Full `serve` / CLI / cluster integration:** `serve` (`/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decisions`, `/v1/systemone`, GLM-5 chat template & `<tool_call>` XML tool calling), `info`, `probe`/`catalog`, `proxy --peer`, and `perf_glm5` benchmark/parity binary.
- **CUDA-Graphed `M=1` decode**, single-entry GPU prefix cache, and `T >= 0` on-GPU sampling.

### Non-Goals (Deferred)
- **24L BF16 vision tower (`glm5_next_vision`)**: deferred to v2 (`vision: false` in v1).
- **Layer 45 BF16 MTP (`layers.45.*`, 13.5 GiB unquantized)**: skipped in v1 to preserve ~25 GiB UMA headroom per Spark; phase-2 toggle (optionally quantized to Q8/NVFP4) once base parity and throughput are verified.
- **GGUF / Metal / Vulkan backends** and **multi-slot `--slots > 1`**: out of scope for v1.

---

## Memory Budget (2× DGX Spark, 121 GiB usable RAM each)

Skipping `model.visual.*` (~0.7 GiB) and `layers.45.*` (~13.5 GiB) leaves ~175.5 GiB of text weights:
- **Per-Spark `TP=2` weights:** ~88.5 GiB (all 288 routed experts & 3 dense MLPs intermediate-sharded 50/50; KDA & MLA heads split 32/32; `lm_head` vocab-sharded 77,440 rows/rank; `embed_tokens` replicated at 1.18 GiB).
- **Per-Spark KV & recurrent state (`--ctx 131072`):**
  - 11 MLA layers × 131,072 × 512 × FP16 = **1.48 GiB** (or 0.74 GiB FP8); compressed indexer keys `k_pool` (32,768 groups × 128 × FP16) = **88 MiB**.
  - 34 KDA layers × 32 local heads × 128 × 128 × FP32 = **71.3 MiB** + conv1d states (~1 MiB).
- **Scratch + RDMA rings + OS:** ~6–8 GiB → **~96 GiB total per Spark** (~25 GiB headroom).

---

## Approaches Considered

1. **Dedicated `Glm5Cuda` engine reusing `NemoChonk`'s `TP=2` RDMA & `sm_121a` NVFP4 MoE primitives (Recommended & Approved)**
   - Mirrors `crates/cuda/src/nemochonk_{weights,runner,tp}.rs` + `crates/cuda/cu/glm5_ops.cu`, reusing `QscLinear` / `sm_121a` `W4A16`/`W4A4` NVFP4 grouped MoE, `TpRankEndpoints` dual-rail RDMA AllReduce, and `RdmaMailbox`.
   - **Sharding:** Pure **TP=2 intermediate sharding** (`moe_intermediate_size = 1024/rank`, `intermediate_size = 6144/rank`, `32` attention/KDA heads/rank, vocab-parallel `lm_head`). Every token activates 8 experts symmetrically on both Sparks with zero straggler imbalance, using 1 fused AllReduce `[T, 4096]` per attention/KDA subblock and 1 fused AllReduce `[T, 4096]` per MoE/dense subblock (90 AllReduces/token ≈ 0.65 ms RDMA overhead at 7.1 µs/AR).
   - **Pros:** Minimal code, zero straggler penalty on `M=1` decode, exact reuse of verified 2-Spark RDMA transport and `sm_121a` NVFP4 kernels.
   - **Cons:** New CUDA kernels needed for KDA recurrence/chunked scan, `index_kpool=4` compression, and mHC Sinkhorn-20.

2. **EP=2 (144 experts/rank) + TP=2 attention**
   - Same memory and same 1 AllReduce/MoE layer, but random top-8 expert skew (e.g. 6 on rank 0, 2 on rank 1) stalls `M=1` decode by up to 50% on the heavier rank. Rejected (same finding as `NemoChonk` on 2× Spark).

3. **Convert HF NVFP4 to a GGUF + `.qsc` sidecar first**
   - Doubles disk footprint (+190 GiB) and risks OOMing a 121 GiB Spark during conversion. Rejected in favor of direct per-rank streaming from HF safetensors.

---

## Architecture & Key Decisions

- **Config & Detection (`crates/model/src/glm5_config.rs`):** Parse `config.json` (`model_type == "glm5_next"`, `text_config`) + `hf_quant_config.json`; auto-detect HF directories in `serve`, `info`, `probe`, `catalog`, and `proxy`.
- **Direct Streaming Loader (`crates/cuda/src/glm5_weights.rs`):**
  - Open `model.safetensors.index.json`, iterate shard-by-shard (mmapping one 6 GiB shard at a time and dropping it before the next), slicing only rank `r`'s half of each sharded tensor directly into GPU memory.
  - Convert ModelOpt NVFP4 `(weight [uint8], weight_scale [fp8_e4m3], weight_scale_2 [f32])` on-the-fly into `sm_121a` repacked NVFP4 (`QscLinear` / grouped MoE layout) — **0 extra host RAM copies**.
  - Concatenate per-layer `self_attn.{q,k,v}_conv1d.weight` (`3 × [8192, 1, 4]`) into rank-local `[3 * 4096, 4]` conv weights; pre-split `kv_b_proj` into rank-local `W_UK [32, 256, 512]` and `W_UV [32, 256, 512]` for absorbed NoPE MLA decode.
- **CUDA Kernels (`crates/cuda/cu/glm5_ops.cu`, 0 `ptxas` spills on `sm_121a`):**
  - `glm5_mhc_prep` & `glm5_mhc_combine`: unweighted RMSNorm over `[4*4096]` + `fn` projection + Sinkhorn-20 + collapse/expand+mix.
  - `glm5_kda_conv_silu`, `glm5_kda_forget_gate`, `glm5_kda_step_m1` / `glm5_kda_prefill_chunk`, `glm5_kda_out_norm_gate`: exact FP32 KDA state update with per-`k_dim` decay `exp(g)` and sigmoid-gated `RMSNorm`.
  - `glm5_mla_absorb_q`, `glm5_mla_decode_mqa` / `glm5_mla_prefill`, `glm5_dsa_kpool_compress`, `glm5_dsa_score_topk`: NoPE MLA (`qk_rope_head_dim=0`) + 4-token compressed indexer key pooling (`index_kpool=4`, always include tail `0..3`).
  - `glm5_clamped_swiglu` (`gate.min(10.0)` / `up.clamp(-10.0, 10.0)`) and `glm5_moe_router` (FP32 sigmoid + `e_score_correction_bias`, top-8, `norm_topk_prob`, `* 2.5`).
- **Runner (`crates/cuda/src/glm5_runner.rs`):**
  - `Glm5Cuda` supporting `TP=1` and `TP=2` (via `TpRankEndpoints` + `RdmaMailbox`), CUDA-graphed `M=1` decode, chunked prefill (`chunk = 1024..2048`), single-entry GPU prefix cache, and `eval_logits` / `generate_stream`.
- **Chat Template & Tool Calling (`crates/serve/src/glm5_chat.rs`):**
  - `[gMASK]<sop>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|observation|>`, `<think>...</think>`, `Reasoning Effort: Low|High|Max`, and `<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>` XML parsing/streaming.
- **Verification Plan:**
  1. Unit & miniature parity against PyTorch `transformers` `Glm5NextTextModel` on `yujiepan/glm-5.3-flash-tiny-random` (or synthetic checkpoint) at `TP=1` and loopback RDMA `TP=2` (prefill logits, greedy decode tokens, KDA state, DSA kpool compression, mHC Sinkhorn-20).
  2. Real-checkpoint `nvidia/GLM-5.3-Flash-NVFP4` on `sparky1` + `sparky2` (`--peer sparky2`): memory footprint, `pp2048`/`pp4096`, `tg128`, long-context NIAH, and HTTP `/v1/chat/completions` + tool-calling smoke tests.
  3. `0` `ptxas` stack spills on `sm_121a` and `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`.
