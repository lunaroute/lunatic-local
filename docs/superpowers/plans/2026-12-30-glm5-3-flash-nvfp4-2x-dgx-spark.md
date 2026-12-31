# GLM-5.3-Flash NVFP4 on 2× DGX Spark (`TP=2` RoCEv2 RDMA) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Run `nvidia/GLM-5.3-Flash-NVFP4` (`glm5_next`, 321B / ~18B active MoE) text-only natively on 2× NVIDIA DGX Spark (`sm_121a`, `TP=2` via dual-rail RoCEv2 RDMA `--peer`), with full `serve`, `perf_glm5`, `info`, `probe`/`catalog`, and `proxy` integration.

**Architecture:** Dedicated `Glm5Cuda` / `Glm5Engine` mirroring `NemoChonkEngine`'s `TP=1|2` + 2-Spark RDMA runner pattern, streaming per-rank slices directly from the 33 HF safetensors shards into `sm_121a` repacked NVFP4 (`QscLinear` / grouped MoE) + BF16 attention/shared weights, backed by new `crates/cuda/cu/glm5_ops.cu` kernels for 4-stream mHC Sinkhorn-20, KDA linear attention, NoPE MLA + `index_kpool=4` compressed DSA, and clamped SwiGLU.

**Tech Stack:** Rust workspace (`model`, `cuda`, `serve`, `cli`), CUDA C++17 (`sm_121a` / `sm_120a` / `sm_86`, zero cuBLAS/NCCL), `libibverbs.so.1` (`dlopen` dual-rail RoCEv2 RDMA via existing `TpRankEndpoints` / `RdmaMailbox`), Hugging Face `transformers` (`yujiepan/glm-5.3-flash-tiny-random` for miniature parity, `nvidia/GLM-5.3-Flash-NVFP4` on `sparky1` + `sparky2` for real-checkpoint validation).

**Spec:** `docs/superpowers/specs/2026-12-30-glm5-3-flash-nvfp4-2x-dgx-spark-design.md`

## Global Constraints

- Text-only v1: skip `model.visual.*` (~0.7 GiB) and Layer 45 BF16 MTP (`layers.45.*`, ~13.5 GiB); `vision: false`, `has_draft: false`, single slot (`--slots 1`).
- Peak UMA per Spark must stay under ~100 GiB on 121 GiB DGX Sparks: stream one 6 GiB safetensors shard at a time and slice only rank `r`'s half directly to GPU memory (zero full-model host copy, no 190 GiB GGUF/sidecar).
- Zero `ptxas` stack spills across all `crates/cuda/cu/*.cu` on `-arch=sm_121a`.
- `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` must pass cleanly.
- All CUDA tests on `GB10` (`sm_121a`) must run with `-- --test-threads=1`.
- Update `crates/cli/src/catalog.rs` and `crates/cli/src/probe.rs` in lockstep when adding the model.

## Review Focus

1. **KDA per-`k_dim` exponential decay vs scalar-per-head GDN:** `g = -5.0 * sigmoid(exp(A_log[h]) * (f_b(f_a(x)) + dt_bias))` has shape `[T, 64, 128]` and decays each row `k` of `S[k, v]` independently (`S[k, v] *= exp(g[k])`), and `o_norm` uses `sigmoid(gate)` (not `silu`). Pinned in Task 2 kernel parity test.
2. **mHC Sinkhorn-20 transpose and initial column norm:** `comb` does softmax over the last dim, adds `hc_eps`, normalizes columns first (`dim=-2`), then 19× (row then col), and applies `comb.T @ residual` (transposed!). Pinned in Task 2 kernel parity test.
3. **`index_kpool=4` incomplete tail handling across chunked prefill + decode:** Tokens `[0..4g)` form complete compressed groups; the unfinished `1..3` tail tokens are retained in `kpool_tail`, always included in attention (`index_kpool_always_select_tail=true`), and flushed into a new compressed group when the next decode/prefill token completes a multiple of 4. Pinned in Task 2 and Task 4 parity tests.
4. **NVFP4 `weight_scale_2` / `input_scale` conventions on `nvidia/GLM-5.3-Flash-NVFP4`:** ModelOpt stores `weight [uint8]`, `weight_scale [fp8_e4m3]`, `weight_scale_2 [f32]`; missing or non-positive/non-finite scales must error rather than silently corrupt logits, and `input_scale` must be handled consistently with `QscLinear` (`W4A16` / `W4A4`). Pinned in Task 3 loader test.
5. **Shard-by-shard memory hygiene & `TP=2` vocab-parallel argmax / `o_proj` / MoE AllReduce:** Unaligned `vocab_size` or `TP=2` rank-0/rank-1 mismatch must never diverge from `TP=1` beyond BF16/FP32 reduction tolerance (`< 5e-3`). Pinned in Task 5 loopback RDMA `TP=2` vs `TP=1` parity test.

---

## File Structure

- `crates/model/src/glm5_config.rs` — `Glm5Config`, `Glm5LayerKind`, `Glm5MlpKind`, `is_glm5_dir`, `from_dir`, memory estimator for `info`/`probe`.
- `crates/cuda/cu/glm5_ops.cu` — CUDA kernels: mHC Sinkhorn-20 prep/combine, KDA conv1d+SiLU, KDA forget gate, KDA `M=1` & chunked prefill recurrence, KDA gated RMSNorm, NoPE MLA Q-absorb & decode/prefill attention, `index_kpool=4` compression & DSA score/top-k, clamped SwiGLU (`limit=10.0`), FP32 sigmoid MoE router with `e_score_correction_bias`.
- `crates/cuda/build.rs` & `crates/cuda/src/runtime.rs` — compile and register `glm5_ops.cu`.
- `crates/cuda/src/glm5_weights.rs` — streaming shard-by-shard HF safetensors loader for `TP=1|2` (`Glm5Weights`, `Glm5TpShard`, `Glm5KdaGpu`, `Glm5DsaGpu`, `Glm5MoEGpu`).
- `crates/cuda/src/glm5_runner.rs` — `Glm5Runner` (per-rank execution, CUDA-graphed `M=1` decode, chunked prefill, single-entry GPU prefix cache, `T >= 0` sampling) and `Glm5Engine` (`TP=1` local + `TP=2` local/RDMA `--peer`).
- `crates/cuda/src/cluster.rs` & `crates/cuda/src/engine.rs` — add `ClusterEngineKind::Glm5` and worker dispatch.
- `crates/serve/src/glm5_chat.rs` — GLM-5 chat template (`[gMASK]<sop>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|observation|>`, `<think>`, `Reasoning Effort`, `<tool_call>` XML parsing/streaming).
- `crates/serve/src/lib.rs` — wire `CudaGraph::Glm5` into `serve` (all HTTP surfaces).
- `crates/cli/src/bin/perf_glm5.rs`, `crates/cli/src/main.rs`, `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, `crates/cli/src/proxy/` — `perf_glm5`, `info`, `catalog`/`probe`, and `proxy --peer` support.
- `crates/cuda/tests/glm5_kernels.rs` & `crates/cuda/tests/glm5_parity.rs` — kernel unit parity, `TP=1` & loopback RDMA `TP=2` miniature parity against PyTorch reference.

---

### Task 1: `Glm5Config` Parsing, Detection & Memory Estimator

**Files:**
- Create: `crates/model/src/glm5_config.rs`
- Modify: `crates/model/src/lib.rs`, `crates/cuda/src/lib.rs`
- Test: `crates/model/src/glm5_config.rs` (`#[cfg(test)] mod tests`)

**Interfaces:**
- Produces:
  - `pub enum Glm5LayerKind { Kda, Dsa }`
  - `pub enum Glm5MlpKind { Dense, Sparse }`
  - `pub struct Glm5Config` (all `text_config` fields from `nvidia/GLM-5.3-Flash-NVFP4/config.json`: `vocab_size`, `hidden_size`, `num_hidden_layers`, `first_k_dense_replace`, `intermediate_size`, `moe_intermediate_size`, `n_routed_experts`, `n_shared_experts`, `num_experts_per_tok`, `routed_scaling_factor`, `norm_topk_prob`, `swiglu_limit`, `hc_mult`, `hc_eps`, `hc_sinkhorn_iters`, `rms_norm_eps`, `linear_num_heads`, `linear_head_dim`, `linear_conv_kernel_dim`, `linear_lower_bound`, `num_attention_heads`, `q_lora_rank`, `kv_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`, `index_n_heads`, `index_head_dim`, `index_topk`, `index_kpool`, `index_kpool_always_select_tail`, `max_position_embeddings`, `eos_token_ids: Vec<u32>`, `layer_types: Vec<Glm5LayerKind>`, `mlp_layer_types: Vec<Glm5MlpKind>`, `is_nvfp4: bool`)
  - `Glm5Config::is_glm5_dir(path: &Path) -> bool`
  - `Glm5Config::from_dir(dir: &Path) -> Result<Self>`
  - `Glm5Config::estimate_memory_bytes(&self, ctx_len: usize, tp_size: usize) -> (u64, u64)` (weights_per_rank, kv_and_state_per_rank)

- [ ] **Step 1: Write failing unit tests in `crates/model/src/glm5_config.rs`**
  Test parsing both the real `nvidia/GLM-5.3-Flash-NVFP4` `config.json` + `hf_quant_config.json` snippet (asserting `num_hidden_layers == 45`, `34` `Kda` + `11` `Dsa` layers, `3` `Dense` + `42` `Sparse` MLPs, `is_nvfp4 == true`, `estimate_memory_bytes(131072, 2)` returns weights in `84..94 GiB` and KV+state `< 2.5 GiB`) and `yujiepan/glm-5.3-flash-tiny-random` (`indexed_attention` alias for `deepseek_sparse_attention`), plus rejecting `qk_rope_head_dim != 0` or `hc_mult != 4`.
- [ ] **Step 2: Run test to verify it fails**
  Run: `cargo test --locked -p model glm5_config`
  Expected: FAIL (module not defined).
- [ ] **Step 3: Implement `crates/model/src/glm5_config.rs` and export from `crates/model/src/lib.rs` and `crates/cuda/src/lib.rs`**
  Accept both `"deepseek_sparse_attention"` and `"indexed_attention"` as `Glm5LayerKind::Dsa`. Validate invariants (`hc_mult == 4`, `qk_rope_head_dim == 0`, `index_kpool == 4`, `linear_conv_kernel_dim == 4`).
- [ ] **Step 4: Run tests to verify pass**
  Run: `cargo test --locked -p model glm5_config`
  Expected: PASS.
- [ ] **Step 5: Commit**
  `git add crates/model/src/glm5_config.rs crates/model/src/lib.rs crates/cuda/src/lib.rs && git commit -m "feat(model): add Glm5Config parser, directory detection, and memory estimator"`

---

### Task 2: Core `glm5_ops.cu` CUDA Kernels & Kernel-Level Parity Tests

**Files:**
- Create: `crates/cuda/cu/glm5_ops.cu`
- Modify: `crates/cuda/build.rs`, `crates/cuda/src/runtime.rs`
- Create: `crates/cuda/tests/glm5_kernels.rs`

**Interfaces:**
- Produces CUDA kernels in `glm5_ops.cu`:
  - `glm5_mhc_prep_f32` — `[T, 4, D]` BF16/F32 -> unweighted RMSNorm over `4*D` -> `fn [24, 4*D]` dot -> `pre[4], post[4], comb[4,4]` (Sinkhorn-20: col norm first, then 19× row-then-col) + collapsed `[T, D]` + `RMSNorm(collapsed, ln_w)`.
  - `glm5_mhc_combine_bf16` — `x'[s] = post[s] * y + sum_r comb[r, s] * x[r]` (exact `comb.T @ x`).
  - `glm5_mhc_head_mean_rmsnorm` — unweighted mean of 4 streams + final `RMSNorm`.
  - `glm5_kda_conv_silu` — causal depthwise conv1d (`k=4`) + SiLU updating `[3*qkv_local, 3]` conv state (both `M=1` and `M > 1` prefill).
  - `glm5_kda_forget_gate` — `g = lower_bound * sigmoid(exp(A_log[h]) * (f_b + dt_bias))` (`lower_bound = -5.0`).
  - `glm5_kda_step_m1` & `glm5_kda_prefill` — exact FP32 KDA recurrence with per-`k_dim` decay `exp(g[t, h, k])`, L2-norm Q (`* 1/sqrt(128)`) & K, state `[H_local, 128, 128]`.
  - `glm5_kda_out_norm_gate` — per-head FP32 `RMSNorm(out, o_norm_w) * sigmoid(gate)`.
  - `glm5_dsa_kpool_compress` — appends incoming `(k_idx, gate)` to `kpool_tail[0..3]`, emits compressed `k_pool[g] = sum_i softmax(gate_i + ape_i) * k_i` for every complete group of 4, updates tail.
  - `glm5_dsa_score_topk` — scores `q_idx [T, 32, 128]` against `k_pool [G, 128]` (`sum_h (w[h]/sqrt(32)) * ReLU((q·k)/sqrt(128))`), selects top `min(G, topk/4)` groups -> expands to physical token indices + appends unfinished tail tokens (`0..3`).
  - `glm5_mla_absorb_q` (`q_nope [T, H_local, 256] @ W_UK [H_local, 256, 512] -> q_abs [T, H_local, 512]`), `glm5_mla_decode_mqa` (NoPE sparse/dense MQA over cached `c_kv [S, 512]` with `scale = 1/sqrt(256)`), `glm5_mla_project_v` (`o_lat [T, H_local, 512] @ W_UV^T -> o_head [T, H_local, 256]`).
  - `glm5_clamped_swiglu` — `silu(min(gate, 10.0)) * clamp(up, -10.0, 10.0)`.
  - `glm5_moe_router_topk` — FP32 `sigmoid(logits)`, `+ e_score_correction_bias` for top-8 selection, gather raw `sigmoid` scores, normalize by `sum + 1e-20`, multiply by `routed_scaling_factor (2.5)`.

- [ ] **Step 1: Write failing kernel parity tests in `crates/cuda/tests/glm5_kernels.rs`**
  CPU FP64/FP32 reference implementations for every op above (mHC Sinkhorn-20 + `comb.T @ x`, KDA per-`k_dim` decay + sigmoid `o_norm`, `kpool=4` compression with tail wrap across chunks of 3+2+4 tokens, NoPE MLA absorbed attention, clamped SwiGLU at values `[-15, 0, 5, 15]`, sigmoid MoE router with correction bias) asserting max abs diff `< 1e-4` (FP32) / `< 2e-3` (BF16).
- [ ] **Step 2: Register `glm5_ops.cu` in `crates/cuda/build.rs` and `crates/cuda/src/runtime.rs` and verify test fails to find kernels**
  Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glm5_kernels -- --test-threads=1`
  Expected: FAIL.
- [ ] **Step 3: Implement `crates/cuda/cu/glm5_ops.cu` with 0 `ptxas` spills on `sm_121a`**
  Verify `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v crates/cuda/cu/glm5_ops.cu` prints `0 bytes spill stores, 0 bytes spill loads` for every kernel.
- [ ] **Step 4: Run kernel parity tests**
  Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glm5_kernels -- --test-threads=1`
  Expected: PASS (all kernel tests green).
- [ ] **Step 5: Commit**
  `git add crates/cuda/cu/glm5_ops.cu crates/cuda/build.rs crates/cuda/src/runtime.rs crates/cuda/tests/glm5_kernels.rs && git commit -m "feat(cuda): add glm5_ops.cu kernels (mHC, KDA, NoPE MLA/kpool-DSA, clamped SwiGLU, router) with parity tests"`

---

### Task 3: Streaming Sharded HF Safetensors Loader (`glm5_weights.rs`)

**Files:**
- Create: `crates/cuda/src/glm5_weights.rs`
- Modify: `crates/cuda/src/lib.rs`
- Test: `crates/cuda/tests/glm5_parity.rs` (loader + synthetic NVFP4 round-trip test)

**Interfaces:**
- Consumes: `Glm5Config`, `QscLinear`, `DeviceBuffer`, `safetensors` mmap reader.
- Produces:
  - `pub struct Glm5TpShard { pub rank: usize, pub world: usize }`
  - `pub struct Glm5Weights` (holds per-rank GPU weights for 45 layers: `embed_tokens`, `lm_head` (vocab-sharded), `final_norm`, per-layer `hc_attn`/`hc_ffn`, `Glm5MixerGpu::Kda(Glm5KdaGpu)` | `Glm5MixerGpu::Dsa(Glm5DsaGpu)`, `Glm5FfnGpu::Dense(Glm5DenseFfnGpu)` | `Glm5FfnGpu::MoE(Glm5MoEGpu)`, `vram_bytes: usize`)
  - `Glm5Weights::load(dir: &Path, cfg: &Glm5Config, shard: Glm5TpShard, sm: Sm, stream: &Stream) -> Result<Self>`

- [ ] **Step 1: Write failing loader test in `crates/cuda/tests/glm5_parity.rs`**
  Build a tiny synthetic 2-layer `glm5_next` HF directory (1 KDA + Dense NVFP4 layer, 1 DSA + 8-expert NVFP4 MoE layer, plus dummy `model.visual.*` and `layers.45.*` tensors that must be skipped, plus a negative test with `weight_scale_2 = 0.0` that must return `Err`). Verify `Glm5Weights::load` succeeds for `TP=1` and `TP=2` (rank 0 and rank 1), skips visual/MTP tensors, and errors on invalid scales.
- [ ] **Step 2: Run test to verify it fails**
  Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glm5_parity glm5_weights_loader -- --test-threads=1`
  Expected: FAIL.
- [ ] **Step 3: Implement `crates/cuda/src/glm5_weights.rs`**
  Iterate `model.safetensors.index.json` grouped by shard filename (or single `model.safetensors`), mmapping one shard at a time, skipping `model.visual.*` and `layers.45.*`. For each rank-sharded tensor:
  - KDA: shard `q/k/v_proj`, `f_b_proj`, `g_b_proj`, `b_proj`, `dt_bias`, `A_log`, `{q,k,v}_conv1d` along head dim (`32/rank`), `o_proj` along input dim; replicate `f_a_proj`, `g_a_proj`, `o_norm`.
  - MLA/DSA: shard `q_b_proj`, `kv_b_proj` (pre-split into `W_UK` and `W_UV`), `o_proj` along head dim (`32/rank`); replicate `q_a_proj`, `kv_a_proj_with_mqa`, `indexer.*`.
  - Dense NVFP4 MLPs (`0..3`) & 288-expert NVFP4 MoEs (`3..44`): shard `gate_proj`/`up_proj` along output dim and `down_proj` along input dim (`inter / world` per rank), packing ModelOpt `(weight, weight_scale, weight_scale_2)` directly into `sm_121a` repacked NVFP4 (`QscLinear` / grouped MoE buffer) with strict `scale_2.is_finite() && scale_2 > 0.0` check.
  - `lm_head`: shard along vocab dim (`vocab_start..vocab_end`).
- [ ] **Step 4: Run test to verify pass**
  Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glm5_parity glm5_weights_loader -- --test-threads=1`
  Expected: PASS.
- [ ] **Step 5: Commit**
  `git add crates/cuda/src/glm5_weights.rs crates/cuda/src/lib.rs crates/cuda/tests/glm5_parity.rs && git commit -m "feat(cuda): streaming shard-by-shard HF NVFP4/BF16 loader for GLM-5.3-Flash"`

---

### Task 4: `Glm5Runner` (`TP=1`) — Forward Pass, CUDA-Graphed `M=1` Decode, Prefix Cache & PyTorch Parity

**Files:**
- Create: `crates/cuda/src/glm5_runner.rs`
- Modify: `crates/cuda/src/lib.rs`, `crates/cuda/tests/glm5_parity.rs`

**Interfaces:**
- Consumes: `Glm5Config`, `Glm5Weights`, `glm5_ops.cu` kernels, `QscLinear`, `CudaOpts`, `CudaSampleCfg`.
- Produces:
  - `pub struct Glm5Runner` with `open_rank(...)`, `reset()`, `prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>>`, `step_decode(&mut self, tok: u32) -> Result<u32>`, `eval_logits(&mut self, ids: &[u32]) -> Result<Vec<f32>>`, `prime_prefix(&mut self, prefix: &[u32]) -> Result<usize>`, `generate_stream(...) -> Result<...>`, `last_prefix_hit(&self) -> usize`, `cfg(&self) -> &Glm5Config`.

- [ ] **Step 1: Write failing miniature PyTorch parity test in `crates/cuda/tests/glm5_parity.rs`**
  Download (or generate via a small Python fixture script using `transformers` `Glm5NextTextModel` on `yujiepan/glm-5.3-flash-tiny-random`) golden prompt logits + 16 greedy decode tokens (including a prompt whose length crosses `index_kpool=4` boundaries and `index_topk` sparse selection). Assert `Glm5Runner` `TP=1` matches PyTorch logits (`max_abs < 5e-3`, `cos > 0.9999`) and `16/16` greedy tokens, and that CUDA-graphed `M=1` decode matches non-graphed decode bit-for-bit, and prefix-cache hit matches cold prefill.
- [ ] **Step 2: Run test to verify it fails**
  Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glm5_parity glm5_tp1_matches_pytorch -- --test-threads=1`
  Expected: FAIL.
- [ ] **Step 3: Implement `Glm5Runner` in `crates/cuda/src/glm5_runner.rs`**
  - Implement layer loop (`mHC attn -> KDA or NoPE MLA/DSA -> mHC combine -> mHC ffn -> Dense NVFP4 or 288-expert NVFP4 MoE + BF16 shared -> mHC combine`, final `HyperHead` mean + `RMSNorm` + `lm_head`).
  - Capture CUDA Graph for `M=1` decode (device-side `pos_ptr`, `GLM5_NO_GRAPH=1` opt-out).
  - Add single-entry GPU prefix cache (saves KDA states/conv tails + MLA `c_kv` length + `kpool_tail`).
- [ ] **Step 4: Run tests to verify pass**
  Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glm5_parity -- --test-threads=1`
  Expected: PASS.
- [ ] **Step 5: Commit**
  `git add crates/cuda/src/glm5_runner.rs crates/cuda/src/lib.rs crates/cuda/tests/glm5_parity.rs && git commit -m "feat(cuda): implement Glm5Runner TP=1 forward, CUDA-graphed decode, prefix cache, and PyTorch parity"`

---

### Task 5: `Glm5Engine` (`TP=2` Local & Dual-Rail RoCEv2 RDMA `--peer`) + Cluster Worker

**Files:**
- Modify: `crates/cuda/src/glm5_runner.rs`, `crates/cuda/src/cluster.rs`, `crates/cuda/src/engine.rs`, `crates/cuda/src/lib.rs`
- Test: `crates/cuda/tests/glm5_parity.rs`

**Interfaces:**
- Consumes: `Glm5Runner`, `TpRankEndpoints`, `RdmaMailbox`, `ClusterEngineKind`, `PeerSpec`.
- Produces:
  - `pub struct Glm5Engine` (`open(dir, ctx, chunk, opts, tp_size, devices)`, `open_cluster(dir, ctx, chunk, opts, peer)`, `shutdown_cluster()`, `reset()`, `eval_logits()`, `prime_prefix()`, `generate_stream()`, `backend_summary()`, `cfg()`)
  - `ClusterEngineKind::Glm5` + remote worker dispatch in `crates/cuda/src/engine.rs`.

- [ ] **Step 1: Write failing `TP=2` loopback RDMA parity test in `crates/cuda/tests/glm5_parity.rs`**
  Run `Glm5Engine` at `TP=1` vs loopback RDMA `TP=2` on the miniature checkpoint (`yujiepan/glm-5.3-flash-tiny-random` or synthetic NVFP4 checkpoint), asserting identical 16/16 greedy tokens, logits within `< 5e-3`, and clean `shutdown_cluster()`.
- [ ] **Step 2: Run test to verify it fails**
  Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glm5_parity glm5_tp2_rdma_matches_tp1 -- --test-threads=1`
  Expected: FAIL.
- [ ] **Step 3: Wire `TpRankEndpoints` AllReduce (90 ARs/token: 1 per KDA/MLA subblock + 1 fused routed+shared per FFN/MoE subblock) + vocab-parallel `lm_head` distributed argmax/sampling + `ClusterEngineKind::Glm5`**
  Follow `NemoChonkEngine`'s exact `open_cluster` + `ClusterCmd` worker loop in `crates/cuda/src/engine.rs`.
- [ ] **Step 4: Run test to verify pass**
  Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test glm5_parity -- --test-threads=1`
  Expected: PASS.
- [ ] **Step 5: Commit**
  `git add crates/cuda/src/glm5_runner.rs crates/cuda/src/cluster.rs crates/cuda/src/engine.rs crates/cuda/src/lib.rs crates/cuda/tests/glm5_parity.rs && git commit -m "feat(cuda): add Glm5Engine TP=2 and 2-Spark RoCEv2 RDMA --peer cluster support"`

---

### Task 6: GLM-5 Chat Template, Tool Calling, `serve`, `perf_glm5`, `info`, `catalog`/`probe` & `proxy`

**Files:**
- Create: `crates/serve/src/glm5_chat.rs`
- Modify: `crates/serve/src/lib.rs`, `crates/cli/src/main.rs`, `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, `crates/cli/src/proxy/` (config/inspector)
- Create: `crates/cli/src/bin/perf_glm5.rs`
- Modify: `crates/cli/Cargo.toml`
- Test: `crates/serve/src/glm5_chat.rs` (`#[cfg(test)]`), `crates/cli/src/probe.rs` (`#[cfg(test)]`)

**Interfaces:**
- Consumes: `cuda::Glm5Engine`, `model::glm5_config::Glm5Config`.
- Produces:
  - `glm5_chat::render_chat_prompt(...)` & `glm5_chat::parse_tool_calls(...)` (`[gMASK]<sop>`, `<|system|>`, `<|user|>`, `<|assistant|>`, `<|observation|>`, `Reasoning Effort: Low|High|Max`, `<think>...</think>`, `<tool_call>fn<arg_key>k</arg_key><arg_value>v</arg_value></tool_call>`).
  - `CudaGraph::Glm5(Box<cuda::Glm5Engine>)` in `crates/serve/src/lib.rs`.
  - `perf_glm5` binary (`--model`, `--peer`, `--tp`, `--ctx`, `--chunk`, `--pp`, `--n-gen`, `--niah`, `--prefix-test`).
  - `glm-5.3-flash` catalog entry (`arch: "glm5_next"`, `NVFP4`, `nvidia-dgx-spark` `TP=2`, `nvidia-blackwell` `TP=2|4`).

- [ ] **Step 1: Write failing unit tests for `glm5_chat` (multi-turn, reasoning effort, XML tool-call parsing & streaming) and `probe` (`2× DGX Spark` fits `glm-5.3-flash` NVFP4 at `TP=2`, `1× DGX Spark` does not)**
- [ ] **Step 2: Run tests to verify they fail**
  Run: `cargo test --locked -p serve glm5_chat && cargo test --locked -p cli glm5`
  Expected: FAIL.
- [ ] **Step 3: Implement `glm5_chat.rs`, wire `CudaGraph::Glm5` in `serve/src/lib.rs`, add `info`/`catalog`/`probe`/`proxy` detection, and add `perf_glm5.rs`**
- [ ] **Step 4: Run workspace check & tests**
  Run:
  `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`
  `cargo test --locked --no-default-features --features cuda -p serve glm5_chat`
  `cargo test --locked --no-default-features --features cuda -p cli glm5`
  Expected: PASS with 0 errors.
- [ ] **Step 5: Commit**
  `git add crates/serve/ crates/cli/ && git commit -m "feat(serve,cli): wire GLM-5.3-Flash chat/tools, serve, perf_glm5, info, probe/catalog, and proxy --peer"`

---

### Task 7: Download `nvidia/GLM-5.3-Flash-NVFP4` to Both Sparks & End-to-End 2× DGX Spark Validation

**Files:**
- Modify: `recipes/dgx-spark-cluster/README.md`, `AGENTS.md` (add measured 2× Spark numbers)

**Interfaces:**
- Consumes: `lunatic-local` and `perf_glm5` release binaries built for `sm_121a` and synced to `sparky2`.

- [ ] **Step 1: Download `nvidia/GLM-5.3-Flash-NVFP4` to `~/models/GLM-5.3-Flash-NVFP4` on `sparky1` and mirror to `sparky2` over the 200GbE link (`192.168.100.11`)**
- [ ] **Step 2: Build release binaries (`lunatic-local`, `perf_glm5`) with `--no-default-features --features cuda` and sync binary to `sparky2`**
  Verify `0` `ptxas` spills on `sm_121a`.
- [ ] **Step 3: Run `perf_glm5 --model ~/models/GLM-5.3-Flash-NVFP4 --peer sparky2 --ctx 32768 --pp 2048 --n-gen 128` + `--niah 32768` + `--prefix-test`**
  Record per-Spark UMA peak (`< 100 GiB`), `pp2048`/`pp4096` tok/s, `tg128` tok/s, warm prefix TTFT, and NIAH PASS.
- [ ] **Step 4: Run `lunatic-local serve ~/models/GLM-5.3-Flash-NVFP4 --peer sparky2 --ctx 32768 --port 8080` and verify `/v1/models`, `/v1/chat/completions` (thinking + non-thinking + tool call), `/v1/responses`, `/v1/messages`, and `/v1/systemone`**
- [ ] **Step 5: Document measured numbers in `recipes/dgx-spark-cluster/README.md` and `AGENTS.md` and commit**
  `git add recipes/dgx-spark-cluster/README.md AGENTS.md && git commit -m "docs(dgx-spark): add measured 2x Spark GLM-5.3-Flash NVFP4 TP=2 benchmarks"`
