# Meta Muse Glimmer 1.5 30B (`muse-glimmer`) Native `RTX PRO 6000` (`sm_120a`) CUDA Engine Design

**Date:** 2026-12-19  
**Status:** Implemented & Verified on `RTX PRO 6000` (`600 W` Server Edition & `450 W` Workstation Edition) — see [`2026-12-19-glimmer-rtxpro6000-benchmarks.md`](./2026-12-19-glimmer-rtxpro6000-benchmarks.md) and [`muse-glimmer-1.5-rtxpro6000-2026-12-19.json`](../../../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000-2026-12-19.json)  
**Target Hardware:** `1× NVIDIA RTX PRO 6000 Blackwell` (`sm_120a`, 96 GB GDDR7 @ `1,792 GB/s`, 188 SMs, 96–128 MiB L2)  
**Target Checkpoints:**
- Primary (Blackwell QAT `NVFP4`): `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-NVFP4.gguf`, `16.36 GB` + `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`, `1.88 GB` — lossless GGUF packaging of Meta's ModelOpt QAT `Muse-Glimmer-1.5-30B-NVFP4` + `-NVFP4-assistant` with exact per-tensor F32 `.scale` = `weight_scale_2`)
- Full `.qsc` Compatibility: All 23 canonical `.qsc` formats, including Meta's official INT4 QAD `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) and AtomicChat's `IQ2_XS..Q8_0` GGUFs across `sm_120a`, `sm_121a`, and `sm_86`.  
**Competitor Baseline to Beat:** Meta's [`muse-inference`](https://github.com/meta-models/muse-inference) serving `meta-models/Muse-Glimmer-1.5-30B-ExecuTorch` (`cuda-nvfp4-text`, ExecuTorch AOTI + Helion `sm_120` kernels + DFlash-2 `n_draft = 15`) on the **exact same rented `RTX PRO 6000`**.

---

## 1. Intent & Why

Meta's **Muse Glimmer 1.5 30B** (`muse-glimmer`, 52 dense layers, `H = 6656`, `FFN = 19968`, GQA-16 `32Q / 2KV × hd 128`, gated attention, 39 `SWA-2048` RoPE layers + 13 Global `NoPE` layers, `1M` context, paired with a 5-layer `2.8B` non-causal block-16 `DFlash-2` drafter) is currently supported in `lunatic-local` only on Apple Silicon Metal (`crates/model/src/glimmer.rs`) and Linux Vulkan RDNA 3.5 / XMX (`crates/model/src/glimmer_gpu.rs`). On NVIDIA GPUs, `lunatic-local` has no native CUDA Glimmer backend.

Meanwhile, Meta shipped `muse-inference` with pre-compiled ExecuTorch + Helion `SM120` `cuda-nvfp4-text` delegates and block-16 `DFlash-2`, reporting `258.6 tok/s` decode (`128` ctx) / `226.7 tok/s` (`32K` ctx) / `162.1 tok/s` (`128K` ctx) and `12,900 tok/s` (`2K`) / `6,800 tok/s` (`128K`) prefill on RTX 5090.

Building a native zero-`cuBLAS` `GlimmerCuda` + `GlimmerDFlash2Cuda` engine in `crates/cuda` lets `lunatic-local` load the `16.36 GB` `NVFP4` GGUF + `1.88 GB` `NVFP4` DFlash-2 GGUF through `.qsc` and beat `muse-inference` head-to-head on `RTX PRO 6000` across cold prefill (`512`–`128K`), warm multi-turn prefix-cache TTFT, plain & speculative decode (`128`–`128K`+ up to `1M` context), and end-to-end `/v1/chat/completions` latency.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Beat `muse-inference` (`cuda-nvfp4-text` + Helion + DFlash-2) head-to-head on the same `RTX PRO 6000`** (5 warmed trials per point, summarized by **median** across `AB`/`BA` server order at `concurrency = 1`, `temperature = 0`; pass requires **both** higher median throughput `cand_tok_s > ref_tok_s` on every `tok/s` metric **and** lower median latency `cand_ms < ref_ms` on every TTFT / end-to-end wall-time metric below, not a cherry-picked subset):
   - End-to-end HTTP `/v1/chat/completions`: faster median wall-clock `seconds` and higher median `end_to_end_tok_s` on all three `scripts/compare_glimmer.py` tasks (`code`, `prose`, `copy`), plus lower median streaming TTFT (`ms`) and higher internal prefill/decode `tok/s` vs `X-Muse-Inference-Timings: 1`.
   - Cold prefill throughput (`tok/s`, higher) and cold TTFT (`ms`, lower) at every context point: `512`, `2K`, `8K`, `32K`, and `128K`.
   - Single-stream decode throughput (`tok/s`, higher) at every context point: `128`, `2K`, `8K`, `32K`, and `128K` (plus `1M` active-context fit & decode verification on `96 GB` VRAM).
   - Warm multi-turn agentic prefix-cache hit TTFT (`ms`, lower than `muse-inference` with its default `prefix_cache_entries = 8` enabled).
2. **Exploit Meta's exact QAT `NVFP4` training recipe (`qat_quantization_spec.json`) on `sm_120a`:**
   - **FFN (`ffn_gate`, `ffn_up`, `ffn_down` — 73% of model FLOPs):** QAT-trained for **W4A4 NVFP4**; run native Blackwell `OMMA.SF.16864` (`mxf4nvf4.block_scale`) W4A4 Tensor Cores during prefill (`M > 16`).
   - **Attention (`q, k, v, gate, o`) & `lm_head` (27% of model FLOPs):** QAT-trained for **W4A16 NVFP4** (BF16 activations); run lossless `IMMA.16832` (`W4A8` sub-16 exact) / `HMMA.16816.F32.BF16` (`W4A16`) so attention and logits suffer zero W4A4 activation quantization loss.
   - **Fused sibling projections:** Because Meta's ModelOpt export shares identical `weight_scale_2` (`.scale`) across `[attn_q ; attn_k ; attn_v ; attn_gate]` (`[8704, 6656]`) and `[ffn_gate ; ffn_up]` (`[39936, 6656]`) in the target model — and across `[attn_q ; attn_k ; attn_v]` (`[6144, 6656]`), `[attn_k ; attn_v]` (`[2048, 6656]`), and `[ffn_gate ; ffn_up]` (`[39936, 6656]`) in `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` — merge them at load time via `QscLinear::upload_merged_rows` (with automatic `Split` fallback for mixed-quant GGUFs), cutting linear kernel launches per layer from `8 → 4`.
3. **Eliminate the `M = 9..16` DFlash-2 verify & drafter tile cliff in `QscLinear`:**
   - Add a dedicated Swap-AB `BM = 16, BN = 64` Tensor-Core kernel (`qsc_gemm_imma32_{nvfp4,q4k,q8,iq4xs}_m16`) for `5 <= M <= 16` (complementing `m8`), plus a `4`-row/warp + `L2::evict_first` `qsc_gemv_nvfp4_m1_4row` for `M = 1`. At `M = 16`, every NVFP4 weight byte (`14.91 GB` target, `1.65 GB` drafter) is streamed from GDDR7 **once** across all 16 tokens with 100% M-tile utilization (`16/16` vs `16/128` = `12.5%` previously).
4. **Native CUDA Block-16 `GlimmerDFlash2Cuda` + `SuffixHashTable` / `BurstEdit` + CUDA Graphs:**
   - Auto-discover sibling or `dflash/`/`MTP/` `*dflash*.gguf` (`NVFP4`, `Q4_K`, `Q8_0`, `BF16`, etc.), run non-causal (`dflash.attention.causal = false`) block-16 (`1` anchor + up to `15` proposals) SWA-2048 drafting with 2-tap grouped dynamic convolutions, `49,152`-row GPU shortlist (`45,056` static + `4,096` dynamic context ring) sharing target `output.weight` + `logit_scale` + `softcap = 20.0`, and GPU top-16 + rank-256 bilinear Markov path walk.
   - Pre-capture CUDA Graphs for `M = 1` decode, `M = 8` / `M = 16` target verification, DFlash-2 `commit_ctx(1..=16)`, and DFlash-2 `propose_block(8|16)`.
   - Pair neural DFlash-2 with zero-overhead `SuffixHashTable` / OpenAI `"prediction"` `BurstEdit` (bypassing the drafter when prompt/history/prediction n-grams hit) and exact `T >= 0` speculative rejection sampling.
5. **Full CLI, HTTP, Decision, Catalog & Probe Parity:**
   - Wire `muse-glimmer` into `Backend::Cuda` (`CudaGraph::Glimmer`), `lunatic-local info` (`crates/cli/src/budget.rs`), `lunatic-local serve`, `perf_glimmer` (supporting `--features cuda` on Linux in addition to `--features vulkan`), `crates/cli/src/catalog.rs`, and `crates/cli/src/probe.rs`.
   - Support Glimmer 1.5's `reasoning_effort` (`"none"` fast direct `to=user` mode + `"low" | "medium" | "high" | "xhigh"` native `Reasoning strength: 8|32|256|512` with `to=self` → `reasoning_content` and `to=user` → `content` separation) so both direct-answer agents and paired `compare_glimmer.py` runs against `muse-inference` work seamlessly.

### Non-Goals
- Multimodal vision/video (`mmproj` ViT-G/14 perception encoder) on Glimmer — Phase 1 matches Metal/Vulkan Glimmer as text-only (`vision: false`), rejecting image requests cleanly.
- Multi-GPU tensor parallelism (`--tp > 1`) or multi-slot continuous batching (`--slots > 1`) for Glimmer — a single 96 GB `RTX PRO 6000` fits `NVFP4` Glimmer 30B + DFlash-2 + **full `1,048,576`-token KV cache in `~28.5 GiB` VRAM** (`< 30%` of one GPU).
- Native `.pte` / HF safetensors loader for Glimmer — `.qsc` over `Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` already preserves Meta's exact ModelOpt `NVFP4` codes + `weight_scale_2` `.scale` scalars while supporting all 23 GGUF quantizations through one engine.

### Anti-Goals
- Touching, stopping, or modifying **any** of the 30 pre-existing Vast.ai instances on the account. We will snapshot existing contract IDs before renting **one** dedicated `RTX PRO 6000` (`--label lunatic-glimmer-rtxpro6000-bench`) and destroy **only** that exact contract ID immediately after pulling benchmark logs.
- Any `cuBLAS`, `NCCL`, or `libcudart` runtime dependency, any `ptxas` register spills (`STACK:0, LOCAL:0` required on `sm_120a` and `sm_86`), or any `compute-sanitizer` `memcheck`/`racecheck` hazards.
- Lossy shortcuts that break greedy/sampling equivalence (`verify_16` vs sequential `M = 1` must match, and DFlash-2 speculative output at `temperature = 0` must match plain `M = 1` decode).

---

## 3. Constraints

1. **Zero external CUDA libraries:** Pure embedded cubins compiled by `crates/cuda/build.rs` for `sm_120a` + `sm_86` (and `sm_121a` on ARM64), `dlopen("libcuda.so.1")` only, compatible with Linux runtime hosts running `glibc >= 2.35` (requiring no symbol newer than `GLIBC_2.35`, matching `AGENTS.md`).
2. **Spill-free kernels:** Every kernel in `glimmer_ops.cu` and new `qsc_gemm_imma.cu` / `qsc_gemv.cu` kernels must compile with `0 bytes stack frame, 0 spill stores, 0 spill loads` under `ptxas -v` on both `sm_120a` and `sm_86`.
3. **Deterministic `temperature = 0` execution:** No non-deterministic `atomicAdd` reductions on prefill or Split-K paths (use deterministic Split-K workspace planes + `qsc_splitk_reduce_f32` and deterministic lowest-ID tie-breaking on softcapped argmax).
4. **Unified VRAM placement across GPU tiers:** Reuse `MemBuffer::upload_host_mapped_or_device` (`should_prefer_device_embed` in `crates/cuda/src/runtime.rs`: places BF16 `token_embd` `2.69 GiB` in GPU VRAM when `total_vram >= 40 GiB && free_vram >= embed_bytes + 24 GiB`, honoring existing engine-wide `INK_DEVICE_EMBED`/`INK_HOST_EMBED` overrides shared with `FlintCuda`/`Qwen35Cuda`, and otherwise uses `HostMapped` pinned RAM). After trunk, KV, and optional DFlash-2 allocation, allocate `4` SWA `PrefixSlot`s (`~203.5 MiB` each: `163.5 MiB` target SWA + `40.0 MiB` DFlash-2 K+V rings, derived from runtime dimensions) when `total_vram >= 40 GiB && free_vram >= 4 GiB`, else `2` slots (`0` slots if `free_vram < 1 GiB`).

---

## 4. Approaches Considered

1. **Approach 1 — Native Zero-`cuBLAS` `GlimmerCuda` + `GlimmerDFlash2Cuda` over `.qsc` NVFP4 *(Selected)***  
   Dedicated `crates/cuda/src/glimmer.rs` + `crates/cuda/cu/glimmer_ops.cu` paired with `BM = 16` Swap-AB NVFP4 Tensor-Core verify/draft kernels, `sm_120a` W4A4 FFN + W4A16 Attention prefill, Tensor-Core GQA-16 (`16 Q : 1 KV`) Split-K decode/verify & FA2 prefill, fused 4-in-1 post/pre RMSNorm + DFlash-2 tap extraction, CUDA-graphed block-16 `GlimmerDFlash2Cuda`, and `SuffixHashTable` / `BurstEdit`.
   - *Pros:* Full control over every launch, register, L2 cache hint, and CUDA Graph boundary; works on NVFP4 GGUF and all 22 other `.qsc` quantizations; zero Python/PyTorch/ExecuTorch overhead.
   - *Trade-off:* ~2,200 lines of new Rust + CUDA C++, justified by architecture-specific GQA-16 gated attention, pre+post dual norms, and non-causal block-16 DFlash-2.
2. **Approach 2 — Optimize the Linux Vulkan (`GlimmerGpu`) Engine on NVIDIA**  
   - *Rejected:* Vulkan `KHR_cooperative_matrix` on NVIDIA does not expose Blackwell `sm_120a` block-scaled `mxf4nvf4` (`OMMA.SF.16864`) NVFP4 Tensor Cores, PDL, `L2::evict_first`, or 1-sync multi-kernel CUDA Graphs, leaving >2× prefill and >1.5× speculative decode performance on the table vs `muse-inference`.
3. **Approach 3 — Separate HF ModelOpt Safetensors Loader Only**  
   - *Rejected:* `Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` already store the exact ModelOpt `NVFP4` (`E2M1` + `UE4M3`) blocks and F32 `weight_scale_2` (`.scale`) tensors, so building on `.qsc` gives identical Blackwell `NVFP4` Tensor-Core execution **plus** universal support for `Q4_K`, `IQ4_XS`, `Q8_0`, and `BF16` GGUFs in a single codepath.

---

## 5. Detailed Architecture & Kernel Design

### 5.1 Weight Layout, `.scale` Folding & Merged Projections (`crates/cuda/src/glimmer.rs`)
- **Config (`GlimmerConfig::from_gguf`):** Shared from `model::glimmer_vk::GlimmerConfig` (`52` layers, `H = 6656`, `FFN = 19968`, `nh = 32`, `nkv = 2`, `hd = 128`, `rms_eps = 1e-5`, `post_norm_eps = 1e-8`, `rope_base = 500_000.0`, `n_swa = 2048`, `is_swa` `[T, T, T, F] × 13`, `logit_scale = 0.19611613`, `final_logit_softcapping = 20.0`, `vocab_size = 202048`).
- **Embedding (`token_embd.weight`):** Dequantized in parallel (`std::thread::scope`) at load time into BF16 `[202048, 6656]` (`2.69 GiB`), multiplied by optional `token_embd.scale`, and uploaded via `MemBuffer::upload_host_mapped_or_device` (`DeviceBuffer` when `total_vram >= 40 GiB && free_vram >= embed_bytes + 24 GiB`, else `HostMapped`).
- **Per-layer projections (`QscLinear` with F32 `.scale`):**
  - Read `blk.{l}.{attn_q,attn_k,attn_v,attn_gate,attn_output,ffn_gate,ffn_up,ffn_down}.scale` via `read_weight_scale_scalar`.
  - **`DevGlimmerQkvg`:** If `q, k, v, gate` share `(Canonical, scale)`, fuse via `QscLinear::upload_merged_rows` into one `[8704, 6656]` `QscLinear`; otherwise keep split `(w_q, w_k, w_v, w_gate)`.
  - **`DevGlimmerFfnGu`:** If `ffn_gate, ffn_up` share `(Canonical, scale)`, fuse via `QscLinear::upload_merged_rows` into one `[39936, 6656]` `QscLinear`; otherwise keep split `(w_gate, w_up)`.
  - **Per-projection W4A4 capability flag:** Set `allow_w4a4_sm120 = true` **only** on `ffn_gate`, `ffn_up` (`DevGlimmerFfnGu`), and `ffn_down` (matching Meta's QAT recipe), keeping `qkvg`, `attn_output`, and `output.weight` on lossless `W4A8` `IMMA.16832` / `W4A16` `HMMA.16816`. Static `blk.{l}.ffn_*.input_scale` tensors in GGUF (exported by ModelOpt for static TensorRT graphs) are intentionally skipped in favor of the exact QAT-trained dynamic per-row `amax / 2688.0` outer activation scale computed inside `qsc_gemm_nvfp4_sm120_128x128`.

### 5.2 Shared `QscLinear` Blackwell NVFP4 Upgrades (`crates/cuda/cu/{qsc_gemv.cu, qsc_gemm_imma.cu}`, `crates/cuda/src/qsc_cuda.rs`)
1. **`qsc_gemv_nvfp4_m1_4row` (`M = 1` plain decode):**
   - 4 output rows/warp (`16` rows/CTA, `128` threads), loading `x_q8` + `x_ds` once per 4 weight rows and streaming NVFP4 codes with `ld.global.nc.L1::no_allocate.L2::evict_first.v4.u32` on `sm_120a` so 14.9 GB of streaming weights never evict the KV cache or DFlash-2 rings from the 96–128 MiB L2 cache.
2. **Swap-AB `BM = 16, BN = 64` Verify & Drafter Kernel (`qsc_gemm_imma32_{nvfp4,q4k,q8,iq4xs}_m16`, plus `Canonical::Nvfp4` in `_m8`):**
   - Extends `qsc_gemm_imma32_m8_impl` (`5 <= M <= 8`) to `Canonical::Nvfp4`, and adds `qsc_gemm_imma32_m16_impl` (`9 <= M <= 16`, `BN = 64` weight rows, `BM = 16` tokens, `BK = 64`, `128` threads = 4 warps × 16 weight rows, `8` accumulator regs/thread, `< 9 KiB` SMEM → `5+ CTAs/SM`, `STACK:0`).
   - Decodes each NVFP4 / Q4_K / Q8 / IQ4_XS weight block **once** across all `16` tokens and runs two `IMMA.16832.S32.S8` (`m16n8k32`) instructions (`n = 0..7` and `n = 8..15`) per `K=32` half-step using the `0x4B400000` magic float seed (`0` `I2FP` instructions).
   - Used for **both** Glimmer 30B `M = 16` target verification (`624` CTAs on `ffn_gu`, `312` on `ffn_down`, `3,157` on `lm_head`) **and** DFlash-2 2.8B `M = 16` parallel block proposal!
3. **Caller-controlled W4A4 `sm_120a` Prefill (`launch_prequant_w4a4` on `QscLinear`):**
   - Allows `GlimmerCuda` to opt FFN projections (`M > 16`) into `qsc_gemm_nvfp4_sm120_128x128` (`OMMA.SF.16864` W4A4 with dynamic per-row `amax / 2688.0` outer scale + `UE4M3` block-16 scales) without forcing W4A4 onto attention or `lm_head` (and without needing a global env var).

### 5.3 Fused Glimmer CUDA Kernels (`crates/cuda/cu/glimmer_ops.cu`)
1. **`gl_embed_unweighted_rmsnorm_prenorm_q8` (`grid = [M, 1, 1], block = [512, 1, 1]`):**
   - Looks up `embed_w[tokens[m]]` (`H = 6656 = 13 * 512`), computes unweighted `RMSNorm(eps = 1e-5)` in registers, writes F32 residual `h[m, H]`, and immediately applies `blk.0.attn_norm` → `xn_bf16[m, H]` + `Q8_1_16 (xn_q8, xn_ds)`.
2. **`gl_postnorm_res_tap_prenorm_q8` (`grid = [M, 1, 1], block = [512, 1, 1]`):**
   - 4-in-1 single-pass register-cached kernel (`13` floats/thread):
     1. Computes `RMSNorm(sub_in, post_norm_w, post_norm_eps = 1e-8)`.
     2. Updates residual `h[m, i] += sub_norm[i]` in registers and writes `h[m, H]`.
     3. When `tap_slot >= 0` (after FFN of layers `1, 13, 25, 37, 49`, matching `dflash.target_layers = [2, 14, 26, 38, 50]`), writes BF16 `taps[m, tap_slot, H]` in the same pass (`0` extra memory reads).
     4. Computes `RMSNorm(h, next_pre_norm_w, rms_eps = 1e-5)` (`blk.l.ffn_norm`, `blk.{l+1}.attn_norm`, or `output_norm`) → `xn_bf16` + `Q8_1_16 (xn_q8, xn_ds)`.
3. **`gl_qk_norm_rope_kv` (`grid = [nh + nkv, M, 1] = [34, M, 1], block = [128, 1, 1]`):**
   - Supports both fused `qkvg [M, 8704]` (`q[4096] | k[256] | v[256] | gate[4096]`) and split `q, k, v` inputs.
   - Per-head `hd = 128` `RMSNorm(eps = 1e-5)` with `attn_q_norm` / `attn_k_norm`, optional **normal interleaved** RoPE (`(2*i, 2*i+1)`, `theta = 500_000.0`, reading dynamic `pos0 = frame[0]`) on the 39 SWA layers (`NoPE` on the 13 global layers).
   - Writes SWA KV ring `[39, swa_ring_len, 2, 2, 64 u32]` in **uncompressed FP16** (`163.5 MiB` total at `chunk = 2048` — matching Meta's uncompressed local window!) and Global NoPE KV cache `[13, ctx_cap, 2, 2, head_u32]` in **`Q8_0`** by default (`6.91 KiB/tok` = `0.88 GiB @ 128K`, `7.07 GiB @ 1M`; `--kv-bf16` selects `FP16` `13.0 GiB @ 1M`).
4. **Tensor-Core GQA-16 Decode & Verify Attention (`gl_attn_gqa16_tc_part` + `gl_attn_reduce_gate_q8`):**
   - Exploits Glimmer's `16:1` GQA ratio (`16` Q heads per KV head, `n_kv = 2`):
     - **At `M = 1`:** All `16` Q heads of one KV head form a natural `16 × 128` matrix `Q_kv[16, 128]` — the **exact** `HMMA.16816.F32.BF16` Tensor-Core M-dimension! `grid = [n_kv (2), split_k (up to 94), 1]` (`up to 188 CTAs`, 1 CTA per SM on RTX PRO 6000!) loads each KV cache row **once** for all 16 Q heads and computes `Q_kv[16, 128] @ K_tile[32, 128]^T` and `P[16, 32] @ V_tile[32, 128]` on Tensor Cores.
     - **At `M = 2..16` (DFlash-2 verify):** Tiles `(tok_blk, kv_head)` with causal + SWA-2048 masking (`pos0 + tok >= key_pos` and `!is_swa || pos0 + tok - key_pos < 2048`), sharing every global/local KV load across up to `16` verify tokens × `16` Q heads = **`256` queries per KV read**!
   - **`gl_attn_reduce_gate_q8` (`grid = [nh, M, 1], block = [128, 1, 1]`):** Combines `split_k` log-sum-exp partials, multiplies **inline by `sigmoid(gate[m, h, d])`** (reading directly from fused `qkvg` offset `4608` or `d_gate`), and writes `attn_bf16` + `Q8_1_16 (attn_q8, attn_ds)` (`0` separate `attn_gate` kernel!).
5. **Tensor-Core FlashAttention-2 Prefill with Fused Gate (`gl_attn_prefill_tc`):**
   - `HMMA.16816.F32.BF16` FlashAttention-2 (`grid = [ceil(M / 32), n_kv (2), 1]` or head-grouped GQA-16 tiles for high SM occupancy at `M = 128..2048`), handling causal + SWA-2048 windowing, reading FP16 SWA KV or `Q8_0`/FP16 Global KV, and fusing `out *= sigmoid(gate)` + `BF16` + `Q8_1_16` in the epilogue.
6. **`gl_swiglu_q8` & `gl_logit_softcap_argmax`:**
   - `gl_swiglu_q8`: reads fused `[gate | up]` (`[M, 39936]`) or split `gate, up`, writes `silu(gate) * up` to `ffn_bf16` (for W4A4 `sm_120a` `ffn_down` prefill) + `Q8_1_16` (for `M <= 16` decode/verify).
   - `gl_logit_softcap_argmax`: fuses `logit = softcap * tanhf((raw * logit_scale) / softcap)` (`logit_scale = 0.19611613`, `softcap = 20.0`) with deterministic 2-stage parallel argmax (lowest token ID wins ties) for greedy `M = 1` and `M = 16` verify, or writes scaled/softcapped F32 logits for `T > 0` GPU sampling / `eval_logits`.

### 5.4 Native CUDA Block-16 DFlash-2 Drafter (`crates/cuda/src/glimmer_dflash2.rs`, `crates/cuda/cu/glimmer_ops.cu`)
- **Direct `.qsc` GGUF Loader:** Opens `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` (or `Q4_K` / `Q8_0` / `BF16` DFlash-2 GGUF, auto-building `<dflash>.qsc` if needed). Auto-discovers from `--draft`, `./`, `./dflash/`, `./MTP/`, `../dflash/`, or `../MTP/`.
- **Exact Glimmer 1.5 DFlash-2 Architecture (`5` layers, `H = 6656`, `FFN = 19968`, `32Q / 8KV × hd 128`, `SWA-2048`, `block_size = 16`, `MASK = 201818`, `causal = false`):**
  1. **`commit_ctx(count = 1..=chunk)`:** Projects `[count, 5 * 6656]` BF16 target taps through `fc.weight` (`QscLinear`, NVFP4 + `fc.scale`) → `enc.output_norm` (`eps = 1e-5`) → per-layer fused `[attn_k ; attn_v]` (`[2048, 6656]` `QscLinear`) → `gl_df2_kv_commit` (`attn_k_norm` + normal interleaved RoPE `theta = 500_000.0` at `start_pos + t` → `FP16` `[5, 2048, 1024]` KV rings). Pre-captures CUDA Graphs for `count ∈ {1..=16}` (`~0.35 ms` commit!).
  2. **`propose_block16` (1 captured CUDA Graph, `M = 16` rows indexed `0..=15` = `1` anchor + up to `15` proposals, `~1.0–1.2 ms`):**
     - Zero-based 16-row layout (`block_size = 16`, `n_draft ∈ 1..=15`): row `0` = raw unnormalized `token_embd[anchor]` (matching `glimmer_gpu.rs` & `dflash.rs`), rows `1..=15` = `15` masked slots initialized to `token_embd[201818]` (`MASK`).
     - Across 5 layers (`M = 16` rows `0..=15` via `qsc_gemm_imma32_*_m16`):
       - `attn_norm` → `attn_conv_proj` (`[1664, 6656]` BF16) + 2-tap grouped (`group_size = 16`) dynamic causal conv (`attn_conv_base`) → fused `[attn_q ; attn_k ; attn_v]` (`[6144, 6656]` NVFP4) → `attn_q_norm`/`attn_k_norm` + normal RoPE at `pos + row` (`row ∈ 0..=15`) → **non-causal** noise attention (`gl_df2_attn_noncausal`: each of the `16` block rows `0..=15` attends to committed ring keys `[max(0, pos - 2048) .. pos)` **plus all `16` noise keys `0..=15`**) → `attn_output` + residual.
       - `ffn_norm` → `ffn_conv_proj` + 2-tap dynamic causal conv (`ffn_conv_base`) → fused `[ffn_gate ; ffn_up]` (`[39936, 6656]` NVFP4) → `SwiGLU` → `ffn_down` (`[6656, 19968]` NVFP4) + residual.
     - Final `output_norm` on proposal rows `1..=n_draft` (up to `15` proposal positions; row `0` is the already-known anchor and is not predicted by the drafter, while target verification evaluates the `M_verify = 1 + n_draft <= 16` token block `[anchor, prop_1, ..., prop_{n_draft}]` so target row `k` verifies `prop_{k+1}` for `k = 0..n_draft-1` and row `n_acc` supplies the bonus token):
       - Projects rows `1..=n_draft` through a **`49,152`-row GPU `.qsc` shortlist** (`45,056` static BPE/code/ASCII prior ranked by `||pred||^2 + ||succ||^2` + `4,096` dynamic prompt/output token ring updated via on-GPU `DtoD` row gathers from target `w_output.{codes, params}`, sharing target `output.scale`, with `LUNATIC_DFLASH2_VOCAB=0` fallback to full `202,048` `w_output`), applies target `logit_scale` (`0.19611613`) + `softcap` (`20.0`), extracts top-16 `(logit, vocab_id)` per proposal step `0..n_draft`, projects `selector_hidden.weight` (`[256, 6656]` BF16), and runs the 1-CTA 256-thread rank-256 bilinear Markov path walk (`selector_predecessor` + `selector_successor`, VRAM-resident `207 MiB` on `RTX PRO 6000`) starting from `anchor` to emit `n_draft` (`<= 15`) draft tokens!
- **Adaptive Width + `SuffixHashTable` / `BurstEdit` + `T >= 0` Verification:**
  - Supports `--n-draft 1..15`. Uses `n_draft = 15` (`M_verify = 16`, matching `muse-inference`) as the provisional M3/M4 default; during M5 live `RTX PRO 6000` tuning, compares fixed `15`, fixed `7` (`M_verify = 8`), and adaptive `7 ↔ 15`, shipping whichever yields the highest geometric-mean `end_to_end_tok_s` across `{code, prose, copy}` while keeping every individual task faster than `muse-inference` (explicit `--n-draft` always overrides).
  - When OpenAI `"prediction"` or prompt/history `SuffixHashTable` matches `>= 4` tokens, packs `1` anchor + up to `15` continuation tokens (`M_verify <= 16` rows `0..=15`) directly into `verify_batch`, skipping the drafter launch (`0 ms` draft overhead), and batch-commits the `1 + n_acc <= 16` accepted target taps into DFlash-2 so neural drafting stays warm immediately afterward.
  - Supports both lossless greedy (`temperature = 0`) and exact point-mass (`q(x) = 1[x == d_k]`) Leviathan/Chen rejection sampling (`temperature > 0`) for both DFlash-2 Markov-walk and `SuffixHashTable` proposals: after computing the filtered target distribution `p_target` (`temperature` → `top_k` → `top_p` → `min_p`), proposal `d_k` is accepted iff `u < p_target(d_k)`; on first rejection, the bonus token is sampled from the residual `p_target` with `p_target(d_k) = 0` renormalized over `x != d_k` (falling back to `d_k` if `p_target(d_k) == 1`), yielding exact `p_target(y)` marginal probabilities without needing drafter logits.

### 5.5 Multi-Turn Prefix Cache & Glimmer 1.5 Protocol (`crates/cuda/src/glimmer.rs`, `crates/serve/src/{lib.rs, http.rs}`)
- **Zero-Global-Copy SWA `PrefixSlot` Cache (with `gpu_kv_tokens` Global-KV Invariant):** Like `FlintCuda`, global NoPE KV `[0..pos)` stays in place alongside a host `gpu_kv_tokens: Vec<u32>` tracking the exact token sequence currently occupying global KV, while 4 VRAM `PrefixSlot`s snapshot the `163.5 MiB` target SWA-2048 FP16 ring (`+ DFlash-2`'s `40.0 MiB` K+V SWA-2048 FP16 rings = `203.5 MiB` total) at turn/checkpoint boundaries along that conversation (supporting multi-turn append, retry, and branch rewind). A `PrefixSlot` of length `l` is eligible for restore **only if** `l < prompt.len()`, `prompt[..l] == slot.tokens[..l]`, **and** `gpu_kv_tokens.len() >= l && gpu_kv_tokens[..l] == slot.tokens[..l]`; any divergent request that overwrites global KV past `pos0` truncates `gpu_kv_tokens` to `pos0`, automatically invalidating incompatible slots so stale global KV is never reused (verified by an interleaved `A → B → A` test in M2). Restoring a valid `32K` or `128K` prefix copies `203.5 MiB` `DtoD` (`~0.12 ms` on GDDR7).
- **Glimmer 1.5 Reasoning & Direct-Answer Modes:**
  - `"reasoning_effort": "none"` (or `"off"` / `"0"`): uses existing fast zero-thinking `Engine::render_chat_glimmer` (`to=user<|message|>`), preserving `glimmer_direct_chat_delimiters` and `scripts/glimmer_quality.py`.
  - `"reasoning_effort": "low" | "medium" | "high" | "xhigh"`: renders Glimmer 1.5's native recipient prompt (`Reasoning strength: 8 | 32 | 256 | 512.`, `# Valid recipients: "self", "commentary", "user".`, `<|start|>assistant`) and parses multi-message turns separated by `<|eom|>` until `<|eot|>` / `<|end_of_text|>`:
    - `to=self<|message|>...<|eom|>` routes to private reasoning (`reasoning_content` on `/v1/chat/completions`, `thinking` on `/v1/messages`, `reasoning` item on `/v1/responses`).
    - Both `to=commentary<|message|>...<|eom|>` (user-visible intermediate update before continuing the turn) and `to=user<|message|>...<|eot|>` (final user-visible answer) route to user-visible `content` (separated by `\n\n` if a turn emits `commentary` followed by `user`, matching Glimmer 1.5's `chat_template.jinja` definition). Unknown `to=<other>` headers in text-only no-tool mode also fall back to visible `content` rather than dropping tokens. This enables true apples-to-apples paired runs in `scripts/compare_glimmer.py` against `muse-inference`.

---

## 6. Dependency-Ordered Milestones, Live `RTX PRO 6000` Verification & Benchmark Plan

0. **Incremental Implementation Milestones (each gated by unit/parity tests before the next starts):**
   - **M1 — Shared `QscLinear` NVFP4 Upgrades:** `qsc_gemv_nvfp4_m1_4row`, `qsc_gemm_imma32_*_{m8,m16}`, and `launch_prequant_w4a4` passing `ptxas -v` (`STACK:0, LOCAL:0`), CPU-reference GEMV/GEMM parity tests across `M ∈ {1, 8, 16, 128}`, and existing `QscLinear` model consumer suites (`qsc_parity`, `all_models_23_quants`, `tp2_flint_parity`, `nemotron_cuda_parity`).
   - **M2 — `GlimmerCuda` Trunk + Hybrid KV + `PrefixSlot`s:** 52-layer synthetic NVFP4 & Q4_K GGUF fixture passing `M = 1` decode, `M = 16` verify (`16/16` argmax match vs sequential `M = 1`), `FA2` prefill vs `GlimmerCpu` F32 oracle, and `pos > 2048` SWA ring-wrap `PrefixSlot` restore parity.
   - **M3 — `GlimmerDFlash2Cuda` + `SuffixHashTable`/`BurstEdit`:** Non-causal block-16 `commit_ctx` + `propose_block16` + `.qsc` shortlist passing bit-exact greedy (`T = 0`) speculative-vs-`M = 1` token equivalence and `T > 0` rejection-sampling invariants.
   - **M4 — `serve` / CLI / `perf_glimmer` / `catalog` / `probe` Integration:** `Backend::Cuda` (`CudaGraph::Glimmer`), `lunatic-local info`/`serve`, `perf_glimmer` CUDA mode, `catalog`/`probe` tests, and Glimmer `to=self` / `to=commentary` / `to=user` streaming & buffered HTTP tests.
   - **M5 — Live `RTX PRO 6000` Sanitizer, Head-to-Head vs `muse-inference`, Tuning & Docs.**

1. **Local Host Verification (before renting any GPU):**
   - Compile dual-arch `CUDA_ARCHS=sm_120a,sm_86` (`lunatic-local`, `perf_glimmer`, and all CUDA test binaries).
   - Verify `ptxas -v` shows **`0` stack frame, `0` spill stores, `0` spill loads** across `glimmer_ops.cu`, `qsc_gemm_imma.cu`, and `qsc_gemv.cu` on both `sm_120a` and `sm_86`.
   - Synthetic reduced-width 52-layer NVFP4 + Q4_K GGUF unit & parity tests (`crates/cuda/tests/glimmer_cuda_parity.rs`):
     - `GlimmerCuda` `M = 1` decode, `M = 16` verify, and `M = 128` prefill vs `GlimmerCpu` F32 oracle (`max_abs` within NVFP4/Q8 tolerance, 100% argmax match).
     - `GlimmerDFlash2Cuda` `commit_ctx` + `propose_block16` + greedy `M = 16` speculative loop bit-exact token match vs plain `M = 1` decode, plus SWA `PrefixSlot` cache hit parity across `pos > 2048` ring wrap.
2. **Dedicated Vast.ai `1× RTX PRO 6000` (`96 GB`, `sm_120a`) Session:**
   - Snapshot all pre-existing Vast.ai instance IDs first (read-only safety list).
   - Rent **1** verified full-power `RTX PRO 6000` (`96 GB`, CUDA 13.2+ driver, `--disk 300 --ssh --direct --label lunatic-glimmer-rtxpro6000-bench`).
   - Run `cargo test` GPU parity suite + `compute-sanitizer --tool memcheck` & `racecheck` (`0` errors).
   - Download `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`), install `muse-inference` (`muse-inference pull glimmer_1_5` → `cuda-nvfp4-text`), and run one server at a time on the idle GPU:
     - `perf_glimmer` parity (`--parity`, `--gpu-parity`), cold/warm prefill & plain/DFlash-2 decode sweep across `128`, `512`, `2K`, `8K`, `32K`, `128K` (and `1M` active context test!).
     - `scripts/glimmer_quality.py` plain vs DFlash-2 24-prompt regression check (`24/24` identical greedy replies).
     - Head-to-head `AB`/`BA` benchmark vs `muse-inference` (`--concurrency 1`, matched context & sampling):
       1. `scripts/compare_glimmer.py` (`code`, `prose`, `copy`, 5 trials).
       2. Server timing sweep (`128`, `512`, `2K`, `8K`, `32K`, `128K` context prefill `tok/s`, TTFT `ms`, and decode `tok/s` using `X-Muse-Inference-Timings: 1` on `muse-inference` vs `lunatic-local` SSE/usage timings, both cold and warm prefix hit).
   - Profile kernel hotspots live on `RTX PRO 6000` and iterate on tile/split-K/draft-width tuning until `lunatic-local` beats `muse-inference` across prefill, decode, and end-to-end tasks.
   - Pull all raw JSON/log artifacts locally, immediately destroy **only** the rented contract ID (`yes | vastai destroy instance <ID>`), and verify the pre-existing instance list is untouched.
3. **Documentation & Recipe:**
   - Write `docs/superpowers/specs/2026-12-19-glimmer-rtxpro6000-benchmarks.md` and `recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtxpro6000.md`, and update `docs/BENCHMARKS.md`, `README.md`, `AGENTS.md`, `catalog.rs`, and `probe.rs` with verified measurements only.

---

## 7. Left to the Builder

- Exact Split-K heuristic schedule (`SK ∈ {1..94}`) for `gl_attn_gqa16_tc_part` as a function of active `seq_len` (`<= 2048` SWA vs `4K..1M` Global NoPE) and `M ∈ {1, 8, 16}`, tuned on live `RTX PRO 6000` timings.
- Final shipped default among `{15, 7, adaptive 7 ↔ 15}` selected in M5 using the geometric-mean rule defined in Section 5.4 (CLI `--n-draft` overrides in all cases).
- Internal struct decomposition between `crates/cuda/src/glimmer.rs` and `crates/cuda/src/glimmer_dflash2.rs` (kept modular so each file stays focused and readable).
