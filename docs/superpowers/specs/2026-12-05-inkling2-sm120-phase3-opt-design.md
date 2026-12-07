# Inkling 2 Mini `sm_120a` Phase 3 Optimization Design (Closing the Siphon Gap)

## Goal

Close the `~1.8–2.1×` decode/prefill gap and `~3.9 GiB` VRAM gap observed against `siphon-engine` on RTX 5090 (`sm_120a`, `ctx = 32,768`, untouched `thinkingmachines/Inkling-2-Mini` + bundled `mtp.safetensors`) while preserving `lunatic-local`'s 3-second startup, single static binary (`libcuda.so.1` `dlopen`, zero `libcublas.so` dependency), and lossless greedy parity (`PPL <= 3.42`, `512K` NIAH `PASS=true`):

| Metric (RTX 5090 `sm_120a`, `ctx = 32K`) | `lunatic-local v0.2.0` | `siphon` (measured) | Phase 3 Target |
| --- | ---: | ---: | ---: |
| Decode — Code (`temp=0`, `tg128`) | `324.3 tok/s` | `596.6 tok/s` | **`600–750+ tok/s`** |
| Decode — Prose / Story (`effort=0`, `tg128`) | `127.1–227.4 tok/s` | `385.9–441.2 tok/s` *(at `effort=0.9`)* | **`300–420+ tok/s`** *(never below `m=1`)* |
| Plain Decode (`m=1`, `--no-draft`, `ctx=32K`) | `158.5 tok/s` | `~303–310 tok/s` | **`275–315+ tok/s`** |
| Medium Prefill (`~17.5K` prompt via `serve`) | `15,117 tok/s` | `31,670 tok/s` | **`29,000–34,000+ tok/s`** |
| VRAM @ `32K` ctx | `22.0 GiB` | `18.1 GiB` | **`18.0–18.6 GiB`** |

> **Benchmark comparability note (`reasoning_effort`):** When `reasoning_effort` is omitted on `/v1/chat/completions`, `siphon` defaults to `0.9` (`<|content_thinking|>`) whereas `lunatic-local` defaults to `"0"` (`<|content_text|>`). Formulaic thinking traces accept `~2×` more DSpark tokens/round than high-entropy creative fiction (`127 tok/s` vs `392 tok/s`). Keep `lunatic-local`'s `"0"` default (avoids empty `content` when `max_tokens` expires mid-reasoning), and add `--reasoning-effort <LEVEL>` CLI default override for apples-to-apples benchmarking.

---

## Architecture & Five Optimization Pillars

### 1. VRAM Diet & Pure-Cubin `cuBLAS` Removal (`-3.6 to -4.0 GiB` @ `32K`)

Eliminate the four sources of `v0.2.0`'s `3.9 GiB` VRAM overhead (`runtime.rs`, `weights.rs`, `runner.rs`, `mtp.rs`, `cublas.rs`):

1. **Device-Mapped Pinned Host Memory for `embed_w` (`-0.86 GiB` VRAM):**
   - Add `HostMappedBuffer` (`cuMemHostAlloc` with `CU_MEMHOSTALLOC_DEVICEMAP` + `cuMemHostGetDevicePointer_v2`) in `crates/cuda/src/runtime.rs`.
   - Store `model.llm.embed.weight` (`[200064, 2304]` BF16 = `921.9 MB`) in `HostMappedBuffer`. Decode, verify, draft, and prefill gather only `1..2048` rows via the stable mapped `CUdeviceptr` (CUDA-Graph-compatible, bit-identical, `~3–5 µs` over PCIe).
2. **Phase-Aliased `Scratch` Arena + Default `chunk = 2048` (`-1.20 GiB` VRAM):**
   - Lower default `serve` `chunk` from `4096` to `2048` (`--chunk 4096` remains available) and split `Scratch` into:
     - **Persistent cross-visit buffers** (`d_blocks[10]`, `d_prelude_blocks[4]`, `d_bank[4]`, `d_captured_taps[4]`, `d_partial`, `d_prelude_partial`, `_d_verify_conv_arena`: `~210 MiB` at `chunk = 2048`).
     - **Single aliased `TransientArena`** shared across three non-overlapping sublayer phases: (a) Loop-Controller (`d_ares_f32`, `d_loop_msgs_f32`, `d_ctrl_out_f32`, `d_ctrl_norm_cat`, `d_ctrl_lat`), (b) Attention (`d_q_src/k_src/v_src`, `d_qpack_tmp`, `d_k_raw/v_raw`, `d_gate_raw`, `d_q_clip/r_clip/gqa_out`, `d_attn_proj`), and (c) MoE (`d_mlp_normed`, `d_mbf`, `d_mq`, `d_part`, `d_xq`), cutting transient scratch from `~1.27 GiB` to **`~0.24 GiB`**.
3. **Pure-Cubin `BF16` Tensor-Core GEMM & Complete `cuBLAS` Removal (`-0.45 GiB` VRAM):**
   - Add `ink2_bf16_tc_gemm_128x128` (`BM = 128, BN = 128, BK = 64`, `256` threads, double-buffered `cp.async`, `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`, supporting both `BF16` and `F32` output modes) to replace all `14` remaining `blas.gemm_bf16_to_{bf16,f32}` calls.
   - Delete `Blas` (`cublasCreate_v2` + `32 MiB` workspace + `libcublasLt` fatbin mappings), freeing `~450 MiB` VRAM and making `lunatic-local` depend strictly on `libcuda.so.1`.
4. **FP8 MTP Global KV Cache + Shortlist MTP Head (`-0.55 GiB` VRAM):**
   - Store MTP global KV (`layer 1`) in `FP8 E4M3` (`2 KiB/tok` instead of `4 KiB/tok`; values post-RMSNorm stay well inside `±448`) when `opts.kv_fp8` is active.
   - Free full-vocab `fold_weight` (`200064 × 256` = `51 MB` FP8) & `d_base_logits` (`7 × 200064 × 4` = `5.6 MB`) once the `48K` shortlist head (Pillar 3) is active.

### 2. `30K+ tok/s` Prefill Pipeline (`15.1K → 29K–34K+ tok/s` @ `17.5K`)

Fix the three prefill bottlenecks exposed on `17.5K`-token `serve` requests (`runner.rs`, `mtp.rs`, `weights.rs`):

1. **Lower `FP8_PREFILL_ATTN_KEY_THRESHOLD` (`16,384 → 2,048`):**
   - At `16,384`, chunks `0..16,384` of a `17.5K` prompt ran `254 TFLOP/s` BF16 `HMMA` FlashAttention instead of `1,015 TFLOP/s` `ink2_gqa_prefill_fp8_tc`. Lowering the threshold to `2,048` keeps short prompts (`<= 2,048` tokens) bit-identical on BF16 while accelerating `90%+` of `4K–32K` prefills by `~3–4×` on global attention.
2. **Pass `mxfp8_scratch` into `MtpCuda::commit_taps_device_body` (`mtp.rs:422`):**
   - `serve` runs `prefill(..., capture_taps = true)`, which called `layer.kv_proj_ctx.gemm_bf16(...)` without `mxfp8_scratch`, falling back to `ink2_w8a16_gemm_m64` instead of `ink2_fp8_tc_gemm_128x128`. Passing `(scratch.d_xq.ptr(), scratch.d_xs.ptr())` moves all `3 × keep` MTP context projections onto `1,015 TFLOP/s` `QMMA.SF.16832`.
3. **MXFP8 `W_o` & FP8 Controller Projections in Prefill (`runner.rs`, `weights.rs`):**
   - Store `lw.wo` (`[2304, 3072]`) with exact `MXFP8` (`E4M3` + `UE8M0` scale per 32 cols, `0` extra VRAM vs BF16 — **saves `0.33 GiB` VRAM** across 24 layers while preserving post-SWA log-prob fidelity within `< 0.002` of BF16) or quantize `ctrl.down` (`[64, 4608]`) to row-wise `FP8`, running all `48` `W_o` prefill GEMMs (`m >= 64`) on `QMMA.SF.16832` (`1,015 TFLOP/s`) instead of `254 TFLOP/s` BF16.

### 3. Adaptive Verify Width (`w = 1..8`), Plain `m = 1` Fallback & `48K` MTP Shortlist

Eliminate the `127 tok/s` low-acceptance prose cliff and cut MTP draft cost by `~2.5×` (`mtp.rs`, `runner.rs`, `inkling2_mtp.cu`):

1. **Confidence Output & Cost-Model `WidthPolicy` (`w ∈ {1, 2, 4, 8}` or `1..=8`) + Plain `m = 1` Fallback:**
   - Emit per-step top-1 softmax probability `conf[0..7]` (`exp(best_logit - 30) / sum_c exp(logit_c - 30)`, utilizing the `30.0` softcap upper bound in `ink2_mtp_fold_stage1/2` at zero extra pass cost) alongside `draft_toks[1..8]` in `d_round_io`.
   - Compute cumulative survival `s_j = prod_{i<=j} conf[i]` on host after readback and pick next round's verify width `w* = argmax_{w} (1 + sum_{j < w-1} s_j) / cost_ms[w]`, using lazily captured `graph_verify[w]` (`w ∈ {2, 4, 8}`, avoiding 8 separate graph captures while capturing 98.5% of full `1..8` gain).
   - When `s_0` falls below the break-even threshold where plain `m = 1` (`step_m1_with_taps`, graphed) beats `w = 2` verify + draft, run `K = 4` graphed `m = 1` steps (recording taps), batch-commit the 4 taps, and re-probe the drafter — guaranteeing decode **never** drops below plain `m = 1` speed on creative prose.
2. **Frequency-Ranked `32K` Static + `16K` Dynamic Context Shortlist (`~1.3 ms → ~0.48 ms` draft/round):**
   - Embed a compact frequency-ranked token table (`32,768` top tokens + special tokens) plus a `16,384`-token ring of prompt/emitted tokens (`49,152` active rows vs `200,064` full vocab = **`4.07×` less HBM traffic** in both `unembed_w` `gamma = 7` base logits and all `7` Markov `fold` steps).
   - Gate behind `opts.mtp_shortlist` (default `true` in `CudaOpts::fast`, disabled under `--bf16` or `INK_FULL_MTP=1`).

### 4. Warp-Specialized `sm_120a` Decode/Verify Kernels (`158 → 280–315 tok/s` plain `m = 1`)

Raise target `m = 1..8` bandwidth utilization from `~48%` to `80%+` of RTX 5090's `1,792 GB/s`:

1. **Per-Warp 4-Stage `cp.async` Ring for `W8A16` / `MXFP8` Small-`M` (`M = 1..8`):**
   - Replace `ink2_w8a16_gemm_m16`'s `16`-row CTA (`grid = 66` on `kv_pack_rows = 1056`, leaving 104 of 170 SMs idle, with synchronous `__ldg` activation unpack and 2 CTA `__syncthreads()` per `K = 128` tile) with `ink2_w8a16_warp_ring_m8`:
     - `1` warp = `16` output rows (`4` warps/CTA = `64` rows, or `2` warps/CTA = `32` rows when `N <= 2304` so `grid >= 72..192` fills SMs; split-`K = 2` when `N <= 1056` so `grid >= 132`).
     - Stage `x_bf16 [M, K]` in shared memory once (or per `K = 512` super-tile), run a per-warp 4-stage `cp.async.cg` weight ring with **zero CTA `__syncthreads()` inside the K loop** and **zero cross-warp `s_acc` reduction**.
   - Use the same warp-ring kernel for `MXFP8` `W_o` (`[2304, 3072]`), cutting `48 × W_o` per round from `0.88 ms` (`cuBLAS`) to `~0.24 ms`.
2. **Cluster-Fused Loop Message Gates & Batched Cross-Pass Depth Attention (`inkling2_norm_res.cu`):**
   - Batch the cross-pass message bank depth attentions across a pass (`1` launch instead of `18`), and fuse `ctrl_down + ctrl_up + rmsnorm` (`[2304, 64]` rank-64 bottleneck) using `sm_120a` thread-block clusters (with clean global-barrier fallback on `sm_75`), cutting `144` small launches/round to `36`.
3. **In-Kernel Split-K Attention Combine & Expert Pair Deduplication:**
   - Fold `ink2_gqa_splitk_reduce` (`48` launches/round) into the last finishing split CTA of `ink2_gqa_verify_tc_splitk` via atomic arrival counter.
   - For `M = 2..8` verify MoE, stream each distinct routed expert's weights once across all `(row, slot)` pairs assigned to that expert instead of re-reading per pair when `total_pairs <= 64`.

### 5. Operational Polish (`cli`, `serve`)

- **`--host <IP>` CLI Flag (`default = 127.0.0.1`):** Allow `--host 0.0.0.0` (or custom bind IP) in `lunatic-local serve`.
- **`--reasoning-effort <LEVEL>` Default Flag on `serve`:** Optional server-wide default when requests omit `reasoning_effort` (keeps `"0"` when unset).

---

## Validation Gates

1. **Unit & Kernel Parity (`CUDA_SM=sm_120a CUDA_EXTRA_ARCH=sm_75` + `compute-sanitizer --tool racecheck`):**
   - `HostMappedBuffer` round-trip & `ink2_embed_lookup` graph-capture parity.
   - `TransientArena` non-overlap assertions + bit-exact toy checkpoint runner parity vs unaliased scratch.
   - `ink2_bf16_tc_gemm_128x128` (`BF16` & `F32` modes), `MXFP8 W_o`, and `ink2_w8a16_warp_ring_m8` vs F64 CPU reference (`cos > 0.9995`, `0` `racecheck` hazards).
   - Adaptive verify (`w ∈ {2, 4, 8}` + `m = 1` fallback) bit-exact greedy parity (`spec == verify_w1`) across high- and low-confidence scripted drafters.
2. **RTX 5090 (`sm_120a`) End-to-End Gates:**
   - Zero `libcublas.so` in `readelf -d target/release/lunatic-local`.
   - `VRAM @ ctx=32768 <= 18.6 GiB`.
   - `perf_inkling --verify-parity` (`5/5` exact), `--ppl README.md` (`PPL <= 3.42`), `512K` NIAH (`739184` `PASS=true`).
   - HTTP 4-prompt panel (`Code`, `Fact list`, `Short story`, `Sky explainer` at both `effort=0` and `effort=0.9`) + `17.5K` HTTP prefill benchmark.
