# Inkling-2-Mini on Blackwell `sm_120a` (RTX 5090): Phases 5–9 Architecture & Benchmark Memorial

## Overview

This document memorializes the architecture, kernel design decisions, negative hardware findings, and verified RTX 5090 (`32 GB GDDR7`, `1,792 GB/s`, `sm_120a`, `575 W`) benchmarks from Phases 5–9 (`v0.3.0`) of `lunatic-local`'s native `cuBLAS`-free CUDA backend for Thinking Machines' `Inkling-2-Mini` (`26.1B` 8-visit looped MoE, L0–19 `NVFP4`, L20–23 `MXFP8`, `mtp.safetensors` DSpark drafter).

---

## 1. Key Architectural Breakthroughs (What Won on `sm_120a`)

### 1.1 Pure-Cubin Zero-`cuBLAS` Runtime (`dlopen("libcuda.so.1")`, `glibc <= 2.35`)
- Removed `libcublas` / `libcublasLt` completely (`crates/cuda/src/cublas.rs` deleted); all prefill, verify, MTP, and multi-slot GEMMs run on embedded `sm_120a` cubins (`ink2_fp8_tc_gemm_128x128`, `ink2_bf16_tc_gemm_64x64`, `ink2_rows_gemm_nt{1..4}`, `ink2_rows_gemm_nt128_{1..4}`, `ink2_mxfp8_gemv_m1`).
- Final Linux release binary links only `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, and `ld-linux-x86-64.so.2` (`CHECK_GLIBC_MAX=2.35`).

### 1.2 Cluster-Free Parallel-Token FP8 Loop Controllers + Post-MoE L2 Prefetch
- **Finding**: `cudaLaunchAttributeClusterDimension = 8` (`ink2_ctrl_cluster8_fp8`) forced the Blackwell GPC scheduler to wait for 8 co-resident CTAs on the same GPC after full-grid MoE waves, adding scheduler bubbles.
- **Solution**: Replaced cluster controllers with cluster-free parallel-token FP8 `ink2_ctrl_down_rows8_fp8` + `ink2_ctrl_up_rows8_fp8` (`8.9 us` total across 8 modules, `-30 MiB` VRAM by dropping BF16 controller weight copies) and overlapped post-MoE `ink2_l2_prefetch_paced` on a side stream inside the captured graph.

### 1.3 Dedicated 9-Warp (`288`-Thread) `DepthAttn` + Register-Fused `ShortConv`
- **Finding**: Merging the `1 x uint4` (`288 threads * 8 BF16 = 2,304` exact hidden dim) fast path inside the 256-thread generic `ink2_attn_res_dual` caused `nvcc` to take the union of register liveness (`157` registers -> `1 CTA/SM`).
- **Solution**: Split dedicated `__launch_bounds__(288, 2)` entrypoints `ink2_attn_res_rmsnorm_2304` (`REG:88, STACK:0`) and `ink2_attn_res_dual_2304` (`REG:96, STACK:0`) with inline `128`-bit `ink2_inline_sconv4_u4` post-attention `ShortConv`, saving **`-0.33 ms/round`** across all speculative widths.

### 1.4 Factored MTP Markov RNN + Fused `(Residual + RMSNorm)` + ASCII/Code `32K` Shortlist
- Factored `mtp.safetensors`'s `[768, 5120]` RNN step into `ink2_mtp_rnn_markov_step` (launched once at `k = 0`) + `ink2_mtp_rnn_token_step` (`0.40 ms` total 8-token draft) and fused all 6 MTP block `(residual + rmsnorm)` pairs into `ink2_res_rmsnorm_bf16`.
- **Tokenizer Shortlist Finding**: `Inkling-2-Mini/tokenizer.json` places CJK merges early (`id 500..20000`) and space-prefixed English BPE merges late (`id 150000+`), so raw BPE merge-rank shortlists dropped recall (`57.1%` vs `68.9%`). Scoring tokens by `||markov_w1[v]||_2 * (1.10 if is_ascii_code_bpe else 1.0)` lifted `tg128` acceptance to **`68.9–73.6%` (`5.29–5.52 tok/rnd`, `571.9–597.2 tok/s`)**.

### 1.5 Super-Wide `w <= 16` CUDA-Graphed Speculation + O(1) `SuffixHashTable` + `--spec-margin`
- Extended `SingleSlot`, `Scratch`, `MtpRunner`, `ink2_rows_gemm_nt*`, `ink2_gqa_verify_tc_splitk`, `ink2_moe_prep_fused`, and `ink2_ctrl_up_rows8_fp8` to pre-capture and time `w ∈ {1..8, 10, 12, 16}` CUDA Graphs.
- Measured RTX 5090 round latency curve:
  - `w = 1..8`: `[4.98, 5.79, 6.66, 7.12, 7.57, 7.86, 8.03, 8.29] ms`
  - `w = 10, 12, 16`: `[8.69, 9.57, 10.16] ms` (verifying `16` tokens costs only `+22.6%` more than `8` tokens while keeping Serve VRAM at **`19,380 MiB`**).
- Paired with a `64 KiB` 2-way associative O(1) 4-gram + 3-gram `SuffixHashTable` (`try_extend_w16`) and opt-in zero-VRAM `--spec-margin <F>` (`1`-row FP8 unembed dot check inside `ink2_vocab_argmax_stage2`, `~0.15 us`), reaching **`798.4 tok/s` lossless** (`890.6 tok/s` at `0.7`) on Code Refactoring and **`700.7 tok/s` (`1,001.2 tok/s` sustained across tokens `512..1024`)** on 1,024-token Rust LRU Cache + Unit Tests.

### 1.6 64-Slot Continuous Batching (`MultiSlotPool`) + On-GPU Nucleus Sampler (`ink2_sample_rows_f32`)
- Implemented `cache_mode = 3` (`FP8 E4M3` SWA ring KV cache, halving per-slot local KV memory from `146 MiB` to `73 MiB`) alongside FP8 global KV and per-slot `ShortConv` state, fitting `64` slots × `4,096` context (`262,144` total KV tokens) + MTP in **`28,670 MiB`** (`3.9 GiB` free headroom).
- Added `ink2_mslot_bind_step` (`REG:18, STACK:0`) for CUDA-graphed per-visit slot pointer binding (`buckets = [2, 4, 8, 16, 32, 64]`), 512-pair `ink2_moe_prep_fused` (`B <= 64`), ragged multi-prompt Tensor-Core prefill (`prefill_ragged_slots`), `DtoD` duplicate-prefix slot cloning (`clone_seq_slot`), and on-GPU 256-candidate bitonic nucleus sampling (`ink2_sample_rows_f32`, `REG:42, STACK:0`).
- Eliminated first-request head-of-line blocking in `crates/serve/src/lib.rs` by routing `temperature > 0` requests directly into continuous-batching slots on `--slots > 1` servers while preserving the `c = 1` greedy DSpark fast path (`470.8 tok/s`, `47 ms` TTFT).

---

## 2. Negative Experiments (Measured & Kept Opt-In / Reverted)

| Experiment | Measured Impact on RTX 5090 | Root Cause |
|---|---|---|
| `MAX_SPEC_WIDTH = 24..32` on `SingleSlot` | `+92–120 MiB` VRAM (`19,472–19,500 MiB`), `0%` faster than `w <= 16` | Exceeded `19,400 MiB` Siphon ceiling; suffix matches past 16 tokens had diminishing hit rate vs `+3.5 ms` verify cost |
| Inline last-CTA `quant_mid` (`INK_INLINE_QMID=1`) | `+0.34 ms/round` slower | Atomic CTA-completion drain + dynamic `mid` quantization lowered `w13` occupancy vs dedicated full-grid `quant_rows` |
| 170-reg weight-once controller (`INK_WEIGHT_ONCE_CTRL=1`) | `+0.50 ms/round` slower | `170` regs dropped occupancy to `1 CTA/SM` vs `8.9 us` split `down_rows8 + up_rows8` |
| `__ldg` on graph-recycled KV / scratch buffers | Stale non-coherent reads under PDL | Replaced `__ldg` on mutable KV/scratch pointers with coherent global loads (`26/26` tests + `compute-sanitizer --tool racecheck` `0` hazards) |

---

## 3. Verified RTX 5090 Benchmark Summary (`v0.3.0`)

### Single-Stream (`--ctx 32768`, `19,380 MiB` VRAM)
- `perf_inkling` `tg128`: **`571.9–597.2 tok/s`** (`68.9–73.6%` accept, `5.29–5.52 tok/rnd`, `0.40 ms` draft) | Plain `m = 1`: **`222.3–226.6 tok/s`**.
- `17.5K` Prefill: **`16,411 tok/s` cold** | **`92,868–220,034 tok/s` warm** (`PrefixCache`, `0` extra VRAM).
- `/v1/chat/completions` (`lossless` / `--spec-margin 0.7..0.8`):
  - Code Refactor (`768` tok): **`798.4`** / **`890.6 tok/s`**
  - Rust LRU Cache (`1,024` tok): **`568.5`** / **`700.7 tok/s`** (**`1,001.2 tok/s`** across tokens `512..1024`)
  - Python LRU Cache (`512` tok): **`498.9`** / **`557.5 tok/s`**
  - Fact List (`512` tok): **`301.3`** / **`735.1 tok/s`**
  - Technical Explainer (`512` tok): **`284.0`** / **`384.4 tok/s`**
  - Short Story (`512` tok): **`252.4`** / **`375.2 tok/s`**
  - Reasoning (`effort=high`, Code / Facts): **`379.7` / `285.9`** lossless | **`511.7` / `370.3 tok/s`** (`0.7`)

### 64-Concurrent Burst (`--slots 64 --ctx 4096`, `28,670 MiB` VRAM, `64 × 256 = 16,384` Tokens)
- **Code (`Python LRU cache + tests`)**: **`1,834.6 tok/s`** @ `temp=1.0, top_p=0.95` (`76 ms` TTFT p50, **+38.7%** vs Saylek `1,323 tok/s`) | **`2,490.1 tok/s`** @ `temp=0.0`.
- **JSON (`25 customer records`)**: **`1,692.1 tok/s`** @ `temp=1.0, top_p=0.95` (`135 ms` TTFT p50, **+35.3%** vs Saylek `1,251 tok/s`) | **`2,472.8 tok/s`** @ `temp=0.0`.
- **Prose (`400-word reflective essay`)**: **`1,808.0 tok/s`** @ `temp=1.0, top_p=0.95` (`92 ms` TTFT p50, **+53.1%** vs Saylek `1,181 tok/s`) | **`2,486.5 tok/s`** @ `temp=0.0`.
- **64 Distinct Coding Prompts (`temp=1.0, top_p=0.95`)**: **`1,592.2 tok/s`** (`180 ms` TTFT p50).
- **Single-User (`c = 1`, greedy) on the same `--slots 64` server**: **`470.8 tok/s`** (`47.3 ms` TTFT).

### Accuracy & Long-Context Gates
- `26/26` CUDA GPU integration tests + `compute-sanitizer --tool racecheck` (`0` hazards) + `STACK:0` across all hot `sm_120a` kernels.
- `perf_inkling --verify-parity`: **`5/5` bit-exact** greedy parity.
- `README.md` perplexity: **`3.5832`** post-1024.
- `128K` NIAH (`19.71 GiB`) & `512K` NIAH (`26.57 GiB`): **`PASS=true`**.
