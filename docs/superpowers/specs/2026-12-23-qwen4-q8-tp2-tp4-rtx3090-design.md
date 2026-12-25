# Qwen4-35B-A3B `Q8_0` Multi-GPU CUDA (`TP=2` & Native `TP=4`) Optimization Design (`2×` & `4×` RTX 3090)

**Date:** 2026-12-23  
**Target Hardware:** `2×` and `4×` NVIDIA GeForce RTX 3090 (`sm_86`, 82 SMs, 6 MiB L2, 24 GB GDDR6X @ `936 GB/s` per GPU, PCIe Gen4 x16 `PHB`/`NODE` Root Complex, zero NVLink, zero `cuBLAS`, zero `NCCL`).  
**Target Checkpoint:** `unsloth/Qwen4-35B-A3B-GGUF` `Q8_0` (`Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf` [`35.61 GiB` trunk + `blk.40` MTP] + `Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf` [`20.27 GiB` `Q8_0` Engram PLE table, `56.4B` total parameters]) + optional block-8 `dflash-Qwen4-35B-A3B-Q8_0.gguf` (`0.41 GiB`).

---

## 1. Motivation & Physical Roofline

1. **Why native `TP=4` (`--tp 4`) in addition to `PP=2×TP=2`?**
   - Previously, `Qwen4Cuda` capped tensor parallelism at `TP ∈ {1, 2}`, forcing 4-GPU `Q8_0` deployments onto `PP=2×TP=2` (`--pp 2 --tp 2`).
   - During single-stream decode (`M=1..8`), pipeline stages execute sequentially (`pp_pull_f32` spent `30.9%` of GPU wall time waiting on the partner stage in CUPTI traces), so only **2 GPUs' memory buses (`2 × 936 GB/s = 1.87 TB/s`)** were active at any instant (`214.3 tok/s` plain, `355.0 tok/s` MTP).
   - Native **`TP=4` (`--tp 4`)** activates **all 4 GPUs' GDDR6X buses simultaneously (`4 × 936 GB/s = 3.74 TB/s`)**, reduces active `Q8_0` weight bytes per card per step from `~1.72 GB` (`TP=2`) to `~1.07 GB` (`TP=4`), and automatically unlocks **4-way `VramSharded` PLE** (`20.27 GiB / 4 = 5.07 GiB/card`, `~15.28 GiB/card` total @ 4K and `16.02 GiB/card` @ 128K with auto `Q8_0` KV), eliminating host PLE paging completely.
   - `PP × TP` (`--pp 2 --tp 2`, `--pp 4 --tp 1`) remains ideal for massive cold-prefill throughput (`11,192–17,644 tok/s` at `125K` tokens) where chunked pipeline stages overlap across all 4 GPUs.

2. **CUPTI / Nsight Systems Bottlenecks Identified on `TP=2` Baseline (`187.7–207.1 tok/s` plain, `284.0–297.3 tok/s` MTP):**
   - **Host PLE CPU gap (`~1.5 ms/step`):** `PlePreadTable` cached raw `Q8_0` rows and re-dequantized `Q8_0 -> F32 -> BF16` synchronously on CPU every step without overlapping `bonus`-token prefetch during `blk.40` MTP GPU execution.
   - **Full-vocab `Q8_0` LM head (`308.5 µs` at `M=1`, `[124160, 2048]`/rank at `TP=2`):** Unscreened `qsc_gemv_q8_m1` read `270 MB` of `output.weight` every step even though `Q8P` 4-bit `hi4` nibble upper-bound screening already existed for `M=1` single-GPU Hunyuan.
   - **Narrow-row / narrow-`K` `Q8_0` GEMVs (`13.34 µs` avg, `92.8 ms` cumulative):** Small matrices (`ssm_beta_alpha` `[32, 2048]`, `indexer.k_proj` `[128, 2048]`, shared expert `[256, 2048]`) launched only `8–64` CTAs on an 82-SM GPU (`10%–78%` SM occupancy), and `K=128` 1-row/warp GEMVs left 28 of 32 warp lanes idle.
   - **Replicated Hyper-Connection (`HC`) projections (`~1.02 ms/step`, 81 mixers/step):** `q4_hc_up_mix_q8_u4_m1..4` launched only `64` CTAs (`< 82` SMs, `~402 GB/s`) and `q4_hc_down_q8` used 1-row/256-thread CTAs (`~495 GB/s`), while `M=5..8` (`DFlash 2` block-8 verify) fell back to unspecialized generic `m8` kernels.
   - **MoE Router + `Q8_0` Expert Kernels (`inter = 256` @ `TP=2`, `inter = 128` @ `TP=4`):** `q4_router_top8_softmax` (`7.26 µs` × 40 = `290 µs/step`) ran a serial loop for `M=1` and single-thread prefix sums for `M>1`; `qsc_moe_w2_q8_m1_8l` launched too few CTAs or low per-CTA work at `inter = 128` (`TP=4`), and `w13` lacked `ld.global.cs.L2::256B` streaming hints to protect L2 activation reuse.

---

## 2. Key Architectural & Kernel Changes

### 2.1 Native Zero-NCCL `TP=4` (`crates/cuda/cu/tp_comm.cu`, `crates/cuda/src/{tp.rs,qwen4.rs,engine.rs}`)
- **4-Way Tensor Partitioning (`Qwen4CudaConfig::sharded(4)`):**
  - **GDN (30 layers):** `nk = 16 -> 4`/rank, `nv = 32 -> 8`/rank (`d_state = 128`), preserving exact `h % nk` head pairing. At `M=1` with `nv <= 8`, dispatches `[8, 16]` = `128` CTAs via `q4_gdn_state_step_256` + `q4_gdn_norm_gate_q8` instead of `8` CTAs (`q4_gdn_ fused_m1`), saturating all 82 SMs.
  - **Sparse QSA (10 trunk layers + `blk.40` MTP):** `head_count = 16 -> 4` Q heads/rank; `head_count_kv = 2` uses **2-way KV head replication (`kv_shard = tp_rank / 2`, `[0, 0, 1, 1]`, `local_nkv = 1`, `gqa = 4`)** while keeping the compact Lightning Indexer (`idx_n_head = 4, idx_head_dim = 128`) replicated so sparse top-`k` block selection is bit-identical across all 4 ranks without extra collectives.
  - **MoE & Shared Expert (40 trunk + `blk.40` MTP):** `n_ff_exp = 512 -> 128`/rank, `n_ff_shexp = 512 -> 128`/rank (`128 % 32 == 0` for `Q8_0` blocks).
  - **Vocab & PLE (`blk.2`):** `vocab_size = 248,320 -> 62,080`/rank; `ple_n_heads = 16 -> 4` heads/rank (`ple_emb_dim = 2048 -> 512`/rank), auto-selecting `VramSharded` via `should_auto_vram_ple_tp4`.
- **`Tp4Comm` Low-Latency Decode & 2-Stage Reduce-Scatter/All-Gather Prefill Collectives:**
  - **Decode (`tp4_push_sum_bf16_fast`):** 1-CTA (up to 512 threads for `hidden >= 4096`) write-combined pinned `HostMappedBuffer` posted-write AllReduce with 4-lane parallel `ld.acquire.sys` flag polling, concurrent 3-peer `ld.global.cv.v4` reads, canonical ascending-rank FP32 reduction (`r0 + r1 + r2 + r3`), and Programmatic Dependent Launch (`PDL`).
  - **Prefill (`tp4_dma_pack_fp8_q4` -> `tp4_dma_rs_sum_repack_fp8` -> `tp4_dma_ag_unpack_fp8`):** Replaces naive 1-to-3 full-buffer broadcast (`1.0×` TX + `3.0×` RX = `13.37 MB` `HtoD` per AllReduce at `m=2048`) with a **2-stage GPU Reduce-Scatter + All-Gather** over disjoint regions of the pinned slot buffer (`[0..4*q_stride)` for Stage 1 + `[4*q_stride..5*q_stride)` for Stage 2, synchronized via disjoint words `flag[0]` and `flag[1]` of the 128B flag cacheline). Total PCIe `HtoD` RX drops by **50%** (`3.0× -> 1.5×` = `6.68 MB`), lifting `TP=4` `pp2048` from `7,479` to **`8,535.0 tok/s` (`+14.1%`)** and `pp512` from `6,214` to **`6,764.7 tok/s` (`+8.9%`)** while keeping all 4 ranks bit-identical.
  - **4-Rank Vocab Collectives & Lockstep Speculative Coordination:** Added `tp4_vocab_argmax_f32`, `tp4_vocab_sample_f32`, `tp4_vocab_sample_verify_f32`, multi-peer `Tp2Qwen4::spawn_tp4` worker pool, burst-safe `TpSinkGate` early-stop barrier, and Rank-0 `DFlash 2` (`B=8`) lockstep broadcast across 4 ranks via `TpDraftSync`.

### 2.2 `Q8_0` Kernel & Host-PLE Optimizations (Benefiting Both `TP=2` and `TP=4`)
- **Multi-Token `Q8P` Screened Argmax (`M=1..4`) (`qsc_gemv.cu`, `qsc_cuda.rs`, `qwen4.rs`):**
  - Extended 4-bit `hi4` nibble upper-bound screening (`qsc_q8p_screen_m4`) to `M ∈ 1..=4` (covering both plain `M=1` and `blk.40` MTP `M <= 4` verification + `w_mtp_output`), added 1-warp cross-rank threshold synchronization (`tp2_q8p_sync_thr` / `tp4_q8p_sync_thr`) so ranks whose local maximum is below the global maximum skip exact row rescoring, and vectorized `qsc_q8p_warp_exact_dot` (`int4` codes + `uint16_t` scale).
- **512-Thread Hyper-Connection Projections (`M=1..8`) (`qwen4_ops.cu`, `qwen4.rs`):**
  - Added 4-row/CTA 512-thread zero-K-loop `q4_hc_down_q8_4r_m{1..4,8}` (`65` CTAs × `512` threads for `260×8192`) and 512-thread 4-stream-parallel `q4_hc_up_mix_q8_lr256_m{1..4,8}` (4-lane subwarps computing all 4 HC streams in parallel across `64` CTAs × `512` threads), cutting `DFlash 2` `M=8` verify latency on `TP=4` down to **`7.77 ms/round` (`781.7 tok/s` on JSON)**.
- **MoE, Router & Narrow-`K` `Q8_0` Kernels (`qsc_gemv.cu`, `qwen4_ops.cu`):**
  - Added 2-row fused `L2::256B` streaming loops (`ld.global.cs`) to `qsc_gemv_q8_m1_cs`, `qsc_moe_w13_m1_impl`, and `qsc_moe_w13_act_o1_16_impl`; added 64-row/CTA `qsc_moe_w2_q8_m1_64r` (`inter ∈ {128, 256}`) and `qsc_moe_w2_q8_o1_4l_lpt` (`TP=4` `inter=128`); added 4-lane/row (`32` rows/CTA) subwarp reduction for `K=128` `Q8_0` GEMVs; and added a 256-thread warp-bitonic-sort `M=1` top-8 router path + parallel 8-warp prefix-sum LPT compaction for `M>1`.
- **BF16-Cached `HostPread` PLE & MTP Prefetch Overlap (`qwen4.rs`):**
  - Changed `PlePreadTable` to store decoded `BF16` rows (`vals_bf16`) directly with direct `Q8_0 -> BF16` conversion, cross-rank slice memoization (`last_rows` / `last_bf16`), and `start_ple_prefetch(bonus, pos_next)` overlapped with `blk.40` MTP GPU execution, plus parallel per-rank weight loading via `std::thread::scope`.

---

## 3. Critical Invariants & Ablations Memorialized

1. **`read_local_logits()` MUST recompute exact logits when `head.w_output.is_q8p()` (`qwen4.rs:8153`):**
   - During greedy decode (`step_m1`), `Q8P` writes screening upper bounds (`c0 + m0`) into `d_logits` and only rescores surviving candidates into `(d_am_vals, d_am_idxs)`.
   - Any caller reading full-vocabulary calibrated logits (`read_local_logits()` -> `step_logits()`, `eval_logits()` for `/v1/decisions`, `/v1/systemone`, and `perf_qwen4 --ppl`) **must** run `head.w_output.launch_prequant(..., d_logits)` when `is_q8p() || is_q6kp()` (discovered when `--ppl` initially jumped from `4.82` to `11.87` before adding `|| head.w_output.is_q8p()`!).
2. **Guard `dflash_w_out` (`M > 4` LM head) against `Q8P` `M <= 4` workspace limit (`qwen4.rs:5826`):**
   - `Q8P` pre-allocates candidate bitmasks for `M <= 4`. When `DFlash 2` verifies `tail_rows = 8` (`> 4`), `launch_output_head` must select `dflash_w_out` whenever `(head.w_output.is_q6kp() || (head.w_output.is_q8p() && tail_rows > 4))` so `M=8` verify uses the unscreened sharded `IMMA32` `_m8_tc` output projection.
3. **Ablations Kept Gated (Measured Slower on `sm_86` RTX 3090):**
   - `LUNATIC_FUSED_AR_HC=1` (`tp2_ar_hc_combine_norm_q8_v4`, multi-CTA PCIe AllReduce fused into HC combine+RMSNorm): regressed `TP=2` MTP from `318.0` to `285.7 tok/s` due to multi-CTA host-mapped PCIe read contention across 64 CTAs vs 1-CTA `tp2_push_sum_bf16_fast` + PDL-overlapped `q4_hc_combine_norm_q8_v4`. Left disabled by default.
   - `LUNATIC_MOE_512=1` (512-thread 32-row/CTA `qsc_moe_w13_q8_m1_512`): slightly slower than 256-thread 16-row/CTA `qsc_moe_w13_q8_m1` due to lower SM work distribution (`64` vs `128` CTAs). Left disabled by default.

---

## 4. Reproducible Benchmark Summary (`AMD EPYC 7262` + PCIe Gen4 RTX 3090, CUDA `13.5`, Driver `620.70.10`)

| Configuration | `pp512` | `pp2048` | Plain `M=1` | `blk.40` MTP (`nd=2`) | `DFlash 2` (`B=8`, Math / Python / JSON) | `125K` Sparse-QSA NIAH (`ctx=131072`) | PPL (`README.md`, 1400 tok) | VRAM / Card |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| **2× 3090 `--tp 2`** *(baseline)* | 5,605.8 t/s | 6,931.4 t/s | 187.7–207.1 t/s | 284.0–297.3 t/s | — | PASS (`6,124 t/s` [`20.41s`], T2 `36.1 ms`) | 4.8652 | 18.87 GiB |
| **2× 3090 `--tp 2`** *(optimized, `HostPread`)* | **6,211.8 t/s** | **7,961.5 t/s** | **215.5–224.3 t/s** | **309.2–318.0 t/s** | **397.4 / 512.7 / 578.1 t/s** | **PASS** (`6,912 t/s` [`18.09s`], T2 `34.6 ms`, `300.8 t/s` dec) | **4.8156** | **19.08 GiB** *(19.80 @ 128K)* |
| **4× 3090 `--tp 4`** *(native 4-way TP, `VramSharded`)* | **6,764.7 t/s** | **8,535.0 t/s** | **281.7–284.4 t/s** | **391.7–394.1 t/s** | **562.6 / 626.9 / 781.7 t/s** *(`515.9 t/s` HTTP e2e)* | **PASS** (`7,108 t/s` [`17.59s`], T2 `31.9 ms`, `334.5 t/s` dec) | **4.8204** | **15.28 GiB** *(16.02 @ 128K)* |
| **4× 3090 `--pp 2 --tp 2`** *(`VramSharded`)* | 5,812.0 t/s | 8,590.0 t/s | 214.3 t/s | 355.0 t/s | — | **PASS** (`11,192 t/s` [`11.17s`], T2 `31.2 ms`) | — | **14.59 GiB** *(14.96 @ 128K)* |
| **4× 3090 `--pp 4 --tp 1`** *(`VramSharded`)* | 5,031.3 t/s | **9,031.5 t/s** | 163.1 t/s | 241.7 t/s | — | **PASS** (**`17,644 t/s`** [`7.08s`], T2 `36.5 ms`) | **4.8505** | **14.80 GiB** *(15.22 @ 128K)* |
