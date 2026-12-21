# RTX 3090 (`sm_86`) Native CUDA Optimization Loop: `Qwen3.8-Flash-Next Q8_0` (`180B / 6B`, `256K` Context)

**Date:** 2026-12-15  
**Host:** `infer1` — AMD EPYC 7262 (8C/16T, 125 GiB DDR4), 7× NVIDIA GeForce RTX 3090 (`sm_86` GA102, 24 GiB GDDR6X, PCIe Gen4 x16, no NVLink / P2P BAR disabled -> `HostMappedPush` + Copy-Engine DMA), CUDA `13.5`, Driver `620.70.10`, `rustc 1.96.0`.  
**Model:** `unsloth/Qwen3.8-Flash-Next-GGUF` `Q8_0` (`180B` total / `6B` active, `48` trunk layers = `36` GDN + `12` Sparse-QSA, `n_embd = 2560`, `hc_mult = 4`, `hc_low_rank = 320`, `512` experts / `top_k = 10` / `inter = 640`, `24` Q / `2` KV heads `gqa_rep = 12` `hd = 256`, `vocab = 248,320`, `176 GiB` 6-shard GGUF + `3.9 GiB` external `mtp-Qwen3.8-Flash-Next-Q8_0.gguf`, `125 GiB` `.qsc` sidecar skipping Layer-2 PLE).  
**Baseline:** `v0.4.8` (`d996114`, PR #30) -> Long-context wave (`d2ac5e6`, PR #31) -> Squeeze loop (this PR).

---

## 1. End-to-End Verified Results (`ctx = 262,144`, `kv = q8_0`, `HostPread` PLE, `n_draft = 3`)

All measurements below were captured live on real `unsloth/Qwen3.8-Flash-Next-Q8_0` with profiling disabled (zero instrumentation overhead) and verified against `24/24` plain, `24/24` + `128/128` exact MTP greedy parity, and `250K` NIAH (`needle_582139=true`, Turn-2 `931285` PASS).

| Topology & Workload | `v0.4.8` (`d996114`) | PR #31 (`d2ac5e6`) | **After Squeeze Loop** | Total Delta vs `v0.4.8` |
|---|---:|---:|---:|---:|
| **`6×` 3090 (`PP=3×TP=2`) Peak VRAM / Auto Chunk** | `23.29 GiB` (`chunk=512`) | `23.22 GiB` (`chunk=1024`) | **`23.22 GiB` (`chunk=1024`)** | `2×` chunk, `-70 MiB` |
| **`6×` 3090 `250K` NIAH Prefill** (`250,000` tok) | `6,284.2 t/s` (`39.78 s`) | `9,300.2 t/s` (`26.88 s`) | **`9,534.5 t/s` (`26.22 s`)** *(up to `9,617 t/s` / `25.99 s`)* | **`+51.7%` (`-13.56 s`)** |
| **`6×` 3090 `250K` Short Decode** (`7` tok @ `250K`) | `~119.4 t/s` | `136.74 t/s` | **`149.15 tok/s`** | **`+24.9%`** |
| **`6×` 3090 `250K` Turn-2 Cached TTFT** (`47` suffix tok) | `78.3 ms` | `67.1 ms` | **`63.6–66.9 ms`** | **`-14.6%` to `-18.8%`** |
| **`6×` 3090 `250K` Turn-2 Depth Decode** (`250,053` ctx) | `175.41 tok/s` | `191.44 tok/s` | **`207.13 tok/s`** *(up to `212.5 t/s`)* | **`+18.1%`** |
| **`6×` 3090 HTTP SSE `code-1024-greedy`** (`1024` gen) | `190.33 tok/s` | `228.61 tok/s` | **`226.45 tok/s`** | **`+19.0%`** |
| **`6×` 3090 HTTP SSE `prose-1024-greedy`** (`1024` gen) | `165.05 tok/s` | `183.77 tok/s` | **`193.24 tok/s`** | **`+17.1%`** |
| **`6×` 3090 HTTP SSE `prose-1024-sampled` (`T=0.7`)** | `153.44 tok/s` | `180.00 tok/s` | **`179.85 tok/s`** | **`+17.2%`** |
| **`6×` 3090 HTTP SSE `88K` Prompt -> `512` Gen** (`88,216` tok) | `177.95 t/s` (`6,457` pf) | `184.82 t/s` (`9,196` pf) | **`196.50 tok/s` (`9,286.8 t/s` pf, `9.50 s` TTFT)** | **`+10.4%` dec / `+43.8%` pf** |
| **`6×` 3090 HTTP SSE `220K` Prompt -> `512` Gen** (`220,480` tok) | `187.02 t/s` (`6,242` pf) | `176.79 t/s` (`9,313` pf) | **`196.10 tok/s` (`9,520.7 t/s` pf, `23.16 s` TTFT)** | **`+4.9%` dec / `+52.5%` pf** |
| **`7×` 3090 (`PP=7×TP=1`, `chunk=2048`) `250K` NIAH Prefill** | `12,325.0 t/s` (`20.28 s`) | `15,313.1 t/s` (`16.33 s`) | **`15,526.2 t/s` (`16.10 s`)** | **`+26.0%` (`-4.18 s`)** |
| **`7×` 3090 (`PP=7×TP=1`) Turn-2 TTFT / Depth Decode** | `96.0 ms` / `120.11 t/s` | `84.9 ms` / `137.56 t/s` | **`86.1 ms` / `132.50–140.26 t/s`** | **`-10%` TTFT / `+10–17%` dec** |

> **Flat Context Decode Curve:** Across `88K` (`196.50 tok/s`), `220K` (`196.10 tok/s`), and `250K` (`207.13 tok/s` depth decode), `6×` RTX 3090 maintains **`~196–207 tok/s`** with **`<0.2%` context-length slowdown** from `88K` to `220K`!

---

## 2. Kept Optimizations & Per-Kernel Micro-Profile Impact (`6×` RTX 3090, `PP=3 × TP=2`)

### A. Decode (`M = 4` MTP Verify @ `pos = 250,002`)

| Optimization | Target Kernel(s) | Before | After | Gain / Savings |
|---|---|---:|---:|---|
| **Iter 1 + 9:** Full-rate `142 TFLOPS` `HMMA.16816.F16.F16` + `cp.async.cg` double-buffered 8-key indexer scorer (register-resident `qf[8][4]`, packed `half2` ReLU + 2-shuffle head sum vs 80 shuffles/key) | `q4_qsa_idx_score_fast_tc` (`REG:74 STACK:0 SHARED:21504 LOCAL:0`) | `107.4 µs/L` (`1.29 ms` / 12L) | **`26.6 µs/L` (`0.32 ms` / 12L)** | **`4.04×` faster** (`-0.97 ms/step`, `602 GB/s`!) |
| **Iter 2A:** 512-thread 4-stream-parallel 4-lane/row HC up-mix (`32 cols × 4 streams = 128 rows`, `5` `uint4`s/lane = 320B exact, 100% lane utilization, `5×` MLP, 2× warp occupancy, 1-pass 10-warp `quant_lo`) | `q4_hc_up_mix_q8_lr320_m{1,2,3,4,8}` (`REG:61–64 STACK:0 SHARED:872–3488 LOCAL:0`) | `hc_pre`: `25.4 µs` <br> `hc_mid`: `28.6 µs` | **`hc_pre`: `21.2 µs`** <br> **`hc_mid`: `24.7 µs`** | **`-15.0%` HC decode** (`-0.36 ms/step` across 48L) |
| **Iter 3B:** Zero-sync register-resident `inter == 320` `Q8_0` MoE `w2` (loads all 320B once into registers, reuses across `pos_lo..pos_hi` with 0 `__syncthreads()`) + parallel 2-row `L2::256B` MLP in `w13` | `qsc_moe_w2_q8_o1_8l_lpt` (`REG:64 STACK:0 SHARED:32`), `qsc_moe_w13_q8_o1_16_lpt` (`REG:80 STACK:0 SHARED:672`) | `95.1–96.6 µs/L` | **`89.6–93.5 µs/L`** | **`-3%` to `-7%`** MoE decode (`~0.15 ms/step`) |

### B. Prefill (`m = 1024` @ `off = 248,832`, Stage 1 = 17 Layers)

| Optimization | Target Kernel(s) | Before (PR #31) | After (Squeeze Loop) | Gain / Savings |
|---|---|---:|---:|---|
| **Iter 2B:** BF16 `d_xn` prefill path (`flags & 2` in `q4_hc_{norm,combine_norm}_q8_v4`), vectorized 4-elem `q4_hc_gate_mix_q8_v4`, and elided unused `d_cur_f32` (`hc_pre`/head) & `d_cur_bf16` writes | `q4_hc_gate_mix_q8_v4` (`REG:35 STACK:0 SHARED:0`), `q4_hc_combine_norm_q8_v4` (`REG:30 STACK:0 SHARED:128`) | `hc_*`: `17.56 ms` (`pre` `5.90`, `mid` `8.69`, `post` `2.97`) | **`hc_*`: `15.49 ms`** (`pre` `5.09`, `mid` `7.84`, `post` `2.57`) | **`-11.8%` (`-2.07 ms/stage`)**, `-1.78 GB` GDDR6X/chunk |
| **Iter 4B:** Fused 2-pass FP16 radix top-K (Pass 2 scatters `hi > piv_hi` immediately + stashes up to `2048` `hi == piv_hi` candidates in reused SMEM `s_cand` via `__ldcs`, eliminating Passes 3 & 4 for `99.99%` of rows) | `q4_qsa_idx_topk_fp16` (`REG:44 STACK:0 SHARED:9236 LOCAL:0`) | `603.4 µs/L` (`2.41 ms` / 4L) | **`324–365 µs/L` (`1.30–1.46 ms` / 4L)** | **`-40%` (`-1.0 ms/stage`)**, `-256 MB` DRAM reads/layer |
| **Iter 5B + 6 + 7 + 8 + 9:** Full-rate `142 TFLOPS` `HMMA.16816.F16.F16` (`q4_mma_f16_acc16_m16n8k16`, unlocking `2×` GeForce `sm_86` tensor-core rate vs `71 TFLOPS` FP32-acc!) + register-resident `qf[8][4]` + `100 KiB` SMEM carveout + full-128D `s_k[64][136]` (`4×` fewer barriers) + `1024` keys/CTA (`4×` Q reuse) + coalesced 128B `st.global.cs.v4.u32` streaming score writes | `q4_qsa_idx_score_tc_fp16` (`REG:102 STACK:0 SHARED:19456 LOCAL:0`) | `1,032 µs/L` (`4.13 ms` / 4L) | **`632.6 µs/L` (`2.53 ms` / 4L)** | **`-38.7%` (`-1.60 ms/stage`)** |

---

## 3. Rejected A/B Experiments (Do Not Repeat on `sm_86`)

Every hypothesis was isolated and measured live on real `180B Q8_0` (`6×` RTX 3090). The following prototypes were **reverted** and are documented here to prevent future wasted effort:

| Experiment | Observed Result on RTX 3090 (`sm_86`) | Hardware Root Cause |
|---|---|---|
| **`LUNATIC_GDN_FP16_STATE=1` as default** | `gdn_mixer`: `67.8 -> 64.3 µs/L` (`-0.12 ms` total = `<0.8%`), `-60 MiB` VRAM, but altered Turn-2 phrasing (`acc=17/24` vs `17/21`, `depth_decode` `169 t/s`). | Minor FP16 state rounding drift across 36 GDN layers isn't worth `<0.8%` speedup; kept opt-in via env var only. |
| **Double-buffered `cp.async.cg` `qsc_moe_{w13,w2}_q8_imma32_db`** | `moe_exps` prefill **regressed `+17.5%`** (`2,113 -> 2,484 µs/L`, `250K` pf `9,436 -> 9,008 t/s`). | `REG:168` + `SHARED:34,048 B` dropped SM occupancy from **`4 CTAs/SM` -> `2 CTAs/SM`** (`-50%`); single-buffered 4-CTA/SM hides GDDR6X latency better on GA102. |
| **`cp.async.cg` for `s_k` in `q4_qsa_idx_score_tc_fp16`** | `qsa_idx_sc` prefill **regressed `+13%`** (`1,015 -> 1,146 µs/L`). | `cp.async.cg` explicitly **bypasses L1 cache**, forcing all 64 co-resident M-tiles sharing `idx_pool` keys out to L2 (`~2 TB/s`) instead of hitting L1 (`~15 TB/s`) via `__ldg`. |
| **`100 KiB` SMEM carveout on `q4_qsa_prefill_sparse_tc_gqa12`** | `qsa_attn` prefill **regressed `+4.4%`** (`1,650 -> 1,722 µs/L`). | Shrinking L1 cache from `64 KiB` -> `28 KiB` hurt L1 reuse of shared sparse KV tokens across adjacent queries; kept `100 KiB` carveout only for `q4_qsa_idx_score_*` and `q4_qsa_prefill_tc`. |
| **`LUNATIC_TP_NO_DMA=1` / `LUNATIC_TP_DMA_PIPE=0`** | `NO_DMA=1` regressed `ar1/ar2` **`4.2×`** (`505 -> 2,133 µs`, pf `6,392 t/s`); `DMA_PIPE=0` regressed `+8%` (`505 -> 545 µs`, pf `9,360 t/s`). | Full-duplex 4-slice pipelined FP8 Copy-Engine DMA remains optimal even under 3-stage concurrent PP PCIe/DDR4 load. |
| **`LUNATIC_GDN_C16=1` (`chunk16_tc` vs `wy32`)** | `gdn_mixer`: `1,094 -> 1,111 µs/L` (`+1.6%` slower) + slight phrasing drift (`acc=17/24`). | Two-pass `WY32` (`q4_gdn_wy32_prep` + `q4_gdn_wy32_scan_ns4`) is both faster and cleaner numerically. |
| **Raw-logit `top-K` skipping full-vocab `Z` in `q4_router_top16_{softmax,stage1}`** | `moe_topk`: `14.2 -> 14.0 µs/L` (`-0.2 µs` noise) and shifted 1-ULP tie-break in `PP=2×TP=2` synthetic parity (`pp_qwen4_parity`). | `w_router` GEMV + kernel launch dominate `moe_topk`; reverted to preserve bit-identical router weights across TP topologies. |

---

## 4. Verification Summary
- **Dual-arch (`sm_120a` + `sm_86`) GPU parity tests:** `38/38` PASS (`all_models_23_quants` 4/4, `pp_qwen4_parity` 4/4, `qsc_parity` 16/16, `qwen4_kernels` 11/11 including new `qwen4_qsa_idx_score_fast_tc_matches_scalar_fast` and `qwen4_qsa_idx_par_topk_matches_serial_at_long_ctx`, `tp2_qwen4_parity` 3/3).
- **`compute-sanitizer --tool racecheck`:** **`0` hazards (0 errors, 0 warnings)** across all 4 modified kernel test suites.
- **`cuobjdump --dump-resource-usage` (`sm_86`):** `STACK:0 LOCAL:0` across every modified kernel.
- **Vulkan-only compile check (`shaderc 2025.2`):** Clean pass.
