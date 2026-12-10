# NVIDIA RTX A6000 (`sm_86`) `1×` & `2×` (PCIe & NVLink 3.0) Optimization & Verified Benchmarks

**Date:** 2026-12-09  
**Branch:** `feat/rtx-a6000-sm86` (Wave 1 + Wave 2)  
**Hardware:**
- **PCIe Gen3 x16 Host (Wave 1 + `llama.cpp` baseline):** Intel Xeon Gold 6248R (48 vCPU, single NUMA, 377 GiB RAM) + `2×` NVIDIA RTX A6000 (`sm_86`, 84 SMs, `300.0 W` TDP, `49,140 MiB` = `48.0 GiB` GDDR6/card, ECC Disabled, PCIe Gen3 x16 `PHB` with P2P BAR, no NVLink), Driver `580.178.04`, CUDA `13.0`.
- **PCIe Gen4 x16 + NVLink 3.0 Host (Wave 2 Dual-Arch Release Verification):** `2×` NVIDIA RTX A6000 (`sm_86`, 84 SMs, `300.0 W` TDP, `49,140 MiB`/card, `NV4` bonded 4-lane NVLink 3.0 @ `112.5 GB/s` bidirectional + PCIe Gen4 x16), CUDA `13.0.2`.
- **Measured Raw Silicon Peak:** `HMMA.16816.F32.BF16` = **`154.12 TFLOPS`** (un-nerfed workstation full rate, **2.18×** RTX 3090's 71 TFLOPS), `IMMA.16832.S32.S8` = **`308.58 TOPS`**.
- **Baseline Competitor:** Clean upstream `llama.cpp` `3a4d304` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`, cuBLAS + FlashAttention-2; `-sm layer` for `2×`).

---

## 1. Head-to-Head Scorecard (`1×`, `2×` PCIe Gen4, & `2×` NVLink 3.0 RTX A6000 vs `llama.cpp` `3a4d304`)

All `lunatic-local` runs use the portable dual-arch `sm_120a + sm_86` release binary (`ldd` clean: zero `libcublas` / `libnccl` / `libcuda` linkage) with default flags (`2×` PCIe Gen4 tested via `LUNATIC_TP_MODE=host`; `2×` NVLink 3.0 auto-selects NVLink pairing + `PeerBarPush` `DirectPush` with zero env flags):

| Model & Setup | `pp512` (t/s) | `pp2048` / `pp4096` (t/s) | `tg` Plain (t/s) | `tg` Spec / MTP (t/s) | `llama.cpp` `pp` / `tg` | Result |
|---|---:|---:|---:|---:|---|---:|
| **Flint v1.1** (`NVFP4`) `1×` | **`4,817.6`** *(+21.6%)* | **`7,277.9`** (`pp4096`, **+83.4%**) | **`194.7`** `@512` (`200.4` short) | — | `3,960.7` / `3,967.9` / `134.49` | **CLEAN SWEEP** (`+22%` / `+83%` / `+45%`) |
| **Flint v1.1** (`NVFP4`) `2×` PCIe | **`6,185.9`** *(+55.5%)* | **`8,323.3`** (`pp4096`, **+58.9%**) | **`210.4`** `@512` (`217.4` short) | — | `3,976.9` / `5,237.0` / `133.52` | **CLEAN SWEEP** (`+56%` / `+59%` / `+58%`) |
| **Flint v1.1** (`NVFP4`) `2×` **NVLink** | **`7,211.9`** *(**+81.3%**)* | **`11,170.2`** (`pp4096`, **2.13×**) | **`214.1`** `@512` (**+60.4%**) | — | `3,976.9` / `5,237.0` / `133.52` | **CLEAN SWEEP** (`+81%` / **`2.13×`** / `+60%`) |
| **Qwen4-35B-A3B** `1×` *(Auto VRAM PLE)* | **`3,914.9`** *(+44.1%)* | **`5,043.8`** (`pp2048`, **+52.9%**) | **`141.5`** *(+34.0%)* | **`177.9`** (`nd=2`, **+68.5%**) | `2,717.4` / `3,298.1` / `105.57` | **CLEAN SWEEP** (`+44%` / `+53%` / `+69%`) |
| **Qwen4-35B-A3B** `2×` PCIe *(VRAM PLE)* | **`4,868.5`** *(+34.2%)* | **`6,055.0`** (`pp2048`, **+33.8%**) | **`164.6`** *(+48.3%)* | **`204.5`** (`nd=2`, **+84.3%**) | `3,627.8` / `4,526.2` / `110.97` | **CLEAN SWEEP** (`+34%` / `+34%` / `+84%`) |
| **Qwen4-35B-A3B** `2×` **NVLink** | **`5,320.7`** *(**+46.7%**)* | **`6,737.7`** (`pp2048`, **+48.9%**) | **`167.5`** *(+50.9%)* | **`215.7`** (`nd=2`, **+94.3%**) | `3,627.8` / `4,526.2` / `110.97` | **CLEAN SWEEP** (`+47%` / `+49%` / **`1.94×`**) |
| **Inkling-2-Mini** `1×` (HF / GGUF) | **`2,498.1` / `2,507.7`** *(+13.7%)* | **`3,498.6` / `3,495.0`** (`pp4096`, **+73.4%**) | **`86.3`** *(+6.6%)* | **`221.2`** (**2.73×**) | `2,206.5` / `2,017.2` / `80.93` | **CLEAN SWEEP** (`+14%` / `+73%` / **`2.73×`**) |
| **Inkling-2-Mini** `2×` PCIe (HF) | **`3,010.3`** (**3.88×**) | **`4,000.6`** (`pp4096`, **5.26×**) | **`101.3`** (**3.39×**) | **`274.1`** (**9.17×**) | `775.0` / `760.3` / `29.89` | **CLEAN SWEEP** (`3.9×` / `5.3×` / **`9.2×`**) |
| **Inkling-2-Mini** `2×` **NVLink** (HF / GGUF) | **`3,196.2` / `3,228.6`** (**4.17×**) | **`4,408.1` / `4,413.9`** (`pp4096`, **5.81×**) | **`103.2` / `103.1`** (**3.45×**) | **`281.3`** (**9.41×**) | `775.0` / `760.3` / `29.89` | **CLEAN SWEEP** (`4.2×` / **`5.8×`** / **`9.4×`**) |
| **Qwen3.5-27B** (`IQ4_XS`) `1×` | `1,636.4` | `1,639.9` (`pp2048`) | **`42.2`** *(WIN)* | — | `1,711.4` / `1,698.1` / `41.83` | **WIN DECODE** (`+19.3%` over pre-opt `1,375`) |
| **Qwen3.5-27B** (`IQ4_XS`) `2×` PCIe | **`2,351.3`** *(+38.6%)* | `2,498.3` (`pp2048`, +4.1% DMA overlap) | **`69.2`** (**+65.0%**) | — | `1,695.6` / `2,604.7` / `41.94` | **WIN DECODE (`+65%`) & `pp512` (`+39%`)** |
| **Qwen3.5-27B** (`IQ4_XS`) `2×` **NVLink** | **`2,702.1`** *(**+59.3%**)* | **`2,827.8`** (`pp2048`, **+8.6%**) | **`70.0`** (**+66.9%**) | — | `1,695.6` / `2,604.7` / `41.94` | **CLEAN SWEEP** (`+59%` / `+9%` / **`+67%`**) |

---

## 2. Measured A/B Impact of Wave 1 + Wave 2 Optimizations

### Wave 1 (48/96 GiB Policies, PCIe P2P DMA, `W8A16` HMMA, 2-Stage `IMMA32`, 3-CTA GDN)
1. **48/96 GiB VRAM Policies (`qwen4.rs`, `runtime.rs`, `budget.rs`):**
   - **Auto `TP=1` `VramSharded` 20.5B PLE** on `Qwen4-35B-A3B` (`32.7 GiB` VRAM @ 8K, `34.32 GiB` @ 128K): **`+7.5%`** plain decode (`123.7 → 133.0 → 141.5 t/s`), **`0`** NVMe I/O.
   - **Auto VRAM `token_embd`** (`total >= 40 GiB && free >= embed + 24 GiB`) + **48 GiB Default Chunk (`2048` MoE / `1024` dense)** + **`4` GPU `PrefixSlot`s**: `+40.6%` on `Flint 1× pp4096` (`4,892 → 6,879 t/s`), `+38.5%` on `Qwen4 1× pp2048` (`3,568 → 4,940 t/s`).
2. **Split `TP=2` Decode/Bulk Transport + `PeerDmaFp8` (`cuMemcpyPeerAsync`) (`tp.rs`, `runtime.rs`):**
   - 1-hop GPU→GPU Copy-Engine DMA on PCIe P2P BAR hosts: `+20.3%` on `Flint 2×`, `+17.8%` on `Qwen4 2×`, `+25.2%` on `Qwen3.5 2×`.
3. **`ink2_w8a16_hmma_bf16_128x128` for Ampere `sm_86` (`inkling2_mtp.cu`, `weights.rs`):**
   - Uses A6000's un-nerfed `154.1 TFLOPS` `HMMA.16816.F32.BF16` directly on raw BF16 `x` (`m >= 64`, `126 regs`, `STACK:0`, `2 CTAs/SM`): `Inkling 1× pp512` `1,457 → 2,177 t/s` (`+49.5%`), `2× pp512` `1,751 → 2,724 t/s` (`+55.5%`).
4. **2-Stage Pipelined `qsc_gemm_imma32_128x128` + `3 CTAs/SM` Single-Wave `q4_gdn_chunk16_tc` (`qsc_gemm_imma.cu`, `qwen4_ops.cu`):**
   - `Qwen3.5-27B 1× pp2048` `1,375 → 1,558 t/s` (`+13.3%`); `Qwen4 1× pp512` `+5.1%`.

### Wave 2 (NVLink 3.0, Bit-Exact NVFP4→BF16 HMMA MoE, `IQ4_XS` Header Cache, Single-Buffered MoE `cp.async.cg`, PCIe DMA Overlap)
5. **NVLink 3.0 Auto-Pairing (`CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK`) + 3-Way `PeerBarPush` Bulk Transport (`tp.rs`, `runtime.rs`):**
   - `resolve_tp_devices` prioritizes lowest NVLink P2P performance rank over PCIe bus locality on multi-GPU boxes; `pick_peer_bulk_mode` compares `DirectPush` vs `PeerDmaBf16` vs `PeerDmaFp8` (preferring exact BF16 within `0.5 µs`), auto-selecting `DirectPush` over `112.5 GB/s` NVLink 3.0 (`Flint 2× pp4096` **`11,170.2 t/s`**, `Qwen4 2× pp2048` **`6,737.7 t/s`**, `Qwen3.5 2× pp2048` **`2,827.8 t/s`**).
6. **Bit-Exact `NVFP4 → BF16` `HMMA.16816.F32.BF16` `stage64` MoE on `sm_86` (`inkling2_moe_sm120.cu`):**
   - Because `E2M1` (2 sig bits) × `E4M3` (4 sig bits) has `<= 6` significant bits vs BF16's `8`, `e2m1 * e4m3` is **100% bit-exact in BF16**! Cooperative 128-thread unpack into `s_x_bf[64][72]` (`32,016 B smem`, `3 CTAs/SM`, `0` stack/spill, `sm_120a` untouched) replaces per-warp software `IMMA` + `I2F` + `FMUL` with pure `154.1 TFLOPS` `ldmatrix + HMMA.16816.F32.BF16`:
     - `Inkling 1× pp512`: `2,247 →` **`2,498–2,508 t/s`** (**`+11.6%`**, now `+13.7%` over `llama.cpp`!); `pp4096`: `2,927 →` **`3,495–3,499 t/s`** (**`+19.5%`**, `+73.4%` over `llama.cpp`!).
     - `Inkling 2× NVLink pp512`: `3,056 →` **`3,196–3,229 t/s`** (**`4.17×`** `llama.cpp`!); `pp4096`: `4,080 →` **`4,408–4,414 t/s`** (**`5.81×`** `llama.cpp`!).
7. **`IQ4_XS` Superblock Header Caching (`qsc_gemm_imma.cu`) + Single-Buffered `cp.async.cg` in `qsc_moe_w13_nvfp4_hmma`:**
   - Caching the 8-byte `IQ4_XS` header across all 4 `b64` steps (`126 regs`, `0` stack/spill) lifted `Qwen3.5-27B 1×` `1,558 →` **`1,640 t/s`** (`+5.3%`).
   - Single-buffered `cp.async.cg` for `s_x` in `qsc_moe_w13_nvfp4_hmma` (`80 regs`, `24,576 B smem`, preserving 4 CTAs/SM, `0` stack/spill) lifted `Flint v1.1 1× pp4096` `6,879 →` **`7,278 t/s`** (`+5.8%`).
8. **Dense `TP=2` PCIe Copy-Engine Micro-Batch Overlap (`qwen35.rs`):**
   - For non-`DirectPush` PCIe DMA bulk modes at `m >= 1024`, splits dense attention-out + SwiGLU FFN into 2 halves so `stream_comm` Copy-Engine PCIe AllReduce of Half 0 runs concurrently with SM compute of Half 1: `Qwen3.5-27B 2× PCIe pp2048` `2,270 → 2,364–2,498 t/s` (**`+4.1%`** A/B win, `0` `racecheck` hazards, `0` NVLink regression).
   - *Reverted experiments (strict evidence-gating):* (a) 2-stage MoE HMMA double-buffering (`-3.6%` Flint occupancy drop); (b) full `WPrefetch` struct + removing `#pragma unroll 1` in `imma32` (`24 B` stack spill); (c) `LUNATIC_GDN_FP16_STATE=1` default (neutral on decode); (d) 2-half MoE overlap on `Flint 2× PCIe` (`-0.7%` due to `2×` 256-expert weight traffic).

---

## 3. Full Verification Matrix (All Passing)

- **Portable Dual-Arch Binary (`sm_120a + sm_86`):** `ldd target/release/lunatic-local` links zero `libcuda` / `libcublas` / `libnccl` / `libcudart` libraries (`dlopen("libcuda.so.1")` only).
- **Dual-Arch `ptxas` Audit (`sm_86` & `sm_120a`):** **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** across every modified kernel (`qsc_moe_w13_nvfp4_hmma`, `qsc_gemm_imma32_{iq4xs,q4k,q5k}_128x128`, `ink2_nvfp4_w13_swiglu`, `ink2_w8a16_hmma_bf16_128x128`, `q4_gdn_chunk16_tc`, `tp2_dma_*`).
- **All 54 CUDA + 3 Budget Unit/Parity Tests (`LUNATIC_REQUIRE_GPU=1`, dual-arch binary):**
  `cuda` unit (`1/1`), `flint_kernels` (`2/2`), `kernels_smoke` (`14/14`), `mtp_spec` (`11/11`), `qsc_parity` (`4/4`, incl. `k=64` & `split_k > 1`), `qwen4_kernels` (`2/2`), `runner_parity` (`7/7`), `tp2_flint_parity` (`1/1`), `tp2_inkling_parity` (`2/2`), `tp2_qwen35_parity` (`1/1`, NVLink & `LUNATIC_TP_MODE=host`), `tp2_qwen4_parity` (`2/2`, incl. `TP=1 VramSharded == HostPread`), `tp_comm` (`7/7`, incl. NVLink rank pairing, 3-way peer bulk picker, `PeerDmaFp8` & `PeerDmaBf16`), `budget` (`3/3`) — **0 failures**.
- **`compute-sanitizer --tool racecheck`:** **`0` hazards (0 errors, 0 warnings)** across `kernels_smoke`, `qsc_parity`, `tp_comm`, `tp2_flint_parity`, `tp2_qwen4_parity`, `tp2_qwen35_parity` (NVLink + `LUNATIC_TP_MODE=host` overlap), and `tp2_inkling_parity`.
- **Long-Context NIAH & 64-Slot Batching (Live A6000):**
  - `Flint v1.1` `125K` NIAH (`119,105` tok): **`1×` PASS** (`1,711.1 t/s` pf, `39.92 t/s` dec, `24.14 GiB`), **`2×` PASS** (`2,765.6 t/s` pf, `41.93 t/s` dec, `12.54 GiB/card`).
  - `Qwen4-35B-A3B` `125K` Sparse-QSA NIAH: **`1×` PASS** (`2,068.5 t/s` pf, `123.36 t/s` dec, Turn-2 **`68.6 ms`** TTFT @ `133.56 t/s`, `34.32 GiB` w/ full VRAM PLE), **`2×` PASS** (`2,412.0 t/s` pf, Turn-2 **`57.3 ms`** TTFT @ `137.37 t/s`, `18.99 GiB/card`).
  - `Qwen3.5-27B` `128K` NIAH (`91,481` tok): **`1×` PASS** (`492.6 t/s` pf, `20.01 GiB`), **`2×` PASS** (`871.2 t/s` pf, `12.45 GiB/card`).
  - `Inkling-2-Mini` `512K` ctx (`--ctx 524288`) on **`1×` A6000**: **`25.54 GiB` VRAM**, `128K` NIAH **PASS** (`1,794.1 t/s` pf, `61.40 t/s` dec).
  - `Inkling-2-Mini` 64-slot HTTP continuous batching (`--slots 64 --ctx 4096`): **`1×` `594.4 tok/s`** greedy, **`2×` `762.6 tok/s`** greedy (`+20.4%` over 2× RTX 3090).
- **Live HTTP 4-Endpoint E2E (`Qwen4-35B-A3B`, `2× A6000`, `--tp 2 --ctx 32768`):** `/health`, `/v1/chat/completions`, `/v1/messages`, `/v1/decisions` (`is_billing=0.9999`, `team=billing 0.9995`, `65.6%` prefix cache hit), `/v1/systemone` (`dept=engineering 0.9948`, `urgency=Low 0.7516`) all PASS.
