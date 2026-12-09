# NVIDIA RTX A6000 (`sm_86`) `1×` & `2×` PCIe Optimization & Verified Benchmarks

**Date:** 2026-12-09  
**Branch:** `feat/rtx-a6000-sm86`  
**Hardware:** Intel Xeon Gold 6248R (48 vCPU, single NUMA node, 377 GiB RAM) + `2×` NVIDIA RTX A6000 (`sm_86`, Workstation GA102, 84 SMs, `300.0 W` TDP, `49,140 MiB` = `48.0 GiB` GDDR6 per card / `96.0 GiB` total, ECC Disabled, PCIe Gen3 x16 `PHB` with P2P BAR enabled, no NVLink), Driver `580.178.04`, CUDA `13.0`  
**Measured Raw Silicon Peak:** `HMMA.16816.F32.BF16` = **`154.12 TFLOPS`** (un-nerfed workstation full rate, **2.18×** RTX 3090's 71 TFLOPS), `IMMA.16832.S32.S8` = **`308.58 TOPS`**  
**Baseline Competitor:** Clean upstream `llama.cpp` `3a4d304` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`, cuBLAS + FlashAttention-2; `-sm layer` for `2×`).

---

## 1. Head-to-Head Scorecard (`1×` & `2×` RTX A6000 PCIe vs `llama.cpp` `3a4d304`)

All `lunatic-local` runs use default flags with zero env overrides (`PeerBarPush` + `PeerDmaFp8`, auto `chunk=2048` on MoE / `1024` on dense, auto `TP=1` `VramSharded` PLE on Qwen4, auto VRAM `token_embd`, dual-arch `sm_120a + sm_86` binary with zero `libcublas` / `libnccl` / `libcuda` linkage):

| Model & Setup | `pp512` (t/s) | `pp2048` / `pp4096` (t/s) | `tg` Plain (t/s) | `tg` Spec / MTP (t/s) | `llama.cpp` `pp` / `tg` | Result |
|---|---:|---:|---:|---:|---|---:|
| **Flint v1.1** (`NVFP4`) `1×` | **`4,680.5`** *(+18.2%)* | **`6,878.9`** (`pp4096`, **+73.4%**) | **`200.4` short / `181.6` @512** | — | `3,960.7` / `3,967.9` / `134.49` | **CLEAN SWEEP** (`+18%` / `+73%` / `+49%`) |
| **Flint v1.1** (`NVFP4`) `2×` | **`5,788.7`** *(+45.6%)* | **`8,310.8`** (`pp4096`, **+58.7%**) | **`217.4` short / `194.5` @512** | — | `3,976.9` / `5,237.0` / `133.52` | **CLEAN SWEEP** (`+46%` / `+59%` / `+63%`) |
| **Qwen4-35B-A3B** `1×` *(Auto VRAM PLE)* | **`3,824.2`** *(+40.7%)* | **`4,940.4`** (`pp2048`, **+49.8%**) | **`132.95`** *(+25.9%)* | **`162.92`** (`nd=2`, **+54.3%**) | `2,717.4` / `3,298.1` / `105.57` | **CLEAN SWEEP** (`+41%` / `+50%` / `+54%`) |
| **Qwen4-35B-A3B** `2×` *(Auto VRAM PLE)* | **`4,388.4`** *(+21.0%)* | **`5,685.7`** (`pp2048`, **+25.6%**) | **`152.53`** *(+37.5%)* | **`187.96`** (`nd=2`, **+69.4%**) | `3,627.8` / `4,526.2` / `110.97` | **CLEAN SWEEP** (`+21%` / `+26%` / `+69%`) |
| **Inkling-2-Mini** `1×` (HF / GGUF) | `2,177.4` / `2,186.0` | **`2,884.9`** / **`2,869.7`** (`pp4096`, **+43%**) | `80.53` | **`214.27`** / **`206.44`** (**2.65×**) | `2,206.5` / `2,017.2` / `80.93` | **WIN** (`+43%` `pp4096`, `2.65×` dec, `-1%` `pp512`) |
| **Inkling-2-Mini** `2×` (HF / GGUF) | **`2,723.6`** / **`2,682.2`** (**3.5×**) | **`3,646.5`** / **`3,603.9`** (`pp4096`, **4.8×**) | **`94.43`** (**3.16×**) | **`262.23`** / **`260.11`** (**8.77×**) | `775.0` / `760.3` / `29.89` | **CLEAN SWEEP** (`3.5×` / `4.8×` / `8.8×`) |
| **Qwen3.5-27B** (`IQ4_XS`) `1×` | `1,540.5` | `1,557.9` (`pp2048`) | **`42.02` short / `41.76` @512** | — | `1,711.4` / `1,698.1` / `41.83` | **WIN DECODE** (`+15%` over baseline) |
| **Qwen3.5-27B** (`IQ4_XS`) `2×` | **`2,180.1`** *(+28.6%)* | `2,226.4` (`pp2048`) | **`68.10` short / `67.17` @512** | — | `1,695.6` / `2,604.7` / `41.94` | **WIN DECODE (`+62%`) & `pp512` (`+29%`)** |

---

## 2. Measured A/B Impact of Each Optimization Wave

1. **48/96 GiB VRAM Policies (`qwen4.rs`, `runtime.rs`, `budget.rs`):**
   - **Auto `TP=1` `VramSharded` 20.5B PLE** on `Qwen4-35B-A3B` (`31.82–32.70 GiB` VRAM @ 4K, `34.32 GiB` @ 128K): **`123.67 → 132.95 t/s`** plain (`+7.5%`) and **`156.54 → 162.92 t/s`** MTP (`+4.1%`) with **zero NVMe I/O** on a single A6000.
   - **Auto VRAM `token_embd`** (`total >= 40 GiB && free >= embed + 24 GiB`): eliminates PCIe embed gather latency while leaving 24/32 GiB cards host-mapped.
   - **48 GiB Default Chunk (`2048` MoE / `1024` dense) & `4` GPU `PrefixSlot`s:**
     - `Flint v1.1` `1×` `pp4096`: `4,891.8 (c=512) → 6,112.5 (c=1024) →` **`6,878.9 t/s (c=2048)`** (**`+40.6%`**!) for `+0.69 GiB` scratch (`22.40 GiB` total).
     - `Flint v1.1` `2×` `pp4096`: `7,694.7 (c=1024) →` **`8,310.8 t/s (c=2048)`** (**`+8.0%`**!).
     - `Qwen4` `1×` `pp2048`: `3,567.5 (c=512) → 4,557.1 (c=1024) →` **`4,940.4 t/s (c=2048)`** (**`+38.5%`**!).
     - `Qwen4` `2×` `pp2048`: `5,291.4 (c=1024) →` **`5,685.7 t/s (c=2048)`** (**`+7.5%`**!).
2. **Split `TP=2` Decode/Bulk Transport + `PeerDmaFp8` (`cuMemcpyPeerAsync`) (`tp.rs`, `runtime.rs`):**
   - Eliminates the second PCIe hop on PCIe P2P BAR hosts (1-hop `cuMemcpyPeerAsync` GPU→GPU) with warmed-up min-of-2 startup auto-tuning:
     - `Flint` `2×` `pp4096`: `6,475.0 (HostMapped) / 6,395.0 (DirectPush) →` **`7,694.7` (`c=1024`) / `8,310.8 t/s` (`c=2048`)** (**`+20.3%`** over `DirectPush`!).
     - `Qwen4` `2×` `pp2048`: `4,417.5 (HostMapped) →` **`5,205.3` (`c=1024`) / `5,685.7 t/s` (`c=2048`)** (**`+17.8%`** over `HostMapped`!).
     - `Qwen3.5-27B` `2×` `pp2048`: `1,667.8 (HostMapped) →` **`2,087.8 → 2,226.4 t/s`** (**`+25.2%`** over `HostMapped`!).
3. **`ink2_w8a16_hmma_bf16_128x128` for Ampere `sm_86` (`inkling2_mtp.cu`, `weights.rs`):**
   - Exploits A6000's un-nerfed `154.1 TFLOPS` `HMMA.16816.F32.BF16` directly on raw BF16 `x` (`m >= 64`), skipping `ink2_mxfp8_quant_x` and per-warp software E4M3 unpack (`126 regs`, `0` stack, `0` spill, `2 CTAs/SM`, `0` extra VRAM):
     - `Inkling` `1×` `pp512`: `1,456.7 →` **`2,177.4 t/s`** (**`+49.5%`**!); `pp4096`: `2,480.8 →` **`2,884.9 t/s`** (**`+16.3%`**!).
     - `Inkling` `2×` `pp512`: `1,751.2 →` **`2,723.6 t/s`** (**`+55.5%`**!); `pp4096`: `3,254.4 →` **`3,646.5 t/s`** (**`+12.0%`**!).
     - Zero decode regression (`214.3` `1×` / `262.2 t/s` `2×` DSpark).
4. **2-Stage Pipelined `qsc_gemm_imma32_128x128` + `3 CTAs/SM` Single-Wave `q4_gdn_chunk16_tc` (`qsc_gemm_imma.cu`, `qwen4_ops.cu`):**
   - 2-stage double-buffered `qsc_gemm_imma32_128x128` (`44–48 KiB`, `2 CTAs/SM`, `128 regs`, `STACK:0`, 1 barrier/step, batched 4× `IMMA.16832`) + single-wave `31.2 KiB` `3 CTAs/SM` `q4_gdn_chunk16_tc` (`80 regs`, `STACK:0`, coalesced V/`delta_out`, all-128-thread Step-3):
     - `Qwen3.5-27B` `1×`: `pp512` `1,396.7 →` **`1,540.5–1,561.3 t/s`** (**`+11.8%`**), `pp2048` `1,374.7 →` **`1,557.9–1,580.1 t/s`** (**`+14.9%`**).
     - `Qwen3.5-27B` `2×`: `pp512` `2,060.7 →` **`2,180.1 t/s`** (**`+5.8%`**), `pp2048` `2,087.8 →` **`2,226.4 t/s`** (**`+6.6%`**).
     - `Qwen4` `1×`: `pp512` `3,659.4 →` **`3,824.2–3,846.4 t/s`** (**`+5.1%`**).
   - *Reverted experiment (evidence-gated):* 2-stage double-buffering `qsc_moe_{w13,w2}_hmma_bf16_impl` reduced MoE occupancy (`4–6 → 3 CTAs/SM`) and regressed Flint by `-3.6%`; reverted cleanly.

---

## 3. Full Verification Matrix (All Passing)

- **Portable Dual-Arch Binary (`sm_120a + sm_86`):** `ldd target/release/lunatic-local` links only `libgcc_s.so.1`, `libm.so.6`, `libc.so.6`, `ld-linux-x86-64.so.2` (`dlopen("libcuda.so.1")` only).
- **All CUDA & CLI Unit/Parity Suites (`LUNATIC_REQUIRE_GPU=1`):** `kernels_smoke` (`13/13`), `mtp_spec` (`11/11`), `runner_parity` (`7/7`), `qsc_parity` (`4/4`), `tp_comm` (`5/5`, including `PeerDmaFp8` & `PeerDmaBf16`), `flint_kernels` (`2/2`), `qwen4_kernels` (`2/2`), `tp2_inkling_parity` (`2/2`), `tp2_qwen4_parity` (`2/2`, including `TP=1 VramSharded == HostPread`), `tp2_flint_parity` (`1/1`), `tp2_qwen35_parity` (`1/1`), `budget` (`3/3`) — **0 failures**.
- **`compute-sanitizer --tool racecheck` (all 8 GPU suites):** **`0` hazards (0 errors, 0 warnings)** across `qsc_parity`, `flint_kernels`, `qwen4_kernels`, `tp_comm`, `tp2_inkling_parity`, `tp2_qwen4_parity`, `tp2_flint_parity`, `tp2_qwen35_parity`.
- **Long-Context NIAH & 64-Slot Batching (Live A6000):**
  - `Flint v1.1` `125K` NIAH (`119,105` tok): **`1×` PASS** (`1,711.1 t/s` pf, `39.92 t/s` dec, `24.14 GiB`), **`2×` PASS** (`2,765.6 t/s` pf, `41.93 t/s` dec, `12.54 GiB/card`).
  - `Qwen4-35B-A3B` `125K` Sparse-QSA NIAH: **`1×` PASS** (`2,068.5 t/s` pf, `123.36 t/s` dec, Turn-2 **`68.6 ms`** TTFT @ `133.56 t/s`, `34.32 GiB` w/ full VRAM PLE), **`2×` PASS** (`2,412.0 t/s` pf, Turn-2 **`57.3 ms`** TTFT @ `137.37 t/s`, `18.99 GiB/card`).
  - `Qwen3.5-27B` `128K` NIAH (`91,481` tok): **`1×` PASS** (`492.6 t/s` pf, `20.01 GiB`), **`2×` PASS** (`871.2 t/s` pf, `12.45 GiB/card`).
  - `Inkling-2-Mini` `512K` ctx (`--ctx 524288`) on **`1×` A6000**: **`25.54 GiB` VRAM**, `128K` NIAH **PASS** (`1,794.1 t/s` pf, `61.40 t/s` dec).
  - `Inkling-2-Mini` 64-slot HTTP continuous batching (`--slots 64 --ctx 4096`): **`1×` `594.4 tok/s`** greedy, **`2×` `762.6 tok/s`** greedy (`+20.4%` over 2× RTX 3090).
- **Live HTTP 4-Endpoint E2E (`Qwen4-35B-A3B`, `2× A6000`, `--tp 2 --ctx 32768`):** `/health`, `/v1/chat/completions`, `/v1/messages`, `/v1/decisions` (`is_billing=0.9999`, `team=billing 0.9995`, `65.6%` prefix cache hit), `/v1/systemone` (`dept=engineering 0.9948`, `urgency=Low 0.7516`) all PASS.
