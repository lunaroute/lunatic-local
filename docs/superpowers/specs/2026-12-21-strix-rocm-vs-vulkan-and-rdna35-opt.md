# AMD Strix (`gfx1150` Strix Point / `gfx1151` Strix Halo) — ROCm/HIP & HSA vs. RADV Vulkan Research & RDNA 3.5 Optimizations

**Date:** 2026-12-21  
**Hardware:** AMD Ryzen AI 9 HX 370 w/ Radeon 890M (`gfx1150`, RDNA 3.5, 16 CUs, 2 MiB L2, 60.4 GiB UMA, XDNA2 NPU `/dev/accel/accel0`), Mesa RADV `STRIX1` Vulkan `1.4.363`, ROCm `10.2.0` / HIP `7.16.0` (`libamdhip64.so.7`, `libhsa-runtime64.so.1.21`).

---

## 1. Research Question

Can `lunatic-local` avoid Vulkan (or keep Vulkan as a fallback) on the AMD Strix platform (`gfx1150` Strix Point / `gfx1151` Strix Halo) in favor of **ROCm/HIP**, **direct HSA (`libhsa-runtime64`)**, or **XDNA2 NPU (`amdxdna`)**, and what are the real performance trade-offs?

---

## 2. Controlled Kernel & Command-Submission Microbenchmarks on `gfx1150`

Both `lunatic-local`'s production Q8_0 decode GEMV (`crates/vk/shaders/gemv_q8.comp`) and Wave32 INT8 WMMA prefill GEMM (`crates/vk/shaders/gemm_q8_wmma.comp`, `16×16×16` `s8×s8→s32`) were ported 1-to-1 into **ROCm/HIP (`hipcc -O3 --offload-arch=gfx1150`)**, alongside a **400-dispatch step harness** (representative of a 40-layer MoE decode step) across **RADV `RecordedCmd` (`PM4`)**, **HIP Graphs (`hipGraphLaunch`)**, and **bare-metal HSA AQL packets (`libhsa-runtime64`)**:

| Experiment (`N=16384, K=4096`, `71.30 MB` Q8_0 weights) | RADV Vulkan (`crates/vk`) | ROCm / HIP (`gfx1150`) | Direct HSA AQL (`libhsa-runtime64`) | Verdict |
|---|---:|---:|---:|---|
| **512 MiB pure streaming read** | `6.686 ms` (**`80.29 GB/s`**) | `6.70 ms` (**`80.14 GB/s`**) | — | **Identical DRAM ceiling (`0.0%`)** |
| **Zero-copy `mmap` host import read** | `VK_EXT_external_memory_host` | `6.61 ms` (**`81.22 GB/s`**, `hipHostRegisterMapped`) | `hsa_amd_memory_lock` | **Parity** (both zero-copy) |
| **`gemv_q8` (`M=1` decode)** | `0.930 ms` (`76.64 GB/s`, Wave64)<br>**`0.881 ms` (`80.96 GB/s`, Wave32)** | **`0.852 ms` (`83.68 GB/s`)**<br>*(`0.852 ms` / `83.72 GB/s` w/ `slc dlc`)* | same `.hsaco` | **+5.6% came from Wave32 in Vulkan;** HIP adds `+3.4%` raw BW |
| **`gemm_q8_wmma` (`T=512` prefill, INT8 `16×16×16` WMMA)** | **`8.231 ms` (`8.35 TOPS`)** | `8.278 ms` (`8.30 TOPS`) | same `.hsaco` | **Tie (`-0.6%`)** — RADV ACO & AMD LLVM emit the same `v_wmma_i32_16x16x16_iu8` loop |
| **400-dispatch step (dependent / barrier)** | **`297.0 µs` (`0.74 µs/disp`)** (`PM4` IB) | `695.8 µs` (`1.74 µs/disp`) (`hipGraphLaunch`) | `731.5 µs` (`1.83 µs/disp`) (AQL `barrier=1`) | **RADV PM4 is `2.34×` faster** (`-400 µs/step` vs HIP/HSA AQL!) |
| **400-dispatch step (no barrier)** | **`76.8 µs` (`0.19 µs/disp`)** | `644.1 µs` (`1.61 µs/disp`) | `358.6 µs` (`0.90 µs/disp`) | **RADV PM4 is `4.7×–8.4×` faster** |
| **Single buffer > 4 GiB (`6 GiB`)** | **Capped** (`maxStorageBufferRange = 4095 MiB`, `max_mem_alloc = 4.00 GiB`) | **Passes** (`54.9 GiB` flat 64-bit pool) | **Passes** | **HIP/HSA lifts the 4 GiB buffer cap** |

### Evaluation of Other Direct Strix Paths
- **Direct HSA (`libhsa-runtime64.so`, 4.6 MB):** Eliminates `libamdhip64`'s `comgr`/`libLLVM` (`170+ MB`) runtime dependency when loading precompiled `.hsaco` ELF objects, **but uses the exact same `/dev/kfd` user-mode AQL packet processor (`1.83 µs/disp` with barriers)** — still `2.4×` higher multi-dispatch overhead than RADV's `drm/amdgpu` PM4 command buffers.
- **XDNA2 NPU (`/dev/accel/accel0`, `amdxdna` + FastFlow/IRON):** Active on this host (`PCI 1022:17F0`), but NPU DRAM interface bandwidth peaks at `~53–88 GB/s` (slower than the iGPU on Strix Point and ~3× slower than Strix Halo's `230 GB/s` iGPU), computes in non-exact `bfp16`, and lacks 23-format `.qsc` / MoE / GDN kernels. Only useful as a low-wattage dense prefill / ASR encoder offload co-processor.
- **Strategic Conclusion:** Keep **RADV Vulkan** as the primary zero-dependency backend (and universal fallback). A naive 1-to-1 shader port from `crates/vk` to HIP would gain `0%` prefill and lose `~0.4 ms/step` to AQL barrier latency. If an opt-in `dlopen("libamdhip64.so.7")` HIP backend is added in the future (specifically for `>4 GiB` `512K–1M` KV caches, `NemoChonk-95B` on 128 GiB Strix Halo, and `slc dlc` Mall/Infinity-Cache weight streaming), it should be ported from **`crates/cuda`'s fused mega-kernels** (which amortize AQL launch latency), not from the 65 multi-dispatch Vulkan shaders.

---

## 3. Targeted RDNA 3.5 Vulkan Optimizations & Parity Fix Landed

While benchmarking the hypotheses above on live checkpoints, we ruled out forcing `LUNATIC_VK_SUBGROUP_SIZE=32` globally (which regresses `M=8` MoE/K-quant verify by `-9.6%` due to Wave32 VGPR pressure in `gemv_id_misc` and `gemv_kq`), and landed **three targeted RDNA Vulkan wins + one Vulkan parity fix**:

1. **Coherent `HOST_CACHED` Logit Readback on AMD UMA (`crates/vk/src/pipe.rs`, `crates/model/src/{qwen4,qwen35,inkling,flint,glimmer}_gpu.rs`):**
   - Extended `Gpu::alloc_readback` to AMD integrated UMA (`vendor_id == 0x1002`), falling back to coherent `HOST_VISIBLE | HOST_COHERENT | HOST_CACHED` when RADV's `DEVICE_LOCAL | HOST_VISIBLE` heap is write-combined (`WC`, `~0.25 GB/s` CPU reads vs `~23.7 GB/s` on `HOST_CACHED`).
   - Separated `Qwen4Gpu`'s 1.9 MiB `i_q6kp_up` screening buffer onto `DEVICE_LOCAL` instead of aliasing `i_logits`, keeping greedy `Q6KP` screening 100% on `DEVICE_LOCAL`.
   - `crates/vk/tests/probe.rs::readback_gpu_written_logits` (2× `248,320` vocab rows = `1.99 MB`): **`8,298 µs → 41.7 µs` (`199×` faster CPU readback)**.
2. **4-Rows-Per-Subgroup `SINGLE_BLOCK = true` (`32 rows/WG`) for `K = 256` `Q6_K` on RDNA (`crates/model/src/qwen4_gpu.rs`):**
   - Enabled `SINGLE_BLOCK = true` (`gx = rows.div_ceil(32)`) on RDNA3/3.5 (`coop_mat_i8_rdna3`) across all 80 `8192 × 256` `Q6_K` Hyper-Connection up-projections per token in Qwen4 (`0.0000000` max diff vs baseline), using Wave32 for `M <= 4` (`1.15×–1.38×` faster) and native Wave64 for `M > 4` (`2.15×` faster on isolated 80-dispatch microbench: `4.54 ms → 2.12 ms`).
3. **Vulkan `one_row = true` `Q8_0` Hyper-Connection Parity Fix (`crates/model/src/qwen4_gpu.rs`):**
   - Preserved `one_row = true` across all `M` on Vulkan (`!cfg!(target_os = "macos")`) for `Q8_0` `rows <= 512, k >= 2048` (`hc_down` / `output_hc_down`), restoring exact `M=1` vs `M>=2` FP32 reduction-tree parity (`perf_qwen4 --parity`: `parity=false → parity=true`, and fixing `qwen4_issue27_ud_q6k_xl_gt80_gt512_prefill_and_q8_hc_mtp_parity` so all `18/18` `qwen4_q4km` GPU parity tests pass).
4. **Explicit Wave32 (`Some(32)`) in `kernels::inkling::pipe_q8_m_rows` (`crates/kernels/src/inkling.rs`):**
   - Matched `qwen4.rs` so `InklingGpu` and `DsparkGpu` `Q8_0` GEMVs always dispatch in Wave32 (`2.02×` faster at `M=8`, `+6.2%` faster `DSpark` drafting).

---

## 4. Interleaved A/B/B/A Model Benchmarks on Radeon 890M (`gfx1150`)

All numbers below are 2-run means from fresh-process interleaved `base → cand → cand → base` sweeps on this Strix Point host (`Radeon 890M`, `gfx1150`), with identical output SHA-256 hashes verified between comparable runs:

### Prefill (`pp512`–`pp734`) — Neutral (`0%` regression)
| Model | Prompt | Baseline (`main`) | Candidate | Delta |
|---|---:|---:|---:|---:|
| `Qwen4-35B-A3B-UD-IQ4_XS` | `pp512` (`perf_qwen4`) | `543.3 tok/s` (`942.5 ms`) | **`540.7 tok/s`** (`946.9 ms`) | `-0.5%` (noise) |
| `Inkling-2-Mini-UD-IQ4_XS` | `pp734` (HTTP SSE) | `495.7 tok/s` (`1,481 ms`) | **`492.1 tok/s`** (`1,491 ms`) | `-0.7%` (noise) |
| `Qwen3.5-4B-MTP-Q4_K_M` | `pp653` (HTTP SSE) | `703.5 tok/s` (`928.2 ms`) | **`707.5 tok/s`** (`923.0 ms`) | **`+0.6%`** |
| `Qwen3.6-35B-A3B-UD-IQ4_XS` | `pp653` (HTTP SSE) | `586.2 tok/s` (`1,114 ms`) | **`593.1 tok/s`** (`1,101 ms`) | **`+1.2%`** |

### Decode, Speculative Verify & Sampled HTTP (`tok/s`)
| Model & Workload | Baseline (`main`) | Candidate | Delta |
|---|---:|---:|---:|
| **`vk` `probe.rs::readback_gpu_written_logits` (`2 × 248K` floats)** | `8,298 µs` (`WC`) | **`41.7 µs`** (`HOST_CACHED`) | **`199×` faster** |
| **`Inkling-2-Mini` + `DSpark` (`T=0.7` sampled HTTP SSE, 96 tok, exact SHA)** | `27.09 tok/s` | **`30.03 tok/s`** | **`+10.9%`** |
| **`Inkling-2-Mini` + `DSpark` (`perf_inkling` greedy, 128 tok)** | `31.72 tok/s` *(draft `545.4 ms`)* | **`32.20 tok/s`** *(draft `513.6 ms`)* | **`+1.5%` (`+6.2%` draft)** |
| **`Inkling-2-Mini` (`T=0` greedy HTTP SSE / `M=1` plain)** | `22.56` / `19.73 tok/s` | **`22.84` / `19.82 tok/s`** | **`+1.2%` / `+0.5%`** |
| **`Qwen4-35B-A3B` (`M=8` verify step, `perf_qwen4 --profile`)** | `125.67 tok/s` (`63.66 ms`, `kq_dense` `11.71 ms`) | **`131.50 tok/s`** (`60.84 ms`, `kq_dense` `9.78 ms`) | **`+4.6%` (`-16.5%` `kq_dense`)** |
| **`Qwen4-35B-A3B` (`T=1.0` sampled code HTTP `/v1/responses`, 128 tok)** | `35.65 tok/s` *(diverged tree)* | **`39.35 tok/s`** *(exact `--no-draft` tree)* | **`+10.4%`** |
| **`Qwen4-35B-A3B` (`BurstEdit` `"prediction"` HTTP, `T=0.0` / `T=0.7`, exact SHA)** | `86.38` / `54.37 tok/s` | **`88.12` / `54.82 tok/s`** | **`+2.0%` / `+0.8%`** |
| **`Qwen4-35B-A3B` (`perf_qwen4 --parity`, 128 tok, `PPL=4.0394`)** | `26.69` plain / `parity=false` | **`26.75` plain / `42.57` MTP (`parity=true`, 128/128)** | **Exact MTP parity restored** |
| **`Muse-Glimmer-1.5-30B` + `DFlash-2` (`perf_glimmer`, `T=0`)** | `9.01 tok/s` (`verify=202.0 ms`) | **`9.13 tok/s`** (`verify=199.7 ms`) | **`+1.3%`** |
