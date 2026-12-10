# NVIDIA RTX A6000 (`sm_86`) `1×` & `2×` PCIe Optimization Design (`lunatic-local`)

**Date:** 2026-12-09  
**Target Hardware:** `1×` (`TP=1`, 48 GiB) and `2×` (`TP=2`, 96 GiB, PCIe without NVLink) NVIDIA RTX A6000 (Workstation Ampere GA102, `sm_86`, 84 SMs, 300 W TDP, 48 GiB GDDR6 ECC @ 768 GB/s raw / ~651 GB/s measured streaming)  
**Test Host (Planned):** Vast.ai verified `2× RTX A6000` full-power `300 W` PCIe instance (e.g. offer `51222170`, 289 GiB disk, 94 GiB RAM, CUDA 13.0)  
**Scope:** All 4 existing native CUDA architectures (`Inkling-2-Mini`, `Qwen4-35B-A3B`, `Flint v1.1`, `Qwen3.5/3.8-27B`)

---

## 1. Intent & Why

`lunatic-local` already ships a dual-arch (`sm_120a` + `sm_86`) zero-`cuBLAS`, zero-`NCCL` CUDA backend tuned on `1×` and `2×` GeForce RTX 3090 (24 GiB/card, 82 SMs, 936 GB/s GDDR6X, PCIe `HostMappedPush`). While RTX A6000 shares GA102 `sm_86` silicon, **four physical differences** make the current 3090 defaults suboptimal on A6000:

| Hardware Parameter | RTX 3090 (`1×` / `2×`) | RTX A6000 (`1×` / `2×`) | Impact on `lunatic-local` |
|---|---:|---:|---|
| **FP16/BF16→FP32 Tensor Cores** | `71` / `142 TFLOPS` *(0.5× GeForce cap)* | **`154.8` / `309.6 TFLOPS`** *(full rate)* | **2.18×** faster `HMMA.16816.F32.{BF16,F16}` — previously hidden dequant ALU and single-buffered SMEM stalls become exposed |
| **INT8 Tensor Cores (`IMMA.16832`)** | `284` / `568 TOPS` | **`309.6` / `619.2 TOPS`** | +9% peak across `84` SMs (vs hardcoded `82`) |
| **VRAM** | `24` / `48 GiB` | **`48` / `96 GiB`** | 2× VRAM eliminates 24 GiB workarounds (`HostPread` PLE at `TP=1`, PCIe `token_embd`, small chunks/prefix slots) |
| **DRAM Bandwidth** | `936` / `1,872 GB/s` | **`768` / `1,536 GB/s`** *(GDDR6 ECC)* | ~18% lower streaming ceiling makes redundant HBM reads/writes in decode & non-pipelined loads costlier |
| **PCIe Interconnect (no NVLink)** | `HostMappedPush` (P2P disabled on EPYC) | PCIe P2P BAR **or** `HostMappedPush` | `Tp2Comm` currently only benchmarks 4.6 KiB decode and disables DMA bulk prefill if `PeerBarPush` is chosen |

We want `lunatic-local` to exploit A6000's 48/96 GiB VRAM, full-rate 154.8 TFLOPS BF16/FP16→FP32 Tensor Cores, 84 SMs, and PCIe `TP=2` transport across all 4 CUDA models, verified live against clean upstream `llama.cpp` CUDA `sm_86` on full-300 W hardware.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **Eliminate 24 GiB bottlenecks automatically on 48/96 GiB cards:**
   - Auto-enable full VRAM-resident 20.5B PLE on `Qwen4-35B-A3B` at `TP=1` when free VRAM comfortably fits weights + PLE + KV (`PleModePref::Auto`), eliminating NVMe `pread` I/O.
   - Auto-place `token_embd` in GPU VRAM (instead of host-mapped PCIe RAM) when free VRAM has safe headroom, while preserving automatic host-mapped fallback on 24 GiB cards and `INK_DEVICE_EMBED` override.
   - Scale default `TP=1` prefill chunk sizes (up to `1024`) and GPU `PrefixSlot` counts based on detected VRAM headroom, and update `crates/cli/src/budget.rs` so `lunatic-local info` accurately reflects `TP=1` VRAM PLE and VRAM `token_embd`.
2. **Make non-NVLink PCIe `TP=2` optimal whether PCIe P2P BAR is enabled or disabled:**
   - Replace hardcoded `82` SM constants in Split-K and AllReduce CTA caps with runtime `dev.sm_count()` (`84` on A6000, `82` on 3090, `170` on 5090).
   - Fix `Tp2Comm::open_auto` to benchmark **both** decode latency (`4.6 KiB`) **and** bulk prefill bandwidth (`total >= 65,536`) independently so a PCIe P2P BAR win on small decode packets never silently disables Copy-Engine DMA on bulk prefill.
   - Add Copy-Engine P2P DMA (`cuMemcpyPeerAsync`) bulk-prefill AllReduce (with optional FP8 pack/unpack matching Step 4) for `PeerBarPush` when available, and evaluate whether PCIe Gen3/Gen4 `TP=2` benefits from larger chunks or tuned DMA thresholds.
3. **Exploit un-nerfed `154.8 TFLOPS` BF16→FP32 & `84 SMs` (and protect `768 GB/s` decode) guided by live profiling:**
   - Profile all 4 models live on full-300 W `1×` and `2×` RTX A6000 to measure actual prefill & decode bottlenecks before editing kernels.
   - Target proven bottlenecks:
     - Pipeline/double-buffer `HMMA.16816.F32.BF16` dense (`qsc_gemm_hmma_bf16_128x128_impl`) and grouped MoE (`qsc_moe_{w13,w2}_hmma_bf16_impl`) kernels (`cp.async` + overlapped loads/dequant) if live profiling shows single-buffering stalls at 154.8 TFLOPS (directly benefiting `Flint v1.1` `NVFP4`, `Q6_K`, `BF16/F16/F32`).
     - Profile `Inkling-2-Mini` `MXFP8` (`HMMA.16816.F32.F16`) and `NVFP4` (`IMMA.16816` vs `HMMA.16816.F32.BF16`) prefill on A6000 — on 3090 `NVFP4` avoided BF16 HMMA due to the 71 TFLOPS nerf; on A6000 `HMMA.16816` is 154.8 TFLOPS!
     - Profile `M = 9..31` small-batch dispatch (`try_launch_hmma_prefill` threshold), `q4_gdn_chunk16_tc`, and `fl_attn_prefill_tc` / `q4_qsa_prefill_tc` at 154.8 TFLOPS.
     - Audit `M=1` decode bandwidth efficiency on 768 GB/s GDDR6 (eliminating any avoidable HBM traffic or launch overhead without hurting 3090/5090).
4. **Full verification & documentation:**
   - Pass all existing CUDA unit/parity suites (`kernels_smoke`, `qsc_parity`, `qwen4_kernels`, `flint_kernels`, `tp_comm`, `tp2_*_parity`), `compute-sanitizer --tool racecheck` (`0` hazards), long-context NIAH (`128K`–`512K`), and live head-to-head benchmarks vs clean upstream `llama.cpp` CUDA `sm_86` on both `1×` and `2×` A6000.
   - Record verified benchmarks & commands in `recipes/` (`*-rtx-a6000.md`), `README.md`, and a benchmark report under `docs/superpowers/specs/`.
   - Destroy the rented Vast.ai instance immediately after verification completes.

### Non-Goals
- **NVLink bridge live tuning** (deferred to a follow-up pass per operator direction; we still keep `PeerBarPush` clean and don't regress NVLink).
- **Multi-slot continuous batching (`--slots 2..64`) on `Qwen4` GGUF, `Flint`, or `Qwen3.5`** (kept out of scope to stay focused and minimal; `Inkling` multi-slot batching works as-is and will be benchmarked on 48/96 GiB).
- **Porting new model architectures (`qwen35moe`, HF `Qwen4` `qwen4_runner.rs`) to `sm_86`** in this pass.
- **Disabling GPU ECC** (Vast.ai containers cannot toggle persistent ECC; benchmarks reflect stock A6000 ECC-on behavior, while noting expected ECC-off upside for bare-metal users).

### Anti-Goals
- Adding `cuBLAS` or `NCCL` dependencies.
- Regressing RTX 3090 (24 GiB) OOM safety or RTX 5090 (`sm_120a`) performance — every 48 GiB policy must be gated dynamically on measured free VRAM (`ctx.mem_info()`), and every kernel change must either be universally faster on `sm_86` or cleanly gated on runtime device properties (never breaking 24 GiB 3090s).
- Keeping speculative kernel rewrites that don't beat baseline on live A6000 measurements.

---

## 3. Approaches Considered

1. **Approach 1 — Targeted A6000 `1×` & `2×` PCIe Optimization *(Selected)***  
   Unlock 48/96 GiB VRAM policies, fix PCIe/P2P `TP=2` transport & dynamic SM counts, profile and tune `HMMA.16816` (154.8 TFLOPS) and `768 GB/s` decode kernels live on a full-300 W `2× RTX A6000` PCIe host, and publish verified recipes/benchmarks.  
   *Why selected:* Smallest complete change that captures every A6000-specific hardware advantage across all 4 CUDA engines without multi-week architectural rewrites, starting without NVLink as requested.
2. **Approach 2 — Approach 1 + Multi-Slot Batching (`--slots 2..64`) on `Qwen4` / `Flint` / `Qwen3.5`**  
   *Rejected for this pass:* Requires rewriting KV/GDN/QSA/SWA state pools and bucketed CUDA Graphs across 3 engines; better tracked as its own follow-up once `1×`/`2×` A6000 baselines are locked in.
3. **Approach 3 — Approach 1 + Porting `qwen35moe` or HF `Qwen4`+DFlash2 to `sm_86`**  
   *Rejected for this pass:* Expands scope into new architecture support instead of optimizing the existing CUDA engines for A6000.

---

## 4. Architecture & Planned Changes

### Workstream 1: Dynamic VRAM-Aware Policies (48/96 GiB Unlock, 24 GiB Safe)
- **Qwen4 `TP=1` Auto VRAM PLE (`crates/cuda/src/qwen4.rs`, `crates/cli/src/budget.rs`):**
  - In `Qwen4Cuda::open_on_device`, compute estimated VRAM needed for trunk weights + full PLE shard-2 (`ple_file` size) + KV/state + 3 GiB safety margin. Under `PleModePref::Auto`, automatically select `CudaPleStore::upload_vram_shard(&ctx, p, &full_cfg, 0, 1)` when `free_before` satisfies the threshold (e.g., `>= 36 GiB` free on a 48 GiB A6000; stays `HostPread` on 24 GiB 3090 and 32 GiB 5090 unless `--ple-gpu` is explicit).
  - Verify `q4_ple_gather_vram` + `Qwen4Weights::load(..., ple_tp=false)` at `TP=1` with exact parity vs `HostPread` (CPU/GPU parity test).
  - Update `crates/cli/src/budget.rs` (`report_gguf_tp`) so `lunatic-local info` accounts for VRAM PLE at `TP=1` when `limit_gib >= 36.0` (matching runtime `Auto` policy).
- **Dynamic VRAM `token_embd` (`crates/cuda/src/runtime.rs`, callers in `flint.rs`, `qwen4.rs`, `qwen35.rs`, `weights.rs`):**
  - Extend `MemBuffer` with a headroom-aware helper (or check `free_vram` inside `upload_host_mapped_or_device_with_headroom`, respecting explicit `INK_DEVICE_EMBED=1` and `INK_HOST_EMBED=1`): keep `token_embd` in GPU VRAM when free VRAM after placing it leaves comfortable headroom for the model (e.g., `total_vram >= 40 GiB` or `free_vram >= required_headroom`), falling back to pinned `HostMapped` on 24/32 GiB cards.
  - At `TP=2` on 2× A6000 (48 GiB/card), each card can hold its own local VRAM `token_embd` (zero PCIe traffic during prefill/decode embed lookups!) while 2× 3090 keeps shared host-mapped `token_embd`.
- **Prefill Chunk & Prefix-Slot Headroom (`crates/cuda/src/flint.rs`, `qwen4.rs`, `qwen35.rs`, `serve/src/lib.rs`):**
  - Allow `TP=1` default chunk `1024` (instead of `512`) and `4` GPU `PrefixSlot`s when free VRAM is ample (measured on live A6000 to verify chunk `1024` beats `512` on `pp1024`/`pp2048`/`pp4096`).

### Workstream 2: Non-NVLink PCIe / P2P BAR `TP=2` & Dynamic SM Count
- **Dynamic `sm_count()` (`crates/cuda/src/qsc_cuda.rs`, `crates/cuda/src/tp.rs`, `crates/cuda/src/runtime.rs`):**
  - Store `sm_count: u32` on `Kernels` (or `Stream`/`Context`, queried once via `dev.sm_count()`), replacing hardcoded `82u32` in `try_launch_hmma_prefill` Split-K calculation and `tp.rs` DMA CTA caps (`clamp(1, sm_count)`).
- **Split Decode vs. Bulk-Prefill Transport Selection (`crates/cuda/src/tp.rs`, `crates/cuda/cu/tp_comm.cu`):**
  - Keep `HostMappedPush` + Step-4 hardware Copy-Engine DMA FP8 AllReduce as first-class on non-P2P PCIe hosts.
  - Add `TpBulkMode` (`DirectPush`, `PeerDmaFp8`, `PeerDmaBf16`, `HostDmaFp8`, `HostDmaBf16`) selected by a ~1 ms startup micro-benchmark of BOTH a `4.6 KiB` decode AllReduce AND a `256 KiB` bulk prefill AllReduce (with `LUNATIC_TP_MODE` / `LUNATIC_TP_NO_DMA` / `LUNATIC_TP_DMA_BF16` overrides preserved).
  - If PCIe P2P BAR is enabled on a non-NVLink host, benchmark `cuMemcpyPeerAsync` (with FP8 pack/unpack via `tp2_dma_pack_fp8` / `tp2_dma_unpack_sum_fp8`) vs `tp2_push_sum_bf16` vs `HostMappedPush` DMA and pick the fastest path automatically.
  - Tune DMA activation threshold (`total >= 65_536` vs `32_768` on slower PCIe Gen3 links!) using live measurements on the rented PCIe A6000 box.

### Workstream 3: Live-Profiled `154.8 TFLOPS` HMMA & `768 GB/s` GDDR6 Kernel Pass
*(Every kernel edit is strictly gated on live profiling + A/B measurement on the rented 300 W A6000 box — no blind rewrites.)*
1. **Baseline Profile First:** Run all 4 models (`Inkling-2-Mini` HF & GGUF, `Qwen4-35B-A3B`, `Flint v1.1`, `Qwen3.5-27B`) on `1×` and `2×` A6000 + `llama.cpp` CUDA `sm_86` baseline to establish exact `pp512`, `pp2048`/`pp4096`, `tg128`, and kernel-time breakdowns.
2. **HMMA `154.8 TFLOPS` Prefill Candidates:**
   - **`qsc_gemm_hmma_bf16_128x128_impl` (`cu/qsc_gemm_imma.cu`):** Evaluate pipelining `s_x` via 2-stage `cp.async` double-buffering (swizzled `s_x[2][128][64]` + `s_w[128][64]` = `48 KiB` → still 2 CTAs/SM under 100 KiB carveout!) and overlapping `cp.async` with `qsc_dequant32_to_bf16` + HMMA.
   - **`qsc_moe_{w13,w2}_hmma_bf16_impl` (`cu/qsc_gemm_imma.cu`):** Upgrade `__ldg` loads of `s_x` to `cp.async` + 2-stage buffering (`~27 KiB` smem → still 3 CTAs/SM) for `Flint v1.1` `NVFP4` MoE prefill.
   - **Small-`M` (`16 <= M < 32`) & `Inkling` `NVFP4`/`MXFP8`:** Profile whether `HMMA.16816.F32.BF16` or `IMMA.16816` is faster on A6000 for `Inkling` HF `NVFP4` and verify `MXFP8` `HMMA.16816.F32.F16` throughput at 154.8 TFLOPS.
3. **`768 GB/s` GDDR6 Decode Audit:**
   - Profile per-kernel decode time on `1×` and `2×` A6000 across all 4 models; check effective bandwidth utilization against raw `651 GB/s` streaming ceiling, and check whether `LUNATIC_GDN_FP16_STATE` or fused kernels yield measurable wins without hurting parity.

### Workstream 4: Verification, Recipes & Cleanup
- Run all 8 CUDA unit/parity suites (`cargo test -p cuda --features cuda`) + `compute-sanitizer --tool racecheck` (`0` hazards).
- Run long-context NIAH (`128K` on `1×`, `256K`–`512K` on `2×` where supported) and live HTTP `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, `/v1/systemone` smoke tests.
- Add `recipes/*/*-rtx-a6000.md` (or update existing recipes & `README.md` hardware/benchmark tables) + `docs/superpowers/specs/2026-12-09-rtx-a6000-sm86-benchmarks.md`.
- Destroy the rented Vast.ai instance immediately after all artifacts are collected.

---

## 5. What's Left to the Builder

- Selecting the exact Vast.ai Docker image (`nvidia/cuda:13.0.*-devel-ubuntu22.04` or matching host CUDA 13.0 + Rust toolchain) and provisioning `51222170` (or the best available full-300 W 2× RTX A6000 non-NVLink offer at launch time).
- Exact VRAM threshold constants (e.g., auto-VRAM PLE margin and auto-VRAM `token_embd` margin) verified against `cuMemGetInfo_v2` on 48 GiB cards and unit-tested against 24 GiB limits.
- Accepting or rejecting each Workstream 3 kernel optimization strictly based on live A/B A6000 numbers, exact parity, `LOCAL:0`, and `0` `racecheck` hazards.
