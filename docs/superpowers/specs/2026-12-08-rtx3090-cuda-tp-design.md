# NVIDIA RTX 3090 (`sm_86`) `TP=1` & PCIe `TP=2` Native CUDA Support Across All Models (`lunatic-local`)

**Date:** 2026-12-08  
**Status:** Implemented & Verified (Milestones 1–4 + Optimization Waves 1–7 + Steps 1–4 complete on live `1×` & `2×` RTX 3090 PCIe; 8/8 decode clean sweep and 5/8 full prefill+decode clean sweeps over `llama.cpp` CUDA `sm_86`, zero `cuBLAS` / zero `NCCL`, `0` `racecheck` hazards)  
**Branch:** `feat/rtx3090-cuda-tp`

---

## 1. Intent & Why

`lunatic-local` (`v0.3.0`) currently splits its GPU execution across two separate worlds:
1. **`crates/cuda` (`sm_120a` Blackwell only):** Zero-`cuBLAS`, CUDA-graphed native runner supporting **only** Thinking Machines' HF safetensors checkpoint for `Inkling-2-Mini` on a single 32 GB RTX 5090.
2. **`crates/vk` + `crates/model` (UMA Vulkan only):** GGUF + `.qsc` sidecar runners for `inkling2_loop`, `qwen4exp` (`Qwen4-35B-A3B`), `flint` (`Flint v1.1`), and `qwen35` (`Qwen3.8-27B`), tuned for unified-memory Intel/AMD APUs.

We want first-class **100% native CUDA support for NVIDIA GeForce RTX 3090 (`sm_86`, Ampere GA102, 24 GiB GDDR6X @ 936 GB/s per card)** in **both single-card (`TP=1`, 24 GiB) and dual-card PCIe-only (`TP=2`, 48 GiB, 1,872 GB/s aggregate)** configurations across our supported models, rolled out in explicit priority order:

1. **Milestone 1 — Inkling-2-Mini (`inkling2_loop`):** **Both** HF native safetensors (`NVFP4` + `MXFP8` + `BF16` + `mtp.safetensors`) **and** GGUF + `.qsc` (`UD-IQ4_XS` / `NVFP4` / K-quants + `dspark-*.gguf`), at `TP=1` and `TP=2`.
2. **Milestone 2 — Qwen4-35B-A3B (`qwen4exp`):** GGUF + `.qsc` + native MTP + 20.5B PLE (`PleTable` NVMe `pread` at `TP=1`, automatic VRAM-sharded PLE at `TP=2`), at `TP=1` and `TP=2`.
3. **Milestone 3 — RecursiveSI Flint v1.1 (`flint`):** GGUF + `.qsc` (`NVFP4` with `.scale` tensors, 35 SWA-513 + 14 Global NoPE + learned `attn_sinks`, `Q8_0` KV), at `TP=1` and `TP=2`.
4. **Milestone 4 (Follow-Up) — Qwen3.8-27B (`qwen35`):** GGUF + `.qsc` (64-block dense/GDN hybrid + MTP), reusing Milestone 2's GDN, GQA, MTP, and `.qsc` kernels at `TP=1` and `TP=2`.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. **100% Native CUDA (`sm_86` + `sm_120a` in one binary, zero-`cuBLAS`, zero-`NCCL`):**
   - Compile multi-arch fatbins (`sm_86` + `sm_120a`) in `crates/cuda/build.rs` talking solely to `dlopen("libcuda.so.1")` (`glibc <= 2.35`).
   - Preserve 100% of RTX 5090 (`sm_120a`) performance while simultaneously unlocking `.gguf`/`.qsc` and `TP=2` on Blackwell (`sm_120a`) and Ada (`sm_89` via `sm_86` SASS/PTX compatibility or optional gencode) as a byproduct.
2. **Exploit Ampere GA102's un-nerfed `284 TOPS` INT8 Tensor Cores (`IMMA`) & `dp4a`:**
   - Bypass GeForce GA102's 0.5× nerfed FP16/BF16→FP32 Tensor Core rate (`71 TFLOPS`) and lack of hardware FP4/FP8 instructions by executing `NVFP4`, `IQ4_XS`, `K-quants`, `Q8_0`, and load-time quantized dense weights via `dp4a` (`M <= 4` decode) and `mma.sync.aligned.m16n8k16` / `m16n8k32.row.col.s32.s8.s8.s32` (`284 TOPS/card`, `568 TOPS` at `TP=2`).
3. **Low-latency PCIe-only `TP=2` inside captured CUDA Graphs:**
   - Target PCIe Gen4 dual-3090 topologies **without NVLink bridges** (including AMD EPYC Starship Root Complex pairs and consumer x8/x8 motherboards where PCIe BAR P2P may be unavailable or slower than pinned-host DMA).
   - Capture cross-GPU AllReduce + Residual + RMSNorm (+ activation quantization) directly inside lockstep per-GPU CUDA Graphs (`~3–6 µs` per decode sync, zero CPU wakeups between layers, 2-stream micro-chunk overlap during prefill).
4. **Fit every supported model cleanly into 24 GiB (`TP=1`) and unlock 48 GiB superpowers (`TP=2`):**
   - Keep `Inkling-2-Mini` (`~18.9 GiB` @ 32K HF; `~15–17 GiB` GGUF), `Qwen4-35B-A3B` (`21.14 GiB` @ 128K `Q8_0` KV), `Flint v1.1` (`< 23.3 GiB` @ 4K–32K w/ host-mapped `token_embd`), and `Qwen3.8-27B` (`~16–18 GiB`) running reliably on a single 24 GiB RTX 3090.
   - At `TP=2` (`48 GiB`, `1,872 GB/s`), scale decode bandwidth, unlock `128K–512K` long context and high-concurrency `--slots`, and promote Qwen4's `11.52 GB` PLE table directly into VRAM (`~5.76 GiB/card`).
5. **Drop-in HTTP & CLI parity:**
   - Every CUDA engine (`Inkling`, `Qwen4`, `Flint`, `Qwen35`) supports `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, `/v1/systemone`, `lunatic-local info`, and `perf_*` benchmarks identically at `TP=1` and `TP=2`.

### Non-Goals
- NVLink-only assumptions (`TP=2` must hit its latency/throughput targets on pure PCIe; if an NVLink bridge is present, `PeerBarPush` uses it automatically via `cuCtxEnablePeerAccess`, without dedicated `multimem` instructions).
- `TP > 2` (e.g., `TP=4` or `TP=8`) or pipeline parallelism (`PP`) in this spec — `TP ∈ {1, 2}` covers 24 GiB and 48 GiB cleanly with 1-hop full-duplex push communication; an 8× 3090 server can run 4 independent `TP=2` or 8 `TP=1` server instances across `--devices`.
- Training, LoRA adapters, or `mmproj` vision encoders (vision remains tracked separately).

### Anti-Goals
- Linking `libnccl.so` or `libcublas.so` (breaks `lunatic-local`'s self-contained static-binary guarantee and `NCCL` PCIe ring adds higher small-buffer launch/sync overhead than in-graph posted-write push).
- Dequantizing 4-bit/8-bit weights permanently to BF16/FP16 in VRAM (overflows 24 GiB immediately) or routing `NVFP4` prefill GEMMs through `71 TFLOPS` BF16 Tensor Cores when `284 TOPS` exact `INT8` `IMMA.16816` is 4× faster.
- Issuing non-posted PCIe peer BAR *reads* (`GPU0` reading `GPU1` memory) across root complexes.

---

## 3. Hardware & Topology Constraints

### 3.1 Compute & Memory Physics: RTX 3090 (`sm_86`) vs. RTX 5090 (`sm_120a`)

| Hardware Parameter | **1× RTX 3090 (`TP=1`)** | **2× RTX 3090 (`TP=2` PCIe)** | **1× RTX 5090 (`sm_120a`)** | Architectural Impact on `sm_86` |
|---|---:|---:|---:|---|
| **Compute Capability** | `8.6` (`sm_86`) | `2 × 8.6` | `12.0` (`sm_120a`) | Warp32, `cp.async` (`>= 8.0`), no TMA/Clusters/PDL (`>= 9.0`), no FP8 (`>= 8.9`), no NVFP4 (`>= 10.0`) |
| **VRAM (Total / Usable)** | `24.0 / ~23.6 GiB` | `48.0 / ~47.2 GiB` | `32.0 / ~31.4 GiB` | Tight 23.6 GiB ceiling at `TP=1` requires host-mapped `embed`, 8-bit dense/KV, and phase-aliased scratch |
| **DRAM Bandwidth** | `936.2 GB/s` | **`1,872.4 GB/s`** | `1,792.0 GB/s` | `TP=2` exceeds single-5090 raw DRAM bandwidth if AllReduce overhead stays `< 0.6 ms/tok` |
| **SM Count / Max Smem** | `82 SMs` / `100 KiB` (`99 KiB`/CTA) | `164 SMs` | `170 SMs` / `100 KiB` (`99 KiB`/CTA) | Existing `<= 99 KiB` CTA shared-memory budgets fit `sm_86` without tile shrinkage; tune grids to multiples of `82` |
| **L2 Cache** | **`6 MiB`** | `2 × 6 MiB` | `96 MiB` | Must disable `ink2_l2_prefetch_paced` on `sm_86` (would evict active KV/activations from 6 MiB L2) |
| **FP16/BF16 MMA (`FP32` acc)** | **`71 TFLOPS`** *(0.5× GeForce cap)* | `142 TFLOPS` | `209 TFLOPS` | Reserve `HMMA.16816` (`f16`/`bf16->f32`) for FlashAttention-2 & `MXFP8` layers |
| **INT8 MMA (`s8×s8→s32`)** | **`284 TOPS`** *(full rate!)* | **`568 TOPS`** | — *(uses FP8/FP4)* | Primary prefill & wide-verify engine (`IMMA.16816` for `NVFP4`, `IMMA.16832` for `.qsc` & `INT8` dense) |

### 3.2 PCIe-Only Dual-3090 Host Topology (Reference Host Verified)
Probing our development/target server (`AMD EPYC 7262` + `8× RTX 3090`, `125 GiB` 8-channel DDR4, single NUMA node, 4 Starship Root Complex quadrants `01/02`, `46/47`, `81/82`, `c1/c2` with **no PLX PCIe switches**) highlights two ground-truth PCIe properties that apply across workstation and consumer dual-3090 rigs:
1. **Root-Complex P2P availability varies:** Without a downstream PLX/Broadcom PCIe switch (or when IOMMU/ACS is active on Ryzen/Intel/EPYC), `cuDeviceCanAccessPeer` frequently returns `0` — or routes peer BAR traffic through the CPU root port at asymmetric speeds. Both **Direct Peer BAR Push** *and* **Mapped Pinned-Host Push (`CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE`)** must be first-class, CUDA-Graph-capturable paths selected by a startup micro-benchmark.
2. **Posted Writes vs. Non-Posted Reads:** PCIe writes are **Posted TLPs** (pipelined fire-and-forget at `12–25 GB/s` per direction simultaneously in full duplex), whereas PCIe reads across a root complex are **Non-Posted Split Transactions** gated by tag credits and RTT (`3–6 GB/s`). All cross-GPU communication must push via posted writes.

### 3.3 Per-Model VRAM & Bandwidth Matrix (`TP=1` vs. `TP=2`)

| Model (`arch`) | Active / Tok | **`TP=1` (`1× 3090`, `23.6 GiB` usable)** | **`TP=2` (`2× 3090`, `2 × 23.6 = 47.2 GiB` usable)** |
|---|---:|---|---|
| **1. Inkling-2-Mini** (`inkling2_loop`, HF safetensors + `mtp.safetensors`) | `~3.77 GB` | **`~18.9 GiB` @ `ctx=32K`** (`HostMapped` `embed`, `INT8` dense & KV, `NVFP4`/`MXFP8` experts, `w<=16` DSpark). Fits up to **`ctx=256K`** (`~23.0 GiB`) or **`--slots 32`** (`ctx=4K`). | **`~9.9 GiB/card` @ `ctx=32K`** (replicated `480 MiB` `MtpCuda`). Fits **`ctx=524,288` (`512K`, `~13.8 GiB/card`)** or **`--slots 64` (`ctx=8K`)** easily. |
| **1b. Inkling-2-Mini** (`inkling2_loop`, GGUF `UD-IQ4_XS` + `dspark-Q8_0.gguf`) | `~3.77 GB` | **`~15.2 GiB` @ `ctx=32K`** (`INT8` KV + `481 MiB` DSpark). Fits up to `ctx=256K` or `--slots 48`. | **`~8.1 GiB/card` @ `ctx=32K`**. Fits `512K` ctx or `--slots 64`. |
| **2. Qwen4-35B-A3B** (`qwen4exp`, GGUF `UD-IQ4_XS` + MTP + `11.52 GB` PLE) | `~2.65 GB` | **`~19.7 GiB` @ `4K` / `~21.14 GiB` @ `128K`** (`Q8_0` KV); `11.52 GB` PLE streamed via NVMe `pread` (`PleTable` + `512 MiB` host cache). | **`~10.5 GiB/card` @ `128K`** (SSD PLE) **or `~16.2 GiB/card` @ `128K` with 100% VRAM-resident sharded PLE (`+5.76 GiB/card`)** — zero SSD I/O! |
| **3. Flint v1.1** (`flint`, GGUF `NVFP4`, 39.8B / 2.5B active) | `~1.45 GB` | **`~22.4–23.1 GiB` @ `ctx=4K..32K`** (`HostMapped` `token_embd` saves `~1.1 GiB` VRAM, `Q8_0` KV `14.9 KiB/tok`, `chunk=512..1024`). | **`~11.6 GiB/card` @ `ctx=32K`**, **`~12.5 GiB/card` @ `ctx=131,072` (`128K`)** w/ full `chunk=2048` & GPU prefix cache. |
| **4. Qwen3.8-27B** (`qwen35`, GGUF `UD-IQ4_XS` dense/GDN + MTP) | `~13.36 GiB` | **`~16.2 GiB` @ `ctx=16K`**. Pure DRAM-bandwidth-bound (`~55–62 t/s` plain, `~90–105 t/s` w/ MTP). | **`~8.6 GiB/card` @ `ctx=32K`**. Near-linear **`~1.8×`** decode speedup (`~105–115 t/s` plain, `~170–195 t/s` w/ MTP). |

---

## 4. Approaches Considered

1. **Approach A *(Chosen)* — Unified Native CUDA (`sm_86` + `sm_120a`) for HF Safetensors & `.gguf`/`.qsc` with In-Graph PCIe Posted-Write `TP=1`/`TP=2`:**
   - Compiles both `sm_86` and `sm_120a` into `crates/cuda`, adds a shared `.qsc` `dp4a`/`IMMA` kernel suite alongside `sm_86` adaptations of `InklingCuda`, and runs `TP=2` via 2 lockstep worker threads executing captured CUDA Graphs with fused posted-write AllReduce kernels (`PeerBarPush` or `HostMappedPush`).
   - *Why it wins:* Zero external library dependencies, zero per-layer host synchronization, full `284 TOPS` Ampere INT8 Tensor Core throughput, unifies HF and GGUF Inkling-2 under `InklingCuda`'s `w <= 16` DSpark + `MultiSlotPool` engine, and automatically brings Qwen4/Flint/Qwen3.5 to RTX 5090 CUDA as well.
2. **Approach B *(Rejected)* — Extend Vulkan (`crates/vk`) for Discrete 3090 + Multi-Device Vulkan `TP=2`:**
   - Vulkan lacks cross-`VkDevice` shader P2P over plain PCIe, forcing 80–128 host queue submissions + semaphore waits per token (`+4–8 ms/tok` sync latency, erasing `TP=2` gains on MoE models) and forfeiting CUDA Graphs.
3. **Approach C *(Rejected)* — Native CUDA + `libnccl.so` for `TP=2`:**
   - Adds a heavyweight external shared library dependency (`libnccl.so`), complicates portable `glibc <= 2.35` packaging, and prevents fusing `AllReduce + Residual + RMSNorm + Q8_1 Quant` into a single 1-warp/4-warp in-graph kernel for `4.6–8 KiB` decode payloads.

---

## 5. Architecture & Component Design

### 5.1 Workspace Layout & Multi-Arch Fatbin Build (`crates/cuda/build.rs`)

```
crates/
  cuda/
    build.rs              [MOD] Multi-arch fatbin build (-gencode sm_86 + sm_120a; optional CUDA_ARCHS override)
    cu/
      common.cuh          [MOD] Fast sm_86 E4M3<->F16 LUT/bitwise helpers, prmt E2M1->s8x4, IMMA wrappers, PCIe sys-scope fences
      tp_comm.cu          [NEW] In-graph TP=2 posted-write push AllReduce (+ fused residual + RMSNorm + Q8_1) & vocab argmax/top-k reduce
      qsc_common.cuh      [NEW] Canonical .qsc stream readers & block unpackers (IQ4_XS, NVFP4, Q8_0, Q5_0, IQ4_NL, K-quants, IQ3_*)
      qsc_gemv.cu         [NEW] Bandwidth-saturated M=1..4 dp4a + cp.async warp-ring GEMV & grouped MoE decode over .qsc streams
      qsc_gemm_imma.cu    [NEW] sm_86/sm_120 IMMA (m16n8k16 / m16n8k32 s8x8->s32) dense & grouped MoE prefill/verify GEMMs
      inkling2_*.cu       [MOD] Add sm_86 NVFP4 IMMA.16816/dp4a, MXFP8 HMMA.16816, INT8 rowwise/block32 dense & INT8 clipped KV paths
      qwen4_ops.cu        [NEW] Chunked WY + recurrent Gated DeltaNet, Sparse QSA (HMMA FA2 + Lightning Indexer + radix top-512), HC, PLE
      flint_ops.cu        [NEW] SWA-513 RoPE + Global NoPE HMMA FA2 / Split-K decode with learned attn_sinks & Q8_0 KV
      qwen35_ops.cu       [NEW] Qwen3.5 M-RoPE + GDN glue reusing qwen4_ops.cu & qsc_*.cu
    src/
      runtime.rs          [MOD] Sm::Sm86, PCI bus ID queries, P2P probing, HostMappedBuffer (DEVICEMAP|PORTABLE), PDL auto-gate (< sm_90)
      tp.rs               [NEW] TpGroup (TP=1 | TP=2), PCIe pair auto-selector, PeerBarPush / HostMappedPush auto-tuner, lockstep workers
      qsc_cuda.rs         [NEW] Sidecar -> DeviceBuffer / HostMappedBuffer uploader, TP row/col slicer, 256-superblock boundary Q8 repacker
      weights.rs          [MOD] LinearWeight::{Int8, BlockQ8, Qsc} + DevExperts::Qsc + InklingWeights::load_gguf_qsc + TP sharding
      mtp.rs              [MOD] MtpRunner::load_dspark_gguf (loads dspark-*.gguf into the same 0.40ms factored DSpark runner)
      runner.rs           [MOD] InklingCuda sm_86 dispatch gates (no L2 prefetch on 6MB L2, INT8 KV/dense) + TP=2 worker integration
      qwen4_runner.rs     [NEW] Qwen4Cuda (TP=1 & TP=2, MTP, GPU prefix cache, HostPread vs VramSharded PLE)
      flint_runner.rs     [NEW] FlintCuda (TP=1 & TP=2, NVFP4 .scale, SWA-513/NoPE Q8_0 KV, GPU prefix cache)
      qwen35_runner.rs    [NEW] Qwen35Cuda (TP=1 & TP=2, 64-block GDN/Attn + MTP)
      engine.rs           [NEW] Unified CudaEngine enum { Inkling, Qwen4, Flint, Qwen35 } implementing common serve/eval_logits traits
  serve/                  [MOD] Route both HF dirs and .gguf files to CudaEngine when `--features cuda` is active (fallback to Vulkan otherwise)
  cli/                    [MOD] Add `--tp <1|2>`, `--devices <ids>`, `--ple-gpu` / `--ple-cpu`; multi-GPU `info` budget reporting
```

- **Fatbin compilation:** By default (`CUDA_ARCHS` unset), `crates/cuda/build.rs` compiles each `.cu` file once with:
  ```
  nvcc -fatbin -O3 -std=c++17 -lineinfo \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_120a,code=sm_120a
  ```
  `nvcc` runs device passes for both architectures in one invocation, producing a single embedded fatbin table (`FATBINS: &[(&str, &[u8])]`). Setting `CUDA_SM=sm_86` during fast local dev compiles only `sm_86` for 2× faster incremental builds.
- **Launch attribute gating:** `runtime::Kernels::launch` checks `device.sm < (9, 0)` and strips `CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION` (`PDL`) and cluster attributes automatically so existing call sites work unmodified on `sm_86`.

---

### 5.2 PCIe-Only `TP=2` Runtime & In-Graph Communication (`tp.rs` & `tp_comm.cu`)

#### 5.2.1 Device Selection & Lockstep Thread Model
- **Topology-aware pair picker:** When `--tp 2` is passed without `--devices`, `TpGroup` queries `cuDeviceGetPCIBusId` for all `sm >= 8.6` GPUs and picks two devices sharing the closest PCIe domain/bus prefix (e.g., `0000:01:00.0` + `0000:02:00.0` on quadrant 0 of an 8× 3090 EPYC box). `--devices 2,3` (or `CUDA_VISIBLE_DEVICES`) overrides explicitly.
- **One persistent OS worker thread per rank (`rank ∈ {0, 1}`):**
  - Rank 0 runs on the caller/coordinator thread (or worker 0) with `ctx_0` permanently bound; Rank 1 runs on a dedicated pinned OS thread with `ctx_1` permanently bound.
  - Both ranks allocate symmetric weights, KV shards, and scratch buffers, and **each rank captures its own CUDA Graphs** (`graph_decode_m1`, `graph_verify_w[...]`, `graph_mslot_b[...]`) containing the embedded `tp2_*` communication kernels.
  - Launching a decode/verify step requires **one lock-free doorbell signal** to Rank 1; both threads replay their captured graph once (`cuGraphLaunch`) and synchronize only once at the end of the entire 48-visit / 40-layer forward pass!

#### 5.2.2 1-Shot Full-Duplex Posted-Write Push Transport (`PeerBarPush` vs. `HostMappedPush`)
For `N = 2` GPUs, a 2-stage Reduce-Scatter + All-Gather transfers `(B/2) + (B/2) = B` bytes per GPU across **2 synchronization barriers**, whereas a **1-Shot Full-Duplex Push** transfers `B` bytes per GPU simultaneously in opposite PCIe directions across **1 synchronization barrier** (strictly halving PCIe sync latency for identical wire bytes!).

At `TpGroup::open`, we allocate double-buffered ring slots (`RING_SLOTS = 4`, avoiding back-to-back AllReduce slot hazards without extra trailing barriers!) and run a 2-ms, 64-iteration ping-pong benchmark comparing:
1. **`PeerBarPush` (when `cuDeviceCanAccessPeer(0, 1) == 1 && cuDeviceCanAccessPeer(1, 0) == 1`):**
   - Rank `r` writes its local partial `src[0..elems]` directly to `peer_vram_inbox[slot]` via coalesced 16-byte `st.global.wt.v4.u32` posted PCIe BAR writes, executes `__threadfence_system()`, and writes `st.release.sys.global.u32(&peer_vram_flag[slot], seq)`.
   - Rank `r` spins on its *own local VRAM* flag `ld.acquire.sys.global.u32(&local_vram_flag[slot]) == seq` (polling local GDDR6X L2/VRAM, zero PCIe polling traffic!), then reads `local_vram_inbox[slot]` at `936 GB/s`!
2. **`HostMappedPush` (universal PCIe fallback, often fastest on EPYC Root Complexes without PLX switches):**
   - Allocates cacheline-aligned (`128 B`) pinned host memory via `cuMemAllocHost` / `cuMemHostAlloc(CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE)`.
   - Rank `r` pushes `src[0..elems]` to `host_inbox[r][slot]` via posted PCIe writes, `__threadfence_system()`, marks `st.release.sys.global.u32(&host_flag[r][slot], seq)`, polls `ld.acquire.sys.global.u32(&host_flag[1 - r][slot]) == seq`, and reads `host_inbox[1 - r][slot]` via `ld.global.cv.v4.u32`.

> **CUDA Graph sequence counter:** Because captured CUDA Graphs replay the exact same kernel arguments repeatedly, `seq` cannot be an immediate constant! Instead, each rank holds a single device-resident `uint32_t d_tp_seq` incremented in-graph (`atomicAdd` by thread 0 on the final epilogue of each AllReduce, or per-step monotonic counter `step_counter * MAX_SYNCS_PER_STEP + sync_id`). Zero graph node updates are needed between tokens!

#### 5.2.3 Fused In-Graph AllReduce Epilogues (`tp_comm.cu`)
To avoid extra global memory round-trips, `tp_comm.cu` fuses communication directly with the post-projection normalization step:
- `tp2_push_sum_bf16`: `out[i] = local[i] + peer[i]` (used when residual accumulation is deferred, e.g., Inkling `partial + attn_out + mlp_out`).
- `tp2_push_allreduce_res_rmsnorm_bf16`: `h[i] = residual[i] + local[i] + peer[i]; norm_out[i] = rmsnorm(h, gamma)` in a single pass.
- `tp2_push_allreduce_res_rmsnorm_q8`: Same as above, additionally writing `Q8_1` (`int8` codes + `f32` block-32 scale & sum) directly for the next `dp4a` / `IMMA` projection!
- **Prefill (`M >= 512`) 2-Stream Overlap:** For large prefill chunks (`chunk = 1024..2048`, where `M * H * 2 = 8..16 MiB` per AllReduce), prefill splits `M` into two half-chunks (`M/2` on `stream_a`, `M/2` on `stream_b`) so `stream_a`'s PCIe push AllReduce overlaps `stream_b`'s `IMMA`/`HMMA` Tensor Core GEMMs on the GPU's independent PCIe DMA engines.

#### 5.2.4 Vocab-Parallel `LM Head` Reduction
Splitting `output.weight` / `unembed_w` (`[V, H]`) row-wise (`[V/2, H]` per rank) halves one of the largest single projections in `Inkling-2-Mini` (`V = 200,064`) and `Flint` / `Qwen`:
- **Greedy & Speculative Verify (`w <= 16`):** Each rank reduces its `[w, V/2]` logits locally to `w` pairs of `(float max_val, int32 global_tok_id)` (`8 bytes/row` = **`128 bytes` total at `w = 16`**!), exchanges them via `tp_comm`, and picks the global argmax on both ranks.
- **`--spec-margin > 0` support at `TP=2`:** For each draft token `t_k`, whichever rank owns row `t_k` (`owner = t_k / (V/2)`) computes `draft_logit[k]` in its local stage-2 reducer and writes it into the shared `16 × f32` exchange packet (`+64 bytes` total!), preserving zero-VRAM `--spec-margin` bit-exactly!
- **Stochastic Nucleus Sampling (`temp > 0`, `M = 1..64`):** Each rank extracts its local top-128 `(logit, global_id)` candidates (`1 KiB/row`), exchanges via `tp_comm`, and runs `ink2_sample_rows_f32` over the merged 256 candidates using the identical deterministic RNG seed so both ranks emit the exact same sampled token ID!

---

### 5.3 `sm_86` Kernel Architecture (`NVFP4`, `MXFP8`, Load-Time `INT8`, and Canonical `.qsc`)

#### 5.3.1 Exact Lossless `NVFP4` (`E2M1`) via `dp4a` & `IMMA.16816` (`284 TOPS`)
Every `E2M1` magnitude `{0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}` multiplied by `2` is an **exact signed integer**:
```
2 * E2M1_LUT[0..15] = { 0, +1, +2, +3, +4, +6, +8, +12,  0, -1, -2, -3, -4, -6, -8, -12 }  (int8)
```
- **2-Instruction Register Unpack (`8` nibbles → `2 × int32` packed `s8`):**
  Holding the 16-byte LUT in two constant `uint32_t` pairs `(0x03020100, 0x0c080604)` and negating via sign bit / `__byte_perm` (`prmt.b32`) unpacks 32-bit `8 × E2M1` words into `int8x4` registers in 2–3 ALU ops with zero branches, while a `256 × float` (`1 KiB`) shared-memory table decodes `E4M3` block-16 scales in 1 `lds` instruction!
- **Decode (`M = 1..4`):** Quantize activations `x` once per layer/sub-block to `Q8_1` (`int8` + `f32` scale per 16 elements). Stream `NVFP4` weights via `cp.async.cg` (`16 B` = 32 weights/lane), unpack to `s8`, and accumulate via `__dp4a(w_s8x4, x_s8x4, acc)` × `(0.5f * w_scale_e4m3 * x_scale)`.
- **Prefill & Wide Speculative Verify (`M >= 8`):**
  Ampere `sm_86` natively supports **`mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32`** (`K = 16`!). Because `K = 16` matches `NVFP4`'s 16-element scale group **1-to-1**:
  1. Stage `Q8` quantized activations `(x_s8 [M, K], x_scale [M, K/16])` and `NVFP4` expert/dense tiles into shared memory via double-buffered `cp.async`.
  2. Unpack `16` `E2M1` weights → `4 × uint32_t` (`s8x4`) in registers, execute one `m16n8k16.s32.s8.s8.s32` Tensor Core instruction (`284 TOPS`), and accumulate `f32_acc += float(s32_tile) * (0.5f * s_x * s_w)`!
  3. Zero scale-group approximation, zero BF16 upcast, and **4× higher Tensor Core throughput** than FP16/BF16→FP32 on RTX 3090!

#### 5.3.2 `MXFP8` (`E4M3` + `UE8M0`) on `sm_86`
For `Inkling-2-Mini` HF layers `20..23` (`MXFP8` routed experts):
- Replace `sm_89+`'s `cvt.rn.f16x2.e4m3x2` with ashared-memory `256 × uint16_t` (`512 B`!) `E4M3 -> IEEE FP16` table (or branchless 4-op `prmt`/shift/`hadd2` bit-converter for register-only paths) and feed `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (`HMMA.16816`) for `M >= 8`, or `cp.async` warp-ring `F16 -> F32` dot products for `M = 1..4`.

#### 5.3.3 Load-Time `INT8` Dense Weights & `INT8` Clipped KV Cache on `sm_86`
On RTX 5090 (`sm_120a`), `InklingCuda` keeps Serve VRAM at `18.93 GiB` (`ctx=32K`) by quantizing dense BF16 weights (`q_all_pack`, `wo`, `unembed_w`, `mtp`, `controllers`) to `FP8 E4M3` at load time and storing global/SWA KV in `FP8 E4M3`.
On `sm_86` (`device.sm < (8, 9)`), `CudaOpts::fast` automatically switches those load-time formats to native **`INT8`**:
- **Dense weights (`LinearWeight::BlockQ8`):** On-GPU load-time kernel `ink2_quant_bf16_to_q8_blk32` converts BF16 `[N, K]` (`K % 32 == 0`) into `int8` codes (`1 B/weight`, identical VRAM to `FP8`!) + `half`/`float` per-32 block scales, executing `M = 1..4` on `dp4a` warp rings and `M >= 8` on `IMMA.16832` (`284 TOPS`).
- **Clipped `INT8` KV Cache (`kv_int8` on `sm_86`):** Inkling already L2-clips K (`||k|| <= 16`) and RMS-norms V (`rms(v) = 1`). Scaling K by `7.5f` (`16 * 7.5 = 120 <= 127`) and V by `32.0f` (`[-3.97, +3.97] -> [-127, +127]`) into `int8_t` uses the exact same `1 byte/elem` (`20 KiB/tok` total incl. MTP) as `sm_120a`'s `FP8` KV, converts to `BF16`/`F16` in 1 `I2F` instruction (faster than `E4M3` software unpack), and preserves `512K` NIAH recall.

#### 5.3.4 Canonical `.qsc` Quantized CUDA Kernel Suite (`qsc_gemv.cu` & `qsc_gemm_imma.cu`)
All GGUF models (`Inkling-2-Mini`, `Qwen4-35B-A3B`, `Flint v1.1`, `Qwen3.8-27B`) share `crates/sidecar`'s aligned `.qsc` `(STREAM_CODES, STREAM_PARAMS)` layout without altering a single weight bit:

| `.qsc` Family | Canonical Formats | `M = 1..4` Decode / Small Verify (`qsc_gemv.cu`) | `M >= 8` Prefill / Wide Verify (`qsc_gemm_imma.cu`) |
|---|---|---|---|
| **`Table4`** | `Iq4Xs`, `Iq4Nl`, `Nvfp4` | `cp.async` codes+params → LUT unpack to `s8x4` → `dp4a` vs `Q8_1` `x` | `cp.async` double-buffered tile unpack to `s8` smem/regs → `IMMA.16832` (`IMMA.16816` for `Nvfp4`) |
| **`Q8`** | `Q8` (`Q8_0`), `Q5_0` | Direct `uint4` `s8` load (or 5th-bit merge for `Q5_0`) → `dp4a` vs `Q8_1` `x` | Direct `s8` tile load → `IMMA.16832` (`284 TOPS`) |
| **`KQuant`** | `Q2K`, `Q3K`, `Q4K`, `Q5K`, `Q6K` | Sub-block nibble/bitplane unpack to `s8x4` + min-term via `Q8_1` block sum → `dp4a` | Cooperative sub-block unpack into `s8` tile + scale/min epilogue → `IMMA.16832` |
| **`IqGrid`** | `Iq3Xxs`, `Iq3S`, `Iq2*` | Constant/shared codebook grid lookup → `s8x4` + sign mask → `dp4a` | Cooperative grid unpack to `s8` tile → `IMMA.16832` |
| **`Scalar`** | `Bf16`, `F16`, `F32` | Vectorized `uint4` warp-ring dot in `F32` | `HMMA.16816` (`BF16`/`F16 -> F32`) |

- **Grouped MoE Fusion:** Both `qsc_gemv.cu` (decode, deduplicated active-expert list) and `qsc_gemm_imma.cu` (prefill, token-expert bucketed tiles) support **paired `gate + up -> SiTU / SwiGLU -> Q8_1`** epilogues so intermediate `[M * top_k, inter]` F32 activations never round-trip to DRAM before `down_proj`.
- **Superblock-Boundary-Safe `TP=2` `K`-Slicing (`qsc_cuda.rs`):**
  - Column-parallel weights (`QKV`, `gate`, `up`, vocab-parallel `LM Head`) slice along **rows (`N`)**, which is always block-aligned for every format.
  - Row-parallel weights (`W_o`, `down_proj`, `ssm_out`) slice along **columns (`K -> K/2` per rank)**. Whenever `(K / 2) % canonical.block_elems() == 0` (true for `Qwen4` `n_ff_exp = 512 -> 256`, `Qwen3.5` `n_ff = 17408 -> 8704`, and all `Nvfp4`/`Q8_0` tensors!), each rank uploads its exact byte slice from `.qsc` with **zero re-quantization**.
  - Whenever `(K / 2) % 256 != 0` on a 256-element superblock tensor (e.g., if `K = 768 -> K/2 = 384`, cutting superblock #1 at element `128`), `qsc_cuda::upload_k_shard` dequantizes *only* the single straddled boundary superblock per row at load time and packs the two halves into lossless 32-element `Q8_0` tail blocks (handled seamlessly by a tiny `Q8_0` tail pointer or repacking that tensor to `Q8_0` if small). Weight fidelity remains 100% lossless to the GGUF values.

---

### 5.4 Milestone 1 Design: Inkling-2-Mini (`InklingCuda`, HF Safetensors & GGUF, `TP=1` & `TP=2`)

#### 5.4.1 Unifying HF Safetensors & GGUF/`.`qsc` Inside `InklingCuda`
Rather than building a separate GGUF Inkling runner, `InklingWeights` and `MtpRunner` gain GGUF/`.qsc` constructors (`InklingWeights::load_gguf_qsc` and `MtpRunner::load_dspark_gguf`):
- `embed_w`: `token_embd.weight` (`IQ4_XS` / `Q8_0` / `BF16` in GGUF) is dequantized once on load into pinned `HostMappedBuffer` (`[200064, 2304]` BF16 = `921.9 MB` host RAM, **`0 MB` VRAM**!), matching the HF path's 3-µs PCIe gather!
- `DevLayerWeights`: `q_all_pack` (`wq`, `wr`, `w_gate`, `attn_sinks`, `wk`, `wv`) and `wo` wrap `LinearWeight::Qsc(...)` (or fused Q8/Qsc segments), `experts` wraps `DevExperts::Qsc { w13, w2 }` (handling mixed expert quantizations like `NVFP4` + `IQ4_XS`/`Q5_K` across layers via per-layer `Canonical` tags), and `1D` norms/clips/sconv weights dequantize to BF16/F32 `DeviceBuffer`s matching `InklingCuda`'s exact kernel expectations.
- `MtpRunner::load_dspark_gguf`: Loads `dspark-Inkling-2-Mini-Q8_0.gguf` (`481 MiB`) directly into `MtpDevLayer` (`LinearWeight::BlockQ8` on `sm_86`, `Fp8` on `sm_120a`) + factored `[768, 5120]` RNN + ASCII/code-weighted `32K` shortlist!
- **Immediate payoff:** GGUF Inkling-2-Mini automatically inherits `w ∈ {1..8, 10, 12, 16}` 1-sync CUDA Graphs, `SuffixHashTable`, `--spec-margin`, `PrefixCache`, and `MultiSlotPool` (`--slots 1..64`)!

#### 5.4.2 Exact `TP=2` Sharding Plan for `Inkling-2-Mini` (`24` Phys Layers / `48` Visits)

| Module / Tensor (`H = 2304`) | `TP=2` Strategy (Rank `r ∈ {0, 1}`) | Syncs / Visit | Why |
|---|---|---|---|
| `embed_w [200064, 2304]` | Shared `HostMappedBuffer` (`PORTABLE`, 1 host copy mapped into both GPUs!) | `0` | Saves `922 MB` host RAM duplication & `1.84 GB` VRAM |
| `AttnRes` (`d_blocks`, `d_bank`) & `LoopControllers` (`rank=64`) | **Replicated** on both ranks (operates on synchronized residual `H=2304`) | `0` | Tiny (`< 40 MiB` total, `8.9 µs`); replicating eliminates `4–6` extra PCIe syncs per visit! |
| `q_all_pack` (`24 Q`, `8 KV`, `24 R`, `24 gate`, `24 sink`) | **Head-sharded (`12 Q / 4 KV` per rank)**: Rank `r` holds Q/R/gate/sink heads `[12r .. 12r+12)` and KV heads `[4r .. 4r+4)` | `0` | Exact `3:1` GQA ratio preserved locally (`12 Q : 4 KV`)! |
| `k_sconv` & `v_sconv` (static + dynamic proj `[8*3, 2304]`) | **KV-head-sharded (`4 KV` heads per rank, `kv_dim = 512`)** | `0` | Depthwise conv + per-KV-head dynamic kernel are 100% independent per KV head! |
| `SWA` (`40` visits) & `Global` (`8` visits) KV Caches + Attention | **Head-sharded (`4 KV` heads, `12 Q` heads per rank)** | `0` | Halves KV cache VRAM (`10 KiB/tok/card` in `INT8`!) and doubles long-context attention BW |
| `W_o [2304, 3072]` | **Column-sharded (`[2304, 1536]` per rank)** → **`tp2_push_sum_bf16`** | **`1`** | Partial `attn_proj [M, 2304]` summed across PCIe before post-attn `attn_sconv` |
| `attn_sconv` (`dim = 2304`) & `mlp_norm` | **Replicated** post-AllReduce #1 | `0` | Depthwise `[M, 2304]` conv takes `< 2 µs`; avoids splitting residual state |
| `Router [256, 2304]` + `top-8` | **Replicated** (`[256, 2304]` = `1.1 MiB`) | `0` | Both ranks deterministically pick identical `(expert_ids, weights)` with `0` routing sync! |
| `Experts w13 [256, 2*inter, 2304]` & `w2 [256, 2304, inter]` | **Intra-Expert TP (`inter / 2` per rank)**: Rank `r` computes `SiTU(gate_r, up_r)` over half intermediate dim, then `w2_r` → **`tp2_push_sum_bf16` + `mlp_sconv` + residual add** | **`1`** | Guarantees exact `50/50` load balance on every single token regardless of expert skew! |
| `MtpCuda` (`mtp.safetensors` / `dspark.gguf`, `~480 MiB`) | **Replicated on both ranks** (consumes local synchronized taps `[5, 23, 41, 48]`) | **`0`** | Both ranks draft the exact same `w <= 16` tokens in `0.40 ms` with **zero PCIe syncs across all 7 Markov RNN steps!** |
| `unembed_w [200064, 2304]` | **Vocab-sharded (`[100032, 2304]` per rank)** → **`tp2_vocab_reduce`** (`8 B/row`) | `1 / step` | Halves `460 MiB` unembed bandwidth & VRAM; exchanges only `8–128 bytes` |

- **Total PCIe communication per verify/decode round (`48` visits):** `96` vector pushes (`4.5 KiB` @ `m=1`, `36 KiB` @ `w=8`) + `1` `128-byte` vocab argmax exchange = **`~0.42–0.55 ms` total PCIe latency per round**!
- On an `8-token` DSpark round (`~5.3` accepted tokens/round), `0.50 ms` spread across `5.3` tokens is **`< 0.10 ms/emitted token`**, allowing `2× RTX 3090` (`1,872 GB/s`) to achieve **~1.55–1.75× single-card speedup** while doubling free VRAM!

---

### 5.5 Milestone 2 Design: Qwen4-35B-A3B (`Qwen4Cuda`, `TP=1` & `TP=2`)

#### 5.5.1 Single-Card (`TP=1`) & Dual-Card (`TP=2`) Execution Engine
`Qwen4Cuda` implements Qwen4's 40-layer hybrid architecture (`n_embd = 2048/2560`, `hc_mult = 4` Hyper-Connections, `30` Gated DeltaNet layers, `10` Qwen Sparse Attention layers, Layer-1 `20.5B` PLE n-gram table, `256` experts top-8 + shared expert `n_ff_exp = 512`, plus `blk.40` native MTP) natively in CUDA:
- **Gated DeltaNet (`30` layers, `16 K-heads × 128`, `32 V-heads × 128`, `conv_kernel = 4`):**
  - Decode & `M <= 4` MTP verify: Fused recurrent state-update kernel (`1` CTA per V-head = `32` CTAs at `TP=1`, `16` CTAs or `2`-way split at `TP=2`, keeping `[128, 128]` F32/BF16 recurrent matrix in registers/smem with inline `Q/K` L2 norm + gated RMSNorm).
  - Prefill (`M >= 16`): WY-factored chunked DeltaNet (`chunk_size = 64`) running matrix updates on `HMMA.16816` Tensor Cores.
- **Qwen Sparse Attention (`10` layers, `16 Q / 2 KV × head_dim 256`, partial `64`-dim RoPE, `Q8_0` KV cache):**
  - Dense `HMMA.16816` FA2 when `pos <= 2050`; past `2050`, runs the 4-head **Lightning Indexer** (`idx_n_head = 4, idx_head_dim = 128`, `idx_kpool = 4`) + 3-pass GPU radix `top-512` block selector + **Gather-Sparse `HMMA.16816` FA2 / Split-K Decode**, keeping `128K` attention `O(1)` in context length and `21.14 GiB` total VRAM on `1× RTX 3090`!
- **MoE (`256` routed top-8 + `1` shared expert, `n_ff_exp = n_ff_shexp = 512`):**
  - At `TP=2`, `512 / 2 = 256` — **exact 1-superblock `IQ4_XS`/`K-quant` alignment** on both `gate+up` (row split) and `down` (`K` split)! Routed `down` and Shared Expert `down` accumulate into the same partial buffer before **one single fused AllReduce + Hyper-Connection mix**.
- **Native MTP (`blk.40`) + Draft `Q4_K`/`Q8_0` Shortlist Head + GPU Multi-Turn Prefix Cache:**
  - Replicated at `TP=2` (`0` draft PCIe syncs), with non-destructive GDN/conv/PLE state commit on verify acceptance (`n_draft = 1..3`) and instant multi-turn prefix snapshot restore.

#### 5.5.2 `TP=2` Sharding & Auto VRAM-Resident PLE (`PleStore`)
- **Attention & GDN Sharding (`2` AllReduces/layer × `40` layers = `80` AllReduces/tok):**
  - GDN (`30` layers): `8 K-heads / 16 V-heads` per rank (`d_inner = 2048` per rank, depthwise `ssm_conv1d` sharded with `0` sync) → `ssm_out` K-sliced → **AllReduce #1**.
  - Sparse QSA (`10` layers): `8 Q-heads / 1 KV-head` per rank (`head_dim = 256`) → `attn_output` K-sliced → **AllReduce #1**.
  - **Lightning Indexer (`~10 MiB` total across all 10 QSA layers):** **Replicated on both ranks!** Both GPUs score and select the identical `top-512` key blocks locally with **zero PCIe indexer traffic**.
  - **Hyper-Connections (`hc_mult = 4, low_rank = 256`):** Replicated post-AllReduce (`0` extra syncs).
- **Dual-Mode `PleStore` (Layer 1 `per_layer_token_embd.weight`, `11.52 GB`):**
  1. **`PleStore::HostPread` (`TP=1` default, or `--ple-cpu`):** Reuses `crates/model/src/qwen4.rs`'s parallel `POSIX_FADV_RANDOM` `pread` + `512 MiB` LRU host cache + pinned HtoD upload (`0` extra VRAM, fits `128K` ctx on `1× 3090` in `21.14 GiB`).
  2. **`PleStore::VramSharded` (`TP=2` automatic default when free VRAM `>= 7.0 GiB/card`, or `--ple-gpu`):** Shards `per_layer_token_embd.weight` across Rank 0 and Rank 1 by PLE head (`ple_n_heads / 2` heads per GPU = **`~5.76 GiB/card`**), gathers n-gram embeddings directly in VRAM (`< 2 µs`, zero NVMe I/O!), runs the sharded PLE down-projection, and folds its partial into Layer 1's AllReduce! Total `TP=2` VRAM at `128K` context with **100% VRAM-resident PLE** is **`~16.2 GiB / 23.6 GiB` per 3090**.

---

### 5.6 Milestone 3 Design: RecursiveSI Flint v1.1 (`FlintCuda`, `TP=1` & `TP=2`)

- **Architecture (`49` layers: `2` dense lead + `47` MoE; `32 Q / 4 KV × 128`, learned `attn_sinks[32]`, `35` SWA-513 RoPE + `14` Global NoPE):**
  - Weights are `Canonical::Nvfp4` accompanied by explicit F32 per-tensor / per-expert `[256]` `.scale` tensors in GGUF.
  - On `sm_86`, `.scale` multiplies directly into the `E4M3` block-16 scale epilogue of our lossless **`IMMA.16816` (`284 TOPS`)** prefill GEMMs and **`dp4a`** decode GEMVs!
  - Attention uses `HMMA.16816` Causal FA2 (prefill) and `SK=8` Split-K GQA-8 decode with online-softmax initialization `m_init = attn_sinks[h]` and `Q8_0` KV cache (`14.9 KiB/tok` global + `18.6 MiB` fixed SWA-513 ring) + GPU-resident multi-turn prefix cache (`~0.2 ms` SWA ring snapshot).
- **Fitting `TP=1` cleanly inside `23.6 GiB` usable VRAM on `1× RTX 3090`:**
  - `Flint-v1.1-NVFP4.gguf` totals `~22.2 GiB` on disk. Moving `token_embd.weight` (`~1.05 GiB`) into `HostMappedBuffer` drops GPU-resident weights to **`~21.15 GiB`**.
  - Phase-aliasing transient prefill/decode buffers (`chunk = 1024` @ `ctx <= 32K`, `chunk = 512` @ `ctx = 64K`) + `Q8_0` KV (`477 MiB` @ `32K`) keeps peak `TP=1` VRAM at **`~22.3–22.8 GiB`** (`> 800 MiB` safety margin below 23.6 GiB).
- **`TP=2` Sharding (`2 × 3090 = 48 GiB`):**
  - `16 Q / 2 KV` heads + `16` `attn_sinks` per rank → `attn_output` K-sliced → `tp2_push_allreduce_res_rmsnorm_q8` (**AllReduce #1**).
  - Lead dense FFNs (`2` layers) & MoE (`47` layers, `256` routed top-6 + `1` shared expert `1024`): Intra-expert TP (`inter / 2` per rank, exact `NVFP4` 16-elem block alignment!) + half shared expert (`512` per rank) accumulated together → `tp2_push_allreduce_res_rmsnorm_q8` (**AllReduce #2**).
  - Vocab-parallel `output.weight` (`V/2` per rank).
  - Drops per-card VRAM to **`~11.6 GiB` @ `32K`** / **`~12.5 GiB` @ `128K`** (`chunk = 2048`), with only `725 MB/card` active weight reads per token!

---

### 5.7 Follow-Up Milestone 4: Qwen3.8-27B (`Qwen35Cuda`, `TP=1` & `TP=2`)

Because `Qwen3.8-27B` (`qwen35`, `64` trunk blocks + `1` MTP block, `H = 5120`, `n_ff = 17408`, `4 KV` heads, `48` GDN V-heads) is a dense subset of `Qwen4Cuda` (GDN + GQA + dense `IQ4_XS` FFN + 1-layer MTP, plus 4-section M-RoPE):
- Reuses `qsc_gemv.cu`, `qsc_gemm_imma.cu`, `qwen4_ops.cu` (GDN), and `tp_comm.cu` directly.
- At `TP=2`, splits `4 KV -> 2 KV` heads/card, `48 -> 24` GDN V-heads/card, and `n_ff = 17408 -> 8704` (`34 × 256` superblocks — exact superblock boundary!) per card, cutting per-token DRAM reads from `13.36 GiB` on 1 card to `6.68 GiB/card` across `1,872 GB/s` for **`~1.8×` end-to-end decode speedup**.

---

### 5.8 CLI, HTTP Server (`crates/serve`), & Memory Budget Integration

- **CLI Flags (`lunatic-local` & `perf_*`):**
  ```
  lunatic-local serve <model.gguf | ckpt_dir> [--tp 1|2] [--devices 0,1] [--ple-gpu|--ple-cpu] ...
  lunatic-local info  <model.gguf> [--ctx N] [--slots N] [--tp 1|2]
  ```
  *(Environment equivalents: `LUNATIC_TP=2`, `LUNATIC_DEVICES=0,1`, `LUNATIC_PLE_GPU=1|0`.)*
- **`crates/serve::Engine` Routing:**
  - When built with `--features cuda` and `cuda::runtime::init().is_ok()`, `Engine::open_with_cuda_flags` routes **both** HF checkpoint directories *and* `.gguf` files (auto-building `.qsc` sidecar if stale/missing) through `Backend::Cuda(cuda::CudaEngine)`.
  - If CUDA is unavailable at runtime in a combined `--features vulkan,cuda` release binary (e.g. on an AMD/Intel laptop without `libcuda.so.1`), `.gguf` transparently falls back to `Backend::Vulkan`!
  - All 4 HTTP surfaces (`/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, `/v1/systemone`) call `CudaEngine::{chat_tokens, eval_logits, prime_prefix, drain_generation_queue}` agnostically of `TP=1` vs. `TP=2`.
- **`lunatic-local info --tp 2` (`crates/cli/src/budget.rs`):**
  - Reports per-card sharded weight GiB, replicated weight GiB (MTP/router/indexer), per-card KV/state GiB, host-mapped RAM GiB (`embed` / `PLE`), and per-card VRAM limit (`cuMemGetInfo` / `24.0 GiB`).

---

## 6. Verification, Accuracy Gates, & Benchmark Matrix

### 6.1 Automated Unit & Synthetic GPU Parity Tests (`cargo test --features cuda`)
1. **`sm_86` Kernel Oracles (`crates/cuda/tests/`):**
   - `nvfp4_imma_dp4a_parity`: Exact match between `sm_86` `NVFP4` `dp4a` (`M=1..4`), `IMMA.16816` (`M=8..128`), and CPU `f32` reference across random `E2M1 + E4M3` tensors.
   - `qsc_formats_parity`: Every canonical `.qsc` format (`IQ4_XS`, `NVFP4`, `Q8_0`, `Q5_0`, `IQ4_NL`, `Q2_K..Q6_K`, `IQ3_XXS`, `IQ3_S`, `BF16`, `F16`) verified on `qsc_gemv` and `qsc_gemm_imma` against `quant::gemv_ref`, including odd `K`-split boundary repacking (`K = 768 -> 384 + 384`).
   - `tp2_comm_parity_and_racecheck`: Tests both `PeerBarPush` and `HostMappedPush` inside captured multi-step CUDA Graphs (`M ∈ {1, 8, 64, 1024}`) + `tp2_vocab_reduce` (greedy, `--spec-margin`, and `temp=1.0` sampled) under **`compute-sanitizer --tool racecheck`** (`0` hazards) and verifies `STACK:0` (zero local-memory register spills) across all hot `sm_86` kernels (`cuobjdump --dump-resource-usage`).
2. **Synthetic End-to-End `TP=1 == TP=2 == CPU Oracle` Gates:**
   - Toy checkpoints for `Inkling` (HF & GGUF + DSpark), `Qwen4` (GDN + Sparse QSA + PLE + MTP), and `Flint` (SWA-513 + NoPE + sinks + NVFP4 MoE) must produce:
     - `100%` top-1 teacher-forced match (`max |Δlogit|` within int8 floor) between `TP=1`, `TP=2` (`HostMappedPush`), and CPU F32 oracle.
     - **Bit-exact** greedy token sequences between `speculative (DSpark/MTP)` and `plain (M=1)` at both `TP=1` and `TP=2` across partial-acceptance rollback rounds.

### 6.2 Real-Model Hardware Gates on `1× RTX 3090` (`TP=1`) & `2× RTX 3090` (`TP=2` PCIe)
For each milestone on this EPYC + RTX 3090 server, we benchmark against clean upstream `llama.cpp` built with `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86` (both single-GPU `-ngl 99 -fa 1` and 2-GPU `-sm row` / `-sm layer` tensor split):

1. **Accuracy & Long-Context Recall:**
   - Greedy fixture parity (`24/24` – `32/32` tokens vs `CPU`/`llama.cpp` reference; `5/5` realistic ~500-token prompts bit-exact between plain and speculative decode).
   - `README.md` perplexity (`pos = 0..1400` crossing SWA boundary) within `<= 0.03` PPL of `sm_120a` / `llama.cpp`.
   - Long-context Needle-in-a-Haystack (`PASS=true`):
     - `Inkling-2-Mini`: `128K` on `TP=1` (`< 21 GiB`), **`512K` (`520,000` tok) on `TP=2`** (`< 15 GiB/card`).
     - `Qwen4-35B-A3B`: `128K` (`125,000` tok) on both `TP=1` (`HostPread` PLE, `< 22 GiB`) and `TP=2` (`VramSharded` PLE, `< 17 GiB/card`), plus Turn-2 prefix-cache parity.
     - `Flint v1.1`: `32K` on `TP=1` (`< 23.3 GiB`), `128K` on `TP=2` (`< 13.5 GiB/card`), plus Turn-2 prefix-cache parity.
   - Live HTTP E2E check across `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, and `/v1/systemone`.
2. **Performance Metrics Recorded in `README.md`:**
   - Offline & HTTP streaming: `pp512`, `pp2048`, `pp16384`, `tg128` (plain & DSpark/MTP), 6-prompt `/v1/chat/completions` panel, Serve VRAM (`cuMemGetInfo`), and `TP=2` multi-slot (`--slots 64`) concurrent burst throughput vs. `llama.cpp` CUDA `sm_86`.

---

## 7. Implementation Sequencing

1. **Plan & Execute Milestone 1 (`Inkling-2-Mini` HF + GGUF on `sm_86`, `TP=1` & `TP=2`):**
   - Multi-arch `build.rs` (`sm_86` + `sm_120a`) + `runtime.rs` (`Sm86`, `HostMappedBuffer` portable, PCI bus IDs).
   - `tp.rs` + `tp_comm.cu` (`PeerBarPush` & `HostMappedPush` auto-tuner, lockstep graph workers, vocab-parallel reducer).
   - `sm_86` `InklingCuda` kernels (`NVFP4` `IMMA.16816`/`dp4a`, `MXFP8` `HMMA.16816`, load-time `BlockQ8` dense, `INT8` clipped KV, disable L2 prefetch on `<= 16 MB` L2).
   - `qsc_common.cuh` + `qsc_gemv.cu` + `qsc_gemm_imma.cu` + `InklingWeights::load_gguf_qsc` + `MtpRunner::load_dspark_gguf`.
   - `InklingCuda` `TP=2` sharding + CLI `--tp` / `--devices` + 1× and 2× RTX 3090 verification & benchmarks.
2. **Plan & Execute Milestone 2 (`Qwen4-35B-A3B` on `sm_86` + `sm_120a`, `TP=1` & `TP=2`):**
   - `qwen4_ops.cu` (recurrent & WY-chunked GDN, Sparse QSA `HMMA` + Lightning Indexer + radix top-512, HC, PLE) + `Qwen4Cuda` (`TP=1` & `TP=2`, MTP, prefix cache, `HostPread` & `VramSharded` PLE) + 1× and 2× RTX 3090 benchmarks.
3. **Plan & Execute Milestone 3 (`Flint v1.1` on `sm_86` + `sm_120a`, `TP=1` & `TP=2`):**
   - `flint_ops.cu` (SWA-513/NoPE `HMMA` FA2 & Split-K decode w/ learned `attn_sinks` + `Q8_0` KV) + `FlintCuda` (`NVFP4` `.scale` folding, host-mapped `token_embd`, prefix cache, `TP=1` & `TP=2`) + 1× and 2× RTX 3090 benchmarks.
4. **Plan & Execute Milestone 4 (`Qwen3.8-27B` `qwen35` wrap-up on shared GDN/GQA/`.qsc` kernels).**
