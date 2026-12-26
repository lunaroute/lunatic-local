# AMD Strix & Linux Vulkan UMA — NVMe MoE Expert Streaming Qualification & Optimizations

**Date:** 2026-12-22  
**Hardware:** AMD Ryzen AI 9 HX 370 w/ Radeon 890M (`1002:150e`, `gfx1150`, RDNA 3.5, 16 CUs, 60.43 GiB UMA, `36.29 GiB` RADV `DEVICE_LOCAL` UMA heap, `18.14 GiB` GTT heap, `52.43 GiB` TTM limit, `4095 MiB` storage-descriptor / `4.00 GiB` allocation cap), Mesa RADV `STRIX1` Vulkan `1.4.363`, Kingston OM8PGP4 PCIe Gen4 NVMe SSD (DRAM-less HMB) on LUKS dm-crypt + Btrfs.  
**Extends:** [Linux Vulkan MoE streaming design](2026-12-22-linux-vulkan-moe-streaming-design.md) and [AMD Strix RADV Vulkan study](2026-12-21-strix-rocm-vs-vulkan-and-rdna35-opt.md).

---

## 1. Summary

Qualifies automatic NVMe MoE expert streaming (`qwen4exp` and `qwen35moe`) on **AMD Strix Point (`1002:150e`)** and improves Linux integrated-Vulkan streaming across both `O_DIRECT` and buffered UMA paths:

1. **Native TTM Expert Storage + Pre-Faulted 4-Worker `O_DIRECT` Bounce Streaming on AMD RADV (`crates/vk/src/{device,expert_io}.rs`):** Eliminates `amdgpu` `AMDGPU_GEM_USERPTR` per-submit HMM validation overhead on multi-GiB pools (`1.63–2.27 tok/s → 19.25–24.76 tok/s`) while keeping **0 resident file-cache pages** (`fincore`-verified on Btrfs).
2. **Cgroup- & Pool-Aware `Qwen4` `PleTable` Sizing (`crates/model/src/{qwen4,qwen4_gpu}.rs`, `crates/model/src/moe_stream/linux.rs`):** Bounds `PleTable` RAM-tier selection and background `MADV_WILLNEED` prewarming by effective Linux available/cgroup RAM and planned MoE pool bytes, cutting two-shard `Qwen4` process `VmHWM` in a 10 GiB scope from **`9.95 GiB` to `1.42 GiB`**.
3. **First-Boot `.moe.qsc` Build Page-Cache Eviction & UMA Heap / Probe Alignment (`crates/sidecar/src/write.rs`, `crates/cli/src/{probe,catalog}.rs`):** Drops newly synced `.moe.qsc` bundle pages (`POSIX_FADV_DONTNEED`) before `LoadPlan::recheck`, handles small-BIOS-carveout UMA heaps, fixes `ne > 256` `PF_OP_MOE_SORT_TILES` in `qwen4_pf_ops.comp`, and aligns `probe` with RADV's `36.29 GiB` UMA heap.
4. **General Linux Vulkan Streaming Pipeline Improvements (`crates/vk/src/{expert_io,pipe}.rs`, `crates/model/src/{moe_stream,qwen4_gpu,qwen35_gpu}.rs`, `crates/moe-cache/src/probe_io.rs`):**
   - 4-worker async priority reader pool for **buffered** Linux UMA loads as well (`async buffered bundle, four readers`: `16.08 / 21.07 tok/s` at `--moe-cache-mb 2048` on `Qwen4`).
   - Pipelined `M > 1` deduplicated speculative verification (`prepare_verify_dedup_pipelined` + `SplitHitMiss`) on `Qwen4Gpu` (**`41.96 tok/s`** OpenAI `"prediction"` `BurstEdit` inside a 10 GiB zero-swap scope — `1.56×` faster than 20 GiB 100%-resident plain `M = 1` decode).
   - Coalesced single-batch urgent demand submissions + post-loop `Condvar::notify` convoy fix.
   - `AllHit` CPU lookahead resolution overlapped with next-layer GPU execution.
   - Bounded `140 µs` `get_fence_status` micro-poll before kernel `vkWaitForFences` futex sleep on sub-millisecond layer bridges, plus mid-file uncached `NvmeProbe`.

---

## 2. Key Hardware & Kernel Findings on AMD Strix

### 2.1 `AMDGPU_GEM_USERPTR` (`VK_EXT_external_memory_host`) Multi-GiB `vkQueueSubmit` Collapse

On Radeon 890M (`RADV STRIX1`), `VK_EXT_external_memory_host` imports anonymous `mmap` allocations into `heap[0]` (`HOST_VISIBLE | HOST_COHERENT | HOST_CACHED`, `min_import_align = 4096`) and achieves `46.37 GB/s` strided `IQ4_XS` GEMV bandwidth (`97%` of native `DEVICE_LOCAL` USWC `47.83 GB/s`), with `VK_EXT_memory_budget` accurately deducting pinned GTT userptr pages from `heap[1].heap_budget` even past `heap[0]`'s nominal `18.14 GiB` (`24.50 GiB` across 7 buffers tested).

However, in Linux `drivers/gpu/drm/amd/amdgpu/amdgpu_cs.c`, every `vkQueueSubmit` referencing `AMDGPU_GEM_USERPTR` buffer objects validates HMM `mmu_interval_notifier` ranges across all pinned userptr pages in the submission's BO list. Because streamed MoE decode submits 41–80 command buffers per token, `amdgpu_cs_ioctl` CPU time scales linearly with imported pool size (`~48 ms / GiB / token`):

| Pool Size (`Qwen3.6-35B-A3B` / `Qwen4-35B-A3B`) | MoE Hit Rate | `VK_EXT_external_memory_host` (`userptr`) | Native Leased TTM + 4× `O_DIRECT` Bounce | Speedup |
|---|---:|---:|---:|---:|
| `512 MiB` (`5 GiB` scope, `Qwen3.6`) | `32.0%` | `8.05 / 8.21 tok/s` | **`10.04 / 10.32 tok/s`** | **`1.26×`** |
| `5,645 MiB` (`10 GiB` `auto`, `Qwen4`) | `75.7%` | `2.17 / 2.74 tok/s` | **`16.32 / 22.48 tok/s`** | **`8.20×`** |
| `6,604 MiB` (`10 GiB` `auto`, `Qwen3.6`) | `83.0%` | `1.91 / 2.27 tok/s` | **`19.25 / 23.99 tok/s`** | **`10.57×`** |
| `8,190 MiB` (`15 GiB` scope, `Qwen3.6`) | `86.4%` | `1.63 / 1.99 tok/s` | **`19.78 / 24.76 tok/s`** | **`12.44×`** |

**Solution (`Gpu::alloc_expert_storage` + `DirectBounce`):** On `vendor_id == 0x1002`, expert pools and prefill staging buffers use `Arc<HostImport>`-leased native `vkAllocateMemory` (`DEVICE_LOCAL | HOST_VISIBLE` USWC TTM BOs, `vk_mapped = true`), keeping `amdgpu_cs_ioctl` O(1) (~5 µs) at any pool size. Because DRM/TTM mappings are `VM_PFNMAP` (`O_DIRECT` cannot pin them directly via `get_user_pages_fast`), each of the 4 persistent `moe-bundle-*` workers reads `O_DIRECT` into a reusable 16 KiB-aligned `4 MiB` anonymous bounce buffer and copies from Zen 5 L2/L3 cache into the write-combined TTM slot (`~21 µs` for an `864 KiB` expert bundle, hidden across 4 cores in parallel with GPU compute). Intel ANV (`0x8086`) retains zero-copy `alloc_imported_expert`.

### 2.2 Btrfs `O_DIRECT` Silent Buffered Fallback on Unfaulted Anonymous Buffers

During `cold_bundle_import` verification on Btrfs (`FS_NOCOMP_FL`), reading `O_DIRECT` into a freshly `mmap(MAP_PRIVATE | MAP_ANONYMOUS)` bounce buffer populated `24 / 32` file-cache pages on the first batch because untouched anonymous pages lack writable PTEs, causing `get_user_pages_fast(..., FOLL_WRITE)` inside `btrfs_direct_IO` to return `-EFAULT` and silently fall back to `btrfs_buffered_read`. Pre-faulting writable PTEs once (`write_bytes(..., 0, 4 MiB)`) when a worker initializes its `DirectBounce` buffer restored **`0` resident pages** (`fincore -nro PAGES == 0`) from the very first `O_DIRECT` read.

### 2.3 Two-Shard `Qwen4` `PleTable` Cgroup Storm on 64–128 GiB Hosts

`PleTable::open_for_trunk` previously queried physical host RAM (`sysconf(_SC_PHYS_PAGES)` = `60.43 GiB`) and only counted `.moe.qsc`'s `~2.0 GiB` pinned trunk (`sc.tensors()`), ignoring both cgroup v2 `memory.max` / `MemAvailable` and the multi-GiB streamed expert pool. On a 64 GiB Strix host inside a 10 GiB cgroup scope, `can_prewarm` evaluated `true`, spawning four `lunatic-ple-warm-*` threads that faulted all `10.73 GiB` of shard-2 PLE into the 10 GiB cgroup (`VmHWM = 9.95 GiB`). Bounding `PleTable` by `effective_host_ram_bytes()` and adding planned MoE pool + stage bytes switches tight scopes automatically to `168 MiB` `pread` mode (`VmHWM = 1.42 GiB`).

### 2.4 Negative Experiments Excluded

- **6–8 `O_DIRECT` bundle workers vs. 4 workers:** On the DRAM-less Kingston OM8PGP4 NVMe + LUKS dm-crypt stack, 8 `O_DIRECT` threads regressed `1.5–3.0 MiB` bundle throughput (`3.48 → 2.77 GB/s` at `1.5 MiB`, `3.12 → 2.38 GB/s` at `3.0 MiB`), and 6 workers slightly lowered `10G AUTO` warm decode vs. 4 workers. Retained `BUNDLE_WORKERS = 4`.
- **Disabling cross-layer lookahead at `< 15%` residency or on 4-stream HC `Qwen4`:** A/B testing `ratio < 0.15` lookahead suppression and `QWEN4_MOE_LOOKAHEAD=0` at `512 MiB` dropped cumulative MoE hit rate from `32.0% → 24.9%` on `Qwen3.6` (`10.18 → 8.54 tok/s`) and `35.1% → 30.8%` on `Qwen4` (`8.41 → 7.63 tok/s`), proving lookahead prefetches score net-positive cache hits on both architectures even at `512 MiB`. Retained active lookahead on both engines, overlapped with GPU execution on `AllHit` layers.

---

## 3. Reproducible Benchmark Results on Strix Point (`Radeon 890M`)

**Protocol:** Fresh `systemd-run --user --scope -p MemoryMax=<LIMIT> -p MemorySwapMax=0` per server, `--ctx 1024 --slots 1 --no-draft --no-mmproj --no-moe-profile`, cold `.moe-benchmark` `POSIX_FADV_DONTNEED` across GGUF shards and `.moe.qsc`, greedy (`temperature: 0`, `reasoning_effort: "none"`), Paris / Tokyo / 32-token Sky initial + repeat sequence. Every run matched the 100%-resident `.qsc` greedy completions and token counts (`[7, 7, 32, 7, 7, 32]`; resident warm decode: **`29.03 tok/s`** `Qwen3.6-35B-A3B-UD-IQ4_XS`, **`26.96 tok/s`** `Qwen4-35B-A3B-UD-IQ4_XS`) with `0` scope swap and `0` OOM.

| Scope & Model | Variant | Initial TTFT | Initial Decode | Repeat Decode | Hit % | Cgroup Peak | `VmHWM` | Resident GTT | Host NVMe Read |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **5 GiB / `512 MiB`** `Qwen3.6` | Baseline buffered (`90e7cd0`) | 2,434 ms | 6.58 tok/s | 6.24 tok/s | 31.5% | 5.00 GiB | 0.65 GiB | 1.42 GiB | 37.09 GiB |
| **5 GiB / `512 MiB`** `Qwen3.6` | **TTM + 4× `O_DIRECT` (`v3`)** | **1,549 ms** | **10.04 tok/s** | **10.32 tok/s** | 32.0% | **2.75 GiB** | 0.65 GiB | 1.42 GiB | 55.83 GiB |
| **5 GiB / `512 MiB`** `Qwen3.6` | Compact GGUF (`LUNATIC_MOE_DIRECT_GGUF=1`) | **1,470 ms** | **11.33 tok/s** | **14.80 tok/s** | 31.5% | 5.00 GiB | 0.65 GiB | 1.42 GiB | 30.69 GiB |
| **6 GiB / `512 MiB`** `Qwen4` (2-shard) | Baseline buffered (`90e7cd0`) | 2,387 ms | 7.19 tok/s | 7.73 tok/s | 34.3% | 6.00 GiB | 5.98 GiB | 1.62 GiB | 36.13 GiB |
| **6 GiB / `512 MiB`** `Qwen4` (2-shard) | **TTM + 4× `O_DIRECT` (`v3`)** | **1,407 ms** | **8.32 tok/s** | **8.31–8.44 tok/s** | 35.2% | **3.19 GiB** | **1.42 GiB** | 1.62 GiB | 49.40 GiB |
| **6 GiB / `512 MiB`** `Qwen4` (2-shard) | Compact GGUF (`LUNATIC_MOE_DIRECT_GGUF=1`) | **1,317 ms** | **11.04 tok/s** | **11.76 tok/s** | 34.4% | 6.00 GiB | **1.42 GiB** | 1.62 GiB | 26.07 GiB |
| **10 GiB / `auto`** `Qwen3.6` (`6,604 MiB` / 3g) | Baseline buffered (`90e7cd0`) | 939 ms | 15.93 tok/s | 25.90 tok/s | 82.9% | 10.00 GiB | 0.65 GiB | 7.38 GiB | 13.05 GiB |
| **10 GiB / `auto`** `Qwen3.6` (`6,604 MiB` / 3g) | **TTM + 4× `O_DIRECT` (`v3`)** | **837 ms** | **19.25 tok/s** | **23.99 tok/s** | 83.0% | **2.73 GiB** | 0.65 GiB | 7.38 GiB | 20.75 GiB |
| **10 GiB / `auto`** `Qwen3.6` (`6,605 MiB` / 3g) | Compact GGUF (`LUNATIC_MOE_DIRECT_GGUF=1`) | **692 ms** | **19.68 tok/s** | **26.47 tok/s** | 83.0% | 10.00 GiB | 0.65 GiB | 7.38 GiB | 13.00 GiB |
| **10 GiB / `auto`** `Qwen4` (`5,645 MiB` / 2g) | Baseline buffered (`90e7cd0`) | 925 ms | 11.51 tok/s | 20.26 tok/s | 75.4% | 10.00 GiB | 9.95 GiB | 6.65 GiB | 25.88 GiB |
| **10 GiB / `auto`** `Qwen4` (`5,645 MiB` / 2g) | **TTM + 4× `O_DIRECT` (`v3`)** | 942 ms | **16.32 tok/s** | **22.48 tok/s** | 75.7% | **3.19 GiB** | **1.42 GiB** | 6.64 GiB | **23.14 GiB** |
| **10 GiB / `auto`** `Qwen4` (`5,645 MiB` / 2g) | Compact GGUF (`LUNATIC_MOE_DIRECT_GGUF=1`) | **577 ms** | **17.12 tok/s** | **24.01 tok/s** | 75.5% | 10.00 GiB | **1.42 GiB** | 6.64 GiB | **13.64 GiB** |
| **15 GiB / `8,192 MiB`** `Qwen3.6` (3g) | **TTM + 4× `O_DIRECT`** | **758 ms** | **19.78 tok/s** | **24.76 tok/s** | 86.4% | **2.74 GiB** | 0.65 GiB | 8.93 GiB | 19.88 GiB |
| **15 GiB / `8,192 MiB`** `Qwen4` (3g) | **TTM + 4× `O_DIRECT`** | **801 ms** | **17.18 tok/s** | **23.50 tok/s** | 81.5% | **3.19 GiB** | **1.42 GiB** | 9.13 GiB | 21.89 GiB |
| **Unconstrained host / `2,048 MiB`** `Qwen4` | **Async buffered (`4×` readers)** | **638 ms** | **16.08 tok/s** | **21.07 tok/s** | 56.0% | — | 1.42 GiB | 3.12 GiB | **11.32 GiB** |
| **10 GiB / `auto` `BurstEdit`** `Qwen4` (`M=8`) | **TTM + 4× `O_DIRECT` + pipelined verify** | 4,029 ms | **`41.96 tok/s`** | — | 50.5% | ~3.2 GiB | 1.42 GiB | 6.64 GiB | 27.93 GiB |

### First-Boot Sidecar Construction (`MemoryMax=10G`, `MemorySwapMax=0`)
- `Qwen3.6-35B-A3B-UD-IQ4_XS`: **`3.82 s`** (`1.88 GiB` compact `.moe.qsc`) vs **`70.37 s`** (`16.01 GiB` bundled `.moe.qsc`).
- `Qwen4-35B-A3B-UD-IQ4_XS`: **`7.22 s`** (`2.01 GiB` compact `.moe.qsc`) vs **`88.22 s`** (`18.78 GiB` bundled `.moe.qsc`).

---

## Addendum: direct-IO gate widened to all AMD integrated Vulkan

The TTM expert storage (`Gpu::alloc_expert_storage`, `vendor_id == 0x1002`) and the four `O_DIRECT` bounce readers are vendor-generic, not specific to Strix Point. `supports_direct_bundle_io` now accepts any AMD device (`vendor_id == 0x1002`) alongside Intel Arc B390 (`8086:b082`), with callers still requiring `Gpu::is_integrated()`. This enables automatic `O_DIRECT` bundle streaming on Strix Halo (`1002:1586`) and other integrated AMD RDNA APUs; only Strix Point (Radeon 890M) is benchmarked above, and any `O_DIRECT` open failure still falls back to async buffered reads.
