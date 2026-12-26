# Qwen4 CUDA UVA Host-RAM KV Cache Design

**Date:** 2026-12-26
**Branch / Worktree:** `feat/qwen4-uva-kv` (`.worktrees/feat-qwen4-uva-kv`)
**Status:** Approved

## 1. Intent & Why

Qwen4-35B-A3B has 30 `O(1)` GDN linear-attention layers and only 10 QSA sparse-attention layers (`n_kv = 2`, `head_dim = 256`, top-512 4-token blocks = 2,048 attended tokens per layer). Per decode step, QSA touches at most ~20–22 MiB of KV regardless of total context length, while its block-compressed indexer pool (`idx_k_pool`) is only 325 MiB/1M (8-bit in HF `qwen4_runner.rs`) or 640–704 MiB/1M (FP16 in GGUF `qwen4.rs`).

Today, both CUDA Qwen4 engines preallocate full per-slot K/V caches in device VRAM (`DeviceBuffer`). This caps:
- **Multi-slot continuous batching** in `qwen4_runner.rs` (`--slots 16..64` on RTX 5090 32 GB and RTX PRO 6000 96 GB gets clamped to `--ctx 4096` even with 128–512 GB host RAM available).
- **Long single-slot context** on 16–32 GB cards (1× RTX 5060 Ti 16 GB with GGUF `qwen4.rs` caps at ~64K; 1× RTX 5090 32 GB caps below 1M on HF NVFP4 / larger GGUFs).

Because neither `crates/cuda/cu/qwen4_qsa.cu` nor `crates/cuda/cu/qwen4_ops.cu` uses `cp.async` or TMA on K/V buffers (only plain global stores and `__ldg` loads), storing K/V/scales in `HostMappedBuffer` (`CU_MEMHOSTALLOC_DEVICEMAP | CU_MEMHOSTALLOC_PORTABLE`) lets the GPU read and write cold KV directly over PCIe via UVA pointers **inside existing single-launch CUDA Graphs with zero CPU syncs and zero quality loss**.

## 2. Goals, Non-Goals, and Anti-Goals

**Goals:**
- Support UVA host-RAM KV in **both** CUDA Qwen4 engines:
  - `crates/cuda/src/qwen4_runner.rs` (HF NVFP4/FP8, FP8/BF16 KV, `--slots 1..64`, TP=1/2)
  - `crates/cuda/src/qwen4.rs` (GGUF `.qsc`, Q8_0/FP16 KV, MTP + DFlash-2, TP=1/2/4, PP×TP)
- **Zero regression when KV fits in VRAM:** `HostKvMode::Auto` (default) uses `DeviceBuffer` whenever requested `n_slots × ctx` fits in available VRAM, and automatically spills K/V/scales to `HostMappedBuffer` only on discrete GPUs (`!dev.is_integrated()`) when VRAM is insufficient and host budget allows.
- Keep `idx_k_pool` / `d_idx_pool`, GDN states, PLE history, and DFlash-2 rings in VRAM so indexer scoring and recurrence stay at full VRAM bandwidth.
- Bit-exact logit parity between `--host-kv` (UVA host RAM) and `--no-host-kv` (device VRAM) on synthetic and real checkpoints (greedy `M=1`, MTP, DFlash-2, batched `--slots`, and `clone_slot`).
- Explicit control via `--host-kv` / `--no-host-kv` CLI flags and `LUNATIC_HOST_KV=auto|1|0`, `LUNATIC_HOST_KV_MB=<MiB>` env vars.
- Measure and document real benchmarks on rented **RTX 5060 Ti**, **RTX 5090**, and **RTX PRO 6000** (`vastai`), with an empirical gate for optional Phase 2 (write-through VRAM hot ring).

**Non-Goals:**
- NVMe L4 KV paging (deferred; discrete CUDA hosts have abundant DRAM and NVMe requires CPU syncs that break CUDA Graphs).
- HKV DC-Box bounds, learned admission gates, stale 16-step indexer skipping, or MLA.
- Metal / Vulkan (Strix / Intel Arc) changes in this branch.
- RTX 3090 (`sm_86`) hardware testing/tuning (handled in a follow-up once Blackwell is verified; `qwen4.rs` changes will remain `sm_86`-compatible).

**Anti-Goals:**
- Never break single-launch `GraphExec` CUDA Graph capture for decode or speculative verify.
- Never auto-spill KV to `HostMappedBuffer` on integrated UMA SoCs (`GB10` DGX Spark / `N1X`), where `cuMemHostAlloc` pins the same physical memory.
- Never silently desynchronize `(use_host_kv, slot_ctx_cap)` across TP or PP ranks.
- Never OOM-kill the Linux host by allocating unbounded pinned RAM without checking `MemTotal`, `MemAvailable`, and cgroup headroom.

## 3. Approaches Considered

1. **CPU-staged host KV gather (`cudaMemcpyAsync` per layer after `idx_sel`)** — Rejected: forces 10 GPU→CPU→GPU syncs per decode token, shatters single-launch CUDA Graphs, and adds severe latency on 3.8–5 ms Blackwell decode steps.
2. **Pure UVA `HostMappedBuffer` with auto-spill (Chosen for Phase 1)** — Keep `idx_k_pool` in VRAM; allocate `k_cache`/`v_cache`/`kv_scales` (`qwen4_runner.rs`) and `d_kv_cache`/`d_mtp_kv_cache` (`qwen4.rs`) via `KvBuf::Host(HostMappedBuffer)` when VRAM cannot fit the requested `n_slots × ctx` (or when forced). Zero kernel changes needed for Phase 1, zero CUDA Graph breaks, zero CPU syncs, ~150–250 lines per engine, bit-exact parity.
3. **Hybrid write-through VRAM hot ring + UVA cold host KV (Conditional Phase 2)** — Keep a fixed-size VRAM ring of the most recent `W` tokens per slot alongside full host-mapped KV (`kv_pos >= hot_floor ? vram_hot[kv_pos & mask] : host_kv[kv_pos]`). Still zero graph breaks and zero eviction copies, but adds kernel branching in `qwen4_qsa.cu` / `qwen4_ops.cu`. Triggered only if Phase 1 profiling on 5060 Ti / 5090 / PRO 6000 shows >15% single-slot or >25% multi-slot decode regression from PCIe traffic.

## 4. Architecture & Key Decisions

- **Shared primitives in `crates/cuda/src/runtime.rs`:**
  - `HostKvMode { Auto, ForceOn, ForceOff }` parsed from `LUNATIC_HOST_KV` (`auto|1|true|on|0|false|off`).
  - `KvBuf { Device(DeviceBuffer), Host(HostMappedBuffer) }` with `.ptr()`, `.len()`, `.is_host()`, `.zero()`, and `KvBuf::alloc(ctx, len, use_host)`. Uses `HostMappedBuffer::alloc_zeroed` (`DEVICEMAP | PORTABLE`, **not** write-combined, so PCIe snooping/CPU LLC and host copies stay fast).
  - `host_kv_budget_bytes_net(world_size, already_pinned_bytes)` + pure `compute_host_kv_budget_from_envelope(envelope, explicit_mb, world_size, already_pinned_bytes)`: reads `LUNATIC_HOST_KV_MB` if set, else uses `envelope.saturating_sub(reserve)` where `reserve = (envelope / 4).max(4 GiB)` and caps default at `envelope / 2`, subtracting `already_pinned_bytes` before dividing by `world_size`.
- **HF runner (`crates/cuda/src/qwen4_runner.rs`):**
  - Pure planner `plan_hf_kv_tier(...) -> Result<HfKvPlan { use_host_kv, slot_ctx_cap, kv_bytes_per_rank }>` invoked once before rank allocation (shared across rank 0 and rank 1 in `open_tp2` using `min(free0, free1)` after weights so both ranks always agree).
  - `QsaSlotBufs::{k_cache, v_cache, kv_scales}` become `KvBuf`; `idx_k_tail` and `idx_k_pool_and_sc` remain `DeviceBuffer`.
  - `clone_slot` uses `copy_uva_async` for `k_cache`, `v_cache`, `kv_scales`.
  - Exposes `host_kv_enabled() -> bool` and `host_kv_bytes() -> usize`; `vram_used_bytes()` continues to measure real device VRAM only.
- **GGUF runner (`crates/cuda/src/qwen4.rs`):**
  - Pure planner `plan_gguf_kv_tier(...) -> Result<bool>` invoked once per cluster (`open_on_device`, `open_tp2`, `open_tp4`, `open_pp_tp`) using `min_free_vram` across participating devices and shared `per_rank_host_kv_budget`, so all TP/PP ranks agree.
  - `d_kv_cache` and `d_mtp_kv_cache` become `KvBuf`; `d_idx_raw` and `d_idx_pool` remain `DeviceBuffer`.
  - Remaining host budget after `host_kv_bytes` feeds `host_prefix_cache_budget_bytes_net` so live host KV and `Q4HostKvBank` never double-spend host RAM.
  - `sync_host_kv_bank` already uses `copy_uva_async`; verify all other copies/resets work with `KvBuf`.
  - Exposes `host_kv_enabled() -> bool` and `host_kv_bytes() -> usize`.
- **CLI / Serve / Perf plumbing:**
  - `CudaOpts::host_kv_mode: HostKvMode` (`crates/cuda/src/runner.rs`), `--host-kv` / `--no-host-kv` on `serve`, `perf_qwen4_cuda`, and `perf_qwen4`, and startup log telemetry showing `host_kv=true (X.XX GiB pinned)` when active.

## 5. Verification & Benchmark Plan

- **Unit tests (no Blackwell GPU needed):** budget envelope math, `HostKvMode` parsing, `plan_hf_kv_tier` and `plan_gguf_kv_tier` (VRAM fit, auto-spill, integrated UMA guard, TP rank agreement, host budget clamping / OOM error, prefix-cache budget subtraction).
- **GPU parity tests (`--ignored` / real hardware on rented `vastai` instances):**
  - `qwen4_runner` (HF NVFP4): `--host-kv` vs `--no-host-kv` bit-exact parity for `M=1` greedy, DFlash-2 verify, `clone_slot`, and multi-slot batching (`--slots 4..64`).
  - `qwen4` (GGUF): `--host-kv` vs `--no-host-kv` bit-exact parity for `M=1` greedy, MTP, DFlash-2, and prefix cache bank sync.
- **Hardware benchmark matrix (rented via `vastai`, labeled & destroyed after runs):**
  - **RTX 5060 Ti 16 GB (1× GGUF `UD-IQ2_M`/`UD-IQ3_XXS`, 2× HF NVFP4 TP=2):** 32K/64K A/B (`--host-kv` vs `--no-host-kv`), 256K–1M NIAH + decode.
  - **RTX 5090 32 GB (1× HF NVFP4 + GGUF):** 32K/64K A/B, 256K–1M single-slot NIAH, `--slots 16/32/64` at `--ctx 32768..65536`.
  - **RTX PRO 6000 96 GB (1× HF NVFP4):** 32K/128K A/B, `--slots 64` at `--ctx 65536..131072` (with GPU-resident 20.5B PLE!), 1M single-slot.
- **Phase 2 decision gate:** Evaluate measured A/B deltas; add write-through VRAM hot ring only if PCIe decode overhead exceeds the >15% single-slot / >25% multi-slot threshold.
