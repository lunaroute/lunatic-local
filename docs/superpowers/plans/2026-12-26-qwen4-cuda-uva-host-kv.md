# Qwen4 CUDA UVA Host-RAM KV Cache Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add automatic and explicit UVA host-RAM KV (`HostMappedBuffer`) to both CUDA Qwen4 engines (`qwen4_runner.rs` HF NVFP4/FP8 and `qwen4.rs` GGUF), verify bit-exact parity inside existing single-launch CUDA Graphs, and benchmark on rented RTX 5060 Ti, RTX 5090, and RTX PRO 6000 GPUs.

**Architecture:** Keep `idx_k_pool`/`d_idx_pool`, GDN states, PLE history, and DFlash-2 rings in device VRAM while allocating `k_cache`/`v_cache`/`kv_scales` (`qwen4_runner.rs`) and `d_kv_cache`/`d_mtp_kv_cache` (`qwen4.rs`) through a shared `KvBuf` enum (`Device(DeviceBuffer)` | `Host(HostMappedBuffer)`). Because neither `qwen4_qsa.cu` nor `qwen4_ops.cu` uses `cp.async`/TMA on K/V buffers, GPU kernels read and write UVA pointers directly over PCIe with zero CPU syncs and zero CUDA Graph breaks; a pure per-cluster planner ensures identical `(use_host_kv, ctx)` decisions across TP/PP ranks and zero regression whenever KV fits in VRAM.

**Tech Stack:** Rust (`cuda`, `serve`, `cli` workspace crates), CUDA driver API (`cuMemHostAlloc` with `CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`, `cuMemcpyAsync` via `copy_uva_async`), `vastai` CLI for Blackwell hardware verification.

**Spec:** `docs/superpowers/specs/2026-12-26-qwen4-cuda-uva-host-kv-design.md`

## Global Constraints

- Worktree / branch: `.worktrees/feat-qwen4-uva-kv` on branch `feat/qwen4-uva-kv`.
- Zero regression when KV fits in VRAM (`HostKvMode::Auto` stays on `DeviceBuffer`).
- Never break single-launch `GraphExec` CUDA Graph capture for decode or speculative verify.
- Never auto-spill KV to `HostMappedBuffer` on integrated UMA GPUs (`dev.is_integrated() == true`).
- Keep `0` `ptxas` stack spills if any `.cu` file is modified (Phase 1 requires zero `.cu` changes).
- All `vastai` test instances must be clearly labeled (`q4-uvakv-*`), leave existing instances untouched, and be destroyed when done.
- Remain `sm_86`-compatible in `qwen4.rs` (`CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`).

## Review Focus

- **Integrated UMA guard (`GB10` / `N1X`):** `HostKvMode::Auto` must never spill to `HostMappedBuffer` when `is_integrated == true`, while explicit `HostKvMode::ForceOn` is still honored if host budget fits (pinned in Tasks 1, 2, 3).
- **TP=2 asymmetric free VRAM (Rank 0 loads ~950 MiB DFlash2, Rank 1 does not):** `open_tp2` must plan `(use_host_kv, slot_ctx_cap)` once using `min(free0, free1)` so both ranks agree identically (pinned in Tasks 2, 3).
- **Tight/cgroup-capped host RAM:** Default host KV budget reserves `max(4 GiB, envelope / 4)` and caps at `envelope / 2`; `qwen4_runner` clamps `slot_ctx_cap` cleanly (erroring if forced and `< 1024` tokens fit) and `qwen4` returns a clear `anyhow::Error` naming needed vs available bytes rather than triggering Linux OOM-kill (pinned in Tasks 1, 2, 3).
- **Host RAM double-spending between live host KV and `Q4HostKvBank` prefix banks (`qwen4.rs`):** Subtract live `host_kv_bytes` from the host budget passed to `host_prefix_cache_budget_bytes_net` so both pinned pools never exceed host headroom (pinned in Task 3).
- **Conflicting flags and UVA `clone_slot`:** Passing both `--host-kv` and `--no-host-kv` fails cleanly at CLI/proxy validation; `clone_slot` in `qwen4_runner.rs` uses `copy_uva_async` instead of `copy_dtod_async` for K/V/scales (pinned in Tasks 2, 4).

## File Structure

- `crates/cuda/src/runtime.rs`: `HostKvMode`, `KvBuf`, `host_kv_budget_bytes_net`, `compute_host_kv_budget_from_envelope`.
- `crates/cuda/src/runner.rs`: `CudaOpts::host_kv_mode` field initialized from `HostKvMode::from_env()`.
- `crates/cuda/src/qwen4_runner.rs`: `HfKvPlan`, pure `plan_hf_kv_tier`, `QsaSlotBufs` using `KvBuf`, shared TP=2 planning in `open_tp2`, `clone_slot` using `copy_uva_async`, `host_kv_enabled()` / `host_kv_bytes()`.
- `crates/cuda/src/qwen4.rs`: pure `plan_gguf_kv_tier`, `d_kv_cache` / `d_mtp_kv_cache` using `KvBuf`, shared cluster VRAM/host planning across `open_on_device` / `open_tp2` / `open_tp4` / `open_pp_tp`, prefix-cache host budget subtraction, `host_kv_enabled()` / `host_kv_bytes()`.
- `crates/cuda/src/engine.rs`: forward `host_kv_enabled()` / `host_kv_bytes()` on `Tp2Qwen4Hf`, `Tp2Qwen4`, `PpTpQwen4`, and `CudaEngine`.
- `crates/cuda/tests/qwen4_uva_kv_parity.rs`: GPU parity tests (`--ignored`) verifying bit-exact `--host-kv` vs `--no-host-kv` across HF (`M=1`, DFlash-2, `clone_slot`, multi-slot) and GGUF (`M=1`, MTP, DFlash-2, prefix cache bank sync).
- `crates/cli/src/main.rs`, `crates/cli/src/proxy/config.rs`, `crates/serve/src/lib.rs`, `crates/cli/src/bin/perf_qwen4_cuda.rs`, `crates/cli/src/bin/perf_qwen4.rs`: `--host-kv` / `--no-host-kv` CLI parsing, mutual-exclusion check, proxy whitelist, startup/benchmark telemetry, and multi-slot bench mode in `perf_qwen4_cuda`.
- `recipes/qwen4-35b-a3b/qwen4-35b-a3b-{rtx5060ti,rtx5090,rtxpro6000}.md`: measured UVA host-RAM KV benchmark tables.

---

### Task 1: Shared Host-KV Primitives & Budget Math

**Files:**
- Modify: `crates/cuda/src/runtime.rs`
- Modify: `crates/cuda/src/runner.rs`

**Interfaces:**
- Consumes: existing `DeviceBuffer`, `HostMappedBuffer`, `read_linux_mem_total_bytes`, `read_linux_mem_available_bytes`, `read_cgroup_mem_headroom_bytes` in `crates/cuda/src/runtime.rs`.
- Produces:
  - `pub enum HostKvMode { Auto, ForceOn, ForceOff }` with `HostKvMode::from_env() -> Self` and `HostKvMode::parse(raw: &str) -> Option<Self>`
  - `pub enum KvBuf { Device(DeviceBuffer), Host(HostMappedBuffer) }` with `alloc(ctx: &Context, len: usize, use_host: bool) -> Result<Self>`, `ptr(&self) -> u64`, `len(&self) -> usize`, `is_host(&self) -> bool`, `zero(&mut self) -> Result<()>`
  - `pub fn host_kv_budget_bytes_net(world_size: usize, already_pinned_bytes: usize) -> usize`
  - `pub(crate) fn compute_host_kv_budget_from_envelope(envelope: Option<usize>, explicit_mb: Option<usize>, world_size: usize, already_pinned_bytes: usize) -> usize`
  - `CudaOpts::host_kv_mode: HostKvMode` in `crates/cuda/src/runner.rs`

- [ ] **Step 1: Write failing unit tests in `crates/cuda/src/runtime.rs`**

Add unit tests under `mod tests` in `crates/cuda/src/runtime.rs`:
```rust
#[test]
fn host_kv_mode_parses_aliases_and_defaults_auto() {
    assert_eq!(HostKvMode::parse("auto"), Some(HostKvMode::Auto));
    assert_eq!(HostKvMode::parse("1"), Some(HostKvMode::ForceOn));
    assert_eq!(HostKvMode::parse("true"), Some(HostKvMode::ForceOn));
    assert_eq!(HostKvMode::parse("ON"), Some(HostKvMode::ForceOn));
    assert_eq!(HostKvMode::parse("0"), Some(HostKvMode::ForceOff));
    assert_eq!(HostKvMode::parse("false"), Some(HostKvMode::ForceOff));
    assert_eq!(HostKvMode::parse("off"), Some(HostKvMode::ForceOff));
    assert_eq!(HostKvMode::parse("invalid"), None);
}

#[test]
fn host_kv_budget_reserves_os_headroom_and_divides_across_ranks() {
    const GIB: usize = 1usize << 30;
    // 128 GiB host -> default cap = envelope / 2 = 64 GiB (leaves 64 GiB >= max(4 GiB, 32 GiB))
    assert_eq!(
        compute_host_kv_budget_from_envelope(Some(128 * GIB), None, 1, 0),
        64 * GIB
    );
    // 64 GiB host, TP=2, 4 GiB already pinned -> (32 - 4) / 2 = 14 GiB per rank
    assert_eq!(
        compute_host_kv_budget_from_envelope(Some(64 * GIB), None, 2, 4 * GIB),
        14 * GIB
    );
    // Tight 6 GiB cgroup -> reserve 4 GiB -> only 2 GiB usable (below envelope/2 = 3 GiB)
    assert_eq!(
        compute_host_kv_budget_from_envelope(Some(6 * GIB), None, 1, 0),
        2 * GIB
    );
    // Very tight 3 GiB container -> 0 usable
    assert_eq!(
        compute_host_kv_budget_from_envelope(Some(3 * GIB), None, 1, 0),
        0
    );
    // Explicit LUNATIC_HOST_KV_MB overrides default cap and divides across ranks
    assert_eq!(
        compute_host_kv_budget_from_envelope(Some(128 * GIB), Some(40_960), 2, 0),
        20_480 << 20
    );
    assert_eq!(
        compute_host_kv_budget_from_envelope(Some(128 * GIB), Some(0), 1, 0),
        0
    );
}
```

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --locked --no-default-features --features cuda -p cuda --lib host_kv_`
Expected: compile error (`HostKvMode` and `compute_host_kv_budget_from_envelope` not found).

- [ ] **Step 3: Implement `HostKvMode`, `KvBuf`, host KV budget helpers, and `CudaOpts::host_kv_mode`**

- In `crates/cuda/src/runtime.rs`:
  - Define `HostKvMode` (`Default` = `Auto`), `parse(&str) -> Option<Self>`, `from_env() -> Self` reading `LUNATIC_HOST_KV`.
  - Define `compute_host_kv_budget_from_envelope(envelope, explicit_mb, world_size, already_pinned_bytes)`:
    - If `explicit_mb` is `Some(mb)`, return `(mb << 20) / world_size.max(1)` (matching `compute_host_prefix_cache_budget_from_envelope`: explicit MiB override sizes the pool directly).
    - Otherwise, when `envelope` is `Some(e)` with `e > 0`, compute `reserve = (e / 4).max(4usize << 30)`, `proc_budget = e.saturating_sub(reserve).min(e / 2)`, return `proc_budget.saturating_sub(already_pinned_bytes) / world_size.max(1)`; if `envelope` is `None` or `0`, return `0`.
  - Define `host_kv_budget_bytes_net(world_size, already_pinned_bytes)` reading `LUNATIC_HOST_KV_MB` and the min positive envelope of `MemTotal`, `MemAvailable`, and cgroup headroom.
  - Define `KvBuf` wrapping `DeviceBuffer` or `HostMappedBuffer::alloc_zeroed` (NOT write-combined), implementing `alloc`, `ptr`, `len`, `is_host`, and `zero` (using `d.zero()` for `Device`, `h.host_slice_mut().fill(0)` for `Host`).
- In `crates/cuda/src/runner.rs`:
  - Add `pub host_kv_mode: HostKvMode` to `CudaOpts`, initialized from `HostKvMode::from_env()` in both `CudaOpts::fast` and `CudaOpts::bf16`.

- [ ] **Step 4: Run tests to verify pass**

Run: `cargo test --locked --no-default-features --features cuda -p cuda --lib host_kv_`
Expected: `2 passed; 0 failed`.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/runtime.rs crates/cuda/src/runner.rs
git commit -m "feat(cuda): add KvBuf, HostKvMode, and host KV budget planner primitives"
```

---

### Task 2: HF Qwen4 UVA Host-RAM KV (`qwen4_runner.rs`)

**Files:**
- Modify: `crates/cuda/src/qwen4_runner.rs`
- Modify: `crates/cuda/src/engine.rs`

**Interfaces:**
- Consumes: `HostKvMode`, `KvBuf`, `host_kv_budget_bytes_net`, `copy_uva_async` from `crates/cuda/src/runtime.rs`; `CudaOpts::host_kv_mode` from `crates/cuda/src/runner.rs`.
- Produces:
  - `pub(crate) struct HfKvPlan { pub use_host_kv: bool, pub slot_ctx_cap: usize, pub host_kv_bytes_per_rank: usize }`
  - `pub(crate) fn plan_hf_kv_tier(mode: HostKvMode, is_integrated: bool, requested_ctx: usize, max_pos: usize, n_slots: usize, avail_vram_for_slots: usize, fixed_per_slot: usize, kv_only_bytes_per_tok: usize, idx_only_bytes_per_tok: usize, per_rank_host_kv_budget: usize) -> Result<HfKvPlan>`
  - `Qwen4Cuda::host_kv_enabled(&self) -> bool`, `Qwen4Cuda::host_kv_bytes(&self) -> usize` (and matching accessors on `Tp2Qwen4Hf` in `crates/cuda/src/engine.rs`).

- [ ] **Step 1: Write failing unit tests in `crates/cuda/src/qwen4_runner.rs`**

Add unit tests under `mod tests` in `crates/cuda/src/qwen4_runner.rs` covering all 5 review cases for HF:
- `hf_kv_plan_stays_in_vram_when_requested_ctx_fits`: `Auto`, discrete GPU, `n_slots=1`, `ctx=32768`, 10 GiB free VRAM -> `use_host_kv == false`, `slot_ctx_cap == 32768`, `host_kv_bytes_per_rank == 0`.
- `hf_kv_plan_auto_spills_for_64_slots_64k_on_5090_and_pro6000`: `Auto`, discrete GPU, `n_slots=64`, `ctx=65536`, 8 GiB free VRAM, 64 GiB host budget -> `use_host_kv == true`, `slot_ctx_cap == 65536`, `host_kv_bytes_per_rank == 64 * 65536 * kv_only_bytes_per_tok`.
- `hf_kv_plan_never_auto_spills_on_integrated_uma`: `Auto`, `is_integrated=true`, tight VRAM, large host budget -> `use_host_kv == false` (clamps `slot_ctx_cap` to VRAM fit); `ForceOn` on `is_integrated=true` -> `use_host_kv == true`.
- `hf_kv_plan_clamps_to_host_budget_and_errors_when_forced_too_small`: `Auto` with tight 4 GiB host budget clamps `slot_ctx_cap` to multiple of 64 that fits both VRAM (`idx_pool`) and host KV budget; `ForceOn` with 1 MiB host budget returns `Err` mentioning host KV budget.
- `hf_kv_plan_tp2_uses_min_vram_so_ranks_agree`: calling `plan_hf_kv_tier` with `min(free0, free1)` produces identical `HfKvPlan` for both ranks even when rank 0 loaded DFlash2 (~950 MiB less free VRAM).

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --locked --no-default-features --features cuda -p cuda --lib hf_kv_plan_`
Expected: compile error (`plan_hf_kv_tier` not found).

- [ ] **Step 3: Implement `plan_hf_kv_tier`, `KvBuf` slot storage, TP=2 shared planning, and `copy_uva_async` in `qwen4_runner.rs` & `engine.rs`**

- Split per-token KV cost in `qwen4_runner.rs`:
  - `kv_only_bytes_per_tok = n_qsa * (2 * cfg.qsa_kv_dim() * kv_elem + if kv_fp8 { 2 * cfg.num_key_value_heads * 2 } else { 0 })`
  - `idx_only_bytes_per_tok = n_qsa * (cfg.indexer_head_dim / cfg.indexer_compress_ratio + 2)` (rounded up for the 64-byte alignment slack per layer).
- Implement `plan_hf_kv_tier`:
  - Compute VRAM-resident `vram_ctx_fit` using `kv_only_bytes_per_tok + idx_only_bytes_per_tok` (preserving exact existing behavior when `ForceOff` or when `vram_ctx_fit >= requested_ctx.min(max_pos)` under `Auto` or when `is_integrated && mode == Auto`).
  - When spilling to host (`ForceOn`, or `Auto && !is_integrated && vram_ctx_fit < target_ctx`), compute `idx_vram_fit` (from `avail_vram_for_slots` divided by `n_slots * idx_only_bytes_per_tok`) and `host_fit` (from `per_rank_host_kv_budget` divided by `n_slots * kv_only_bytes_per_tok`), align down to 64 (`& !63`), take `min(target_ctx, idx_vram_fit, host_fit)`.
  - For `Auto`: spill only if `host_slot_ctx > vram_ctx_fit` (otherwise stay in VRAM).
  - For `ForceOn`: bail with clear message if `host_slot_ctx < 1024`.
- Change `QsaSlotBufs::{k_cache, v_cache, kv_scales}` from `DeviceBuffer` to `KvBuf`, allocating via `KvBuf::alloc(&ctx, ..., plan.use_host_kv)`.
- In `open_tp2`: query `min(ctx0.memory_for_slots(), ctx1.memory_for_slots())` *after* loading weights on both ranks (subtracting rank 0's estimated DFlash2 footprint if a draft dir is resolved, OR loading DFlash2 before slot planning) and compute `per_rank_host_kv_budget = host_kv_budget_bytes_net(2, 0)` ONCE, passing `(shared_avail_vram, per_rank_host_kv_budget)` into `finish_open` for both rank 0 and rank 1 so both compute the exact same `HfKvPlan`.
- In `clone_slot`: replace `copy_dtod_async` with `copy_uva_async` for `k_cache`, `v_cache`, and `kv_scales`.
- Store `host_kv_enabled: bool` and `host_kv_bytes: usize` on `Qwen4Cuda`; log clearly at open when `host_kv_enabled` is true (`host_kv=true ({:.2} GiB pinned)` or clamp notice); expose `host_kv_enabled()` / `host_kv_bytes()` on `Qwen4Cuda` and `Tp2Qwen4Hf`.

- [ ] **Step 4: Run unit tests & workspace check**

Run: `cargo test --locked --no-default-features --features cuda -p cuda --lib hf_kv_plan_`
Expected: `5 passed; 0 failed`.
Run: `cargo check --locked --no-default-features --features cuda -p cuda --lib --tests`
Expected: clean compile with 0 new warnings.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/qwen4_runner.rs crates/cuda/src/engine.rs
git commit -m "feat(cuda): support UVA host-RAM KV in HF Qwen4 runner (single and multi-slot)"
```

---

### Task 3: GGUF Qwen4 UVA Host-RAM KV (`qwen4.rs`)

**Files:**
- Modify: `crates/cuda/src/qwen4.rs`
- Modify: `crates/cuda/src/engine.rs`

**Interfaces:**
- Consumes: `HostKvMode`, `KvBuf`, `host_kv_budget_bytes_net`, `host_prefix_cache_budget_bytes_net` from `crates/cuda/src/runtime.rs`.
- Produces:
  - `pub(crate) fn plan_gguf_kv_tier(mode: HostKvMode, is_integrated: bool, kv_bytes_needed: usize, avail_vram_for_kv: usize, per_rank_host_kv_budget: usize) -> Result<bool>`
  - `Qwen4Cuda::host_kv_enabled(&self) -> bool`, `Qwen4Cuda::host_kv_bytes(&self) -> usize` (and forwarded on `Tp2Qwen4`, `PpTpQwen4`, `CudaEngine`).

- [ ] **Step 1: Write failing unit tests in `crates/cuda/src/qwen4.rs`**

Add unit tests under `mod tests` in `crates/cuda/src/qwen4.rs`:
- `gguf_kv_plan_stays_in_vram_when_kv_fits`: `Auto`, discrete GPU, 2 GiB KV needed, 4 GiB avail VRAM -> `Ok(false)`.
- `gguf_kv_plan_auto_spills_when_vram_tight_and_host_fits`: `Auto`, discrete GPU, 11 GiB KV needed (1M Q8_0), 2 GiB avail VRAM, 32 GiB host budget -> `Ok(true)`.
- `gguf_kv_plan_never_auto_spills_on_integrated_uma`: `Auto`, `is_integrated=true`, 11 GiB needed, 2 GiB avail VRAM, 64 GiB host budget -> `Ok(false)`; `ForceOn` -> `Ok(true)`.
- `gguf_kv_plan_errors_cleanly_when_exceeds_both_vram_and_host_budget`: `Auto` or `ForceOn`, 11 GiB needed, 1 GiB avail VRAM, 4 GiB host budget -> `Err` naming needed vs available bytes (no silent OOM).
- `gguf_host_kv_reduces_prefix_cache_host_budget`: verify that when `use_host_kv == true`, live `host_kv_bytes * world_size` is added to `unique_pinned_bytes` (or subtracted from `per_rank_host_budget`) passed to `plan_q4_host_prefix_tier` so total pinned host RAM never exceeds host budget.

- [ ] **Step 2: Run tests to verify failure**

Run: `cargo test --locked --no-default-features --features cuda -p cuda --lib gguf_kv_plan_`
Expected: compile error (`plan_gguf_kv_tier` not found).

- [ ] **Step 3: Audit `qwen4_ops.cu` KV writes and implement `KvBuf` + cluster-wide planning in `qwen4.rs` & `engine.rs`**

- Audit `q4_qsa_kv_prep` and all `a.kv_cache` reads/writes in `crates/cuda/cu/qwen4_ops.cu` to confirm zero `cp.async` or incompatible ops on `a.kv_cache`.
- Implement `plan_gguf_kv_tier`:
  - `ForceOff` -> `Ok(false)`.
  - `ForceOn` -> `ensure!(kv_bytes_needed <= per_rank_host_kv_budget, ...)` then `Ok(true)`.
  - `Auto` -> if `is_integrated || kv_bytes_needed <= avail_vram_for_kv` -> `Ok(false)`; else if `kv_bytes_needed <= per_rank_host_kv_budget` -> `Ok(true)`; else `bail!("Qwen4 KV cache needs {:.2} GiB/rank (avail VRAM {:.2} GiB, host KV budget {:.2} GiB); lower --ctx or raise LUNATIC_HOST_KV_MB", ...)`.
- Compute `min_free_vram` across participating devices (after weights, before `finish_open`) and `per_rank_host_kv_budget = host_kv_budget_bytes_net(world_size, unique_pinned_embed_bytes)` ONCE in `open_on_device`, `open_tp2`, `open_tp4`, and `open_pp_tp`, passing them into `finish_open` alongside `host_kv_mode: HostKvMode` (default `HostKvMode::from_env()`).
- In `finish_open`:
  - Estimate non-KV VRAM needs (`d_gdn_state + d_gdn_conv + d_ple_conv + d_idx_raw + d_idx_pool + scratch` + headroom `512 MiB` on `<= 16 GiB` cards else `1024 MiB`, so existing 1× 5060 Ti 32K–64K VRAM runs never regress).
  - Call `plan_gguf_kv_tier(...)`; allocate `d_kv_cache` and `d_mtp_kv_cache` via `KvBuf::alloc(&ctx, ..., use_host_kv)`.
  - Subtract `host_kv_bytes` from `per_rank_host_budget` before calling `plan_q4_host_prefix_tier` so live host KV and `Q4HostKvBank` never double-spend host RAM.
  - Verify all copies touching `d_kv_cache` / `d_mtp_kv_cache` use `copy_uva_async` (already true in `sync_host_kv_bank`; confirm zero `copy_dtod_async` calls touch them).
  - Store `host_kv_enabled: bool` and `host_kv_bytes: usize`; expose on `Qwen4Cuda`, `Tp2Qwen4`, `PpTpQwen4`, and `CudaEngine`.

- [ ] **Step 4: Run unit tests & multi-arch workspace check**

Run: `cargo test --locked --no-default-features --features cuda -p cuda --lib gguf_`
Expected: all new `gguf_*` tests pass.
Run: `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`
Expected: clean compile across all three CUDA architectures (`sm_120a`, `sm_86`, `sm_121a`).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/qwen4.rs crates/cuda/src/engine.rs
git commit -m "feat(cuda): support UVA host-RAM KV in GGUF Qwen4 engine (TP=1/2/4 & PPxTP)"
```

---

### Task 4: CLI, Serve, Proxy & Benchmark Harness Plumbing + GPU Parity Tests

**Files:**
- Modify: `crates/cli/src/main.rs`
- Modify: `crates/cli/src/proxy/config.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/bin/perf_qwen4_cuda.rs`
- Modify: `crates/cli/src/bin/perf_qwen4.rs`
- Create: `crates/cuda/tests/qwen4_uva_kv_parity.rs`

**Interfaces:**
- Consumes: `HostKvMode`, `CudaOpts::host_kv_mode`, `host_kv_enabled()`, `host_kv_bytes()` from Tasks 1–3.
- Produces:
  - `--host-kv` / `--no-host-kv` flags on `serve`, `perf_qwen4_cuda`, `perf_qwen4`, and `proxy` `args` allowlist (rejecting both passed together with explicit error).
  - Startup / summary telemetry printing `host_kv=true (X.XX GiB pinned)` when active.
  - `--slots <N>` batched throughput benchmark mode in `perf_qwen4_cuda` (or reusing `LUNATIC_SLOTS` + `step_batched_slots` / `prefill_ragged_slots`) so multi-slot `--ctx 32768..131072` can be benchmarked cleanly from CLI as well as HTTP.
  - `crates/cuda/tests/qwen4_uva_kv_parity.rs` containing `--ignored` GPU parity tests for HF (`M=1`, DFlash-2, `clone_slot`, multi-slot) and GGUF (`M=1`, MTP, DFlash-2, prefix cache bank sync).

- [ ] **Step 1: Write failing proxy/CLI validation tests**

Add unit test in `crates/cli/src/proxy/tests.rs` (or `config.rs` tests) asserting:
- `--host-kv` and `--no-host-kv` are accepted individually in proxy model `args`.
- Passing both `--host-kv` and `--no-host-kv` is rejected with an error.

- [ ] **Step 2: Run test to verify failure**

Run: `cargo test --locked --no-default-features --features cuda -p lunatic-local host_kv`
Expected: FAIL (flags unknown in `proxy/config.rs`).

- [ ] **Step 3: Wire CLI flags, telemetry, and create `crates/cuda/tests/qwen4_uva_kv_parity.rs`**

- `crates/cli/src/main.rs`: parse `--host-kv` and `--no-host-kv` in `serve`, error if both are specified, set `LUNATIC_HOST_KV=1` or `0` accordingly.
- `crates/cli/src/proxy/config.rs`: add `"--host-kv"` and `"--no-host-kv"` to the known zero-arity `serve` flag list and reject passing both on the same model.
- `crates/serve/src/lib.rs`: include `host_kv={:.2}GiB` in `CudaGraph` banner string when `host_kv_enabled()` is true.
- `crates/cli/src/bin/perf_qwen4_cuda.rs`: parse `--host-kv` / `--no-host-kv` (setting `opts.host_kv_mode`, rejecting both), print `host_kv` status/GiB in `Runner::summary()`, and support `--slots <N>` (setting `LUNATIC_SLOTS` and running a concurrent `N`-slot prefill + decode loop if `--slots > 1` is passed).
- `crates/cli/src/bin/perf_qwen4.rs`: parse `--host-kv` / `--no-host-kv` (setting `LUNATIC_HOST_KV`, rejecting both) and print `host_kv` status/GiB in the startup summary.
- `crates/cuda/tests/qwen4_uva_kv_parity.rs`: write two `#[ignore]` integration tests driven by `QWEN4_HF_DIR` (optional `QWEN4_DF2_DIR`) and `QWEN4_GGUF_PATH`:
  - `qwen4_hf_uva_host_kv_matches_vram_exact`: opens `Qwen4HfCuda` twice (`ForceOff` vs `ForceOn`), asserts exact token-for-token parity for 64-token greedy `M=1`, DFlash-2 verify (if draft present), `clone_slot` across 2 slots, and 4-slot batched decode (`LUNATIC_SLOTS=4`).
  - `qwen4_gguf_uva_host_kv_matches_vram_exact`: opens GGUF `Qwen4Cuda` twice (`ForceOff` vs `ForceOn`), asserts exact token-for-token parity for 64-token greedy `M=1`, MTP (`n_draft=2`), and prefix-cache Turn-2 restore.

- [ ] **Step 4: Run unit tests & workspace build check**

Run: `cargo test --locked --no-default-features --features cuda -p lunatic-local host_kv`
Expected: PASS.
Run: `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace --tests`
Expected: clean compile across workspace + new test binary.

- [ ] **Step 5: Commit**

```bash
git add crates/cli/src/main.rs crates/cli/src/proxy/config.rs crates/cli/src/proxy/tests.rs crates/serve/src/lib.rs crates/cli/src/bin/perf_qwen4_cuda.rs crates/cli/src/bin/perf_qwen4.rs crates/cuda/tests/qwen4_uva_kv_parity.rs
git commit -m "feat(cli,serve): wire --host-kv flags, telemetry, and GPU parity tests"
```

---

### Task 5: Blackwell Hardware Verification & Benchmark Matrix (5060 Ti, 5090, PRO 6000) + Phase 2 Gate

**Files:**
- Modify: `recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md`
- Modify: `recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md`
- Modify: `recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtxpro6000.md`
- Modify: `AGENTS.md` (if new flags/capabilities warrant a short note)

**Interfaces:**
- Consumes: built `lunatic-local`, `perf_qwen4_cuda`, `perf_qwen4`, and `qwen4_uva_kv_parity` tests from Tasks 1–4.
- Produces: verified parity passes, measured A/B + long-context + multi-slot benchmark tables across all three Blackwell GPUs, Phase 2 gate decision, and clean destruction of all rented `vastai` instances.

- [ ] **Step 1: Rent labeled `vastai` instances (check offers with ample host RAM + disk, ≥100 GB RAM for 5090/PRO 6000)**

- Search offers for:
  1. `1×` or `2× RTX 5060 Ti` (`label=q4-uvakv-5060ti`, `>= 64 GB` host RAM, `>= 100 GB` disk)
  2. `1× RTX 5090` (`label=q4-uvakv-5090`, `>= 128 GB` host RAM, `>= 150 GB` disk)
  3. `1× RTX PRO 6000` (`label=q4-uvakv-pro6000`, `>= 192 GB` host RAM, `>= 150 GB` disk)
- Sync worktree branch, build `--release --locked --no-default-features --features cuda` with `CUDA_SM=sm_120a`, and download required checkpoints (`RadixArk/Qwen4-35B-A3B-NVFP4` + `Dflash2`, `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ2_M`/`UD-IQ4_XS`).

- [ ] **Step 2: Run GPU parity tests on real Blackwell hardware**

Run on 5090 / PRO 6000:
```bash
QWEN4_HF_DIR=<hf_dir> QWEN4_DF2_DIR=<df2_dir> cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_uva_kv_parity qwen4_hf_uva_host_kv_matches_vram_exact -- --ignored --nocapture --test-threads=1
QWEN4_GGUF_PATH=<gguf> cargo test --release --locked --no-default-features --features cuda -p cuda --test qwen4_uva_kv_parity qwen4_gguf_uva_host_kv_matches_vram_exact -- --ignored --nocapture --test-threads=1
```
Expected: 100% bit-exact PASS on both HF and GGUF (and `M=1` + DFlash-2 + MTP + `clone_slot` + multi-slot).

- [ ] **Step 3: Execute benchmark matrix across 5060 Ti, 5090, and PRO 6000**

Record exact VRAM, pinned host RAM, prefill tok/s, plain/spec decode tok/s, and NIAH pass/fail:
1. **5060 Ti (1× GGUF `UD-IQ2_M`, 2× HF NVFP4 TP=2):**
   - A/B `--no-host-kv` vs `--host-kv` at `--ctx 32768`
   - Unlocked long-context: `--ctx 262144` / `524288` / `1048576` NIAH + decode on 1× 5060 Ti 16 GB (GGUF) and 2× 5060 Ti (HF TP=2)
2. **RTX 5090 (1× HF NVFP4 + GGUF `UD-IQ4_XS`):**
   - A/B `--no-host-kv` vs `--host-kv` at `--ctx 32768` and `--ctx 65536`
   - Unlocked single-slot: `--ctx 262144` / `524288` / `1048576` NIAH + decode
   - Unlocked multi-slot: `--slots 16/32/64` at `--ctx 32768` and `--ctx 65536` (HTTP or `perf_qwen4_cuda --slots`)
3. **RTX PRO 6000 (1× HF NVFP4):**
   - A/B `--no-host-kv` vs `--host-kv` at `--ctx 32768` and `--ctx 131072`
   - Unlocked multi-slot: `--slots 64` at `--ctx 65536` and `--ctx 131072` (verifying GPU-resident 20.5B PLE stays on GPU!)
   - Single-slot `--ctx 1048576` NIAH + decode

- [ ] **Step 4: Evaluate Phase 2 Decision Gate**

Compare `--host-kv` vs `--no-host-kv` decode tok/s from Step 3:
- If single-slot decode overhead is `<= 15%` AND multi-slot / PCIe-x8 5060 Ti overhead is `<= 25%`, Phase 1 ships as final (zero kernel complexity).
- If overhead exceeds those thresholds, document the exact bottleneck profile and implement the write-through VRAM hot ring (`qwen4_qsa.cu` / `qwen4_ops.cu`) as a follow-up commit, verifying `0` `ptxas` spills, bit-exact parity, and improved A/B numbers before destroying instances.

- [ ] **Step 5: Destroy all rented `vastai` instances and record results in recipes**

- Run `vastai destroy instance <id>` for every `q4-uvakv-*` instance and verify none remain in `vastai show instances`.
- Update `recipes/qwen4-35b-a3b/qwen4-35b-a3b-{rtx5060ti,rtx5090,rtxpro6000}.md` (and `AGENTS.md` if needed) with exact measured numbers, commands, and VRAM/host-RAM tables.
- Commit docs.
