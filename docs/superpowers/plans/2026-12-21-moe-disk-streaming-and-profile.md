# MoE NVMe Expert Streaming & Persistent Routing Profile Implementation Plan (Phase 1)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable RAM-constrained Apple Silicon Macs (Metal 4 & Metal 3) to stream routed MoE experts directly from NVMe into a fixed-address wired GPU slot pool with zero CPU bounce copies, model-aware `16 KiB` bundled reads, dual-mode prefill crossover, and persistent `<model>.moe.prof` warm-start routing profiles—built on a pure-Rust cross-platform cache/profile core ready for Linux `io_uring` (Vulkan UMA/dGPU & CUDA).

**Architecture:**
1. `crates/sidecar` adds `.qsc` v2 (`Sidecar::build_moe_streaming` -> `<model>.moe.qsc`), keeping trunk tensors in standard zero-copy `Entry` streams while packing routed MoE experts (`ffn_{gate,up,gate_up,down}_exps.weight`) into `16 KiB`-aligned, `256 B`-sub-aligned `ExpertBundleGroup` slabs (with format-aware global `params_pinned` for compact-scale quants), leaving `.qsc` v1 100% untouched for full-RAM runs.
2. `crates/moe-cache` (pure-Rust cross-platform crate) implements `MoeProfile` (`LMOEPROF` v1 binary format with CRC32C, `hparams_fp` portability, LBA-sorted warm-start selection, atomic `.tmp.<pid>` -> `sync_all` -> `rename` background/shutdown persistence), `ExpertSlotPool` (`W-TinyLFU` + cost-weighted `GDSF` eviction across shared format-class pools + LBA span coalescing), and `NvmeProbe` (`30 ms` micro-probe + runtime prefill crossover).
3. `crates/vk` + `crates/kernels` add 64-bit byte-stride push-constant indexing (`exp_c_bytes`, `exp_p_bytes`, plus `params_pinned` upper-16-bit logical `eid` scale indexing) in lockstep across `.metal` and `.comp` MoE shaders, plus zero-copy macOS `F_NOCACHE` `PreadPool` (`n_ops == 1`) and `MTLIOCommandQueue` + `MTLSharedEvent` (`n_ops >= 2`) DMA into wired `MTLBuffer` slot pools.
4. `crates/model` wires `Qwen4Gpu` (with upfront 40-layer PLE batch fetch) and `Qwen35Gpu` to `cmd_bridge[l]` slot streaming + scan-resistant prefill/`eval_logits_batch` layer streaming when `--moe-stream auto|on` activates.
5. `crates/serve` & `crates/cli` add `SIGINT`/`SIGTERM` graceful profile flush in `http.rs`, `X-Lunatic-MoE-*` headers, CLI flags (`--moe-stream`, `--moe-cache-mb`, `--moe-profile`, `--no-moe-profile`), and `info`/`probe`/`catalog` runnable streaming budget reporting.

**Tech Stack:** Rust 2024 (`crates/sidecar`, `crates/moe-cache`, `crates/vk`, `crates/kernels`, `crates/model`, `crates/serve`, `crates/cli`), Objective-C++ Metal 4 / Metal 3 + `MTLIOCommandQueue` (`crates/vk/objc/metal_rt.mm`), MSL & GLSL 450 compute shaders.

**Spec:** `docs/superpowers/specs/2026-12-21-moe-disk-streaming-and-profile-design.md`

## Global Constraints

- **Zero resident-mode regression:** Full-RAM runs keep `.qsc` v1 and single-commit static `RecordedCmd` untouched (`0` extra dispatches, `0` `.qsc` rebuilds).
- **Metal (`.metal`) & Vulkan (`.comp`) strict lockstep (`AGENTS.md` Section 5 Invariant #6):** Every push-constant ABI change must update both `.metal` and `.comp` (including `_wmma.comp` variants) and pass `cargo check --workspace --tests --locked`.
- **Segmented `eval_logits_batch` compliance (`AGENTS.md` Section 5):** Preserve all 5 parity invariants (`< 1e-3` sequential parity, `0.000000` order invariance, prefix immutability, edge cases, chat interleaving).
- **Catalog & Probe Parity (`AGENTS.md` Section 2):** Update `crates/cli/src/{budget.rs,catalog.rs,probe.rs}` in the same change.

---

### Task 1: `.qsc` v2 Model-Aware Expert Bundles (`crates/sidecar`)

**Files:**
- Modify: `crates/sidecar/src/header.rs` (`VERSION_V2 = 2`, `BundleProjKind`, `ExpertBundleGroup`, v1/v2 `SidecarHeader` serialization)
- Modify: `crates/sidecar/src/write.rs` (`build_moe_streaming`, `16_384` B `bundle_stride`, `256` B `sub_offs`, `[gate ; up]` per-expert row interleaving when `Canonical` matches, split fallback when mixed-quant, format-aware `params_pinned`)
- Modify: `crates/sidecar/src/read.rs` (`bundles()`, `bundle_for_layer()`, `moe_sidecar_path()`, v2 bounds validation)
- Modify: `crates/sidecar/src/lib.rs` (re-exports)
- Test: `crates/sidecar/tests/moe_bundles.rs`

- [ ] **Step 1 (RED):** Create `crates/sidecar/tests/moe_bundles.rs` testing:
  1. `Qwen4`/`Qwen3.5` split `ffn_gate_exps` + `ffn_up_exps` + `ffn_down_exps` (`IQ4_XS` compact-scale -> `params_pinned == true`, and `Q4_K` tight-RAM -> `params_pinned == false`) pack into `16_384`-aligned bundles with `256`-aligned `sub_offs`, preserving every source byte identically when reconstructed per expert.
  2. Pre-fused `ffn_gate_up_exps` (`Qwen3.5`) and 2-proj `ffn_up_exps` + `ffn_down_exps` (`Nemotron-H`) produce valid `FusedGateUpDown` and `TwoProjUpDown` bundles while trunk tensors remain accessible via `sc.tensor(...)`.
  3. Existing v1 `roundtrip.rs` and `freshness.rs` tests continue passing unchanged.
- [ ] **Step 2 (GREEN):** Implement v2 header serialization, `build_moe_streaming`, and `Sidecar` bundle accessors in `crates/sidecar`.
- [ ] **Step 3:** Run `cargo test -p sidecar --locked` and confirm all tests pass.

---

### Task 2: Pure-Rust Cross-Platform Cache, Profile & NVMe Probe (`crates/moe-cache`)

**Files:**
- Create: `crates/moe-cache/Cargo.toml`
- Create: `crates/moe-cache/src/lib.rs` (`SlotMemory` & `AsyncExpertIo` traits, `LbaReadOp`, LBA span coalescer)
- Create: `crates/moe-cache/src/profile.rs` (`LMOEPROF` v1 binary codec, CRC32C, `hparams_fp` validation, separate `decode_hits`/`prefill_hits`, `ema_hotness`, `router_mass_ema`, `CoactTop4`, LBA-sorted `select_warm_slots`, atomic `.tmp.<pid>` + `sync_all` + `rename` writer, `$LUNATIC_MOE_PROFILE_DIR` fallback, background periodic checkpoint)
- Create: `crates/moe-cache/src/pool.rs` (`PoolClassKey`, `ExpertSlotPool`, `20%/80%` `W-TinyLFU` 4-bit Count-Min Sketch + cost-weighted `GDSF` eviction, transient pin generation for active + lookahead layers)
- Create: `crates/moe-cache/src/probe_io.rs` (`NvmeProbe` 30 ms read-only micro-probe + `should_stream_full_layer` runtime prefill crossover)

- [ ] **Step 1 (RED):** Write unit tests in `crates/moe-cache` covering:
  1. `MoeProfile` round-trip serialization, CRC32C corruption rejection (graceful cold fallback), budget-independent warm-slot selection (saving from 64 slots, reloading into 24 slots sorted by ascending LBA), and rejected draft tokens excluded from `decode_hits`.
  2. `ExpertSlotPool` `W-TinyLFU` + `GDSF` scan resistance (a 512-token prefill burst does not evict hot decode experts; mixed-quant larger `bundle_kib` experts win ties; pinned active-step slots are never evicted).
  3. LBA coalescer merging adjacent `(off, slot)` or contiguous disk reads cleanly, and `NvmeProbe::should_stream_full_layer` crossover math.
- [ ] **Step 2 (GREEN):** Implement `crates/moe-cache` and add to workspace `Cargo.toml` dependencies.
- [ ] **Step 3:** Run `cargo test -p moe-cache --locked` and confirm GREEN.

---

### Task 3: Strided MoE Shader ABI (Metal + GLSL Lockstep) & macOS Metal Direct NVMe DMA (`crates/vk`, `crates/kernels`)

**Files:**
- Modify: `crates/vk/metal_shaders/gemv_id_misc.metal` & `crates/vk/shaders/gemv_id_misc.comp` (add `exp_c_bytes`, `exp_p_bytes` to `Pc`; support `params_pinned` upper-16-bit logical `eid` in `apply_rw` bit 16; default `0` falls back to tightly-packed `n_rows * row_bytes` for 100% backwards compatibility with all existing callers!)
- Modify: `crates/vk/metal_shaders/qwen4_moe_mm.metal` & `crates/vk/shaders/qwen4_moe_mm.comp` (add optional `exp_c_bytes`, `exp_p_bytes` `0`-defaulted stride support)
- Modify: `crates/kernels/src/inkling.rs` & `crates/kernels/src/qwen4.rs` (extend push-constant structs in lockstep, keeping existing helper signatures defaulting `exp_c_bytes = 0, exp_p_bytes = 0` + adding `_strided` constructors)
- Modify: `crates/vk/objc/metal_rt.h`, `crates/vk/objc/metal_rt.mm`, `crates/vk/src/metal.rs`, `crates/vk/src/device.rs` (add `MetalExpertIo` wrapping `MTLIOCommandQueue` + `MTLIOFileHandle` + `MTLSharedEvent` for `n_ops >= 2` and `F_NOCACHE` + `F_RDAHEAD=0` `PreadPool` for `n_ops == 1` directly into wired `Buf` host/GPU memory, with portable POSIX `pread` fallback stub in `device.rs`)

- [ ] **Step 1 (RED):** Add GPU test `strided_expert_slot_gemv_matches_packed` in `crates/kernels/tests/` (or `crates/vk/tests/`) verifying `gemv_id_misc` (`M=1` and `M=4` dedup) and `qwen4_moe_mm` produce bit-identical outputs when experts sit inside `16 KiB`-strided bundles (both bundled-params and `params_pinned` modes) vs tightly-packed `.qsc` v1 tensors, plus `MetalExpertIo` single-op (`F_NOCACHE` `pread`) and multi-op (`MTLIOCommandQueue`) DMA into a wired `Buf`.
- [ ] **Step 2 (GREEN):** Update `.metal` + `.comp` shaders in strict lockstep (`exp_c_bytes == 0` -> legacy packed stride, `> 0` -> 64-bit byte-strided slot pool) and implement `lmtl_io_*` (`MTLIOCommandQueue`) + `F_NOCACHE` `PreadPool` in `crates/vk`.
- [ ] **Step 3:** Run `cargo check --workspace --tests --locked` (validating GLSL parse/compile in `crates/kernels/build.rs` and Metal 4 compilation) and run the new strided kernel + DMA GPU tests on Apple M4.

---

### Task 4: Wire `Qwen4Gpu` & `Qwen35Gpu` MoE Streaming, Dual-Mode Prefill & Profile Warm-Start (`crates/model`)

**Files:**
- Create: `crates/model/src/moe_stream.rs` (`ModelMoeStreamer` orchestrating `<model>.moe.qsc` open/build, `ExpertSlotPool`, `MetalExpertIo`, `MoeProfile` warm-start & periodic/Drop flush, `resolve_layer_slots` for `M = 1..8`, and `ping`/`pong` full-layer sequential prefill helper)
- Modify: `crates/model/src/qwen4_gpu.rs` & `crates/model/src/qwen4.rs` (auto/explicit streaming detection via `LUNATIC_MOE_STREAM` / `LUNATIC_MOE_CACHE_MB`, upfront 40-layer PLE batch fetch before Layer 0, per-layer `cmd_bridge[l]` execution in streaming mode, `Qwen4Prefill` + `eval_logits_batch` runtime crossover, and `flush_moe_profile()` / `moe_stream_stats()`)
- Modify: `crates/model/src/qwen35_gpu.rs` (same `ModelMoeStreamer` integration for `Qwen35Gpu` MoE checkpoints, preserving resident `RecordedCmd` fast path when all weights fit)
- Modify: `crates/model/src/lib.rs` (export streaming config & stats hooks)
- Create: `crates/model/tests/moe_streaming_parity.rs`

- [ ] **Step 1 (RED):** Create `crates/model/tests/moe_streaming_parity.rs` building synthetic multi-layer `qwen4exp` and `qwen35moe` GGUFs (`16` experts/layer, `top-4`), forcing streaming with a tight `6`-slot/layer pool (`37.5%` residency), and asserting:
  1. Bit-exact token & `< 1e-5` logit parity vs `100%`-resident mode across `M=1` decode, `M=4`/`M=8` speculative verify, and `M=64` chunked prefill (exercising both below-crossover and full-layer sequential prefill).
  2. All 5 `eval_logits_batch` invariants (`< 1e-3` sequential parity, `0.000000` reversed-order delta, prefix immutability across sub-batches, edge cases, follow-up decode parity).
  3. `<model>.moe.prof` is written on `Drop` / periodic flush, passes CRC32C, and warm-starts a second engine instance with higher initial cache hit rate and identical logits.
- [ ] **Step 2 (GREEN):** Implement `moe_stream.rs` and wire `Qwen4Gpu` + `Qwen35Gpu`.
- [ ] **Step 3:** Run `cargo test -p model --test moe_streaming_parity --locked` and existing `qwen4_q4km` tests on Apple M4 Metal 4.

---

### Task 5: `serve` Graceful `SIGINT`/`SIGTERM` Flush, CLI Flags & `info`/`probe`/`catalog` Parity (`crates/serve`, `crates/cli`)

**Files:**
- Modify: `crates/serve/src/lib.rs` & `crates/serve/src/http.rs` (`tokio::select!` on `SIGINT` + `SIGTERM` in `serve_with_opts` -> `engine.flush_moe_profile()`, plus `X-Lunatic-MoE-Hit-Rate` and `X-Lunatic-MoE-Read-MiB` headers when streaming is active)
- Modify: `crates/cli/src/lib.rs` & `crates/cli/src/main.rs` (`--moe-stream auto|on|off`, `--moe-cache-mb <N>`, `--moe-profile <path>`, `--no-moe-profile`, help text)
- Modify: `crates/cli/src/budget.rs`, `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs` (split MoE `pinned_trunk_bytes` vs `routed_expert_bytes` in `Budget`; report runnable MoE NVMe streaming configurations when `pinned_trunk + kv_state + min_moe_pool <= limit` instead of marking oversized MoE models unrunnable)

- [ ] **Step 1 (RED):** Add unit tests in `crates/cli` verifying:
  1. CLI flag parsing for `--moe-stream`, `--moe-cache-mb`, `--moe-profile`, `--no-moe-profile`.
  2. `Budget` & `probe` classify a 22 GiB MoE model on a 16 GiB Mac (`11.84 GiB` Metal working set, `~3.2 GiB` trunk + `1.5 GiB` KV) as runnable via MoE streaming while still rejecting a 22 GiB *dense* model whose trunk exceeds working set.
  3. `serve` HTTP test verifying `X-Lunatic-MoE-Hit-Rate` header emission and clean shutdown profile save.
- [ ] **Step 2 (GREEN):** Implement signal handling + headers in `crates/serve` and budget/probe/catalog/CLI flag support in `crates/cli`.
- [ ] **Step 3:** Run full workspace verification (`cargo test --workspace --locked --exclude cuda`) and verify zero warnings/regressions.
