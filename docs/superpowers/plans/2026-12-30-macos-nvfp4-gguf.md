# macOS Metal `NVFP4` GGUF Parity Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable and verify `NVFP4` GGUF support (including scalar and per-expert `.scale` companions and mixed `F8_E4M3` ModelOpt files) on macOS Apple Silicon Metal for `qwen35`, `qwen35moe`, and `qwen4exp`.

**Architecture:** Ungate the existing `crates/model/tests/moe_nvfp4_vk.rs` GPU-vs-CPU parity suite on macOS Metal (adding dense `qwen35` NVFP4 parity coverage) and fix any Metal shader/host bugs it exposes. Route dense `qwen35` GGUFs containing `GgufType::Nvfp4` tensors to `Qwen35Gpu` in `crates/serve/src/lib.rs`, and update `catalog.rs`, `probe.rs`, and `AGENTS.md`.

**Tech Stack:** Rust, Metal Shading Language (`crates/vk/metal_shaders/*.metal`), `crates/model`, `crates/serve`, `crates/cli`.

**Spec:** `docs/superpowers/specs/2026-12-30-macos-nvfp4-gguf-design.md`

## Global Constraints

- Keep non-NVFP4 dense `qwen35` at `--slots 1` on `Qwen35MetalEngine` on macOS.
- Keep `qwen4-35b-a3b`, `qwen38-flash-next`, and `qwen35-122b-a10b` HF-only NVFP4 catalog rows as `CUDA_HW`.
- Keep Linux Vulkan and CUDA behavior unchanged.
- Do not add external dependencies.

## Review Focus

- **macOS 16 KiB sidecar alignment in `moe_nvfp4_vk.rs`:** Metal UMA requires 16,384-byte aligned sidecars (`if cfg!(target_os = "macos") { 16384 } else { 4096 }`); using 4096 on macOS can fail zero-copy Metal buffer import. Covered by Task 1.
- **`F8_E4M3` double-scaling prevention:** `sidecar::build` folds `<stem>.scale` when converting `F8_E4M3 -> Q8_0`; runtime `nvfp4_weight_scale` must only apply to `Canonical::Nvfp4` tensors, never `F8_E4M3`-sourced `Q8_0`. Covered by Task 1 (`moe_nvfp4_vk.rs` includes `F8_E4M3` + `.scale` projections).
- **Metal `bf16_mid` in `qwen35_prefill.rs` / `qwen4_prefill.rs`:** `qwen35_prefill.rs:443` gates `bf16_mid` on `!cfg!(target_os = "macos")`; verify prefill SwiGLU intermediate format matches `qwen4_moe_mm.metal` on macOS without NaNs or precision loss. Covered by Task 1.
- **Dense `qwen35` NVFP4 routing at `--slots 1`:** `use_qwen35_metal_dense` must return `false` when the GGUF has any `GgufType::Nvfp4` tensor, while returning `true` for non-NVFP4 dense `qwen35` at `--slots 1`. Covered by Task 2.
- **NVFP4 `gemv_nvfp4_id.metal` `k_exp != 8` and `w_scale`:** Verify `gemv_nvfp4_id.metal` applies both scalar `w_scale[0]` and per-expert `w_scale[eid]` and handles `M=1` and `M=2/4` decode accurately against `Qwen35Cpu`. Covered by Task 1.

---

### Task 1: Ungate & Expand NVFP4 GPU-vs-CPU Parity Suite on macOS Metal

**Files:**
- Modify: `crates/model/tests/moe_nvfp4_vk.rs`
- Modify (only if parity failures surface): `crates/vk/metal_shaders/*.metal`, `crates/model/src/{qwen35_gpu,qwen35_prefill,qwen4_gpu,qwen4_prefill}.rs`

**Interfaces:**
- Consumes: Existing `Qwen35Gpu`, `Qwen4Gpu`, `Qwen35Cpu`, and Metal NVFP4 shaders.
- Produces: Green end-to-end NVFP4 GPU-vs-CPU parity tests on macOS Metal for `qwen35` dense, `qwen35moe`, and `qwen4exp` (prefill, `M=1` decode, multislot decode, `.scale` sensitivity, `F8_E4M3` + `.scale`, prefix reuse, and KV snapshot).

- [ ] **Step 1: Ungate `crates/model/tests/moe_nvfp4_vk.rs` on macOS and add dense `qwen35` NVFP4 parity test**

1. Change `#![cfg(all(feature = "vulkan", not(target_os = "macos")))]` to `#![cfg(feature = "vulkan")]` and use `const SC_ALIGN: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };` for `sidecar::build`.
2. Add `fn qwen35_dense_nvfp4_scales_match_cpu_prefill_decode_and_multislot() -> Result<()>` testing a synthetic dense `qwen35` GGUF with `NVFP4` + scalar `.scale` and `F8_E4M3` + `.scale` projections against `Qwen35Cpu` across prefill, `M=1` decode, and `M=2` multislot decode.

- [ ] **Step 2: Run `moe_nvfp4_vk` on macOS Metal**

Run: `cargo test --release --locked --features metal -p model --test moe_nvfp4_vk -- --test-threads=1`
Expected: Either PASS immediately, or surface concrete Metal NVFP4 shader/host mismatches to fix in Step 3.

- [ ] **Step 3: Fix any Metal NVFP4 shader/host issues uncovered in Step 2 (if any)**

If Step 2 fails, debug root cause in Metal shaders (`gemv_nvfp4_id.metal`, `qwen4_mm.metal`, `qwen4_moe_mm.metal`) or `qwen35_gpu.rs` / `qwen4_gpu.rs` / `qwen35_prefill.rs` / `qwen4_prefill.rs`, fix minimally, and re-run Step 2 until all tests pass.

- [ ] **Step 4: Commit**

```bash
git add crates/model/tests/moe_nvfp4_vk.rs [and any fixed shader/model files]
git commit -m "model: verify NVFP4 GGUF parity on macOS Metal for Qwen3.5 dense/MoE and Qwen4"
```

---

### Task 2: Route Dense `qwen35` NVFP4 GGUFs to `Qwen35Gpu` in `serve`

**Files:**
- Modify: `crates/serve/src/lib.rs`

**Interfaces:**
- Consumes: `gguf::GgufType::Nvfp4`, `Qwen35Gpu` (verified for dense `qwen35` NVFP4 in Task 1).
- Produces: `use_qwen35_metal_dense(arch: &str, slots_est: u64, has_nvfp4: bool) -> bool` returning `false` when `has_nvfp4` is `true`, routing dense `qwen35` NVFP4 GGUFs on macOS to `Qwen35Gpu`.

- [ ] **Step 1: Update `use_qwen35_metal_dense` and unit test in `crates/serve/src/lib.rs`**

1. Change `fn use_qwen35_metal_dense(arch: &str, slots_est: u64, has_nvfp4: bool) -> bool` to `cfg!(target_os = "macos") && arch == "qwen35" && slots_est <= 1 && !has_nvfp4`.
2. At the call site (`crates/serve/src/lib.rs:3531`), pass `g.tensors.iter().any(|t| t.ty == Some(gguf::GgufType::Nvfp4))`.
3. Update `macos_multislot_routing_and_qwen4_auto_banks` to assert `!use_qwen35_metal_dense("qwen35", 1, true)` and `use_qwen35_metal_dense("qwen35", 1, false) == cfg!(target_os = "macos")`.

- [ ] **Step 2: Run `serve` unit tests**

Run: `cargo test --release --locked --features metal -p serve --lib -- --test-threads=1`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add crates/serve/src/lib.rs
git commit -m "serve: route macOS dense qwen35 NVFP4 GGUFs to Qwen35Gpu"
```

---

### Task 3: Update `catalog.rs`, `probe.rs`, and `AGENTS.md`

**Files:**
- Modify: `crates/cli/src/catalog.rs`
- Modify: `crates/cli/src/probe.rs`
- Modify: `AGENTS.md`

**Interfaces:**
- Consumes: macOS Metal `NVFP4` GGUF support for `qwen35` and `qwen35moe`.
- Produces: `apple-silicon` included in `QWEN35_DENSE_NVFP4_HW` and `QWEN35_MOE_NVFP4_HW`, updated `probe` tests, and updated `AGENTS.md`.

- [ ] **Step 1: Update `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, and `AGENTS.md`**

1. In `crates/cli/src/catalog.rs`: add `"apple-silicon"` to `QWEN35_DENSE_NVFP4_HW` and `QWEN35_MOE_NVFP4_HW` and update the NVFP4 notes on `qwen36-35b-a3b`, `qwen35-27b`, `qwen35-9b`, and `qwen35-4b` to mention Apple Silicon Metal GGUF NVFP4 (HF dir stays CUDA-only).
2. In `crates/cli/src/probe.rs`: add a unit test `qwen35_nvfp4_runnable_on_apple_silicon` verifying `qwen35-4b`, `qwen35-9b`, `qwen35-27b`, and `qwen36-35b-a3b` `NVFP4` rows are runnable on `apple-silicon`.
3. In `AGENTS.md`: update the "macOS (Apple Silicon) limitations" bullet on GGUF `NVFP4` to reflect that Qwen3.5/3.6/3.8 dense/MoE and Qwen4 GGUF `NVFP4` now run on Apple Silicon Metal (while HF safetensors dirs remain CUDA-only).

- [ ] **Step 2: Run CLI tests and workspace check**

Run:
- `cargo test --release --locked --features metal -p lunatic-local --lib`
- `cargo check --workspace --tests --locked --features metal`
Expected: PASS with 0 errors.

- [ ] **Step 3: Commit**

```bash
git add crates/cli/src/catalog.rs crates/cli/src/probe.rs AGENTS.md
git commit -m "cli: advertise macOS Metal NVFP4 GGUF support for Qwen3.5/3.6/3.8 in catalog, probe, and AGENTS.md"
```
