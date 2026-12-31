# macOS Metal `NVFP4` GGUF Parity (Qwen3.5 / 3.6 / 3.8 & Qwen4) — Short Design

## Intent & Goal

Bring macOS (Apple Silicon Metal) to parity with Linux Vulkan for `NVFP4` GGUF weights (including scalar and per-expert `.scale` companions and mixed `F8_E4M3` ModelOpt files) across `qwen35`, `qwen35moe`, and `qwen4exp`.

## Current State & Constraints

- **Already implemented:** `gemv_nvfp4_id.metal`, `gemm_nvfp4_moe.metal`, `qwen4_mm.metal` (`FMT == 7` + scalar `aux_in_f[0]`), and `qwen4_moe_mm.metal` (`FMT == 3` + per-expert `ws[logical_eid]`), plus `Qwen35Gpu`, `Qwen4Gpu`, `qwen35_prefill`, and `qwen4_prefill` `Canonical::Nvfp4` + `.scale` wiring.
- **What blocks macOS today:**
  1. Dense `qwen35` at `--slots 1` routes to `Qwen35MetalEngine` (`crates/serve/src/lib.rs`), which has no NVFP4 path, instead of `Qwen35Gpu`.
  2. `crates/model/tests/moe_nvfp4_vk.rs` is gated `not(target_os = "macos")`, so macOS Metal NVFP4 has never been tested end-to-end (and there is no dense `qwen35` NVFP4 GPU-vs-CPU parity test).
  3. `crates/cli/src/catalog.rs` excludes `"apple-silicon"` from `QWEN35_DENSE_NVFP4_HW` and `QWEN35_MOE_NVFP4_HW`.
- **Non-goals:**
  - HF safetensors directory import on Metal/Vulkan (separate cross-platform task).
  - Adding NVFP4 to `Qwen35MetalEngine` (routing NVFP4 dense `qwen35` to `Qwen35Gpu` avoids duplicating kernels).
  - Adding NVFP4 to Glimmer, Dory2, Inkling, or Nemotron-3.5-Transcribe.

## Approaches Considered

1. **Route dense `qwen35` NVFP4 GGUFs to `Qwen35Gpu` + ungate & expand NVFP4 Metal parity tests + update catalog/probe (chosen):** Minimal diff, reuses existing Metal NVFP4 shaders and `Qwen35Gpu`/`Qwen4Gpu` wiring, proves exact GPU-vs-CPU parity on real Apple Silicon hardware.
2. **Add NVFP4 support directly into `Qwen35MetalEngine`:** Duplicates `Qwen35Gpu`'s NVFP4 prefill/decode/scale wiring for no benefit; rejected.

## Design

1. **Metal NVFP4 parity tests & bug fixes (`crates/model/tests/moe_nvfp4_vk.rs`):**
   - Ungate `crates/model/tests/moe_nvfp4_vk.rs` on macOS (`#![cfg(feature = "vulkan")]`, using 16384 sidecar alignment on macOS and 4096 on Linux).
   - Add a `qwen35_dense_nvfp4_scales_match_cpu_prefill_decode_and_multislot` test covering dense `qwen35` with `NVFP4` + `.scale` + `F8_E4M3` `.scale` across prefill, `M=1` decode, and `M=2` multislot decode against `Qwen35Cpu`.
   - Fix any Metal kernel or host parity issues surfaced by the test suite.
2. **Server routing (`crates/serve/src/lib.rs`):**
   - Update `use_qwen35_metal_dense(arch, slots_est, has_nvfp4)` to return `false` when the GGUF contains any `GgufType::Nvfp4` tensor so dense `qwen35` NVFP4 GGUFs route through `Qwen35Gpu` on macOS (keeping non-NVFP4 `--slots 1` on `Qwen35MetalEngine`).
   - Add a unit test covering `has_nvfp4 = true` vs `false`.
3. **Catalog, Probe & Docs (`crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, `AGENTS.md`):**
   - Add `"apple-silicon"` to `QWEN35_DENSE_NVFP4_HW` and `QWEN35_MOE_NVFP4_HW` in `crates/cli/src/catalog.rs` and update their notes.
   - Add `apple-silicon` NVFP4 probe test coverage in `crates/cli/src/probe.rs`.
   - Update `AGENTS.md` ("macOS (Apple Silicon) limitations" & Qwen3.5 NVFP4 notes).
