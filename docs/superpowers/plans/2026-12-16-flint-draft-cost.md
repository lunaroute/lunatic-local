# Flint draft cost implementation plan

> **For agentic workers:** Use superpowers:executing-plans inline.

**Goal:** Reduce verified generation time on Xe under `docs/superpowers/specs/2026-12-15-b390-lossless-design.md`.

**Architecture:** Keep the NVFP4 target and Q8 pair verification fixed. Measure shortlist size and drafter quantization separately from the shader. Promote only repeated end-to-end gains with scalar token and continuation parity.

**Tech stack:** Rust, Vulkan, perf_flint, local Q8_0 and Q4_K_M DFlash2 drafts.

### Task 1: Measure
- [x] Compare 49152, 8192 and 16384 candidates, and Q4_K_M vs Q8_0 at the same size. Record cost, rounds and delivered tokens/s on prose and code.
- [x] Pin top-16 values, IDs, ties, remapping and same-lane winners in `crates/kernels/tests/qwen4_ops.rs`. Time the 7-row 49152-column shader on Xe.

### Task 2: Test the bottleneck
- [x] If selection is material, test a smaller exact search. Otherwise reject that direction. Recheck real proposal acceptance and throughput, document evidence in the B390 recipe, run affected tests and commit verified paths.