# Flint DFlash2 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Establish whether Flint-DFlash2 proposals can accelerate greedy NVFP4 inference on the B390 without changing token IDs.

**Architecture:** Use the existing DFlash2 GPU engine with Flint's NVFP4 head scale and target residual taps. Measure an exact scalar verifier first; the existing FP16 verifier failed even with perfect predictions. No change to production defaults without a repeated parity-preserving speedup.

**Tech stack:** Rust, Vulkan, verified Q8_0 draft GGUF, local NVFP4 target.

**Spec:** docs/superpowers/specs/2026-12-15-b390-lossless-design.md

### Task 1: Measure proposals and scalar verification
- [x] Fail an explicit `perf_flint --dflash` CLI regression before implementing the diagnostic.
- [x] Validate target and draft metadata. Bind head scale in `qwen4_dflash2_gpu.rs`; capture five residuals in `flint_gpu.rs`. Feed only confirmed target inputs to the draft ring.
- [x] Compare with untapped scalar tokens on prose and code, measure proposal cost, acceptance and wall time.

### Task 2: Decide whether to promote
- [x] Check the break-even verification budget. Reject non-parity or slower paths. Document results, limits and test commands in the B390 recipe. Run release tests and diff checks.
