# Flint Xe verification implementation plan

> **For agentic workers:** Use superpowers:executing-plans inline. Steps use checkbox syntax.

**Goal:** Verify two consecutive tokens with scalar-equivalent Q8 activations, under docs/superpowers/specs/2026-12-15-b390-lossless-design.md.

**Architecture:** Build extra dense and router pipelines only for the Flint NVFP4 Xe probe. Share each dense weight read over two tokens and batch independent expert, norm, attention and argmax work. Keep the original split-K arithmetic. A rejected second input is overwritten at its original position and never committed to the drafter. Use scalar for the tail.

**Tech stack:** Vulkan, Rust, perf_flint, local Q8_0 DFlash2 and NVFP4 Flint.

### Task 1: Kernel and dispatch
- [x] Fail a paired dense test against independent scalar calls. Implement shared NVFP4 reads and per-token offsets in the Vulkan shaders. Run release GPU tests.
- [x] Build opt-in pair schedule and scratch in flint_gpu.rs. Reject incompatible hardware, quantizations and insufficient ring padding.

### Task 2: Verification and timing
- [x] Exercise real draft acceptance, rejection, scalar tails and SWA wrap against scalar tokens. Compare the same prompts, separate verification and drafting times, and retain server defaults unless lossless and faster.
- [x] Run release suite, document results and commit by path.