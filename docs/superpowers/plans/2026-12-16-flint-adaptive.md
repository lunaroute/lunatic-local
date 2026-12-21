# Flint adaptive verification implementation plan

> **For agentic workers:** Use superpowers:executing-plans inline.

**Goal:** Bound speculation losses and test opportunities to share weight reads under the B390 lossless design.

**Architecture:** Benchmark-only Linux Xe Vulkan. Keep scalar and fixed-pair controls. Use observed prompt decode cost and recent verified progress, not future reference IDs, to switch to native decoding for the remainder of a generation. Never commit rejected draft inputs.

- [x] Test CLI guard and decision boundary. Implement adaptive fallback in `perf_flint` and `FlintGpu::benchmark_dflash`. Check scalar continuation and compare raw, chat and long workloads.
- [x] Measure overlap of adjacent top-six expert IDs on actual predictions. Bound potential benefit before adding dispatches.
- [x] Compare a four-token dense weight stream against four independent GEMVs and scalar target outputs. Benchmark short and high-acceptance cases. Discard variants without repeatable benefit.
- [x] Verify integration, release tests and document accepted and rejected measurements. No server default change.

Ruling: keep both widths opt-in and use 24 rounds before fallback. Sixteen rounds cut off a high-acceptance stretch on the long prompt. The larger grace period costs extra speculative work when acceptance stays low. See `recipes/flint-v1.1/flint-v1.1-arc-b390.md` for timing and rejected expert reuse. Release: 176 passed, 35 ignored. Live CLI integration: 4 passed.