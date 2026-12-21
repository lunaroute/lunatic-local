# Arc B390 lossless inference tuning

Optimize sustained single-user generation on the X7 358H with 30 GiB shared RAM, starting with Qwen4-35B-A3B UD-IQ4_XS. Follow with Qwen3.8 27B, Qwen3.6 35B and 27B, Qwen3.5 35B and 4B, Inkling-2-Mini and Flint v1.1. Keep the local quantizations, output semantics, and other backends intact. No approximation in the baseline or defaults.

## Approaches

Use measured kernel profiles and end-to-end comparisons, not flag sweeps alone (limited to current paths) or speculative-first tuning (hides the target cost). Establish bandwidth and native decode first, then tune verification, drafting and rollback against that faster baseline. Choose kernels only after profiling. Streaming bandwidth divided by active bytes/token is an optimistic bound, not a speed guarantee.

## Acceptance

Use the existing Vulkan harnesses. Compare warmed repeated runs on the same prompts and contexts, including long context, prose and code. Check greedy tokens, perplexity, rejection and state replay before retaining improvements. Report prefill, native and speculative wall throughput, acceptance and memory separately. Avoid loading beyond available physical memory or the GPU heap. Preserve sidecars and desktop processes. Report unavailable weights or insufficient memory rather than substituting another workload silently.
