# Arc B390 model sweep

## Goal and scope

Extend the Qwen4 [measured, output-checked approach](../../../recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#seeded-responses-benchmark) to the other supported workloads on the Core Ultra X7 358H / Arc B390. The deliverable is a reproducible before/after result per checkpoint, including negative results, plus only the changes that improve the actual workload. There is no presumed 30–40% gain.

Use `d1b7395` as the initial reference. This includes the newly catalogued Vulkan Hy-MT3 engine. Re-establish each group's baseline on that PR's actual base if main changes. The sweep covers representative weights per model, not every quantization or every model fine-tune:

| Group | Checkpoints | What matters |
|---|---|---|
| Qwen dense and MoE | 3.5-4B and 9B Q4_K_M, 3.5-35B-A3B MTP UD-IQ4_XS, 3.6-27B IQ4_XS, 3.6-35B-A3B and 3.8-27B UD-IQ4_XS | Sampled coding and prose, prefill, greedy, supported speculation, prefix reuse and tool calls |
| Other generators | Inkling-2-Mini UD-IQ4_XS, Flint v1.1 NVFP4, Muse Glimmer 1.5 30B official Q4_K | Same server tests where supported; separately compare greedy and draft verification on each engine's own harness |
| Nemotron | 3-Nano-4B and 3.5-Decision-8B Q4_K_M | Text generation for Nano; per-question and batched latency plus probability and order invariance for Decision |
| Speech | Cohere Transcribe 2.0 Nano and Full, Nemotron 3.5 ASR Streaming 0.6B, Whisper Large v3 Turbo and Large v3 | Cold and warm latency, partial/committed streaming latency, transcript and timestamp parity; CPU comparison for Cohere only |
| Translation | Hy-MT3-1.8B Q4_K_M | Interactive and batched translation, cached prefixes, throughput and output fingerprints |

Exclude Qwen4 except as a regression control. Lightning and Super exceed the 23.16 GiB effective heap at the tested presets. Do not extend hardware support, force a different quantization, or market a CLI result as HTTP support.

## Approaches

- **Chosen: sequential, profile each engine.** First measure transfer, redundant output work and GPU dispatch costs. Reuse `Gpu::alloc_readback` for GPU-written, CPU-read results as warranted. On XMX, Qwen3.x samples one token at a time; its full-score shortcut is gated by a different matrix shape. Evaluate that shortcut separately from allocation. Inkling reads preceding padded rows for a single slot. Speech usually returns token IDs, not full vocabulary scores. These are different hypotheses.
- **Uniform allocator change** is smaller but would change uploads, scratch and KV traffic without evidence and miss duplicated projections. Do not change the global allocation default.
- **Native-first replacement** could save dispatch overhead but creates a runtime dependency and synchronization risk. Instead benchmark a connected resident Level Zero chain against the matching Vulkan shapes, not repeated API handoffs. Consider SIMD16/32, DP4A, XMX and CPU VNNI only on measured hot paths, with explicit subgroup requirements and unchanged accumulation/quantization. No mandatory oneAPI dependency.

## Evidence and release rules

- Use AC, one GPU process and one model at a time. Budget from actual GGUF metadata and free host memory before serving. Retain `.qsc` and `.asrc`, existing power and memory limits and the user's launcher. Stop only a verified idle local Qwen4 process during exclusive runs, restore it on exit, and check the same model, context and Pi `read` call afterwards.
- Compare like for like: same weights, build options, cache state, precision, prompts, seed, sampler, draft settings and context. Default to 32,768 capacity and one slot for general text; record smaller safe limits and keep them identical in each pair. No changing defaults to make a measurement pass.
- Compare fresh processes in A/B/B/A order after warmup. Record per-run inputs, output hashes, token and cache counts, first-token and wall latency, decode throughput or the appropriate domain metric. Separate cold prefill, warm follow-ups and greedy controls. Only claim a gain if both paired comparisons improve beyond observed repeat noise; repeat inconclusive comparisons or report them as inconclusive. Reject incorrect, truncated or mismatched runs; where the baseline varies, use identical-input intermediate comparisons for diagnosis, not a text speed claim.
- Keep sampling RNG, score precision, rollback, prefix state, decision layouts, transcript timing semantics, tool behavior and backend fallbacks. Validate candidate logits bit-for-bit for identical activations. Do not loosen tolerances or hide failures. Reproduce the two existing Nemotron-H failures on the current base before drawing conclusions; investigate before shipping affected changes.
- Keep exploratory binaries and traces in ignored `target/b390/sweep/` or `target/xe-spike/`. Publish only compact measurements, reproduction steps, tests and retained changes. Review and submit independently by group; require green CI for the exact PR head before squash merging. No unrelated fixes or bypasses.
