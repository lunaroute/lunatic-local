# Qwen4 sampled decode on the Arc B390

**Final implementation:** the [server measurements and archived runs](../../../recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#seeded-responses-benchmark) supersede the exploratory rates below. On Intel UMA, a coherent, host-cached allocation for GPU-written logits beat the AVX2 prototype without changing upload buffers. Keep that allocation, live-row readback and the single-pass sampled M=2 head. Neither the SIMD16 Q8 trial nor Level Zero is enabled in the server.

## Goal and scope

Make local Pi turns faster on the Core Ultra X7 358H at 32,768 context, keeping the Responses API, the GGUFs, the sidecar format and sampling semantics unchanged. Primary workload: Mix-33G with embedded IQ4_NL PLE and one MTP draft. Cross-check UD-IQ4_XS with separate PLE. Start with the latency paid every time two tokens are verified, not the highest tokens/s obtainable from repeated prompts. Keep greedy, no-draft, prompt lookup, long contexts and decision evaluation working. No permanent power or memory settings, re-quantization or required oneAPI dependency.

## Evidence from the exploratory build

Base: 5b31552 plus the local SSE tool-name fix in both arms. Mesa 26.3.1, AC, performance profile. `perf_qwen4 --ctx 32768 --profile --parity --gen 128` measured 20.85 / 19.80 GiB GPU allocation for Mix / IQ4_XS, and plain vs MTP matched on both. Grouped Q8 GEMVs accounted for 56% / 31% of the isolated M=1 category sums. These isolated timings do not equal time in the live graph. The Mix weight stream alone is roughly 2.84 GB per greedy token (8 of 256 routed experts, screened output, no MTP, no KV traffic). Even 100 GB/s only buys ~35 plain tok/s before overhead. Avoid redundant work or share it across tokens.

* A pair of 248,320-element f32 logit rows occupies 1,986,560 bytes. On a mapped Vulkan buffer the existing copy took 6.65 ms; AVX2 streaming loads with unaligned destination stores took 0.18 ms (40 copies, medians, byte checked). This is a CPU read from write-combined memory, not PCIe. The host already waits for the GPU. Keep that synchronization.
* In sampled M=2 verification Q6KP first screens for argmax, then reads the output matrix again for exact logits. Greedy needs only the first result; sampling needs the second. The full-logits plus exact argmax schedule already used at M>=4 is a useful alternative for M=2. Neither the MTP draft head nor the RNG needs to change.
* An isolated native Level Zero command list ran a PTL binary compiled with `ocloc`; disassembly showed DP4A. Compared against the existing Vulkan Q8_0 kernel, with synthetic signed weights and independent f64 reference (maximum absolute error <0.00002), rotating 48 short or 6 long matrices. Median of four runs, each 10 warmups and 100 timed whole lists, synchronized wall microseconds per matrix including barriers:

|Rows x K, M|Vulkan current|Vulkan short SIMD16|Level Zero SIMD16|
|---|---:|---:|---:|
|8192 x 256, 1|26.74|25.15|22.47|
|8192 x 256, 2|33.22|25.89|23.49|
|12288 x 2048, 1|274.09|unchanged kernel|258.33|
|12288 x 2048, 2|274.24|unchanged kernel|258.24|

On the same inputs, K=256 SIMD16 matched Vulkan at M=1 and 2, as did K=2048 SIMD32 (259.00 / 260.34 µs). K=2048 SIMD16 changed the reduction order and differed from Vulkan by up to 0.00002289. Do not use that variant for exact results.

These compare implementations, not just API overhead: code generation, subgroup width, memory and barrier behavior differ. They are not full-model Level Zero rates or proof of bit parity. K=256 needs 16 lanes for eight Q8 blocks, not 32; reducing only within those lanes recovers most of the short-shape improvement without changing runtimes. K=2048 is close to measured streaming bandwidth already. The existing Vulkan backend replays pre-recorded commands.

## Server experiment (not production defaults)

Use fresh servers with `--ctx 32768 --no-mmproj`, temperature 1/top-p .95 for code, .7/.8 for prose, top-k 20, seed 42, reasoning off. Warm up with 24 tokens listing US states. Stream `/v1/responses` on loopback. A = baseline; B = AVX2 readback + unpadded vector reuse + single-pass M=2 head + short Q8 SIMD16. Two runs per arm (ABBA Mix, BAAB IQ). Mean (tokens−1)/(last−first delta seconds), **not** wall throughput. Each case matched text fingerprints and output token counts across all four runs for its model.

|Case|Mix A → B (tok/s)|IQ4_XS A → B (tok/s)|
|---|---:|---:|
|128 sampled code|22.16 → 30.07|27.67 → 33.44|
|128 sampled prose|20.34 → 27.29|24.71 → 30.49|
|96 greedy code|33.53 → 34.04|40.65 → 36.46|

Code: `Write a complete Python implementation of a thread safe LRU cache with TTL and detailed unit tests. Start with imports. No explanation.` Prose: `Write an in-depth technical essay of at least 1000 words explaining how modern databases use B-trees, transactions and write-ahead logs.` The Mix code wall rate including TTFT was 21.40 → 27.90 tok/s. The IQ greedy drop did not reproduce in a dedicated ABBA with four greedy requests per server: 48.05 → 47.94 median, eight observations per arm. Laptop power and prompt history matter. No claim of a greedy win.

For the long case concatenate the baseline `crates/model/src/sample.rs` and `crates/vk/shaders/gemv_q8.comp` bytes, without another separator. Frame as `Review this inference code in detail, giving ten specific examples with detailed fixes.\n{src}\nFocus on correctness.` then change only `correctness` to `optimizations`. Both had 9,440 prompt tokens and the second reused 8,192. **Two unchanged baseline processes diverged on 256-token seeded output** (cold text SHA-256 prefixes `4c2cef3b2f0dc59e`, `fd59f4202bf7e48e`). The candidate also diverged. Do not use those rates as like-for-like. Sparse QSA selection uses unordered atomic insertion; investigate it as a hypothesis, not an established cause. A separate instrumented test ran the single-pass M=2 path, then recomputed the standalone full head on the same activations and copied with the original CPU read. Across two 128-output-token long requests (cold and cached), **all 68,039,680 f32 logits matched bit-for-bit in 137 paired rounds** and each reported argmax had the maximum score. This isolates output-head and readback correctness; it does not establish full-model parity or explain baseline variability.

## Approaches evaluated

1. **Remove measured waste in the existing path first.** Use runtime-gated AVX2 loads for aligned, large readbacks on Intel UMA, with ordinary copies for tails and unsupported targets. Read just the live rows into the existing vector. Record a second M=2 ending, not another collection of model weights or pipelines. Use it only for requested full logits on eligible Q6KP paths. Leave screened greedy, layer dumps and non-Q6KP alone. Compare directly against the existing full-logit computation. Preserve the returned argmax contract even where the sampler ignores it.
2. **Compare specialized Vulkan and direct Intel compute.** Try SIMD16 only for the short Q8 shape on supported Xe devices; never force a 16-wide subgroup on a 32-lane reduction. Keep only independently measured changes that improve end-to-end latency with parity. Treat a repeatable native benchmark as a separate research deliverable. Before integrating a native backend, measure a complete layer with its dependencies, including any cross-runtime synchronization. No per-GEMV runtime crossing, raw DRM command generator or duplicate resident weights on this 30.9 GiB machine.
3. **Defer speculative offloads until justified.** CPU VNNI and XMX/DPAS do not remove the need to read weights; CPU and GPU share bandwidth and package power. The small draft depends on target states, so an NPU port needs evidence that its latency, data conversion and synchronization beat the in-place draft. Likewise CPU top-k selection is small next to the readback. Don't change its tie-breaking, nonfinite handling, or RNG progression for a microbenchmark win.

## Follow-up: native Xe3 resident projections

The direct Level Zero experiment now includes a dependency between two full linear layers: Q8 HC up (8192×256, SIMD16), four-stream sigmoid gate mix with Q8 activation quantization (SIMD32), and Q8 QKVZ (12288×2048, SIMD32). This tests the projection chain, **not a whole transformer block**: no recurrence, attention, experts, sampling or runtime interop. The production graph stays on Vulkan.

Six distinct resident weight pairs, synthetic signed codes and scales, shared Gaussian normalized-stream inputs. One pre-recorded list per M, 18 dispatches with barriers between kernels, one host submit and completion wait per list. Requested buffer bytes: 174,976,576 Level Zero shared vs 174,976,580 Vulkan (4-byte dummy binding). Exclude setup, compilation and correctness reads. Four alternating runs, each with 10 warmups and 100 timed lists. Median of run medians, synchronized µs per chain:

|M|Vulkan SIMD32|Vulkan SIMD16 up only|Level Zero SIMD16 up only|
|---|---:|---:|---:|
|1|302.46|300.35|283.78|
|2|309.92|302.99|288.70|

The first OpenCL implementation using division and `native_exp` produced the same packed activations but different scales and up to 7.63e-6 absolute output error. Matching ANV with `native_recip(1 + native_exp2(-gate * log2(e)))`, explicit FMA accumulation and multiply by the rounded reciprocal of 127 matched all five outputs (up, mixed, codes, scales, QKVZ) bit-for-bit for both M on this fixture. This is not a guarantee for other inputs or compiler versions. The 4.7–5.5% latency reduction over tuned Vulkan does not include crossing APIs. No per-layer handoff or native runtime dependency was added.

## Acceptance

Use alternating baseline/candidate processes one at a time, identical model, prompt, seed, sampler, context and draft depth. Compare generated text and token counts, cold prompt latency, cached prefix length, decode and wall throughput separately. Report variability, not just peak rates. Exercise Q6KP and fallback M=1/2/4/8, padded and rejected batches, repeated calls, and exact CPU readback including non-vector tails. Reject a default change that alters outputs or causes a reproducible greedy regression. Keep the pre-existing HTTP edit out of performance commits. No automatic deployment of research builds.
