# Qwen4 Arc B390 sampled inference implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Outcome:** [Results and reproduction steps](../../../recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md#seeded-responses-benchmark). This is the original experiment plan, not a list of pending changes. The cached output allocation replaced the proposed AVX2 path; the SIMD16 and native Xe experiments stayed out of the production build. Long-prompt comparisons used paired logits rather than divergent text.

**Goal:** Reduce sampled Qwen4 latency on the B390 without changing the generated tokens or the interface used by Pi.

**Architecture:** Keep the Intel Vulkan graph and the existing RNG. Change how the CPU reads scores and how verification produces them. Compare further GPU specializations against this faster baseline, not against the original combined result.

**Tech Stack:** Rust 2024, Vulkan/ANV, GLSL, x86-64 AVX2; separate native Xe3 research uses Intel Level Zero and ocloc.

**Spec:** [Qwen4 sampled decode on the Arc B390](../specs/2026-12-20-qwen4-b390-sampling-design.md)

## Global Constraints

- `perf/qwen4-arc-b390`, separate from the local `crates/serve/src/http.rs` change. Use path-limited commits. Preserve existing sidecars, software defaults, and the original launcher.
- Test on AC, 32,768 context, one slot and one MTP proposal, one GPU process at a time. Stop only the identified idle launcher, then restore it. Don't compare different GGUFs as before/after.
- No change to tensor precision, sampling, cache state, tool semantics, fallback backend coverage or `.qsc`. No required new native libraries. Do not ship the scratch tree in `target/xe-spike`.

## Review Focus

1. Unaligned slices, partial final vectors and zero-length reads must not touch adjacent data.
2. Cached or non-Intel memory and CPUs without AVX2 must keep the normal copy path.
3. A padded verification must not expose stale scores, including after a larger previous request.
4. Greedy verification, prefix restore and MTP draft must not inherit sampling state.
5. The same seed and long code prefix must be tested twice on the baseline before deciding whether a change is equivalent.

---

### Task 1: Reproducible end-to-end gate

**Files:** `scripts/bench_qwen4_b390.py`, `recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md`.

**Interfaces:** Consume loopback `/v1/responses` SSE. Produce JSON per case with `case`, `tokens`, `cached`, `sha256`, `ttft_ms`, `decode_tps`, `wall_tps`; compare only matching token counts and output hashes. Keep prompts and seed fixed, never read user session files.

- [ ] Test the comparison function on two completed equal streams and a truncated or divergent stream. Assert `compare(a,a)` succeeds, `compare(a,b)` fails on a changed hash, and a missing terminal event fails even if the text matches. Run `python3 scripts/bench_qwen4_b390.py --self-test` before adding the parser; expect the comparison to fail.
- [ ] Implement the gate with the Python standard library. Count generated tokens from terminal usage, not SSE deltas. Time from first to last text delta and separately from request start to terminal. Use the spec's short and long workloads, seed 42, reasoning off, and a fresh process for each arm. Save actual input text once for both builds where the repository itself provides the prompt.
- [ ] Build `cargo build --release --locked -p lunatic-local --bin lunatic-local --bin perf_qwen4`; keep the baseline binary. Verify self-test and run two unchanged baselines on both GGUFs. If the long case diverges, compare identical forced token prefixes and logits before attributing output changes to a candidate. Establish repeatability or block rollout.
- [ ] Commit only the harness and recipe after verifying the failure and success paths.

### Task 2: Eliminate slow write-combined reads and redundant copies

**Files:** `crates/vk/src/pipe.rs`, `crates/model/src/qwen4_gpu.rs`, `crates/vk/tests/probe.rs`.

**Interfaces:** Preserve `Gpu::read_buf_at(&self, buf: &Buf, off: u64, out: &mut [u8]) -> Result<()>` and `Qwen4Gpu::step_verify_slice` results. Use the gate from Task 1.

- [ ] Add a B390 readback check against a known byte sequence for offsets 0, 1, 32 and lengths 0, 31, 32, 4095, 4096, 4097, 1,986,560; keep guards around an unaligned destination. Include a GPU-written pattern. Add an ignored hardware throughput check comparing median latency to ordinary copying from the same mapped allocation. Run `cargo test --release --locked -p vk --test probe readback -- --include-ignored --nocapture`. Expect the fast path to miss the speed threshold before optimizing; never make a noisy timing test mandatory in CI.
- [ ] Restrict optimization to large, aligned reads of uncached, coherent, host-visible Intel UMA memory. Preserve checked bounds, synchronization and host visibility checks. Use runtime AVX2 detection and a private target-feature function with `_mm256_stream_load_si256` and unaligned stores; copy only whole vectors and use the normal copy for the remainder. Document ordering and alignment. Compare against a host-cached coherent output-only allocation before keeping unsafe code. Do not change upload policy.
- [ ] In `step_verify_slice` resize the caller's logit vector to `n * vocab` and read those rows directly. Exercise `8 -> 3 -> 2 -> 1` rows in `crates/model/tests/qwen4_q4km.rs`, comparing live rows with independent reference steps. No per-round padded scratch copy.
- [ ] Rerun the readback check and Task 1, require exact bytes and matching seeded output on both models. Commit only these paths if measured performance improves.

### Task 3: Single-pass sampled Q6KP verification

**Files:** `crates/model/src/qwen4_gpu.rs`, `crates/model/tests/qwen4_q4km.rs`, `crates/kernels/tests/q6kp_screen.rs`.

**Interfaces:** Preserve `step_verify_slice` predictions, full scores and state. Reuse the existing Q6KP full-logits and two-stage argmax pipelines, and the Task 1 benchmark.

- [ ] Add coverage with a Q6_K output tensor, vocabulary >=16,384 and K divisible by 256. A 256-token synthetic model alone cannot hit this path. Assert one head per sampled M=2, equal logits to the standalone full head and equal predictions to screened M=2, including ties. Alternate sampled and greedy across reset/restore and reject a draft before a subsequent step. Run `cargo test --release --locked -p model --test qwen4_q4km -- --test-threads=1`; expect the double-work check to fail first. Check actual device selection, not just skipped tests.
- [ ] Separate the trunk schedule from its terminal projection. Record the alternative using the same trunk steps and pipes; do not duplicate uploaded weights, build another trunk, or depend on magic step counts. Select it only for eligible full-score M=2 requests without layer dumps. Eliminate the second head submission only in that case. Keep M=1 standalone, M>=4, MTP draft and non-Q6KP paths unchanged unless independently measured.
- [ ] Rerun the model test, `cargo test --release --locked -p kernels --test q6kp_screen`, and the Task 1 gate. Check the scalar last step, padded batches, cached continuation and greedy parity. Commit if faster than Task 2 alone and no output drift.

### Task 4: Xe3 dispatch decision and release evidence

**Files:** `crates/kernels/tests/inkling_ops.rs`, `crates/kernels/src/qwen4.rs`, `crates/vk/shaders/gemv_q8.comp`, `crates/model/src/qwen4_gpu.rs`, Arc recipe above. Only change production dispatch if this stage independently passes.

**Interfaces:** Keep the existing Q8 buffer and push-constant layouts. Consume the Task 3 binary as the baseline. No Level Zero code in the production build.

- [ ] Add a separate B390 comparison for 8,192 rows by 256 inputs, M=1/2, against stock SIMD32. Assert identical result bits for adversarial signed codes, varied scales and random inputs, and test the fallback for mode 1, K=512, M=4/8 and devices without controllable SIMD16. Run `cargo test --release --locked -p kernels --test inkling_ops q8 -- --nocapture`; expect no fast dispatch in the initial profile.
- [ ] Trial two lanes per block, 16 per row, 16 rows per 256-thread group, only on supported Intel Qwen4 store-mode projections. Do not alter existing subgroup assumptions elsewhere. Keep the shader out of the final diff if end-to-end gains are below run variability or numerical differences remain.
- [ ] Run `cargo test --release --workspace --locked -- --skip bench_` serially on the GPU. Run `perf_qwen4 --ctx 32768 --model FILE --parity --profile --gen 128` and the SSE gate in alternating orders. Require matching hashes, no reproducible greedy slowdown and improvement for sampled code. Document all arms including negative results and commit retained paths. Restore the user server and confirm model ID/context and tool name over SSE.
- [ ] Record the native follow-up separately: time complete resident Xe3 layers, using SIMD16 at K=256 and SIMD32 at K=2048, against tuned Vulkan. Include barriers, host waits, memory, and bit comparisons. A faster standalone kernel is not justification for switching APIs per dispatch or for a full backend rewrite.
