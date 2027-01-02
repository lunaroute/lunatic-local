# Qwen4 RTX 3090: requested-k candidate compaction

This is an **incremental** improvement over the [exact top-64 optimization](qwen4-35b-a3b-rtx3090-agentic.md), not another comparison against full-vocabulary transfers.

## Change and scope

The host sampler already uses `k = min(top_k, 64)`, with `top_k=0` meaning 64.
Both GPU candidate-reduction passes now retain that same k rather than always
selecting 64 entries. Every global top-k entry belongs to its partition/rank's
top-k, so this discards no candidate the sampler needs. The packet remains 64
values plus 64 IDs; unused slots are explicitly cleared to `-inf/u32::MAX`.

The existing Ampere/Ada Qwen4 GGUF sampled TP=2/4 gate remains unchanged.
`LUNATIC_Q4_TP_SAMPLE_ADAPTIVE_K=0` restores fixed-64 compaction;
`LUNATIC_Q4_TP_SAMPLE_TOP64=0` disables compaction entirely. Both flags default on.
Requests with effective k=64 retain the same selection count. TP=1, greedy/MTP,
HF models, other architectures, weights, logits and the host sampler/RNG are
unchanged. Signed-zero dense fallback is preserved.

## Repeated coding measurements

Same checkpoint, sidecars and Q8_0 DFlash drafter as the preceding recipe; GPU
3+4, TP=2, context 8192, chunk 2048, 512 output tokens, T=0.6, top_k=20,
top_p=0.95. Three shuffled fresh-process runs per setting, with a discarded full
control process before each repeat. Medians:

| Workload | Fixed 64 | Requested k=20 | Gain |
|---|---:|---:|---:|
| Async Python + tests | 350.45 tok/s | 355.91 tok/s | **1.56%** |
| Code patch + tests | 258.92 tok/s | 262.79 tok/s | **1.49%** |
| Tool-call JSON | 291.11 tok/s | 295.82 tok/s | **1.62%** |

All output fingerprints and sampled draft/acceptance counts matched. Prefill
was 7395.88 vs 7398.41 tok/s (+0.03%); plain decode 236.79 vs 236.58 (-0.09%).
The rebuilt default was also checked against its explicit opt-out: 1.70–2.07%
gains in that single confirmation pair, with identical outputs. Use the
three-repeat medians above, not the larger single-run numbers.

Nsight's instrumented M=8 candidate kernels fell from **250.41 to 92.28 µs**
combined per rank (dense-partition pass 190.53→68.18, merge pass 59.88→24.10).
Those are kernel timings, not whole-model speedups. The model's projection,
expert and TP communication work still dominates.

## Cached agent loop

Four fresh servers in A–B–B–A order, with the preceding recipe's exact warmup,
run ID, base seed and three append-only turns. Actual prompts were
9611/11809/14020 tokens, with 512 outputs each and context 32768.

| Turn | Fixed 64 decode | Requested-k decode | Gain |
|---|---:|---:|---:|
| 1 | 207.92 tok/s | 210.87 tok/s | 1.42% |
| 2 | 232.88 tok/s | 236.29 tok/s | 1.46% |
| 3 | 263.27 tok/s | 268.38 tok/s | 1.94% |

Median total wall time: **8.8435→8.7470 s**, or **1.10% more end-to-end
throughput**. All content/reasoning hashes, prompt/output counts and cache counts
(0/10122/12320) matched across all four runs. These small, repeatable gains are
incremental; fixed-length coding output is not a code-quality evaluation.

## Validation and reproduction

- GPU tests: 13/13. TP=2/4 covers requested k=0/1/20/40/64/100, 96-token ring
  wrap, reset, cached follow-up, seed reproducibility, acceptance counts, early
  stop and changing k on the same engine/buffers.
- GPU packet oracle covers k=0/1/2/20/40/63/64, maximum/uneven shard sizes,
  concentrated single-thread winners, ties, signed zeros, subnormals, nonfinite
  values, padding and all-invalid/fewer-than-k rows.
- CPU indexed-sampler tests: 2/2; Python harness tests: 14/14.
- CUDA-only release CLI/benchmark build and CUDA sm_120a/sm_86/sm_121a
  workspace/test check passed. `tp_vocab_top64`: 58 registers on sm_86, 62 on
  sm_121a, zero stack/spill bytes on both.

Use the prior recipe's commands with these candidates:

```json
{"baseline":{"LUNATIC_Q4_TP_SAMPLE_ADAPTIVE_K":"0","LUNATIC_Q4_TP_SAMPLE_WARP":"0","LUNATIC_Q4_FUSED_AR_HC8":"0"},"adaptive":{"LUNATIC_Q4_TP_SAMPLE_WARP":"0","LUNATIC_Q4_FUSED_AR_HC8":"0"}}
```

For HTTP, keep `LUNATIC_Q4_TP_SAMPLE_TOP64=1` throughout and vary
`LUNATIC_Q4_TP_SAMPLE_ADAPTIVE_K=0,1,1,0`. Keep
`LUNATIC_Q4_TP_SAMPLE_WARP=0 LUNATIC_Q4_FUSED_AR_HC8=0` in both arms to exclude
later optimizations. Everything else, including the exact warmup request, is
the same as the preceding recipe.

[Machine-readable results](qwen4-35b-a3b-rtx3090-adaptive-topk.json) preserve ten
timed coding processes, five discarded warmup counts, four HTTP runs, binary
and model hashes, source diffs, telemetry, fingerprints, acceptance counts and
kernel-profile aggregates. The initial screen/confirmation binary was opt-in,
so its empty baseline environment means fixed 64; the final-default and HTTP
controls explicitly set the new flag to zero. Local logs and traces are under
`/tmp/qwen4-3090-next/`.
