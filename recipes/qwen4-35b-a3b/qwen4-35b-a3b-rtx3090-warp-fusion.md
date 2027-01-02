# Qwen4 RTX 3090: exact warp selection and eight-row HC fusion

Follow-up to [adaptive requested-k selection](qwen4-35b-a3b-rtx3090-adaptive-topk.md).
The baseline already includes top-64 transfer compaction and adaptive k. These
are **additional**, paired improvements, not comparisons against an older dense
logit-transfer baseline.

## Retained changes and scope

1. **Warp-local exact top-k.** `tp_vocab_top64_warp` streams candidates through
   warp sorting/merge networks, retaining 32 entries per warp for k≤32 and 64
   otherwise, then merges the warp queues. Both selection passes retain the old
   fixed-64 packet ABI. Integer keys preserve float bits, subnormals, signed-zero
   ties, finite-value filtering and lower-global-ID tie breaking. The host
   sampler, summation order, RNG and signed-zero dense fallback are unchanged.
   Default only inside the existing `sm_86` compact path, at effective k≥20 and
   local vocabulary≥65,536. `LUNATIC_Q4_TP_SAMPLE_WARP=0` restores repeated maxima;
   `=1` forces warp selection within the eligible compact path. Small-k and tiny
   shards keep the old selector by default.
2. **Eight-row AllReduce + HC consumer fusion.** For 5–8 rows, one producer CTA
   publishes the complete small BF16 payload; one consumer CTA per row performs
   the existing BF16 sum, HC injection, RMSNorm and optional Q8 packing. CTA 0
   acquires the peer flag and fans readiness/abort out through GPU release/acquire.
   There is no PDL overlap, altered precision or changed reduction tree.
   Default only for TP=2, `sm_86`, hidden=2048, HC=4, **HostMappedPush** and supported
   output/slot geometry. `LUNATIC_Q4_FUSED_AR_HC8=0` restores separate kernels;
   `=1` forces other supported shapes/transports. Normalized hidden widths above
   2,560 fall back because the unfused norm uses a different reduction schedule.
   Legacy rows≤4 fusion remains opt-in via `LUNATIC_FUSED_AR_HC`.

Both ranks must use identical environment settings before graph capture. TP=1,
plain M=1, prefill, normal MTP defaults and other GPU architectures are unchanged.
No throughput claim is made for TP=4, PeerBarPush, RDMA, Ada or Blackwell.

## Paired whole-model results

Same existing `UD-IQ4_XS` two-shard GGUF and Q8_0 DFlash-2 drafter as the prior
recipe; 2× RTX 3090, devices 3,4, PCIe HostMappedPush, resident sharded PLE.
Block 8, shortlist 57,344, ctx=8,192, chunk=2,048, pp=2,048, 512 output tokens.
Three shuffled fresh-process repeats per arm, one discarded complete warmup
before each repeat. GPU work was serial; clocks/power were not changed.

| Sampled workload | k | Adaptive baseline tok/s | Warp + HC8 tok/s | Gain |
|---|---:|---:|---:|---:|
| Async Python | 20 | 356.11 | 365.40 | 2.61% |
| Patch/refactor | 20 | 263.06 | 269.59 | 2.48% |
| Tool JSON | 20 | 296.31 | 303.54 | 2.44% |
| Async Python | 40 | 355.24 | 366.13 | 3.07% |
| Patch/refactor | 40 | 261.37 | 269.27 | 3.02% |
| Tool JSON | 40 | 294.01 | 302.92 | 3.03% |

Greedy DFlash improved **2.0–2.2%** from HC8 alone. Plain decode differed by
−0.03% to +0.04%, and prefill by +0.07–0.08%. All token counts/fingerprints,
24-token llama.cpp fixtures and acceptance comparisons matched between arms
and repeats. Fingerprints are regression guards, not a general quality proof.
The independently repeated component sweep found HC8 +2.29–2.32% and warp-only
+0.51–0.53% at k=20. The combined table is measured, not a sum of those gains.

A separate cleaned default-on build was checked against both opt-outs, with the
experimental graph/readback paths and head-capture hook removed. Its single
confirmation pair is recorded separately, not mixed into the primary medians.

## Cached HTTP agent loops

Fresh-server **A–B–B–A**, one discarded warmup request per server, one agent,
three append-only turns, ~9.6K–14K prompt tokens, 512 output tokens/turn,
`temperature=0.6`, `top_p=0.95`, seed 42. Model, port, warmup text, run ID and
history construction follow the [preceding HTTP recipe](qwen4-35b-a3b-rtx3090-agentic.md#reproduce-the-http-comparison).
Set the selected top-k in **both** the warmup and measured requests.

| k | Turn | Baseline decode tok/s | Combined decode tok/s | Gain |
|---|---:|---:|---:|---:|
| 20 | 1 | 209.97 | 215.11 | 2.45% |
| 20 | 2 | 235.21 | 240.57 | 2.28% |
| 20 | 3 | 266.96 | 273.20 | 2.34% |
| 40 | 1 | 208.37 | 213.91 | 2.66% |
| 40 | 2 | 258.96 | 265.54 | 2.54% |
| 40 | 3 | 304.02 | 311.88 | 2.59% |

Median complete-loop wall time: **8.7685→8.6280 s** at k=20 (**+1.63%** end-to-end
throughput), **8.3605→8.2130 s** at k=40 (**+1.80%**). Content/reasoning hashes,
output/prompt token counts, finish reasons and cache-hit counts matched within
each comparison. A second k=20 A–B–B–A validates the cleaned build's **unset-flag
defaults**, and is kept separate in the JSON.

## Kernel measurements and rejected experiments

At M=8, actual local vocabulary=124,160, both selection passes, CUDA events:

| Effective k | Repeated maxima µs | Warp selector µs |
|---|---:|---:|
| 20 | 85.87 | 47.41 |
| 40 | 159.70 | 63.82 |
| 64 | 247.70 | 63.74 |

These microbenchmarks are not whole-model speedups. Small-k warp selection was
slower, hence the default gate. Final selector resources: 44/48 registers on
sm_86/sm_121a, 6,144 B shared. HC8: 48/64 registers, 516 B shared. Both entrypoints
have **zero stack/spill bytes** on both architectures.

Rejected rather than shipped:

- Legacy small-row fusion: ~3.2% slower plain decode, sampled workloads flat.
- First HC8 design: multiple producer CTAs and their system fences regressed
  sampled decode ~3.2%. Replaced by the single-producer design above.
- Async D2H, mapped-host final packets and sampling-tail graphs: neutral or
  slightly slower in the initial same-output screen. Removed, including flags,
  graph caches and staging buffers; the existing graph protocol stays intact.
- **Canonical Q6K LM-head screening:** Q6KP rescoring is not bit-compatible with
  canonical M8 arithmetic, so it was not substituted. A separate feasibility
  kernel propagated conservative intervals through the canonical FP32 operations.
  All tested canonical logits were contained. On one captured real M8 input and
  both vocabulary shards, full dense head cost **0.399–0.400 ms**, qh-only bounds
  **1.164–1.165 ms**, cached-high4 bounds **1.155–1.156 ms**, before seeding,
  compaction or exact rescoring. Qh-only pruned nothing; high4 was selective but
  too expensive. These are **per-rank oracle kth thresholds**, not a tested global
  threshold-exchange algorithm. Rejected this implementation, not a claim that
  all exact screening algorithms are unprofitable. No screening/capture code
  remains in production; sources and measurements are archived in the JSON.

## Verification and reproduction

- GPU: 10 TP2/4 engine tests, 3 existing top-k tests, 7 warp-selector tests,
  one explicit two-GPU HC fusion regression; 3 indexed/mixed host-sampler tests.
- Warp tests compare every intermediate packet against both the old kernel and
  an integer CPU oracle, including k=0/1/2/8/16/20/31/32/33/40/63/64, maximum and
  uneven widths, 16 rows, concentrated winners, ties, both zero signs, subnormals,
  nonfinite inputs, padding, overflowed IDs and invalid/fewer-than-k rows.
- HC compares separate kernels bitwise: direct and graph replay, ring reuse,
  zero/half-ULP/subnormal inputs, all output modes, default/opt-out gates and abort.
  HostMappedPush passed; PeerBarPush was unavailable and skipped explicitly.
- Python harness tests: 14. CUDA-only release build and multiarchitecture
  sm_120a/sm_86/sm_121a workspace/test check, CPU and Vulkan CLI checks.

```bash
CUDA_SM=sm_86 cargo build --release --locked --no-default-features \
  --features cuda --bin perf_qwen4 --bin lunatic-local
```

Candidate JSON (the baseline includes the earlier adaptive-k optimization):

```json
{"baseline":{"LUNATIC_Q4_FUSED_AR_HC8":"0","LUNATIC_Q4_TP_SAMPLE_WARP":"0"},"default":{}}
```

```bash
python3 scripts/bench_qwen4_3090.py --model <gguf> --draft <dflash.gguf> \
  --candidates candidates.json --devices 3,4 --tp 2 --coding --sampled \
  --sample-top-k 20 --gen 512 --pp 2048 --repeats 3 \
  --warmup-process --require-identical --out <fresh-directory>
# Repeat with --sample-top-k 40 and another fresh output directory.
```

The harness rejects inherited tuning flags. Put opt-outs in **both** candidates
when isolating an older optimization. For HTTP, keep top-64/adaptive selection
on in both arms and set `LUNATIC_Q4_FUSED_AR_HC8` and `LUNATIC_Q4_TP_SAMPLE_WARP`
together to `0,1,1,0`; alternatively leave both unset in the optimized arm to
check the defaults. Do not inherit the older recipe's adaptive-k opt-out.

[Machine-readable results](qwen4-35b-a3b-rtx3090-warp-fusion.json) contain primary
and confirmation trials, rejected screens, hashes, model manifest, metadata,
telemetry, acceptance lines, HTTP records, validation and prototype sources.
Local logs remain under `/tmp/qwen4-3090-wild/`. Older prototypes defaulted these
flags off, so their empty environments are baselines; the final controls use
explicit opt-outs. No profile-instrumented run contributes to throughput tables.

Research motivation: [warp-local selection/FAISS](https://arxiv.org/abs/1702.08734)
and [AllReduce-consumer fusion](https://docs.vllm.ai/en/v0.22.1/design/fusions/).
Neither their hardware results nor theoretical screening arguments were treated
as RTX 3090 performance evidence.
