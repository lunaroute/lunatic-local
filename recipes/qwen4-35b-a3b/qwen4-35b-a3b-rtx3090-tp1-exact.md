# Qwen4 RTX 3090: exact TP=1 decode refinements

This follows the [TP=2 warp/fusion work](qwen4-35b-a3b-rtx3090-warp-fusion.md),
but targets a different path: TP=1 already samples on the GPU. There is no
full-logit host transfer to remove. These changes preserve the existing weights,
projection accumulation order, GPU sampler, seeds and sampled outputs.

## Controlled whole-model results

One RTX 3090 (GPU 3), `Qwen4-35B-A3B-UD-IQ4_XS` with its Q8_0 DFlash-2 drafter,
HostPread PLE, context 8192, chunk 2048, 512 generated tokens, temperature 0.6,
top-k 20, top-p 0.95, seed 7632647173703958409. Every round discarded a warmup;
five configurations ran serially in shuffled order for three rounds. No clock,
power, precision or drafting-policy changes. Tables use medians, not best trials.

| Workload | Previous path (tok/s) | Combined (tok/s) | Gain |
|---|---:|---:|---:|
| Sampled DFlash, async Python | 338.23 | 344.10 | 1.74% |
| Sampled DFlash, patch/refactor | 190.13 | 193.28 | 1.66% |
| Sampled DFlash, tool JSON | 272.70 | 277.54 | 1.77% |
| Greedy DFlash, async Python | 375.41 | 380.54 | 1.37% |
| Greedy DFlash, patch/refactor | 220.66 | 223.75 | 1.40% |
| Greedy DFlash, tool JSON | 255.11 | 258.70 | 1.41% |
| Plain sampled, async Python | 192.73 | 195.27 | 1.32% |
| Plain greedy | 200.34 | 200.50 | 0.08% (flat) |
| Prefill, 2048 tokens | 6560.00 | 6556.48 | -0.05% (flat) |

Combined sampled DFlash MAD was 0.27 / 0.03 / 0.07 tok/s, versus baseline
0.22 / 0.01 / 0.16. Individually, the Q5_K projection gained 0.88–0.93%, HC
0.43–0.54%, and sampler 0.30–0.46% on sampled DFlash. The sampler alone gained
1.25% on plain sampled async Python. All candidate token counts/fingerprints and
24-token reference fixtures matched. Fingerprints guard regressions; they are
not a quality evaluation or a claim that DFlash equals plain M=1 decoding.

After removing losing exports and narrowing/enabling the defaults, an independent
two-repeat **unset-default** confirmation measured **1.31–1.43%** sampled DFlash,
**1.00–1.13%** greedy DFlash and **1.09–1.20%** plain sampled gains. Prefill was
-0.21%, plain greedy -0.11%. Those runs are separate, not pooled with the primary
sweep above: the practical result is a modest ~1–2%, not a large TP=1 speedup.
Original pre-experiment and final token fingerprints matched across all workloads.

### HTTP, three append-only agent turns

Fresh servers in A–B–B–A order, one discarded warmup per server, 32K context,
8K base text plus 1K growth per turn, 512 output tokens, temperature 0.6, seed 42.
Content/reasoning SHA-256, prompt/output/cache counts and finish reasons matched.

| Sampling | Baseline wall (s) | Optimized wall (s) | Wall reduction | Per-turn decode gain |
|---|---:|---:|---:|---:|
| k=20, repeat confirmation | 9.8665 | 9.7665 | 1.01% | 1.40–1.41% |
| k=40 | 9.9505 | 9.8580 | 0.93% | 1.27–1.34% |

The first k=20 ABBA set was nonstationary: baseline 10.385 s initially versus
9.951 s at the end. Its cause was not established. It is retained in the artifact
but not pooled into the table; a separate full ABBA repetition is shown instead.
The JSON also separates the initial one-repeat screen, primary three-repeat
comparison, final unset-default confirmation and TP=2 old/new regression check.
The cleaned binary with flags **unset** confirmed k=40 HTTP wall time
9.9630 → 9.8715 s (-0.92%), with 1.30–1.33% faster per-turn decode and identical
outputs/cache counts.

## Retained implementation and narrow defaults

All three defaults require `sm_86`, TP=1, PP=1 and hidden size 2048. They do not
turn on for Ada, Blackwell or other engines. Set an individual flag to `0` to
restore its preceding path; unset or `1` enables it only inside its guards.

- **`LUNATIC_Q4_TP1_Q5_M8`:** the GDN QKV projection uses
  `qsc_gemv_q5k_m8_k2048_coal` only for canonical Q5_K, M=8, N=12288, K=2048,
  prequantized activations and F32 output. Static M/K remove runtime predicates
  while preserving the lane/lane+32 iteration, nested FMA and XOR reduction.
  Eight-block launch bounds keep 64 registers without spilling.
  `LUNATIC_COAL_M16=0` also disables this specialization.
- **`LUNATIC_Q4_TP1_HC_M8`:** exact-eight-row Q6_K HC up/mix for embedding 2048,
  HC=4, low rank 256. The existing stream accumulation, sigmoid, normalization,
  BF16 and Q8 conversions remain unchanged; other row counts use the old kernel.
- **`LUNATIC_Q4_TP1_SAMPLE_COMPACT`:** only vocabulary/stride 248320, rows 1–8,
  top-k 2–64, finite valid sampling parameters, temperature >1e-5 and no presence
  penalty. Other geometries/rows/configurations keep the dense GPU sampler.
  Two GPU selection passes retain k candidates in a fixed 64-value/64-ID packet.
  The first pass checks **every valid logit**, including losing candidates;
  nonfinite values or nonzero subnormals force that row onto the original dense
  sampler entirely on GPU. Padding does not trigger fallback. Signed zeros
  preserve the GPU tie rules (not TP=2's different host-sampler admission rule).
  The sampler shares its original body, maps original IDs before every return,
  and preserves ordered exponentials/sums, nucleus crossing, draw and seed logic.
  No host eligibility check, candidate readback or extra synchronization is added.
  Scratch is about 0.512 MiB per eligible engine, allocated once; setting
  `LUNATIC_GPU_ROW_SAMPLE=0` avoids it too. Rows above eight were correctness-tested
  at kernel level but are not enabled by the performance gate.

The dense sampler and unchecked TP selector retain separate compile-time
specializations: other callers do not pay for flags or ID mapping. No public
parameter layout changed. Generic coalesced GEMV exports retain their runtime
M/K behavior; only the new Q5_K export fixes these dimensions.

## Kernel measurements and rejected experiments

These are component timings, **not** whole-model gains. Q5/HC use repeated,
alternating CUDA-event controls with discarded warmups. The sampler microbench
measures dense then compact in fixed order once per configuration (averages over
many launches), not repeated alternating trials. Its timings include checked selection,
second selection, eligibility/fallback, sampling and GPU ID mapping, but exclude
allocations, transfers and engine/host overhead. An earlier optimistic prototype
omitted eligibility and mapping and is not used as production evidence.

- Q5_K actual **F32** destination: 52.306 → 47.867 microseconds (M8/N12288/K2048).
  BF16 timing was measured separately, not substituted for this destination.
- HC: 18.632 → 17.592 microseconds (M8/E2048/HC4/LR256).
- Complete compact sampler: M1 k20 41.769 microseconds; M8 k20 93.194,
  k40 116.680, k64 117.504. See the artifact for paired dense controls.

Token-only draft readback passed graph/direct parity but showed no repeatable
whole-model gain and was removed. The first static Q5_K variant used 127
registers and was slower (F32 55.910 microseconds); six-block launch bounds were
also slower than eight. The HC two-block variant lost to four. These losing
exports are removed, rather than left as tuning flags.

| Retained entrypoint | Registers sm_86 / sm_121a |
|---|---:|
| Exact Q5_K M8 | 64 / 64 |
| Exact HC M8 | 52 / 64 |
| Checked warp selector | 46 / 48 |
| Unchecked warp selector | 46 / 48 |
| Compact GPU sampler | 57 / 55 |
| Original dense GPU sampler | 42 / 48 |

All listed entries have zero stack frames and spill stores/loads on both targets.
All 40 coalesced GEMV entries in each compiled module also have zero stack/spills.
Compilation for sm_121a is not a Blackwell performance claim.

## Verification and reproduction

66 GPU tests passed across `qsc_parity`, `qwen4_m8_exact`,
`qwen4_sample_compact`, `tp_topk`, `tp_topk_warp` and `tp2_qwen4_parity`, plus the
host gating test. Coverage includes output formats, scales/padding, shape guards,
all k=2..64, seeds and filter boundaries, exceptional-logit flags, poisoned
unsafe packets, mapped IDs, graph replay and buffer reuse. Multiarchitecture
CUDA workspace/tests, CPU CLI and Vulkan CLI checks passed; Python benchmark
suites passed 5 + 9 tests. Captured compact-sampler graphs alternate safe/unsafe
inputs and poison eligibility flags before replay; exact-M8 graphs change their
inputs at fixed captured addresses and compare every enabled output bitwise.
A separate real-model TP=2 old/new binary ABBA check kept all token fingerprints
and 24-token fixtures identical; throughput differences ranged from -0.22% to
+0.08% (a spot check, not a new TP=2 performance claim). No macOS execution is
claimed for this Linux run.

```bash
CUDA_SM=sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin perf_qwen4 --bin lunatic-local

# Use a NEW file; do not overwrite an existing experiment configuration.
(set -o noclobber; printf '%s\n' '{"baseline":{"LUNATIC_Q4_TP1_SAMPLE_COMPACT":"0","LUNATIC_Q4_TP1_Q5_M8":"0","LUNATIC_Q4_TP1_HC_M8":"0"},"default":{}}' > tp1-exact.json)

# Unset inherited tuning/device variables; the harness validates this.
python3 scripts/bench_qwen4_3090.py --binary target/release/perf_qwen4 \
  --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --draft /path/to/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --candidates tp1-exact.json --devices 3 --tp 1 --coding --sampled \
  --sample-top-k 20 --gen 512 --pp 2048 --repeats 3 \
  --warmup-process --require-identical --out /tmp/qwen4-tp1-exact-new

CUDA_SM=sm_86 LUNATIC_CUDA_DEVICE=3 LUNATIC_REQUIRE_GPU=1 \
  cargo test --release --locked --no-default-features --features cuda -p cuda \
  --test qwen4_m8_exact --test qwen4_sample_compact -- --test-threads=1
```

[Machine-readable evidence](qwen4-35b-a3b-rtx3090-tp1-exact.json) includes raw runs,
telemetry/provenance, HTTP records, validation and resource reports. The TP=2
improvements in preceding recipes are separate results, not additive TP=1 gains.
