# Qwen4 RTX 3090 TP=1/2 hill-climb log

## Scope and measurement protocol

Historical results below predate the [TP=1 exact-kernel follow-up](qwen4-35b-a3b-rtx3090-tp1-exact.md).
When reproducing these controls on a current build, set
`LUNATIC_Q4_TP1_Q5_M8`, `LUNATIC_Q4_TP1_HC_M8` and
`LUNATIC_Q4_TP1_SAMPLE_COMPACT` to `"0"` in **every** candidate JSON environment,
not the parent shell (the sweep rejects inherited tuning variables).

2027-01-01, source base `42d14e9`, `Qwen4-35B-A3B-UD-IQ4_XS` with its existing
`.qsc` and PLE shard. GPU 3 for TP=1; GPUs 3+4 for TP=2, both PCIe x16.
TP=1 uses `HostPread` PLE; TP=2 uses `VramSharded` PLE with `HostMappedPush`
transport. This compares deployment configurations, not an isolated TP scaling law.
No downloads, clock changes, power-limit changes, or sidecar deletion.

- CUDA-only release build (`CUDA_SM=sm_86`); `ctx=8192`, `chunk=2048`, `pp2048`,
  `gen=256`, greedy, one request at a time. MTP runs use `--n-draft 2`.
- DFlash runs explicitly attach `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` instead of MTP.
- Each process does one prefill warmup and three measured prefills (their mean),
  the 24-token llama.cpp fixture, then plain and speculative decode.
- DFlash includes explanation, math, Python, and JSON workloads. The explanation
  is the harness's raw completion prompt, not a ChatML conversation; do not
  extrapolate it to all prose/chat.
- Fresh processes, serial GPU workloads, seeded shuffled candidate order. Screening
  uses one process per candidate/TP. Confirmation uses three; report medians and
  median absolute deviations (MAD), not the best sample. The first confirmation
  exposed a slower first TP=1 process after changing modes. The final confirmation
  uses `--warmup-process` to discard a complete baseline run before each TP block;
  do not treat that first-process effect as a cache-setting speedup.
- `perf_qwen4` emits token counts and stable FNV-1a fingerprints for every timed
  decode workload. Compare **like TP and drafting modes**; TP/MTP/DFlash may already
  differ at near-tie logits on Ampere. Fingerprints catch output drift but are not
  numerical-parity or model-quality proofs. Prefill needs separate logit/long-context
  correctness validation before accepting kernel changes.

The initial CUDA-only build exposed an unrelated unguarded reference to Vulkan's
`WorkspaceFitError` in `serve/src/decisions.rs`. The experiment adds the missing
feature guard; CUDA retains its existing internal-error mapping, Vulkan retains
its bad-request mapping for workspace fit errors.

## Reproduce a bounded sweep

These historical measurements predate the later sampled-top-k and eight-row HC
fusion changes. To reproduce their DFlash timings on a newer build, add
`"LUNATIC_Q4_FUSED_AR_HC8":"0"` to **every** candidate below. The greedy sweep
does not use the sampled-top-k path. Leave it unset to compare current defaults.

```bash
CUDA_SM=sm_86 cargo build --release --locked --no-default-features --features cuda --bin perf_qwen4
printf '%s\n' '{"baseline": {}, "no_l2_prefetch": {"LUNATIC_L2_PREFETCH": "0"}}' > /tmp/qwen4-candidates.json

python3 scripts/bench_qwen4_3090.py \
  --model models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --candidates /tmp/qwen4-candidates.json \
  --devices 3,4 --tp 1 2 --repeats 3 --warmup-process \
  --out /tmp/qwen4-mtp-sweep --require-identical

# Same sweep, with DFlash and four decode workloads:
python3 scripts/bench_qwen4_3090.py \
  --model models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --draft models/Qwen4-35B-A3B-UD-IQ4_XS/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --candidates /tmp/qwen4-candidates.json \
  --devices 3,4 --tp 1 2 --repeats 3 --warmup-process \
  --out /tmp/qwen4-dflash-sweep --require-identical
```

Choose free GPUs first. The output directory must not exist. Unset inherited
`LUNATIC_*`, `QWEN4_*`, and `CUDA_VISIBLE_DEVICES` settings so the baseline is clean.
The script retains commands, candidate environments, binary hash, source diff,
pre-run GPU telemetry, full logs, `runs.jsonl`, and `summary.json`. Missing metrics,
truncated generation, errors and timeouts fail the run. `--require-identical` also
fails after the sweep on fixture/output regressions or an unstable control.
Without that option, changed-output candidates remain visible for screening but
are **not** automatically promoted. The harness never edits engine defaults.

## Screening results

MTP baseline (single-process screening, tok/s):

| TP | pp2048 | Plain | MTP |
|---|---:|---:|---:|
| 1 | 7,038 | 199.87 | 287.51 |
| 2 | 7,966 | 241.45 | 350.26 |

Seven environment candidates were screened at both TP sizes:

- `QWEN4_NO_AUX_STREAM=1`: roughly 4–7% slower decode. Keep auxiliary streams.
- `LUNATIC_MIXER_AUX=0`: roughly 1–3% slower decode. Keep mixer overlap.
- `LUNATIC_Q8_CS=0`, `LUNATIC_Q8P_NO_SYNC_THR=1`, `LUNATIC_GDN_C16=1`:
  no compelling improvement. The threshold flag has no useful effect on this
  checkpoint's Q6_K screened head.
- `LUNATIC_L2_PREFETCH=0`: small apparent gains; sent to repeated confirmation.
- `LUNATIC_QSA_SPLIT_K=16`: apparent TP=2 MTP +4.8%, but token fingerprints
  changed; not accepted as a same-work speedup. TP=1 was slower.

A second experiment added an opt-in CTA group-M ordering to canonical IMMA
prefill (group sizes 1/2/4/8, unchanged per-tile reductions and Split-K planes).
Across both TP sizes it changed pp2048 by approximately -0.8% to +0.2%.
**Reverted**: no measurable benefit. The experimental environment variable is
not part of the retained implementation.

DFlash screening: disabling `LUNATIC_MOE_LPT` made speculative decode slower;
keep longest-processing-time expert scheduling. Block 4 is a workload trade-off,
not a universal replacement for the default block 8:

| TP | DFlash block | Explanation | Math | Python | JSON |
|---|---:|---:|---:|---:|---:|
| 1 | 8 | 179.78 | 384.77 | 360.49 | 494.97 |
| 1 | 4 | 236.84 | 392.71 | 372.30 | 423.99 |
| 2 | 8 | 239.38 | 459.31 | 483.28 | 572.25 |
| 2 | 4 | 315.85 | 462.86 | 465.10 | 500.16 |

These are single-process screening rates, not confirmed improvements. Block 4
changes explanation/math/Python output fingerprints at both TP sizes; JSON stays
identical but is slower. Plain-decode fingerprints stay identical. Keep block 8
as the default; use `LUNATIC_DFLASH_BLOCK=4` only as a workload-specific experiment.

## Repeated confirmation and retained changes

[Machine-readable observations](qwen4-35b-a3b-rtx3090-hillclimb.json) retain all
58 timed process results, candidate environments, binary hashes, token fingerprints,
per-phase summaries, and the rejected group-M patch. Six additional full processes
were discarded as warmups in the final phase. Full logs and Nsight traces were
saved locally under `/tmp/qwen4-3090-hillclimb/` (not committed).

Final baseline medians after the discarded warmup, three processes each, DFlash
loaded (all rates tok/s):

| TP | pp2048 | Plain explanation | DFlash explanation | DFlash math | DFlash Python | DFlash JSON |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 6,605 | 200.98 | 180.96 | 385.79 | 361.78 | 495.71 |
| 2 | 7,415 | 237.61 | 240.62 | 461.72 | 486.00 | 570.51 |

These prefill rates include the explicit DFlash configuration and are not directly
comparable to the MTP screening table. With warm controls, `LUNATIC_L2_PREFETCH=0`
changes DFlash rates by only +0.05–0.30% at TP=1 and +0.33–0.52% at TP=2;
prefill/plain rates are essentially unchanged. Earlier controls gave mixed signs
and exposed first-process effects. This is not strong enough evidence for a new
architecture-wide default. All final control/candidate output fingerprints were
stable and identical within each TP; every 24-token fixture passed.

**No performance default or experimental kernel retained.** Kept the bounded sweep
harness, decode fingerprints, its four Python unit tests, the CUDA-only build guard,
and these measurements. Verification: CUDA-only `perf_qwen4` release build passes;
`LUNATIC_REQUIRE_GPU=1 cargo test --release --locked --no-default-features --features
cuda -p cuda --test tp2_qwen4_parity -- --test-threads=1` passes **10/10** (including
TP prefix/cache, segmented decisions, sampled DFlash and sparse-boundary checks).

## Profiling and next hypotheses

Stage profiles are **ungraphed** and instrumented; nested stage totals overlap,
so do not sum them or use their latency as the deployed decode rate.

- TP=1 pp2048: routed experts about 32%, GDN projections 13%, GDN scan 12%,
  hyper-connection pre/mid work about 19% of the instrumented forward.
- TP=2 pp2048: the two AllReduce stages together about 26%, experts about 18%,
  GDN scan 9%, HC pre/mid/post about 22%.
- Nsight Systems TP=1 mixed prefill/decode capture confirms canonical Q5_K/Q8
  GEMMs and IQ4_XS/Q4_K expert kernels are substantial consumers. Do not interpret
  the mixed kernel summary as decode-only percentages.

Next useful experiments are instruction/dequantization efficiency in canonical
Q5_K/Q8 and expert GEMMs, HC fusion, and overlapping TP bulk communication.
CTA reordering alone did not help. Any change should pass synthetic kernel parity,
real-checkpoint output/logit checks, longer-context/cache tests, and repeated
unprofiled A/B timing at both TP sizes before changing a default.
