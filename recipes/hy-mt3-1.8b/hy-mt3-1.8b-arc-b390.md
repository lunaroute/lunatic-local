# Hy-MT3-1.8B on Intel Arc B390

Core Ultra X7 358H, Linux `xe`, Vulkan ANV 26.3.1, AC, one server at a time. [Tencent Q4_K_M](https://huggingface.co/tencent/Hy-MT3-1.8B-GGUF/tree/02969629feae5b30a9c084179517a5de188f8862), revision `02969629feae5b30a9c084179517a5de188f8862`, one slot, 4,096 context, warm `.qsc`. `info` estimated 1.98 GiB against a 23.16 GiB heap. [Raw rates, server timings, input hashes and output fingerprints](hy-mt3-1.8b-arc-b390-2026-12-21.json).

## Interactive results

Fresh servers per mode, A/B/B/A (`32e05b8` → `f28b2b0`), mean of two process medians per build. One priming call then three exact prompt hits per length. Sampling uses `temperature=0.7`, `top_k=20`, `top_p=0.8`, `seed=42`. Greedy uses temperature zero. The cached first prediction leaves 39 decode steps for 40 output tokens. Rates include the HTTP round trip. These deliberately capped translations test speed and parity, not translation quality or time to EOS.

| Input tokens | Sampled tok/s | Gain | Warm sampled server ms | Greedy tok/s |
|---:|---:|---:|---:|---:|
| 80 | 54.65 → 66.48 | 21.6% | 710.5 → 582.5 | 69.22 → 69.12 |
| 465 | 53.34 → 64.86 | 21.6% | 729 → 599 | 67.00 → 67.82 |
| 1,785 | 49.31 → 58.83 | 19.3% | 787 → 659 | 60.87 → 60.72 |

Both paired sampled gains exceeded the larger within-build spread at each length. Warm server latency is the median of the six logged `total_ms` values per build, excluding priming. No greedy speedup claimed. The first priming request was cold; the next lengths reused 78 and 463 tokens. All 96 interactive HTTP responses matched their respective case fingerprints, output counts and cache pattern across builds.

Sampling reads 120,818 FP32 scores (483,272 bytes). In a separate 80-token greedy → sampled → sampled → greedy replay, median sampled reads fell from 3,260 / 3,259 µs to 37 / 36 µs. Cached tokens were 0 / 79 / 80 / 80: an ID-only cache cannot supply scores. Greedy reads remained four bytes, about 0.36 µs. The GPU score buffer retains four-row capacity for the batch head. A separate diagnostic captured all 471 sampled rows across the three lengths including priming: **56,905,278 finite FP32 values matched bit-for-bit**. No sampler, shader or cache policy changes.

## Concurrent control

`LUNATIC_HY_BATCH=16`, greedy, 16 × (85 prompt + 40 reserved) = 2,000 tokens before any sharing. One warmup and three timed bursts. Aggregate output tok/s includes prefill, queueing and HTTP. Mixed languages: **237.34 → 227.32** (−4.2%, within baseline variation); a second A/B/B/A was **248.34 → 248.59**. Shared French instruction: **248.21 → 248.53**. No batch gain claimed. All 16 ordered row fingerprints matched within each configuration across bursts and builds. The batch path reports zero cross-request cache hits; within-burst sharing is separate. Don't compare single-request fingerprints to batched FP16 arithmetic.

## Reproduce

Use the [benchmark script](../../scripts/bench_hy_mt3.py) from `f28b2b0` for **both** builds. Keep the model and `.qsc` together. Verify free host memory and close other GPU workloads. From each checkout:

```bash
export HY_MT3_GGUF=/absolute/path/to/Hy-MT3-1.8B-Q4_K_M.gguf
cargo build --release --locked --features vulkan -p lunatic-local --bin lunatic-local
bin=target/release/lunatic-local
$bin probe --ctx 4096 --slots 1
$bin info "$HY_MT3_GGUF" --ctx 4096 --slots 1
$bin sidecar build "$HY_MT3_GGUF"
cargo test --release --locked --features vulkan -p serve --lib hunyuan_vulkan_translation -- --ignored --nocapture --test-threads=1
unset LUNATIC_HY_BATCH
$bin serve "$HY_MT3_GGUF" --host 127.0.0.1 --port 18099 --ctx 4096 --slots 1 --no-mmproj
```

From another terminal, restart the server before **each** line; prefix the last two **server launches** with `LUNATIC_HY_BATCH=16`:

```bash
python3 scripts/bench_hy_mt3.py --port 18099 --runs 3 --sampled
python3 scripts/bench_hy_mt3.py --port 18099 --runs 3
python3 scripts/bench_hy_mt3.py --port 18099 --runs 3 --concurrency 16
python3 scripts/bench_hy_mt3.py --port 18099 --runs 3 --concurrency 16 --same-target
```

The hardware test includes serial versus parallel prefill (cosine 0.999715, same top ID 628 on both builds), prompt changes, cached sampling, segmented order and isolation, mixed limits, reversal, row retirement and a one-token output after a 513-token relocated prefill. The sampled-cache and one-token assertions are in the updated test.
