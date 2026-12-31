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

## Intel XMX prefill (Q8_0 weights + 128-token tile + token-tile-major grid)

`Hy-MT3-1.8B-Q4_K_M.gguf` stores attention `w_q`/`w_k`/`w_v`/`w_o` as `Q8_0`, `ffn_gate`/`ffn_up` as `Q4_K`
and `ffn_down` as `Q6_K`. On Intel Xe (`coop_mat_i8_xmx`) the Q8_0 prefill GEMMs now run on
`gemm_kq_xmx` FORMAT 0 instead of dp4a `gemm_q8` (same `q8`/`sa` activation layout and `Q8_0`
codes/scale layout, output bit-identical; kernel A/B `gemm_kq_q8_xmx_vs_q8_bench`, paired runs:
`2048×2048×512` 3.02 → 1.22 / 0.92 ms (t64 / t128, 2.48× / 3.30×, a second run 1.26 → 0.90 / 0.69 ms),
`512×2048×512` 1.11–0.41 → 0.74–0.27 ms (1.5×), `2048×2048×128` 1.29–0.63 → 0.48–0.35 ms), and every
K-quant / XMX-Q8 prefill GEMM uses the shared
128-token tile above 64 tokens plus the token-tile-major grid (`LUNATIC_HY_Q8_XMX=0`,
`LUNATIC_HY_PF_T128=0`, `LUNATIC_HY_PF_SWAP=0` opt out).

`ffn_down` (`Q6_K`) now runs its own XMX kernel, `gemm_kq_q6k_xmx.comp` (`LUNATIC_Q6K_XMX=0`
keeps dp4a `gemm_kq`): Q6_K has per-16-element scales while the XMX mma spans K = 32, so each
32-block does two mma of the unmasked weight matrix against masked activation tiles
(`[a_lo16, 0]` and `[0, a_hi16]`) and scales each int32 result by its own `d * sc` (same
`(p·d_lo + q·d_hi)·sa` form as the dp4a kernel; codes are sign-extended 6-bit, no min term).
Kernel A/B (`gemm_kq_q6k_xmx_vs_dp4a_bench`, `rel diff 9.4e-7` vs dp4a):
`2048×6144×512` 3.2–4.1 → 1.3–1.6 ms (**2.0–3.2×**), `2048×6144×256` 1.8–2.0×,
`2048×6144×96` 1.9–2.0×, `6144×2048×512` 1.4–2.2× (`t64` / `t128`, token-tile-major grid).

Measured on the same Framework 13 Pro / Arc B390, `serve --ctx 4096 --slots 1 --no-mmproj`,
fresh (non-cached) translation prompts, `max_tokens: 1`, medians of 3 after 1 warmup, paired server
restarts:

| Prompt tokens | Baseline (`Q8_XMX=0`, `T128=0`, `SWAP=0`, `Q6K_XMX=0`) | Q8 XMX + t128 + swap | + Q6_K XMX (defaults) |
|---:|---:|---:|---:|
| 429 | 171–172 ms | 154 ms | **119–120 ms** (**1.43–1.44×**) |
| 1,661 | 675–676 ms | 602–619 ms | **460–461 ms** (**1.47×**) |

A 121-character French translation (32 greedy tokens) is byte-identical (`md5 11bdf6eb…`) across
all settings. `cargo test --release --locked --features vulkan -p serve --lib
hunyuan_vulkan_translation -- --ignored` passes (`cos 0.999748`, top ID `628`).
`LUNATIC_HY_FP16_MM=1` (all-weights `qwen4_mm` F16 XMX) measured the same total as the mixed
int8 path before Q6_K XMX (618 vs 614 ms at 1,661 tokens), so the mixed int8 path stays the
default. Remaining headroom: Q6_K pays 2 mma per 32-block (~9 TF/s vs ~15–16 TF/s for Q4_K);
attention + norms/rope and the Q4_K gate/up GEMMs now dominate.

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
