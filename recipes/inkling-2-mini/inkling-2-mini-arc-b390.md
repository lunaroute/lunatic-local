# Inkling-2-Mini IQ4_XS on Intel Arc B390 (Vulkan)

## Sampled DSpark readback (2026-12-20)

With the UD-IQ4_XS target and Q8_0 draft, depth 3, the [four fresh Responses runs](../../docs/BENCHMARKS.md#inkling-and-flint-sampled-readback-on-arc-b390) measured **23.51 → 28.59 tok/s** on code and **21.00 → 25.82** on prose. Greedy was 40.34 → 40.43. One additional pair matched both 10,970-token outputs, cold and with 10,752 cached tokens; no long-context speed claim.

Read only the live unpadded row (800,232 bytes) at the padded stride (804,096 bytes). Previously, slot 3 copied 3,216,384 bytes. On rejection, stop reading rows; only an all-accepted round needs the bonus row. The same CPU softcap and sampler consume the same values in the same order.

```sh
cargo test --release --locked -p model --lib inkling_logit_slots_match_padded_read -- --ignored
LUNATIC_LOG_DSPARK_CAL=1 target/release/perf_inkling \
  --model models/Inkling-2-Mini-UD-IQ4_XS.gguf --ctx 8192 \
  --draft models/dspark-Inkling-2-Mini-Q8_0.gguf --n-draft 3 --sampled --iters 128 --dump-tokens
```

Seed 42, temperature 0.6: all 128 IDs and 119 calibration records (including warmup) matched across baseline, row-only, cached-only and combined builds. Acceptance was 88/104 over 40 measured rounds. In diagnostic traces including warmup, row-only reduced total score transfers from 135,088,128 to 116,833,872 bytes. For three proposals the median host verify time was 18.41 → 6.60 ms on first rejection (4 rounds) and 26.99 → 26.40 ms when all were accepted (27 rounds). These small diagnostic samples are not server rates.

Both `9ad0f03` and `fbfad3e` failed two ignored llama fixture checks (`inkling_gpu_reproduces_llama_fixtures` and `inkling_gpu_batch_matches_sequential_and_rollback`): token 8 for “The capital of France is” was 68014 rather than 164452 in both scalar and batch modes. This stops the latter test before rollback. A separate check compared 12,403,596 scores bit-for-bit between builds, using widths 3 and 4, accepting 1, 2 or all rows, varying rejected inputs and checking three subsequent scalar steps. The ignored prefill test and five-prompt greedy DSpark comparison passed. No fixture or tolerance was changed.

## Greedy verification

Use the matching DSpark Q8_0 draft with the default row settings. Check greedy parity before comparing throughput:

```sh
cargo build --release -p lunatic-local --bin perf_inkling --bin lunatic-local
target/release/perf_inkling --model models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --ctx 8192 --draft models/dspark-Inkling-2-Mini-Q8_0.gguf --n-draft 3 --verify-parity
```

All five prompts matched plain decoding (417 generated tokens). The original grid covered only half the batched NVFP4 rows. Fixing coverage alone passed 1/5. The verifier also needs the same scale multiplication order as two-row decode, and Xe uses single-row Q8 for both target and drafter. Leave `LUNATIC_Q8_TWO_ROWS` unset; forcing it on bypasses the Xe workaround.

Three fresh-server pairs, one slot, ctx 8192, temperature zero, 8-token warmup then 64-token streaming requests. Median decode tok/s (range), excluding time to first token:

| Prompt | Plain | DSpark, depth 3 |
|---|---:|---:|
| Explain tides and the lunar cycle | 23.51 (23.36–23.59) | 25.74 (25.71–25.85) |
| Python stable merge sort with tests | 23.53 (23.47–23.55) | 34.53 (34.51–34.56) |

All three pairs matched by output text hash for each prompt. These short requests do not establish long-context parity or an optimal draft depth.
