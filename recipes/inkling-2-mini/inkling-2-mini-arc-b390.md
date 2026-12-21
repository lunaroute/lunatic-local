# Inkling-2-Mini IQ4_XS on Intel Arc B390 (Vulkan)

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
