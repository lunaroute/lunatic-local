# Flint v1.1 NVFP4 on Arc B390 (Linux Vulkan)

For reproducible greedy output, leave `LUNATIC_SUFFIX` unset or set it to `0`. On Linux Xe (8-row cooperative matrices), Flint now requires explicit `LUNATIC_SUFFIX=1` for both prompt lookup and predicted-output bursts. This is a correctness trade-off, not a faster scalar kernel. Other model defaults are unchanged.

```sh
cargo build --release -p lunatic-local --bin perf_flint --bin lunatic-local
m=models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf
b=target/release/perf_flint
target/release/lunatic-local info "$m" --ctx 8192 --slots 1
LUNATIC_SUFFIX=0 "$b" --model "$m" --ctx 8192 --profile-decode
LUNATIC_SUFFIX=0 "$b" --model "$m" --ctx 8192 --prompt-len 512 --iters 256 --spec-stats
# Diagnostic only: expected to fail scalar parity on the tested B390.
LUNATIC_SUFFIX=1 "$b" --model "$m" --ctx 8192 --prompt-len 512 --iters 256 --spec-check
```

## Sampled scalar readback (2026-12-20)

The [seeded Responses comparison](../../docs/BENCHMARKS.md#inkling-and-flint-sampled-readback-on-arc-b390) measured **45.03 → 54.97 tok/s** on code and **44.32 → 55.30** on prose. Greedy was 55.29 → 55.46. Only the scalar vocabulary buffer (600,576 bytes) uses the Intel UMA readback preference. A separate pair of 8,500-token prompts matched outputs with zero reported cache hits; no speed claim for that pair.

`perf_flint --model "$m" --ctx 8192 --prefix-test --iters 128` matched 16/16 after restoring 1,036 of 1,052 tokens. The pair and four-row probes require width-scaled scratch, not a single score row. An early allocation trial failed pair verification at token 11; the final code keeps the original allocation in those probes. The [pair check](#xe-q8-pair-verifier-opt-in-benchmark) matched 128/128 plus exact continuation on each prompt, with the same 66/427 (prose) and 42/582 (code) accepts on both builds.

## Measurements

At 8192 context `info` estimated 21.22 GiB on a 23.16 GiB heap. The QSC tensors excluding token embeddings, counting 6/256 experts and halving FP32 router bytes for FP16 upload, total about 1.45 GB/step. At 94.7 GB/s that suggests ~65 tok/s before KV, intermediate traffic and dispatch overhead; caches can change actual traffic. Isolated GPU profiling at position 0 measured 23.09 ms/step, including roughly 10 ms dense projections and 6 ms routed experts (categories timed separately). A table-based unpack for 2048×4096 query projections matched scalar tokens but did not consistently improve wall throughput, so the original dispatch stays.

Repeated-text PP512 measured 1,087 tok/s, scalar generation 46.01 tok/s over 256 tokens. Suffix lookup reached 59.03 tok/s with 129/330 accepted, but token index 39 was 7783 instead of 7095. The batched verifier uses FP16 prefill projections, not the scalar Q8 activation path. Even supplying the scalar answer as prediction did not guarantee parity.

Same-process comparison, reset between runs, raw prompts, 128 output tokens each. Default vs forced scalar matched all 384 token IDs. Rates exclude prefill.

| Prompt | Default tok/s | Suffix opt-in tok/s | Matching prefix with opt-in |
|---|---:|---:|---:|
| Tides and lunar cycle explanation | 47.81 | 56.83 | 105/128 |
| Python stable merge sort | 47.72 | 54.68 | 32/128 |
| Repeated PP512 text | 46.01 | 54.08 | 39/128 |

`--ppl README.md --max-tokens 512` measured 51.3173, a scalar smoke test only. `--ctx 32768 --niah --prompt-len 30000 --iters 32` retrieved the exact passphrase from 28,625 actual tokens at 519.4 prefill and 30.30 decode tok/s. The 131072-context estimate was 22.96 GiB of 23.16 GiB, too close to the heap limit to test here.

## Neural drafting

`--n-draft` does not provide Flint MTP. [Flint-DFlash2 GGUF](https://huggingface.co/incoai/Flint-DFlash2-GGUF) is a separate neural drafter. Its [configuration](https://huggingface.co/incoai/Flint-DFlash2/raw/main/config.json) needs hidden states from layers 5, 15, 26, 36 and 46 and an eight-token block. The GGUF records these as inputs to layers 6, 16, 27, 37 and 47. `perf_flint --dflash` captures those residuals and uses the shared DFlash2 engine with the NVFP4 output scale and noncausal noise block. This is a **diagnostic, not a server option**.

Use `incoai/Flint-DFlash2-GGUF`'s `Flint-DFlash2-Q8_0.gguf` (SHA-256 `b44f532a185ad2cef67742b4f844a179c75e3e973b4cfd8025fdcb796d17259a`). Allow extra memory beyond target-only `info` for the drafter, KV rings and shortlist. The runs below used a 23.16 GiB GPU heap.

```sh
d=models/Flint-DFlash2/Flint-DFlash2-Q8_0.gguf
for p in 'Write a detailed 300 word explanation of tides and the lunar cycle for a science class.' \
         'Write Python code for a stable merge sort and include examples and unit tests.'; do
  "$b" --model "$m" --ctx 2048 --dflash "$d" --prompt "$p" --iters 128
done
```

Each run builds a scalar reference, then checks every next token with the tapped scalar graph. Only confirmed inputs enter the drafter's context. Rejection ends the round immediately. Rates exclude prompt processing; unlike the prefill benchmark above, both passes step through the raw prompt one token at a time. One paired run per prompt:

| Prompt | Scalar tok/s | Scalar + draft tok/s | Accepted / proposed | Tokens/round | Draft + commit ms/round | FP16 matches | FP16 ms/block |
|---|---:|---:|---:|---:|---:|---:|---:|
| Prose | 47.49 | 38.97 | 82/315 | 2.82 | 12.38 | 116/120 | 95.82 |
| Code | 47.44 | 37.13 | 57/487 | 1.81 | 10.93 | 100/120 | 94.57 |

Scalar verification matched 128/128 on both prompts but still pays for every target step. The separate FP16 diagnostic feeds the correct scalar inputs in complete blocks of eight and counts matching predictions, not matching prefixes. It does not emit its results. At these acceptance rates, verification would need to take **less than 47 ms (prose) or 27 ms (code)** per round after draft and commit costs to beat scalar, even ignoring other overhead. The current FP16 path misses both the speed and parity requirements. Neither it nor neural drafting is enabled by default.

## Xe Q8 pair verifier (opt-in benchmark)

Add `--verify-pair` to the `--dflash` command above. This checks up to two consecutive inputs per dispatch using the scalar target's Q8 activations, NVFP4 dot products and split-K attention. It shares dense weights but routes six experts independently for each token. Only consumed inputs enter the draft ring. After rejection the next causal step overwrites the unused KV row. An odd tail uses scalar decode. The benchmark checks each token against a fresh scalar run, then compares all 150,144 logits for one additional step outside the timer.

Three fresh processes per prompt, 128 tokens each, median (range). Compare within these runs, not against earlier measurements with a different scalar rate.

| Prompt | Scalar tok/s | Pair + DFlash2 tok/s | GPU ms/pair | Pairs / rounds | Draft + commit ms/round |
|---|---:|---:|---:|---:|---:|
| Prose | 55.31 (55.02–55.81) | 54.84 (54.83–55.03) | 23.23 | 79 / 45 | 10.59 |
| Code | 55.91 (55.64–56.00) | 47.00 (46.52–47.55) | 23.19 | 88 / 70 | 9.22 |

All 768 token IDs and each continuation matched. A separate 4096-context run with `" example"` repeated 2550 times followed by `" Write a Python merge sort function."` matched 65/65 tokens and continuation logits across the sliding-window ring wrap. README PPL512 remained 51.3173. Staging taps for a single commit per round instead of one per pair did not reliably beat scalar on either workload, so that variant was dropped. The server stays on scalar decoding. GPU pair time is not delivered-token throughput: a rejected proposal can consume a full pair while advancing only one token.

### Draft cost experiments (not enabled)

With `--verify-pair`, the same 128-token prompts and an unchanged NVFP4 target, reducing `LUNATIC_DFLASH2_VOCAB` saved draft work but required more rounds. One process per cell, so use these as screening results, not speedup claims:

| Draft / shortlist | Prose rounds / tok/s | Code rounds / tok/s |
|---|---:|---:|
| Q8_0 / 49152 | 45 / 50.10 | 70 / 43.05 |
| Q8_0 / 16384 | 47 / 49.27 | 72 / 42.96 |
| Q8_0 / 8192 | 50 / 50.13 | 72 / 42.93 |
| Q4_K_M / 49152 | 47 / 49.75 | 75 / 40.63 |

Separately, caching two top candidates per lane reduced isolated top-16 selection time (1.07 to 0.86 ms), including a stress case with all 16 winners in one lane. Across three alternating Q8_0 pairs per prompt, median delivered throughput went from 55.76 to 56.59 tok/s for prose but from 46.89 to 45.70 for code. All 20 runs across both experiments matched scalar tokens and continuation logits. Kept the original shader and shortlist.

The code prompt required 88 GPU pairs for 127 predictions. At ~23 ms/pair and ~55.5 scalar tok/s, that leaves at most ~4 ms per round for all other work across 70 rounds. Draft and commit alone cost ~9 ms/round. Eliminating the entire selection kernel would not close that gap.

### Split draft attention on Xe

The Q8_0 drafter already uses XMX. A smaller 32-row XMX tile matched the 64-row projection exactly, but didn't consistently reduce wall time. The retained optimization instead distributes each draft query head over eight SIMD32 subgroups and merges their softmax accumulators. This changes draft rounding, not target arithmetic. It applies to Flint DFlash2 on Linux Xe, not Qwen4 or the native server path.

Use the paired command with `--ctx 2048 --iters 128` and this prompt to reproduce the longer case:

```bash
p="<|user|>$(printf ' example%.0s' {1..1536}) Write a Python merge sort function.<|assistant|>"
```

Three fresh processes each, 128 output tokens, excluding prompt ingestion. Median scalar on the split runs: **52.81 tok/s**. All six paired runs used 30 rounds and 70 target pairs, accepted 97/209 proposals, and matched scalar tokens and continuation logits exactly.

| Draft attention | Draft + commit ms/round | Delivered tok/s median (range) |
|---|---:|---:|
| Serial | 20.55 | 54.87 (54.58–54.88) |
| Eight stripes | 14.82 | 59.19 (58.60–59.96) |

The +7.9% gain over serial drafting is specific to this long, repetitive prompt. Single-run checks on shorter inputs, with no consistent advantage over scalar:

| Prompt | Scalar in split run | Serial drafting | Split drafting |
|---|---:|---:|---:|
| Raw prose, 128 | 55.36 | 55.83 | 56.61 |
| Raw code, 128 | 55.86 | 47.63 | 47.20 |
| Chat prose, 256 | 55.66 | 55.23 | 55.44 |
| Chat code, 256 | 55.70 | 59.60 | 60.14 |

Chat here wraps the same text with `<|user|>` and `<|assistant|>` as in `Engine::render_chat_flint`. Both framing and output length changed, so don't attribute the acceptance difference to framing alone. These are greedy `perf_flint` measurements, not HTTP or sampled generation.

A separate wraparound check used `--ctx 4096 --iters 128`, the first 8,500 Unicode characters of `README.md` at `7379513`, then a newline and `Summarize the document in six bullet points for an engineer.` inside the same chat framing (2,896 input tokens). One run each: serial drafting **43.28** vs split **48.77 tok/s**, draft + commit 21.80 vs 14.74 ms/round. Both used 47 rounds, accepted 80/324 proposals and matched every scalar output and continuation logit. Native remained faster at 51.76–51.86 tok/s. Also tested `LUNATIC_DFLASH2_VOCAB=150144` on both raw prompts: code acceptance stayed at 57/487 and throughput fell to 45.62 tok/s; prose reached 55.83. Neither justifies changing the shortlist or server defaults.

### Four-row verification and adaptive fallback (Xe benchmark only)

Use **one** of `--verify-pair` or `--verify-four` with `--dflash`. Both share NVFP4 dense weight reads across Q8 inputs, route experts independently and use scalar steps for incomplete groups. `--adaptive` optionally switches to native for the rest of this generation. It does not select a width or change the server.

```bash
target/release/perf_flint --model models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf \
  --ctx 2048 --dflash models/Flint-DFlash2/Flint-DFlash2-Q8_0.gguf \
  --prompt "$p" --iters 128 --verify-four --adaptive
```

Every eight rounds, compare elapsed decode time to the cost of the same token count at the median of the last eight tapped prompt steps (or fewer if shorter). After at least 24 rounds, fall back if lost time exceeds four native steps overall **and** two in the latest window. `native_tail` counts subsequent native steps. This uses neither reference tokens nor reference timings. An earlier 16-round threshold gave up on the long prompt before a highly predictable stretch, dropping to 46.24 tok/s. The 24-round guard reached 64.46 on that prompt. Other workloads can still change after the decision.

| Workload | Pair tok/s | Four tok/s | Interpretation |
|---|---:|---:|---|
| 1536 repetitions + Python, 128 outputs | 60.11 | 64.38 | Median of three per width, two fixed and one adaptive with no fallback. Four used 43 batches vs 70 pairs, with identical acceptance (97/209). Native ~53. |
| Chat code, 256 outputs | 59.73 | 60.42 | One adaptive pass each, no fallback. Native ~56. |
| Raw code, 128 outputs | 51.17 | 47.02 | One adaptive pass each, both switched after 35 generated steps. Native ~56. |

The 2,896-token README wraparound test with adaptive four-row verification matched 128/128 tokens and continuation logits. It switched to native for the final 36 steps and delivered 48.47 tok/s vs 51.06 native.

On raw code, fixed pairs ran at 46.19–47.34 tok/s in three processes. Adaptive pairs reached 50.98–51.37 in four runs (including the earlier policy, which made the same decision at round 24). Fallback reduces losses, not the time already spent. Use native when acceptance is uncertain. Rates exclude loading and prompt processing; all comparisons check greedy output and next-step logits.

**Rejected expert reuse:** tracing all 47 MoE layers across 88 raw-code and 146 chat-code pairs found 1.19 and 1.02 common experts per pair per layer, respectively. Sharing gate/up reads would avoid at most ~66 and ~57 MB per pair before cache effects. A fused matching kernel reached 47.13 vs 46.11 on raw code, but 57.24 vs 61.13 on chat code. Kept independent routing.
