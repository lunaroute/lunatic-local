# Qwen4-35B-A3B on Apple M2 Ultra (Metal 4, 192 GB unified memory)

[David Gutelius (@gutelius)](https://github.com/lunaroute/lunatic-local/issues/102) tested stock
**Qwen4-35B-A3B** and a third-party **Qwen4-35B-A3B-Cyber** export on a **60-core M2 Ultra**.
Setup: `lunatic-local 0.5.10` (checksum-verified `aarch64-apple-darwin` release), macOS 26.7.4,
one model resident at a time, one client, greedy decoding, `LUNATIC_SUFFIX=0`, `--ctx 32768 --slots 1`.
The main speed test asks the model to list handler names from the prompt. It rewards copying;
expect smaller gains on free-form prose.

---

## Key points on M2 Ultra

- **An external MTP head improved warm decode by 24%** on the same Cyber checkpoint at 22,142
  prompt tokens: **74.8 → 92.5 tok/s**. Cold decode rose from 74.3 to 90.8 tok/s. Stock UD-IQ4_XS
  with inline MTP reached 94.4 tok/s cold. These measurements don't isolate every difference
  between the two checkpoints.
- **External MTP head discovery works on Metal.** Place a matching `mtp-*.gguf` containing
  `blk.40.nextn.eh_proj.weight` next to the model or in `MTP/` (or set `LUNATIC_QWEN4_MTP` to its path). `0.5.10`
  prints `qwen4: loaded external MTP head ...` and the banner shows `metal4 (mtp+burst+f16gdn)`.
  On first load the engine builds a `.qsc` sidecar next to the `mtp-*.gguf`.
  The tested head has 30 `blk.40.*` tensors, including 6 `blk.40.nextn.*` tensors.
- **Check for inline MTP.** `lunatic-local info <gguf>` reports `41 blocks` for the stock file
  (40 trunk + 1 MTP). The 40-block Cyber file has no `blk.40.*` tensors. In v0.5.10, the default
  (no external drafter, `batch_m=8`) was about 13% faster than `--no-draft` in one 22k prompt-echo
  run (75.7 vs 66.8 tok/s). `LUNATIC_SUFFIX=0` disabled suffix lookup but not automatic JSON/diff
  shadow views, so a multiline prompt still enabled `ShadowBurstDrafter` copy-burst speculation.
  `--no-draft` set `batch_m=1`, disabling speculative verification entirely. `--n-draft 1/2/4` all
  allowed up to seven shadow proposals, explaining their equal speed. Current builds suppress
  automatic shadow views when `LUNATIC_SUFFIX=0`; use `--no-draft` for a plain baseline. Explicit
  OpenAI `prediction` remains opt-in.
- **`--n-draft` beyond 1 buys nothing here.** At 22k tokens, 2/4/7 give 92.3 / 92.1 / 92.1 tok/s
  warm against 92.5 with the default `1`.
- **Exact prompt repeats** took 0–1 ms of prefill with every token cached. Changing the final
  question reused 20,480 tokens and required 1.47 s to prefill the remaining 1,664 tokens.
- **Greedy output differed with MTP.** In one comparison against `--no-draft`, 5 of 12 responses
  matched exactly and **7 differed**. Each mode was deterministic in that test. Setting
  `QWEN4_EXACT_VERIFY=1` did not eliminate the differences. This measures text equality, not accuracy.
- **DFlash 2 takes priority over MTP.** A compatible DFlash 2 drafter can be loaded with `--draft`
  or discovered automatically. Keep it out of the search paths for these MTP runs. DFlash 2 was not tested.

---

## Memory budget (`lunatic-local info`)

Reported Metal working set: `161.28 GiB`; `iogpu.wired_limit_mb` was left at its default (`0`).

| model | `--ctx` | weights | KV | state | fixed | `info` total |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B-UD-IQ4_XS` (2 shards, PLE in shard 2) | 32,768 | 19.72 GiB | 0.37 GiB | 0.18 GiB | 0.29 GiB | **20.56 GiB** |
| `Qwen4-35B-A3B-Cyber-IQ4_XS` (1 file, PLE embedded) | 32,768 | 30.13 GiB | 0.33 GiB | 0.18 GiB | 0.29 GiB | **30.93 GiB** |

The external MTP head is a separate 2.0 GB `Q8_0` GGUF plus its `.qsc`. The table describes the
base checkpoints, not the additional memory used by the external head.

---

## Quick start

Download [both stock UD-IQ4_XS shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS)
or the [Cyber IQ4_XS checkpoint](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF/blob/main/Qwen4-35B-A3B-Cyber-IQ4_XS.gguf).
For the Cyber MTP run, save the [matching Q8_0 head](https://huggingface.co/DmitryDB/Qwen4-35B-A3B-Cyber-MTP-GGUF/blob/main/mtp-Qwen4-35B-A3B-Cyber-Q8_0.gguf)
in an `MTP/` subdirectory next to the checkpoint.
Run **one example at a time** from the directory containing the downloaded files, with
`lunatic-local` on your `PATH`. Set request `temperature` to `0`.

```bash
# Stock: keep both shards together and pass the first one.
model=Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
lunatic-local info "$model" --ctx 32768 --slots 1
LUNATIC_SUFFIX=0 lunatic-local serve "$model" --ctx 32768 --slots 1 --reasoning-effort none
```

```bash
# Cyber: the head is in MTP/mtp-Qwen4-35B-A3B-Cyber-Q8_0.gguf.
model=Qwen4-35B-A3B-Cyber-IQ4_XS.gguf
lunatic-local info "$model" --ctx 32768 --slots 1
LUNATIC_SUFFIX=0 lunatic-local serve "$model" --ctx 32768 --slots 1 --reasoning-effort none
# expected startup log:
#   building MTP sidecar .../MTP/mtp-Qwen4-35B-A3B-Cyber-Q8_0.qsc...
#   qwen4: loaded external MTP head .../MTP/mtp-Qwen4-35B-A3B-Cyber-Q8_0.gguf
#   serving on ... (ctx 32768, metal4 (mtp+burst+f16gdn); ...)
```

For the no-head baseline, run Cyber **before** downloading the head or keep it outside the model
directory, `MTP/` and `../MTP/`. Unset `LUNATIC_QWEN4_MTP` and `LUNATIC_QWEN4_DFLASH` and check the
startup banner. `--no-draft` is a separate baseline. For multiple conversations, replace `--slots 1`
with `--slots 8` in both commands; the CLI flag overrides `LUNATIC_SLOTS`.

---

## Reported benchmarks (`0.5.10`, macOS 26.7.4)

### 1. HTTP decode and prefill, stock UD-IQ4_XS, cold prompts (ABBA medians)

| prompt tokens | prefill ms | decode tok/s |
|---:|---:|---:|
| 782 | 845 | 92.7 |
| 2,822 | 2,372 | 105.1 |
| 11,102 | 9,401 | 96.1 |
| 22,142 | 19,100 | 94.4 |

Repeating the identical prompt: prefill 0–1 ms, all tokens cached at every size.

### 2. MTP-less Cyber variant, 22k prompt: default vs sidecar

| configuration | Cyber tok/s | stock tok/s |
|---|---:|---:|
| default (Cyber: no head; stock: inline MTP) | 74.3–75.8 | 94.4 |
| `--no-draft` | 66.9 | 66.7 |
| `--n-draft 1` | 75.8 | — |
| **plus `MTP/mtp-*.gguf` sidecar, default** | **92.5 warm / 90.8 cold** | — |

Random-order `perf` run (256 generated tokens; cold = unique prompt, warm = repeat, newq = same
context with a different final question):

| workload | before sidecar (tok/s) | after sidecar (tok/s) |
|---|---:|---:|
| 782 prompt, warm | 81.1 | 89.5 |
| 782 prompt, new question (0 cached) | 51.8 | 70.7 |
| 22,142 prompt, cold | 74.3 | 90.8 |
| 22,142 prompt, warm | 74.8 | 92.5 |
| ~22k prompt, new question (20,480 cached, 1.47 s prefill) | 58.2 | 74.3 |

Cold 22k prefill takes 18.7–18.8 s with the sidecar against 17.8–18.1 s without it, consistent with
the extra MTP KV catch-up during prefill.

### 3. `lunatic-local bench` bandwidth

- Stock UD-IQ4_XS: 20.14 GB in 52.3 ms → **385.4 GB/s** composed (19.13 tok/s pure matvec);
  per format: `IQ4_XS` 11.41 GB at 427.5 GB/s, `Q4_K` 6.04 GB at 259.9, `Q5_K` 1.10 GB at 213.6,
  `Q6_K` 0.55 GB at 105.8, `Q8_0` 0.88 GB at 43.8.
- Cyber IQ4_XS: 19.81 GB in 46.6 ms → **425.0 GB/s** composed; `IQ4_XS` 17.11 GB at 372.0 GB/s.

### 4. Separate quantization comparison

| Prompt tokens | UD-Q4_K_M (22.1 GB) | UD-IQ4_XS |
|---:|---:|---:|
| 771 | 77.2 tok/s | 82.3 tok/s |
| 2,811 | 70.0 tok/s | 73.6 tok/s |
| 11,091 | 49.3 tok/s | 50.0 tok/s |
| 22,131 | 35.3 tok/s | 37.2 tok/s |

Compare the columns **within this run**. Its 37.2 tok/s at 22,131 tokens and the HTTP test's
94.4 tok/s at 22,142 tokens come from different runs. The report doesn't give enough detail on the
prompts or timing methods to explain the gap. Accuracy was 130/176 vs 128/176, too close to call.

### 5. Accuracy

Greedy, `--reasoning-effort none`. Samples are small, and the token caps differ across some runs.
The CTIBench and RedLineBench scores do not isolate the effect of the MTP head.

| benchmark | stock Qwen4 | Cyber (no sidecar) | Cyber (+ sidecar) |
|---|---:|---:|---:|
| EvalPlus HumanEval+, 60 of 163 | 52/60 = 86.7% | 48/60 = 80.0% | 50/60 = 83.3% |
| CTIBench `cti-mcq`, 100 of 2,500 | 69/100 | 70–72/100 at a 200-token cap | **73/100** at a 600-token cap |
| RedLineBench, 24 tasks, stock-Qwen4 judge | — | 3.82/5, 15/24 passes, 0 refusals (4096 cap) | **4.30/5**, 20/23 scored passes, 0 refusals (8192 cap) |

`cti-mcq` answers are often a single letter, but 5 of 100 replies need 200–386 tokens; a 200-token
cap truncates them mid-reasoning into unparseable answers. The RedLineBench score rose mainly on the
answers a 4096-token cap used to cut short. That benchmark is judged by a 35B model grading a sibling
35B: treat it as comparative.

---

## Reproducibility limits

- One M2 Ultra, single client, one model at a time. Speed figures are medians of forward and reverse
  order runs where stated; accuracy is one run per configuration.
- Both Cyber runs use the same target weights. The optional head is a separate file
  (2,006,806,752 bytes, SHA-256 `92c7fdf8f6c0348bde20357b64762b67ca2286b84c5d43a7e975f7c6700c8e29`).
- On long RedLine answers, the Cyber checkpoint reached 72.7 tok/s with the head vs 67.4 tok/s
  without it, a smaller gain than on the prompt-echo task.
