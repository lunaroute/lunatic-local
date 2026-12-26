# Qwen4-35B-A3B & Swift-Qwen4-35B-A3B on Intel Panther Lake (Arc B390 `Xe3`, 32 GB UMA)

This recipe covers running **Qwen4-35B-A3B**, **Swift-Qwen4-35B-A3B** (`GSQ-RCO` / standalone Engram / Strata MTP), and **Qwen4 DFlash 2** (`qwen4exp`, 35B MoE + 20.5B Engram/N-Gram PLE + 2B MTP or block-8 DFlash 2) on **Intel Panther Lake / Arc B390 (`Xe3`)** unified-memory laptops via Vulkan (`Mesa 26.2.5 ANV`, `8×16×16` XMX Cooperative Matrix + explicit SIMD32 compute). See [`docs/superpowers/specs/2026-12-13-intel-panther-lake-arc-b390-architecture-and-benchmarks.md`](../../docs/superpowers/specs/2026-12-13-intel-panther-lake-arc-b390-architecture-and-benchmarks.md) for full architecture and kernel fix notes.

---

## Key Capabilities on Intel Arc B390 (`Xe3`)

- **Explicit Intel Xe SIMD32 Default (`crates/vk/src/device.rs`):** Forces `required_subgroup_size = 32` when `min_subgroup_size < 32 && max_subgroup_size >= 32` so heavy `M=8` GEMV shaders never silently drop to SIMD16 and corrupt `subgroupShuffleXor(..., 16u)` — lifting both `M=1` decode (`31.37 → 32.44 t/s`) and `M=8` verify (`98.67 → 109.87 t/s`).
- **FP16 GDN State (`gdn_f16`) + Single-Slot `ReplaySSM` (`batch_m = 8`):** Stores all 30 GDN `[128 × 128]` recurrent states in finite-clamped FP16 with FP32 register math (`1.03–1.08 ms`/30L, `-440 MiB` VRAM), fitting **`ctx = 131,072` (128K)** in **`20.90 GiB`** on a 32 GB laptop (`23.16 GiB` heap via `ttm.pages_limit=5997757`) with zero-copy `mmap` Engram/PLE (`0 GiB` GPU VRAM).
- **Planar `Q6KP` Screened Exact `lm_head` (`+0.00 GiB` VRAM):** Greedy `M=1,2` use hi4+lo2 exact screening (`2.90 ms`, `1.44×` faster than `gemv_kq`), while sampled `M=2` verification and `M=4,8` use single-pass batched logits (`4.34–4.40 ms` across all 8 tokens).
- **Speculative Decoding (`MTP`, `DFlash 2` Block-8, & OpenAI `"prediction"` `BurstEdit`):** Narrow `(64×16)` / `(32×16)` Intel Xe `8×16×16` XMX CoopMat tiles + finite-clamped `Q4_OP_DF2_SWIGLU_F16` power block-8 **DFlash 2** (`dflash-Qwen4-*.gguf`), **Hybrid MTP+Burst**, **OpenAI `"prediction"` `BurstEdit`** (`82.43 t/s` decode / `69.44 t/s` wall), and exact `temperature > 0` Leviathan/Chen rejection sampling.
- **Native XMX Vision (`mmproj-F16.gguf`) & Calibrated Decisions:** Auto-discovers sibling `mmproj-F16.gguf` and serves `/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, and `/v1/systemone` (`noul`, `choice`, `score`, `box`) from the same loaded weights.

---

## Memory Budget (`lunatic-local info`, 32 GB Laptop)

Measured on Intel Core Ultra X7 358H / Arc B390 (`30 GiB` RAM, `ttm.pages_limit=5997757` → `23.16 GiB` Vulkan heap, `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` + `IQ4_NL` PLE):

| Context (`--ctx`) | KV Format | Weights | KV Cache | State + Fixed | `info` Total | Live GPU Allocated (`perf_qwen4`, `batch_m=8`) |
|---|---|---:|---:|---:|---:|---:|
| **`4,096`** | `F16` | `18.77 GiB` | `0.09 GiB` | `0.47 GiB` | **`19.32 GiB`** | — |
| **`8,192`** | `F16` | `18.77 GiB` | `0.17 GiB` | `0.47 GiB` | **`19.41 GiB`** | **`19.56 GiB`** |
| **`32,768`** | `Q8_0` | `18.77 GiB` | `0.37 GiB` | `0.47 GiB` | **`19.60 GiB`** | — |
| **`131,072` (128K)** | `Q8_0` | `18.77 GiB` | `1.46 GiB` | `0.47 GiB` | **`20.70 GiB`** | **`20.90 GiB`** |

*Note: Engram / PLE shard (`11.52 GB` `IQ4_NL`) streams via zero-copy `mmap` / parallel `pread` (`0 GiB` GPU VRAM).*

---

## Drafting with NVMe expert streaming

Streaming the PLE table above is different from streaming routed experts. With **expert streaming** on Linux Vulkan, use Qwen4 DFlash-2 for code or repetitive JSON, or try lookup alone for an exact copy. Compare against `--no-draft` on your workload: DFlash-2 did not improve prose here. Native MTP (`blk.40`) is now kept in the streaming plan when memory allows (`--n-draft 1` requires it; automatic MTP is omitted under pressure). The [B390 results and MTP prototype](../../docs/BENCHMARKS.md#qwen4-drafting-with-streamed-experts) are separate from the resident `--n-draft 1` benchmarks below.

### Run the supported configurations

The measured target was `orcarouter/Qwen4-35B-A3B-abliterated-GGUF` Mix-33G with embedded PLE, **not Q8**. Use the same target for all runs. Keep the assistant outside automatic discovery paths (target directory, its `MTP/` and the parent's `MTP/`), and unset `LUNATIC_QWEN4_DFLASH` for the lookup control. The draft file is `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` from `unsloth/Qwen4-35B-A3B-GGUF`.

```bash
bin=./target/release/lunatic-local
model=/path/to/Qwen4-35B-A3B-abliterated-Mix-33G.gguf
draft=/separate/path/dflash-Qwen4-35B-A3B-Q4_K_M.gguf
scope=(systemd-run --quiet --user --scope -p MemoryMax=15G -p MemorySwapMax=0)
opts=(--ctx 1024 --slots 1 --moe-stream on --moe-cache-mb 8192 --no-mmproj --no-moe-profile)
mode=(--draft "$draft")  # or mode=(--no-draft) for plain, mode=() for lookup only
"$bin" probe --ctx 1024
"${scope[@]}" "$bin" info "$model" "${opts[@]}" "${mode[@]}"
"${scope[@]}" "$bin" serve "$model" "${opts[@]}" "${mode[@]}" --host 127.0.0.1 --port 8080
```

Check host headroom before each load; 8 GiB is the **expert pool**, not the process limit. The measured runs used a prebuilt bundled `.moe.qsc` (~19.83 GiB in addition to the GGUF). `LUNATIC_MOE_DIRECT_GGUF=0` selects bundled storage at creation only. Keep existing sidecars; a compact one is a different I/O path. Look for `imported bundle, four O_DIRECT readers` and, with the assistant, `vulkan (dflash2+burst+moe-stream)`. `vulkan (moe-stream)` alone does not distinguish lookup from plain. For the default block-8 assistant, leave verification adaptive; forcing all rows can greatly increase SSD reads on rejected drafts.

### Repeat the greedy HTTP comparison

Start one fresh server per mode per trial. After `/v1/models` is ready, run this in a second terminal. Use the same order, no warmup and no cache drops. The last case puts the same code in the prompt and `prediction` to exercise BurstEdit.

```bash
python3 - <<'PY'
import hashlib, json, urllib.request

source = "\n".join(f"def get_item_{j}(items):\n    return items[{j}]" for j in range(8))
prompts = [
    "Describe the sounds of a market at dawn in a mountain town. Write 300 words in the first person.",
    "Write a Python function that sorts a list of integers using merge sort, then give unit tests. Start with the code.",
    "Output only a JSON array of 100 objects with keys id and active. Start id at 1 and increment by one. Set active to true in every object.",
    "Repeat the following Python code verbatim, without markdown or explanation:\n" + source,
]
for i, prompt in enumerate(prompts):
    body = dict(model="default", temperature=0, reasoning_effort="none", max_tokens=64,
                messages=[dict(role="user", content=prompt)])
    if i == 3:
        body["prediction"] = dict(type="content", content=source)
    req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=180) as response:
        data = json.load(response)
    text = data["choices"][0]["message"]["content"]
    assert text and data["usage"]["completion_tokens"] == 64
    print(i, hashlib.sha256(text.encode()).hexdigest())
PY
```

Compare only matching hashes, token counts and cached counts (`cached=0` here). Use the server's `lunatic: done` lines: TTFT is `first_ms`, and decode tok/s is `1000 × (gen − 1) / (total_ms − first_ms)`. Stop the server between trials. Take three rates per case per mode and report the median; reverse the plain/DFlash order for the second pair. `scripts/bench_moe_b390.py` measures storage with drafting disabled, not this comparison.

---

## Short Q6_K projections on Xe3 (2026-12-15)

The 80 hyper-connection up projections per token each have 8,192 rows of 256 weights. Each row uses eight lanes, so four independent rows fit in a SIMD32 subgroup. This skips two reductions against zero without changing the reduction order within a row. Keeping the block count runtime-supplied matters: specializing it to a literal `1` changed the test outputs by up to 0.000488 on this driver.

Five alternating pairs on the X7 358H, `UD-IQ4_XS`, `ctx=8192`, compared the same harness (`19e92dc`) before and after the shader change. Median [range], including laptop power variation:

| Measurement | Original | Four rows per subgroup |
|---|---:|---:|
| Plain wall tok/s | 25.53 [24.15–28.32] | 26.45 [25.17–28.92] |
| MTP wall tok/s | 42.95 [37.92–48.34] | 45.27 [43.88–49.66] |
| M=1 full GPU step, ms | 34.34 [30.70–39.09] | 34.85 [30.11–38.14] |
| M=8 full GPU step, ms | 82.37 [73.01–92.98] | 75.04 [66.84–83.43] |
| M=8 dense K-quant dispatches, ms | 19.90 [17.26–22.45] | 12.07 [11.00–14.03] |

Both wall rates improved in all five pairs; isolated M=1 GPU time did not show a consistent gain. The benchmark prompt (`The capital of France is`) is repetitive: 61/66 drafts accepted on every run. All 128-token plain/spec comparisons passed, and all ten runs decoded to the same text. This acceptance rate is not a general chat estimate. README perplexity (512 tokens) was 7.4080 on both builds. Separate 512-token prefill samples were 883 and 873 tok/s; the prefill shaders did not change.

The streaming probe measured 94.7 GB/s median (90.9–97.8). A short-context estimate from the sidecar is 2.49 GB of weights per step (8/256 experts, FP16 router, screened 146/210 of Q6_K head, no embedding table scan or MTP) plus 63 MB for FP16 GDN reads and writes. That gives about 37 tok/s for plain decode before launch overhead, activation traffic, PLE, rescoring and context-dependent KV reads (20,480 bytes per attended position across ten layers at FP16, excluding the index). This is a bandwidth estimate, not a measured hard limit on generation or speculation.

```sh
cargo test --release -p vk --test probe -- --ignored --nocapture
cargo build --release -p lunatic-local --bin perf_qwen4
m=$(echo models/Qwen4*/*00001*.gguf)
target/release/perf_qwen4 --model "$m" --ctx 8192 --profile --parity --gen 128
target/release/perf_qwen4 --model "$m" --ctx 8192 --pp 512
target/release/perf_qwen4 --model "$m" --ctx 8192 --ppl README.md --max-tokens 512
```

### Draft-depth check on the tuned build

`perf_qwen4 --model "$m" --ctx 8192 --parity --gen 257 --n-draft N`, one run per depth, same synthetic prompt. Every output matched its plain reference, including after rejections. No DFlash weights were installed.

| N | Accepted | Tokens/round | Draft GPU s | Verify GPU s | Wall tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 122/134 | 1.92 | 0.236 | 4.608 | 48.22 |
| 2 | 146/220 | 2.34 | 0.336 | 5.248 | 38.60 |
| 3 | 162/282 | 2.73 | 0.519 | 4.444 | 41.39 |
| 7 | 173/581 | 3.10 | 0.955 | 5.794 | 32.47 |

Keep `--n-draft 1` for this MTP head. Verification dominates. Separate `--profile` measurements of state replay averaged 1.66 ms for one committed token and 1.89 ms for two. Disabling replay gave 49.71 tok/s once but used 19.84 rather than 19.59 GiB; that single sample does not justify a default change.

Loopback streaming, temperature zero, no reasoning, 64 generated tokens, zero cached prompt tokens, measured from first to last content delta (63 intervals): plain **27.55/27.74**, one draft **40.13/42.51**, three drafts **35.63/38.01** tok/s for a tides explanation and Python merge sort respectively. All returned the same text per prompt. The original one-draft build measured **39.62/40.88**. Single samples, not a sustained speed claim.

At `--ctx 131072 --pos 125000`, full GPU steps took 33.51 ms (M=1) and 83.97 ms (M=8). The separate `--long-test 125000` retrieved `582139` correctly with 1,131.5 prompt tok/s and 20.93 GiB allocated.

## Verified Benchmarks Across Context Lengths (`main @ 99a6532`)

Measured on **Intel Core Ultra X7 358H / Arc B390 iGPU** (35 W PL1 / 60 W PL2 laptop, Mesa 26.2.5 ANV Vulkan 1.4, `Qwen4-35B-A3B-UD-IQ4_XS`, `gdn=f16`, `replay_ssm=true`, `batch_m=8`, explicit SIMD32).

### 1. Direct GPU Kernel Scaling by Context Depth (`perf_qwen4 --ctx 131072 --pos <N> --profile`)

| Context Depth (`pos`) | `M=1` Full Step (GPU) | `M=8` Verify Step (GPU) | `qsa_idx_topk` (`M=1` / `M=8`) | `q6kp_lm_head` (`M=1` / `M=8`) | `gdn_deltarule` (`M=1` / `M=8`) |
|---|---:|---:|---:|---:|---:|
| **`0` (`ctx=8K`, `19.56 GiB`)** | **`30.82 ms` (`32.44 t/s`)** | **`72.81 ms` (`109.87 t/s`)** | `0.09 / 0.09 ms` | `2.90 / 4.40 ms` | `1.03 / 4.57 ms` |
| **`16,384` (`ctx=128K`, `20.90 GiB`)** | **`33.06 ms` (`30.24 t/s`)** | **`76.22 ms` (`104.96 t/s`)** | `0.79 / 2.67 ms` | `2.94 / 4.39 ms` | `1.09 / 4.93 ms` |
| **`32,768` (`ctx=128K`, `20.90 GiB`)** | **`32.69 ms` (`30.59 t/s`)** | **`78.32 ms` (`102.14 t/s`)** | `1.13 / 4.92 ms` | `2.96 / 4.35 ms` | `1.22 / 4.78 ms` |
| **`65,536` (`ctx=128K`, `20.90 GiB`)** | **`34.03 ms` (`29.39 t/s`)** | **`82.13 ms` (`97.41 t/s`)** | `1.81 / 9.53 ms` | `2.97 / 4.34 ms` | `1.10 / 4.76 ms` |
| **`125,000` (`ctx=128K`, `20.90 GiB`)** | **`34.51 ms` (`28.98 t/s`)** | **`91.11 ms` (`87.81 t/s`)** | `3.00 / 17.63 ms` | `2.93 / 4.34 ms` | `1.08 / 4.64 ms` |

*Sparse QSA keeps `M=1` within `10.7%` and `M=8` within `20.1%` across the entire `0 → 125K` span.*

### 2. End-to-End Prefill, Decode & NIAH Across Context Lengths (`ctx=131072`, HTTP SSE + `perf_qwen4`)

| Prompt Length | Mode | Prefill (`pp`) | TTFT | Decode (`tg`) | Notes / Verification |
|---|---|---:|---:|---:|---|
| **`512` tok** | `perf_qwen4 --pp 512` / HTTP | **`928.5 t/s`** *(846.0 HTTP)* | `0.55 s` | **`47.51 t/s`** *(MTP `acc=31/33`, `parity=true`)* | `serve` prose warm: `40.43 t/s` wall |
| **`2,048` tok** | `perf_qwen4 --pp 2048` / HTTP | **`1,297.0 t/s`** *(1,238.5 CLI)* | `1.56 s` | **`36.07 t/s`** *(HTTP, thermal-soaked)* | NIAH PASS |
| **`8,177` tok** | HTTP SSE (`--ctx 131072`) | **`1,288.9 t/s`** | `6.34 s` | **`34.52 t/s`** *(128 tok)* | NIAH PASS |
| **`16,381` tok** | HTTP SSE (`--ctx 131072`) | **`1,299.7 t/s`** | `12.60 s` | **`37.57 t/s`** *(128 tok)* | NIAH PASS |
| **`32,781` tok** | HTTP SSE (`--ctx 131072`) | **`1,285.3 t/s`** | `25.50 s` | **`32.77 t/s`** *(128 tok)* | NIAH PASS |
| **`65,581` tok** | HTTP SSE (`--ctx 131072`) | **`1,268.9 t/s`** | `51.68 s` | **`31.45 t/s`** *(102 tok)* | README haystack `@76.7K`: `851.3 t/s`, NIAH PASS |
| **`120,115` tok** | HTTP SSE (`--ctx 131072`) | **`1,239.4 t/s`** | `96.92 s` | **`33.37 t/s`** *(128 tok)* | NIAH PASS |
| **`125,000` tok** | `perf_qwen4 --long-test 125000` | **`719.2 t/s`** *(README haystack)* | `173.81 s` | **`41.48 t/s`** *(MTP `acc=3/3`)* | `needle_582139=true`, `GPU=20.90 GiB` |

*Sustained 35 W PL1 laptop thermal soaking reduces HTTP decode after 10–90 s prefills vs short-burst PL2 (`40.4–47.5 t/s`).*

### 3. BurstEdit (`prediction`) & Calibrated `/v1/systemone`

| Workload | Pure Decode (`tg`) | End-to-End Wall | Notes |
|---|---:|---:|---|
| **OpenAI `"prediction"` `BurstEdit`** (`129 tok`, Python refactor) | **`82.43 t/s`** | **`69.44 t/s`** *(TTFT `305 ms`)* | 100% lossless `M=8` `ReplaySSM` verification |
| **`/v1/systemone`** (`noul` + `choice`, 2 Qs) | — | **`567.5 ms`** | `dup=0.9837`, `team=billing (0.9991)` |

---

## Seeded Responses benchmark

Tested on the Core Ultra X7 358H with Mesa 26.3.1 ANV. The two GGUFs are different model variants, not interchangeable benchmark inputs:

- `orcarouter/Qwen4-35B-A3B-abliterated-GGUF` · `Qwen4-35B-A3B-abliterated-Mix-33G.gguf` (embedded PLE; 20.85 GiB GPU allocation).
- `unsloth/Qwen4-35B-A3B-GGUF` · `Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf` (sibling PLE shard; 19.80 GiB GPU allocation).

Use a fresh server per run with the **same GGUF**, `--ctx 32768 --no-mmproj --n-draft 1 --port 8099`. Run one server at a time on AC. The context limit is 32K; code and prose prompts contain 49 and 53 tokens. From the repo root:

```sh
python3 scripts/bench_qwen4_b390.py --self-test
python3 scripts/bench_qwen4_b390.py > target/baseline.json
# Restart with the candidate, keeping the same settings.
python3 scripts/bench_qwen4_b390.py --compare target/baseline.json > target/candidate.json
```

After a 24-token warmup, this streams sampled code and prose (128 tokens each) and greedy code (96). `decode_tps` uses (output tokens − 1) / time from first to last text delta; `wall_tps` includes prompt processing through the terminal event. Token counts come from usage, not delta counts. Repeat in reverse order and compare only when model, input, cached count, token count and text hash match.

For a separate cold + cached long test, save the input **once** with `git show 5b31552:crates/model/src/sample.rs > target/context.txt` and `git show 5b31552:crates/vk/shaders/gemv_q8.comp >> target/context.txt`. Add `--context-file target/context.txt` to both runs above, using separate result files. Repeat on the unchanged baseline first: long seeded outputs can diverge even without a code change. Do not report speedups for unmatched generations.

### Sampled decode on the B390 (2026-12-20)

The production build uses a device-local, host-visible, coherent **cached** allocation for Qwen4 logits on Intel UMA when available. Uploads retain their old memory policy. Reading two GPU-written rows (1,986,560 bytes, 21-copy medians) took 0.112 ms vs 6.666 ms on the ordinary allocation. This avoided an AVX2-specific copy loop. Verification reads only live rows and reuses the caller's vector. For sampled M=2 with a planar Q6_K head it computes the full scores once and reduces them to the winning token in the same submission. Greedy still uses screening.

Using the suite above on AC, code and prose sampled with seed 42, temperature/top-p 1/.95 and .7/.8 respectively, top-k 20 and reasoning off. Short output hashes and usage counts matched on both models across all arms. [Archived A/B/B/A runs and hashes](qwen4-35b-a3b-arc-b390-sampling-2026-12-20.csv): `25b2d80` vs `7fdf19f` on the 0.5.11 base, two fresh processes per arm per GGUF. These are pre-integration measurements, not a comparison between releases. Means, not peak rates; parentheses show the decode range.

|Model and case|Baseline decode tok/s|Candidate decode tok/s|Wall tok/s before → after|TTFT ms before → after|
|---|---:|---:|---:|---:|
|Mix-33G code|25.45 (24.58–26.32)|33.21 (33.00–33.42)|24.54 → 31.68|221 → 214|
|Mix-33G prose|22.21 (22.01–22.40)|30.43 (30.17–30.70)|21.59 → 29.23|207 → 205|
|Mix-33G greedy|37.90 (37.05–38.76)|36.75 (36.34–37.17)|35.52 → 34.59|195 → 190|
|IQ4_XS code|28.27 (27.66–28.87)|38.25 (38.08–38.42)|27.25 → 36.25|201 → 209|
|IQ4_XS prose|24.99 (24.96–25.02)|35.00 (34.57–35.43)|24.10 → 33.42|225 → 199|
|IQ4_XS greedy|43.15 (42.72–43.57)|41.80 (41.32–42.28)|39.94 → 39.07|200 → 183|

Greedy was ~3% slower in this pair of trials, but not consistently across all runs of the identical binaries (four baseline and six candidate processes per GGUF: Mix 37.28 → 37.39, IQ4_XS 42.24 → 42.30 tok/s). Treat greedy performance as unresolved at that scale.

In the incremental comparison (two runs each), adding the single-pass head to cached readback raised mean code/prose tok/s from 31.24/28.80 to 33.18/30.44 on Mix and 34.63/31.24 to 38.41/34.48 on IQ4_XS. A separate 8192×256 Q8 SIMD16 trial matched the SIMD32 results on signed test vectors but gave inconsistent end-to-end changes: Mix code 34.27 → 34.67, IQ4_XS 40.19 → 39.74, prose within 0.11 tok/s. It was not retained. `perf_qwen4 --ctx 32768 --parity --profile --gen 128` matched greedy vs MTP on both builds and both models.

The 9,440-token review case diverged between unchanged servers for each GGUF, including the follow-up with 8,192 cached tokens. No long-context speed claim. A diagnostic build replayed the standalone full projection into the original memory type on the same activations. All 231,434,240 scores across 466 sampled M=2 rounds matched bit-for-bit (176 Mix, 290 IQ4_XS). This isolates the new head and readback, not the entire model. See the [native Xe3 comparison](../../docs/superpowers/specs/2026-12-20-qwen4-b390-sampling-design.md#follow-up-native-xe3-resident-projections) for the separate Level Zero experiment.

**0.6.0 integration check:** one fresh server per build and GGUF (`a0b1b95` → `9c6d5c1`). Within this pair, all six output hashes, token counts and cache counts matched. Sampled code/prose decode was 28.34/24.42 → 36.44/35.11 tok/s on Mix and 30.55/27.42 → 42.54/39.03 on UD-IQ4_XS. Greedy was 41.43 → 41.40 and 46.30 → 46.50 respectively. These are single observations. Do not pool them with the table above: the 0.6.0 baseline produced different text and cached all 49 tokens of the repeated greedy prompt instead of zero.

## Quick Start

```bash
# Build Vulkan release binaries
cargo build --release --bin lunatic-local --bin perf_qwen4

# Serve Qwen4-35B-A3B @ 128K context on 32 GB UMA (auto-discovers shard-2 PLE, mmproj, and sibling MTP/DFlash 2)
./target/release/lunatic-local serve \
  models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --host 127.0.0.1 --port 8080 --ctx 131072

# Serve Swift-Qwen4-35B-A3B (auto-discovers ./engram/*.gguf_file & ./Strata_mtp-*.gguf, or pass --ple)
./target/release/lunatic-local serve \
  models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S.gguf \
  --ple models/engram/Swift-Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --host 127.0.0.1 --port 8080 --ctx 65536

# Run 125K NIAH & GPU depth profiling
./target/release/perf_qwen4 \
  --model models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx 131072 --long-test 125000
./target/release/perf_qwen4 \
  --model models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --ctx 131072 --pos 125000 --profile
```
