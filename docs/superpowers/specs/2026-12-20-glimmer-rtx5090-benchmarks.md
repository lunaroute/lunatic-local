# Meta Muse Glimmer 1.5 30B (`muse-glimmer`) on NVIDIA `RTX 5090` (`32 GB`, `sm_120a`) — Optimization & Benchmarks

**Date:** 2026-12-20  
**Hardware (§§1–4):** `1× NVIDIA GeForce RTX 5090` (`32,607 MiB` GDDR7 @ `1,792 GB/s`, CC `12.0` / `sm_120a`, `170` SMs, `550 W` Vast.ai power cap [stock default `575 W`], driver `595.112.07`, `48` host cores).

**Recipe:** [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md`](../../../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md)  
**Records:** [550 W baseline](../../../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090-2026-12-20.json) · [600 W experiment](../../../recipes/muse-glimmer-1.5/rtx5090-tree32/results.json). Sections 5–7 use a second RTX 5090 (600 W, driver `595.91.07`). Both rental instances were destroyed after the measurements were saved.

---

## 1. Goal & What Changed

The Glimmer CUDA engine previously preferred `>= 40 GiB` VRAM tiers: on a 32 GB RTX 5090 it defaulted to `Q8_0` Global KV (slow single-buffered Q8 prefill), `chunk = 2048` (`512` in `serve`), `49,152`-row DFlash-2 shortlist, `2` prefix slots and `96`-split global attention (`192` CTAs on `170` SMs). This pass makes the 32 GB Blackwell tier first-class with small, hardware-query-driven policy changes (no new CUDA kernels):

1. **Automatic FP16 Global KV on 30–48 GiB cards when it fits** (`crates/cuda/src/glimmer.rs`): `>= 30 GiB` total VRAM with `>= 7 GiB` headroom after weights selects uncompressed FP16 Global KV up to ~512K context; on `1M` context it automatically falls back to `Q8_0` (`27.94 GiB` total VRAM).
2. **`chunk = 4096` on 30–48 GiB cards** in both `GlimmerCuda::open_default` and `serve` (`crates/serve/src/lib.rs`), cutting weight re-streams and `serve` HTTP prefill by up to ~70% at `32K` vs the old `chunk = 512` server default.
3. **`81,920`-row DFlash-2 shortlist on `>= 30 GiB`** (RTX 5090 reports `32,607 MiB = 31.84 GiB`, previously below the `32 GiB` gate): `+5.7%` decode on the standard LRU prompt (`318.3 -> 336.5 tok/s`).
4. **`4` SWA PrefixSlots on `>= 30 GiB && >= 4 GiB` free** (was `>= 40 GiB`): warm multi-turn prefix cache works on 32 GB cards (`42.5 ms` warm `32K` TTFT, `31,283` cached tokens).
5. **SM-count-driven Split-K**: `M = 1` Global attention split-K uses `sm_count / n_kv` (`85` × `2` = `170` CTAs = exactly 1 wave on RTX 5090, `94` × `2` = `188` on RTX PRO 6000); DFlash-2 TC attention split-K uses `sm_count / n_kv` (`21` on RTX 5090, `23` on RTX PRO 6000, clamped `16..24`).

## 2. Verified Results (`550 W` RTX 5090, NVFP4 + DFlash-2)

### 2.1 Direct Silicon Context Sweep (`perf_glimmer`, `--ctx 135168 --chunk 4096`, `FP16` SWA+Global KV, `23.25 GiB` VRAM)

| Prompt Tokens | GPU Prefill (`tok/s` / `ms`) | Plain `M = 1` Decode (`tok/s`) | `DFlash-2 + Burst` Decode (`tok/s`)* |
|---:|---:|---:|---:|
| `128` | `4,961.2` / `25.8` | `84.68` | `1,178.09` |
| `512` | `10,703.0` / `47.8` | `85.09` | `1,861.79` |
| `2,048` | `12,759.8` / `160.5` | `75.06` | `1,676.27` |
| `8,192` | `12,034.6` / `680.7` | `76.81` | `1,616.49` |
| `32,768` | `10,287.7` / `3,185.2` | `75.17` | `1,431.15` |
| `131,072` | `6,615.9` / `19,811.6` | `66.01` | `997.21` |

\* The context-sweep prompt is repetitive, so the suffix drafter contributes `25.40 tok/rnd`; the standard LRU prompt (`perf_glimmer --n-gen 256`) measures **`337.09 tok/s`** decode (`4.90 tok/rnd`, `52` rounds, `255` tokens in `0.76 s`, `2,969.8 tok/s` prefill).

### 2.2 HTTP Cold Prefill / TTFT / Decode & Warm Multi-Turn (`serve --ctx 131072`, `max_tokens = 128`, `reasoning_effort = low`)

| Workload (`pt` prompt tokens) | HTTP TTFT (`ms`) | Prefill (`tok/s`) | Decode (`tok/s`) |
|---|---:|---:|---:|
| Cold `512` (`pt = 676`) | `83.9` | `8,056` | `307.5` |
| Cold `2K` (`pt = 2,137`) | `196.1` | `10,899` | `404.0` |
| Cold `8K` (`pt = 7,985`) | `694.8` | `11,492` | `344.6` |
| Cold `32K` (`pt = 31,268`) | `3,058.0` | `10,225` | `261.4` |
| Cold `128K` (`pt = 124,755`) | `18,478.4` | `6,751` | `292.9` |
| Warm multi-turn `32K` (`31,283` cached) | **`42.5`** | — | `459.6` |

### 2.3 End-to-End `scripts/compare_glimmer.py` (`512` output tokens, `5` warmed trials, `reasoning_effort = low`)

| Task | Median latency | Median e2e throughput | Best trial |
|---|---:|---:|---:|
| `code` | **`1.129 s`** | **`453.5 tok/s`** | `1.055 s` (`485.3 tok/s`) |
| `prose` | **`2.644 s`** | **`193.6 tok/s`** | `2.468 s` (`207.5 tok/s`) |
| `copy` | **`0.678 s`** | **`755.2 tok/s`** | `0.625 s` (`819.2 tok/s`) |

### 2.4 Long Context & Quality Verification

- **512K (`FP16` Global KV):** loads and decodes in **`27.54 GiB`** VRAM.
- **Full `1M` (`1,048,576`, `Q8_0` Global KV):** loads and decodes in **`27.94 GiB`** VRAM (fits a 32 GB RTX 5090).
- **Parity:** `perf_glimmer --gpu-parity` `max_abs = 0.00000` prefill-vs-decode, `16/16` verify argmax matches; `crates/cuda` `glimmer_cuda_parity` **`5/5` on the live RTX 5090**; `scripts/glimmer_quality.py` plain `20/24` and DFlash-2 `20/24` with **`24/24` identical replies and finish reasons**.

## 3. On-Card A/B Measurements (`RTX 5090`, same physical card)

- **Auto FP16 vs `Q8_0` Global KV:** `32K` prefill `7,789.8 -> 10,287.7 tok/s` (`+32%`), `128K` prefill `3,335.1 -> 6,615.9 tok/s` (`+98%`), `128K` plain decode `60.19 -> 66.01 tok/s`, `128K` DFlash-2 `832.7 -> 997.2 tok/s`, and `32K` plain decode `70.35 -> 75.17 tok/s`. Trade-off: at short sequences `Q8_0` can decode faster on non-burst prompts (standard LRU `373.0` vs `337.1 tok/s`), but FP16 wins all long-context metrics and all cold prefill; auto FP16 is the default when it fits.
- **DFlash-2 shortlist:** `49,152 -> 81,920` rows `318.34 -> 336.49 tok/s` on the standard LRU prompt (`+5.7%`); `98,304` tied, `131,072` and full vocab were slower.
- **Server prefill chunk:** `serve` default `chunk = 512` vs `4096`: HTTP `32K` TTFT `5,188.1 -> 3,058.0 ms` (`+70%` prefill), `copy` median `0.772 -> 0.678 s`.
- **Chunk sweep (`perf_glimmer --pp 32768`):** `1024 = 9,342`, `2048 = 9,916`, `4096 = 10,358 tok/s`.

## 4. Notes / Limits

- The rented Vast.ai RTX 5090 was capped at **`550 W`** (`nvidia-smi -pl` denied in container; stock default `575 W`); cold prefill and long-context numbers should rise slightly on a stock `575 W` card.
- `Q8_0` Global KV still uses the older single-buffered `gl_attn_prefill_q8_tc` kernel (only selected on explicit `--kv-q8` or contexts where FP16 does not fit, e.g. `1M`). Rewriting it with a 2-stage async pipeline is the main remaining long-context opportunity.
- `lunatic-local info` still reports the Metal budget model and does not yet reflect the 32 GB FP16/scratch policy; use live `perf_glimmer`/`serve` VRAM logs for exact budgets.

## 5. Follow-up Optimization Pass (`600 W` RTX 5090, `2026-12-20`)

Added vectorized read-once host-embed loads with exact-order shared staging (`gl_embed_unweighted_rmsnorm_prenorm_q8`, `gl_df2_init_block`), a one-time device-resident DFlash-2 mask embedding row (replacing 15 redundant PCIe reads per propose round), and `min 2` Split-K for large `lm_head` grids. All target/draft outputs are **bit-identical** (`OUTPUT IDENTICAL` vs pre-pass on the LRU prompt; parity `5/5`, `16/16`, quality `20/24`, plain-vs-DFlash `24/24`).

- **`perf_glimmer` standard LRU decode:** **`381.9 tok/s`** (`5.31 tok/round`; propose `2.04 -> 1.81 ms/round`, verify `11.93 -> 11.91 ms/round`).
- **`perf_glimmer` context sweep (`ctx 135168`, `chunk 4096`):** prefill `13,203` @2K, `12,549` @8K, `10,639` @32K, `6,732 tok/s` @128K (`19.47 s`); DFlash-2+Burst `1,903` @512, `1,708` @2K, `1,642` @8K, `1,456` @32K, `1,008` @128K.
- **`compare_glimmer.py` 5-trial median:** `code` **`462.1 tok/s`** (`1.108 s`, best 514.6), `prose` **`196.1 tok/s`** (`2.611 s`), `copy` **`773.4 tok/s`** (`0.662 s`).
- **HTTP:** cold TTFT `80.3 ms` @512, `191.5 ms` @2K, `677.8 ms` @8K (`11,781 tok/s`), `2,995 ms` @32K (`10,442 tok/s`), `18.33 s` @128K (`6,808 tok/s`); warm `32K` `41.3 ms`, `479.3 tok/s` decode.

## 6. DFlash-2 Tree Verification on RTX 5090 (`2026-12-20`, post-`origin/main` merge)

Merged `origin/main` (including the RTX 3090 Q4_K / DFlash-2 tree-verification path) and ported **DFlash-2 tree verification** to the RTX 5090 `NVFP4` engine (`crates/cuda/src/glimmer.rs`, `crates/cuda/src/glimmer_dflash2.rs`, `crates/cuda/cu/glimmer_ops.cu`): a 16-node best-first selector tree (`gl_df2_selector_tree`, inverse temp default `0.5`), tree-masked decode/verify attention and logical-depth RoPE, and `gl_commit_path` KV/tap compaction of the accepted root-to-leaf path. Tree mode auto-enables on `sm_120a` with FP16 KV + `n_draft = 15` (`LUNATIC_GLIMMER_TREE=0` falls back to linear verification; `LUNATIC_GLIMMER_TREE_TEMP` tunes tree ranking).

Verified on the same `600 W` RTX 5090 (`NVFP4` + DFlash-2):

- **Standard LRU code prompt (`perf_glimmer --n-gen 512`, 3 trials):** **`521.7 tok/s`** median (`519.6 / 522.1 / 521.7`, **`7.41 tok/round`**) — **beats the RTX 3090 Q4_K TP=1 tree result (`394–402 tok/s`) by `+30%`** and matches RTX 3090 TP=2 (`502.4 tok/s`).
- **`perf_glimmer --n-gen 256` (`ctx 32768`):** **`435.3 tok/s`** (`6.07 tok/round`, up from `381.9` linear).
- **`compare_glimmer.py` 5-trial median:** `code` **`498.8 tok/s`** (`1.027 s`, best 523), `prose` **`259.7 tok/s`** (`1.971 s`, `+32%` vs linear), `copy` **`726.6 tok/s`** (`0.705 s`; suffix-burst path unchanged). Rates use the recorded wall times before rounding to milliseconds.
- **HTTP (`serve --ctx 131072`):** cold decode `287` @512 · `347` @2K · `343` @8K · `330` @32K · **`303 tok/s` @128K** (vs `246` linear); warm `32K` `41.4 ms` TTFT / `480 tok/s`.
- **Prefill unchanged:** `13,152 tok/s` @2K, `12,542` @8K, `10,643` @32K, `6,739 tok/s` @128K (`19.45 s`); plain `M=1` `86.4` @512 → `66.7` @128K.
- **Parity / quality:** `glimmer_cuda_parity` **5/5** on live 5090 (tree path exercised by `n_draft=15` greedy parity); `--gpu-parity` `max_abs=0.00000` / `16/16`; `glimmer_quality.py` plain `20/24` vs tree `20/24`, **`24/24` identical replies**; counting prompt **`870.9 tok/s`** (`14.14 tok/round`).

## 7. 32-node experiment

**The 750 tok/s goal at 512 output tokens was not met.** Fast mode reached **713.43 tok/s**, but its output differed from plain greedy. Ordered mode matched the tested plain outputs at **582.64 tok/s**. The [research patch and reproduction instructions](../../../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md#5-32-node-experiment) are separate from the default 16-node build in §6.

### What changed

The block-16 drafter still predicts at most 15 positions. The verifier evaluates an anchor plus 31 candidate nodes, including alternative branches, **not** 31 consecutive draft tokens. It uses ancestor masks for visibility and logical positions, then compacts the accepted branch's KV and hidden states. Fast attention shares work across queries; ordered attention gathers each branch in logical order and uses the single-token attention partitions.

| Cumulative change | Fast, scale 1.00 | Fast, scale 1.02 | Ordered, scale 1.00 |
|---|---:|---:|---:|
| Wider tree, attention partitioning and draft projection loads | 610.15 | — | 517.60 |
| Specialized 32-row GEMMs, packed queries and fused activation quantization | 658.62 | — | 549.72 |
| Projection lookahead and fused Split-K reductions | 692.05 | 703.41 | 575.83 |
| Parallel candidate selection, cached transition scores and retiled output projection | **701.17** | **713.43** | **582.64** |

Each cell is median decode tok/s over three fresh processes generating 512 tokens. The tree inverse temperature (0.75) and draft predictor multiplier (1.02) were tuned on this prompt, not on held-out data. At 1.00 the final build used 57 rounds. Scaling the draft predictor saved one round without changing this answer or target scoring. The last kernel changes reduced time per round from 12.973 to 12.790 ms at the same 56 rounds. Reaching 750 would require 12.167 ms per round or at most 53 rounds at the measured cost.

### What limited throughput

On the preceding 703.41 tok/s build, Nsight Systems attributed about 7.20 ms per round to verifier W4A4 projections, 1.97 ms to W4A16 attention projections and 0.49 ms to the output head. Profiled timings are excluded from the medians. Across 294 diagnostic probes of candidate ranking, depth, fanout and reranking (including controls and repeats), none beat 56 rounds and only 22 preserved the full 512-token reference. Increasing tree width alone does not extend the drafter's 15-position horizon.

### Final direct runs

`perf_glimmer` used its default prompt, “Write a complete Python LRU cache with type hints and unit tests.” (68 input tokens), standard 18-token warmup and reset, `--ctx 8192 --n-draft 15`, chunk 4,096, FP16 SWA and global KV, 81,920 shortlist rows and host-mapped embeddings (21.68 GiB with the drafter). Decode excludes the first token; end-to-end includes prompt processing. Neither includes model load. See the [individual trials and output hashes](../../../recipes/muse-glimmer-1.5/rtx5090-tree32/results.json).

| Output tokens | Mode | Decode tok/s | End-to-end tok/s | Rounds | Decode tokens/round | Text vs plain |
|---:|---|---:|---:|---:|---:|---|
| 512 | Fast, 1.00 | 701.17 | 681.37 | 57 | 8.96 | Different |
| 512 | Fast, 1.02 | 713.43 | 692.93 | 56 | 9.12 | Different |
| 512 | Ordered, 1.00 | 582.64 | 569.11 | 65 | 7.86 | Matched |
| 512 | Plain, no draft or suffix lookup (one run) | 90.70 | 90.51 | 511 | 1.00 | Reference |
| 1,024 | Fast, 1.02 | 762.32 | 750.40 | 103 | 9.93 | Not tested |

**Control for shared kernel changes:** with 32-node mode off, a single patched 16-node run reached 559.71 tok/s versus 521.12 tok/s in a single unpatched rerun. Both took 69 rounds, accepted 442 draft tokens and returned byte-identical text. The §6 three-run median of 521.7 tok/s remains the stock benchmark. The difference between 521.7 and 713.43 cannot be attributed to tree width alone.

The longer answer continued into unit tests. It yielded more tokens per round, even though rounds took **longer** (13.029 ms). At 1,024 tokens the preceding build already reached 753.40 tok/s, so the same-length gain was **1.18%**. Both builds returned identical text at that length with normal suffix lookup enabled.

### HTTP, prefill and correctness

`compare_glimmer.py` ran five trials per task at temperature 0, low reasoning effort, `--ctx 131072`, up to 512 output tokens. Rates are medians of actual output tokens divided by client wall time. Matching requires the same prompt token count, reply, output count and finish reason as the plain run for that prompt. Copy benefits from suffix lookup.

| Server | Code tok/s | Prose tok/s | Copy tok/s | Matched plain |
|---|---:|---:|---:|---:|
| Unpatched 16-node (§6) | 498.8 | 259.7 | 726.6 | 0/15 |
| Fast, 1.00 | 624.4 | 299.4 | 912.2 | 0/15 |
| Fast, 1.02 | 614.5 | 296.6 | 912.9 | 0/15 |
| Ordered, 1.00 | 598.1 | 284.3 | 754.2 | 15/15 |
| Plain, no draft or suffix lookup | 89.6 | 89.6 | 78.9 | Reference |

Increasing the predictor scale from 1.00 to 1.02 changed five code and four prose replies, but no copy replies. The unscaled predictor was faster on HTTP code and prose. For the matched ordered/plain pairs, the median per-request speedups were 6.67× for code, 3.17× for prose and 9.56× for copy. No paired speedup is claimed for different answers.

All four experimental-build configurations scored 20/24 on `glimmer_quality.py` with identical short replies and finish reasons. **Those checks did not predict agreement on longer answers.** Ordered mode's observed matches do not prove universal token or logit equivalence.

- **Prefill:** one fast 1.02 sweep (`--ctx 135168`, 23.25 GiB) measured 11,526 / 13,491 / 12,763 / 10,777 / 6,795 tok/s at 512 / 2K / 8K / 32K / 128K inputs. The 128K prefill took 19.29 s. The synthetic input repeats, so its decode rates are excluded.
- **GPU checks:** fast and ordered each passed `glimmer_cuda_parity` 5/5 and `--gpu-parity` (prefill/decode max absolute difference 0.00000, block-16 argmax 16/16). The [standalone check](../../../recipes/muse-glimmer-1.5/rtx5090-tree32/cross.cpp) matched every W4A16 Split-K plane on seven shapes, top-16 scores and IDs on 12 randomized or tie-heavy cases, and tokens and parents on 24 trees against the serial selector. Built for `sm_120a` and `sm_86`; only `sm_120a` was tested on hardware.
