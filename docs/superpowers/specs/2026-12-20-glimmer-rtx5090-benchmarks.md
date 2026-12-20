# Meta Muse Glimmer 1.5 30B (`muse-glimmer`) on NVIDIA `RTX 5090` (`32 GB`, `sm_120a`) — Optimization & Benchmarks

**Date:** 2026-12-20  
**Hardware:** `1× NVIDIA GeForce RTX 5090` (`32,607 MiB` GDDR7 @ `1,792 GB/s`, CC `12.0` / `sm_120a`, `170` SMs, `550 W` Vast.ai power cap [stock default `575 W`], driver `595.112.07`, `48` host cores; contract destroyed immediately after artifact retrieval).  
**Recipe:** [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md`](../../../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090.md)  
**Saved Record:** [`recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090-2026-12-20.json`](../../../recipes/muse-glimmer-1.5/muse-glimmer-1.5-rtx5090-2026-12-20.json)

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
- **`compare_glimmer.py` 5-trial median:** `code` **`498.5 tok/s`** (`1.027 s`, best 523), `prose` **`259.8 tok/s`** (`1.971 s`, `+33%` vs linear), `copy` **`726.2 tok/s`** (`0.705 s`; suffix-burst path unchanged).
- **HTTP (`serve --ctx 131072`):** cold decode `287` @512 · `347` @2K · `343` @8K · `330` @32K · **`303 tok/s` @128K** (vs `246` linear); warm `32K` `41.4 ms` TTFT / `480 tok/s`.
- **Prefill unchanged:** `13,152 tok/s` @2K, `12,542` @8K, `10,643` @32K, `6,739 tok/s` @128K (`19.45 s`); plain `M=1` `86.4` @512 → `66.7` @128K.
- **Parity / quality:** `glimmer_cuda_parity` **5/5** on live 5090 (tree path exercised by `n_draft=15` greedy parity); `--gpu-parity` `max_abs=0.00000` / `16/16`; `glimmer_quality.py` plain `20/24` vs tree `20/24`, **`24/24` identical replies**; counting prompt **`870.9 tok/s`** (`14.14 tok/round`).
