# Muse Glimmer 1.5 DFlash-2 on Linux Vulkan `serve` (Intel Arc B390) — design (2026-12-31)

## Intent

`serve` on Linux Vulkan (`ModelGraph::GlimmerVk`: `GlimmerGpu` + `Qwen4DFlash2Gpu`) already ran
DFlash-2 speculative decoding for text on RDNA, but on Intel Arc it was unverified and undocumented,
its kernel paths and defaults were tuned for RDNA, the drafter had never been measured with the
`serve` wiring, and vision requests skipped it entirely. Goal: verify end-to-end on Arc B390 against
plain decoding, tune the drafter/verify paths for Xe, extend DFlash to fresh image prompts without
losing the image-digest prefix cache, and record the numbers, rules and dead ends.

PRs: #362 (verify + docs), #364 (Xe drafter propose + verify `nr`), #366 (vision drafter),
#368 (heap-aware shortlist default). Recipe: [`recipes/glimmer-1.5-arc-b390.md`](../../../recipes/glimmer-1.5-arc-b390.md).

## Diagnosis (measured on Arc B390)

Baseline round (default tree w=8, b=1, `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `--ctx 8192`):

| stage | before | floor at ~100 GB/s DRAM | note |
|---|---:|---:|---|
| verify (M=8, `gemm_kq` dp4a, `nr = 2`) | 180–188 ms | ~166 ms (15.7 GiB trunk + LM head once) | already ~90 GB/s |
| propose (drafter 1.8 GiB + 65,536-row LM-head shortlist, `qwen4_mm` fmt-24) | 44–53 ms | ~22 ms (~2.2 GB) | ~38 GB/s |
| tap commit (K/V projections, `qwen4_mm` Q4_K) | 5–8 ms (spikes 26–28) | — | ~38 MB of weights |
| host (readback + Viterbi walk + tree) | 1.3 ms | — | readback 0.1, walk 1.0, grow_tree 0.2 |

Round = `propose + verify + commit ≈ 245 ms`, yield 4.53 tokens/round (5 prompts) → 13.5–33.2 tok/s
vs 6.0–6.4 tok/s plain.

Other findings:
- Verify `nr` (rows per workgroup, `gemm_kq.comp` spec 8) defaulted to 2 everywhere; at Arc's
  `M = 8` it halves the workgroup grid: `nr = 1` gives 167 ms, `nr = 2` 188 ms. At `M = 16` the
  order flips: `nr = 2` 230 ms, `nr = 1` 313 ms.
- The 16-token drafter `propose` (drafter block 16, `nr = 2`) prefers `nr = 2` (28 ms vs 35 ms at 1).
- `serve`'s vision branch (`ModelGraph::GlimmerVk` in `chat_tokens_mm...)` called
  `GlimmerGpu::generate_stream_mm(..., None, ...)`: no drafter at all, so image answers decoded at
  plain ~7 tok/s. `generate_stream_embs` already accepted `df2` + `embs`.
- A fresh image prompt shares only the ~48-token chat template with history, so `reusable_prefix_len_mm`
  is not 0 — an `mm_cached == 0` gate would skip the drafter on the first image.
- Shortlist default was fixed at 65,536 rows; the CUDA/Metal rule (`98,304` on ≥28 GiB) never applied
  to Vulkan.

## Decisions

1. **Drafter propose on Xe = batched dp4a `gemm_kq`** (`qwen4_dflash2_gpu.rs`). The RDNA branch
   (`Q4_OP_F16_TO_Q8` + `gemm_kq`, `nr = 2`, canonical Q4_K) now also runs for
   `coop_mat_i8_xmx`, and Intel Xe keeps canonical Q4_K instead of repacking params for
   `Q4_MM_Q4K_UNIFORM` (kept for Metal). Propose 44–53 → 28–30 ms (~79 GB/s).
2. **Verify `LUNATIC_GLIMMER_NR` Xe default is batch-aware**: `1` at `batch ≤ 8`, `2` at `batch 16`
   (RDNA unchanged at 2). Verify 167 ms at M=8 (≈95 GB/s = the 102 GB/s streaming ceiling) and
   230–235 ms at M=16.
3. **Tree width stays 8** (`LUNATIC_GLIMMER_TREE=16` measurable: 5.53 vs 4.80 tok/round at
   235 vs 165 ms verify → 23.57 s vs 18.51 s over 5 prompts; `=0` linear 24.55 s, best only on
   counting at 52.7 tok/s).
4. **Heap-aware LM-head shortlist default** (`qwen4_dflash2_gpu.rs`): 98,304 rows when
   `device_local_heap_bytes() - allocated > 32,768 × row_bytes + 2 GiB`, else 65,536;
   `LUNATIC_DFLASH2_VOCAB` still overrides. A–B–A–B, 5 prompts: 73 → 69 rounds, 4.53 → 4.80
   tokens/round (+6 %) at ~same propose time → +4–5 % decode for ~0.14 GiB.
5. **DFlash on fresh image prompts** (`generate_stream_mm` takes `Option<&mut Qwen4DFlash2Gpu>`;
   `serve` passes it when `mm_cached * 2 < prompt tokens`). Image rows reach the drafter through
   the committed target taps (its `observe_tokens` prompt upload is skipped when `embs.is_some()`,
   because image digest ids are FNV mod vocab, not tokens). A repeated image keeps
   `None` and its image-digest prefix cache.
6. **`LUNATIC_GLIMMER_DFLASH_TIMING=1`** logs `[df2] prefill … (drafter commit)`, `[df2] round
   w=… propose/verify -> N tok`, `[df2] post compact/commit`.

## Rejected

- **`gemm_kq_xmx` (XMX int8, 8×16×32) as the verify GEMM**: 442 ms at M=8 and 395 ms at M=16 vs
  166/211 ms dp4a — its 64-token tile wastes 7/8 lanes at M=8/16 and sustains only ~35 GB/s at
  small M (grid is `rows/64`, weights re-read per token tile). Reverted.
- **`LUNATIC_DFLASH2_BS=8`** (smaller drafter block): propose 24 ms (−5 ms) but 4.73 vs 4.94
  tokens/round (−4 %), net slower.
- **`LUNATIC_GLIMMER_TREE=16` as the default**: verify 235 ms vs 165 ms for +0.7 tokens/round;
  slower on 4/5 prompts.
- **Adaptive tree 8/16**: after the `nr` fix tree-16 never beats tree-8 by more than ~7 % on
  prose, not worth the logic.

## Measurements (Arc B390, `--ctx 8192`, `temperature: 0`, SSE decode rate excludes TTFT)

| Prompt (completion tokens) | `--no-draft` | Default DFlash-2 | Speedup |
|---|---:|---:|---:|
| Count 1–40 then done (120) | 6.5 tok/s | **40.6 tok/s** | 6.2× |
| Python reverse-list + 2 sentences (111 / 120) | 6.5 | **18.2** | 2.8× |
| Why the sky is blue (43) | 6.3 | **14.6** | 2.3× |
| Capital of France + longest river (19) | 6.1 | **22.5** | 3.7× |
| Months of the year (23) | 6.1 | **36.3** | 6.0× |

- 5-prompt wall **49.99 s → 18.51 s (2.70×)**; 69 rounds × 4.80 tokens/round; round
  `propose 29.6 + verify 165.4 + commit ~7 ≈ 202 ms`.
- `LUNATIC_GLIMMER_TREE=16`: 23.57 s (58 rounds, 5.53 tok/round, verify 235.2 ms);
  `=0` linear: 24.55 s (52.7 / 13.8 / 8.5 / 13.6 / 23.1 tok/s).
- Sampled `temperature: 0.6` (code prompt, 64 tokens, seed 1234): **23.8 tok/s** vs 6.7 plain,
  seed-deterministic (its linear 8/16-block verify path benefits from the same propose/nr fixes).
- Fresh-prompt prefill costs the ordinary target prefill plus ~0.15 s: `df.reset_state` 4–9 ms,
  prompt shortlist observe 4 ms warm / 29–38 ms cold, drafter tap commit 23–53 ms per 256-token
  chunk (image prompt 440 tokens: 2 chunks, 70 ms commit, TTFT 4.78 s vs 4.73 s plain).
- **Vision** (NYT 640×488 page, 450 prompt tokens, 96-token transcription answer): decode
  **7.0 → 19.4 tok/s**, total **18.37 → 9.68 s**, byte-identical answer; rounds accept 1–8 tokens
  (~4.3/round). Repeated identical image: cached 449/450 on the plain path, 0.37–0.46 s first
  token, same answer with and without `--draft`.
- **Parity** (`--no-draft` vs draft, same 5 prompts): 4/5 byte-identical; the code prompt flips
  one near-tie at char 470 (EOS 9 tokens later), same for tree 8/16 and linear — the `M = 8/16`
  GEMM reduction order vs the `M = 1` loop (the CUDA `sm_86` caveat). Counting matches all 120
  tokens; the five texts are byte-identical across the propose/verify/shortlist tunings.
- **Prefix reuse / other surfaces**: 2-turn chat continuation reuses with the drafter
  (`cached_tokens` 73/92 `prefix-hit`; plain 72/90); an identical repeated text prompt re-prefills
  (`anchor-gap`, 0/60 vs 59/60) because the drafter must continue from `df_prefix_len`.
  `/v1/systemone` and `/v1/decisions` return identical values with the drafter attached and skip
  it (`is_duplicate 0.999493`, `owner billing 0.991042`, `can_merge 0.998771`). `--draft <path>`
  and `--no-draft` work as on text.

## Wider-token-tile prefill GEMM (`gemm_kq_xmx` 128-token tile)

Follow-up to the grid swap: the 64-row × 64-token `gemm_kq_xmx` tile still reads each weight row
once per 64-token tile (even from L2), so every output re-pays the weight/param global loads.

- **Change:** compile the same shader a second time with `-DXMX_T128=1`
  (`gemm_kq_xmx_t128.spv`; `NTS = 4` token subgroups, `TB = 32 * NTS = 128` tokens, `WG = 256` =
  4 row × 4 token SIMD16 subgroups; each subgroup still covers 16 rows × 32 tokens with the same
  32 f32 accumulators, and the weight-loader threads stay `t < 128`). Shared grows from ~11.6 KiB
  to 17 KiB (`sh_a[2*TB*8]`, `sh_sa[2*TB]`, `sh_asum2[2*TB*2]`). No new push constants or spec
  constants; `pipe_gemm_kq_xmx_t128` returns `None` unless `coop_mat_i8_xmx` and a format the
  variant supports. Glimmer prefill (`prefill` and `run_prefill_segmented`) picks the t128 pipe
  above 64 tokens (`m > 64`, tile 128 in the grid), t64 below (`LUNATIC_GLIMMER_PF_T128=0` opts
  out).
- **Kernel A/B (`gemm_kq_xmx_q4k_t128_bench`, bit-identical output asserted, paired rounds):**
  `19968×6656×256` 5.19 → 3.84 ms (1.35×), `19968×6656×1024` 20.75 → 16.15 ms (1.29×),
  `4096×6656×256` 1.77 → 1.71 ms (1.04×), `6656×19968×256` 4.74 → 4.50 ms (1.05×), `×512` 1.00×,
  `×768` 1.03×, `4096×6656×96` 0.96× (tie; weight reads halved but both tiles 75 % full).
  Run-to-run spread on this GPU is ±10–35 % within a shape, so the end-to-end test is the
  authority.
- **End to end (651-token fresh prompt, `serve --ctx 4096 --no-draft`, `max_tokens: 1`,
  A–B–A–B with two server restarts per setting):** t64 `3,608–3,881 ms` vs t128
  `2,636–2,789 ms` → **1.36–1.39×**, greedy first token identical; a 312-token prompt with 32
  greedy tokens produced byte-identical text with t128 on and off.
- **Parity:** `glimmer_gpu` toy suite 5/5 (Q8_0 + IQ4_XS prefill/decode verify, KV snapshot,
  segmented `eval_logits_batch`, tree verify) and the two ignored real-checkpoint DFlash-2 tests
  (`glimmer_vk_dflash2_matches_plain_greedy`, `…_on_image_prompt`) pass with t128 prefill active.

## Remaining headroom

Verify is at ~93 GB/s ≈ 91 % of the 102 GB/s streaming ceiling for one 15.7 GiB weight pass;
propose is at ~75 GB/s over the 1.8 GiB drafter + 368 MB shortlist head, and the tap commit
(K/V via `qwen4_mm`, ~6–8 ms) is the only other GPU tail.

**Round-tail sweep (2026-12-31, `main` `d13bfb7b`).** Per-round medians on a 512-token code prompt
(113 rounds, 4.5 tok/round): propose 33.7 ms (GPU submit 32.7), verify 169.8, commit 8.1, tap copy
0.2, compact 0.0, shortlist observe 0 (mean 1.9, spikes to 25 ms when a token is missing from the
shortlist); the round is ~215 ms. **Kept:** the 98,304-row `Q4_K` shortlist LM head (368 MB) now
takes the coalesced dp4a `gemv_kq` path on Xe too (`coop_mat_i8_xmx`, `nr = 2` at the 16-token
batch; previously RDNA-only, Xe fell through to F16 `qwen4_mm`): propose GPU `32.7 → 31.0 ms`
(A–B–A–B, two prompts), rounds and tokens identical (265 rounds, 3.86 tok/round) so acceptance is
unchanged. **Rejected** (same prompt): BF16 `conv_proj`/`selector_hidden` via `Q4_OP_GEMV_BF16` on
Xe (propose +1.4 ms), `NR = 4` for the Q4_K GEMV (propose +3.5 ms), commit fc/KV through the
coalesced dp4a path (commit `8.1 → 2.1 ms` but activation int8 quantization drops acceptance
`3.86 → 3.66 tok/round` → +14 rounds ≈ +2.9 s > 1.1 s saved), BF16 `conv_proj` `BM = 32` (within
noise; a skip-probe puts all ten BF16 conv_proj GEMMs at only ~3.9 ms of propose), and the drafter
Q4_K on the verify dp4a `gemm_kq` tile at M = 16 (69.6 ms, wrong `HAS_ASUM` scale layout).
Prefill on Arc now runs the 64-row × 128-token XMX tile with the token-tile-major grid. Remaining
prefill levers measured: `qwen4_mm` Q4_K F16 128×256 is 1.21–1.81× faster than `gemm_kq_xmx` on
the wide-N `q`/`ff_gate` shapes but ~1.0× on `o`/`ff_down`; the `gemm_kq_xmx` epilogue already
writes coalesced (no change). **Rejected: a 256-token tile** (`-DXMX_T256=1`, WG 512 = 4 row × 8
token subgroups, ~28 KiB shared) was built and benched against t64/t128: t256 ≈ t128 within the
±10–15 % paired spread (`19968×6656×256` 1.23–1.42× vs t64 against t128's 1.30–1.32×,
`19968×6656×512` 1.04–1.22× vs 1.05–1.15×, `6144×2048×512` 1.08–1.30× vs 1.11–1.26×) and clearly
worse at small or 256-multiple chunks (`4096×6656×96` 0.71–0.73×, `4096×6656×256` 0.84–1.15×,
`4096×6656×768` 0.96–0.99×, `19968×6656×1024` 1.04× vs t128 1.06–1.21×): the 512-thread workgroup
costs occupancy and one token tile loses the token-tile-major L2 reuse. The variant was removed
(output was bit-identical to t64/t128 in both runs). `hunyuan_gpu.rs`
(`HY_PF_CHUNK = 512`, row-major `pad = 0`) and `inkling_gpu.rs` also use `pipe_gemm_kq` on Xe and
could take the same t128 pipe. Note this laptop's `xe` GPU `power_profile` reads `power_saving`
(`powerprofilesctl` is `performance`, but the driver node is root-only: 2500 MHz boost for ~5 s,
then 900 MHz), so absolute prefill timings swing up to ~3× between runs — all comparisons above
are paired/alternating.

## Verification

- `crates/model/tests/glimmer_gpu_dflash.rs` (`#[ignore]`, `GLIMMER_GGUF` + `GLIMMER_DRAFT` or
  sibling `dflash-*.gguf`):
  `glimmer_vk_dflash2_matches_plain_greedy` (counting prompt token-for-token for 32 tokens,
  seeded `T = 0.6` deterministic) and
  `glimmer_vk_dflash2_matches_plain_greedy_on_image_prompt` (synthetic `EncodedImage` rows built
  from real token embeddings so logits are not near-ties; 24 greedy tokens match plain).
- `crates/model/tests/glimmer_gpu.rs` (4 toy tests; `verify_tree8/16_greedy` +
  `compact_tree_kv` parity against sequential decode on the same kernels).
- `serve` runs behind the tables: A–B–A–B 5-prompt script, vision script, `/tmp/gl_*.py` style
  SSE harnesses; `LUNATIC_GLIMMER_DFLASH_TIMING=1` gives the per-round breakdown.

## Non-goals

- Sampled (`T > 0`) tree rejection for `GlimmerGpu`: it stays on the linear 8/16-block verify
  (23.8 tok/s at T = 0.6); `sample::walk_drafts_reject` + `propose_tree_with_commit_stoch` exist
  but would need a logits tree verify on `GlimmerGpu` and showed unclear headroom.
- RDNA / Metal / CUDA re-measurement: defaults there are unchanged (RDNA keeps `nr = 2`, Metal
  keeps `Q4_MM_Q4K_UNIFORM`), though the heap-aware shortlist applies wherever the heap allows.
- Prefill kernel rework (`gemm_kq_xmx` effective bandwidth) and a 32-node tree (needs `u32`
  ancestor masks and new verify commands; yield is capped by the drafter's 16-token block).
