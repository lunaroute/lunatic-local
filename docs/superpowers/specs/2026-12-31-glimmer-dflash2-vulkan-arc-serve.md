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

## Remaining headroom

Verify is at ~95 GB/s ≈ 93 % of the 102 GB/s streaming ceiling for one 15.7 GiB weight pass;
propose is at ~79 GB/s over 1.8 GiB drafter + shortlist (~7 ms above its floor); the tap commit
(K/V via `qwen4_mm`, ~7 ms, ~3.5 %) and the propose tail are the only parts left in the round.
Prefill on Arc (a follow-up to the DFlash work): the prefill GEMMs re-read each weight row once
per 64-token grid-y tile, so a 256-token chunk streamed the trunk 4×. Dispatching them
token-tile-major (`PcGemm.pad = 1`, grid `(token tiles, row tiles)`) keeps one 64-row weight tile
in L2 across its token tiles: `gemm_kq_xmx` Q4_K kernel A/B 1.34× (`4096×6656×256`), 1.16–1.18×
(`19968×6656×256`, `6656×19968×256`), 1.04× (`×512`), bit-identical; fresh 801-token prompt
4.29–4.68 s vs 5.82–7.52 s row-major (1.35–1.5×; `LUNATIC_GLIMMER_PF_SWAP=0` opts out). Remaining
prefill levers measured: `qwen4_mm` Q4_K F16 128×256 is 1.21–1.81× faster than `gemm_kq_xmx` on
the wide-N `q`/`ff_gate` shapes but ~1.0× on `o`/`ff_down`; the `gemm_kq_xmx` epilogue already
writes coalesced (no change). Note this laptop's `xe` GPU `power_profile` is `power_saving`
(2500 MHz boost for ~5 s, then 900 MHz), so absolute prefill timings swing up to ~3× between runs
— all comparisons above are paired/alternating.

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
