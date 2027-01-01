# Muse Glimmer 1.5 30B INT4 — Linux Intel Arc B390

`perf_glimmer_xe` runs single-user greedy text completions on Vulkan with Intel Xe SIMD32 and SIMD16 XMX. It is a source benchmark, not a chat server. No projector, tool parsing, sampling or automatic draft discovery. Use [Meta's official GGUF export](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), not Q4_K_M or NVFP4.

```bash
cargo build --release --locked --bin perf_glimmer_xe
dir="$PWD/models/Muse-Glimmer-1.5-30B-GGUF"
export GLIMMER="$dir/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
export GLIMMER_DRAFT="$dir/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
b=target/release/perf_glimmer_xe
p='Write Python code for a stable merge sort and include examples and unit tests.'
"$b" --model "$GLIMMER" --prompt "$p" --ctx 8192 --gen 64 --repeat 3
"$b" --model "$GLIMMER" --prompt "$p" --ctx 8192 --gen 64 --repeat 3 --dflash "$GLIMMER_DRAFT"
```

`--prompt` prepends BOS. For a tokenizer-independent comparison use `--ids '[200000,954,7963,323,11698,373]'` instead. The first prediction should be `13796` (` Paris`). Compare `tokens`, not the displayed text alone. `--repeat` reprocesses the prompt on each run; the drafter's dynamic vocabulary can warm up. The first run builds sibling `.qsc` caches; keep them. Allow about 18 GiB of additional disk for both caches. The benchmark checks the GPU heap and available RAM including reclaimable GPU pages plus 2 GiB headroom before loading. The checkpoint's advertised context limit is not a promise of fit.

- Default: Q4_K weights, Q8 activations and FP16 KV. Only the local layers rotate Q/K. Local KV holds the 2,048-token window plus up to 255 rows for safe chunk writes. Global layers store all positions.
- `--xmx`: FP16 matrix inputs with FP32 accumulation for prefill only. Faster on long prompts, but can change near-tied decisions. Compare against the same prompt path when checking speculative parity.
- `--dflash FILE`: the official 16-token DFlash-2 drafter, not MTP. Verify up to four or eight inputs with the target's Q8 arithmetic. Use the smallest gap between the two best reranked scores across the first four proposals. Verify wide for gaps ≥0.8, or ≥0.35 when recent acceptance or a long context favors widening. These are empirical thresholds, not calibrated probabilities. The target still decides each token. Only consumed inputs advance draft state. Target and draft transformer projections run on GPU; the shared DFlash-2 selector reranks shortlisted candidates on the host.
- Each JSON line includes prompt IDs, generated IDs, text, time to first token, prefill rate and decode rate. Decode counts tokens after the first and includes proposal, verification and state commits. It excludes model loading, tokenization and printing.

## Xe greedy readback — 2026-12-20

Only the **standalone Xe harness** changed. With the same official INT4 checkpoint, plain greedy decoding measured **6.44 → 6.73 tok/s** (+4.4%). All 64 IDs matched in each warmup and measured run. Four fresh processes, `9ad0f03` / candidate / candidate / `9ad0f03`, one warmup and one measured repetition per process:

```sh
"$b" --model "$GLIMMER" --ctx 8192 --gen 64 --repeat 2 \
  --prompt 'Write Python code for a stable merge sort and include examples and unit tests.'
```

The [raw rows](arc-b390-readback-2026-12-20.csv) labelled `gl-xe` hash compact JSON arrays of input and output IDs, not decoded text. See the [comparison protocol](../docs/BENCHMARKS.md#inkling-and-flint-sampled-readback-on-arc-b390). The separate `GlimmerVk` server loaded the sibling DFlash-2 draft at 32K, but the two baseline processes produced different seeded text for **both** sampled cases. All `gl` HTTP observations are excluded. Greedy used a different verifier and only read full scores at prefill; its timing variation does not justify a sampled optimization. The server allocation stays unchanged.

## B390 benchmark — 2026-12-19

[Inputs and all 60 measurements](glimmer-1.5-arc-b390-2026-12-19.json) · Lunatic `b8af11f` vs llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841` on Intel Arc B390 Xe3 UMA, Linux 7.3.6-17-omarchy. Official target and draft, context 8192, one user, greedy, three sequential requests per cell in a fresh process, no prompt reuse. Each engine ran separately, llama.cpp first. The first request is included in each median; model load is not. Native here means the Xe harness at `b8af11f`, not an HTTP server. DFlash-2 is opt-in in both engines.

**Version note:** The snapshot predates integration with upstream `cb8c05d`. At `b8af11f` the Xe binary was named `perf_glimmer`; on the integrated branch use `perf_glimmer_xe`. The separate upstream `perf_glimmer` uses a different CLI and graph. The Xe harness uses adjacent-pair rotation for local target attention and split-half rotation for the 16-row DFlash-2 assistant. Do not apply the target's rotary layout to the assistant: output parity alone will not catch the resulting loss of draft acceptance.

**Integration check (`3f378cb`).** Replaying all five cases three times per Xe mode after the upstream merge reproduced every saved output hash and every DFlash round count. Xe draft decode medians in table order were 13.35, 12.72, 15.54, 21.73 and 20.81 tok/s. This was an Xe-only recheck, not a new paired comparison. The original results below remain unchanged.

**Median decode tokens/s** (excludes first token). The last two columns give the first request alone, not a cold disk load.

| Case (input → output) | llama plain | Native | llama draft | Native draft | First llama draft | First native draft |
|---|---:|---:|---:|---:|---:|---:|
| 0 · Merge sort 16 → 64 | 5.48 | 6.55 | 11.03 | 14.17 | 10.27 | 11.91 |
| 1 · Tides 19 → 64 | 6.24 | 6.58 | 7.36 | 12.72 | 6.87 | 12.19 |
| 2 · README 512 → 64 | 6.25 | 6.18 | 13.47 | 15.50 | 11.64 | 14.56 |
| 3 · Retrieval 2,333 → 43 | 6.32 | 4.30 | 18.99 | 21.76 | 18.11 | 19.14 |
| 0s · Merge sort 16 → 256 | 6.42 | 6.45 | 15.95 | 16.83 | 15.52 | 15.31 |

**Median prompt tokens/s** and approximate draft-enabled generation time in seconds. Time is the median of each run's reported prompt time plus `(output−1)/decode_rate`; not HTTP latency. Native prompt time includes the first prediction. llama.cpp reports prompt evaluation time. These boundaries are not identical.

| Case | llama plain | Native | llama draft | Native draft | llama seconds | Native seconds |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 26.60 | 49.05 | 28.91 | 48.10 | 6.26 | 4.78 |
| 1 | 48.52 | 40.46 | 33.72 | 39.39 | 9.10 | 5.44 |
| 2 | 84.56 | 51.05 | 347.09 | 307.46 | 6.15 | 5.73 |
| 3 | 342.36 | 222.98 | 323.19 | 226.13 | 9.54 | 12.24 |
| 0s | 42.19 | 48.63 | 42.27 | 43.42 | 16.37 | 15.52 |

**Parity and limits.** Native DFlash matched native plain on all 1,473 paired output IDs. Both engines agreed on every token in cases 0–2. In case 3 both returned `582139` after repetitive filler, then native emitted EOT and llama.cpp a newline at token 43. For 0s both native paths emitted `20694` at token 100 versus llama.cpp `1015`. The last two cases measure the same input and length, not identical continuations. The native draft median led on all five decode rows, but retrieval was slower including prefill. Power and memory traffic were not locked. In particular PP512 and the short llama.cpp rates varied substantially across sessions; do not treat this as a guaranteed speedup or replace faster earlier controls with slower ones.

**What changed.** In separate alternating tests after one warm-up, current-proposal margins vs history alone raised sustained code from 19.87 to 20.80 tok/s (68 → 64 rounds), a 128-token heat-pump explanation from 13.63 to 14.73, and a 128-token LRU cache task from 14.02 to 15.48. README slipped from 15.61 to 15.48. Two measured runs per path; these are not the 60-run comparison above. Fusing SwiGLU with XMX packing showed no consistent gain and was reverted.

**Replay.** Use `prompts["0"]` for both 0 and 0s. Cases 2 and 3 alone use `--xmx` in Lunatic. The JSON stores the exact IDs and SHA-256 of each output as consecutive little-endian u32s. `plain_prefix` is the common prefix length with the corresponding llama.cpp plain run. For instance:

```bash
ids=$(python -c 'import json; print(json.load(open("recipes/glimmer-1.5-arc-b390-2026-12-19.json"))["prompts"]["2"])')
"$b" --model "$GLIMMER" --ids "$ids" --ctx 8192 --gen 64 --repeat 3 --xmx --dflash "$GLIMMER_DRAFT"
```

## Earlier B390 measurements (before confidence gating)

Median generated tokens/s from three sequential runs per cell, 8K context, 64 greedy outputs per run. These are engine decode rates, not end-to-end HTTP latency. Rates vary with shared-memory traffic and power state. The short inputs use Q8 prefill; the 512-token input uses `--xmx` for `perf_glimmer`.

| Raw prompt | llama.cpp plain | Native | llama.cpp DFlash-2 default | Native + DFlash-2 |
|---|---:|---:|---:|---:|
| Merge sort, 16 tokens | 6.37 | 6.70 | 13.13 | 13.58 |
| Tides, 19 tokens | 6.49 | 6.70 | 9.65 | 9.96 |
| README, 512 tokens | 5.77 | 6.20 | 13.68 | 15.46 |

For the second input use `Write a detailed 300 word explanation of tides and the lunar cycle for a science class.` For the third, prepend `Summarize the following documentation in six bullet points for an engineer.` and a newline to README.md at `0239635`, tokenize with BOS and keep the first 512 IDs. All 18 native outputs matched the corresponding plain llama.cpp token sequence. The llama.cpp speculative runs did not always produce the same tokens. The reference columns use the faster median per workload across the recorded llama.cpp runs. The 512-token prompt processed at 314 vs 311 tokens/s plain and 305 vs 336 with drafting (native vs llama.cpp). The previous native build (`6c06efb`) measured 263 and 157 respectively.

The speculative lead depends on warm-up. First-run native DFlash-2 decode was 11.98, 9.61 and 14.60 tokens/s respectively. Relative to the previous build's medians (12.35, 10.87, 12.56), code and README improved but prose regressed in this run. A separate 2,333-token retrieval smoke test returned `582139` in all three runs, 20.86 tokens/s median vs one llama.cpp run at 19.49. That is not a matched three-run comparison. The pipelined attention test compares every output bit after local ring wrap; the live rejection test compares all 202,048 continuation logits on a short prompt.

### Wide verification on Xe3

For five to eight inputs, the verifier uses an eight-row SIMD32 kernel that shares Q8 activation reads between the gate and up projections and computes SwiGLU before writing the result. Both matrices must have uniform Q4_K parameters. Four-row verification, scalar decode and prefill keep their separate projections. The live rejection test also compares all 1,616,384 wide-row logits bit for bit with independent scalar steps.

In a separate experiment, after one warm-up per prompt, alternating separate and fused verification in the same process gave these medians (four runs per path). The comparison rebuilds recorded verification commands on each switch. These small deltas are not a new llama.cpp comparison or a cold-start guarantee.

| Decode tokens/s | Separate | Fused | Change |
|---|---:|---:|---:|
| Code | 13.63 | 13.75 | +0.9% |
| Prose | 11.89 | 11.95 | +0.5% |
| README | 15.22 | 15.38 | +1.1% |
| Retrieval | 20.75 | 21.15 | +1.9% |

## Recheck

```bash
cargo test --release --locked -p model --lib glimmer_xe -- --include-ignored --test-threads=1
cargo test --release --locked -p kernels --test qwen4_ops -- --test-threads=1
cargo test --release --locked -p lunatic-local --test glimmer_xe -- --include-ignored --test-threads=1
```

For a reference use llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841` with `-dev Vulkan0 -ngl all -fa on -c 8192 -np 1 --no-mmproj --fit off`. For speculative runs add `--spec-type draft-dflash2 -md "$GLIMMER_DRAFT" -ngld all`. Submit verbatim token arrays to `/completion` with `temperature: 0`, `cache_prompt: false`, `return_tokens: true`, `ignore_eos: true`, `seed: 42`, `n_predict` equal to the row's output count. Confirm `cache_n: 0` and the full `prompt_n`. Compare against both plain and default speculative settings. [Meta Muse Inference](https://github.com/meta-models/muse-inference) lists Apple Silicon, NVIDIA CUDA and AMD ROCm, not Intel Vulkan. The B390 can run this Xe harness, but the results establish no speed advantage over Muse Inference.

## DFlash-2 speculative decoding on `serve` (verified 2026-12-30)

Design, measurements, rejected tuning attempts and remaining headroom:
[`docs/superpowers/specs/2026-12-31-glimmer-dflash2-vulkan-arc-serve.md`](../docs/superpowers/specs/2026-12-31-glimmer-dflash2-vulkan-arc-serve.md).

`serve` on Linux Vulkan auto-discovers a sibling `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`
(or `dflash/…`, or `--draft <path>`; `--no-draft` turns it off) and loads it beside the trunk on
Intel Arc. The drafter is the same `Qwen4DFlash2Gpu` engine as CUDA/AMD Vulkan; on Xe its
canonical `Q4_K` weights run the 16-token `propose` block through the batched dp4a `gemm_kq`
kernels (`Q4_OP_F16_TO_Q8` + `gemm_kq`), the target verifies `M = 8` (default) or `M = 16` trees
through `verify_tree{8,16}_greedy` at `nr = 1` / `nr = 2` (`LUNATIC_GLIMMER_NR` Xe defaults).

```bash
./target/release/lunatic-local serve models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --host 127.0.0.1 --port 18080 --ctx 8192    # drafter + mmproj auto-discovered
LUNATIC_GLIMMER_DFLASH_TIMING=1 ./target/release/lunatic-local serve ...   # log prefill/commit/round timings
# knobs: --draft <file> / --no-draft, LUNATIC_GLIMMER_TREE=8|16|0
```

Measured on **Core Ultra X7 358H / Arc B390** (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`,
`--ctx 8192`, `temperature: 0`, `reasoning_effort: "none"`, SSE requests: decode rate excludes
TTFT; fresh server per mode, warm-up request first; run-to-run variance ~±10–15 % from iGPU
clocks):

| Prompt (completion tokens) | `--no-draft` decode | Default DFlash-2 (tree w=8) | Speedup |
|---|---:|---:|---:|
| Count 1–40 then done (120) | 6.5 tok/s | **40.6 tok/s** | 6.2× |
| Python reverse-list + 2 sentences (111 / 120) | 6.5 tok/s | **18.2 tok/s** | 2.8× |
| Why the sky is blue (43) | 6.3 tok/s | **14.6 tok/s** | 2.3× |
| Capital of France + longest river (19) | 6.1 tok/s | **22.5 tok/s** | 3.7× |
| Months of the year (23) | 6.1 tok/s | **36.3 tok/s** | 6.0× |

Five-prompt wall time **49.99 s (`--no-draft`) → 18.51 s (default) = 2.70×** aggregate.
Round economics (default tree, 69 rounds / 331 tokens incl. the warm-up reply): **4.80 tokens per
round**, propose `29.6 ms` + verify `165.4 ms` + tap commit `~7 ms` ≈ `202 ms` per round. The M=8
verify reads the 15.7 GiB trunk once at `~95 GB/s` (the DRAM ceiling); the drafter propose reads
the 1.8 GiB drafter + LM-head shortlist at `~79 GB/s`.

`LUNATIC_GLIMMER_TREE` variants on the same five prompts:

| Mode | 5-prompt wall | Tokens/round | Propose / verify | Decode tok/s (count / code / prose / capital / months) |
|---|---:|---:|---|---|
| default (tree w=8) | **18.51 s** | 4.80 (69 rounds) | 29.6 / 165.4 ms | 40.6 / 18.2 / 14.6 / 22.5 / 36.3 |
| `LUNATIC_GLIMMER_TREE=16` | 23.57 s | 5.53 (58 rounds) | 29.4 / 235.2 ms | 29.9 / 16.5 / 13.8 / 16.7 / 27.5 |
| `LUNATIC_GLIMMER_TREE=0` (linear 8-block) | 24.55 s | — | — | 52.7 / 13.8 / 8.5 / 13.6 / 23.1 |

- **Kernel paths tuned for Xe:** the drafter's 16-token `propose` block runs canonical Q4_K through
  the batched dp4a `gemm_kq` kernels (`Q4_OP_F16_TO_Q8` + `gemm_kq`, `nr = 2`) instead of `qwen4_mm`
  fmt-24 (`Q4_MM_Q4K_UNIFORM`, kept for Metal): propose `44–53 → 29 ms` (Arc B390 ~38 → ~79 GB/s).
  `LUNATIC_GLIMMER_NR` defaults to `1` on Xe for the 8-token verify (`167` vs `188 ms` at `nr = 2`)
  and stays `2` for the 16-token verify. The draft/tap `commit` (K/V projections only, ~7 ms) is
  the remaining non-trunk cost.
- **LM-head shortlist default is heap-aware** (`LUNATIC_DFLASH2_VOCAB` overrides): 98,304 rows when
  the device-local heap has ≥ 2 GiB spare beyond the extra ~0.14 GiB, else 65,536. On Arc B390
  (A–B–A–B, 5 prompts) 98,304 gives **73 → 69 rounds**, `4.53 → 4.80` tokens/round (+6 %) at about
  the same propose time (`29.9–30.1` vs `27.9–30.1 ms`): **+4–5 % decode**.
- **Shortlist LM head on Xe:** the 98,304-row `Q4_K` shortlist head (368 MB) now runs the coalesced dp4a `gemv_kq` path on Intel Xe (`coop_mat_i8_xmx`, `nr = 2`; was RDNA-only, so Xe used F16 `qwen4_mm`): propose GPU `32.7 → 31.0 ms` per round with identical rounds/tokens (acceptance unchanged). Rejected on the same prompt: BF16 `conv_proj` GEMV (+1.4 ms), `NR = 4` (+3.5 ms), commit KQ (commit 8.1 → 2.1 ms but acceptance 3.86 → 3.66 tok/round), BF16 `BM = 32` (noise; the ten BF16 conv_proj GEMMs are only ~3.9 ms), `gemm_kq` tile at M = 16 (69.6 ms).
- **Tried and rejected on Arc B390:** `gemm_kq_xmx` as the verify GEMM (`442`/`395 ms` at M=8/16
  vs `166`/`211` dp4a: its 64-token tile wastes lanes and sustains only ~35 GB/s at small M);
  `LUNATIC_DFLASH2_BS=8` (propose 24 ms but yield −4 %, net slower); `LUNATIC_GLIMMER_TREE=16` as
  the default (verify `235 ms` vs `165 ms` for +0.7 tokens/round, net slower on 4/5 prompts).
- **Image prompts:** the drafter also runs for fresh image prompts (`serve` passes it when the
  prompt is not mostly cached; see the vision section): 96-token answer on the NYT page decodes
  at **19.4 tok/s** vs 7.0 plain, same text, and the repeated image keeps its `449/450`
  image-digest prefix cache. In `generate_stream_embs` the prompt shortlist upload is skipped
  when image embeddings are present (digest ids are not real tokens).
- **Greedy parity vs `--no-draft`:** 4/5 prompts byte-identical text. The 5th (the code prompt)
  matches the first 470 characters and then flips one near-tie in its final sentence
  (`… returning the new head …` vs `… or extra storage.`, so EOS lands 9 tokens later) — the same
  flip for tree w=8, tree w=16 and the linear chain, i.e. a property of the target running at
  `M = 8/16` (the `gemm_kq` Xe GEMM reduction order) instead of the `M = 1` loop, the CUDA `sm_86`
  caveat. The counting prompt matched all 120 tokens, and the five generated texts are identical
  to the pre-tuning build (the int8 drafter activations change no proposal in practice).
- **Sampled `temperature: 0.6`:** **23.8 tok/s** with the drafter on the code prompt (64 tokens,
  seed 1234) vs 6.7 plain; with a fixed seed the same reply is produced twice (and a different
  seed differs).
- **Prefill with the drafter attached:** fresh prompts cost the ordinary target prefill plus
  ~0.15 s of drafter work — `df.reset_state` 4–9 ms, prompt shortlist observe 4 ms warm / 29–38 ms
  cold, and the drafter tap commit 23–53 ms per 256-token chunk. TTFT 0.36–0.67 s vs 0.49–0.54 s
  plain.
- **Prefix reuse:** a two-turn chat continuation (user, assistant reply, next user) reuses the
  cached prefix with the drafter attached (`cached_tokens` 73/92, `prefix-hit`; `--no-draft`
  72/90). An identical single user prompt repeated after a generation re-prefills
  (`cached_tokens` 0/60, `anchor-gap`) because the drafter state must continue from
  `df_prefix_len` — `--no-draft` reports `59/60` `prefix-hit`. Vision requests do not use the
  drafter and keep their prefix reuse (see the vision section).
- **`/v1/systemone` and `/v1/decisions`:** identical results with and without the drafter
  (`is_duplicate 0.999493`, `owner billing 0.991042`, `can_merge 0.998771`); both surfaces skip
  the drafter.
- **Test:** `GLIMMER_GGUF=$PWD/models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
  cargo test --release --locked --features vulkan -p model --test glimmer_gpu_dflash -- --ignored --test-threads=1`
  asserts the counting prompt matches plain greedy token-for-token for 32 tokens, seeded
  `T = 0.6` with the drafter is deterministic, and a synthetic image prompt (`EncodedImage` rows
  built from real token embeddings) matches plain greedy for 24 tokens. The synthetic
  `cargo test --release --locked --features vulkan -p model --test glimmer_gpu` covers
  `verify_tree8/16_greedy` + `compact_tree_kv` against sequential decode on these kernels.

## Vulkan `mmproj` vision on Arc B390 (verified 2026-12-29)

`serve` auto-discovers a sibling `mmproj*.gguf` and runs the 50-layer `muse_glimmer_vision` tower
on Intel XMX: `pipe_q4_mm_acc` ViT GEMMs with the **N-tile-major grid** (`SWAP_GRID`, now honoured
by the Xe XMX `qwen4_mm` path too: one weight block stays in L2 across its N tiles;
`LUNATIC_VISION_SWAP=0` opts out), head-major F16 Q/K/V from `vit_rope_wmma.comp`, and
**XMX cooperative-matrix windowed attention** (`COHERE_OP_ENC_ATTN` / `asr_attn_xmx.comp`, d_head
96, per-row `[seg_start, seg_end)` bounds) — no Wave32 WMMA needed. (The old generic
`VIT_OP_ATTN_BIDIR_F16` fallback is still used on devices without cooperative matrices; a
`LUNATIC_PROFILE_VISION=1` run on a 4-layer real-shape bench showed attention at 76–86 % of the
encode — 32.7 ms/layer at 256 tokens, 129 ms at 1200 — now 1.1 ms / 3.9 ms, i.e. 29–33× faster.) Verified with the local
`models/Muse-Glimmer-1.5-30B-GGUF/` pair (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` +
`mmproj-Muse-Glimmer-1.5-30B-INT4.gguf`, `--ctx 8192`, 15.70 GiB trunk + ~1.6 GiB projector):

```bash
./target/release/lunatic-local serve models/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --host 127.0.0.1 --port 18080 --ctx 8192
# then POST /v1/chat/completions (image_url data URL), /v1/decisions (input_image) or
# /v1/systemone with `TypeSafe-Danger-Zone-Images: true` + "images": ["data:image/jpeg;base64,..."]
```

Measured on the 640×488 `llama.cpp/tools/mtmd/test-1.jpeg` (NYT "MEN WALK ON MOON" front page,
300 vision tokens, `temperature: 0`, `reasoning_effort: "none"`, `--no-draft`):

| Check | Result |
|---|---|
| Chat, headline | `The newspaper name is **The New York Times** … **"MEN WALK ON MOON"**` (exact) |
| Chat, date / sub-headline | `NEW YORK, MONDAY, JULY 21, 1969`; `ASTRONAUTS LAND ON PLAIN;\nCOLLECT ROCKS, PLANT FLAG` (exact) |
| Vertically flipped copy | "An upside-down front page of The New York Times newspaper." (image-digest isolation) |
| `/v1/systemone` (`noul`+`choice`+`box`) | `has_text 0.9998`, `nytimes 0.9995`, `box top 0.22 bottom 0.42 left 0.03 right 0.97` |
| `/v1/decisions` (`input_image`) | `is_newspaper 0.9999`, `nytimes 0.9996` |
| Prefix reuse (same image again) | chat `cached_tokens 463/464`, decisions `454/455`; warm image request first token `1.46 s` (was `3.56 s`) |

- Multi-window images: the FP32-oracle parity test also runs a 12-window case (`pos 2×3`, partial
  windows; `cos 0.999968`) and the real 50-layer model answers upscaled copies of the NYT front page
  exactly — `784×560` (4 windows, 561 image tokens) and `1120×840` (6 windows, 1200 image tokens),
  cold first token `8.9` / `17.4 s` incl. the lazy projector load and prefill.
- **ViT embeddings are cached per image in the server** (`VisionEmbCache` in `serve`, keyed by
  `(FNV-1a 64 of the raw image bytes, byte length)`, FIFO, 8 entries / 96 MiB of embeddings, shared
  by chat, `/v1/decisions` and `/v1/systemone`; `encode_ms = 0.0` on a hit). A single encode is
  ~**1.15 s** per 640×488 image on the Arc after the XMX attention + Xe `SWAP_GRID` changes (was
  ~3.5 s; GEMMs now dominate — `up_mm` 19 ms/layer at 1200 tokens); real 50L
  `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` encode, warm medians A–B–A–B, `SWAP_GRID` on vs off:
  224×224 `128` vs `132 ms` (1.04×), 448×448 **`398` vs `451 ms` (1.13×)**, 784×560 **`864` vs
  `987 ms` (1.14×)**, 1120×840 `2,135` vs `2,279 ms` (1.07×); expect ~5.8 s for the first image
  request after
  startup (the projector materialises lazily, ~1.6 GiB Q8_0). Measured (`--ctx 8192 --no-draft`,
  NYT 640×488, chat headline prompt, 444 prompt tokens): first image request 5.1–6.2 s; **repeated
  identical image `first_ms` 358–366 ms**, total `1.32 s` for 6 output tokens, identical answer
  (`MEN WALK ON MOON`); a different image (vertically flipped copy) is a **miss** (`first_ms 3,984 ms`,
  6.40 s, and its own repeat drops back to `358 ms`). `/v1/systemone` (`noul` + `choice`) 4.89 s
  cold → **0.82 s** repeat (same `has_text 0.999958`), `/v1/decisions` (`predicate` + `choice`)
  4.05 s → **0.82 s** repeat (same `0.999837`). Synthetic 4-layer real-shape bench
  (`glimmer_vision_vk_bench_real_dims`): 224×224 `27`, 448×448 `111`, 784×560 `246`, 1120×840
  `503` ms (was `23 / 187 / 512 / 1512`). Warm image request first token was `1.46 s` (was `3.56 s`)
  with `cached_tokens 444/445` before the embedding cache.
- **DFlash-2 on image prompts:** `serve` passes the drafter to `generate_stream_mm` when the
  prompt is fresh (it shares only the ~48-token chat template with history: `mm_cached * 2 <
  prompt tokens`) and skips it when a prefix is reusable, so a repeated image keeps its
  image-digest prefix cache (`cached_tokens` 449/450 on repeat, plain path, ~0.4 s first token).
  On a fresh image prompt (640×488 NYT page, 450 prompt tokens, a 96-token transcription answer,
  `temperature: 0`): decode **7.0 → 19.4 tok/s**, total **18.37 → 9.68 s**, answer byte-identical
  (rounds accept 1–8 tokens, ~4.3/round, propose ~31 ms + verify ~170–190 ms). The image rows
  reach the drafter through the committed target taps; their digest ids are not uploaded to the
  draft shortlist. A follow-up question about the same image (shared prefix 0 with a text-first
  prompt) is also drafted. Ignored parity test:
  `glimmer_vk_dflash2_matches_plain_greedy_on_image_prompt`.
- **Prefill grid swap (token-tile-major):** every Glimmer prefill GEMM (`gemm_kq_xmx` and the
  dp4a `gemm_kq` fallback) now dispatches with token tiles fastest (`PcGemm.pad = 1`, grid
  `(token tiles, row tiles)`), so the up-to-4 token tiles of one 64-row weight tile run
  consecutively and reuse it from L2 instead of streaming every weight row once per tile
  (`LUNATIC_GLIMMER_PF_SWAP=0` opts out). Kernel A/B (`gemm_kq_xmx_q4k_swap_bench`, bit-identical
  outputs): `4096×6656×256` 2.44 → 1.81 ms (**1.34×**), `19968×6656×256` 5.05 → 4.34 ms (1.16×),
  `6656×19968×256` 5.36 → 4.54 ms (1.18×), `19968×6656×512` 9.35 → 8.98 ms (1.04×). End to end
  (fresh 801-token prompt, A–B–A–B): **4.29–4.68 s (171–187 tok/s)** vs 5.82–7.52 s row-major
  (**1.35–1.5×**), greedy output byte-identical.
- **128-token XMX tile:** above 64 tokens the prefill GEMMs use a second compile of
  `gemm_kq_xmx.comp` (`-DXMX_T128=1`, WG 256 = 4×4 SIMD16 subgroups, 64 rows × 128 tokens, 17 KiB
  shared; `pipe_gemm_kq_xmx_t128`, `LUNATIC_GLIMMER_PF_T128=0` opts out) so one weight tile serves
  128 tokens (half the weight/param global loads per output). Kernel A/B (`gemm_kq_xmx_q4k_t128_bench`,
  bit-identical): `19968×6656×256` 5.19 → 3.84 ms (1.35×), `19968×6656×1024` 20.75 → 16.15 ms
  (1.29×), `6656×19968×256` 1.05×, `4096×6656×96` 0.96×. End to end on a 651-token fresh prompt
  (A–B–A–B): **2,636–2,789 ms vs 3,608–3,881 ms (1.36–1.39×)**, greedy output identical. A
  256-token tile (WG 512) was benched and rejected: within noise of t128 on the wide shapes and
  slower at small chunks (`4096×6656×96` 0.72×; see the DFlash-2 spec).
  Caveat: this laptop's `xe` `power_profile` is
  `power_saving`, so the iGPU boosts to 2500 MHz for only ~5 s before settling at 900 MHz; absolute
  timings swing ~3× between runs (fresh 815-token prompt ranged 4.95–26.9 s) — compare paired or
  alternating runs, not single numbers.
- Text on the same server: prefill **~170–190 tok/s** on a fresh 800-token prompt with the swap
  grid, **~245 tok/s** with the 128-token XMX tile (was ~90–140 before either), decode ~155 ms/tok ≈ 6.4 tok/s plain, or **13–39 tok/s with the default
  DFlash-2 drafter** (see the next section). Repeated *text*
  prompts still re-prefill when the drafter is attached (`anchor-gap`) unless the request is the
  exact continuation of the cached conversation turn.
- Trunk quants on Intel Arc: `Q8_0`, `IQ4_XS`, **`Q4_K` and `Q5_K`** prefill via the XMX int8
  coopmat GEMM (`gemm_kq_xmx.comp`, `8×16×32 S8×S8→S32`; kernel parity vs the quantized CPU
  reference: `max_rel` `7e-6` Q8_0, `1.3e-3` IQ4_XS, and `inkling_ops` `gemm_kq` Q2_K..Q6_K vs
  `quant::gemv_ref` < `1e-4`); the per-16-block-scale K-quants (`Q2_K`, `Q3_K`, `Q6_K`) stay on the
  dp4a `gemm_kq.comp`. Q4_K/Q5_K carry the affine per-32-block min term, which the kernel folds in
  with the per-block sum of the int8 activations (`sh_asum2`), like `gemm_kq.comp`.
  Kernel A/B (`gemm_kq_xmx_q4k_vs_dp4a_bench`, same process, 20 iters/shape, arc B390):

| rows × K × tokens | XMX Q4_K | dp4a Q4_K | ratio |
|---|---:|---:|---:|
| 6144 × 1536 × 512 | 6.15 ms (1.57 TFLOP/s) | 6.07 ms (1.59) | 0.99× |
| 6144 × 1536 × 2048 | 16.87 ms (2.29) | 20.26 ms (1.91) | **1.20×** |
| 1536 × 6144 × 512 | 1.75 ms (5.52) | 3.46 ms (2.79) | **1.98×** |
| 8960 × 1536 × 512 | 6.73 ms (2.09) | 7.68 ms (1.84) | **1.14×** |

  End to end on `serve` (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, `--ctx 4096 --no-draft`, cold
  624-token prompt, fresh server per run, measured before the grid swap below): XMX Q4_K prefill
  `first_ms` 5880 / 4614 / 5556 / 4401 ms (median ~5.1 s ≈ **123 tok/s**) vs the dp4a dispatch
  (`pipe_gemm_kq` without Q4_K/Q5_K) 7588 / 6232 ms (median 6.9 s ≈ 90 tok/s) — **~1.36×**; decode
  unchanged (`~6.5 tok/s`), answer identical ("The animal mentioned in the text is the fox.").
  Double-buffered staging (`gemm_kq_xmx.comp` ping-pongs its shared weight/activation buffers so the
  next 32-block's global loads overlap the cooperative-matrix multiply; one barrier per 32-block):
  5-run medians, old → new — Q8_0 `8960×1536×512` `5.71 → 4.31 ms` (**1.32×**), `1536×6144×512`
  `1.52 → 1.35 ms` (1.13×), `6144×1536×512` `4.06 → 3.99 ms` (1.02×), `6144×1536×2048`
  `16.26 → 16.39 ms` (0.99×); Q4_K `1.00–1.04×` on all four shapes (its staging is
  instruction-bound, not load-latency-bound). Parity unchanged (`inkling_ops` `gemm_kq` Q2_K..Q6_K
  < `1e-4`, `gemm_kq_q8` 2/2).
  Verified end to end with `AtomicChat/Muse-Glimmer-1.5-30B-GGUF:Muse-Glimmer-1.5-30B-IQ4_XS.gguf`
  (`14.17 GiB` weights, `--ctx 4096`, `--no-draft`): loads and answers coherently ("the fox", "Paris
  … Rome"), 624-token prefill **`98 tok/s`** (`first_ms 6.39 s`) and `6.6 tok/s` decode. Caveats:
  `unsloth`'s **`UD-IQ4_XS` is refused** (its dynamic mix has `IQ3_S` tensors; `GlimmerGpu` takes
  `Q2_K..Q6_K`, `Q8_0` or `IQ4_XS` only), and `Q8_0` (`27.6 GiB` weights) does not fit this
  laptop's `23.16 GiB` heap.
- XMX int8 `gemm_kq_xmx` (Q8_0) vs the F16 XMX `qwen4_mm` GEMM at Glimmer / ViT shapes
  (`cargo test -p kernels --test gemm_kq_q8 gemm_kq_xmx_q8_vs_f16_bench -- --ignored --nocapture`,
  20 iterations/shape, Arc B390, 3 runs — iGPU noise is ±15 %):

| rows × K × tokens | Q8_0 int8 XMX | F16 XMX | ratio (3 runs) |
|---|---:|---:|---:|
| 6144 × 1536 × 512 | 4.9 ms (1.9 TFLOP/s) | 5.4 ms (1.8) | 1.03–1.15× |
| 6144 × 1536 × 2048 | 16.2 ms (2.4) | 18.8 ms (2.0) | **1.13–1.16×** |
| 1536 × 6144 × 512 | 1.5–1.7 ms (~5.9) | 1.5–1.8 ms (~5.3) | 0.90–1.29× (noise) |
| 8960 × 1536 × 512 | 6.0 ms (2.3) | 5.5–7.1 ms (~2.5) | 0.92–1.20× (noise) |

  So the int8 kernel is **parity to ~1.16× over F16**, shape-dependent and noisy — it is not a
  uniform win; the reliable edge is at the larger token count (2048). Re-checked after the
  double-buffered staging: real `mmproj` (`LUNATIC_PROFILE_VISION=1` `gpu=`) renders `1120×840`
  in `2.74–2.80 s` with W8A8 on XMX vs `2.41–2.45 s` with W8A16 (slower: the 64×64 XMX tile
  reloads weights twice as often as `qwen4_mm`'s 128×128/256 tiles), while `784×560` is faster
  (`1.25 s` vs `1.54 s`); one transient `device lost` was seen on the very first W8A8-on-XMX run
  and did not reproduce. So W8A8 stays RDNA-only.
- ViT W8A8 (`LUNATIC_VISION_Q8=8`, int8 activations) stays **RDNA-only**: on Intel XMX it is
  slower at the largest images (real mmproj `1120×840` warm encode `2.74–2.80 s` vs `2.41–2.45 s`
  W8A16) and only wins at mid sizes (`784×560` `1.25 s` vs `1.54 s`), so Intel keeps W8A16.
