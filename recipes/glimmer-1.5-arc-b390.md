# Muse Glimmer 1.5 30B INT4 — Linux Intel Arc B390

`perf_glimmer` runs single-user greedy text completions on Vulkan with Intel Xe SIMD32 and SIMD16 XMX. It is a source benchmark, not a chat server. No projector, tool parsing, sampling or automatic draft discovery. Use [Meta's official GGUF export](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), not Q4_K_M or NVFP4.

```bash
cargo build --release --locked --bin perf_glimmer
dir="$PWD/models/Muse-Glimmer-1.5-30B-GGUF"
export GLIMMER="$dir/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
export GLIMMER_DRAFT="$dir/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
b=target/release/perf_glimmer
p='Write Python code for a stable merge sort and include examples and unit tests.'
"$b" --model "$GLIMMER" --prompt "$p" --ctx 8192 --gen 64 --repeat 3
"$b" --model "$GLIMMER" --prompt "$p" --ctx 8192 --gen 64 --repeat 3 --dflash "$GLIMMER_DRAFT"
```

`--prompt` prepends BOS. For a tokenizer-independent comparison use `--ids '[200000,954,7963,323,11698,373]'` instead. The first prediction should be `13796` (` Paris`). Compare `tokens`, not the displayed text alone. `--repeat` reprocesses the prompt on each run; the drafter's dynamic vocabulary can warm up. The first run builds sibling `.qsc` caches; keep them. Allow about 18 GiB of additional disk for both caches. The benchmark checks the GPU heap and available RAM including reclaimable GPU pages plus 2 GiB headroom before loading. The checkpoint's advertised context limit is not a promise of fit.

- Default: Q4_K weights, Q8 activations and FP16 KV. Only the local layers rotate Q/K. Local KV holds the 2,048-token window plus up to 255 rows for safe chunk writes. Global layers store all positions.
- `--xmx`: FP16 matrix inputs with FP32 accumulation for prefill only. Faster on long prompts, but can change near-tied decisions. Compare against the same prompt path when checking speculative parity.
- `--dflash FILE`: the official 16-token DFlash-2 drafter, not MTP. Verify up to four or eight inputs with the target's Q8 arithmetic. Start wide for prompts of at least 2,048 tokens; otherwise widen after a full four-token run. At long contexts stay wide unless the first proposal is rejected. Only consumed inputs advance draft state. Target and draft transformer projections run on GPU; the shared DFlash-2 selector reranks shortlisted candidates on the host.
- Each JSON line includes prompt IDs, generated IDs, text, time to first token, prefill rate and decode rate. Decode counts tokens after the first and includes proposal, verification and state commits. It excludes model loading, tokenization and printing.

## B390 measurements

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
cargo test --release --locked -p model --lib glimmer -- --include-ignored --test-threads=1
cargo test --release --locked -p kernels --test qwen4_ops -- --test-threads=1
cargo test --release --locked -p lunatic-local --test glimmer -- --include-ignored --test-threads=1
```

For a reference use llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841` with `-dev Vulkan0 -ngl all -fa on -c 8192 -np 1 --no-mmproj --fit off`. For speculative runs add `--spec-type draft-dflash2 -md "$GLIMMER_DRAFT" -ngld all`. Submit verbatim token arrays to `/completion` with `temperature: 0`, `cache_prompt: false`, `return_tokens: true`, `n_predict: 64`. Compare against both plain and default speculative settings. [Muse Inference](https://dev.meta.ai/docs/muse-glimmer/muse-inference) does not list an Intel GPU backend; this is not a performance comparison with that engine.
