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
- `--dflash FILE`: the official 16-token DFlash-2 drafter, not MTP. Verify up to four inputs at a time with the target's Q8 arithmetic. Only consumed inputs advance draft state. Target and draft transformer projections run on GPU; the shared DFlash-2 selector reranks shortlisted candidates on the host.
- Each JSON line includes prompt IDs, generated IDs, text, time to first token, prefill rate and decode rate. Decode counts tokens after the first and includes proposal, verification and state commits. It excludes model loading, tokenization and printing.

## B390 measurements

Median generated tokens/s from three sequential runs per cell, 8K context, 64 greedy outputs per run. These are engine decode rates, not end-to-end HTTP latency. Rates vary with shared-memory traffic and power state. The short inputs use Q8 prefill; the 512-token input uses `--xmx` for `perf_glimmer`.

| Raw prompt | llama.cpp plain | Native | llama.cpp DFlash-2 default | Native + DFlash-2 |
|---|---:|---:|---:|---:|
| Merge sort, 16 tokens | 6.37 | 6.70 | 13.11 | 12.35 |
| Tides, 19 tokens | 6.49 | 6.68 | 9.65 | 10.87 |
| README, 512 tokens | 5.77 | 6.21 | 13.64 | 12.56 |

For the second input use `Write a detailed 300 word explanation of tides and the lunar cycle for a science class.` For the third, prepend `Summarize the following documentation in six bullet points for an engineer.` and a newline to README.md at `0239635`, tokenize with BOS and keep the first 512 IDs. All 18 native outputs matched the corresponding plain llama.cpp token sequence. The llama.cpp speculative runs did not always produce the same tokens. The 512-token prompt processed at 263 vs 311 tokens/s plain and 157 vs 336 with drafting (native vs llama.cpp). No overall speculative or prefill win.

## Recheck

```bash
cargo test --release --locked -p model --lib glimmer -- --include-ignored --test-threads=1
cargo test --release --locked -p kernels --test qwen4_ops -- --test-threads=1
cargo test --release --locked -p lunatic-local --test glimmer -- --include-ignored --test-threads=1
```

For a reference use llama.cpp `e922afc6eaafefa3aafe1ef5a806643171b46841` with `-dev Vulkan0 -ngl all -fa on -c 8192 -np 1 --no-mmproj --fit off`. For speculative runs add `--spec-type draft-dflash2 -md "$GLIMMER_DRAFT" -ngld all`. Submit verbatim token arrays to `/completion` with `temperature: 0`, `cache_prompt: false`, `return_tokens: true`, `n_predict: 64`. Compare against both plain and default speculative settings. [Muse Inference](https://dev.meta.ai/docs/muse-glimmer/muse-inference) does not list an Intel GPU backend; this is not a performance comparison with that engine.
