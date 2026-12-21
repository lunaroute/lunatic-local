# Flint v1.1 on a 16 GB M4

This experimental Metal configuration uses routed experts, routers and norms from
[mradermacher's i1-IQ2_XXS](https://huggingface.co/mradermacher/flint-v1.1-i1-GGUF)
with the attention matrices, dense FFNs, shared experts, embeddings and output
head from [Unsloth UD-IQ2_XXS](https://huggingface.co/unsloth/flint-v1.1-GGUF).
It is **not** the full Unsloth quant. Only mix quantizations of the same source
checkpoint; matching tensor shapes and vocabulary alone cannot guarantee that.

From the repository root, with the base GGUF in `models/flint/`:

```sh
cargo build --release --bin lunatic-local --bin perf_flint
# Once, if the dense overlay is not already present. Requires Python 3 and curl.
python3 scripts/flint_dense_overlay.py
```

The script downloads selected byte ranges of a pinned revision and verifies the
result by SHA-256. The partial GGUF cannot run standalone. Allow ~2.5 GB extra
disk space including its sidecar, in addition to ~21.1 GB for the base pair.
Keep both `.qsc` caches between runs.

```sh
base=models/flint/flint-v1.1.i1-IQ2_XXS.gguf
export FLINT_DENSE_OVERRIDE=models/flint/dense/flint-v1.1-UD-dense.gguf
unset LUNATIC_GPU_WS_MB
export LUNATIC_SUFFIX=0  # measure single-token decode without speculative bursts

target/release/lunatic-local info "$base" --ctx 4096 --slots 1
target/release/perf_flint --model "$base" --ctx 512 --prompt-len 128 --iters 64
target/release/lunatic-local serve "$base" --ctx 4096 --host 127.0.0.1 --port 8080
```

`info` estimates the **base model only**. The Metal runtime checks import residency
on startup. `perf_flint --dense-override PATH` takes precedence over the environment
variable; omit both to run the original model. `--profile-decode` reports isolated
GPU dispatch timings rather than application throughput.

On the test M4, pp128/tg64 reached 50.2 tok/s decode with the overlay, versus
53.7 tok/s without. At pp1792/tg64 (`--ctx 2048`), the mixed model reached
412 tok/s prefill and 46.1 tok/s decode. The base alone generated repetitive
text. On the first 128 tokens of the repository README the mixed model scored
53 perplexity vs ~2e10 for the base; this is a smoke test, not a quality benchmark.
`--prefill-parity --prompt-len 64` matched 12/16 greedy tokens with the overlay.
For step-only comparisons use `FLINT_NO_PREFILL=1` with normal generation.

## Experimental ~60 tok/s profile (Metal 4, short contexts)

This is **not** a lossless speedup of the preceding configuration. It keeps the
routed experts but requantizes the dense overlay to Q4_K. Keep the original
Q5_K/Q6_K overlay for comparisons. To reproduce, use `llama-quantize` from
llama.cpp once, allowing another ~2.2 GB on disk for this GGUF and its cache:

```sh
dense=models/flint/dense/flint-v1.1-UD-dense
llama-quantize --allow-requantize --pure --leave-output-tensor \
  --token-embedding-type q4_k "$dense.gguf" "$dense-Q4_K.gguf" Q4_K 6
```

For a new shell in the repository root:

```sh
base=models/flint/flint-v1.1.i1-IQ2_XXS.gguf
export FLINT_DENSE_OVERRIDE=models/flint/dense/flint-v1.1-UD-dense-Q4_K.gguf
export FLINT_KV_Q8=0 FLINT_SK=6 LUNATIC_SUFFIX=0
export LUNATIC_ICB=1 LUNATIC_MTL_DIRECT_WAIT=1
unset LUNATIC_GPU_WS_MB
target/release/perf_flint --model "$base" --ctx 512 --prompt-len 128 --iters 64
target/release/perf_flint --model "$base" --ctx 512 --iters 128 \
  --prompt '<|user|>Write a Python function to calculate the sum of squares of a list of integers.<|assistant|>'
```

The profile uses F16 KV (more memory than Q8), six attention splits, indirect
command buffers and a synchronous Metal event wait. Speculation is off. The
`wall` measurement times the interval between first and last token callbacks;
`tg` uses backend submission timings. Neither includes prefill.

| Test on 16 GiB M4 | Decode, backend tok/s | Decode, wall tok/s |
|---|---:|---:|
| pp128 / tg64, median of five | 60.00 | 59.92 (59.90–60.07) |
| Python prompt above, pp18 / tg128 | 60.25 | 60.18 |
| pp1792 / tg64, `--ctx 2048` | 55.17 | 55.11 |

The Q4_K profile scored 31.24 perplexity over 512 README tokens (`--ctx 1024
--ppl README.md --max-tokens 512`). Its pp64 prefill-vs-step test matched only
**2/16** greedy tokens, also 2/16 on the earlier binary with the same Q4_K
weights and KV settings. The original overlay still matched 12/16. These are
separate greedy continuations, so one differing token can change the rest.
Use the original profile if prefill consistency is important.

## Wide speculative decoding for code edits

Start with the **Q4_K profile above**, including its environment variables, then
set `LUNATIC_SUFFIX=1` and `FLINT_SPEC_WINDOW=256` **before loading**. The
window defaults to 32 and is capped at 256 or the prefill capacity, whichever
is smaller. The wide path uses CPU token matching and a single causal GPU
verification pass per burst. No second model is needed. It is greedy-only:
use `temperature: 0` for HTTP requests. Supply the original file as OpenAI
`"prediction": {"type":"content", "content":"..."}` for edits, or rely on
matching against the prompt and recent output.

The verifier reuses FFN scratch. A 256-token window needs about 147 MiB of
logits space in total for this vocabulary, versus 18 MiB at 32 tokens. Wider
bursts can add noticeable pauses to streaming. Matches that fail early cause
a cooldown and a smaller retry. Novel text generally stays near plain decode
speed; incorrect drafts can still be slower. Batched and scalar arithmetic can
differ: verify parity on your workload rather than assuming identical output.

Reproduce the single-function rename benchmark from the repository root:

```sh
export LUNATIC_SUFFIX=1 FLINT_SPEC_WINDOW=256
work=$(mktemp -d)
python3 - "$work" <<'PY'
import sys
from pathlib import Path
work = Path(sys.argv[1])
script = Path('scripts/flint_dense_overlay.py').read_text()
src = script[script.index('def plan(header):'):script.index('def load_group')]
(work / 'original.py').write_text(src)
(work / 'prompt').write_text(
    '<|user|>Return the following Python code verbatim except rename the function '
    'plan to build_plan. Output only the complete updated code.\n```python\n'
    + src + '```<|assistant|><think></think>\n```python\n')
PY
target/release/perf_flint --model "$base" --ctx 2048 --iters 384 \
  --prompt "$(cat "$work/prompt")" --prediction-file "$work/original.py" --spec-check
```

`--spec-check` compares token IDs against scalar decode with the same prefill,
then checks prefix restoration after stopping the output sink early. Use
`--spec-stats` instead for timing without the reference runs. Omit
`--prediction-file` to measure prompt lookup alone. Set `LUNATIC_SUFFIX=0`
for the scalar baseline. The harness uses a fixed output count, not chat stops.

| 412-token prompt, 384 output tokens | Wall decode tok/s | Accepted / drafted |
|---|---:|---:|
| Scalar, no speculation | 57.05 | — |
| Previous 32-token prompt lookup | 111.70 | — |
| Adaptive, prompt only | 202.99 | 358 / 361 |
| Adaptive, original file as prediction | 241.59 | 367 / 368 |

Both adaptive runs matched all 384 scalar token IDs and restored the expected
451-token prefix after stopping at output token 40. Timings exclude prompt
prefill (~1.53 s). This is a high-reuse edit, not a general chat benchmark.
A deliberately incorrect prediction (`tensors = [999, 555, 888, 42]` and
`pos += 33` instead of `tensors = []` and `pos += 12`) yielded 147.15 tok/s,
accepted 345/573 proposals and also matched the scalar output. The fresh
sum-of-squares prompt above had no verified bursts and ran at 60.15 tok/s.

The HTTP chat template differs from the benchmark's forced assistant prefix.
Using the same user message and original file with `temperature: 0` and
`max_tokens: 1536`, the server returned the renamed code in 17.34 s (1,358
completion tokens including thinking, 78.3 tok/s including prefill). Allow
room for reasoning even when requesting a code-only reply.

## Packed-sign decode microbenchmark

The Metal single-token `gemv_id_misc` kernel applies signs to four packed bytes
before converting to floats. The following warm-cache timings use synthetic
weights and six selected experts, not full checkpoints. Each entry is the median
of six alternating before/after runs, in microseconds per dispatch (lower is
better). IQ2_XXS already used packed signs and serves as a control.

| Format | Gate/up (512 rows, K=2048) | Down (2048 rows, K=512) |
|---|---:|---:|
| IQ2_XS | 50.77 → 41.31 | 57.25 → 50.50 |
| IQ2_S | 54.53 → 44.78 | 57.05 → 49.63 |
| IQ3_XXS | 51.05 → 41.23 | 56.98 → 50.33 |
| IQ2_XXS | 42.27 → 42.20 | 50.80 → 50.77 |

```sh
cargo test --release -p kernels --test gemv_id_misc_all_formats \
  bench_flint_iq_decode -- --ignored --nocapture
```
