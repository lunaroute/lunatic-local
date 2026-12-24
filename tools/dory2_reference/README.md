# Dory 2.0 4B reference fixtures

`record.py` runs NVIDIA's llama.cpp build of Dory 2.0 4B and records what it
does, so the Rust engine, tokenizer and chat-template renderer can be checked
against it. Nothing here is committed except the script, the corpus and the
three fixtures it writes. Weights and the reference build stay out of the repo.

## Build the reference

Pinned commit `c7a2009584dce855eb7dece379010e89f1ceb521` of NVIDIA's llama.cpp
fork with Dory 2.0 support:

    cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON \
      -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF
    cmake --build build --target llama-server -j

The binary is `build/bin/llama-server`. The model is the BF16 GGUF
`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`.

## Run the recorder

Python 3 standard library only. Stop any other `llama-server` first; the
recorder uses 127.0.0.1:18099 and starts one server per loop count (1 to 4),
stopping each with SIGTERM.

    python3 -I tools/dory2_reference/record.py \
      --server <path>/llama-server --model <path>/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
      --out-dir .

The output is deterministic: two runs produce byte-identical files.

## Fixtures

- `crates/model/tests/fixtures/dory2_llama_parity.json`: 12 cases (3 prompts x
  loop counts 1-4; `per_loop` cache mode). Each has the prompt token ids, up to
  48 greedy tokens (ending in stop id 11 if the model stopped), the chosen
  token's logprob and the top 5 candidates per step. `batch_boundaries` are the
  token offsets where the reference started each prompt batch (read from the
  stream's `prompt_progress`); the long prompt (900 tokens) gives `[0, 512]`.
  Replay the same split, because batch size changes logprobs slightly.
- `crates/tokenizer/tests/fixtures/dory2_tokenizer_parity.json`: every line of
  `corpus.jsonl` tokenised with `parse_special` true (`special`) and false
  (`plain`). The corpus has no decimal digits added in Unicode 16 or later,
  because the reference's character tables predate them.
- `crates/serve/tests/fixtures/dory2_chat_template.json`: OpenAI-style request
  bodies with the prompt string `/apply-template` renders and its tokens.
  Every tool has a `description` and no extra keys, because the server rewrites
  requests without them before rendering.

## Server flags

`-ngl 999 --ctx-size 4096 --parallel 1 -b 512 -ub 512 --ctx-checkpoints 0
--no-context-shift --jinja --no-reasoning-preserve`, plus
`--override-kv dory2.num_loops=int:K,dory2.recurrent_kv_cache_mode=str:per_loop`.

- `--ctx-checkpoints 0` makes the prompt split into fixed 512-token batches
  (otherwise the server adds checkpoint-driven splits at other offsets), so the
  boundaries are reproducible.
- `--no-reasoning-preserve` matches the model's own chat template. This build
  defaults to keeping earlier assistant reasoning in the rendered history,
  which the template does not do.

## Speed benchmark

`bench.py` measures prefill and decode speed of `lunatic-local` and the llama.cpp reference for one loop count (`--k`), alternating engines run by run with a fresh server per run; it appends one JSON line per run to `/tmp/dory-bench/runs.jsonl`. The results are in `recipes/dory2-4b/dory2-4b-apple-silicon.md`, section "Measured speed".
