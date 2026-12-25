# Recipe: NVIDIA Nemotron-Labs Dory 2.0 4B on Apple Silicon

Dory 2.0 4B is NVIDIA's looped language model. A set of recurrent layers runs several times over the same hidden state, so one set of weights gives you a choice between cost and accuracy. `lunatic-local` runs it natively on Apple Silicon Metal. It was tested on an Apple M4 Max with macOS 26.

## 1. Build

```bash
cargo build --release --locked --features metal -p lunatic-local --bin lunatic-local
```

## 2. Download

The only published GGUF is the BF16 file (8.2 GB) in the Hugging Face repository `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`:

```bash
mkdir -p ~/Models/gguf/dory2
curl -L -o ~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
  https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
```

The model is released under the OpenMDW-1.1 licence: <https://openmdw.ai/license/1-1/>.

## 3. Check memory, then serve

```bash
./target/release/lunatic-local info ~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --ctx 8192
./target/release/lunatic-local serve ~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --port 8080 --ctx 8192
```

The first start builds a `.qsc` sidecar beside the file. `serve` takes `--ctx` from the command line and defaults to 2048 for a GGUF; the model's context limit is 262,144 tokens, and a larger `--ctx` fails at load.

`info` prints the loop settings the server would use, the model's context limit and a memory estimate covering the weights, the KV cache for the maximum loop count, the DeltaProduct states, the prefix anchors and the scratch buffers. On this file, with the default maximum of 4 loops, `info` estimates:

| `--ctx` | `info` memory estimate |
| ---: | ---: |
| 2048 | 8.20 GiB |
| 8192 | 8.55 GiB |
| 131072 | 15.58 GiB |
| 262144 | 23.08 GiB |

With `LUNATIC_DORY_MAX_LOOPS=2`, `info` estimates 12.40 GiB at `--ctx 131072`.

## 4. Loops

Dory runs 1 to 4 loops per request. The model card recommends 2 as the default, 1 to minimise compute, and 4 when accuracy matters most.

| Setting | Effect |
| :--- | :--- |
| `LUNATIC_DORY_LOOPS` | Server default loop count. Default 2. |
| `LUNATIC_DORY_MAX_LOOPS` | Highest loop count the server accepts, and the size of the state it reserves. Default 4. Lowering it reduces memory. |
| `LUNATIC_DORY_KV_MODE` | Only `per_loop` is accepted. `last_loop` fails at load. |
| `num_loops` in a request | Loop count for that request: an integer from 1 to `LUNATIC_DORY_MAX_LOOPS`. Accepted on `/v1/completions`, `/v1/chat/completions`, `/v1/responses` and `/v1/messages`. `vllm_xargs.num_loops` is accepted as an alias. |

A request without `num_loops` runs at the server default. A value outside the range, or one that is not an integer, gets HTTP 400. Changing the loop count between requests discards the cached prompt state, so the next request reprocesses its whole prompt. `/v1/decisions` and `/v1/systemone` always run at the server default. The engine has one KV lane, so a request that does not extend the cached conversation — a decision, or a chat at a different `num_loops` — drops the cached prompt state; the next chat turn reprocesses its whole prompt. A harness that interleaves decisions between turns therefore gets no prefix reuse on this model.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "num_loops": 4, "temperature": 1.0, "top_p": 0.95, "max_tokens": 512
}'
```

## 5. Thinking, tools and sampling

- Thinking is on by default and comes back as `reasoning_content`. `"enable_thinking": false` or `"reasoning_effort": "none"` turns it off. `"reasoning_effort": "low"` or `"medium"` asks the model for efficient reasoning.
- Tool calling uses the model's own format. A tool-call block that does not parse is dropped.
- The model card recommends temperature 1.0 and top_p 0.95. A request that omits `temperature` samples at the server's default of 1.0 (start the server with `--default-temperature <T>` to change it; `0` makes such requests greedy). `top_p` defaults to 1.0 and `top_k` to 40 for every request and has no server-wide setting, so send `"top_p": 0.95` in the request, as in the example above.

## 6. Limits

- Apple Silicon Metal only.
- One slot.
- Context at most 262,144 tokens (the model's trained length).
- `per_loop` cache mode only.
- Images are not supported: the server loads no vision encoder for Dory, so a request with an image gets HTTP 422.

## 7. Measured speed

Prefill and decode speed of `lunatic-local` and NVIDIA's llama.cpp build on the same prompt, by loop count. Each cell is the median of three runs, with the minimum to maximum in brackets. Both engines generated 128 tokens in every run.

| Loops | Engine | Prefill (tokens/s) | Decode (tokens/s) | Tokens generated |
| ---: | :--- | :--- | :--- | ---: |
| 1 | lunatic-local | 671 (670-674) | 48.2 (47.6-48.8) | 128 (128-128) |
| 1 | llama.cpp | 1314 (1248-1326) | 53.8 (53.0-53.9) | 128 (128-128) |
| 2 | lunatic-local | 455 (444-457) | 30.6 (27.5-33.8) | 128 (128-128) |
| 2 | llama.cpp | 746 (718-860) | 30.3 (27.7-30.6) | 128 (128-128) |
| 3 | lunatic-local | 345 (345-346) | 25.4 (18.9-26.1) | 128 (128-128) |
| 3 | llama.cpp | 503 (475-589) | 21.4 (21.0-25.2) | 128 (128-128) |
| 4 | lunatic-local | 279 (278-279) | 21.3 (21.0-21.4) | 128 (128-128) |
| 4 | llama.cpp | 542 (484-558) | 23.4 (19.9-23.8) | 128 (128-128) |

These are measured figures, not estimates.

- Machine: Apple M4 Max, 64 GB, macOS 26.7, measured on 2026-12-25.
- `lunatic-local` 0.7.0 at commit 350ac58, release build with `--features metal`, started with `serve --ctx 4096` and `LUNATIC_DORY_LOOPS=K`.
- llama.cpp: NVIDIA's fork at commit c7a2009, started with the settings in `tools/dory2_reference/README.md` plus `--cache-type-k f16 --cache-type-v f16 --flash-attn on`, `--ctx-size 4096`, `-b 512 -ub 512`, `--override-kv` for the loop count and `per_loop` cache mode, and `"cache_prompt": false` in each request.
- Prompt: the 900 token ids of the `chat_long_loops1` case in `crates/model/tests/fixtures/dory2_llama_parity.json`, sent as a token-id array to `/v1/completions` on both engines. Generation: up to 128 new tokens, temperature 0, streamed.
- Runs: for each loop count the engines alternated run by run (lunatic-local, llama.cpp, three times), with one server process alive at a time and a fresh process for every run. Each process received one 4-token warm-up request with a different prompt before the measured request, so the measured prompt started with no cached prefix.
- Prefill tokens/s is 900 divided by the time from sending the request to the first streamed token. That time includes request handling and the first decode step. Decode tokens/s is the generated tokens minus one, divided by the time from the first to the last streamed token. Both are measured by the client the same way for both engines.
- llama.cpp's own reported prompt and generation speeds agree with the client-side figures to within 1.2% for prefill and 0.02% for decode.
- Load averages (1 minute) read immediately before each run: 3.5 to 5.9. Other work on the machine was not controlled beyond that, and the spread within some cells (for example decode at 2 and 3 loops) reflects it.
- Reproduce with `tools/dory2_reference/bench.py`.

**Apple M4, 16 GB, macOS 26.6** (same prompt, method and `bench.py` settings, `lunatic-local` only, three runs each; spread under 1% in every cell; measured after the fused MPP prefill, register-resident DeltaProduct recurrence and recorded decode graph):

| Loops | Prefill (tokens/s) | Decode (tokens/s) | Time to first token |
| ---: | ---: | ---: | ---: |
| 1 | 491 (487-491) | 13.6 (13.6-13.7) | 1.83 s |
| 2 | 336 (336-336) | 9.7 (9.7-9.7) | 2.68 s |
| 3 | 256 (255-256) | 7.5 (7.5-7.5) | 3.52 s |
| 4 | 206 (206-206) | 6.1 (6.1-6.1) | 4.36 s |

`info` estimates 8.31 GiB at `--ctx 4096`, so the model fits on a 16 GB Mac (the M4 Max table above was measured at commit `350ac58` before those kernel changes). Prefill reaches ~92% of the base M4's 10-core matrix FLOP peak (`3.48 TFLOP/s`), and decode reaches ~100 GB/s effective weight bandwidth against the 120 GB/s LPDDR5X ceiling (reading `7.25–16.25 GB` of BF16 weights per token across 1–4 loops).
