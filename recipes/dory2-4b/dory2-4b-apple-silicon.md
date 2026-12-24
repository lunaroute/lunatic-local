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

The first start builds a `.qsc` sidecar beside the file. The weights take about 7.7 GiB of GPU memory. `info` prints the loop settings the server would use and its memory estimate, which includes the weights, the KV cache for the maximum loop count, the DeltaProduct states, the prefix anchors and the scratch buffers. For this file `info` estimates 8.55 GiB at `--ctx 8192` and 15.58 GiB at `--ctx 131072` (4 loops maximum, the default).

## 4. Loops

Dory runs 1 to 4 loops per request. The model card recommends 2 as the default, 1 to minimise compute, and 4 when accuracy matters most.

| Setting | Effect |
| :--- | :--- |
| `LUNATIC_DORY_LOOPS` | Server default loop count. Default 2. |
| `LUNATIC_DORY_MAX_LOOPS` | Highest loop count the server accepts, and the size of the state it reserves. Default 4. Lowering it reduces memory. |
| `LUNATIC_DORY_KV_MODE` | Only `per_loop` is accepted. `last_loop` fails at load. |
| `num_loops` in a request | Loop count for that request: an integer from 1 to `LUNATIC_DORY_MAX_LOOPS`. Accepted on `/v1/chat/completions`, `/v1/responses` and `/v1/messages`. `vllm_xargs.num_loops` is accepted as an alias. |

A request without `num_loops` runs at the server default. A value outside the range, or one that is not an integer, gets HTTP 400. Changing the loop count between requests discards the cached prompt state, so the next request reprocesses its whole prompt. `/v1/decisions` and `/v1/systemone` always run at the server default.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "num_loops": 4, "temperature": 1.0, "top_p": 0.95, "max_tokens": 512
}'
```

## 5. Thinking, tools and sampling

- Thinking is on by default and comes back as `reasoning_content`. `"enable_thinking": false` or `"reasoning_effort": "none"` turns it off. `"reasoning_effort": "low"` or `"medium"` asks the model for efficient reasoning.
- Tool calling uses the model's own format. A tool-call block that does not parse is dropped.
- The model card recommends temperature 1.0 and top_p 0.95. The server applies no model-specific default, so pass them in the request.

## 6. Limits

- Apple Silicon Metal only.
- One slot.
- `per_loop` cache mode only.
- Images are not supported (HTTP 400).
