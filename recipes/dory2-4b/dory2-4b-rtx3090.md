# Recipe: NVIDIA Nemotron-Labs Dory 2.0 4B on RTX 3090 (`sm_86`)

Dory 2.0 4B is NVIDIA's looped language model: a set of recurrent layers runs 1 to 4 times over the same hidden state, so one set of weights gives a choice between cost and accuracy. On an RTX 3090 it runs through the same native zero-`cuBLAS` CUDA engine as the DGX Spark (`crates/cuda/src/dory2.rs` + `crates/cuda/cu/dory2_ops.cu`), reading NVIDIA's BF16 GGUF or the official NVFP4 Hugging Face directory, with a per-request `num_loops`. The engine, settings and HTTP surfaces are the ones described in the [DGX Spark recipe](dory2-4b-dgx-spark.md); this page covers what differs on `sm_86`.

> **Status of the numbers:** measured on one `NVIDIA GeForce RTX 3090` (`sm_86`, 82 SMs, 24 GiB, driver `620.70.10`, CUDA 13.5) with `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` (BF16, 8.24 GB) and `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` (3.3 GB), plus the synthetic-checkpoint tests (`crates/cuda/tests/dory2_cuda.rs` 11/11, `crates/serve/tests/dory2_cuda_serve.rs`), all passing unchanged. Parity: **288/288** greedy steps match NVIDIA's `llama.cpp` fixture at `K = 2` and `4` (worst `|logprob err|` `0.0079`). The NVFP4 cache shares `9/32` greedy tokens with the BF16 GGUF at `K = 2` and `12/32` at `K = 4` on the short prompt (a separate 4-bit quantization of the model, so exact agreement is not expected).

## 1. Build and download

```bash
CUDA_SM=sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local

./target/release/lunatic-local probe --ctx 32768
```

`probe` lists both quantizations on `nvidia-ampere`: `Dory-2.0-4B BF16 10.0 GiB Fits` and `Dory-2.0-4B NVFP4 (mixed) 5.8 GiB Recommended` at `--ctx 32768`.

```bash
mkdir -p ~/models/dory2
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
  --local-dir ~/models/dory2
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 --exclude "*.png" --exclude "*.jpeg" \
  --local-dir ~/models/dory2/nvfp4
```

The model is released under the OpenMDW-1.1 licence: <https://openmdw.ai/license/1-1/>. Budget about 24 GB of disk for both (8.24 GB GGUF + 8.24 GB `.qsc` sidecar on first load; 3.3 GB directory + a 3.6 GB `.lunatic-dory2-v2.{gguf,qsc}` cache pair on first load).

## 2. Check memory, then serve

```bash
./target/release/lunatic-local info ~/models/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --ctx 8192
./target/release/lunatic-local info ~/models/dory2/nvfp4 --ctx 8192
```

| `--ctx` | BF16 GGUF (`info`) | NVFP4 directory (`info`) | Notes |
| ---: | ---: | ---: | :--- |
| 8192 | 8.55 GiB | 4.32 GiB | measured VRAM at load 9.9 / 5.1 GiB |
| 32768 | 9.96 GiB | 5.72 GiB | measured VRAM at load 11.6 / 6.8 GiB |
| 131072 | 15.58 GiB | ~11.3 GiB | NVFP4 measured 12.3 GiB at load |
| 262144 | 23.08 GiB | ~16.9 GiB | BF16 is within 1 GiB of the 23.6 GiB budget; prefer NVFP4 |

```bash
# NVFP4 directory (recommended on a 24 GiB card): first start imports the cache pair
./target/release/lunatic-local serve ~/models/dory2/nvfp4 --host 127.0.0.1 --port 8080 --ctx 32768
# BF16 GGUF: first start builds the .qsc sidecar
./target/release/lunatic-local serve ~/models/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192
```

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "num_loops": 4, "temperature": 0, "reasoning_effort": "none", "max_tokens": 32
}'
```

Loops, thinking, tool calls, `/v1/decisions` and `/v1/systemone` behave as in the [DGX Spark recipe, section 4](dory2-4b-dgx-spark.md#4-loops-and-requests). One slot, `TP = 1`, `--draft` / `--mmproj` / images refused, `per_loop` KV only.

## 3. Parity and speed

Reproduce with:

```bash
DORY2_GGUF=~/models/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
DORY2_NVFP4_DIR=~/models/dory2/nvfp4 CUDA_SM=sm_86 \
cargo test --release --locked --no-default-features --features cuda \
  -p cuda --test dory2_real -- --ignored --nocapture --test-threads=1
```

`dory2_cuda_perf` at `ctx 32768`, `chunk 512`, one slot, `per_loop` KV, `ReLU²`-sparse `ffn_down` on (a cold 512-token prefill gives prefill tok/s and cold TTFT; the same prompt plus one token gives warm TTFT; 64 one-token `step` calls after a 4-token warm-up give full-logits `M = 1` decode):

| Weights | `K` | Prefill 512 (tok/s) | Prefill 4096 (tok/s) | `M = 1` decode, full logits (tok/s) | Cold TTFT (ms) | Warm TTFT (ms) | VRAM at load |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 GGUF | 1 | 7053 | 7556 | 124.8 | 73 | 8 | 11.6 GiB |
| BF16 GGUF | 2 | 4823 | 5109 | 88.8 | 106 | 12 | 11.6 GiB |
| BF16 GGUF | 3 | 3665 | 3871 | 68.8 | 140 | 16 | 11.6 GiB |
| BF16 GGUF | 4 | 3023 | 3116 | 56.1 | 169 | 19 | 11.6 GiB |
| NVFP4 cache | 1 | 6667 | 6973 | 209.7 | 77 | 5 | 6.8 GiB |
| NVFP4 cache | 2 | 4585 | 4789 | 147.7 | 112 | 8 | 6.8 GiB |
| NVFP4 cache | 3 | 3494 | 3641 | 113.7 | 147 | 10 | 6.8 GiB |
| NVFP4 cache | 4 | 2823 | 2937 | 92.1 | 181 | 13 | 6.8 GiB |

Greedy end-to-end over HTTP (`serve --ctx 8192`, `temperature: 0`, thinking on, 256 generated tokens, two runs per cell; the greedy `Q8P` screened `lm_head` path):

| `K` | NVFP4 decode | BF16 decode |
| ---: | ---: | ---: |
| 1 | **231.7 tok/s** (`4.3 ms/tok`) | 127.3 tok/s (`7.9 ms/tok`) |
| 2 | **157.9 tok/s** (`6.3 ms/tok`) | 89.4 tok/s (`11.2 ms/tok`) |
| 3 | **119.3 tok/s** (`8.4 ms/tok`) | 69.2 tok/s (`14.5 ms/tok`) |
| 4 | **96.1 tok/s** (`10.4 ms/tok`) | 56.5 tok/s (`17.7 ms/tok`) |

TTFT is 24–67 ms cold and 6–25 ms with the 35-token prompt cached. A 900-token chat prompt prefills in about 0.2 s (`K = 2`).

Longer contexts (NVFP4 directory, `serve --ctx 131072`, `temperature: 0`, `K` as listed, mid-context needle retrieval with a 7-token answer; prefill tok/s and time from the server's `first_ms`, decode from the 8 generated tokens):

| `--ctx` | Prompt tokens | `K` | Prefill tok/s | TTFT (s) | Decode @ ctx (tok/s) | NIAH | VRAM |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| 131072 | 7,291 | 2 | 4,493 | 1.6 | 129 | PASS | 12.3 GiB |
| 131072 | 15,283 | 2 | 4,462 | 3.4 | 129 | PASS | 12.3 GiB |
| 131072 | 31,285 | 2 | 4,092 | 7.6 | 124 | PASS | 12.3 GiB |
| 131072 | 31,285 | 4 | 2,521 | 12.4 | 92 | PASS | 12.3 GiB |
| 131072 | 63,289 | 2 | 3,526 | 18.0 | 93 | PASS | 12.3 GiB |
| 131072 | 127,297 | 2 | 2,720 | 46.8 | 69 | PASS | 12.3 GiB |

The same engine runs on DGX Spark `GB10` (`sm_121a`) with BF16 decode `40.0 / 28.4 / 22.0 / 17.8` and NVFP4 `97.6 / 66.4 / 50.3 / 40.5` tok/s at `K = 1..4`; the RTX 3090 is about **2.3–3.1×** faster at decode and **1.5×** faster at BF16 prefill. NVFP4 prefill is the one place the GB10 is faster (`5.6k` vs `4.8k tok/s` at 4096 tokens, `K = 2`): its `W4A4` `OMMA.16864` path exists only on `sm_120a`/`sm_121a`, while `sm_86` runs NVFP4 through the `IMMA.16832` W4A8 kernels, where the dequantization work makes BF16 prefill (`7556 tok/s` at `K = 1`) the faster choice and NVFP4 the decode choice (`1.7×` BF16 at every `K`). `LUNATIC_DORY_W4A4` has no effect on `sm_86`.

## 4. Limits on `sm_86`

- Same limits as the DGX Spark recipe (one slot, `TP = 1`, `per_loop` KV only, no drafter, no images, context at most 262,144 tokens, `q8_0` / `q4_1` refused).
- The NVFP4 `W4A4` prefill and `sm_120a`/`sm_121a` NVFP4 repacking are Blackwell-only; on Ampere every projection is a canonical `QscLinear` (`BF16` HMMA / `NVFP4` W4A8 `IMMA` / `Q8_0`).
- Other CUDA targets (`sm_120a`, `n1x`) have no catalog row yet; the engine itself is architecture-generic.
