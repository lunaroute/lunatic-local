# Recipe: NVIDIA Nemotron-Labs Dory 2.0 4B on NVIDIA DGX Spark (`GB10`, `sm_121a`)

Dory 2.0 4B is NVIDIA's looped language model: a set of recurrent layers runs 1 to 4 times over the same hidden state, so one set of weights gives a choice between cost and accuracy. `lunatic-local` runs it through a native zero-`cuBLAS` CUDA engine (`crates/cuda/src/dory2.rs` + `crates/cuda/cu/dory2_ops.cu`), reading both NVIDIA's BF16 GGUF and the official NVFP4 Hugging Face directory, with a per-request `num_loops`.

> **Status of the numbers:** measured on one `NVIDIA GB10` (`sm_121a`, 48 SMs, driver `580.196.07`, CUDA 13.0) with `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` (BF16, 7.7 GiB) and `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4` (3.3 GiB), plus the synthetic-checkpoint tests (`crates/cuda/tests/dory2_cuda.rs`, `crates/serve/tests/dory2_cuda_serve.rs`, all passing). Parity: **288/288** greedy steps match NVIDIA's `llama.cpp` fixture across the six cases at `K = 2` and `4` (worst `|logprob err|` `0.0100`); the `M = 1` decode uses a vectorized `uint4` exact `bf16 × f32` GEMV for BF16 weights (`LUNATIC_DORY_F32X=0` disables it, costing the `K = 4` raw-prompt parity). The NVFP4 cache shares `6/32` greedy tokens with the BF16 GGUF at `K = 2` and `12/32` at `K = 4` (and `32/32` on the 900-token `chat_long_loops2` prompt, plus exact NIAH pass from `8K` through the full `262,144`-token limit) (the NVFP4 checkpoint is a separate 4-bit quantization of the model, so exact agreement is not expected).

## 1. Build

```bash
cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local

./target/release/lunatic-local probe --ctx 32768
```

`probe` on a `GB10` (`nvidia-dgx-spark`) lists Dory 2.0 4B on both of its quantizations:

```
Dory-2.0-4B  BF16           10.0 GiB  Fits         NVIDIA GGUF as published (8.2 GB file); ...
Dory-2.0-4B  NVFP4 (mixed)   5.8 GiB  Recommended  nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 HF dir ...
```

The engine is listed on `nvidia-dgx-spark` and `nvidia-ampere` ([RTX 3090 recipe](dory2-4b-rtx3090.md)); the other NVIDIA targets (`sm_120a`, `n1x`) have no catalog row yet.

## 2. Download

Two inputs are supported. The model is released under the OpenMDW-1.1 licence: <https://openmdw.ai/license/1-1/>.

**BF16 GGUF** (8.2 GB, the only GGUF published; `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF`):

```bash
mkdir -p ~/Models/gguf/dory2
curl -L -o ~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
  https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/resolve/main/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
```

**NVFP4 Hugging Face directory** (`nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4`, NVFP4 + MXFP8 + BF16 tensors):

```bash
hf download nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-NVFP4 \
  --local-dir ~/Models/dory2-4b-nvfp4
```

The directory is imported once into a cache pair (`.lunatic-dory2-v2.gguf` + `.lunatic-dory2-v2.qsc`; `--bf16` selects the `.lunatic-dory2-v2-bf16.*` pair). `$LUNATIC_QSC_CACHE_DIR` is checked first, so it overrides even a writable directory and the pair goes under `$LUNATIC_QSC_CACHE_DIR/<hash>`; otherwise the pair is written beside the directory when it is writable, and on a read-only directory it goes under `$XDG_CACHE_HOME/lunatic-local/qsc-cache` or `/tmp/lunatic-qsc-cache-<uid>`, keyed by the directory's path. The cache pair is not a loadable GGUF on its own: serve the directory.

## 3. Check memory, then serve

```bash
# BF16 GGUF: first start builds a .qsc sidecar beside the file
./target/release/lunatic-local info ~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf --ctx 8192
./target/release/lunatic-local serve ~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192

# NVFP4 HF directory: each tensor keeps its own format (NVFP4 / Q8 / BF16)
./target/release/lunatic-local info ~/Models/dory2-4b-nvfp4 --ctx 8192
./target/release/lunatic-local serve ~/Models/dory2-4b-nvfp4 \
  --host 127.0.0.1 --port 8080 --ctx 8192
```

`serve` takes `--ctx` from the command line and defaults to 2048 for a GGUF; the model's context limit is 262,144 tokens, and a larger `--ctx` fails at load (`dory2.context_length`). One slot (`info` refuses `--slots` > 1; `serve` keeps one slot), and `--tp` > 1, `--draft` and `--mmproj` are refused.

`info` prints the loop settings the server would use, the model's context limit and a memory estimate covering weights, the KV cache for the maximum loop count, the DeltaProduct states, the prefix anchors and the scratch buffers. The estimate is backend-neutral: on the BF16 GGUF `info` prints

| `--ctx` | `info` memory estimate (max loops 4) |
| ---: | ---: |
| 2048 | 8.20 GiB |
| 8192 | 8.55 GiB |
| 131072 | 15.58 GiB |
| 262144 | 23.08 GiB |

With `LUNATIC_DORY_MAX_LOOPS=2`, `info` estimates 12.40 GiB at `--ctx 131072`. For the NVFP4 directory `info` sums the weights from the directory's own safetensors headers (`estimate_dory2_hf_budget`), so its weight term is whatever the checkpoint holds (the catalog's `NVFP4 (mixed)` row is `3.29 GiB` for reference; the BF16 row is `7.49 GiB`), while the KV term stays `61,440` bytes per token at the 4-loop maximum (`1.88 GiB` at `--ctx 32768`, `15.0 GiB` at `--ctx 262144`). On the real NVFP4 directory `info --ctx 32768` prints `weights 3.26 GiB (HF, NVFP4 mixed)` and `memory 5.72 GiB` (the BF16 GGUF prints `memory 9.96 GiB` at the same context).

## 4. Loops and requests

Dory runs 1 to 4 loops per request. The model card recommends 2 by default, 1 to minimise compute and 4 when accuracy matters most. The settings are the same as on Apple Silicon Metal:

| Setting | Effect |
| :--- | :--- |
| `LUNATIC_DORY_LOOPS` | Server default loop count. Default 2. |
| `LUNATIC_DORY_MAX_LOOPS` | Highest loop count the server accepts, and the size of the state it reserves. Default 4. Lowering it reduces memory. |
| `LUNATIC_DORY_KV_MODE` | Only `per_loop` is accepted. `last_loop` fails at load. |
| `--quant` / `LUNATIC_DORY_QUANT` | `native` (default for an HF directory: each tensor keeps its sidecar format — NVFP4, Q8 or BF16) or `bf16` (`--bf16`: the BF16 cache pair of the directory; a BF16 GGUF needs no flag). `q8_0` and `q4_1` are refused on CUDA: there is no on-load re-quantizer. |
| `num_loops` in a request | Loop count for that request: an integer from 1 to `LUNATIC_DORY_MAX_LOOPS`. Accepted on `/v1/completions`, `/v1/chat/completions`, `/v1/responses` and `/v1/messages`; `vllm_xargs.num_loops` is an alias. |

A request without `num_loops` runs at the server default. A value outside the range, or one that is not an integer, gets HTTP 400. Changing the loop count between requests discards the cached prompt state, so the next request reprocesses its whole prompt. `/v1/decisions` and `/v1/systemone` run at the server default. The engine has one KV lane, so a request that does not extend the cached conversation — a decision, or a chat at a different `num_loops` — drops the cached prompt state; the next chat turn reprocesses its whole prompt.

```bash
# Chat with a per-request loop count
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'content-type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17 times 23?"}],
  "num_loops": 4, "temperature": 1.0, "top_p": 0.95, "max_tokens": 512
}'

# Calibrated decisions over a shared state (runs at the server default loop count)
curl -s http://127.0.0.1:8080/v1/systemone -H 'content-type: application/json' -d '{
  "model": "default",
  "state": {"message": "Our card was charged twice for the same invoice."},
  "questions": {
    "is_duplicate": {"type": "noul", "instructions": "Is the user reporting a duplicate charge?"},
    "owner": {"type": "choice", "instructions": "Which team should handle this?", "criteria": {"billing": "Invoices and refunds", "sales": "New quotes"}}
  }
}'

# OpenAI decisions: an ordered questions array over structured input (also server-default loops)
curl -s http://127.0.0.1:8080/v1/decisions -H 'content-type: application/json' -d '{
  "model": "default",
  "input": [
    {"role": "user", "content": [
      {"type": "input_text", "text": "Evaluate PR merge readiness."},
      {"type": "input_json", "data": {"ci_green": true, "approvals": 2, "conflicts": false}}
    ]}
  ],
  "questions": [
    {"type": "predicate", "name": "can_merge", "instructions": "Are CI checks green with approvals and no conflicts?"},
    {"type": "choice", "name": "action", "instructions": "Next action", "choices": [
      {"value": "merge", "description": "Ready to merge"},
      {"value": "request_changes", "description": "Blocked by CI or conflicts"}
    ]},
    {"type": "score", "name": "confidence_tier", "instructions": "Merge safety", "levels": [
      {"label": "risky"},
      {"label": "safe", "description": "All checks passing"}
    ]}
  ]
}'
```

Thinking is on by default; `"enable_thinking": false` or `"reasoning_effort": "none"` turns it off. Tool calls use the model's own format. The model card recommends temperature 1.0 and top_p 0.95; a request that omits `temperature` samples at the server-wide default of 1.0 (`serve --default-temperature <T>` changes it; `0` makes such requests greedy), `top_p` defaults to 1.0 and `top_k` to 40, so send `"top_p": 0.95`.

## 5. Limits

- NVIDIA DGX Spark `GB10` (`sm_121a`) and RTX 3090 (`sm_86`, see the [RTX 3090 recipe](dory2-4b-rtx3090.md)); no catalog row for the other NVIDIA targets. The NVFP4 `W4A4` prefill and NVFP4 repacking described below are `sm_120a`/`sm_121a` only.
- One slot (`info` refuses `--slots` > 1; `serve` keeps one slot), `TP = 1`, `per_loop` cache mode only (`last_loop` fails at load).
- Context at most 262,144 tokens (the model's trained length).
- No `BurstEdit` / prompt-lookup speculation, no drafter.
- `ReLU²`-sparse `ffn_down` runs for `M = 1` decode only (gated automatically on available memory headroom; `LUNATIC_DORY_SPARSE=0|1` overrides): at load the engine keeps a transposed `ffn_down` per MLP layer (exact BF16 `≈ 1.7 GiB` for BF16 weights; `Q8_0` `≈ 0.9 GiB` for quantized NVFP4/Q8 weights), fuses `ReLU²` + `float4` compaction, and runs a `uint4` streaming split-K active-row GEMV (`sparse_sk` auto-sized from `sm_count`).
- Same-format NVFP4 projection groups (`[v|k|q|z|a]` and `[q|k|v]`) merge into one unscaled matrix and defer each part's `weight_scale_2` to the consumer (`d2_gdp_conv`, `d2_gdp_prep`, `GATE_NORM`, `d2_kv_write`, attention scale); consecutive layer residual adds fuse with the next layer's `RMSNorm` (`DORY2_OP_RESID_NORM`) with single-pass register-cached norms (`n_iter == 1`), `ReLU²` fuses directly into `W4A4` NVFP4 activation quantization (`d2_relu2_nvfp4_sm120`), `d2_gdp_conv` tiles time (`T = 32`, `92%` of DRAM roof), `d2_gdp_recur_m1` (`512` threads) / `d2_gdp_recur_fast` (`256` threads) specialize decode vs prefill, and `d2_adapter_up_add_q8` fuses `M = 1` `Q8_0` loop adapters.
- Prefill attention uses 2-stage `cp.async.cg` direct-F16 `HMMA.16816.F32.F16` FlashAttention-2 (`gl_attn_prefill_tc`, identity gate); decode attention (`d2_attn_decode_hd128_g3`, `attn_split_k` auto-sized from `sm_count`) shares each streaming `uint2` KV load across all 3 query heads per KV head. `LUNATIC_DORY_OLD_ATTN=1` reverts both to the scalar kernels.
- DeltaProduct recurrence keeps each head's `32×64` state register-resident with zero global state traffic inside the token loop: `d2_gdp_recur_m1` (`512` threads, `16` lanes/row) runs decode (`rows <= 4`) at `4.9 µs`/layer, and `d2_gdp_recur_fast` (`256` threads, `8` lanes/row, `8`-token `float4` SMEM tiling) runs prefill.
- NVFP4 prefill (`m >= 65`) uses FP4×FP4 `W4A4` (`OMMA.16864`) on `sm_120a`/`sm_121a` (`LUNATIC_DORY_W4A4=0` selects MXFP8 activations); greedy `generate_stream` / `step_greedy` uses bit-exact `Q8P` screened `lm_head` argmax (`LUNATIC_NO_Q8P=1` disables it).
- No images: a request with one gets HTTP 422.
- `q8_0` / `q4_1` are refused (`--quant native|bf16`); `LUNATIC_DORY_W8A8` and `LUNATIC_ENABLE_NAX` are Metal-only and ignored here.
- The CUDA ordinal for `serve` comes from `--devices` / `LUNATIC_DEVICES` (or 0); `LUNATIC_CUDA_DEVICE` is not consulted by `serve`. The `dory2_real` tests read `LUNATIC_CUDA_DEVICE` instead.

## 6. Parity and speed

Measured on the real weights (both checkpoints in `~/models/dory2-gb10/`). Reproduce with:

```bash
# llama.cpp greedy fixture at K = 2 and 4 + NVFP4 cache vs BF16 GGUF, 32 greedy tokens
DORY2_GGUF=~/Models/gguf/dory2/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf \
DORY2_NVFP4_DIR=~/Models/dory2-4b-nvfp4 \
LUNATIC_REQUIRE_GPU=1 cargo test --locked --release --no-default-features --features cuda \
  -p cuda --test dory2_real -- --ignored --nocapture --test-threads=1
```

- `dory2_cuda_real_greedy_vs_llama_fixture` prints, per fixture case (the three cases at each of `K = 2` and `4`), the exact-match count, the near-tie count (fixture top-two log-probability gap under `0.005`) and the worst `|logprob err|`. Every step must match the fixture's argmax unless it is a near tie. The test picks its CUDA device from `LUNATIC_CUDA_DEVICE` (0 if unset), unlike `serve`'s `--devices` / `LUNATIC_DEVICES`.
- `dory2_cuda_nvfp4_vs_bf16_gguf` prints the identical-token count out of 32 greedy tokens at `K = 2` and `4` (the NVFP4 conversion is lossy, so the count is the figure, not a bound).
- `dory2_cuda_perf` prints prefill tok/s (512- and 4096-token prompts), plain `M = 1` decode tok/s, cold and warm TTFT at `ctx 32768` for `K = 1..4`, on the BF16 GGUF and the NVFP4 cache. Numbers below are with `ReLU²`-sparse `ffn_down` on (`LUNATIC_DORY_SPARSE=0` costs about `10 %` BF16 / `6 %` NVFP4 decode at every `K`).

| Weights | `K` | Prefill 512 (tok/s) | Prefill 4096 (tok/s) | `M = 1` decode (tok/s) | Cold TTFT (ms) | Warm TTFT (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| BF16 GGUF (11.5 GiB) | 1 | 4876 | 5010 | 40.0 | 105 | 26 |
| BF16 GGUF (11.5 GiB) | 2 | 3351 | 3433 | 28.4 | 153 | 38 |
| BF16 GGUF (11.5 GiB) | 3 | 2518 | 2565 | 22.0 | 203 | 48 |
| BF16 GGUF (11.5 GiB) | 4 | 2071 | 2011 | 17.8 | 247 | 59 |
| NVFP4 cache (6.3 GiB) | 1 | 8544 | 8894 | 89.2 (`97.6` Q8P) | 60 | 13 |
| NVFP4 cache (6.3 GiB) | 2 | 5765 | 5575 | 60.2 (`66.4` Q8P) | 89 | 17 |
| NVFP4 cache (6.3 GiB) | 3 | 4383 | 4443 | 48.3 (`50.3` Q8P) | 117 | 23 |
| NVFP4 cache (6.3 GiB) | 4 | 3482 | 3546 | 39.2 (`40.5` Q8P) | 147 | 29 |

Longer contexts (NVFP4 cache, greedy `Q8P`, `16` decode steps after prefill, mid-context needle retrieval):

| Context (`--ctx`) | Prompt tokens | `K` | Prefill tok/s | Prefill time | `M = 1` decode @ ctx (tok/s) | NIAH |
| ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 8,192 | 7,261 | 2 | 5370 | 1.35 s | 59.8 | PASS |
| 16,384 | 15,261 | 2 | 5201 | 2.93 s | 55.6 | PASS |
| 32,768 | 31,261 | 1 | 7084 | 4.41 s | 71.7 | PASS |
| 32,768 | 31,261 | 2 | 4696 | 6.66 s | 48.8 | PASS |
| 32,768 | 31,261 | 4 | 2777 | 11.26 s | 29.8 | PASS |
| 65,536 | 63,261 | 2 | 3953 | 16.00 s | 39.4 | PASS |
| 131,072 | 127,261 | 2 | 3018 | 42.17 s | 28.1 | PASS |
| 262,144 | 255,261 | 2 | 2111 | 120.92 s | 17.9 | PASS |

Decode attention (`d2_attn_decode_hd128_g3`) reaches the full `233.5 GB/s` GB10 bus ceiling on the f16 KV reads (`5.12 ms/tok` incremental at `32K`, `K = 2` for `9 × 32K × 4096 B = 1.21 GB`).

**Roofline / hardware-wall audit (`nsys`, `233.5 GB/s` GB10 bus):** short-context `M = 1` NVFP4 greedy decode hits **85 %** of the hard zero-overhead weight-only ceiling (`10.24 ms` vs `8.68 ms` floor at `K = 1`; `15.07 ms` vs `12.60 ms` at `K = 2`), with `Q8` @ `98–102 %`, `NVFP4` @ `90–94 %`, `Q8P` @ `104 %`, and `d2_gdp_recur_m1` @ `4.9 µs` (L2-bound). On 512-token prefill, `NVFP4` `W4A4` runs ~`180 TFLOPS`, `d2_gdp_conv` hits `92.5 %` of DRAM roof, and `d2_relu2_nvfp4_sm120` exceeds DRAM roof via L2. Alternatives measured and rejected on GB10: `qsc_gemm_hmma_bf16_q8_128x128` (`27 %` slower than `imma32_q8` due to register dequant), chunked TF32 WY DeltaProduct (`676` vs `369 µs` due to barriers and serial triangular solve), and 2-stage `cp.async` inside `d2_gdp_recur_fast` (`367` vs `369 µs`, confirming FP32 compute-bound). Further large gains require algorithmic features (`--kv-q8` KV quantization for 64K–256K decode, `BurstEdit`, or `K = 1 -> K = 2..4` loop drafting).

Repetition the test uses: a fresh engine per loop count at `ctx 32768`; the cold 512-token prefill gives prefill tok/s and cold TTFT; the same prompt plus one token after it gives warm TTFT (the 512 tokens are reused); 64 one-token `step` calls after a 4-token warm-up give plain `M = 1` decode; the 4096-token prompt is a cold prefill in 8 chunks of 512. Prompt ids are the fixture's `chat_long_loops1` prompt (900 tokens) cycled to length. Apple Silicon Metal numbers for comparison are in [`recipes/dory2-4b/dory2-4b-apple-silicon.md`](dory2-4b-apple-silicon.md).
