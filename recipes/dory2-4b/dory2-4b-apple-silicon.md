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
| `--quant` / `LUNATIC_DORY_QUANT` | Execution weight precision: `bf16` (default, exact as stored, zero-staging `device bfloat × device half` `MPP` prefill), `q8_0` (8-bit on-load quantization, `4.47 GiB` at 4K, `~2.5×` decode; auto-enables `int8_t × int8_t -> int32_t` `W8A8` NAX prefill on M5+) or `q4_1` (4-bit trunk + `Q8_0` head/adapters, `3.19 GiB` at 4K, `~3.2×` decode). |
| `LUNATIC_DORY_W8A8` | `1` forces `int8_t × int8_t -> int32_t` `W8A8` prefill under `--quant q8_0` (`0` disables; default: enabled automatically on `Apple10+` M5 Neural Accelerators). |
| `LUNATIC_ENABLE_NAX` | `0` disables Metal 4 `MPP` / M5 NAX `matmul2d` and selects the Metal 3 `simdgroup_float8x8` prefill path (for A/B benchmarking on M5). |
| `LUNATIC_NO_BURST` | `1` disables zero-VRAM `ShadowBurstDrafter` + `M <= 8` `BurstEdit` verification. |
| `LUNATIC_DORY_NO_LOOP_SPEC` | `1` disables the automatic 1-loop `q4_1` self-speculative drafter on Metal and Linux Vulkan (`--no-draft` also disables it). |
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

- Apple Silicon Metal, 32-lane Vulkan (AMD RDNA 3/3.5 and Intel Arc Xe2/Xe3 on Linux) or NVIDIA CUDA.
- One slot.
- Context at most 262,144 tokens (the model's trained length).
- `per_loop` cache mode only.
- Images are not supported: the server loads no vision encoder for Dory, so a request with an image gets HTTP 422.

## 7. Measured speed

Prefill and decode speed of `lunatic-local` and NVIDIA's llama.cpp build on the same prompt, by loop count. Each cell is the median of three runs, with the minimum to maximum in brackets. Both engines generated 128 tokens in every run.

| Loops | Engine | Prefill (tokens/s) | Decode (tokens/s) | Tokens generated |
| ---: | :--- | :--- | :--- | ---: |
| 1 | lunatic-local | 1908 (1897-1921) | 66.6 (66.6-68.0) | 128 (128-128) |
| 1 | llama.cpp | 1311 (1304-1318) | 53.1 (52.5-53.9) | 128 (128-128) |
| 2 | lunatic-local | 1318 (1306-1319) | 46.8 (46.1-46.9) | 128 (128-128) |
| 2 | llama.cpp | 913 (906-915) | 38.3 (37.3-38.3) | 128 (128-128) |
| 3 | lunatic-local | 993 (993-996) | 35.6 (35.0-35.8) | 128 (128-128) |
| 3 | llama.cpp | 691 (687-697) | 29.0 (28.8-29.0) | 128 (128-128) |
| 4 | lunatic-local | 807 (804-810) | 29.4 (29.4-29.5) | 128 (128-128) |
| 4 | llama.cpp | 561 (560-562) | 23.9 (23.9-24.1) | 128 (128-128) |

These are measured figures, not estimates.

- Machine: Apple M4 Max (40-core GPU), 64 GB, macOS 26.7, High Power mode on a 94 W charger, measured on 2026-12-25.
- `lunatic-local` 0.7.0 at commit 44172ec in `bf16`, release build with `--features metal`, started with `serve --ctx 4096` and `LUNATIC_DORY_LOOPS=K`.
- llama.cpp: NVIDIA's fork at commit c7a2009, started with the settings in `tools/dory2_reference/README.md` plus `--cache-type-k f16 --cache-type-v f16 --flash-attn on`, `--ctx-size 4096`, `-b 512 -ub 512`, `--override-kv` for the loop count and `per_loop` cache mode, and `"cache_prompt": false` in each request.
- Prompt: the 900 token ids of the `chat_long_loops1` case in `crates/model/tests/fixtures/dory2_llama_parity.json`, sent as a token-id array to `/v1/completions` on both engines. Generation: up to 128 new tokens, temperature 0, streamed.
- Runs: for each loop count the engines alternated run by run (lunatic-local, llama.cpp, three times), with one server process alive at a time and a fresh process for every run. Each process received one 4-token warm-up request with a different prompt before the measured request, so the measured prompt started with no cached prefix.
- Prefill tokens/s is 900 divided by the time from sending the request to the first streamed token. That time includes request handling and the first decode step. Decode tokens/s is the generated tokens minus one, divided by the time from the first to the last streamed token. Both are measured by the client the same way for both engines.
- llama.cpp's own reported prompt and generation speeds agree with the client-side figures to within 0.8% for prefill and 0.2% for decode.
- GPU clock: a run counts if the GPU averaged at least 1500 MHz over the measured request, sampled every 0.25 s (full clock 1578 MHz). The rule is the same for both engines. macOS lowered the clock in 10 of 34 runs (4 of `lunatic-local`, 6 of llama.cpp), to averages of 804 to 1480 MHz; those runs were repeated afterwards, outside the alternation. The 24 runs in the table averaged 1560 to 1578 MHz.
- Load averages (1 minute) read immediately before each run: 2.7 to 19.7. Other work on the machine was not controlled. Runs were 75 to 90 seconds apart.
- Reproduce with `tools/dory2_reference/bench.py`, which waits while the load average is above 6; that limit was lifted for these runs. It does not record the GPU clock.

**Apple M4, 16 GB, macOS 26.6** (same prompt, method and `bench.py` settings, `lunatic-local` only, three runs per cell; spread under 1.5% in every cell; measured with zero-staging `device bfloat × device half` Metal 4 `MPP` prefill, register-resident DeltaProduct recurrence, recorded decode graph, exact `ReLU²` column-sparse `ffn_down`, `BurstEdit` `M <= 8` verification and `--quant`):

| Loops | Precision (`--ctx 4096` memory) | Prefill (tokens/s) | Decode (tokens/s) | Time to first token |
| ---: | :--- | :--- | :--- | ---: |
| 1 | `bf16` (`8.31 GiB`) | 525 (525-525) | 19.5 (19.5-19.5) | 1.71 s |
| 2 | `bf16` (`8.31 GiB`) | 360 (360-360) | 13.7 (13.7-13.7) | 2.50 s |
| 3 | `bf16` (`8.31 GiB`) | 274 (274-274) | 10.6 (10.6-10.6) | 3.29 s |
| 4 | `bf16` (`8.31 GiB`) | 221 (220-221) | 8.6 (8.6-8.6) | 4.08 s |
| 1 | `--quant q8_0` (`4.47 GiB`) | 447 (447-447) | 32.6 (32.6-32.7) | 2.01 s |
| 2 | `--quant q8_0` (`4.47 GiB`) | 306 (306-306) | 22.8 (22.7-22.9) | 2.94 s |
| 3 | `--quant q8_0` (`4.47 GiB`) | 233 (233-233) | 17.6 (17.6-17.7) | 3.87 s |
| 4 | `--quant q8_0` (`4.47 GiB`) | 188 (187-188) | 14.3 (14.3-14.3) | 4.80 s |
| 1 | `--quant q4_1` (`3.19 GiB`) | 455 (455-455) | 42.5 (42.3-42.6) | 1.98 s |
| 2 | `--quant q4_1` (`3.19 GiB`) | 312 (311-312) | 29.1 (28.9-30.8) | 2.89 s |
| 3 | `--quant q4_1` (`3.19 GiB`) | 237 (237-237) | 23.5 (23.4-23.8) | 3.80 s |
| 4 | `--quant q4_1` (`3.19 GiB`) | 191 (191-191) | 19.2 (19.1-19.7) | 4.70 s |

With OpenAI `"prediction"` (`BurstEdit`) on a 220-token Python refactor at 2 loops, lossless `bf16` reaches **`50.5 tok/s`** warm (`41.9 tok/s` cold including prefill) on the same 16 GB M4.

### Self-speculative loop drafting (`bf16`, `q4_1` 1-loop drafter — Apple Silicon Metal & Linux Vulkan)

When running `bf16` on Apple Silicon Metal or Linux Vulkan (`dory2.comp` `SNAP_HIST` variants for `OP 1` & `OP 3`) with `max_loops >= 2` and at least `2 GiB` of GPU heap headroom beyond the target, the 1-loop `q4_1` drafter, and per-token DeltaProduct rollback buffers (roughly `>= 24 GB` Macs or Vulkan GPUs/APUs at `--ctx 4096`; auto-disabled on `16 GB` devices), `lunatic-local` automatically pairs the `bf16` target with a 1-loop `q4_1` drafter and per-token DeltaProduct (`SNAP_HIST`) rollback. Sampled decoding uses exact rejection sampling (`verify_draft_token_f32`) against the batched target logits, requests with non-zero `presence_penalty` fall back to `generate_stream` alongside `BurstEdit`, and `BurstEdit` keeps priority for explicit `"prediction"` requests and verbatim matches (`>= 5` tokens). Pass `--no-draft` or set `LUNATIC_DORY_NO_LOOP_SPEC=1` to disable it.

Paired HTTP `/v1/chat/completions` measurements on **AMD Radeon 890M** (RDNA 3.5 Vulkan, `--ctx 4096`, `128` max tokens, `reasoning_effort: "none"`, 4 prompts across code / math / prose / JSON for greedy and code / prose for sampled `T=1.0, top_p=0.95`, default `BurstEdit + LoopSpec` vs `--no-draft`):

| Mode | `--no-draft` (mean / median) | Loop-spec (mean / median) | Speedup (mean / median) | Greedy match |
| :--- | ---: | ---: | ---: | ---: |
| `num_loops=4`, `T=0` | `7.00` / `6.57 tok/s` | **`12.29` / `12.63 tok/s`** | **`1.76×` / `1.92×`** | `4/4` |
| `num_loops=4`, `T=1.0, top_p=0.95` | `6.23 tok/s` | **`10.82 tok/s`** | **`1.74×`** | n/a |
| `num_loops=2`, `T=0` | `11.64` / `10.18 tok/s` | **`13.76` / `14.57 tok/s`** | **`1.18×` / `1.43×`** | `4/4` |
| `num_loops=2`, `T=1.0, top_p=0.95` | `9.89 tok/s` | **`14.75 tok/s`** | **`1.49×`** | n/a |

Paired HTTP `/v1/chat/completions` measurements on Apple M4 Max (`128 GB`, `--ctx 4096`, `256` max tokens, default `BurstEdit + LoopSpec` vs `--no-draft` `BurstEdit`-only, 10 prompts across HumanEval think/no-think, GSM8K think, EN/ES prose, and tool-call JSON):

| Mode | `--no-draft` (mean / median) | Loop-spec (mean / median) | Speedup (mean / median) | Greedy match | TTFT (`--no-draft` -> spec) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `num_loops=4`, `T=0` | `40.0` / `34.4 tok/s` | **`50.1` / `50.1 tok/s`** | **`1.25×` / `1.46×`** | `10/10` | `320` -> `314 ms` |
| `num_loops=4`, `T=1.0, top_p=0.95` (3 prompts) | `35.3` / `32.2 tok/s` | **`44.1` / `45.4 tok/s`** | **`1.25×` / `1.41×`** | n/a | `224` -> `223 ms` |
| `num_loops=2`, `T=0` | `65.0` / `57.9 tok/s` | **`67.0` / `65.6 tok/s`** | **`1.03×` / `1.13×`** | `10/10` | `198` -> `193 ms` |
| `num_loops=2`, `T=1.0, top_p=0.95` (3 prompts) | `56.3` / `50.4 tok/s` | **`60.8` / `61.8 tok/s`** | **`1.08×` / `1.23×`** | n/a | `137` -> `137 ms` |
| `num_loops=1`, `T=0` (2 prompts) | `79.0` / `79.6 tok/s` | `79.0` / `79.6 tok/s` | `1.00×` | `2/2` | `119` -> `119 ms` |
| `Turn2`, `num_loops=4`, `T=0` (`249/270` cached) | `126.0 tok/s` | `125.4 tok/s` | `1.00×` | `1/1` | `192` -> `190 ms` |
| `BurstEdit`, `num_loops=4`, `T=0` (`prediction`) | `125.0 tok/s` | `121.4 tok/s` | `0.97×` | n/a | `62` -> `62 ms` |

Caveats:
- Batched verification uses FP16 activations while plain `M = 1` decode uses FP32 activations (the same precision split as `BurstEdit`); rare FP16/FP32 rounding ties can therefore differ from `--no-draft` even though all measured runs matched (`23/23`).
- Peak memory adds the 1-loop `q4_1` drafter plus per-token GDP history snapshots (`~344.5 MiB` target at 4 loops + `~63 MiB` drafter); `16 GB` Macs auto-skip loop drafting and stay on the single-snapshot `BurstEdit` fallback when GPU heap headroom is tight.
- Short remaining generation budgets (`<= 4` tokens to `max_tokens` or `ctx`) or very long cold prompts where the drafter cannot amortize its prefill skip loop speculation for that request.
- Apple M5 (`Apple10+` NAX) was not tested with loop drafting.

### Benchmarking on Apple M5 / M5 Pro / M5 Max (`Apple10+` Neural Accelerators)

On M5 (`has_nax == true`), two additional hardware paths activate automatically:
1. **`bf16` direct NAX DMA (`OP 13`):** `mpp::tensor_ops::matmul2d` streams `device bfloat` weights × `device half` activations directly into the per-core Neural Accelerators with zero shared-memory staging or K-loop barriers (compare default vs `LUNATIC_ENABLE_NAX=0`).
2. **`--quant q8_0` `W8A8` INT8 NAX prefill (`OP 16 + OP 17`, startup banner `q8_0+w8a8`):** quantizes prefill activations per 32-element block and runs `int8_t × int8_t -> int32_t` `matmul2d` (~2× FP16/BF16 throughput on M5 NAX; compare default vs `LUNATIC_DORY_W8A8=0`).

### Linux: AMD Radeon 890M (RDNA 3.5 Vulkan, `amd-rdna-apu` / `amd-rdna-dgpu`)

The same BF16 GGUF and server flags run on Linux Vulkan with 32-lane subgroups: the engine's private
Metal kernels have a GLSL mirror (`crates/vk/shaders/dory2.comp`) prebuilt per op, weight format
(`bf16`, `--quant q8_0`, `--quant q4_1`) and tile shape by `crates/kernels/build.rs`. Prefill uses
`GL_KHR_cooperative_matrix` 16x16x16 f16 WMMA tiles over `f16vec2` shared memory (`BM=64, BN=128,
WG=256`, zero-transpose `ColumnMajor` WMMA for `ffn_down`, packed `f16vec2` unpack and `packHalf2x16`
epilogue); `M = 2..8` (`BurstEdit` verify and short tails) uses a streaming K-major batched GEMV
instead of `64×16` tiles to avoid cache-line thrashing on quantized weights; decode uses vectorized
`uvec4`/`uvec2` branch-free GEMVs with `HOST_CACHED` `alloc_readback` logits (streaming at 95–97% of
the APU's ~83 GB/s DRAM ceiling). Measured on a Ryzen AI 9 HX 370 (60 GiB, `--ctx 4096`, temperature 0,
HTTP `/v1/chat/completions`):

| Precision | Loops | Decode | Prefill (3,655-token prompt) | `BurstEdit` (`"prediction"`, K=2) |
| :--- | ---: | ---: | ---: | ---: |
| `bf16` (startup `2.1 s`) | 1 / 2 / 4 | `13.6` / `9.3` / `6.5 tok/s` | `673` / `476` / `290 tok/s` (`5.4` / `7.7` / `12.6 s`) | `47.1 tok/s` |
| `--quant q8_0` (startup `4.2 s`) | 1 / 2 / 4 | `22.8` / `16.3` / `11.0 tok/s` | `801` / `543` / `331 tok/s` (`4.6` / `6.7` / `11.1 s`) | `68.9 tok/s` |
| `--quant q4_1` | 1 / 2 / 4 | `35.1` / `25.6` / `16.5 tok/s` | `861` / `571` / `353 tok/s` (`4.3` / `6.4` / `10.4 s`) | `78.4 tok/s` |

Against NVIDIA's llama.cpp fork on Vulkan (same machine, 900-token fixture prompt, 128 streamed tokens,
`tools/dory2_reference/bench.py`, three runs per cell, spread under 1%): lunatic-local prefills
**`3.2–3.3×` faster** (`785` / `535` / `328` vs `238` / `164` / `102 tok/s` at 1 / 2 / 4 loops — also
`~1.5×` faster than the 16 GB Apple M4 recipe above) and decodes **`1.37–1.38×` faster** (`13.3` / `9.4`
/ `5.9` vs `9.7` / `6.8` / `4.3 tok/s`); a 128-token request at 2 loops takes `15.2 s` against `24.1 s`.

`num_loops` is set per request (top-level or `vllm_xargs.num_loops`, 1-4; out of range is HTTP 400).
A second turn on the same conversation reuses the prefix (`cached_tokens=3658`, `1.3 s`).

Correctness: the Vulkan engine reproduces NVIDIA's llama.cpp fixtures (`tests/fixtures/dory2_llama_parity.json`)
`576/576` teacher-forced tokens at 1-4 loops with a worst |logprob| error of `0.019`, the same order as
the f32 CPU reference's; run `DORY2_GGUF=<gguf> cargo test --release --locked -p model --test dory2_real dory2_gpu_matches_llama -- --ignored --nocapture`.
`DORY2_NO_WMMA=1` selects the scalar f32 prefill GEMM (`1.1 TFLOPS`) for A/B. Multi-token batches submit
in pieces of 128 GPU commands (`DORY2_SUBMIT_ITEMS=<n|0>` overrides) to stay well below the amdgpu
`lockup_timeout` default of 2000 ms.

### Linux: Intel Arc Xe2 / Xe3 (Vulkan, `intel-arc`)

The same BF16 GGUF and server flags run on Intel Arc integrated GPUs through the ANV (Mesa) Vulkan
driver. Non-matrix ops and `M = 1` decode use 32-lane subgroups (`subgroupSizeControl`), while
batched prefill (`OP 13`, `DORY2_XMX`) dispatches native **8×16×16 F16 Intel XMX** cooperative-matrix
pipelines over 16-lane (`SIMD16`) subgroups (`BM=64, BN=128, WG=256` with `RM=2, CN=2`, hardware
`ColumnMajor` loads on `[K, M]` transposed `ffn_down` with zero extra VRAM, and shuffle-free
32-bit `packHalf2x16` epilogues; `W_TRANS=0 && BN=8` reuses the 32-lane streaming K-major batched
GEMV for `BurstEdit` verify, and `DORY2_NO_XMX=1` forces the scalar f32 fallback for A/B).
`variant()` returns `(spv, local_size, subgroup_size)` directly so the `SIMD16` XMX and `SIMD32`
pipelines never disagree. Measured on a Framework Laptop 13 Pro (Intel Core Ultra X7 358H, Arc B390,
30.9 GiB LPDDR5x, ANV Vulkan 1.4, `--ctx 4096`, temperature 0, HTTP `/v1/chat/completions`,
900-token fixture prompt, 128 streamed tokens, `tools/dory2_reference/bench.py`, three runs per cell):

| Precision (`--ctx 4096` memory) | Loops (`num_loops`) | Prefill (`900`-tok prompt) | Decode | 900-tok TTFT | `BurstEdit` (`"prediction"`, K=2) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bf16` (`8.31 GiB`) | 1 / 2 / 4 | **`1,181` / `837` / `519 tok/s`** *(9.6–10.3× scalar)* | **`19.0` / `13.3` / `8.3 tok/s`** | `0.76` / `1.08` / `1.73 s` | **`55.2 tok/s`** |
| `--quant q8_0` (`4.47 GiB`) | 1 / 2 / 4 | **`1,222` / `842` / `518 tok/s`** | **`30.4` / `21.2` / `13.3 tok/s`** | `0.74` / `1.07` / `1.74 s` | **`72.3 tok/s`** |
| `--quant q4_1` (`3.19 GiB`) | 1 / 2 / 4 | **`1,269` / `876` / `539 tok/s`** | **`43.0` / `30.8` / `19.6 tok/s`** | `0.71` / `1.03` / `1.67 s` | **`91.1 tok/s`** |

XMX prefill is **`9.6–10.3×` faster** than the scalar f32 fallback (`115` / `87.5` / `50.4 tok/s` at
1 / 2 / 4 loops on `bf16`), and beats both the Radeon 890M (`785` / `535` / `328 tok/s` `bf16`) and
the 16 GB Apple M4 (`525` / `360` / `221 tok/s` `bf16`) across every precision and loop count, while
also leading on `M = 1` decode and `BurstEdit`. The llama.cpp comparison in the AMD section was not
run here: NVIDIA's `llama.cpp` fork is not available on this machine and stock `llama.cpp` does not
load the `dory2` architecture.

Correctness on the real checkpoint (`NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`, 8.31 GiB at 4K
context): the Vulkan engine with XMX prefill reproduces NVIDIA's llama.cpp fixtures
(`tests/fixtures/dory2_llama_parity.json`) **`576/576` teacher-forced tokens exact at 1–4 loops**
(`12 × 48`, worst `|logprob|` error vs CPU `0.00441`, vs fixture `0.02259`). Run
`DORY2_GGUF=<gguf> cargo test --release --locked -p model --test dory2_real dory2_gpu_matches_llama -- --ignored --nocapture`
and `cargo test --release --locked -p model --test dory2_gpu` (`33/33`). Segmented
`eval_logits_batch` (`/v1/systemone` multi-question batching, `sc.segs` + read-only GDP state) runs on
Arc through the shared Vulkan shader: a 3,661-token shared state with 8 `noul`/`choice`/`score`
questions at `--ctx 4096`, 2 loops, warm Q=8 **`541–584 ms`** vs `1,272 ms` forced-sequential
(`2.2–2.4×`; 8 warm single-question requests sum to `1,293 ms`, `132–188 ms` each), probabilities
match to `1e-6`.
