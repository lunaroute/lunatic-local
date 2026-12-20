# `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`) on `1× NVIDIA RTX PRO 6000` (`sm_120a`, 96 GB GDDR7) — Silicon Benchmark & Parity Report

## 1. Hardware & Software Environment

- **GPU**: `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`sm_120a`, `188` SMs, `97,887 MiB` GDDR7 @ `1,792 GB/s` peak, `600 W` TDP)
- **Driver / Toolkit**: NVIDIA Driver `595.91.07` (CUDA `13.2`), `nvcc 13.1.115` (`V13.1.115`), Ubuntu `24.04` (`x86_64`)
- **Checkpoint**: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`58.94 GiB` on disk across `consolidated-00001..00004.safetensors`, `60,861` tensors, `params.json`, `tekken.json` v15 `262,144` vocab; `95.2B` total / `6.7B` active parameters; `72` sublayers folded into `40` hybrid blocks: `32` 3-Householder `GDP` + `8` `DSA` `fp8_ds_mla` Sparse-MQA, `4` Dense `ClampedReLU2` FFNs + `28` `512`-expert `top-10` Latent `MXFP4` `ShortcutMoE`s + built-in depth-3 `mtp_layers.0`)
- **Binary Invariants (`ldd target/release/lunatic-local`)**: Links **only** `libc.so.6`, `libm.so.6`, `libgcc_s.so.1` (`dlopen("libcuda.so.1")` at runtime; **zero** `cuBLAS`, **zero** `NCCL`, **zero** `libcudart`).

---

## 2. Head-to-Head vs Mistral's Official `Mistral5-NemoChonk-Preview` vLLM Fork

| Engine | Startup (`60,861` tensors) | GPU Weights Footprint | `1M` (`1,048,576`) Context on `1× 96 GB` | `pp4096` Prefill | Plain `M=1` Decode | Speculative `MTP` Decode | HTTP Reasoning (`[THINK]`) | HTTP `BurstEdit` (`"prediction"`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Mistral `Mistral5-NemoChonk-Preview` (`vllm 0.1.dev1+g16916ca8d`)** | **Fails at init** | — | — | — | — | — | — | — |
| **`lunatic-local` (`NemoChonkCuda`, `sm_120a`)** | **`4.18 s`** | **`51.93 GiB`** (`50.26 GiB` `--no-draft`) | **Yes (`60.91 / 94.97 GiB` VRAM, `49.5 ms` hit TTFT, `167.0 tok/s` @ `1M` active tok!)** | **`4,930.9 tok/s`** (`830.5 ms`) | **`178.7 tok/s`** (`5.59 ms/tok`) | **`238.1 tok/s`** (`100%` SHA-256 `M=1` parity) | **`247.5 tok/s`** (`answer="25"`) | **`407.5 tok/s`** (`296.8 ms` / 121 tok) |

### Why Mistral's vLLM Fork Crashes on `RTX PRO 6000` (`sm_120a`)
Running Mistral's official command (`vllm serve ... --tokenizer-mode mistral --config-format mistral --load-format mistral --speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'`) on `RTX PRO 6000` (`sm_120a`) terminates during engine initialization with:
```text
File "vllm/models/mistral/mistral_large5/nvidia/mxfp4_routed_experts.py", line 184, in __init__
    raise NotImplementedError(f"ML5 MXFP4 CuTe experts: {reason}")
NotImplementedError: ML5 MXFP4 CuTe experts: kernel does not support current device cuda
```
`MistralMxfp4Mxfp8BF16MoEMethod` hard-codes `FlashInferCuteDSLMxfp4Experts` (`SM100`/`SM103` `tcgen05` datacenter `B200`/`B300` only) and explicitly rejects all other MoE backends on Blackwell workstation/consumer `sm_120a` GPUs. `lunatic-local` provides native `sm_120a` support directly from Mistral's unconverted `consolidated-*.safetensors` + `params.json` + `tekken.json` directory.

---

## 3. Optimization Progression & `MTP` Depth Scaling on `RTX PRO 6000` (`tg256`, Greedy `T = 0`)

| Pass / Mode | `pp4096` (`tok/s`) | `tg256` (`tok/s`) | Draft (`ms/rnd`) | Verify (`ms/rnd`) | Accepted (`tok/verify`) | `256`-Token SHA-256 Parity vs Plain `M=1` |
|---|---:|---:|---:|---:|---:|---|
| Baseline v0 (`BF16` GDP/LM-head, `64 B` half-sector MoE, eager `M=4` MTP) | `2,515.1` | `142.1` | `3.65` | `9.89` | `1.92` (`tg128`) | `100%` exact (`b8143f8395761ec6...`) |
| Baseline v0 Plain `M=1` (`--no-draft`) | `2,515.1` | `126.2` | `0.00` | `7.92` | `1.00` | Reference (`b8143f8395761ec6...`) |
| **Final Plain `M=1` (`--no-draft`)** (`1×32` `MXFP8` GDP/LM-head + `128 B` `uint4` MoE + 4-way V-sliced GDP + 4-warp DSA) | **`4,221.3`** | **`171.3`** | `0.00` | **`5.84`** | `1.00` | Reference (`f9c175ed7069bf1c...`) |
| **Final `MTP` Depth 1 (`--n-draft 1`, `M=2` CUDA Graph)** | `4,105.0` | **`228.6`** | **`0.36`** | **`6.44`** | `1.55` | **`100%` exact (`f9c175ed7069bf1c...`)** |
| **Final `MTP` Depth 2 (`--n-draft 2`, `M=3` CUDA Graph)** | `4,105.0` | **`228.7`** | **`0.70`** | **`6.94`** | `1.74` | **`100%` exact (`f9c175ed7069bf1c...`)** |
| **Final `MTP` Depth 3 (`--n-draft 3`, `M=4` CUDA Graph)** | `4,105.0` | **`211.4`** | **`1.04`** | **`7.51`** | `1.80` | **`100%` exact (`f9c175ed7069bf1c...`)** |
| **Final Silicon-Edge Plain `M=1` (`--no-draft`)** (`8`-slice prepped GDP + `16×64` prequant MoE + `16`-head `tc16` MQA + `u16` `QMMA` indexer) | **`4,930.9`** | **`178.7`** | `0.00` | **`5.59`** | `1.00` | Reference (`ed2034ae44d3554c...`) |
| **Final Silicon-Edge `MTP` Adaptive (`default`, `K ∈ {1,2,3}` EMA)** | **`4,822.6`** | **`238.1`–`258.8`** | **`0.52`** | **`6.48`** | `1.66`–`2.08` | **`100%` exact (`ed2034ae44d3554c...`)** |

### Silicon Bandwidth Efficiency Analysis
- At `M = 1` (`5.84 ms/tok`), active bytes streamed per token are `1.74 GiB` (`32` GDP `MXFP8`) + `0.14 GiB` (`GDP` `wo`) + `0.22 GiB` (`8` DSA `MXFP8`) + `0.30 GiB` (`4` Dense `MXFP8`) + `0.89 GiB` (`28 × 10` `MXFP4` routed experts) + `0.93 GiB` (`28` shared experts + router/latent projections) + `0.75 GiB` (`MXFP8` `output.weight`) = **`4.97 GiB` (`5.34 GB`)**, sustaining **`914 GB/s` end-to-end across 40 dual-stream blocks** (including norms, recurrences, radix top-2048 indexers, and barriers).
- Incremental `M = 1 -> M = 2 -> M = 3` MoE weight streaming (`+0.87 GiB` per additional verified token across `512` experts) costs only **`+0.60 ms`** (`M = 1 -> 2`) and **`+0.50 ms`** (`M = 2 -> 3`), corresponding to **`1,560–1,740 GB/s` (`87%–97%` of `RTX PRO 6000`'s `1,792 GB/s` physical GDDR7 ceiling)** thanks to `8 × uint4` (`128`-byte full-sector) loads and `8 KiB` shared-memory `100%` SM warp occupancy.

---

## 4. Cold vs Prefix-Hit Multi-Turn Long Agentic Context (`16K` – `128K`) & Full `1M` Context

### 4.1 Long-Context Architecture Optimizations
1. **`NemoPrefixRing` (`16`-Slot GPU-Resident `DtoD` `GDP` Checkpoint Ring + Automatic `[/THINK]` Mid-Turn Speculative Checkpoint)**:
   - Tracks `active_tokens` and `dsa_lineage` across both prefill and generated assistant turns. Append-only multi-turn agentic tool loops resume in-place in **`0.00 ms`** (`15 us` `DtoD` on branch/retry snapback, zero PCIe host copies), saving coarse `prompt.len() / 8` checkpoints, a `prompt.len() - 256` tail-anchor right before the active user turn, prompt-end, **automatic mid-batch `[/THINK]` (`token == 35`) speculative checkpoints** (so OpenAI/Anthropic tool-calling turns that insert synthetic `tool_call_id`s right after `[/THINK]` still cache **100% of `prompt + [THINK]...[/THINK]`**!), and post-generation turn-end checkpoints (`452 MiB` total VRAM across 16 ring slots).
2. **`16`-Head Fused `HMMA.16816.F32.BF16` Tensor-Core `DSA` Sparse-MQA (`nc_dsa_sparse_mqa_tc16`)**:
   - Exploits `NemoChonk`'s `16`-query-head × `1`-KV-head MQA geometry (`M_mma = 16`) so a single CTA processes all `16` query heads simultaneously on Blackwell Tensor Cores (`num_splits = 16` on `> 2K` decode, `num_splits = 1` on prefill), streaming each selected `528`-byte `fp8_ds_mla` KV row from GDDR7/L2 **once instead of `16×`** (`100%` lossless `E4M3 * pow2_scale -> BF16` dequantization) — boosting `128K` decode by **`+79.4%`** over scalar MQA on the same GPU (`110.1 -> 197.5 tok/s` even at `300W` power cap!).
3. **`8`-Slice Parallel-Prepped Pure-FMA `GDP` (`nc_gdp_prep_tokens` + `nc_gdp_h3_recur_s8`), Pre-Quantized `16×64` `QMMA` Prefill MoE (`nc_moe_quant_act_mxfp8`), Single-Pass Register-Cached `WideResidual`, & On-GPU `.qscale_weight` `MXFP8` Loader (`nc_bf16_qscale_to_mxfp8`)**:
   - Parallelizes `GDP` `L2`-norm / `expf` / `softplus` prep across all SMs and widens `GDP` recurrence to `8` V-slices (`192` CTAs across 188 SMs, cutting registers from `168 -> 105`), pre-quantizes prefill MoE activations once (`16×64` `QMMA.SF.16832` tiles, eliminating `128×` redundant per-tile quantization), caches `WideResidual` stream mixes in registers (`0` stack frame), and converts `.qscale_weight` matrices directly on GPU (`10.24 s` load).
4. **All-`M` (`M >= 1` Decode + Prefill) `128`-Key `QMMA.SF.16832` `u16` `DSA` Indexer (`nc_dsa_indexer_scores_tc_u16`), `32×`-Smaller Strip-Mined `1M` Score Buffer (`256 MiB` vs `8.00 GiB`), & Zero-Overflow Contiguous `64`-SM `u16` Parallel `Top-2048` (`nc_dsa_topk_par_u16_*`)**:
   - Registers `sm_q` once across `128` cached keys (`4 × 32`-key subtiles) on FP8 Tensor Cores for **both `M = 1..4` decode and prefill** (eliminating stride-`132` GDDR7 sector thrashing and sharing `138.4 MiB` of `idx_cache` once across all `1..4` MTP verify tokens), stores `BF16`-ordered `uint16_t` (`ord16`) scores in `128`-token strips (freeing **`7.75 GiB`** of VRAM at `--ctx 1048576`), and runs contiguous `uint4`-vectorized 64-SM parallel Top-2048 with zero-overflow 64-SM tie ranking — speeding up **`1M`-token active decode by `2.87×`** (`58.1 -> 167.0 tok/s`) and **`1M`-token warm append TTFT by `3.89×`** (`192.5 -> 49.5 ms`) on the same GPU!

### 4.2 Direct CLI Multi-Turn Agentic Benchmark (`perf_nemochonk --agentic-bench`, `1× RTX PRO 6000 Workstation Edition`, `600W`)

| Context | Cold Turn 1 TTFT (`ms` / Prefill `tok/s`) | Warm Append-Hit Turn 2 (`cached %` / TTFT `ms` / Speedup) | Warm Subagent Branch-Hit Turn 3 (`cached %` / TTFT `ms` / Speedup) | Long-Context Agentic Decode (`tok/s`) |
|---:|---:|---:|---:|---:|
| **`16K` (`16,384`)** | `3,563.0 ms` (`4,598.4 tok/s`) | **`99.5%` (`16,511`) / `47.0 ms` (`75.9×`)** | **`98.5%` (`16,128`) / `78.3 ms` (`45.5×`)** | **`217.0 – 221.4 tok/s`** |
| **`32K` (`32,768`)** | `7,194.1 ms` (`4,554.8 tok/s`) | **`99.8%` (`32,895`) / `49.6 ms` (`145.0×`)** | **`99.3%` (`32,512`) / `86.1 ms` (`83.6×`)** | **`208.2 – 258.8 tok/s`** |
| **`64K` (`65,536`)** | `15,645.7 ms` (`4,188.8 tok/s`) | **`99.9%` (`65,663`) / `51.9 ms` (`301.6×`)** | **`99.6%` (`65,280`) / `95.5 ms` (`163.8×`)** | **`195.9 – 213.7 tok/s`** |
| **`128K` (`131,072`)** | `33,553.0 ms` (`3,906.4 tok/s`) | **`99.9%` (`131,199`) / `53.1 ms` (`631.7×`)** | **`99.8%` (`130,816`) / `101.5 ms` (`330.6×`)** | **`202.4 – 212.3 tok/s`** |

### 4.2b Maximum Active Context Scaling (`128K -> 256K -> 512K -> 1,048,576` [`1M`], `60.91 / 94.97 GiB` Total VRAM)

| Active Context (`--maxctx-bench`) | Total GPU VRAM (`ctx = 1,048,576`) | Warm Append-Hit TTFT (`delta = 29 tok`) | Active-Context `MTP` Decode (`tok/s`) | Same-Card Speedup vs Scalar Indexer |
|---:|---:|---:|---:|---:|
| **`128K` (`131,101` active tok)** | `60.91 / 94.97 GiB` | **`41.9 ms` (`99.978%` hit)** | **`250.6 tok/s`** (`2.08 tok/verify`) | — |
| **`256K` (`262,173` active tok)** | `60.91 / 94.97 GiB` | **`44.0 ms` (`99.989%` hit)** | **`227.0 tok/s`** (`1.97 tok/verify`) | — |
| **`512K` (`524,317` active tok)** | `60.91 / 94.97 GiB` | **`48.4 ms` (`99.994%` hit)** | **`219.5 tok/s`** (`2.07 tok/verify`) | **`2.70×` TTFT / `2.15×` decode** (`vs 130.7 ms / 102.3 tok/s`) |
| **`1M` (`1,048,432..1,048,560` active tok)** | **`60.91 / 94.97 GiB` (`34.06 GiB` free!)** | **`49.5 ms` (`99.997%` hit)** | **`167.0 tok/s`** (`1.73 tok/verify`) | **`3.89×` TTFT / `2.87×` decode** (`vs 192.5 ms / 58.1 tok/s`) |

### 4.3 Live HTTP SSE `64K` (`62,645`-Token) Multi-Turn Agentic Tool-Calling Session (`lunatic-local serve`)

- **Turn 1 (Cold `62,645`-token Rust repo + tool declarations)**: SSE TTFT **`17,150.6 ms`** (`3,652.6 tok/s`), **`180.5 tok/s`** generation (`675` `[THINK]...[/THINK]` reasoning tokens + native tool call `run_cargo_test({"package":"distributed","test_filter":"shard_42"})`).
- **Turn 2 (Warm `[TOOL_RESULTS]` continuation with synthetic OpenAI `tool_call_id`, `63,435` tokens, `cached_tokens: 63,320` [`99.82%` — `+675` `[THINK]...[/THINK]` tokens cached via automatic mid-batch `[/THINK]` checkpoint!])**: SSE TTFT **`193.8 ms` (`88.5×` faster TTFT)** including full HTTP JSON + `63.4K` Tekken re-tokenization, **`184.6 tok/s`** decode.
- **Turn 3 (Warm parallel subagent branch on shared `62.6K` repo, `62,644` tokens, `cached_tokens: 62,389` [`99.59%`])**: SSE TTFT **`155.9 – 223.2 ms` (`76.8× – 120.9×` faster TTFT)**, **`222.4 – 254.1 tok/s`** SSE decode at `62.6K` context.

### 4.4 `128K` & `256K` Needle-in-a-Haystack, Full `1M` Active Context Window, and All 9 HTTP Surfaces

- **`256K` (`262,144`-token) Cold Needle-in-a-Haystack (`perf_nemochonk --niah 262144`)**:
  - `pass=true | needle_pos=131,070 | prefill=72.32s (3,624.7 tok/s) | total=72.37s | vram=56.06/94.97 GiB | answer="LUNA-7391-BLACKWELL"`
- **`128K` (`131,072`-token) Cold Needle-in-a-Haystack (`perf_nemochonk --niah 131072`)**:
  - `pass=true | needle_pos=65,534 | prefill=33.55s–36.47s (3,593.9–3,906.4 tok/s) | answer="LUNA-7391-BLACKWELL"`
- **Full `1M` (`1,048,576`-token) Active Context Window (`perf_nemochonk --maxctx-bench 131072,262144,524288,1048576`)**:
  - Loads in **`4.20 s`**, occupies **`60.91 / 94.97 GiB` VRAM** (`34.06 GiB` free headroom!), achieves **`49.5 ms` warm append-hit TTFT**, and sustains **`167.0 tok/s` speculative MTP decode at `1,048,432..1,048,560` active tokens** (`219.5 tok/s` at `512K`, `227.0 tok/s` at `256K`, `250.6 tok/s` at `128K`).
- **End-to-End HTTP Endpoints (`lunatic-local serve --ctx 131072`)**:
  - `GET /v1/models`: `200 OK` (`max_model_len: 131072`, `surfaces: ["chat", "decisions", "systemone"]`)
  - `POST /v1/chat/completions` (Cold Rust code, `reasoning_effort: "none"`): **`218.4 tok/s`** (`cached_tokens: 42`)
  - `POST /v1/chat/completions` (`"prediction"` `BurstEdit` refactor): **`407.5 tok/s`** (`121` tokens in `296.8 ms`)
  - `POST /v1/chat/completions` (`reasoning_effort: "high"`, primes `< 100`): **`247.5 tok/s`**, clean `[THINK]...[/THINK]` separation into `reasoning_content`, exact answer `"25"`
  - `POST /v1/chat/completions` (Native Tekken v15 Tool Calling): `finish_reason: "tool_calls"`, `name: "get_weather"`, `arguments: "{\"city\":\"Paris\"}"`
  - `POST /v1/messages` (Anthropic Messages): separated `thinking` + `text` blocks (`"Mars is known as the Red Planet."`)
  - `POST /v1/responses` (OpenAI Responses): `output_text: "Paris"`
  - `POST /v1/systemone`: `is_duplicate.noul = 0.999989`, `owner.choice = "billing"` (`confidence = 1.0`), `urgency.score = 1.999883` (`High = 0.999914`)
  - `POST /v1/decisions`: `can_merge.probability = 0.999999`, `action.choice = "merge"` (`confidence = 0.999997`, `cached_tokens = 152`)

---

## 5. Compiler & Sanitizer Audit (`sm_120a`)

- **`nvcc -arch=sm_120a -Xptxas=-v` (`crates/cuda/cu/nemochonk_ops.cu`)**:
  - **All 38 entry kernels**: **`0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads`** (`nc_moe_mxfp4_decode`: `40` regs, `8,192 B` smem [`12` CTAs/SM `100%` occupancy]; `nc_moe_mxfp4_grouped_tc` [`16×64`]: `48` regs, `592 B` smem; `nc_dsa_sparse_mqa_tc16` [`HMMA.16816.F32.BF16`]: `128` regs, `46,592 B` smem; `nc_dsa_indexer_scores_tc_u16` [`128`-key `QMMA`]: `56` regs, `6,336 B` smem; `nc_dsa_topk_par_u16_hist`/`pick`/`emit`/`ties`: `40`/`38`/`34`/`36` regs; `nc_gdp_h3_recur_s8`: `105` regs, `512 B` smem; `nc_wide_write_read_rmsnorm`: `64` regs, `96 B` smem).
- **`compute-sanitizer` on `RTX PRO 6000` (`sm_120a`, including Blackwell `PDL`)**:
  - `--tool memcheck`: **`ERROR SUMMARY: 0 errors`** (`nemochonk_kernels` `9/9` & `nemochonk_parity` `4/4`)
  - `--tool racecheck`: **`RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)`** (`nemochonk_kernels` `9/9` & `nemochonk_parity` `4/4`)
