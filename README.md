# lunatic-local

**lunatic-local** is a custom Rust local LLM inference engine and OpenAI/Anthropic-compatible
HTTP server designed to cover core local inference needs across modern consumer GPUs and
unified-memory APUs — saturating device memory bandwidth on decode with faithful quantized
kernels, native speculative decoding, and zero-bloat serving.

## Hardware Targets

| Platform | Backend | Status |
|---|---|---|
| **NVIDIA Blackwell** (RTX 5090, `sm_120a`, 32 GB GDDR7) | CUDA (native FP4/FP8 MMA + CUDA Graphs) | **Supported** (tuned & benchmarked) |
| **AMD RDNA 3.5 APUs** (Radeon 890M `gfx1150` / Strix Halo `gfx1151`, UMA) | Vulkan compute (`RADV`, INT8/FP16 WMMA + ACE) | **Supported** (tuned & benchmarked) |
| **Intel Panther Lake** (Arc B390 / Xe3 iGPU, UMA) | Vulkan compute | **Supported** (tuned & benchmarked) |
| **AMD discrete GPUs** (RDNA 3 / RDNA 4) | Vulkan compute (`RADV`) | **Supported** (Wave32 WMMA + Wave64 GEMV) |
| **Apple Silicon (Mac)** | Metal | **Planned** |

## Features

- **GGUF + faithful `.qsc` sidecar relayout:** Loads standard GGUF checkpoints directly and
  builds an aligned `.qsc` sidecar cache once per model (weight values are never altered;
  GGUF remains authoritative).
- **Bandwidth-saturated quantized kernels & hardware WMMA prefill:**
  - Decode/verify `dp4a` kernels for `NVFP4`, `IQ4_XS`, `IQ4_NL`, `IQ3_XXS`/`IQ3_S`, `Q8_0`,
    `Q5_0`, and K-quants (`Q2_K`/`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`), reaching **90.2%** of raw GPU
    DRAM streaming ceiling end-to-end across 1,100+ dispatches/tok on RDNA 3.5.
  - Wave32 `VK_KHR_cooperative_matrix` (`16×16×16` `s8×s8→s32` INT8 WMMA + FP16 WMMA
    FlashAttention-2 prefill) with fused `gate+up→SiTU→Q8` MoE epilogues, dedicated Async
    Compute Engine (`ACE`) queue selection, and automatic portable `dp4a` fallback (`LUNATIC_WMMA=0`).
- **Native lossless speculative decoding:**
  - **Adaptive DSpark** parallel block-diffusion drafter (`dflash` / Markov RNN head) with
    GPU-resident `markov_w1`, online-softmax `p_top1` confidence gating, batched `M=2..8`
    verification, static-grid MoE expert deduplication, and exact conv-state rollback.
  - **Prompt Lookup Decoding (`PLD`):** Exact prompt/output n-gram suffix matcher paired with
    `M<=64` INT8-WMMA burst verification and non-destructive `conv_state` snapshots (`90–127 tok/s`
    lossless single-stream bursts on code edits and JSON updates).
  - **MTP** (Multi-Token Prediction) speculative decoding with batched verification.
- **Multi-slot continuous batching (`--slots N`):** Ragged INT8-WMMA multi-prompt prefill +
    lockstep multi-stream decode up to 53 concurrent GPU KV slots (`203.9 tok/s` aggregate on a
    16-CU laptop iGPU).
- **Drop-in local HTTP server:** Single binary serving OpenAI `/v1/chat/completions`, `/v1/models`
  and Anthropic `/v1/messages` with SSE streaming (`stream_options.include_usage`),
  `reasoning_effort` (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), sampling
  (`temperature`, `top_p`, `top_k`, `min_p`), disconnect cancellation, and automatic architecture
  detection (`inkling2_loop`, `qwen35`).
- **Verified accuracy:** CPU reference oracles, GPU-vs-CPU kernel tests, exact greedy parity
  fixtures, and perplexity/logprob validation against clean upstream `llama.cpp`.

## Quick Start

### Prebuilt Linux Release (`x86_64`, Vulkan + CUDA `sm_120a` in one binary)

Every `v*` git tag builds and publishes `lunatic-local-vX.Y.Z-x86_64-unknown-linux-gnu.tar.gz`
(`glibc >= 2.35`; Vulkan and CUDA are loaded dynamically at runtime via `dlopen`, so no GPU SDK
libraries are required at startup unless used):

```bash
# Tagging a new release (bumps Cargo.toml [workspace.package] version first)
git tag v0.2.0 && git push origin v0.2.0
```

### Build from source

```bash
# Default Vulkan build (Intel/AMD/Linux with glslc)
cargo build --release --bin lunatic-local

# Native NVIDIA Blackwell CUDA build (sm_120a, no glslc/Vulkan required)
CUDA_SM=sm_120a cargo build --release --no-default-features --features cuda --bins
```

### Serve a model

```bash
# NVIDIA RTX 5090 (CUDA sm_120a): loads Thinking Machines' native safetensors + 8-token mtp.safetensors (fast FP8 input/MTP/KV + BF16 Wo default; pass --bf16 --kv-bf16 for strict BF16)
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --port 8080 --ctx 32768

# NVIDIA RTX 5090 @ 512K context (fits full 520K context + 8-token DSpark in 28.81 GiB VRAM!)
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --port 8080 --ctx 524288

# Vulkan (Intel/AMD): first run automatically builds the faithful .qsc sidecar cache if missing
./target/release/lunatic-local serve models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --draft models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --port 8080 --ctx 4096

# Vulkan multi-slot continuous batching (up to 53 concurrent GPU KV slots on 36+ GiB UMA APUs)
./target/release/lunatic-local serve models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --no-draft --slots 48 --port 8080 --ctx 2048
```

### Query the server

```bash
# OpenAI-compatible /v1/chat/completions
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Write a one-line Python factorial function."}],"max_tokens":128,"temperature":0.0}'

# Anthropic-compatible /v1/messages (streaming SSE)
curl -sN http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Explain TLS handshakes briefly."}],"max_tokens":128,"temperature":0.0,"stream":true}'
```

### CLI commands

```
lunatic-local sidecar build <model.gguf> [--align N]
lunatic-local info <model.gguf> [--ctx N] [--slots N]
lunatic-local bench <model.gguf> [--iters N]
lunatic-local serve <model.gguf | ckpt_dir> [--draft <dspark.gguf>] [--no-draft] [--n-draft N] [--slots N] [--bf16] [--kv-bf16] [--kv-fp8] [--chunk N] [--port N] [--ctx N]
```

## Benchmarks (NVIDIA GeForce RTX 5090 — 32 GB GDDR7, `sm_120a` CUDA)

Measured on NVIDIA GeForce RTX 5090 (32 GB GDDR7 @ 1,792 GB/s, CC `12.0` / `sm_120a`, 575W power limit,
driver `595.99.02`, CUDA `13.2`, `ctx = 32,768`) loading Thinking Machines' untouched native
checkpoint (`thinkingmachines/Inkling-2-Mini`: L0–19 `NVFP4` experts + L20–23 `MXFP8` experts + `BF16`
dense + native 8-token `mtp.safetensors` DSpark) against clean upstream `llama.cpp` `a1973da`
(`2026-12-01`, `-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`, `BLACKWELL_NATIVE_FP4=1`, `USE_GRAPHS=1`)
on `ggml-org/Inkling-2-Mini-GGUF:NVFP4` (`Inkling-2-Mini-NVFP4.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`).

| Engine / mode | `pp512` (t/s) | `pp4096` (t/s) | `tg128` (t/s) | `tg512` code HTTP (t/s) | PPL (`README.md`) | VRAM (`ctx=32K`) |
|---|---:|---:|---:|---:|---:|---:|
| **`lunatic-local` CUDA + DSpark (`bs=8`, fast FP8 default, `BF16` `W_o`)** | **12,999.8** | **18,579.9** | **459.03** *(2.18 ms/tok; ~502 retail)* | **410.80+** | **3.40** *(3.5824 vs 3.5898 BF16)* | **21.49 GiB** |
| **`lunatic-local` CUDA + DSpark (`bs=8`, `--bf16 --kv-bf16`)** | 10,686.7 | 12,355.0 | 361.27 *(2.77 ms/tok)* | 410.80 *(1.246 s E2E)* | 3.4053 | 23.14 GiB |
| **`lunatic-local` CUDA plain (`m=1`, `--no-draft`)** | **12,999.8** | **18,579.9** | **158.53** *(139.22 BF16)* | — | **3.40** | **20.79 GiB** |
| `llama.cpp` `a1973da` CUDA + DSpark (`llama-server`, `n_max=3`) | 7,405.3 | 6,070.3 | 173.68 *(163.99 wall)* | 213.24 *(217.28 dec)* | 3.5431 ± 0.2009 | 19.54 GiB |
| `llama.cpp` `a1973da` CUDA + DSpark (`llama-server`, `n_max=7`) | 7,405.3 | 6,070.3 | 142.34 *(136.19 wall)* | 193.87 *(197.18 dec)* | 3.5431 ± 0.2009 | 19.55 GiB |
| `llama.cpp` `a1973da` CUDA plain (`llama-bench -ngl 99 -fa 1`) | 7,405.3 | 6,070.3 | 128.82 | 129.21 | 3.5431 ± 0.2009 | ~19.0 GiB |

Key RTX 5090 highlights vs latest `llama.cpp` CUDA (`sm_120`):
- **`2.64×` faster `tg128` decode** (`459.0` vs `173.7 tok/s`; `+27.5%` over `v0.1.0` on the same GPU) with load-time MMA-swizzled MoE weights/scales, Programmatic Dependent Launch (`PDL`), fused single-graph `propose + verify`, async graphed ShortConv/MTP commit, and coalesced `cp.async` `W8A16` projections (`W_o` kept in `BF16`).
- **`+75.5%` faster `pp512` (`13,000 tok/s`) and `3.06×` faster `pp4096` (`18,580` vs `6,070 tok/s`)** via `1,015 TFLOP/s` `QMMA.SF.16832` FP8 input GEMMs, 64-token shared-memory staged + MMA-repacked `OMMA.SF.16864` / `QMMA.SF.16832` MoE, and 12-warp `3:1` GQA shared-KV FlashAttention-2.
- **Lower perplexity (`3.4053` vs `3.5431`)** across the `pos = 0..1400` SWA-1024 wrap (`3.1223` post-1024) by running Thinking Machines' untouched `MXFP8` L20–23 experts and `BF16` dense weights directly without GGUF `Q8_0` re-quantization.

### 512K Long-Context (`FP8 E4M3` Global KV, `--ctx 524288`) on Single 32 GB RTX 5090

By default (`--kv-bf16` to opt out; `--ctx > 196608` also auto-clamps default `chunk` to `1024`), `lunatic-local` stores the 8 global LLM visits' clipped K (`16× K`) and RMS-normed V (`32× V`) in hardware `FP8 E4M3` (`20 KiB/tok` total incl. MTP, zero saturation) and switches global prefill attention past 16,384 keys to double-buffered 64-key `QMMA.SF.16832` FP8 Tensor Cores:

| Context Depth | Engine / Mode | NIAH (`739184` @ 25% depth) | Tail Prefill (t/s) | Decode + DSpark (t/s) | Plain Decode (t/s) | VRAM (`cuMemGetInfo`) |
|---:|---|:---:|---:|---:|---:|---:|
| **128K** (`131,072` tok) | **`lunatic-local` CUDA (`--ctx 135168`, default `kv_fp8` + `FP8` FA2)** | **PASS** *(exact)* | **9,894.7** *(**12,826.3** avg, 10.22s)* | **244.79** *(61.3% acc)* | 81.24 | **23.44 GiB** |
| **128K** (`128,000` tok) | `llama.cpp` `9452452` CUDA (`-ctk q8_0 -ctv q8_0`) | — | 1,315.5 | — | 93.56 | ~23.5 GiB |
| **512K** (`520,000` tok) | **`lunatic-local` CUDA (`--ctx 524288`, default `kv_fp8` + `FP8` FA2)** | **PASS** *(exact)* | **4,133.2** *(**6,279.7** avg, 82.81s)* | **126.02** *(54.9% acc)* | 43.22 | **28.81 GiB** |
| **512K** (`520,000` tok) | `llama.cpp` `9452452` CUDA (`-ctk q8_0 -ctv q8_0`) | — | 323.3 | *OOM (`+2.58 GiB`)* | 52.70 | ~30.5 GiB *(plain)* |

At **520,000 tokens** on a single 32 GB RTX 5090, `llama.cpp` + DSpark runs out of VRAM while `lunatic-local` fits the full model + 8-token DSpark in **`28.81 GiB`**, prefills **`12.8×` faster** (`4,133.2` tail / `6,279.7` avg vs `323.3 tok/s` via `12`-warp `3:1` GQA `KT=64` `QMMA.SF.16832` FP8 FlashAttention), and decodes **`2.39×` faster** (`126.02` vs `52.70 tok/s`).

## Benchmarks (AMD RDNA 3.5 — Radeon 890M `gfx1150`, RADV Vulkan)

Measured on **AMD Ryzen AI 9 HX 370 w/ Radeon 890M** (`gfx1150`, RDNA 3.5, 16 CUs, DDR5-5600 =
`89.6 GB/s` pin ceiling / `81.6 GB/s` GPU pure-read ceiling, `36.29 GiB` `DEVICE_LOCAL|HOST_VISIBLE`
+ `18.14 GiB` GTT, Mesa `RADV STRIX1` Vulkan `1.4.363`) running `Inkling-2-Mini-UD-IQ4_XS.gguf`
(`15.73 GB`, `3.762 GB` active weights/tok) + `dspark-Inkling-2-Mini-Q8_0.gguf` (`481 MiB`) against
clean upstream `llama.cpp` `e339c7d` built natively for **both ROCm/HIP (`gfx1150`) and Vulkan** on
the same 6-prompt `bench.py` panel (`temp=0`, `max_tokens=512`, `17*19=323` exact math gate).

> **Strix Halo (`gfx1151`, Radeon 8060S, 40 CUs, `230 GB/s`) scaling note:** Radeon 890M has
> `2.819×` lower pure-read memory bandwidth and `2.50×` fewer CUs than Strix Halo. On the identical
> 6-prompt panel where `AMD loom 0.3.0 r8` scores `61.24 tok/s` on Strix Halo, `lunatic-local`'s
> `23.62–24.56 tok/s` on Radeon 890M corresponds to **`66.6–69.2 tok/s` bandwidth-normalized**
> (`+8.7%` to `+13.0%` higher efficiency per GB/s).

### Single-Stream Decode, Prefill & TTFT (`UD-IQ4_XS`, 100% Lossless)

| Engine / Mode | `ttft_short` | `pp512` (t/s) | `pp2048` (t/s) | `pp4096` (t/s) | Cold `bench.py` Median | Code (`tg128`) | PLD Edit / JSON |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`lunatic-local` Vulkan + Adaptive DSpark + `PLD`** | **264 ms** | **566.1** | **656.9** *(660.2 atomic)* | **633.6** *(646.1 atomic)* | **23.62 – 24.56 t/s** | **29.3 – 35.2 t/s** | **88.7 – 126.9 t/s** |
| **`lunatic-local` Vulkan plain (`M=1`, `--no-draft`)** | **264 ms** | **566.1** | **656.9** | **633.6** | **19.32 – 19.42 t/s** *(90.2% DRAM ceiling)* | 19.42 t/s | — |
| `llama.cpp` `e339c7d` ROCm/HIP (`gfx1150`) + DSpark `d3` | 412 ms | 239.0 | 218.0 | 213.0 | 15.77 t/s | — | — |
| `llama.cpp` `e339c7d` ROCm/HIP (`gfx1150`) plain (`d0`) | 412 ms | 239.0 | 218.0 | 213.0 | 17.07 t/s | 17.07 t/s | — |
| `llama.cpp` `e339c7d` Vulkan (`RADV`) + DSpark `d3` | 495 ms | 239.0 | 232.0 | 227.0 | 13.87 t/s | — | — |
| `llama.cpp` `e339c7d` Vulkan (`RADV`) plain (`d0`) | 495 ms | 239.0 | 232.0 | 227.0 | 16.59 t/s | 16.59 t/s | — |

Key RDNA 3.5 architectural highlights:
- **`3.03×` faster long-prompt prefill (`657–660 tok/s` vs `213–232 tok/s`) and `1.56–1.88×` lower TTFT (`264 ms`)** via Wave32 `16×16×16` `s8×s8→s32` RDNA3 INT8 WMMA (`0x4B400000` magic float-bias FMA + `ds_write_b128` staging + coalesced `sh_c` LDS transpose epilogues), FP16 WMMA FlashAttention-2 (`Br=64, Bc=32`, hardware RNE + post-WMMA `kq_scale`), and fused paired `gate+up→SiTU→Q8` MoE epilogues (eliminating `16.4 GB` of F32 DRAM round-trip at `T=2048` and `151 MB` VRAM).
- **`90.2%` of raw DDR5-5600 GPU DRAM ceiling on `M=1` decode (`73.6 GB/s` across `3.762 GB` active weights in `51.1 ms`)** via dedicated Async Compute Engine (`ACE`, `QueueFamily[1]`) submission, LDS-pinned Q8 activations + 64-bit `uvec2` NVFP4 weight loads, and Wave64-safe 5-step `subgroupShuffleXor` reductions.
- **`+50%` to `+77%` faster cold speculative decode than `llama.cpp` ROCm/Vulkan DSpark** via GPU-resident `markov_w1`, single-submit fused `draft_body + markov`, and calibrated `p_top1` early-stopping, plus **`88.7–126.9 tok/s` 100% lossless single-stream bursts** on code/JSON edits via `PLD` + `M<=64` WMMA verification.

### Multi-Slot Continuous Batching (`--slots N`, Ragged WMMA Prefill + Lockstep Decode)

On a `36.3 GiB` `DEVICE_LOCAL` UMA heap, `lunatic-local` holds up to **53 simultaneous GPU KV slots** at `--ctx 1024..2048` (`40` slots at `--ctx 4096`, `~23 GiB` total VRAM) within Vulkan's `4.00 GiB` `maxStorageBufferRange`:

| Concurrency | Aggregate Decode | End-to-End (incl. Prefill) | Per-Stream Speed | Max TTFT |
|---:|---:|---:|---:|---:|
| **`c = 4`** | **53.5 tok/s** | 50.5 tok/s | **13.4 tok/s** | 419 ms |
| **`c = 8`** | **80.8 tok/s** | 76.3 tok/s | **10.1 tok/s** | 564 ms |
| **`c = 16`** | **99.7 tok/s** | 95.8 tok/s | **6.3 tok/s** | 1.23 s |
| **`c = 32`** | **144.2 tok/s** | 141.0 tok/s | **4.8 tok/s** | 2.04 s |
| **`c = 48`** | **190.6 – 203.9 tok/s** | **187.6 – 203.9 tok/s** | **4.4 tok/s** | 2.95 s |
| **`c = 64`** *(53 active + 11 queued)* | **171.0 tok/s** | 168.4 tok/s | **5.0 tok/s** | 24.6 s *(wave 2)* |

### Vulkan Environment Tuning Knobs

| Variable | Default | Description |
|---|---|---|
| `LUNATIC_WMMA` | `1` *(when supported)* | Set `0` to force portable `dp4a` / scalar prefill shaders instead of `VK_KHR_cooperative_matrix`. |
| `LUNATIC_PLD` | `1` | Prompt Lookup Decoding (`>=10`-tok suffix match + `M<=64` WMMA burst verify; `0` disables). |
| `LUNATIC_ADAPTIVE_DRAFT` | `1` | Confidence-gated DSpark early-stopping (`0` forces fixed `n_draft` depth). |
| `LUNATIC_SLOTS` | `1` *(or `--slots N`)* | Number of concurrent sequence KV/conv slots (`1..64`, auto-capped to `maxStorageBufferRange`). |
| `LUNATIC_ATOMIC_F32` | `0` *(opt-in `1`)* | Set `1` to enable hardware GL2 `atomicAdd` MoE down-projection accumulation in prefill. |
| `LUNATIC_VK_GFX_QUEUE` | `0` | Set `1` to use the Graphics+Compute queue instead of the dedicated Async Compute (`ACE`) queue. |
| `LUNATIC_PREFILL_CHUNK` | `auto` (`2048` on ≥24G WMMA) | Override maximum prefill token chunk size. |

## Benchmarks (Intel Panther Lake — Arc B390 iGPU)

Measured on Core Ultra X7 358H / Arc B390 iGPU (30 GiB unified RAM, ~15.4 GiB GTT addressable,
102 GB/s measured streaming ceiling, Mesa 26.2.5, kernel 7.2.15) against clean upstream
`llama.cpp` Vulkan baselines (`-ngl 99 -fa 1`).

### Inkling 2 Mini (`UD-IQ4_XS`, 26.1B MoE, `inkling2_loop`, 3.77 GB active/tok)

| Engine / mode | `pp512` (t/s) | `tg128` (t/s) | ms/tok (`tg`) | Notes |
|---|---:|---:|---:|---|
| **`lunatic-local` + DSpark (`n_draft=3`, `M=4`)** | **52.54** | **36.82** | **27.16 ms** | **+89.5%** vs `llama.cpp` DSpark, **+126%** vs plain; 80.2% accept (3.41 tok/round), 14.82 GiB GPU |
| **`lunatic-local` + DSpark (`n_draft=2`, `M=3`)** | 44.5 | **34.14** | **29.29 ms** | 86.2% accept (2.72 tok/round), 14.81 GiB GPU |
| **`lunatic-local` plain (`M=1`)** | **52.54** | **23.34** | **42.85 ms** | **+43.5%** vs `llama.cpp` plain; 1,316 dispatches/tok, 86% of 102 GB/s ceiling, 14.43 GiB GPU |
| `llama.cpp` `779b413` Vulkan + DSpark (`-np 1`, `n_max=3`) | 34.2 (short chat) | 19.43 | 51.47 ms | 70.5% accept (3.10 tok/round) |
| `llama.cpp` `779b413` Vulkan plain (`-ngl 99 -fa 1`) | **259.50** | 16.27 | 61.50 ms | 10,468 nodes/tok, 15.25 GiB GPU |
| `llama.cpp` CPU (`-ngl 0 -t 16`) | 46.72 | 7.57 | 132.1 ms | |
| *Arc B390 single-token DRAM ceiling (102 GB/s)* | — | *27.1* | *36.9 ms* | *DSpark pushes 36% past the single-token wall* |

### Qwen3.8-27B (`UD-IQ4_XS`, 27.3B dense/GDN hybrid, `qwen35`, 13.36 GiB active/tok)

| Engine / mode | `tg` (t/s) | vs `llama.cpp` |
|---|---:|---:|
| **`lunatic-local` + MTP (`B=3`)** | **11.2 avg / 13.06 peak** | **+17% avg / +37% peak** vs `llama.cpp` MTP |
| **`lunatic-local` plain** | **6.89** | **+17.2%** vs `llama.cpp` plain |
| `llama.cpp` `b94959a` Vulkan + MTP (`n_max=3`) | 9.56 | baseline |
| `llama.cpp` `b94959a` Vulkan plain (`-ngl 99 -fa 1`) | 5.88 | baseline |

## Accuracy Validation

Validated against clean upstream `llama.cpp` (`779b413` / `b94959a`) and CPU F32 reference oracles:

- **Short greedy fixtures:** 24/24 bit-identical tokens on Inkling 2 Mini (both plain and DSpark)
  and 24/24 bit-identical tokens on Qwen3.8-27B.
- **Long-horizon lossless DSpark parity (5 realistic prompts, ~500 tokens):** 5/5 prompts
  (1,603/1,603 characters) bit-identical between `lunatic-local` plain and DSpark across ~150
  verify/rollback rounds; 4/5 prompts 100% bit-identical to upstream `llama.cpp` (5th diverges
  after 136 identical chars on a near-tie phrasing choice).
- **Perplexity & SWA ring-wrap (`pos = 0..1400`, crossing `pos = 1024` SWA + `tau` boundary):**
  - `lunatic-local` PPL: **`3.5164`** overall (`3.6214` for `pos < 1024`, `3.2450` for `pos >= 1024`)
    vs upstream `llama.cpp` `3.4534 ± 0.2285` (~0.018 nats/tok, expected int8-activation dp4a floor).
  - Top-5 logprobs at `pos = 511`: 5/5 exact token rank match (`Δlogp = 0.0001` on top-1).
  - Top-5 logprobs at `pos = 1399` (post-SWA wrap): top-3 exact token rank match (`Δlogp = 0.03–0.09`).

## Workspace Structure

```
crates/
  cuda/       Native sm_120a Blackwell CUDA runtime, NVFP4/MXFP8 MMA kernels, safetensors loader, InklingCuda + 8-token MtpCuda
  gguf/       Zero-copy GGUF parser and metadata/tensor reader
  quant/      De/quantization tables, dp4a reference GEMV, canonical layouts
  sidecar/    Aligned .qsc weight-relayout cache builder & mmap loader
  vk/         Vulkan device/buffer/pipeline cache, pre-recorded command buffers, GLSL shaders
  kernels/    SPIR-V build script, kernel wrappers, GPU-vs-CPU parity tests
  model/      Model configs, CPU reference oracles, GPU decode graphs (inkling2_loop, qwen35, dspark)
  tokenizer/  Byte-level BPE tokenizer with exact llama.cpp parity
  serve/      Hyper HTTP server (/v1/chat/completions, /v1/messages, SSE streaming)
  cli/        `lunatic-local` CLI binary + benchmark/profiling tools
```

## Development & Testing

```bash
# Unit & synthetic GPU kernel tests (no large model files required)
cargo test --workspace

# GPU-vs-CPU kernel parity tests (synthetic tensors, runs on local Vulkan GPU)
cargo test --release -p kernels --test inkling_ops -- --nocapture

# Hardware model parity gates (require GGUF + .qsc sidecar in models/)
cargo test --release -p model --test inkling_gpu -- --ignored --nocapture --test-threads=1
cargo test --release -p model --test dspark_gpu  -- --ignored --nocapture --test-threads=1
cargo test --release -p model --test gpu_decode gpu_graph_reproduces_llama_fixtures -- --ignored --nocapture

# Benchmarks & perplexity evaluation
cargo build --release --bin perf_inkling
./target/release/perf_inkling --iters 128
./target/release/perf_inkling --draft models/dspark-Inkling-2-Mini-Q8_0.gguf --n-draft 3 --iters 128
./target/release/perf_inkling --ppl README.md --draft models/dspark-Inkling-2-Mini-Q8_0.gguf
```

### Upstream `llama.cpp` baseline

`llama.cpp/` is kept as an unmodified upstream checkout solely for benchmarking and parity
verification (`build-vulkan/bin/llama-{bench,server,perplexity}`). Note that on thermally
constrained laptops (e.g., 35 W PL1), sustained back-to-back runs will heat the package and
throttle clocks; let the device cool before collecting comparison benchmarks.
