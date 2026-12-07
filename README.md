# lunatic-local

**lunatic-local** is a custom Rust local LLM inference engine and OpenAI/Anthropic-compatible
HTTP server designed to cover core local inference needs across modern consumer GPUs and
unified-memory APUs — saturating device memory bandwidth on decode with faithful quantized
kernels, native speculative decoding, and zero-bloat serving.

## Hardware Targets

| Platform | Backend | Status |
|---|---|---|
| **NVIDIA Blackwell** (RTX 5090, `sm_120a`, 32 GB GDDR7) | CUDA (native FP4/FP8 MMA + CUDA Graphs) | **Supported** (tuned & benchmarked) |
| **Intel Panther Lake** (Arc B390 / Xe3 iGPU, UMA) | Vulkan compute | **Supported** (tuned & benchmarked) |
| **AMD Strix Halo** (RDNA 3.5 unified-memory APU) | Vulkan compute | **Planned** (next) |
| **AMD discrete GPUs** | Vulkan / ROCm | **Planned** |
| **Apple Silicon (Mac)** | Metal | **Planned** |

## Features

- **GGUF + faithful `.qsc` sidecar relayout:** Loads standard GGUF checkpoints directly and
  builds an aligned `.qsc` sidecar cache once per model (weight values are never altered;
  GGUF remains authoritative).
- **Bandwidth-saturated quantized kernels:** `dp4a` kernels for `NVFP4`, `IQ4_XS`, `IQ4_NL`,
  `IQ3_XXS`/`IQ3_S`, `Q8_0`, `Q5_0`, and K-quants (`Q3_K`/`Q4_K`/`Q5_K`/`Q6_K`), fused
  attention/normalization/activation/conv ops, and pre-recorded static command buffers
  (`~0.01 ms/tok` CPU overhead).
- **Native speculative decoding:**
  - **DSpark** parallel block-diffusion drafter (`dflash` / Markov RNN head) with batched
    `M`-token verification, static-grid MoE expert deduplication, and exact conv-state rollback.
  - **MTP** (Multi-Token Prediction) speculative decoding with batched verification.
- **Drop-in local HTTP server:** Single binary serving both OpenAI `/v1/chat/completions`
  and Anthropic `/v1/messages` with SSE streaming, sampling (`temperature`, `top_p`, `top_k`,
  `min_p`), per-request state reset, disconnect cancellation, and automatic architecture
  detection (`inkling2_loop`, `qwen4exp`, `flint`, `qwen35`).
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
  --port 8080 --ctx 2048

# Qwen4-35B-A3B (Intel Arc B390 with raised GTT, e.g. ttm.pages_limit=5997757):
# automatically loads sibling shard-2 PLE table via lazy parallel pread (zero 11.5 GB mmap!) + native MTP + multi-turn prefix cache
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --port 8080 --ctx 32768

# Qwen4-35B-A3B @ 128K context on 32 GB UMA (auto-enables Q8_0 KV -> fits in 21.14 GiB GPU!)
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --port 8080 --ctx 131072

# RecursiveSI Flint v1.1 (39.8B / 2.5B active NVFP4 MoE, 35 SWA-513 + 14 Global NoPE + learned attn_sinks):
# Q8_0 KV default fits up to 128K context (--ctx 131072) on 32 GB UMA with XMX CoopMat prefill & multi-turn prefix cache
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf \
  --port 8080 --ctx 32768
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
lunatic-local serve <model.gguf | ckpt_dir> [--draft <dspark.gguf>] [--no-draft] [--n-draft N] [--bf16] [--kv-bf16] [--chunk N] [--port N] [--ctx N]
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

## Benchmarks (Intel Panther Lake — Arc B390 iGPU)

Measured on Core Ultra X7 358H / Arc B390 iGPU (30 GiB unified RAM, ~15.4 GiB GTT addressable,
102 GB/s measured streaming ceiling, Mesa 26.2.5, kernel 7.2.15) against clean upstream
`llama.cpp` Vulkan baselines (`-ngl 99 -fa 1`).

### Qwen4-35B-A3B (`UD-IQ4_XS`, 35B MoE + 20.5B SSD PLE + 2B MTP, `qwen4exp`, 2.65 GB active/tok)

Measured on the same Core Ultra X7 358H / Arc B390 (`ttm.pages_limit=5997757` -> 23.16 GiB Vulkan heap,
35W PL1 laptop) on `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` (`19.74 GiB` GPU @ `ctx=4096`, `21.14 GiB` @ `ctx=131072`
with auto `Q8_0` KV, `11.52 GB` Engram streamed via parallel `POSIX_FADV_RANDOM` `pread` behind a 512 MiB host cache
with active-only NVMe PS0 keepalive) against clean upstream `llama.cpp` `e339c7d` Vulkan
(`-ngl 99 -fa 1 -lm mmap -lzm on -ot per_layer_token_embd=CPU`):

| Engine / mode | `pp512` (t/s) | `pp2048` (t/s) | `16K / 32K / 64K / 125K` `pp` | `tg128` wall (t/s) | Notes |
|---|---:|---:|---:|---:|---|
| **`lunatic-local` + MTP (`n_draft=1`, `M=2`, default)** | **982.6** *(995.8 GPU)* | **1,314.5** *(1,352.7–1,408.7 GPU)* | **1,191 *(1,277/2K)* / 1,205 / 1,103 / 1,034–1,094** | **45.88–47.89** *(45–48 @ 16K–32K, **42.4–43.6 @ 125K**)* | **128K ctx (`ctx=131072`) fits in 21.14 GiB** on 32 GB laptop (`Q8_0` KV + 11 MiB `idx_raw` ring); Split-K=8 GQA-8 XMX decode (**`0.82 ms`/10L @ 32K**, 20× faster); 4-query union 2-way K-split Sparse XMX FA2 + zero-skip radix top-512; F16 GDN `qkvz`/`qkv_silu`; fused decode `HC_COMBINE_NORM_Q` & `ROUTER_TOP8+DEDUP` (1,182 steps/tok); GPU-resident multi-turn prefix cache (**`182–188 ms` TTFT @ 16K–125K**, 99.9–100% hit); draft-only `Q4_K` 98K LM head; fused 2-submit `sync+draft`; NVMe PS0 keepalive |
| **`lunatic-local` plain (`M=1`, `--no-draft`)** | **984.1** *(1,000.7 GPU)* | **1,328.4** *(1,365.7–1,408.7 GPU)* | **1,200+ / 1,205+ / 1,105+ / 1,095+** | **30.76** *(31.56 GPU)* | **2.1× `pp2048`**, **3.8× `32K`**, **8.3× `128K`** vs stock `llama.cpp`; `PF_CHUNK=2048`, `BM=128/BN=64` MoE CoopMat, fused `COMBINE_NORM`, in-reg GDN Q/K norm, compute-only barriers |
| `llama.cpp` `e339c7d` Vulkan + MTP (`--spec-draft-n-max 1`) | 66.0 *(short chat)* | — | — | 30.18 | best stock `llama.cpp` MTP setting (`58/68` acc) |
| `llama.cpp` `e339c7d` Vulkan plain (`llama-bench` / `llama-server`) | 706.28 | 652.11 | — / 316 / — / 132 | 21.67 / 22.04 | same 35W Arc B390 laptop, same `UD-IQ4_XS` file (`32K`/`128K` from 64 GB B390 `Strata#8448`) |

### RecursiveSI Flint v1.1 (`Flint-v1.1-NVFP4.gguf`, 39.8B / ~2.5B active MoE, `flint`, 1.45 GB active/tok)

49 layers (2 dense lead + 47 MoE: 256 routed experts, top-6 sigmoid sum-norm + shared expert; 35 SWA-513 RoPE + 14 Global NoPE with learned `attn_sinks`, GQA-8 `32Q/4KV × 128`), `Q8_0` KV cache (`14.9 KiB/tok` global -> fits up to `ctx = 131,072` on 32 GB UMA).

| Engine / mode | `pp512` (t/s) | `pp2048` (t/s) | `pp` @ `16K / 32K / 64K` (t/s) | `tg` @ `short / 2K / 16K / 32K / 64K` (t/s) | Notes |
|---|---:|---:|---:|---:|---|
| **`lunatic-local` Vulkan + XMX CoopMat (`kv=q8_0`)** | **1,132.4** | **1,827.8** *(2,173.7 GPU)* | **1,111.2 / 611.3 / 309.4** | **50.1–53.8 / 47.4–50.5 / 38.6 / 32.4 / 24.0** | **1.78× `pp512`**, **3.05× `pp2048`**, **6.46× `16K` prefill**, **+34%–+65% decode** vs `llama.cpp` Vulkan; `uvec2`+`ivec4` SWAR/`pair_tab` NVFP4 dp4a (`99.4 GB/s` peak on LM head), hardware `F16_ACC` NVFP4 XMX dense GEMM, BF16-intermediate FP32-acc NVFP4 grouped MoE XMX, 4-way K-split `SK=8` GQA-8 XMX attention + collision-free SWA-513 ring, GPU-resident prefix cache (**`121 ms` @ 2K [11×]**, **`156 ms` @ 16K [94×]** TTFT); `ctx=131,072` loads cleanly in 9.6s |
| `llama.cpp` `e339c7d` Vulkan (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`) | 635.42 | 599.87 | 172.10 / *timeout >300s* / — | 36.7–37.4 / 33.7 / 23.4 / — / — | same 35W Arc B390 laptop, same `ggml-org/Flint-v1.1-GGUF` file |
| `llama.cpp` on Intel Arc Pro B390 (X7 368H, 61 GB, `Q4_K_M`, `llm-bench.io`) | 260–289 *(chat)* | — | — | 22.5–37.0 *(median 29.8)* | highest published Arc Pro B390 result on `llm-bench.io` (`64K` ctx) |
| ArifiLabs `llama.cpp` v1.2.2 Vulkan (Radeon 890M, 96 GB DDR5-5600, `NVFP4`) | — | 708.8 *(793.5 `Q4_K_M`)* | — / 404.0 *(36K)* / — | 39.4–40.9 / — / — / 21.3 *(36K)* / — | fastest published tuned Vulkan iGPU fork (`ArifiLabs/llama.cpp`) |
| *Discrete Arc Pro B60 (456 GB/s, `llama.cpp b12017 SYCL`, `Q4_K_M`)* | — | — | *942 (12K)* | *67.8* | *4.5× memory bandwidth reference (`srmiles/local-llm-benchmarks`)* |
| *Apple M1 Max 64 GB (400 GB/s, `llama.cpp b12588 Metal`, `Q4_K_M`)* | — | — | *397 (43K)* | *54.9* | *4× memory bandwidth reference (`local-ai-registry #557`)* |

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

- **Short greedy fixtures:** 32/32 bit-identical tokens on RecursiveSI Flint v1.1 (`Flint-v1.1-NVFP4.gguf`
  on both short `pp9` and `pp77` XMX prefill + decode vs `llama.cpp` `e339c7d` Vulkan `-ctk q8_0 -ctv q8_0`),
  24/24 bit-identical tokens on Qwen4-35B-A3B (plain & MTP vs `llama.cpp`
  `e339c7d`, 16/16 `pp64` XMX prefill vs serial `M=1`, 128/128 bit-identical plain-vs-MTP parity, and
  exact 25/64 `39.06%` top-1 match on `README.md`), 24/24 bit-identical tokens on Inkling 2 Mini (both
  plain and DSpark), and 24/24 bit-identical tokens on Qwen3.8-27B.
- **Flint long-context NIAH & prefix-cache parity (`4K` / `16K` / `32K` / `64K`):** 100% verbatim
  passphrase recall (`AMBER-QUARTZ-94812`) across 35 SWA-513 RoPE + 14 Global NoPE layers with learned
  `attn_sinks` and `Q8_0` KV up to `61K` tokens, plus 16/16 bit-identical multi-turn prefix-cache
  parity (`121 ms` @ 2K, `156 ms` @ 16K TTFT) and live `/v1/chat/completions` multi-turn serving.
- **Qwen4 long-context Needle-in-a-Haystack & prefix-cache parity (`4K` / `16K` / `32K` / `64K` / `125K`):**
  100% verbatim recall of a 6-digit calibration ID + bench metadata across sparse QSA (`pos > 2050`) and
  `Q8_0` KV at every depth up to `125,000` tokens (`ctx=131,072`), plus exact multi-turn prefix-cached
  Turn-2 token parity against cold re-prefill (`182–188 ms` cached TTFT at `16K–125K`).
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
  model/      Model configs, CPU reference oracles, GPU decode graphs (inkling2_loop, qwen4exp, flint, qwen35, dspark)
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
