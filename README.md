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
git tag v0.1.0 && git push origin v0.1.0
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
