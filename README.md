# lunatic-local

**lunatic-local** is a custom Rust local LLM inference engine and OpenAI/Anthropic-compatible
HTTP server designed to cover core local inference needs across modern consumer GPUs and
unified-memory APUs — saturating device memory bandwidth on decode with faithful quantized
kernels, native speculative decoding, and zero-bloat serving.

## Hardware Targets

| Platform | Backend | Status |
|---|---|---|
| **NVIDIA Blackwell** (RTX 5090, `sm_120a`, 32 GB GDDR7) | CUDA (native FP4/FP8 MMA + CUDA Graphs) | **Supported** (tuned & benchmarked) |
| **NVIDIA DGX Spark** (`GB10`, ARM64 `sm_121a`, 48 SMs, 128 GB unified LPDDR5x) | CUDA (`sm_121a` FP4/FP8 MMA + `4×2` tiled FP8 `hc_down` + decode QSA indexer + paired DFlash2 ring attention + cgroup-safe UMA budget) | **Supported** (tuned & benchmarked — [`docs/superpowers/specs/2026-12-16-gb10-cuda-benchmarks.md`](docs/superpowers/specs/2026-12-16-gb10-cuda-benchmarks.md)) |
| **NVIDIA Blackwell Mainstream** (1× or 2× RTX 5060 Ti 16GB PCIe `TP=1\|2`, `sm_120a`, 16/32 GB GDDR7, 36 SMs) | CUDA (Blackwell PDL + 1–8 bit `.qsc` 2-row/IMMA32 + HF `Qwen4-35B-A3B-NVFP4` + `DFlash2` PCIe `TP=2` + `< 20 GiB` auto `Q8_0`/`FP8` KV & OOM-guarded PLE) | **Supported** (tuned & benchmarked) |
| **NVIDIA Ampere Workstation** (1× or 2× RTX A6000 PCIe / NVLink 3.0 `TP=1\|2`, `sm_86`, 48/96 GB GDDR6) | CUDA (`154.8 TFLOPS` `W8A16` + bit-exact `NVFP4→BF16` HMMA MoE + `IQ4_XS` header-cached 2-stage `IMMA.16832` + NVLink 3.0 / `PeerDmaFp8` + PCIe DMA overlap + auto 48 GB VRAM PLE/embed) | **Supported** (tuned & benchmarked) |
| **NVIDIA Ampere Consumer** (1× or 2× RTX 3090 PCIe `TP=1\|2`, `sm_86`, 24/48 GB GDDR6X) | CUDA (native `IMMA.16816` `2*E2M1` + zero-NCCL PCIe `TP=2` CUDA Graphs) | **Supported** (tuned & benchmarked) |
| **AMD RDNA 3.5 APUs** (Radeon 890M `gfx1150` / Strix Halo `gfx1151`, UMA) | Vulkan compute (`RADV`, INT8/FP16 WMMA + ACE) | **Supported** (tuned & benchmarked) |
| **Intel Panther Lake** (Arc B390 / Xe3 iGPU, UMA) | Vulkan compute (`ANV`, `8×16×16` XMX CoopMat + explicit SIMD32 + FP16 GDN + `ReplaySSM` + `Q6KP`) | **Supported** (tuned & benchmarked) |
| **AMD discrete GPUs** (RDNA 3 / RDNA 4) | Vulkan compute (`RADV`) | **Supported** (Wave32 WMMA + Wave64 GEMV) |
| **Apple Silicon (M1, M2, M3, M4 & M5+)** | Native **Metal 4** on macOS 26+ / **Metal 3 + `MTLResidencySet`** on macOS 15 (`simdgroup_matrix` across `Apple7..Apple10` + opt-in M5 `LUNATIC_ENABLE_NAX=1`) | **Supported** (tuned & benchmarked on 10-core Apple M4; full 23-format `.qsc` coverage) |

## Features

- **GGUF + faithful `.qsc` sidecar relayout (single-file & multi-shard `-00001-of-0000N.gguf`):**
  Loads standard single-file or split multi-shard GGUF checkpoints directly (`ggml-org`, `unsloth`,
  `lmstudio-community`, `bartowski`, etc.) and builds an aligned `.qsc` sidecar cache once per model
  (weight values are never altered; secondary-shard Qwen4 `per_layer_token_embd.weight` stays out of
  `.qsc` and streams via `pread`).
- **Bandwidth-saturated quantized kernels & hardware matrix prefill across all 23 canonical formats:**
  - Full decode/verify and hardware matrix prefill coverage across **CUDA** (`sm_120a` + `sm_86`, `TP=1`/`TP=2`),
    **Vulkan CoopMat** (Intel XMX / AMD RDNA 3/3.5 WMMA), and **Apple Silicon Metal 4** across **all model families**
    (`Qwen4`, `Qwen3.5/3.8` dense, `Qwen3.5/3.6` MoE, `Nemotron 3/3.5` Hybrid `nemotron_h`/`nemotron_h_moe`, `Nemotron-3.5-Decision-8B`, `Flint v1.1`, `Inkling-2-Mini`, `DSpark`, `DFlash`) for
    `BF16`, `F16`, `F32`, `NVFP4`, `Q8_0`, `Q6_K`, `Q5_K`, `Q5_1`, `Q5_0`, `Q4_K`, `Q4_1`, `Q4_0`, `Q3_K`, `Q2_K`,
    `IQ4_XS`, `IQ4_NL`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`, and `IQ1_S` (including mixed
    per-tensor/mismatched `gate`/`up`/`down` or unquantized `BF16`/`F16`/`F32` 3D MoE experts and external
    `mtp-*.gguf` sidecar heads), reaching **99.8%** of M4's physical DRAM ceiling (`96.2 / 96.4 GB/s`) and
    **90.2%** on RDNA 3.5.
  - Wave32 `VK_KHR_cooperative_matrix` (`16×16×16` `s8×s8→s32` INT8 WMMA + FP16 WMMA
    FlashAttention-2 prefill) with fused `gate+up→SiTU→Q8` MoE epilogues, dedicated Async
    Compute Engine (`ACE`) queue selection, and automatic portable `dp4a` fallback (`LUNATIC_WMMA=0`).
- **Native lossless & near-lossless speculative decoding:**
  - **Super-wide Adaptive DSpark + `SuffixHashTable` (`w <= 16` CUDA Graphs):** Parallel
    block-diffusion drafter (`mtp.safetensors` / `dflash` with factored Markov RNN, ASCII/code-weighted
    `32K` vocabulary shortlist, and 1-sync pipelined `verify(w) -> commit -> draft` CUDA Graphs across
    `w ∈ {1..8, 10, 12, 16}`), extended on-the-fly up to `w = 16` by a 2-way associative O(1)
    multi-order `SuffixHashTable` (`798.4 tok/s` lossless / `890.6–1,001.2 tok/s` with `--spec-margin 0.7`
    on RTX 5090).
  - **Prompt Lookup Decoding (`PLD`) & Shadow-View `SuffixDrafter`:** Exact prompt/output n-gram
    suffix matching + O(N) raw & shadow-view Suffix Automatons (JSON-escaped, `+`/` ` unified diff)
    with cursor lock-on and strict confidence gating, paired with `M<=64` INT8-WMMA (RDNA 3.5:
    `90–127 tok/s`) or `W<=32`/`W<=16` XMX + `Q6KP` burst verification on Intel Arc B390 (`73.0 tok/s`
    on Qwen3.6-35B-A3B [`2.42×`] and `107.9 tok/s` on Flint v1.1 [`2.21×`], 100% bit-identical).
  - **Planar `Q6KP` Screened Exact `lm_head`:** Zero-extra-VRAM CPU-parallel `hi4 + lo2` repacking
    of `Q6_K` `output.weight` with exact upper-bound screening + survivor rescoring (`1.44×` faster
    248K LM head on Arc B390, `4.25 → 2.96 ms`, bit-identical argmax).
  - **MTP** (Multi-Token Prediction) speculative decoding with batched verification, truncated
    `Q4_K` draft heads (`QWEN35_MTP_VOCAB=65536` / `QWEN4_MTP_VOCAB=98304`), and KV-only catch-up.
- **Multi-slot continuous batching (`--slots N`) across CUDA & Vulkan:**
  - **CUDA Blackwell (`--slots 2..64`):** Uniform `MultiSlotPool` with FP8 E4M3 ring SWA + global KV
    caches, ragged multi-prompt Tensor-Core prefill, sub-millisecond `DtoD` duplicate-prefix slot cloning,
    bucketed `B ∈ {2, 4, 8, 16, 32, 64}` CUDA Graphs, on-GPU `ink2_sample_rows_f32` stochastic nucleus
    sampling, and **dual-graphed Batched Speculative DFlash2 + `SuffixHashTable`** for **Qwen4-35B-A3B**
    (**`6,511.0 tok/s`** lossless JSON / **`4,094.6 tok/s`** code / **`2,836.2 tok/s`** prose across 64
    concurrent SSE streams on a single RTX 5090, plus **`1,092–1,130 tok/s`** `c = 1` structured decode
    and **64K NIAH PASS** at `12,133 tok/s` prefill — see
    [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md`](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5090.md)).
  - **Vulkan (`--slots 2..53`):** Ragged INT8-WMMA multi-prompt prefill + lockstep multi-stream decode
    up to 53 concurrent GPU KV slots (`203.9 tok/s` aggregate on a 16-CU laptop iGPU).
- **Vulkan XMX Vision (`mmproj`) across all vision-capable architectures (`Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `Qwen3.5` 0.8B–35B, `Qwen3.6-27B`, `Qwen3.8-27B`, `Inkling-2-Mini`):**
  Hardware Intel Xe2/Xe3 `8×16×16` XMX Cooperative Matrix ViT encoder (`vit_fa_xmx.comp` bidirectional
  FlashAttention-2 + `vit_ops.comp` + `qwen4_mm.comp`, `76–222 ms` per image on Arc B390) supporting
  both `qwen3vl` (3D interleaved M-RoPE + `ple_image_token_id`) and `inkling2v` (CLS + LayerScale +
  2D RoPE + `token_embd_norm` bypass). Auto-discovers sibling `mmproj-F16.gguf` / `<model>-mmproj-F16.gguf`
  (or override via `--mmproj <path>` / `--no-mmproj`) and powers image inputs across `/v1/chat/completions`,
  `/v1/messages`, `/v1/decisions` (`input_image`), and `/v1/systemone` (`assets`, `images[]`, and
  bounding-box `box` questions — see
  [`recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md`](recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md)).
- **Drop-in local HTTP server:** Single binary serving OpenAI `/v1/chat/completions`, `/v1/responses` (Responses
  API: stateless `input` items incl. `reasoning`/`function_call`/`function_call_output` replay, `instructions`,
  flat `tools`, `max_output_tokens`, `reasoning.effort`, SSE streaming with proper output items), `/v1/decisions`,
  `/v1/models`, TypeSafe Jev `/v1/systemone` (JSON + `multipart/form-data`, calibrated single-pass logit scoring
  reusing the loaded model with shared-state prefix caching), and Anthropic `/v1/messages` with SSE streaming
  (`stream_options.include_usage`),
  `reasoning_effort` (`none`/`minimal`/`low`/`medium`/`high`/`xhigh`/`max`), sampling
  (`temperature`, `top_p`, `top_k`, `min_p`), disconnect cancellation, and automatic architecture
  detection (`qwen4`/`qwen4exp`, `qwen35moe`, `qwen35`, `nemotron_h`, `nemotron_h_moe`, `mistral3` decision, `inkling2_loop`, `flint`).
- **Verified accuracy:** CPU reference oracles, GPU-vs-CPU kernel tests, exact greedy parity
  fixtures, and perplexity/logprob validation against clean upstream `llama.cpp`.

## Quick Start

### Prebuilt Releases (Linux `x86_64` & macOS Apple Silicon `arm64`)

Every `v*` git tag builds, verifies, and publishes both platform release archives with `.sha256` checksums (each archive bundles `LICENSE`, `NOTICE`, `AGENTS.md`, and `README.md` alongside the binaries, and all binaries support `--help`):
- **Linux (`x86_64`):** `lunatic-local-vX.Y.Z-x86_64-unknown-linux-gnu.tar.gz` (`glibc >= 2.35`; Vulkan and CUDA `sm_120a` + `sm_86` are loaded dynamically at runtime via `dlopen`, bundling `lunatic-local`, `perf_inkling`, `LICENSE`, `NOTICE`, `AGENTS.md`, and `README.md`).
- **macOS (`Apple Silicon arm64`):** `lunatic-local-vX.Y.Z-aarch64-apple-darwin.tar.gz` (`macOS 15.0+` deployment target; links only Apple system frameworks, using native **Metal 4** on macOS 26+ and Metal 3 + `MTLResidencySet` on macOS 15, bundling `lunatic-local`, `perf_graph`, `perf_inkling`, `LICENSE`, `NOTICE`, `AGENTS.md`, and `README.md`).

```bash
# Tagging a new release (bumps Cargo.toml [workspace.package] version first)
git tag v0.4.2 && git push origin v0.4.2
```

### Build from source

```bash
# Default build (macOS compiles the native Metal 4 backend + 27 hand-written MSL shaders; Linux compiles Vulkan via `glslc`)
cargo build --release --bin lunatic-local

# Apple Silicon Metal 4 benchmark & speculative decoding harness (`--pp`, `M=1` decode, `--lookup`, `--dflash` + 2-branch Weaver tree)
CARGO_PROFILE_RELEASE_LTO=thin cargo build --release --bin perf_graph
./target/release/perf_graph --model models/Qwen3.5-4B-IQ4_XS.gguf --pp 512
./target/release/perf_graph --model models/Qwen3.5-4B-IQ4_XS.gguf --dflash models/qwen35-4b-dflash-Q4_K_M.gguf --n-gen 256

# Native NVIDIA CUDA build (defaults to sm_120a + sm_86 on x86_64, or sm_121a on Linux AArch64 / DGX Spark with CUDA 13+;
# override with CUDA_ARCHS=sm_120a,sm_86,sm_121a; zero cuBLAS/NCCL, no glslc/Vulkan required)
cargo build --release --no-default-features --features cuda --bins
```

### Serve a model

```bash
# NVIDIA RTX 5090 (CUDA sm_120a): loads Thinking Machines' native safetensors + mtp.safetensors (w<=16 DSpark + SuffixHashTable, zero-cuBLAS, 18.93 GiB / 19,380 MiB VRAM @ 32K default)
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --port 8080 --ctx 32768

# NVIDIA DGX Spark (GB10, ARM64 sm_121a, 128 GB unified LPDDR5x):
# - Native HF Qwen4-35B-A3B-NVFP4 + Dflash2: 211–223 tok/s JSON, 153–177 tok/s code, 306.0 tok/s OpenAI "prediction" BurstEdit, 3,115 tok/s pp4096 (opt-in LUNATIC_DEVICE_PLE=1 pins 20.5B PLE on GPU)
# - Inkling-2-Mini + Inco Inkling-2-Mini-DFlash2: 101.5 tok/s greedy / 103.2 tok/s @ T=0.6 (2.32x faster than M=1 T>0, 5/5 exact), 152.7 tok/s dynamic-shortlist HTTP, 3,438 tok/s pp2048, 32K NIAH PASS
# - Qwen3.6-35B-A3B (UD-IQ4_XS) & Flint v1.1 (NVFP4): draft-free CUDA ShadowBurstDrafter + "prediction" BurstEdit -> 163.7–169.0 tok/s (2.26x) on Qwen3.6 and 147.3–148.0 tok/s (1.41x) on Flint
./target/release/lunatic-local serve /path/to/Qwen4-35B-A3B-NVFP4 --draft /path/to/Qwen4-35B-A3B-Dflash2 --port 8080 --ctx 32768
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --draft /path/to/Inkling-2-Mini-DFlash2 --port 8080 --ctx 32768
./target/release/perf_inkling --model /path/to/Inkling-2-Mini --draft /path/to/Inkling-2-Mini-DFlash2 --verify-parity
./target/release/perf_inkling --model /path/to/Inkling-2-Mini --draft /path/to/Inkling-2-Mini-DFlash2 --verify-sampled

# NVIDIA RTX 5090 single-user near-lossless overdrive (700–1,001 tok/s on code/structured generation)
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --port 8080 --ctx 32768 --spec-margin 0.7

# NVIDIA RTX 5090 high-concurrency continuous batching (64 concurrent slots x 4K ctx in 28.0 GiB VRAM -> 1,692–1,835 tok/s @ temp=1.0, 2,490 tok/s greedy)
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --slots 64 --ctx 4096 --host 0.0.0.0 --port 8080

# Bind on all interfaces or override default reasoning effort ("0" | "low" | "medium" | "high" | "max")
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --host 0.0.0.0 --port 8080 --ctx 32768 --reasoning-effort high

# NVIDIA RTX 5090 @ 512K context (fits full 520K context + DSpark in 26.57 GiB VRAM!)
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --port 8080 --ctx 524288

# 1x or 2x NVIDIA RTX 5060 Ti 16GB (16/32 GB GDDR7, sm_120a, PCIe TP=1|2, zero cuBLAS / zero NCCL):
# Qwen4-35B-A3B: 201.7 t/s MTP on 1x (UD-IQ2_M, 15.1 GiB), 219-234 t/s MTP on 2x GGUF, or up to 339.4 t/s on 2x native HF NVFP4 + DFlash2 (11.3 GiB/card, 124K NIAH PASS!)
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf --tp 1 --port 8080 --ctx 32768 --n-draft 2
./target/release/lunatic-local serve /path/to/Qwen4-35B-A3B-NVFP4 --draft /path/to/Qwen4-35B-A3B-Dflash2 --tp 2 --port 8080 --ctx 131072
# Flint v1.1: 179.1 t/s (1x UD-IQ2_XXS) / 221.7 t/s & 5,117 t/s pp2048 (2x NVFP4, 11.0 GiB/card, 118K NIAH PASS!)
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4.gguf --tp 2 --port 8080 --ctx 131072
# Inkling-2-Mini: 123.0 t/s DSpark (1x UD-IQ3_XXS) / 251.0 t/s HF MTP (2x, 10.8 GiB/card, 124K NIAH PASS!)
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --tp 2 --port 8080 --ctx 135168
# Qwen3.5-27B: 41.0 t/s (1x UD-IQ2_XXS) / 49.0 t/s (2x IQ4_XS, 1.83x llama.cpp, 114K NIAH PASS!)
./target/release/lunatic-local serve models/Qwen3.5-27B-IQ4_XS.gguf --tp 2 --port 8080 --ctx 131072

# 1x or 2x NVIDIA RTX A6000 (48/96 GB, sm_86, auto VRAM PLE + VRAM token_embd + chunk=2048 + PeerDmaFp8):
# Flint v1.1: 6,879 t/s (1x) / 8,311 t/s (2x) pp4096; Qwen4: 4,940 t/s (1x, full PLE in VRAM!) / 5,686 t/s (2x) pp2048; Inkling: 512K ctx on 1x (25.5 GiB) & 762.6 tok/s 64-slot (2x)
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf --tp 1 --port 8080 --ctx 131072
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 1 --port 8080 --ctx 131072
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --tp 2 --slots 64 --ctx 4096 --port 8080

# 1x NVIDIA RTX 3090 (24 GB, sm_86, TP=1): native HF (229.4 tok/s tg128, 3,526 t/s pp4096, 19.15 GiB) or GGUF + DSpark (218.9 tok/s tg128, 3,570 t/s pp4096, 17.64 GiB)
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --tp 1 --port 8080 --ctx 32768
./target/release/lunatic-local serve models/Inkling-2-Mini-UD-IQ4_XS.gguf --draft models/dspark-Inkling-2-Mini-Q8_0.gguf --tp 1 --port 8080 --ctx 32768

# 2x NVIDIA RTX 3090 over PCIe (48 GB, sm_86, TP=2, zero NVLink / zero NCCL):
# Inkling-2-Mini: 291.4 tok/s HF / 291.1 tok/s GGUF tg128, 4,119 t/s pp4096 (9.3–10.9 GiB/card), full 512K context (15.52 GiB/card), or 64-slot batching (667.1 tok/s)
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --tp 2 --port 8080 --ctx 32768
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --tp 2 --port 8080 --ctx 524288
./target/release/lunatic-local serve /path/to/Inkling-2-Mini --tp 2 --slots 64 --ctx 4096 --host 0.0.0.0 --port 8080

# Qwen4-35B-A3B / Swift-Qwen4-35B-A3B (35B MoE + 20.5B PLE + 2B MTP) on 1x (256–273 tok/s MTP, 6,071 t/s pp2048, 4,793 t/s 125K) or 2x RTX 3090 (315–337 tok/s MTP, 7,226 t/s pp2048, 6,497 t/s 125K / 5,861 t/s 500K prefill, auto VramSharded PLE when shard fits!):
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 1 --port 8080 --ctx 131072
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 2 --port 8080 --ctx 131072
# Swift-Qwen4-35B-A3B GGUF with standalone engram/ngram PLE table (or direct HF safetensors dir with fused 3D experts on CUDA TP=1):
./target/release/lunatic-local serve models/Swift-Qwen4-35B-A3B-GSQ-RCO.gguf --ple models/engram/engram-bf16.gguf_file --reasoning-effort xhigh --tp 2 --port 8080 --ctx 131072
./target/release/lunatic-local serve /path/to/Swift-Qwen4-35B-A3B --reasoning-effort xhigh --port 8080 --ctx 131072

# RecursiveSI Flint v1.1 (39.8B NVFP4 MoE) on 1x (234.3 t/s, 6,493 t/s pp4096) or 2x RTX 3090 (260.6 t/s, 7,849 t/s pp4096, 10.8 GiB/card):
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf --tp 1 --port 8080 --ctx 131072
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf --tp 2 --port 8080 --ctx 131072

# Qwen3.5-27B / Qwen3.8-27B (26.9B GDN+GQA hybrid) on 1x (52.9 t/s, 64K in 17.1 GiB) or 2x RTX 3090 (84.8 t/s, 2,558 t/s pp2048, 128K in 9.9 GiB/card):
./target/release/lunatic-local serve models/Qwen3.5-27B-IQ4_XS/Qwen3.5-27B-IQ4_XS.gguf --tp 1 --port 8080 --ctx 65536
./target/release/lunatic-local serve models/Qwen3.5-27B-IQ4_XS/Qwen3.5-27B-IQ4_XS.gguf --tp 2 --port 8080 --ctx 131072

# Vulkan (Intel/AMD): first run automatically builds the faithful .qsc sidecar cache if missing
./target/release/lunatic-local serve models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --draft models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --port 8080 --ctx 4096

# Vulkan multi-slot continuous batching (up to 53 concurrent GPU KV slots on 36+ GiB UMA APUs)
./target/release/lunatic-local serve models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --no-draft --slots 48 --port 8080 --ctx 2048

# Qwen4-35B-A3B (Intel Arc B390 with raised GTT, e.g. ttm.pages_limit=5997757):
# automatically loads sibling shard-2 PLE table via lazy parallel pread (zero 11.5 GB mmap!) + native MTP + multi-turn prefix cache
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --port 8080 --ctx 32768

# Qwen4-35B-A3B @ 128K context on 32 GB UMA (auto-enables Q8_0 KV + FP16 GDN + ReplaySSM -> fits in 20.90 GiB GPU!)
./target/release/lunatic-local serve models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --port 8080 --ctx 131072

# Qwen3.6-35B-A3B / Qwen3.5-35B-A3B (`qwen35moe`, 128K ctx + auto-detected mmproj-F16.gguf on 32 GB UMA!)
./target/release/lunatic-local serve models/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
  --port 8080 --ctx 131072

# Qwen3.5 Dense (0.8B / 2B / 4B / 9B / 27B) & Qwen3.6 / Qwen3.8 27B (`qwen35`, unified XMX engine + vision)
./target/release/lunatic-local serve models/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf \
  --port 8080 --ctx 32768

# RecursiveSI Flint v1.1 (39.8B / 2.5B active NVFP4 MoE, 35 SWA-513 + 14 Global NoPE + learned attn_sinks):
# Q8_0 KV default fits up to 128K context (--ctx 131072) on 32 GB UMA with XMX CoopMat prefill & multi-turn prefix cache
./target/release/lunatic-local serve models/Flint-v1.1-NVFP4/Flint-v1.1-NVFP4.gguf \
  --port 8080 --ctx 32768
```

### Query the server

#### Chat & Vision (`/v1/chat/completions`, `/v1/messages`)

When a vision-capable model (`Qwen4-35B-A3B`, `Inkling-2-Mini`, `Qwen3.8-27B`) is served alongside a
sibling `mmproj-F16.gguf` / `<model>-mmproj-F16.gguf` (or explicit `--mmproj <path>`), `GET /v1/models`
and `GET /health` report `"vision": true`, and inline PNG/JPEG/WebP images work across both regular
chat and decision endpoints:

```bash
# OpenAI-compatible /v1/chat/completions (text)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Write a one-line Python factorial function."}],"max_tokens":128,"temperature":0.0}'

# OpenAI-compatible /v1/chat/completions (image + text, streaming SSE or JSON)
IMG_B64=$(base64 -w0 llama.cpp/tools/mtmd/test-1.jpeg)
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/jpeg;base64,$IMG_B64\"}},{\"type\":\"text\",\"text\":\"Describe this image in one sentence.\"}]}],\"max_tokens\":96,\"temperature\":0.0}"

# Anthropic-compatible /v1/messages (streaming SSE; also accepts base64 image content blocks)
curl -sN http://127.0.0.1:8080/v1/messages \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","messages":[{"role":"user","content":"Explain TLS handshakes briefly."}],"max_tokens":128,"temperature":0.0,"stream":true}'
```

#### Decision Model Endpoints (`/v1/decisions`, `/v1/systemone`)

`lunatic-local serve` exposes two calibrated single-pass decision surfaces that reuse the
already-loaded model (0 extra weight VRAM, shared-state KV prefix caching across questions on Qwen4
and Flint). **When the loaded model has vision (`"vision": true`), both endpoints automatically run
decisions directly on images** (inline base64 PNG/JPEG/WebP or `multipart/form-data`); text-only
models (e.g., Flint v1.1 or `--no-mmproj`) return `422` for image/`box` inputs while serving text
decisions normally.

- **OpenAI Decisions (`POST /v1/decisions`, alias `/decisions`):**
  Supports `predicate` (calibrated probability), `choice` (multi-class winner, confidence, per-option
  probabilities), and `score` (expected ordinal score + distribution). Pass text, JSON (`input_json`),
  message arrays, or inline `input_image` data URLs when vision is loaded.
- **TypeSafe Jev / System One (`POST /v1/systemone`, alias `/systemone`):**
  Supports `noul` (boolean probability), `choice`, `score`, and (when vision is loaded) **`box`**
  (normalized `[0.0, 1.0]` `{top, left, bottom, right}` bounding-box grounding). Accepts JSON or
  `multipart/form-data` with `assets` (requires header `TypeSafe-Danger-Zone-Images: true`) or the
  `images[]` data-URL array, and returns `x-typesafe-request-id` and `Server-Timing`.

```bash
# OpenAI Decisions /v1/decisions (text)
curl -s http://127.0.0.1:8080/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{"model":"local","input":"I was charged twice for my order.","questions":[{"type":"predicate","name":"billing","instructions":"Is this a billing issue?"},{"type":"choice","name":"dept","instructions":"Route ticket","choices":[{"value":"billing","description":"Payments/refunds"},{"value":"tech","description":"Bugs"}]},{"type":"score","name":"urgency","instructions":"Urgency","levels":[{"label":"low"},{"label":"medium"},{"label":"high"}]}]}'

# OpenAI Decisions /v1/decisions (vision — runs automatically when mmproj is loaded)
IMG_B64=$(base64 -w0 llama.cpp/tools/mtmd/test-1.jpeg)
curl -s http://127.0.0.1:8080/v1/decisions \
  -H 'Content-Type: application/json' \
  -d "{\"input\":[{\"role\":\"user\",\"content\":[{\"type\":\"input_image\",\"image_url\":\"data:image/jpeg;base64,$IMG_B64\"},{\"type\":\"input_text\",\"text\":\"Inspect this image.\"}]}],\"questions\":[{\"type\":\"predicate\",\"name\":\"mentions_moon\",\"instructions\":\"Does the headline mention the moon?\"},{\"type\":\"choice\",\"name\":\"paper\",\"instructions\":\"Which newspaper?\",\"choices\":[{\"value\":\"The New York Times\"},{\"value\":\"USA Today\"}]}]}"

# TypeSafe Jev / System One /v1/systemone (text)
curl -s http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"model":"jev-latest","state":{"message":"Minor typo in tooltip, no rush"},"questions":{"is_billing":{"type":"noul","instructions":"About billing?"},"dept":{"type":"choice","criteria":{"billing":"Payments","engineering":"UI bugs"}},"urgency":{"type":"score","criteria":["Low","Medium","High"]}}}'

# TypeSafe Jev / System One /v1/systemone (vision: noul + choice + bounding box)
IMG_B64=$(base64 -w0 llama.cpp/tools/mtmd/test-1.jpeg)
curl -s http://127.0.0.1:8080/v1/systemone \
  -H 'Content-Type: application/json' \
  -H 'TypeSafe-Danger-Zone-Images: true' \
  -d "{\"state\":\"Inspect photo1.\",\"assets\":{\"photo1\":{\"data_base64\":\"$IMG_B64\"}},\"questions\":{\"is_newspaper\":{\"type\":\"noul\",\"instructions\":\"Is this a newspaper front page?\"},\"topic\":{\"type\":\"choice\",\"instructions\":\"Historic event?\",\"criteria\":{\"moon_landing\":\"Apollo 11 moon landing\",\"world_cup\":\"FIFA World Cup\"}},\"astronaut_box\":{\"type\":\"box\",\"instructions\":\"the photograph of the astronaut on the moon\"}}}"
```

### CLI commands

```
lunatic-local sidecar build <model.gguf> [--align N]
lunatic-local info <model.gguf> [--ctx N] [--slots N] [--tp 1|2]
lunatic-local bench <model.gguf> [--iters N]
lunatic-local serve <model.gguf | ckpt_dir> [--tp 1|2] [--devices <d0[,d1]>] [--ple <ple.gguf>] [--ple-gpu|--ple-cpu] [--mmproj <mmproj.gguf>] [--no-mmproj] [--draft <dspark.gguf>] [--no-draft] [--n-draft N] [--slots N] [--spec-margin F] [--bf16] [--kv-bf16] [--kv-fp8] [--chunk N] [--host IP] [--port N] [--ctx N] [--reasoning-effort LEVEL]
```

## Benchmarks (NVIDIA GeForce RTX 5090 — 32 GB GDDR7, `sm_120a` CUDA)

Measured on NVIDIA GeForce RTX 5090 (32 GB GDDR7 @ 1,792 GB/s, CC `12.0` / `sm_120a`, 575W power limit,
CUDA `13.1`, `ctx = 32,768`) loading Thinking Machines' untouched native checkpoint
(`thinkingmachines/Inkling-2-Mini`: L0–19 `NVFP4` experts + L20–23 `MXFP8` experts + `BF16` dense +
native `mtp.safetensors` DSpark) against `siphon-engine 0.1.0` (`736589d`), `Saylek / Basalt`
(`Qwen4-35B-A3B` + `DFlash 2`), and clean upstream `llama.cpp` `a1973da` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`).

### 1. Single-Stream Offline & `/v1/chat/completions` Streaming (`ctx = 32,768`)

| Engine / Mode | `17.5K` Prefill (cold / warm) | `tg128` (`perf_inkling`) | `/v1/chat/completions` Lossless (`temp=0`) | `/v1/chat/completions` (`--spec-margin 0.7`) | PPL (`README.md` post-1024) | Serve VRAM (`ctx=32K`) |
|---|---:|---:|---:|---:|---:|---:|
| **`lunatic-local` CUDA (`w<=16` DSpark + `SuffixHashTable` + `PrefixCache`)** | **16,411** / **92,868–220,034 t/s** | **571.9–597.2 t/s** *(1.67 ms/tok)* | **252.4–798.4 t/s** *(effort=high: **285.9–379.7**)* | **341.0–890.6 t/s** *(sustained **1,001.2 t/s**)* | **3.5832** | **18.93 GiB** *(19,380 MiB)* |
| **`lunatic-local` CUDA plain (`m=1`, `--no-draft`)** | **16,411** / **92,868–220,034 t/s** | **222.3–226.6 t/s** *(4.41 ms/tok)* | 222.3 t/s | — | **3.5832** | **17.77 GiB** |
| `siphon-engine 0.1.0` (`736589d`, native CUDA `sm_120a`) | 15,820 t/s *(no prefix cache)* | ~490 t/s | 238–462 t/s | — | ~3.60 | 18.95 GiB *(19,400 MiB)* |
| `llama.cpp` `a1973da` CUDA + DSpark (`llama-server`, `n_max=3`) | 6,070.3 t/s *(pp4096)* | 173.68 t/s | 213.24 t/s *(code)* | — | 3.5431 ± 0.2009 | 19.54 GiB |
| `llama.cpp` `a1973da` CUDA plain (`llama-bench -ngl 99 -fa 1`) | 6,070.3 t/s *(pp4096)* | 128.82 t/s | 129.21 t/s | — | 3.5431 ± 0.2009 | ~19.0 GiB |

#### Per-Prompt `/v1/chat/completions` Single-User Breakdown (`ctx = 32,768`, `TCP_NODELAY` SSE)

| Workload | Lossless Default (`--spec-margin 0.0`) | Opt-In Margin (`--spec-margin 0.7..0.8`) | Notes |
|---|---:|---:|---|
| **Code Edit / Refactoring (`768` tok, `effort=0`)** | **798.4 tok/s** *(8.92 tok/rnd)* | **890.6 tok/s** *(9.73 tok/rnd)* | `w <= 16` MTP + O(1) `SuffixHashTable` continuation |
| **Rust LRU Cache + Unit Tests (`1,024` tok, `effort=0`)** | **568.5 tok/s** *(5.33 tok/rnd)* | **700.7 tok/s** *(**1,001.2 tok/s** across tok `512..1024`, `12.80 tok/rnd`)* | Crosses `1,000+ tok/s` single-user sustained in structured test blocks |
| **Python LRU Cache (`512` tok, `effort=0`)** | **494.7–498.9 tok/s** | **539.0–557.5 tok/s** | ASCII/code-weighted `32K` MTP shortlist (`68.9–73.6%` accept) |
| **Structured Fact List (`512` tok, `effort=0`)** | **301.3 tok/s** | **649.6–735.1 tok/s** | Zero-VRAM 1-row FP8 unembed dot check (`~0.15 us`) |
| **Technical Explainer (`512` tok, `effort=0`)** | **284.0 tok/s** | **364.7–384.4 tok/s** | `5/5` bit-exact greedy parity when `--spec-margin 0.0` |
| **Creative Short Story (`512` tok, `effort=0`)** | **252.4 tok/s** | **341.0–375.2 tok/s** | Open-ended high-entropy narrative |
| **Code (`512` tok, `effort=high`)** | **379.7 tok/s** | **502.2–511.7 tok/s** | Full `<\|content_thinking\|>` chain-of-thought reasoning |
| **Fact List (`512` tok, `effort=high`)** | **285.9 tok/s** | **350.2–370.3 tok/s** | Full `<\|content_thinking\|>` chain-of-thought reasoning |

### 2. High-Concurrency Continuous Batching (`--slots 64 --ctx 4096`, `64 × 256 = 16,384` Tokens/Burst)

Measured with 64 simultaneous async streaming `/v1/chat/completions` clients against a single RTX 5090
(`28,670 MiB / 32,607 MiB` VRAM = `3.9 GiB` free headroom, `~326 W` board power), matching Saylek's exact
64-request × 256-token methodology (`temperature = 1.0, top_p = 0.95`, `reasoning_effort = "none"`):

| Workload (`64` concurrent × `256` tok) | **`lunatic-local` (`temp=1.0, top_p=0.95`)** | **`lunatic-local` (`temp=0.0` greedy)** | Saylek (`Basalt` + `Qwen4-35B-A3B` + `DFlash 2`, `temp=1.0, top_p=0.95`) | vs Saylek (`temp=1.0`) |
|---|---:|---:|---:|---:|
| **Code: Python LRU cache + tests** | **1,834.6 tok/s** *(1,826.7 e2e, **76 ms** TTFT p50)* | **2,490.1 tok/s** *(16,384 tok in 6.63s)* | 1,323 tok/s | **+38.7%** *(+512 tok/s)* |
| **JSON: 25 customer records** | **1,692.1 tok/s** *(1,684.7 e2e, **135 ms** TTFT p50)* | **2,472.8 tok/s** *(16,384 tok in 6.66s)* | 1,251 tok/s | **+35.3%** *(+441 tok/s)* |
| **Prose: 400-word reflective essay** | **1,808.0 tok/s** *(1,799.2 e2e, **92 ms** TTFT p50)* | **2,486.5 tok/s** *(16,384 tok in 6.64s)* | 1,181 tok/s | **+53.1%** *(+627 tok/s)* |
| **64 *Distinct* Coding Prompts (no shared prefix)** | **1,592.2 tok/s** *(1,572.7 e2e, **180 ms** TTFT p50)* | — | — | Ragged Tensor-Core prefill |

#### Concurrency Scaling on the Same `--slots 64` Server (`Distinct Prompts`, `temp=1.0, top_p=0.95`)

| Concurrency | Aggregate Decode | End-to-End Wall | Per-User Speed | Median TTFT (`p50`) |
|---:|---:|---:|---:|---:|
| **`c = 1`** *(greedy DSpark fast path)* | **470.8 tok/s** *(512 tok)* | **452.0 tok/s** | **470.8 tok/s** | **47 ms** |
| **`c = 4`** *(distinct, `temp=1.0`)* | **330.2 tok/s** | 325.8 tok/s | **82.6 tok/s** | **103 ms** |
| **`c = 8`** *(distinct, `temp=1.0`)* | **519.1 tok/s** | 513.8 tok/s | **64.9 tok/s** | **112 ms** |
| **`c = 16`** *(distinct, `temp=1.0`)* | **794.9 tok/s** | 785.0 tok/s | **49.7 tok/s** | **86 ms** |
| **`c = 32`** *(distinct, `temp=1.0`)* | **1,046.7 tok/s** | 1,032.4 tok/s | **32.7 tok/s** | **141 ms** |
| **`c = 64`** *(64 distinct prompts, `temp=1.0`)* | **1,592.2 tok/s** | 1,572.7 tok/s | **24.9 tok/s** | **180 ms** |

Key RTX 5090 `sm_120a` architectural highlights:
- **`3.44×` faster `tg128` (`597.2` vs `173.7 tok/s`), up to `798.4 tok/s` lossless (`890.6–1,001.2 tok/s` with `--spec-margin 0.7`) single-user streaming, and `19,380 MiB` Serve VRAM** via pre-captured `w ∈ {1..8, 10, 12, 16}` 1-sync `verify(w) -> commit -> draft` CUDA Graphs (`w = 16` verifies 2× tokens in `10.16 ms` vs `8.29 ms` at `w = 8`), O(1) 2-way associative `SuffixHashTable`, dedicated 9-warp `ink2_attn_res_dual_2304` (`REG:96, STACK:0`) with register-fused `ShortConv`, cluster-free parallel-token FP8 loop controllers (`8.9 us`), post-MoE side-stream L2 prefetch (`ink2_l2_prefetch_paced`), factored `[768, 5120]` MTP Markov RNN (`0.40 ms` draft), and ASCII/code-weighted `32K` shortlist.
- **`1,692–1,835 tok/s` (`temp=1.0`) and `2,473–2,490 tok/s` (`temp=0.0`) at `c = 64` concurrent requests in `28.0 GiB` VRAM** via uniform FP8 E4M3 ring SWA (`cache_mode = 3`, `-50%` per-slot SWA memory), `ink2_mslot_bind_step` CUDA-graphed slot pointer binding, 512-pair `SM120` Tensor-Core MoE (`ink2_moe_prep_fused` + `NVFP4`/`MXFP8` `m8`), `DtoD` duplicate-prefix slot cloning, and on-GPU 256-candidate bitonic nucleus sampling (`ink2_sample_rows_f32`, `STACK:0`).
- **Zero `cuBLAS` / zero CUDA Toolkit runtime dependency (`glibc <= 2.35`)**: 100% self-contained embedded `sm_120a` cubins talking directly to `dlopen("libcuda.so.1")`.

### 3. 512K Long-Context (`FP8 E4M3` Global KV, `--ctx 524288`) on Single 32 GB RTX 5090

By default (`--kv-bf16` to opt out; `--ctx > 196608` also auto-clamps default `chunk` to `1024`), `lunatic-local` stores the 8 global LLM visits' clipped K (`16× K`) and RMS-normed V (`32× V`) in hardware `FP8 E4M3` (`20 KiB/tok` total incl. MTP, zero saturation) and switches global prefill attention past 16,384 keys to double-buffered 64-key `QMMA.SF.16832` FP8 Tensor Cores:

| Context Depth | Engine / Mode | NIAH (`739184` @ 25% depth) | Tail Prefill (t/s) | Decode + DSpark (t/s) | Plain Decode (t/s) | VRAM (`cuMemGetInfo`) |
|---:|---|:---:|---:|---:|---:|---:|
| **128K** (`131,072` tok) | **`lunatic-local` CUDA (`--ctx 135168`, default `kv_fp8` + `FP8` FA2)** | **PASS** *(exact)* | **9,360.5** *(**10,483.0** avg, 12.50s)* | **211.81** *(47.8% acc)* | **84.87** | **19.71 GiB** |
| **128K** (`128,000` tok) | `llama.cpp` `9452452` CUDA (`-ctk q8_0 -ctv q8_0`) | — | 1,315.5 | — | 93.56 | ~23.5 GiB |
| **512K** (`520,000` tok) | **`lunatic-local` CUDA (`--ctx 524288`, default `kv_fp8` + `FP8` FA2)** | **PASS** *(exact)* | **4,048.3** *(**6,070.2** avg, 85.67s)* | **115.30** *(50.5% acc)* | **41.83** | **26.57 GiB** |
| **512K** (`520,000` tok) | `llama.cpp` `9452452` CUDA (`-ctk q8_0 -ctv q8_0`) | — | 323.3 | *OOM (`+2.58 GiB`)* | 52.70 | ~30.5 GiB *(plain)* |

At **520,000 tokens** on a single 32 GB RTX 5090, `llama.cpp` + DSpark runs out of VRAM while `lunatic-local` fits the full model + DSpark in **`26.57 GiB`** (`> 5.3 GiB` free headroom!), prefills **`12.5×` faster** (`4,048.3` tail / `6,070.2` avg vs `323.3 tok/s` via `12`-warp `3:1` GQA `KT=64` `QMMA.SF.16832` FP8 FlashAttention), and decodes **`2.19×` faster** (`115.30` vs `52.70 tok/s`).

### CUDA CLI & Environment Tuning Knobs

| Flag / Variable | Default | Description |
|---|---|---|
| `--slots N` / `LUNATIC_SLOTS` | `1` | Allocate `N` (`1..64`) concurrent KV + `ShortConv` sequence slots (auto-caps per-slot context to fit VRAM; preserves `c = 1` greedy DSpark fast path). |
| `--spec-margin F` / `INK_SPEC_MARGIN` | `0.0` *(100% lossless)* | Accept draft tokens within `F` logits (`e.g. 0.7`) of greedy `max_logit` via 1-row FP8 unembed dot check (`700–1,001 tok/s` single-user). |
| `INK_NO_PREFIX_CACHE` | `0` | Set `1` to disable pinned-host zero-VRAM chunk-boundary `PrefixCache`. |
| `INK_NO_W16` | `0` | Set `1` to cap speculative verification graphs at `w <= 8` instead of super-wide `w <= 16` + `SuffixHashTable`. |
| `INK_ASCII_SL_BONUS` | `1.10` | Score multiplier for printable ASCII/code byte-BPE tokens when building the `32K` `MtpShortlist` from `tokenizer.json`. |
| `--tp 1\|2` / `LUNATIC_TP` | `1` | Shard inference across `1` or `2` CUDA GPUs via zero-NCCL PCIe posted-write CUDA Graphs (`PeerBarPush` / `HostMappedPush`). |
| `--devices d0[,d1]` / `LUNATIC_DEVICES` | *auto co-quadrant* | Explicit CUDA device ordinals (defaults to auto-detecting a co-root-complex PCIe GPU pair when `--tp 2`). |
| `--ple <path>` / `LUNATIC_PLE_PATH` | *sibling shard-2* | Explicit Qwen4 PLE/Engram GGUF shard path (e.g. standalone `engram/*.gguf_file` for `Swift-Qwen4-35B-A3B` GGUFs); `--ple-gpu`/`--ple-cpu` still override auto VRAM placement (which checks actual PLE byte size per card at both `TP=1` and `TP=2`). |

## Benchmarks (NVIDIA GeForce RTX 5060 Ti 16GB — 1× 16 GB `TP=1` & 2× 32 GB PCIe `TP=2`, `sm_120a` CUDA)

Measured on `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`16,311 MiB` GDDR7 @ `448 GB/s` each, `sm_120a`, `36 SMs`, `32 MiB L2`, cross-socket `SYS` PCIe x8 `HostMappedPush`, driver `580.126.09`, CUDA `13.0.48`, `GLIBC <= 2.34`, `0` `compute-sanitizer --tool racecheck` hazards, `STACK:0` on `sm_120a + sm_86`) vs clean upstream `llama.cpp` `5e2a182` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`). Full architecture notes & per-quant breakdowns in [`docs/superpowers/specs/2026-12-13-rtx5060ti-16gb-benchmarks.md`](docs/superpowers/specs/2026-12-13-rtx5060ti-16gb-benchmarks.md) and step-by-step recipes ([Qwen4](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx5060ti.md), [Flint v1.1](recipes/flint-v1.1/flint-v1.1-rtx5060ti.md), [Inkling-2-Mini](recipes/inkling-2-mini/inkling-2-mini-rtx5060ti.md), [Qwen3.5](recipes/qwen35-27b/qwen35-27b-rtx5060ti.md)):

| Model Family | GPUs | Quant / Checkpoint | `pp512` (t/s) | `pp2048` (t/s) | `tg` Plain | `tg` Spec | `llama.cpp` `tg` | Speedup | Long-Ctx NIAH | VRAM / Card |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|
| **Qwen4-35B-A3B** (`56.4B`) | `1×` | `UD-IQ2_M` (2-shard) | **2,979.8** | **2,893.3** | **123.6 t/s** | **201.7 t/s** *(MTP)* | 80.0 t/s | **2.52×** | **60K PASS** (`325×` T2) | 14.3–15.1 GiB |
| **Qwen4-35B-A3B** (`56.4B`) | `2×` | `UD-IQ3_XXS` / `UD-IQ4_XS` | **3,461** / **3,073** | **4,062** / **3,793** | **166.2** / **142.2** | **234.3** / **219.0** *(MTP)* | 82.4 / 86.9 | **2.84×** / **2.52×** | **125K PASS** (`694×` T2) | 9.3 / 10.7 GiB |
| **Qwen4-35B-A3B** (`56.4B`) | `2×` | **HF `NVFP4` + `DFlash2`** | **4,012.9** | **4,777.8** | **138.5–140.1** | **220.0** *(code)* / **339.4** *(JSON)* | *N/A* | **Up to 339.4 t/s** | **124K PASS** | 11.3 GiB *(11.9 @ 128K)* |
| **Flint v1.1** (`39.8B`) | `1×` | `UD-IQ2_XXS` / `UD-Q2_K_XL` | **3,654** / **3,599** | **3,688** / **3,666** | **179.1** / **170.5** | — | 126.9 / 119.6 | **+41.1%** / **+42.5%** | — | 11.8 / 13.0 GiB |
| **Flint v1.1** (`39.8B`) | `2×` | **`NVFP4`** | **4,057.5** | **5,116.9** | **221.7 t/s** | — | 117.2 t/s | **1.89×** | **118K PASS** (`10.6×` T2) | 11.0 GiB *(11.6 @ 128K)* |
| **Inkling-2-Mini** (`26.1B`) | `1×` | GGUF `UD-IQ3_XXS` + `dspark` | **2,105.3** | **2,440.1** | **73.6 t/s** | **123.0 t/s** *(DSpark)* | 66.9 t/s | **1.84×** | — | 14.1 GiB |
| **Inkling-2-Mini** (`26.1B`) | `2×` | GGUF `UD-IQ4_XS` / **HF + `mtp`** | **2,770** / **3,203** | **3,657** / **4,052** | **111.0** / **111.3** | **217.4** / **251.0** | 34.8 *(OOM spill)* | **6.25×** / **7.21×** | **124K PASS** (`126.1 t/s` @ 121K) | 10.1 / 10.8 GiB |
| **Qwen3.5** (`9B` / `27B`) | `1×` | `9B Q8_0` / `27B UD-IQ2_XXS..Q3_K_S` | **3,478** / **1,038** | 3,381 / **1,009** | **47.5** / **41.0–33.1** | — | 47.1 / 34.6–30.6 | **+0.9%** / **+8.2%..+18.5%** | — | 8.7 / 9.3–12.8 GiB |
| **Qwen3.5-27B** (`26.9B`) | `2×` | `IQ4_XS` / `Q4_K_M` / `Q6_K` | **1,439** / **1,301** / **1,057** | 1,534 / 1,382 / 1,122 | **49.0** / **44.3** / **34.6** | — | 26.8 / 24.2 / 18.6 | **1.83×–1.86×** | **114K PASS** (`IQ4_XS`) | 8.3 / 9.1 / 11.6 GiB |

## Benchmarks (NVIDIA GeForce RTX 3090 — 1× 24 GB `TP=1` & 2× 48 GB PCIe-Only `TP=2`, `sm_86` CUDA)

Measured on an AMD EPYC 7262 PCIe Gen4 host with **NVIDIA GeForce RTX 3090** GPUs (24 GB GDDR6X @ `936 GB/s` each, CC `8.6` / `sm_86`, standard `NODE` Root Complex PCIe topology with **no NVLink and no P2P BAR access**, driver `620.70.10`, CUDA `13.5`) across **both** native HuggingFace safetensors (`thinkingmachines/Inkling-2-Mini` + `mtp.safetensors`) and `.gguf`/`.qsc` (`unsloth/Inkling-2-Mini-GGUF`: `Inkling-2-Mini-UD-IQ4_XS.gguf` + `dspark-Inkling-2-Mini-Q8_0.gguf`) against clean upstream `llama.cpp` `65c9b15` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`). See [`recipes/inkling-2-mini/inkling-2-mini-rtx3090.md`](recipes/inkling-2-mini/inkling-2-mini-rtx3090.md) for reproduction commands.

### 1. Single-Card (`1× RTX 3090`, `TP=1`) & Dual-Card PCIe (`2× RTX 3090`, `TP=2`) Decode, Prefill & PPL (`ctx = 32,768`)

| GPUs | Engine / Checkpoint | `pp512` (t/s) | `pp4096` (t/s) | `tg128` Lossless | `tg512` Lossless | Plain (`m=1`) | PPL (`README.md` 1400 tok) | VRAM / Card |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (HF native + `mtp.safetensors`)** | **2,513.7** | **3,525.9** *(**1.58×**)* | **229.43 t/s** *(4.36 ms/tok)* | **161.83 t/s** | **91.19 t/s** | **6.5916** *(5/5 exact)* | **18.26 GiB** *(19.15 @ 32K)* |
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`UD-IQ4_XS.gguf` + `dspark-Q8_0.gguf`)** | **2,558.1** | **3,570.1** *(**1.60×**)* | **218.87 t/s** *(4.57 ms/tok)* | **134.11 t/s** | **92.47 t/s** | **6.5286** *(5/5 exact)* | **16.74 GiB** *(17.64 @ 32K)* |
| **1× 3090** | `llama.cpp` `65c9b15` CUDA + DSpark (`llama-server`, best `n_max=3`) | 2,506.1 | 2,233.9 | 112.63 t/s *(83.12 @ `n_max=8`)* | — | 88.24 t/s | ~6.53 | ~19.8 GiB |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`HostMappedPush` + DMA FP8, HF + `mtp`)** | **2,950.7** | **4,113.6** *(**7.88×**)* | **291.43 t/s** *(3.43 ms/tok)* | **218.99 t/s** | **109.94 t/s** | **6.6135** | **10.05 GiB** *(10.93 @ 32K)* |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`HostMappedPush` + DMA FP8, `UD-IQ4_XS.gguf`)** | **2,997.3** | **4,118.5** *(**7.89×**)* | **291.06 t/s** *(3.44 ms/tok)* | **160.24 t/s** | **110.08 t/s** | **6.5462** *(5/5 exact)* | **9.29 GiB** *(10.19 @ 32K)* |
| **2× 3090** (PCIe) | `llama.cpp` `65c9b15` CUDA (`-sm row` tensor parallel) | *Fails to load* | *Fails to load* | *`CUDA0 does not support split buffers`* | — | — | — | — |
| **2× 3090** (PCIe) | `llama.cpp` `65c9b15` CUDA (`-sm layer` pipeline split) | 543.2 | 521.9 | *OOM w/ DSpark @ 32K* | — | 27.98 t/s | — | ~11.5 GiB |

### 2. Long-Context NIAH (`128K` on `1× 3090` & `512K` on `2× 3090`) and Multi-Slot Serving

| Configuration | Workload | Result / Accuracy | Throughput | VRAM / Card |
|---|---|---|---|---:|
| **1× RTX 3090 (`--tp 1 --ctx 135168`)** | **128K NIAH (`131,072` tok, `kv_fp8`)** | **PASS** (`"739184"`) | **2,054.1 t/s** prefill, **121.63 t/s** `tg128` (`46.3 t/s` plain) | **21.09 GiB** |
| **2× RTX 3090 (`--tp 2 --ctx 524288`)** | **512K NIAH (`520,000` tok, `kv_fp8`)** | **PASS** (`"739184"`) | **1,314.9 t/s** avg prefill, **57.23 t/s** `tg128` @ `507K` (`21.0 t/s` plain) | **15.52 GiB** |
| **1× RTX 3090 (`--tp 1 --slots 16 --ctx 4096`)** | **16-Concurrent HTTP `/v1/chat/completions`** | `16 × 128 = 2,048` tok | **522.6 tok/s** e2e wall-clock | **20.75 GiB** *(21,251 MiB)* |
| **2× RTX 3090 (`--tp 2 --slots 64 --ctx 4096`)** | **64-Concurrent HTTP `/v1/chat/completions`** | `64 × 128 = 8,192` tok | **667.1 tok/s** (`temp=1.0, top_p=0.95`) / **633.2 tok/s** (`temp=0.0`) | **15.14 GiB** *(15,505 MiB)* |

Key RTX 3090 (`sm_86`) & PCIe `TP=2` architectural highlights:
- **Lossless `2 * E2M1 -> int8` Ampere `IMMA.16816` (`284 TOPS`) + branchless SIMD `E4M3x2 -> F16x2/BF16x2`**: Evaluates `NVFP4` MoE weights (`L0..19` in both HF safetensors and `UD-IQ4_XS.gguf`) at full integer Tensor Core rate with dual-tile `b`-operand reuse (`102 µs` `w13_m8`, `54 µs` `w2_m8`) and zero-shuffle shared-memory `HMMA.16816` prefill (`STACK:0, LOCAL:0` across every `sm_86` kernel).
- **Zero-NCCL 1-Shot Posted-Write PCIe `TP=2` Inside CUDA Graphs (`tp_comm.cu`)**: Auto-detects co-quadrant PCIe GPU pairs and benchmarks P2P BAR (`PeerBarPush`) vs portable pinned host DRAM (`HostMappedPush`), executing all 96 per-step BF16 all-reduces + 16-byte vocab-parallel argmax packet reduction completely inside captured `w <= 16` CUDA Graphs with zero per-layer host CPU syncs (`0` Hazards under `compute-sanitizer --tool racecheck`).
- **Lossless Sub-Block `K`-Splitting for GGUF Superblocks**: Automatically re-packs `256`-element `IQ4_XS` rows into lossless `32`-element `IQ4_NL` blocks whenever a `TP=2` `K`-dimension split (`1152 / 2 = 576`) straddles a 256-element superblock boundary (`5/5` bit-exact greedy parity, `PPL = 6.5462` vs `6.5286`).

### 3. Qwen4-35B-A3B (`qwen4exp`, 35B MoE + 20.5B Engram PLE + 2B MTP, `UD-IQ4_XS`) on `1×` & `2×` RTX 3090

Measured on the identical AMD EPYC 7262 + RTX 3090 PCIe host against clean upstream `llama.cpp` `0a59041` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`). At `TP=2`, `lunatic-local` automatically shards all **20.5 billion** Layer-1 PLE n-gram parameters across both GPUs (`VramSharded`, `~5.76 GiB/card`, zero NVMe I/O) while keeping `TP=1` inside 24 GB via 16-worker parallel `HostPread` (`0 GiB` extra VRAM). Full-rate `284 TOPS` magic-seeded `BK=128` `IMMA.16832.S32.S8` dense/MoE + `IMMA.16816` `Q6_K` prefill, SMEM-grid `IQ3_S`/`IQ3_XXS` unpack, two-pass `C = 32` WY Tensor-Core GDN, parallel QSA indexer prep + `[M-tiles, pool-tiles]` L2-reused Tensor-Core sparse attention + warp-histogram top-K, `chunk=2048` on 20+ GiB cards, vectorized `float4` HC norm + `BF16` HC gates, `Q6KP` bit-plane screened exact `lm_head`, 2-row/warp `L2::256B` `M=2..4` GEMV, and full-duplex 4-slice pipelined Copy-Engine DMA `FP8 E4M3` + `FAST_RELEASE` write-combined `HostMappedPush` PCIe AllReduce deliver a **100% clean sweep over `llama.cpp` across both `1×` and `2×` RTX 3090 on prefill (`+45%`–`+73%`) and decode (`+34%`–`2.56×`), plus `500K` NIAH PASS at `5,622–5,861 t/s`**. See [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md`](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rtx3090.md).

| GPUs | Engine / PLE Mode | `pp512` | `pp2048` | `tg128` Lossless MTP | Plain (`m=1`) | `125K` Sparse-QSA NIAH & Turn-2 Prefix Cache | PPL (`README.md`) | VRAM / Card |
|---:|---|---:|---:|---:|---:|---|---:|---:|
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`Qwen4 UD-IQ4_XS`, `HostPread` PLE, `nd=2`)** | **4,900.5 t/s** *(**+61.1%**!)* | **6,070.7 t/s** *(**+72.7%**! `chunk=2048`)* | **256.1 t/s** *(**+95.0%**!, 24/24)* | **176.1 t/s** *(**+34.1%**!, 24/24)* | **PASS** (`582139`, **4,793 t/s** `125K` pf [`26.1s`], **217 t/s** dec, **46.2 ms** TTFT) | **6.0972** | **21.31–22.38 GiB** |
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`Swift-Qwen4 GSQ-RCO IQ3_S`, `HostPread` PLE, `nd=2`)** | **4,594.2 t/s** | **5,751.2 t/s** *(auto `chunk=2048`)* | **272.7 t/s** | **194.8 t/s** *(24/24)* | **PASS** (`582139`, **4,578 t/s** `125K` pf [`27.3s`], **208 t/s** dec, **49.5 ms** TTFT) | — | **17.15–18.12 GiB** |
| **1× 3090** | `llama.cpp` `0a59041` CUDA (`llama-bench -ngl 99 -fa 1`) | 3,041.0 t/s | 3,515.4 t/s | — | 131.35 t/s | — | ~6.10 | ~20.2 GiB |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`Qwen4 UD-IQ4_XS`, `VramSharded` PLE, `nd=2`)** | **5,698.3 t/s** *(**+45.3%**!)* | **7,225.5 t/s** *(**+47.1%**!)* | **336.5 t/s** *(**2.56×**!, 24/24)* | **211.9 t/s** *(**+61.1%**!, 24/24)* | **PASS** (`582139`, **6,497 t/s** `125K` [`19.2s`], **36.9 ms** TTFT; **`500K` PASS** `5,622 t/s` [`88.9s`], `43.6 ms` TTFT) | **6.1461** | **16.84–17.41 GiB** *(15.24 @ 500K)* |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`Swift-Qwen4 GSQ-RCO IQ3_S`, `VramSharded` PLE, `nd=2`)** | **5,480.5 t/s** | **7,036.9 t/s** | **315.1 t/s** *(24/24 vs plain)* | **247.7 t/s** | **PASS** (`582139`, **6,335 t/s** `125K` [`19.7s`], **39.1 ms** TTFT; **`500K` PASS** `5,861 t/s` [`85.3s`], `186 t/s` dec, `41.8 ms` TTFT!) | — | **14.85–15.37 GiB** *(18.55 @ 500K `VramSharded`!)* |
| **2× 3090** (PCIe) | `llama.cpp` `0a59041` CUDA (`-sm row` / `-sm layer`) | 3,921.0 t/s | 4,912.6 t/s | *`-sm row` fails to load* | 131.54 t/s *(0% scaling)* | — | — | ~15.8 GiB |

Live HTTP E2E verified on `2× RTX 3090` (`TP=2`, `VramSharded` PLE, `16,731 MiB / card` @ `ctx=32K`): `/v1/chat/completions` **`133.8 tok/s`** greedy / **`90.0 tok/s`** sampled, SSE early-disconnect + `/v1/messages` (`17*19=323`) in **`133.5 ms`**, `/v1/decisions` (`3` Qs sharing GPU `PrefixSlot`) in **`360.4 ms`** (`120 ms/q`), and `/v1/systemone` (`2` Qs) in **`263.8 ms`**.

### 3b. Hybrid Multi-GPU `PP × TP` (`4×`–`8×` RTX 3090) & Qwen3.8-Flash-Next (`Q8_0`, 180B / 6B Active, `256K` Context)

Native zero-`NCCL` hybrid Pipeline-Parallel × Tensor-Parallel (`--pp 2..8 --tp 1..2`) scales `Qwen4` and `Qwen3.8-Flash-Next` linearly across PCIe-only clusters using lock-free dual-ring coherent Copy-Engine DMA `PpLink` + graphed decode handoffs, weighted MTP stage partitioning (`16/17/15+MTP` on `6× 3090`, `12/13/12/11+MTP` on `8× 3090`), lifetime-aliased `Q4Scratch` pools (auto `chunk=1024` @ `256K` on `6× 3090`, `chunk=2048` on `7× 3090`), direct `cp.async.cg` `Q8_0` + L2-co-resident MoE `IMMA32` grids (`-33.8%` MoE prefill), full-rate `142 TFLOPS` `HMMA.16816.F16.F16` QSA indexers (`4.04×` faster `250K` decode `qsa_idx_sc`, `-38.7%` prefill `qsa_idx_sc`), 2-pass SMEM-cached `q4_qsa_idx_topk_fp16` (`-40%`), 4×-MLP burst KV sparse attention (`-36.2%` `qsa_attn`), 512-thread 4-stream-parallel `q4_hc_up_mix_q8_lr320` + BF16 `d_xn` `q4_hc_gate_mix_q8_v4`, zero-sync register-resident `inter=320` `Q8_0` MoE `w2`, per-rank parallel weight loading (`~64 s` for 125 GiB), adaptive `k ∈ {1,2,3}` MTP + suffix-automaton `k=3` verification, and async `ple_stream` distributed `VramSharded` PLE (`PpPleComm`). On live **`unsloth/Qwen3.8-Flash-Next-Q8_0`** (`180B / 6B` active + external `Q8_0` MTP, **`ctx = 262,144`**): **`6×` RTX 3090 (`PP=3 × TP=2`)** reaches **`118.5 t/s` plain / `226.5–228.6 t/s` 1024-tok code / `193.2 t/s` prose / `180.0 t/s` sampled (`temp=0.7`) / `196.5 t/s` @ `88K` / `196.1 t/s` @ `220K` / `9,535–9,617 tok/s` full `250K` prefill (`25.99–26.22 s`, +53.0%!) / `207.1 t/s` depth decode @ `250K` context** (`250K` NIAH PASS, `63.6–66.9 ms` Turn-2 cached TTFT, `23.22 GiB/card`), while **`7×` RTX 3090 (`PP=7 × TP=1`, `chunk=2048`)** hits **`15,526 tok/s` full `250K` prefill (`16.10 s`, +26.0%!, `250K` NIAH PASS, `84.9–86.1 ms` Turn-2 TTFT, `133–140 t/s` depth decode, `20.62 GiB/card`)**. On `Qwen4-35B-A3B` `125K` NIAH, `4×` RTX 3090 hits **`17,292–17,457 tok/s` (`7.16 s`, `91.1%` linear scaling over `1×`)** at `PP=4 × TP=1` and **`11,479 tok/s` / `286.1 t/s` depth MTP decode** at `PP=2 × TP=2` (`+89.1%` via async `ple_stream`); `6×` (`PP=3 × TP=2`) hits **`15,349 tok/s` (`8.14 s`) / `297.6 t/s` depth MTP decode**. See [`recipes/qwen38-flash-next/qwen38-flash-next-8x-rtx3090.md`](recipes/qwen38-flash-next/qwen38-flash-next-8x-rtx3090.md) and [`docs/superpowers/specs/2026-12-15-rtx3090-qwen38-flash-next-optimization-loop.md`](docs/superpowers/specs/2026-12-15-rtx3090-qwen38-flash-next-optimization-loop.md).

### 4. RecursiveSI Flint v1.1 (`flint`, 39.8B / 2.5B active NVFP4 MoE, SWA-513 + Global NoPE + `attn_sinks`) on `1×` & `2×` RTX 3090

Measured on the identical AMD EPYC 7262 + RTX 3090 PCIe host on `ggml-org/Flint-v1.1-GGUF:Flint-v1.1-NVFP4.gguf` against clean upstream `llama.cpp` `0a59041` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`). Portable pinned-host `token_embd` + `Q8_0` KV keeps the full 39.8B NVFP4 model + **128K context** inside a single 24 GB RTX 3090 (`22.83 GiB`), while lossless W4A8 `IMMA32` NVFP4 dense + warp-shuffle `SHFL.IDX` `HMMA.16816.F32.BF16` `BK=64` MoE prefill, 8-warp `exp2f` FlashAttention-2 prefill, and full-duplex 4-slice Copy-Engine DMA `FP8 E4M3` + `FAST_RELEASE` PCIe AllReduce outperform `llama.cpp` (`cuBLAS`) by **`+26%`–`+41%` on `pp4096` and `+50%`–`+67%` on decode with zero `cuBLAS`**. See [`recipes/flint-v1.1/flint-v1.1-rtx3090.md`](recipes/flint-v1.1/flint-v1.1-rtx3090.md).

| GPUs | Engine / Mode | `pp512` | `pp4096` | `tg` Short | `tg128 @ 512` | `tg128 @ 4096` | `64K / 128K` NIAH & Turn-2 Prefix Cache | VRAM / Card |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`flint` NVFP4)** | **4,833.2 t/s** | **6,492.6 t/s** *(**+41.2%**!)* | **234.33 t/s** *(4.27 ms/tok, **+49.9%**)* | **219.79 t/s** | **196.50 t/s** | **64K PASS** (`72.2 t/s`) & **128K PASS** (`44.6 t/s`, `22.83 GiB`); Turn-2 `4K` **58.7 ms** (**24.1×** TTFT) | **21.30 GiB** *(22.83 @ 128K)* |
| **1× 3090** | `llama.cpp` `0a59041` CUDA (`llama-bench`) | 4,836.0 t/s | 4,597.0 t/s | 156.32 t/s | — | — | — | 21.07 GiB |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`HostMappedPush` + DMA FP8)** | **5,626.1 t/s** *(**+18.7%**!)* | **7,849.3 t/s** *(**+26.0%**!)* | **260.59 t/s** *(3.84 ms/tok, **+67.3%**)* | **239.42 t/s** | **215.81 t/s** | **128K PASS** (`978.1 t/s` pf, `47.8 t/s` dec); Turn-2 `4K` **52.6 ms** (**34.3×** TTFT, `48/48` exact) | **10.79 GiB** *(11.52 @ 128K)* |
| **2× 3090** (PCIe) | `llama.cpp` `0a59041` CUDA (`-sm row` / `-sm layer`) | 4,738.2 t/s | 6,228.5 t/s | *`-sm row` fails to load* | 155.79 t/s *(0% scaling)* | — | — | ~11.0 GiB |

Live HTTP E2E verified on `2× RTX 3090` (`TP=2`, `11,361 MiB / card` @ `ctx=32K`): `/v1/chat/completions` (greedy + sampled + SSE early disconnect recovery), `/v1/messages` (`"Red Planet?" -> "Mars"`), `/v1/decisions` (`3` Qs in **`328.5 ms`**, `65.5%` shared-state prefix cache hit, `is_billing=0.9967`, `team=billing 0.9999`), and `/v1/systemone` (`3` Qs in **`329.1 ms`**, `team=engineering 0.9992`).

### 5. Qwen3.5-27B / Qwen3.8-27B (`qwen35`, 26.9B Dense/GDN Hybrid, `IQ4_XS`) on `1×` & `2×` RTX 3090

Measured on the identical AMD EPYC 7262 + RTX 3090 PCIe host on `unsloth/Qwen3.5-27B-GGUF:Qwen3.5-27B-IQ4_XS.gguf` (`13.94 GiB`) against clean upstream `llama.cpp` `0a59041` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 -ngl 99 -fa 1`). Full-rate `284 TOPS` magic-seeded `BK=128` `IMMA.16832.S32.S8` prefill, two-pass `C = 32` WY Tensor-Core GDN (`q4_gdn_wy32_{prep,scan}`), 4-`PRMT` `IQ4_NL`, `Q6KP` bit-plane screened exact `lm_head`, fused `M = 1` GDN + `1024`-thread RMSNorm, and full-duplex 4-slice Copy-Engine DMA `FP8 E4M3` + `FAST_RELEASE` write-combined `HostMappedPush` PCIe AllReduce **beat `llama.cpp` on decode across both `1×` (`52.94` vs `51.22 t/s`, `+3.4%`) and `2×` (`84.79` vs `51.39 t/s`, `+65.0%`) as well as `2×` `pp512` (`2,301` vs `1,907 t/s`, `+20.6%`)**, fitting `64K` NIAH in `17.09 GiB` (`1× 3090`) and `128K` multi-turn NIAH in `9.88 GiB / card` (`2× 3090`, `122.6×` faster Turn-2 prefix cache!) while `llama.cpp -sm row` fails to load. See [`recipes/qwen35-27b/qwen35-27b-rtx3090.md`](recipes/qwen35-27b/qwen35-27b-rtx3090.md).

| GPUs | Engine / Mode | `pp512` | `pp2048` | `tg` Short | `tg128 @ 512` | `tg128 @ 2048` | Long-Context NIAH & Turn-2 Prefix Cache | VRAM / Card |
|---:|---|---:|---:|---:|---:|---:|---|---:|
| **1× 3090** (`TP=1`) | **`lunatic-local` CUDA (`qwen35`, `BK=128 IMMA` + `WY32` + `Q6KP`)** | **1,734.8 t/s** | **1,773.7 t/s** | **52.94 t/s** *(18.89 ms/tok, **+3.4%**!)* | **52.45 t/s** | **51.10 t/s** | **64K PASS** (`52.6K` tok, `"COBALT-7391-QUARTZ"` + `"8842"`, `17.09 GiB`, auto `Q8_0` KV) | **15.46 GiB** *(17.09 @ 64K)* |
| **1× 3090** | `llama.cpp` `0a59041` CUDA (`llama-bench`) | 1,909.6 t/s | 1,886.9 t/s | 51.22 t/s | — | — | — | ~15.4 GiB |
| **2× 3090** (`TP=2` PCIe) | **`lunatic-local` CUDA (`HostMappedPush WC` + 4-Slice DMA FP8 + `Q6KP`)** | **2,300.8 t/s** *(**+20.6%**!)* | **2,557.8 t/s** | **84.79 t/s** *(11.79 ms/tok, **+65.0%**!)* | **83.34 t/s** | **80.54 t/s** | **128K PASS** (`94.6K` tok `"AMBER-4082-NOVA"`; Turn-2 `"5519"` **`1.44 s` = `122.6×` faster** via `Q35PrefixSlot`!) | **7.91 GiB** *(9.88 @ 128K)* |
| **2× 3090** (PCIe) | `llama.cpp` `0a59041` CUDA (`-sm row` / `-sm layer`) | 1,907.1 t/s | 2,665.1 t/s | *`-sm row` fails to load* | 51.39 t/s *(0% scaling)* | — | — | ~7.9 GiB |

Live HTTP E2E verified on `2× RTX 3090` (`TP=2`, `--ctx 131072`, `10,121 MiB / card` = `9.88 GiB / card`): `/v1/chat/completions`, `/v1/messages`, `/v1/decisions` (`3` Qs in **`611.0 ms`**, **`61.8%`** shared-state prefix cache hit, `disk_full=0.9881`, `action=clean_logs 0.9987`, `severity=0.9946`), and `/v1/systemone` (`2` Qs in **`536.2 ms`**, `sentiment=positive 0.9979`, `escalate=0.0161`).

### 6. Native Speech-to-Text / ASR Audio Models on `1×` RTX 3090 (`sm_86`, `TP=1`, Zero `cuBLAS`)

Native zero-`cuBLAS` CUDA (`sm_86` + `sm_120a`) speech-to-text inference (`lunatic-local transcribe`, `lunatic-local serve` `/v1/audio/transcriptions`, `perf_cohere_asr`, `perf_nemotron_asr`, `perf_whisper`) loads official HuggingFace `model.safetensors` checkpoints directly with on-the-fly quantization (`bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`, or `<enc>:<dec>`), automatic `.asrc` packed weight caching, 128B-coalesced double-buffered `cp.async.cg` `HMMA.16816.F32.F16` encoder GEMMs, register-only-softmax Tensor-Core FlashAttention-2, Split-K FlashDecoding cross-attention (`5.2×` speedup on Whisper), pure `__dp4a` `L2::256B` decoder GEMVs with fused attention-to-`Q8_0` quantization, exact RNN-T frame word timestamps (Nemotron), and full CUDA Graph capture (`STACK:0 LOCAL:0`, `0` `racecheck` hazards). Also includes the GPU-verified Mamba-2 SSM step kernel (`asr_nem_mamba2_step`, `< 1e-5` max err vs CPU) for `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`.

| Audio Model (`1×` RTX 3090, `TP=1`) | `--quant` | VRAM | `10.02 s` EN (`total` / RTFx) | `25.68 s` EN (`total` / RTFx) | All 28 Official FLEURS Clips (`488.4 s`, 14 Langs) | Recipe |
|---|---|---:|---:|---:|---|---|
| **Cohere Transcribe 2.0 Nano (0.45B)** | **`q4_0` / `q4_1`** | **413 / 438 MiB** | **17.52 / 17.70 ms** (**571.9× / 566.0×**) | **39.94 / 40.92 ms** (**642.9× / 627.6×**) | **`0.99–1.00 s`** (**492.7×** pooled); `q8_0`/`f16`: **28/28 exact** vs PyTorch FP32 (`0.00%` diff, **449.0×**!) | [`cohere-transcribe-2.0-rtx3090.md`](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-rtx3090.md) |
| **Cohere Transcribe 2.0 Full (2.15B)** | **`q4_1` / `q8_0`** | **1.44 / 2.30 GiB** | **40.44 / 45.06 ms** (**247.8× / 222.4×**) | **81.30 / 87.73 ms** (**315.9× / 292.7×**) | **`2.07 s`** (**235.7×** pooled, `0.50%` diff); `q8_0`/`f16`: **27/28 exact** (`0.10%` diff, **217.6×**!) | [`cohere-transcribe-2.0-rtx3090.md`](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-rtx3090.md) |
| **Nemotron 3.5 ASR Streaming (0.6B)** | **`q4_1` / `f16`** | **520 / 1,331 MiB** | **17.91 / 20.93 ms** (**559.6× / 478.8×**) | **35.93 / 40.19 ms** (**714.7× / 638.9×**) | **`0.75 s`** (**647.9×–650.2×** pooled in `q4_1`/`q4_0`; `0.88 s` / **554.2×** in `f16`) | [`nemotron-3.5-asr-rtx3090.md`](recipes/nemotron-3.5-asr/nemotron-3.5-asr-rtx3090.md) |
| **Whisper Large v3 Turbo (0.81B)** | **`q4_1` / `q8_0`** | **729 / 1,058 MiB** | **60.03 / 63.40 ms** (**166.9× / 158.0×**) | **66.20 / 71.09 ms** (**387.9× / 361.3×**) | **`2.04 / 2.24 s`** (**239.1× / 218.5×** pooled); `q8_0`: **26/28 exact** vs `f16` (**2,850 tok/s** dec!) | [`whisper-v3-rtx3090.md`](recipes/whisper-v3/whisper-v3-rtx3090.md) |
| **Whisper Large v3 (1.55B)** | **`q4_1` / `q8_0`** | **1.52 / 2.10 GiB** | **119.00 / 131.31 ms** (**84.2× / 76.3×**) | **161.09 / 193.63 ms** (**159.4× / 132.6×**) | **`5.97 / 6.69 s`** (**81.8× / 73.0×** pooled); `q8_0`: **27/28 exact** vs `f16` (**423 tok/s** dec!) | [`whisper-v3-rtx3090.md`](recipes/whisper-v3/whisper-v3-rtx3090.md) |

## Benchmarks (NVIDIA RTX A6000 `sm_86`, `1×` 48 GB & `2×` 96 GB PCIe / NVLink 3.0, Zero `cuBLAS` / Zero `NCCL`)

Measured live on full-power `300 W` `2× NVIDIA RTX A6000` (`sm_86`, 84 SMs, 48 GB GDDR6/card, un-nerfed `154.1 TFLOPS` BF16→FP32 / `308.6 TOPS` INT8, PCIe Gen4 x16 & `NV4` NVLink 3.0 `112.5 GB/s`) against clean upstream `llama.cpp` `3a4d304` (`-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86`). Dynamic 48/96 GiB VRAM policies (auto `TP=1` VRAM PLE, VRAM `token_embd`, auto `chunk=2048` MoE / `1024` dense, `4` GPU `PrefixSlot`s), `ink2_w8a16_hmma_bf16_128x128` + bit-exact `NVFP4→BF16` HMMA MoE (`+73%` Inkling `pp4096`), header-cached 2-stage `IMMA.16832`, single-buffered `cp.async.cg` `qsc_moe_w13_nvfp4_hmma`, single-wave `3 CTAs/SM` `q4_gdn_chunk16_tc`, NVLink-first device pairing + 3-way `DirectPush`/`PeerDmaBf16`/`PeerDmaFp8` auto-selection, and dense PCIe Copy-Engine DMA overlap run out of the box with zero env flags. See [`docs/superpowers/specs/2026-12-09-rtx-a6000-sm86-benchmarks.md`](docs/superpowers/specs/2026-12-09-rtx-a6000-sm86-benchmarks.md) and [`recipes/*/*-rtx-a6000.md`](recipes/flint-v1.1/flint-v1.1-rtx-a6000.md).

| Model & Setup | `pp512` (t/s) | `pp2048` / `pp4096` (t/s) | `tg` Plain / Spec (t/s) | `llama.cpp` `3a4d304` `pp` / `tg` | NIAH / 64-Slot & VRAM / Card |
|---|---:|---:|---:|---|---|
| **Flint v1.1** (`NVFP4`) `1×` | **`4,817.6`** *(+22%)* | **`7,277.9`** (`pp4096`, **+83%**) | **`200.4` short / `194.7` @512** | `3,961` / `3,968` / `134.5` | **125K PASS** (`24.14 GiB`); `22.39 GiB` @ 8K |
| **Flint v1.1** (`NVFP4`) `2×` PCIe / **NVLink** | **`6,185.9`** / **`7,211.9`** *(**+81%**)* | **`8,323.3`** / **`11,170.2`** (`pp4096`, **2.13×**) | **`210.4`** / **`214.1`** `@512` (**+60%**) | `3,977` / `5,237` / `133.5` | **125K PASS** (`12.54 GiB/card`); `11.69 GiB` @ 8K |
| **Qwen4-35B-A3B** `1×` *(Auto VRAM PLE)* | **`3,914.9`** *(+44%)* | **`5,043.8`** (`pp2048`, **+53%**) | **`141.5` / `177.9`** (`nd=2`, **+69%**) | `2,717` / `3,298` / `105.6` | **125K PASS** (`68.6 ms` Turn-2 TTFT, `34.32 GiB` w/ full PLE!) |
| **Qwen4-35B-A3B** `2×` PCIe / **NVLink** | **`4,868.5`** / **`5,320.7`** *(**+47%**)* | **`6,055.0`** / **`6,737.7`** (`pp2048`, **+49%**) | **`164.6–167.5`** / **`204.5–215.7`** (**1.94×**) | `3,628` / `4,526` / `111.0` | **125K PASS** (`57.3 ms` Turn-2 TTFT, `18.99 GiB/card`) |
| **Inkling-2-Mini** `1×` (HF / GGUF) | **`2,498.1` / `2,507.7`** *(+14%)* | **`3,498.6` / `3,495.0`** (`pp4096`, **+73%**) | **`86.3`** / **`221.2`** (**2.73×**) | `2,207` / `2,017` / `80.9` | **512K ctx** (`25.54 GiB`, 128K NIAH PASS); **64-slot: `594.4 t/s`** |
| **Inkling-2-Mini** `2×` PCIe / **NVLink** | **`3,010.3`** / **`3,228.6`** (**4.17×**) | **`4,000.6`** / **`4,413.9`** (`pp4096`, **5.81×**) | **`101.3–103.2`** / **`274.1–281.3`** (**9.41×**) | `775` / `760` / `29.9` | **64-slot HTTP: `762.6 t/s`** greedy (`10.0–11.6 GiB/card`) |
| **Qwen3.5-27B** (`IQ4_XS`) `1×` | `1,636.4` | `1,639.9` (`pp2048`) | **`42.2`** *(WIN)* | `1,711` / `1,698` / `41.8` | **128K PASS** (`20.01 GiB`); `18.36 GiB` @ 8K |
| **Qwen3.5-27B** (`IQ4_XS`) `2×` PCIe / **NVLink** | **`2,351.3`** / **`2,702.1`** *(**+59%**)* | `2,498.3` / **`2,827.8`** (`pp2048`, **+9%**) | **`69.2`** / **`70.0`** (**+67%**) | `1,696` / `2,605` / `41.9` | **128K PASS** (`12.45 GiB/card`); `10.58 GiB` @ 8K |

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

### Speech to text on Intel Arc XMX and AMD RDNA 3.5 (Vulkan)

`lunatic-local transcribe` runs Cohere Transcribe 2.0 Nano / Full, NVIDIA Nemotron 3.5 ASR Streaming 0.6B and OpenAI Whisper Large v3 / Turbo on Linux. Intel Arc B390 uses ANV SIMD16 XMX (8×16×16) and SIMD32 reductions; Radeon 890M (`gfx1150`) uses RADV Wave32 WMMA (16×16×16). Both use FP16 inputs with FP32 accumulation. Strix Halo (`gfx1151`) uses the Radeon path but was not benchmarked. Check `lunatic-local probe --json` for `gpus[].supports_asr`. Use `serve <model_dir>` for persistent `POST /v1/audio/transcriptions` requests.

Use `lunatic-local catalog --hardware intel-arc --type asr` for the static checkpoint and preset list. `lunatic-local probe --type asr --json` checks this machine, not the contents of `models/`. Catalog sizes are approximate weights; probe estimates include runtime overhead, not current free RAM. `--all` includes oversized presets, not unsupported hardware. Both report `supports_translate` separately for each checkpoint. See the [Arc B390 recipe](recipes/asr-arc-b390.md) for all five checkpoint IDs, HTTP examples and streaming results.

**Arc B390, Q4_1:** [11 s English sample](https://github.com/ggml-org/whisper.cpp/blob/master/samples/jfk.wav), one server at a time. Load times are engine logs for initial packing vs `.asrc` reuse, not cold disk timings. HTTP is median loopback latency of five sequential multipart requests after one warmup (`file=jfk.wav`, `language=en`). All five matched the reference words ignoring case and punctuation. This is a short-clip check, not a corpus WER or streaming latency benchmark.

| Checkpoint | GPU MiB | First / cached load (ms) | Warm HTTP (ms) | Audio seconds per second |
|---|---:|---:|---:|---:|
| Whisper Large v3 Turbo | 729 | 2045 / 176 | 231.0 | 47.6× |
| Cohere Transcribe 2.0 Nano | 446 | 1142 / 90 | 62.0 | 177.4× |
| Cohere Transcribe 2.0 Full | 1484 | 3488 / 302 | 129.0 | 85.3× |
| Nemotron 3.5 ASR Streaming 0.6B | 520 | 1418 / 250 | 57.1 | 192.6× |
| Whisper Large v3 | 1556 | 3405 / 514 | 522.7 | 21.0× |

**Shared ASR engine:** The CLI, JSONL worker, HTTP server and speech benchmarks use `lunatic_asr::AsrEngine` from `crates/lunatic-asr`. The CLI and HTTP server default to `q4_1`. With `AsrEngine::load(dir, None, None)`, Cohere and Whisper use `hybrid` (F16 encoder, Q8_0 decoder), and Nemotron uses `q4_1`. Pass `Some("q4_1")` to match the CLI. `GET /v1/models` advertises `audio/translations` for Whisper Large v3, **not** Turbo, Cohere or Nemotron. Unsupported translation requests return HTTP 400.

For incremental Rust transcription, call `engine.stream(Default::default())`, push 16 kHz mono `f32` samples with `push_pcm`, then call `finalize`. Append only `committed_delta`; `partial` may change. This re-decodes a rolling audio window, not a stateful network stream. The default step is 0.5 s and the window is 20 s. Keep pushes small. Whisper timestamps are estimates. Run the optional B390 checkpoint checks with:

```bash
ASR_MODELS="$PWD/models" ASR_JFK=/path/to/jfk.wav cargo test --release --locked \
  -p lunatic-asr --no-default-features --features vulkan --test live -- \
  --ignored --nocapture --test-threads=1
```

**ASR weight cache:** On first load, the CLI and benchmark tools write `.lunatic-<model>-<quantization>.asrc` inside the checkpoint directory. Subsequent launches memory-map the packed matrices and skip requantization. The first load includes the cost of writing the cache. Each quantization uses a separate file; keep the original safetensors. Changes to checkpoint shard metadata, the index, configuration, or packing layout invalidate cached data. Checksums detect damaged matrices. Read-only directories still work without writing a cache. Set `LUNATIC_ASR_CACHE=0` to bypass both reads and writes, or remove `.asrc` files to reclaim disk space. No audio or transcripts are stored in these files.

```bash
cargo build --release --bin lunatic-local --bin perf_cohere_asr --bin perf_nemotron_asr --bin perf_whisper
./target/release/lunatic-local probe --type asr
# Download a checkpoint with the Hugging Face CLI. Keep each model in its own directory.
hf download CohereLabs/cohere-transcribe-2.0-nano config.json tokenizer.json model.safetensors \
  --local-dir models/cohere-transcribe-2.0-nano
./target/release/lunatic-local transcribe models/cohere-transcribe-2.0-nano audio.wav --lang en --quant q8_0

# For the full model, replace whisper-large-v3-turbo with whisper-large-v3.
hf download openai/whisper-large-v3-turbo config.json tokenizer.json model.safetensors \
  --local-dir models/whisper-large-v3-turbo
./target/release/lunatic-local transcribe models/whisper-large-v3-turbo audio.wav --lang en --quant q4_1
```

Other checkpoint IDs: `CohereLabs/cohere-transcribe-2.0` and `nvidia/nemotron-3.5-asr-streaming-0.6b`. Include `processor_config.json` for Nemotron language prompts. Weights are quantized at load time, not converted to GGUF. Run `lunatic-local transcribe --help` for options.

Radeon 890M warm medians for the 25.68 s English clip `en_us-1852__row_000300.wav` from Cohere's test set, `--lang en --quant q4_1 --warmup 1 --runs 5` with `perf_cohere_asr`, `perf_nemotron_asr` or `perf_whisper` (`--model <dir> --wav <file>`). Times include Mel extraction, encoder and decoder, excluding model loading. Cohere uses Wave32 WMMA bidirectional attention with FP16 probabilities and FP32 accumulation. Rounding can change greedy output, including punctuation.

| Checkpoint | Time | Real-time factor (audio duration / time) |
|---|---:|---:|
| Cohere Transcribe 2.0 Nano | 206.85 ms | 124.1× |
| Cohere Transcribe 2.0 Full | 460.09 ms | 55.8× |
| Nemotron 3.5 ASR Streaming 0.6B | 222.97 ms | 115.2× |
| Whisper Large v3 Turbo (full 30 s window) | 442.65 ms | 58.0× |
| Whisper Large v3 (full 30 s window) | 1,004.90 ms | 25.6× |

### Qwen3.5 / 3.6 / 3.8 on AMD RDNA 3.5 (Vulkan)

Wave32 devices with 16×16×16 FP16 cooperative matrices and FP32 accumulation use batched dense projections, chunked Gated DeltaNet, causal attention and grouped MoE. Large graphs are submitted in smaller batches to stay below the AMD compute-ring watchdog. Image prompts use the same prefill engine with 3D M-RoPE.

On a Radeon 890M (RADV), a 131-token prompt gave the following **single-run** times excluding model loading. Serial means replaying the same IDs through `Qwen35Gpu::step` one at a time, not the old HTTP server. Cosine compares the final vocabulary logits. These are not Strix Halo measurements.

| GGUF | Serial | Batched | Cosine |
|---|---:|---:|---:|
| Qwen3.5-4B Q4_K_M | 4.58 s | 0.29 s | 0.99992 |
| Qwen3.5-9B IQ4_XS | 7.80 s | 0.95 s | 0.99993 |
| Qwen3.6-35B-A3B UD-IQ4_XS | 4.57 s | 0.45 s | 0.99604 |
| Qwen3.8-27B UD-IQ4_XS | 23.89 s | 2.18 s | 0.99998 |

For greedy text generation, prefer a GGUF with an embedded MTP block (`--n-draft 1`); use `--no-draft` to compare. A matching external DFlash GGUF is **opt-in** for dense Wave32 Qwen3.x targets with Q5_K or Q6_K output heads:

```bash
./target/release/lunatic-local serve models/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf \
  --ctx 2048 --draft models/dflash35/qwen35-4b-dflash-Q4_0.gguf --n-draft 7
```

This path supports 128-wide draft heads, context up to 65,536 and blocks up to 16. Partial hits replay the accepted recurrent updates from saved projections, not the entire transformer. Set `LUNATIC_SPEC_PROFILE=1` for per-round proposal counts and draft/verify timings on stderr (DFlash verification includes commit, with recurrent replay also reported separately; MTP verification excludes KV catch-up). It verifies linear proposals against the target, stops scoring after the first mismatch, and switches to serial decode on low acceptance. With `--draft` and no explicit `--n-draft`, targets with hidden width ≥4096 try up to 15 proposals per block; smaller targets try up to seven. The draft model's own block size still applies. Draft reuse requires a matching target checkpoint **and** matching injected draft KV for the entire prefix. The default is linear greedy verification. DFlash can speed up predictable continuations but slow down prose. Batched and serial floating-point reductions differ, so near-tied greedy choices can change. For reproducible comparisons, set `QWEN35_TEST_MODEL` to an absolute GGUF path with a built `.qsc` and run `cargo test --release -p model --test qwen35_wmma prefill -- --ignored --nocapture`.

#### Experimental Wave32 controls

Set these environment variables before loading the model. None is needed for the default path.

- `LUNATIC_SPEC_SAMPLE=1` enables positive-temperature Qwen3.x DFlash verification with `--draft`. Each proposal is deterministic. Draw once from the **target** distribution at each reachable row, accept a match, and emit the draw on rejection. The draft shortlist never truncates the target distribution. Uses the ordinary sampler (including its 64-candidate cap), with the same RNG stream through serial fallback. Mixed-precision logits can still produce different text from serial generation.
- `LUNATIC_WEAVER=1` enables a **lazy** greedy fork: rank a runner-up using draft probabilities and verify its remaining continuation only if the target selects it. This saves a new proposal on a hit, not a verifier pass.
- `LUNATIC_WEAVER=parallel` puts a main path and an optional runner-up path in **one target prefill** for greedy Wave32 DFlash. The two paths share their prefix but have separate causal masks, logical RoPE positions and convolution/GDN histories. After scoring, only the winning rows advance state, target KV and draft features. The vocabulary head still scores groups of four, skipping unreachable groups. The verifier uses at most 16 physical rows, with up to four alternate rows. In this mode the default draft cap is 15 even on 4B; `--n-draft` sets a smaller cap. The next proposal width depends on recent acceptance and measured cost versus serial fallback when available. Short tails use serial decode. Sampled requests do not fork.
- `LUNATIC_SPEC_AUTO=1` compares plain, embedded MTP (greedy only) and explicitly loaded DFlash at request boundaries. With `--draft` this can additionally load embedded MTP, increasing memory use. It tries each available mode, then uses smoothed decode time per token, occasionally probing alternatives. It excludes prefill and sink time, ignores short completions and tracks sampled requests separately. Use `LUNATIC_SPEC_PROFILE=1` to see the actual mode. Changing modes can reduce prefix reuse.
- `LUNATIC_QSA_INT8=1` selects INT8 QK WMMA for dense and gathered prefill on supported RDNA 3/3.5 devices with Q8 KV. Queries use 32-channel scales; packed keys feed INT32 dot products, while softmax and PV accumulation stay FP32. This does **not** shrink the Q8 cache or change decode attention. It is experimental: 8,184-token retrieval on the 890M took 11.53 s vs 11.05 s with the default floating-point QK (two-run means).

Qwen3.x Wave32 reuses recorded graphs for prefill, verification and recurrent replay. Bounded groups of up to four submissions share a host wait; this is single-request execution, not continuous batching. DFlash appends accepted KV injection to the next draft submission.

```bash
LUNATIC_SPEC_SAMPLE=1 python scripts/rdna_bench.py models/Qwen3.5-4B/Q*.gguf \
  --draft models/dflash35/*.gguf --ctx 4096 --depths 128 --tokens 32 \
  --temperature 0.75 --seed 42 --task prose --runs 1
```

On a Radeon 890M (same 4B Q4_K_M, single warm HTTP runs, 32 completion tokens, temperature 0.75), counting went from 23.65 to 47.56 tok/s with sampled DFlash; TCP/UDP prose went from 23.69 to 22.64 tok/s and differed in wording. Remove `--draft` for the plain baseline.

To isolate the tree from changes in proposal width, use the same checkpoint, prompt and **explicit** cap on both runs:

```bash
for mode in 1 parallel; do
  LUNATIC_WEAVER=$mode LUNATIC_SPEC_PROFILE=1 python scripts/rdna_bench.py \
    models/Qwen3.5-4B/Q*.gguf --draft models/dflash35/*.gguf --n-draft 15 \
    --ctx 4096 --depths 128 --tokens 64 --task code --runs 2
done
```

The benchmark records requested environment overrides in JSONL. Check `spec weaver` and `spec width` in the server log for actual branch choices and width changes. Predictable runs may use the linear path throughout. Do not interpret a wider counting run as a tree-only gain.

### Wave32 decode and long context

On Wave32, sampled Qwen3.x decode records a logits-only graph. Q6_K planar heads skip the greedy screening and rescoring passes before computing full logits. Other heads skip argmax reduction and readback. Quantized projections also omit the FP32 activation mirror when all consumers use packed Q8. Mixed-format layers retain it when needed.

Radeon 890M, RADV, Qwen3.5-4B Q4_K_M, 16,384 context, Q8 KV. Mean of two warm greedy HTTP counting requests per depth (48 completion tokens). Decode rate is `(completion_tokens - 1) / seconds after first content`; it excludes prefill. Each row compares the **same checkpoint and mode** against `e7bab46`. MTP rows use the separate embedded-MTP checkpoint.

| Prompt tokens | Mode | Before (tok/s) | Wave32 split-K (tok/s) |
|---:|---|---:|---:|
| 109 | Plain | 28.1 | 28.9 |
| 2,029 | Plain | 22.6 | 28.1 |
| 8,173 | Plain | 13.9 | 26.4 |
| 109 | MTP | 48.5 | 50.4 |
| 2,029 | MTP | 38.4 | 48.4 |

These are attention-path measurements, not Strix Halo estimates. A separate 4B `--no-draft` retrieval smoke test recovered a six-digit code near the start of 32,760, 65,528 and 131,032 token prompts (63, 174 and 537 seconds to first content). Qwen4-35B-A3B UD-IQ4_XS recovered it at 2,503 and 8,195 tokens with sparse attention. Repeated filler tests check capacity, not general long-document accuracy. External DFlash matched 40-token counting output on 4B, 9B and 27B, but was not consistently faster than plain decode. Compare on your own prompts.

```bash
bin=target/release/lunatic-local
model=models/Qwen3.5-4B/Qwen3.5-4B-Q4_K_M.gguf
"$bin" info "$model" --ctx 16384 --slots 1
python scripts/rdna_bench.py "$model" --ctx 16384 --depths 128,2048,8192 --tokens 48 --runs 2
# For the long run, check the larger allocation first.
"$bin" info "$model" --ctx 131072 --slots 1
python scripts/rdna_bench.py "$model" --ctx 131072 --depths 32768,65536,131040 --tokens 12 --task retrieve --runs 1
```

Use `--mode mtp` with an embedded-MTP model or `--draft FILE` for DFlash. `--reuse` adds a follow-up with a shared prefix. JSONL includes reported cached tokens, TTFT, output text and hash, process peak RSS (**not** total GPU memory) and a post-request GPU temperature sample where available.

Wave32 Qwen3.x saves one extra recurrent checkpoint near the end of a multi-chunk prompt, using an existing cache slot. This helps when the last question changes rather than simply appending another turn. On a Radeon 890M, a single 3,068-token retrieval follow-up reused 2,048 tokens. Compared with `c2c4139`, TTFT fell from 3.78 to 1.37 s (plain 4B), 3.99 to 1.36 s (4B-MTP), and 4.00 to 1.37 s (4B with external DFlash). All returned the expected code. These are **cache-hit** measurements, not cold prefill speedups. Reproduce with `--ctx 4096 --depths 3072 --task retrieve --tokens 12 --runs 1 --reuse` and the corresponding mode above.

### Vision on AMD RDNA 3.5 (Vulkan)

Pass `--mmproj /path/to/mmproj-F16.gguf` to `serve` with the matching GGUF model. Check for `"vision":true` in `/v1/models`. The Wave32 path packs the rotated Q/K and V tensors into FP16, pads non-aligned head widths for WMMA and writes unpadded attention output for the projection. Live `/v1/chat/completions` image requests were tested on Radeon 890M with Qwen3.5-4B/9B, Qwen3.6-35B-A3B, Qwen3.8-27B, Qwen4-35B-A3B (72-wide fused QKV) and Inkling-2-Mini (64-wide separate Q/K/V).

### Flint v1.1 & Qwen4-35B-A3B on AMD RDNA 3.5 (`gfx1150` Live / `gfx1151` Strix Halo)

Native Wave32 `16×16×16` FP16 WMMA kernels (`flint_attn_wmma`, `qwen4_mm_wmma`, `qwen4_moe_mm_wmma`,
`qwen4_gdn_chunk_wmma`, `qwen4_qsa_fa_wmma`) with `LOG2E`-folded hardware `exp2` softmax, conditional
`O`-rescale skip, interior-tile mask elision, branchless `ue4m3_half`, and auto-Wave32 enforcement:

| Model (`gfx1150`, 16 CU Radeon 890M, live) | Prefill | Decode / Batch | `/v1/decisions` & `/v1/systemone` (3 Qs) | Notes |
|---|---|---|---|---|
| **Flint v1.1** (`Flint-v1.1-NVFP4.gguf`) | **`985.2`** (`pp512`) / **`1,014.2`** (`pp1024`) | **`38.8 t/s`** `c=1` (`36.9 t/s` @ 4K NIAH) · **`87.0 t/s`** `c=16` | **`1.33 s`** / **`1.32 s`** (`61–64%` KV hit) | **+42% faster prefill** than ArifiLabs `llama.cpp` v1.2.2 on Radeon 890M (`708.8`); 4K & 8K NIAH PASS; scales to `~116–130 t/s` `c=1` / `~260–295 t/s` `c=16` / `~4,000+ t/s` `pp2048` on 40-CU Strix Halo (`gfx1151`) — [`recipes/flint-v1.1/flint-v1.1-rdna35.md`](recipes/flint-v1.1/flint-v1.1-rdna35.md) |
| **Qwen4-35B-A3B / Swift-Qwen4-35B-A3B** (`UD-IQ4_XS` / `GSQ-RCO-IQ3_S` + zero-copy `mmap` Engram PLE) | **`599.5 t/s`** (`pp512`: `66.5 ms` 30L GDN + `7.1 ms` 10L QSA + `0.99 ms` 40L `moe_sort`) | **`26.91 t/s`** plain (`M=1`) · **`42.26 t/s`** MTP (`M=2`, 100% parity) · **`124.9–131.3 t/s`** `M=8` burst/DFlash2 verify | **`1.24 s`** / **`1.21 s`** (`64%` KV hit, **6.2× faster** vs scalar!) | Full RDNA 3.5 Wave32 WMMA + FP16 GDN + `ReplaySSM` (`batch_m=8`, `19.47 GiB` GPU, `0 GiB` VRAM PLE), single-pass batched `Q6KP`, 128-bit `ivec4`/`uvec4` Q8/Q4_K/Q5_K & 16-lane LDS `IQ3_S`/`IQ3_XXS`; scales to `~70+ t/s` plain / `~110+ t/s` MTP / `~330+ t/s` `M=8` / `~1,500+ t/s` `pp512` on 40-CU Strix Halo (`gfx1151`) — [`recipes/qwen4-35b-a3b/qwen4-35b-a3b-rdna35.md`](recipes/qwen4-35b-a3b/qwen4-35b-a3b-rdna35.md) |
| **Inkling 2 Mini** (`UD-IQ4_XS`) | **`656.9 t/s`** (`pp2048`) | **`30.9–35.2 t/s`** DSpark · **`203.9 t/s`** `c=48` | **`1.81 s`** / **`1.40 s`** | `LOG2E`/`exp2` + conditional `O`-rescale skip in `ink_attn_prefill_wmma` & `ink_attn` |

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

[Meta Muse Glimmer 1.5 INT4 on B390](recipes/glimmer-1.5-arc-b390.md) is available as a source-only `perf_glimmer` text benchmark, not as a server or catalog model.

Measured on Core Ultra X7 358H / Arc B390 iGPU (30 GiB unified RAM, `ttm.pages_limit=5997757` ->
23.16 GiB Vulkan heap, 102 GB/s measured streaming ceiling, Mesa 26.2.5 ANV Vulkan 1.4, kernel
7.2.15) against clean upstream `llama.cpp` Vulkan baselines (`-ngl 99 -fa 1`). Full architecture
notes, Intel Xe3 fixes & multi-context-length sweeps (`512 → 125K`) in
[`docs/superpowers/specs/2026-12-13-intel-panther-lake-arc-b390-architecture-and-benchmarks.md`](docs/superpowers/specs/2026-12-13-intel-panther-lake-arc-b390-architecture-and-benchmarks.md)
and step-by-step recipes ([Qwen4 / Swift-Qwen4 / DFlash 2](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md),
[Qwen 3.5 / 3.6 + Vision](recipes/qwen35-qwen36/qwen35-qwen36-arc-b390.md)).

### Qwen4-35B-A3B (`UD-IQ4_XS`, 35B MoE + 20.5B SSD PLE + 2B MTP, `qwen4exp`, 2.65 GB active/tok)

Measured on the same Core Ultra X7 358H / Arc B390 (`ttm.pages_limit=5997757` -> 23.16 GiB Vulkan heap,
35W PL1 laptop) on `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS` (`19.56 GiB` GPU @ `ctx=8192`, `20.90 GiB` @ `ctx=131072`
with auto `Q8_0` KV + FP16 GDN + `ReplaySSM` `batch_m=8`, `11.52 GB` Engram streamed via zero-copy `mmap`/parallel `pread`)
against clean upstream `llama.cpp` `e339c7d` Vulkan (`-ngl 99 -fa 1 -lm mmap -lzm on -ot per_layer_token_embd=CPU`) — full
context-length sweep (`0 → 125K` GPU profile, HTTP SSE, NIAH & BurstEdit) in
[`recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md`](recipes/qwen4-35b-a3b/qwen4-35b-a3b-arc-b390.md):

| Engine / mode | `pp512` (t/s) | `pp2048` (t/s) | `16K / 32K / 64K / 120K` `pp` | `tg128` wall (t/s) | Notes |
|---|---:|---:|---:|---:|---|
| **`lunatic-local` + MTP / DFlash 2 (`M=2..8` `ReplaySSM`, default)** | **928.5–982.6** | **1,297.0** *(1,352.7 GPU)* | **1,299.7 / 1,285.3 / 1,268.9 / 1,239.4** *(125K NIAH PASS)* | **47.51** *(serve: **40.43** prose / **82.43** BurstEdit [`69.4` wall]; **109.87→87.81** `M=8` verify `0→125K`; **41.48 @ 125K**)* | **128K ctx (`ctx=131072`) fits in 20.90 GiB** on 32 GB laptop (`19.56 GiB` @ `ctx=8192` with FP16 GDN + single-slot `ReplaySSM`); explicit Intel Xe SIMD32 default + `8×16×16` XMX `64×16` narrow CoopMat tiles for **Qwen4 DFlash 2** block-8 & **Swift-Qwen4** (`GSQ`/`RCO`/`Engram`/MTP); planar `Q6KP` screened exact `lm_head` (**`2.90 ms`** vs `4.10 ms`, `0.00 GiB` extra VRAM); Split-K=8 dynamic-GQA XMX decode (**`0.82 ms`/10L @ 32K**, 20× faster) with `exp2` + `O`-rescale skip; 4-query union 2-way K-split Sparse XMX FA2 + zero-skip radix top-512; FP16 GDN (`1.03 ms`/30L); fused decode `HC_COMBINE_NORM_Q` & `ROUTER_TOP8+DEDUP`; GPU-resident multi-turn prefix cache (**`182–188 ms` TTFT @ 16K–125K**, 99.9–100% hit); draft-only `Q4_K` 98K LM head; O(N log N) sorted PLE miss dedup; NVMe PS0 keepalive |
| **`lunatic-local` plain (`M=1`, `--no-draft`)** | **984.1** *(1,000.7 GPU)* | **1,328.4** *(1,365.7–1,408.7 GPU)* | **1,299+ / 1,285+ / 1,268+ / 1,239+** | **32.44 GPU** *(**30.24 / 30.59 / 29.39 / 28.98** @ `16K/32K/64K/125K`)* | **2.1× `pp2048`**, **4.1× `32K`**, **9.4× `120K`** vs stock `llama.cpp`; explicit SIMD32 + FP16 GDN (`1.03 ms`) + `Q6KP` screened exact `lm_head` (`4.10→2.90 ms`); `PF_CHUNK=2048`, `BM=128/BN=64` MoE CoopMat, fused `COMBINE_NORM`, in-reg GDN Q/K norm, compute-only barriers |
| `llama.cpp` `e339c7d` Vulkan + MTP (`--spec-draft-n-max 1`) | 66.0 *(short chat)* | — | — | 30.18 | best stock `llama.cpp` MTP setting (`58/68` acc) |
| `llama.cpp` `e339c7d` Vulkan plain (`llama-bench` / `llama-server`) | 706.28 | 652.11 | — / 316 / — / 132 | 21.67 / 22.04 | same 35W Arc B390 laptop, same `UD-IQ4_XS` file (`32K`/`128K` from 64 GB B390 `Strata#8448`) |

### RecursiveSI Flint v1.1 (`Flint-v1.1-NVFP4.gguf`, 39.8B / ~2.5B active MoE, `flint`, 1.45 GB active/tok)

49 layers (2 dense lead + 47 MoE: 256 routed experts, top-6 sigmoid sum-norm + shared expert; 35 SWA-513 RoPE + 14 Global NoPE with learned `attn_sinks`, GQA-8 `32Q/4KV × 128`), `Q8_0` KV cache (`14.9 KiB/tok` global -> fits up to `ctx = 131,072` on 32 GB UMA).

| Engine / mode | `pp512` (t/s) | `pp2048` (t/s) | `pp` @ `16K / 32K / 64K` (t/s) | `tg` @ `short / 2K / 16K / 32K / 64K` (t/s) | Notes |
|---|---:|---:|---:|---:|---|
| **`lunatic-local` Vulkan + XMX CoopMat (`kv=q8_0`)** | **1,132.4** | **1,827.8** *(2,173.7 GPU)* | **1,111.2 / 611.3 / 309.4** | **50.1–53.8** *(**75.4** code edit, **107.9** JSON tool burst)* / **47.4–50.5 / 38.6 / 32.4 / 24.0** | **1.78× `pp512`**, **3.05× `pp2048`**, **6.46× `16K` prefill**, **+34%–+65% decode** vs `llama.cpp` Vulkan; confidence-gated shadow-view `SuffixDrafter` (`W<=32` XMX verify: **1.55×** code edit / **2.21×** JSON tool call, 100% bit-identical); `uvec2`+`ivec4` SWAR/`pair_tab` NVFP4 dp4a (`99.4 GB/s` peak on LM head), hardware `F16_ACC` NVFP4 XMX dense GEMM, BF16-intermediate FP32-acc NVFP4 grouped MoE XMX, 4-way K-split `SK=8` GQA-8 XMX attention (`exp2` + `O`-rescale skip) + collision-free SWA-513 ring, GPU-resident prefix cache (**`121 ms` @ 2K [11×]**, **`156 ms` @ 16K [94×]** TTFT); `ctx=131,072` loads cleanly in 9.6s |
| **`lunatic-local` Vulkan + RDNA 3.5 Wave32 WMMA (`Radeon 890M`, `gfx1150`, `kv=q8_0`)** | **985.2** | **1,006.7** *(pp1024)* | — | **38.8** *(c=1)* / **87.0** *(c=16 batched)* | **+42% faster prefill** than ArifiLabs `llama.cpp` v1.2.2 on the same Radeon 890M (`708.8`); native `16×16×16` Wave32 WMMA (`flint_attn_wmma`, `qwen4_mm_wmma`, `qwen4_moe_mm_wmma`), auto-Wave32, 4K & 8K NIAH PASS, 16-slot `slot_parity=true`; scales to **~116–130 t/s `c=1` / ~260–295 t/s `c=16` / ~4,000+ t/s `pp2048`** on 40-CU Strix Halo (`gfx1151`) — see [`recipes/flint-v1.1/flint-v1.1-rdna35.md`](recipes/flint-v1.1/flint-v1.1-rdna35.md) |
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

### Qwen 3.6 & Qwen 3.5 Unified XMX Engine (`qwen35moe` + `qwen35` dense on Arc B390)

One unified Vulkan XMX engine (`Qwen35Gpu`) serves every dense (`qwen35`: 0.8B / 2B / 4B / 9B / 27B,
including tied embeddings and `nextn_layers == 0`) and MoE (`qwen35moe`: 35B-A3B / 122B-A10B, both
split and fused `gate_up_exps` + Unsloth Dynamic `IQ3_S`/`IQ4_XS`/`Q6_K`/`Q8_0`) model with XMX
chunkwise GDN, dynamic-GQA Split-K XMX decode (`4:1`, `6:1`, `8:1`, `16:1`), `Q8_0` KV (fits 128K +
`mmproj` simultaneously on 32 GB UMA), prefix caching, optional MTP, and `qwen3vl` vision:

| Model (`arch`) | `pp512` / `pp2048` (t/s) | `tg128` e2e (t/s) | Text `/v1/decisions` (3 Qs, 66% cached) | Vision Chat (`test-1.jpeg`) | Vision `/v1/decisions` (2 Qs) | Vision `/v1/systemone` (`noul`+`choice`+`box`) |
|---|---:|---:|---:|---:|---:|---|
| **Qwen3.6-35B-A3B** (`qwen35moe`, `UD-IQ4_XS`, `@ ctx=131072`) | **956.3 / 1,135.7** *(16K/32K/64K: **901 / 645 / 401**, 6/6 NIAH)* | **31.5–32.2** *(`gdn_f16`+`Q6KP`; **87.6** `"prediction"` BurstEdit; **26.8 / 23.2 / 18.5** @ `16K/32K/64K`)* | **687 ms** *(229 ms/q)* | **1.18 s** *(exact OCR)* | **1.20 s** (`0.998`, NYT) | **2.61 s** (`noul=0.989`, `moon_landing`, `box=[0.50..0.91]`) |
| **Qwen3.5-35B-A3B-MTP** (`qwen35moe`, `UD-IQ4_XS`, `@ ctx=131072`) | **1,040.6 / 1,267.7** *(16K/32K/64K: **1,038 / 782 / 463**, 6/6 NIAH)* | **45.6–46.9** *(MTP M=2 + `gdn_f16` + SIMD32 + `Q6KP`; **100.7** `"prediction"` BurstEdit; **39.1 / 34.8 / 26.0** @ `16K/32K/64K`)* | **697 ms** *(232 ms/q)* | **1.41 s** *(exact OCR)* | **1.17 s** (`0.998`, NYT) | **2.60 s** (`noul=0.996`, `moon_landing`, `box=[0.49..0.88]`) |
| **Qwen3.5-4B** (`qwen35`, `Q4_K_M`, tied embd, `nextn=0`) | XMX | **33.70** *(`Q6KP` + `gdn_f16`, **+6.5%** vs 31.63)* | **577 ms** *(192 ms/q)* | **1.54 s** *(exact OCR)* | **947 ms** (`0.997`, NYT) | **2.29 s** (`noul=0.974`, `moon_landing`, `box=[0.58..0.75]`) |
| **Qwen3.6-27B** (`qwen35`, `IQ4_XS`, 64L dense, `nextn=0`) | XMX *(7.8× vs legacy)* | **5.7** *(plain M=1)* | **3.52 s** *(1.17 s/q)* | **5.57 s** *(exact OCR)* | **7.95 s** (`0.999`, NYT) | **16.43 s** (`noul=1.000`, `moon_landing`, `box=[0.53..0.96]`) |
| **Qwen3.8-27B** (`qwen35`, `UD-IQ4_XS`, 64L dense) | XMX *(3.4× vs legacy)* | **6.89** *(11.2 MTP)* | **8.04 s** *(was 27.55 s)* | exact | **28.13 s** *(was 50.37 s)* | **34.46 s** *(was 62.55 s, `box=[0.465..0.952]`)* |

### Interleaved A-B-B-A Vulkan Optimization Benchmarks (Arc B390, 35W Laptop)

Verified on warmed clocks with interleaved `A1-B1-B2-A2` runs (`LUNATIC_NO_Q6KP=1`, `QWEN35_MTP_VOCAB=0`,
`LUNATIC_SUFFIX=0` toggles) and exact output comparison:

| Model & Workload | Baseline (`A` avg) | Optimized (`B` avg) | Speedup | Parity / VRAM |
|---|---:|---:|---:|---|
| **Kernel `Q6KP` vs `gemv_kq` (`248K × 2048`)** | `4.246 ms` | **`2.959 ms`** | **1.44×** (`-1.29 ms/tok`) | Exact argmax (`rel ≤ 9.4e-8`) |
| **Qwen4-35B-A3B** `M=1` GPU profile (`perf_qwen4`) | `33.85 ms` (`29.55 t/s`) | **`31.88 ms` (`31.37 t/s`)** | **+6.2%** (`lm_head 4.10→2.91 ms`) | Bit-identical, **`+0.00 GiB`** VRAM |
| **Qwen4-35B-A3B** MTP `serve` (`128 tok`) | `39.32 t/s` | **`40.50 t/s`** | **+3.0%** | 128/128 bit-identical |
| **Qwen3.5-4B** `serve` (`128 tok`, `Q6KP`) | `31.63 t/s` | **`33.48 t/s`** | **+5.9%** (`-1.75 ms/tok`) | 128/128 bit-identical |
| **Qwen3.5-35B-A3B-MTP** prose (`128 tok`) | `40.81 t/s` *(37.5 pre-KV-only)* | **`44.05 t/s`** | **+8.0%** (**+17.5%** vs pre-branch) | 128/128 bit-identical |
| **Qwen3.6-35B-A3B** `fresh_prose` (`128 tok`) | `30.90 t/s` | **`32.15 t/s`** | **+4.0%** *(0% suffix drag)* | 100% bit-identical |
| **Qwen3.6-35B-A3B** `code_edit` (`256 tok`) | `30.30 t/s` | **`41.30 t/s`** | **1.36×** | 100% bit-identical |
| **Qwen3.6-35B-A3B** `json_tool` (`256 tok`, Shadow SAM) | `30.15 t/s` | **`73.00 t/s`** | **2.42×** | 100% bit-identical |
| **Flint v1.1** `code_edit` (`320 tok`, warmed `B2`) | `48.80 t/s` | **`75.40 t/s`** *(66.6 cold `B1`)* | **1.55×** | 100% bit-identical |
| **Flint v1.1** `json_tool` (`320 tok`, Shadow SAM, `B2`) | `48.80 t/s` | **`107.90 t/s`** *(95.6 cold `B1`; **90.26** `"prediction"` BurstEdit)* | **2.21×** | 100% bit-identical |

### Decision Endpoints (`/v1/decisions` + `/v1/systemone`) Across All 5 Architectures (Arc B390)

Single-pass calibrated logit scoring reusing the already-loaded model (0 extra weight GiB; shared-state
KV prefix cache reused across text questions on Qwen4, Qwen3.5/3.6, and Flint; when a vision `mmproj`
encoder is loaded, both endpoints also evaluate inline images and System One `box` grounding directly):

| Model (`arch`) | `/v1/decisions` (3 Qs) | `/v1/systemone` (3 Qs) | Prefix Cache Hit | Urgent Billing (`p`, `choice`, `score`) | Calm Bug (`noul`, `choice`, `score`) |
|---|---:|---:|---:|---|---|
| **Qwen3.5-4B** (`qwen35`) | **577 ms** *(192 ms/q)* | **~580 ms** | **66%** | `0.9881`, `billing`, `2.00/2` | — |
| **Qwen3.6-35B-A3B** (`qwen35moe`) | **687 ms** *(229 ms/q)* | **~690 ms** | **66%** | `0.9999`, `billing`, `1.98/2` | — |
| **Qwen3.5-35B-A3B-MTP** (`qwen35moe`) | **697 ms** *(232 ms/q)* | **~700 ms** | **66%** | `0.9965`, `billing`, `1.98/2` | — |
| **Qwen4-35B-A3B** (`qwen4exp`) | **779 ms** *(260 ms/q)* | **776 ms** *(259 ms/q)* | **63–65%** | `0.9997`, `billing` (0.998), `2.00/2` | `0.0004`, `engineering` (0.999), `0.00/2` |
| **Flint v1.1** (`flint`) | **922–1,048 ms** *(307 ms/q)* | **911–996 ms** *(304 ms/q)* | **63–66%** | `0.9989`, `billing` (0.998), `1.99/2` | `0.0083`, `engineering` (0.996), `0.17/2` |
| **Inkling-2-Mini** (`inkling2_loop`) | **1,954 ms** *(651 ms/q)* | **1,883 ms** *(628 ms/q)* | — | `1.0000`, `billing` (1.000), `2.00/2` | `0.0000`, `engineering` (1.000), `0.00/2` |
| **Qwen3.6-27B** (`qwen35` XMX) | **3.52 s** *(1.17 s/q)* | **~3.5 s** | **66%** | `0.9999`, `billing`, `2.00/2` | — |
| **Qwen3.8-27B** (`qwen35` XMX) | **8.04 s** *(was 27.55 s)* | **~8.0 s** | **66%** | `0.9976`, `billing` (0.999), `1.93/2` | `0.0000`, `engineering` (0.999), `0.00/2` |

### Vulkan XMX Vision (`mmproj`) on Intel Arc B390

Sibling `mmproj-F16.gguf` / `<model>-mmproj-F16.gguf` projectors load automatically on Vulkan (override
with `--mmproj <path>` or disable with `--no-mmproj`) with zero `.qsc` sidecar needed. All vision
architectures use hardware `8×16×16` XMX Cooperative Matrix patch embedding, projections, and
bidirectional FlashAttention-2 (`vit_fa_xmx.comp`, `10–16×` faster than scalar attention):

| Model (`mmproj-F16.gguf`) | ViT Arch | Vision Tokens (`640×488` JPEG) | XMX ViT Encode | Live `/v1/decisions` (2 Qs + image) | Live `/v1/systemone` (`noul` + `choice` + `box`) |
|---|---|---:|---:|---:|---|
| **Qwen3.5-4B** | `qwen3vl` (24L) | 300 × 2560 | **~180 ms** | **947 ms** (`0.997`, `The New York Times`) | **2.29 s** (`noul=0.974`, `moon_landing`, `box=[0.58..0.75]`) |
| **Qwen3.5-35B-A3B-MTP** | `qwen3vl` (27L) | 300 × 2048 | **~215 ms** | **1.17 s** (`0.998`, `The New York Times`) | **2.60 s** (`noul=0.996`, `moon_landing`, `box=[0.49..0.88]`) |
| **Qwen3.6-35B-A3B** | `qwen3vl` (27L) | 300 × 2048 | **~215 ms** | **1.20 s** (`0.998`, `The New York Times`) | **2.61 s** (`noul=0.989`, `moon_landing`, `box=[0.50..0.91]`) |
| **Inkling-2-Mini** | `inkling2v` (23L) | 208 × 2304 | **76.0 ms** | **2.17 s** (`1.0`, `The New York Times`) | **4.89 s** (`noul=1.0`, `moon_landing`, `box=[0.556..0.934]`) |
| **Qwen4-35B-A3B** | `qwen3vl` (27L) | 300 × 2048 | **214.2 ms** | **2.19 s** (`0.982`, `The New York Times`) | **4.21 s** (`noul=0.999`, `moon_landing`, `box=[0.520..0.826]`) |
| **Qwen3.6-27B** | `qwen3vl` (27L) | 300 × 5120 | **~220 ms** | **7.95 s** (`0.999`, `The New York Times`) | **16.43 s** (`noul=1.000`, `moon_landing`, `box=[0.53..0.96]`) |
| **Qwen3.8-27B** | `qwen3vl` (27L) | 300 × 5120 | **221.9 ms** | **28.13 s** (`0.996`, `The New York Times`) | **34.46 s** (`noul=0.999`, `box=[0.465..0.952]`) |
| **Flint v1.1** *(text-only)* | — | — | — | `422` (`vision: false`) | `422` on image/`box`; text-only `200` |

## Accuracy Validation

Validated against clean upstream `llama.cpp` (`779b413` / `b94959a`) and CPU F32 reference oracles:

- **Unified Qwen 3.5 & Qwen 3.6 (`qwen35` dense + `qwen35moe` MoE) kernels & live parity:**
  `qwen35_ops` GPU-vs-CPU FP64 parity across `Q4_MM_IQ4XS` (`max_abs=0.0041`), `Q4_MOE_{Q6K,Q8,IQ3S,Q3K}`
  (`0.0010–0.0098`), `MISC_{IQ3_S,Q3_K,Q5_K}` (`0.000000–0.000010`), batched `gemv.comp` UD fallback
  (`0.000001–0.000002`), and dynamic-GQA Split-K XMX decode (`4:1, 6:1, 8:1, 16:1`, `0.00055–0.00069`).
  Live Arc B390 parity verified across **Qwen3.8-27B** (`24/24` bit-exact vs legacy `GpuDecode` + `8/8`
  prefix-cache parity), **Qwen3.6-27B** (CPU oracle `cos=0.9989/0.9995`, 2/2 exact top-1), **Qwen3.5-4B**
  (tied embd, `nextn=0`, CPU oracle `cos=0.9976/0.9996`, 2/2 exact top-1), **Qwen3.6-35B-A3B** (CPU oracle
  `cos=0.9913/0.9897`, 2/2 exact top-1), and **Qwen3.5-35B-A3B-MTP** (`96/96` bit-identical MTP `M=2` vs
  plain `M=1` at `38.1 t/s`).
- **Vision (`mmproj`) kernels & live multimodal E2E across all 7 vision models:**
  `vit_ops` & `vit_fa_xmx` GPU-vs-CPU FP64 parity (`max_abs = 0.00012–0.00049` across Qwen3VL `d_head=72`,
  Inkling2v `d_head=64`, LayerScale+LN, 2×2 patch merge, and non-multiple `N=77`); live HTTP E2E on
  `llama.cpp/tools/mtmd/test-1.jpeg` verified across `/v1/chat/completions` (SSE + non-streaming),
  `/v1/messages`, `/v1/decisions`, and `/v1/systemone` (including `box` coordinate grounding) on
  Qwen3.6-35B-A3B, Qwen3.5-35B-A3B-MTP, Qwen3.5-4B, Qwen3.6-27B, Qwen3.8-27B, Qwen4-35B-A3B, and
  Inkling-2-Mini, plus `422` rejection on text-only Flint v1.1.
- **Decision endpoints (`/v1/decisions` + `/v1/systemone`) across all 5 Vulkan architectures:**
  Live HTTP E2E verified on Intel Arc B390 for Qwen3.5-4B (`577 ms`/3 Qs, `66%` hit), Qwen3.6-35B-A3B
  (`687 ms`/3 Qs, `66%` hit), Qwen3.5-35B-A3B-MTP (`697 ms`/3 Qs, `66%` hit), Qwen4-35B-A3B (`776 ms`/3 Qs,
  `63–65%` hit), Flint v1.1 (`911 ms`/3 Qs, `63–66%` hit), Inkling-2-Mini (`1,883 ms`/3 Qs), Qwen3.6-27B
  (`3.52 s`/3 Qs, `66%` hit), and Qwen3.8-27B (`8.04 s`/3 Qs, `66%` hit) — calibrated `predicate`/`noul`,
  `choice`, `score`, and `box` outputs, plus `multipart/form-data` PNG validation (`400` without
  `TypeSafe-Danger-Zone-Images: true`, `422` when no `mmproj` vision encoder is loaded).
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
  vk/         Vulkan (Linux) & native Metal 4 (macOS: MTL4CommandQueue/ArgumentTable/ResidencySet + 27 MSL shaders) runtime
  kernels/    SPIR-V / Metal build script, kernel wrappers, GPU-vs-CPU parity & M4 silicon ceiling benchmarks
  model/      Model configs, CPU reference oracles, XMX/Metal vision encoder (`qwen3vl`, `inkling2v`), GPU decode/prefill graphs (`inkling2_loop`, `qwen4exp`, `qwen35moe`, `qwen35`, `flint`, `dflash_gpu`, `dspark_gpu`)
  tokenizer/  Byte-level BPE tokenizer with exact llama.cpp parity
  serve/      Hyper HTTP server (/v1/chat/completions, /v1/messages, /v1/decisions, /v1/systemone, SSE streaming)
  cli/        `lunatic-local` CLI binary + benchmark/profiling tools
```

## Verified Apple Silicon (10-Core Apple M4, 16 GiB UMA, Metal 4) Benchmarks

Measured live head-to-head on a 10-core Apple M4 (`MTLGPUFamilyApple9`, `96.4 GB/s` measured streaming DRAM ceiling, `3.584 TFLOPS/s` FP32/FP16 matrix ceiling, macOS 26.6.2) using identical `.gguf` files:

### Prompt Prefill (`pp512`) & Plain `M=1` Decode (`Qwen3.5-4B`, 436 dispatches/token)

| Checkpoint | `lunatic-local` (Metal 4) | `llama.cpp` (Metal) | `Ollama 0.40.21` | `mistral.rs v0.9.5` | `mlx-lm 0.32.2` *(safetensors)* |
|---|---|---|---|---|---|
| `Qwen3.5-4B-Q4_K_M.gguf` (`pp512` / `tg`) | **`425.6 tok/s`** / **`33.91–34.81 tok/s`** | `392.7` / `32.25` | `312.0` / `31.86` | `358.4` / `30.60` | — |
| `Qwen3.5-4B-IQ4_XS.gguf` (`pp512` / `tg`) | **`431.0 tok/s`** / **`37.35–39.02 tok/s`** | `406.9` / `35.73` | `368.9` / `35.50` | *(unsupported)* | `428.6` / `38.88` *(MLX-4bit)* |
| `Qwen3.5-4B-UD-IQ3_XXS.gguf` (`pp512` / `tg`) | **`418.5 tok/s`** / **`41.15–43.25 tok/s`** | `408.4` / `38.06` | `357.5` / `37.66` | *(unsupported)* | `430.5` / `47.41` *(MLX-3bit)* |

### Lossless Speculative Decoding & Live HTTP Serving (`--lookup`, `DFlash + Weaver`, `BurstEdit` & `/v1/systemone`)

| Workload (`Qwen3.5-4B-IQ4_XS.gguf`) | `lunatic-local` (Metal 4) | `llama.cpp` (`llama-cli` / `llama-server -md`) | `mlx-lm` / `uzu 0.7.7` |
|---|---|---|---|
| **CLI Math Derivation (`--dflash`, 256 tok)** | **`117.9–120.2 tok/s`** *(`7.76 tok/step`, `ReplaySSM` + FP16 GDN)* | `67.1–67.8 tok/s` *(+77%)* | `uzu`: `108.8–113.1 tok/s` |
| **CLI Code Refactor (`--lookup`, 96 tok)** | **`114.3–142.8 tok/s`** *(up to `209.0 tok/s` burst)* | `99.1–103.5 tok/s` | — |
| **HTTP `serve` Greedy Math (`T = 0`, 192 / 256 tok e2e)** | **`95.5` / `109.5 tok/s`** *(auto-discovers sibling `dflash.gguf`)* | `61.1 tok/s` *(+56–79%)* | `mlx_lm.server`: `30.0 tok/s` |
| **HTTP `serve` Sampled Code (`T = 0.7`, 192 / 256 tok e2e)** | **`54.5` / `71.4 tok/s`** *(exact Leviathan rejection spec)* | `55.1 tok/s` | `mlx_lm.server`: `29.5 tok/s` |
| **HTTP `serve` Code Edit / JSON `write_file` (`BurstEdit`)** | **`101.1–115.0 tok/s`** *(`108.9 tok/s` even w/ `--no-draft`!)* | `61.1 tok/s` *(+66–88%)* | `mlx_lm.server`: `32.9 tok/s` |
| **HTTP `POST /v1/systemone` (3-Question Enterprise Ticket)** | **`1.50 s` cold -> `5.6–7.0 ms` warm** *(`HybridPrefixCache`)* | *(unsupported)* | *(unsupported)* |

### Cohere Transcribe 2.0 (Nano 0.45B & Full 2.15B) & Nemotron 3.5 ASR on Apple Silicon (Metal 4) & NVIDIA RTX 3090 (CUDA)

Native Metal 3 / Metal 4 (Apple Silicon) and native zero-`cuBLAS` CUDA (`sm_86` RTX 3090 + `sm_120a`) speech-to-text inference (`lunatic-local transcribe`, `perf_cohere_asr`, `perf_nemotron_asr`) loads official HuggingFace `model.safetensors` checkpoints directly with on-the-fly quantization (`bf16`, `f16`, `q8_0`, `q5_0`, `q4_1`, `q4_0`, or `<enc>:<dec>` mixes) and zero external runtime dependencies. See the [Apple Silicon Cohere recipe](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-apple-silicon.md), [RTX 3090 Cohere recipe](recipes/cohere-transcribe-2.0/cohere-transcribe-2.0-rtx3090.md), [Apple Silicon Nemotron recipe](recipes/nemotron-3.5-asr/nemotron-3.5-asr-apple-silicon.md), and [RTX 3090 Nemotron recipe](recipes/nemotron-3.5-asr/nemotron-3.5-asr-rtx3090.md).

On a base **10-core Apple M4 (16 GB UMA, `96.4 GB/s`)**:
- **Cohere Transcribe 2.0 Nano (0.45B):** up to **164.2× real-time** (`hybrid_q4`, 25.68 s EN in 156.4 ms) and **155.7× real-time** in **`q4_1`** using **438 MiB GPU** (10/10 exact vs PyTorch FP32 in `f16`/`q8_0`, 5.96% normalized WER/CER across 10 FLEURS clips in 9 languages in `q4_1`).
- **Cohere Transcribe 2.0 Full (2.15B):** up to **43.9× real-time** (`hybrid_q4`, 25.68 s EN in 584.8 ms) and **42.0× real-time** in **`q4_1`** using **1.44 GiB GPU** (4.30% normalized WER/CER across 10 FLEURS clips in 9 languages, matching `q8_0`).
- **NVIDIA Nemotron 3.5 ASR Streaming (0.6B):** up to **116.9× real-time** (`q8_0`, 25.68 s EN in 219.8 ms) and **113.5× real-time** in **`q4_1`** using **519.6 MiB GPU** (auto-detected by `lunatic-local transcribe`, see [Nemotron 3.5 ASR recipe](recipes/nemotron-3.5-asr/nemotron-3.5-asr-apple-silicon.md)). Includes verified Mamba-2 SSM Metal kernel & config foundation for `NVIDIA-Nemotron-3.5-Transcribe-30B-A4B`.
- **OpenAI Whisper Large v3 & Large v3 Turbo:** native Metal 4 and zero-`cuBLAS` CUDA support with `.asrc` weight caching, up to **35.3× real-time** per 30 s window on Apple M4 (`30.2×` on 25.68 s EN in `hybrid_q4`, `34.4×` on 10 s EN with `WHISPER_DYNAMIC=1`, `610+ tok/s` decode, **6.62%** 9-language FLEURS WER/CER in `q8_0`) and up to **387.9× real-time** on `1×` RTX 3090 (`66.2 ms` on 25.68 s EN in `q4_1`, **`2,850 tok/s`** Turbo / **`423 tok/s`** Large v3 decode, auto-detected by `lunatic-local transcribe` & `serve`; see [Apple Silicon](recipes/whisper-v3/whisper-v3-apple-silicon.md) & [RTX 3090](recipes/whisper-v3/whisper-v3-rtx3090.md) recipes).

### Flint v1.1 on a 16 GiB M4 (experimental mixed precision)

The [Flint M4 recipe](recipes/flint-v1.1/flint-v1.1-m4-16gb.md) combines an `i1-IQ2_XXS` base with higher-precision dense weights from Unsloth’s `UD-IQ2_XXS`. The overlay keeps the original routed experts and adds about 2.5 GB on disk including its sidecar. These are `perf_flint` measurements with speculative decoding disabled (`LUNATIC_SUFFIX=0`), not a cross-engine comparison.

| Prompt / output tokens | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| 128 / 64 | 291.9 | **50.2** |
| 1,792 / 64 | **411.6** | 46.1 |

The base alone reached 53.7 tok/s at 128 / 64 but produced repetitive text. The mixed model answered a factual HTTP smoke test correctly. Batched prefill and sequential decode matched **12 of 16** greedy tokens on the 64-token parity test, so the paths are not bit-identical.

An optional [Q4_K speed profile](recipes/flint-v1.1/flint-v1.1-m4-16gb.md#experimental-60-toks-profile-metal-4-short-contexts) reached **59.92 tok/s** median wall-clock decode at pp128/tg64 without speculation. It requantizes the dense weights and uses F16 KV. Its pp64 prefill-vs-step agreement was lower (2/16).

For a [high-reuse function rename](recipes/flint-v1.1/flint-v1.1-m4-16gb.md#wide-speculative-decoding-for-code-edits), greedy Q4_K decode reached **203.0 tok/s** using the prompt alone and **241.6 tok/s** with the original file as `prediction`, versus 57.1 tok/s without speculation. Both matched all 384 scalar tokens in this test. These are decode rates, not general chat or end-to-end HTTP rates.

### Qwen4 & Swift-Qwen4 (`qwen4exp`, e.g. `Qwen4-35B-A3B` & `Swift-Qwen4-35B-A3B-GSQ-RCO`) Apple Silicon Metal 4 & UMA Architecture

```bash
# Apple Silicon Metal 4 (M1–M5): Swift-Qwen4-35B-A3B-GSQ-RCO 2-shard trunk + standalone engram/ngram .gguf_file
# Auto-discovers ./engram/* or ./ngram/* PLE tables (ranking compact IQ4_NL/Q5_1/Q8_0 ahead of 41 GiB BF16 via zero-copy mmap, 0 MB wired GPU RAM!),
# inline blk.40 or external *mtp*.gguf (e.g. Strata_mtp-*.gguf), and sibling mmproj-Qwen4-*.gguf vision projector:
./target/release/lunatic-local info models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --ctx 32768
./target/release/lunatic-local serve models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf --reasoning-effort xhigh --port 8080 --ctx 32768

# Optional explicit --ple override when storing standalone engram/ngram tables outside ./engram/ or ./ngram/:
./target/release/lunatic-local serve models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --ple models/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf_file --reasoning-effort high --port 8080 --ctx 65536
```

- **Full-Speed `Swift-Qwen4-35B-A3B` (`GSQ-RCO` / `VAL-APEX` / `bartowski`) Metal 4 Kernels & Zero-Copy `mmap` PLE:**
  - **Standalone `engram/` & `ngram/` Auto-Discovery + Zero-Copy `mmap` `PleTable`:** Automatically discovers standalone `*{engram,ngram,ple}*.{gguf,gguf_file}` tables in `./`, `./engram/`, `./ngram/`, `../engram/`, or `../ngram/` (or `--ple <path>`), ranking UMA-friendly quants (`IQ4_NL`/`IQ4_XS` > `Q5_1`/`Q5_0`/`Q4_K` > `Q6_K`/`Q8_0` > `BF16`) and serving cold n-gram lookups via `MADV_RANDOM` zero-copy `mmap` + direct-mapped pre-dequantized `f32` hot-row cache + multi-core parallel prefill dequantization (`0` syscalls, `0` background threads, `0 MB` wired GPU memory).
  - **16-Lane/Block `IQ3_S`/`IQ3_XXS`/`IQ2_S/XS/XXS`/`IQ1_S/M` MoE + K-Tiled `Q8_0`/`BF16`/`IQ` & Zero-Table `Q4_K`/`Q5_K`/`Q6_K` GEMVs + Native `qwen4_pf_ops.metal` & `q6kp_screen.metal`:** Eliminates 8-lane SIMD under-utilization on `K = 512` `w_down_exps` via 16-lane/block `sh_af` (`SB_STRIDE = 17`) + `sh_grid` threadgroup SRAM codebook caching and branchless IEEE-754 sign-bit XOR in `gemv_id_misc.metal` (with K-tiled `sh_af` across `M = 4..8`), caches `K = 256..8192` activations in threadgroup SRAM across all `BF16` (`qwen4_ops.metal`) and `Q8_0` (`gemv_q8.metal`) dense projections at `M = 1..8`, eliminates `Q4_K` shared-table bank conflicts and `Q6_K` `4*M` activation sums via 2-op signed two's-complement shift-XOR (`^ 0x80808080u`) + 2× wider `M >= 4` `SH_SB = 256` tiles in `gemv_kq.metal` (`3.905 ms = 106.8 GB/s` zero-copy on full `248K × 2048` `Q6_K` LM head, or `2.985 ms = 1.48×` faster with opt-in planar screened `LUNATIC_Q6KP=1` via `q6kp_screen.metal`), replaces SPIRV-Cross prefill elementwise/sort ops with hand-written `qwen4_pf_ops.metal` (`8.7×` faster lock-free SIMD peer-dedup `PF_OP_MOE_SORT_TILES` + single-read register-cached `PF_OP_MOE_SHEXP_COMBINE`), merges `ffn_gate_shexp + ffn_up_shexp` (`[1024, 2048]`) to save 41 dispatches/step, and accelerates grouped MoE prefill (`qwen4_moe_mm.metal`) via 3-tier `BN ∈ {16, 32, 64}` workgroup sizing, `cnt_pad8` partial-tile culling, and safe `sh_p`/`sh_ksigns` SRAM codebooks.
  - **Unified `blk.40` `MTP + ShadowBurstDrafter + T > 0` Speculative Engine & Bit-Exact Deterministic Sparse QSA:** Routes `k = 1` `blk.40` MTP (inline or external `*mtp*.gguf` / `Strata_mtp-*.gguf`, `49,152`-row draft vocab shortlist by default via `QWEN4_MTP_VOCAB`) through `cmd_m2` and batches accepted rounds' `[d0, bonus]` pre-attention `eh_proj + hc_attn + K/V/idx_k` projections into a single `M = 2` pass (`cmd_mtp_acc_and_draft`), while dynamically switching round-by-round to `M ∈ {4, 8}` `ShadowBurstDrafter` / OpenAI `"prediction"` bursts (`232.0 tok/s` plain -> `364.5–378.2 tok/s` hybrid MTP+Burst, `7.359 ms` `M = 4` verify on 4L M4) and exact `T > 0` Leviathan/Chen rejection sampling (`T = 0.6, top_p = 0.95`), alongside zero-atomic warp-prefix radix top-k + 2048-element bitonic-sorted 4-query union in `qwen4_qsa_idx.metal`.
- **Native Block-8 `DFlash 2` Speculative Engine (`Qwen4DFlash2Gpu`, auto-discovered from sibling or `MTP/dflash-Qwen4-*.gguf` or `--draft`):**
  Captures target `attn_hc` taps (`l ∈ [20, 24, 28, 32, 36]`) directly in `F16` during prefill and verify, runs all 5 dynamic-depthwise-conv + sliding-window GQA draft layers in a single pre-recorded Metal 4 command buffer against a `49,152`-row dynamic UMA `lm_head` shortlist (`5×` less draft LM-head traffic), and selects the optimal 8-token joint chain via `< 15 µs` host-resident predecessor/successor Markov codebooks (`0 MB` wired GPU memory; also skips loading 1-token MTP to save `~1 GiB` UMA).
- **Single-Slot FP16 `ReplaySSM` + Shape-Routed `M ∈ {1, 2, 4, 8}` Verify + `BurstEdit` & `T > 0` Rejection Sampling:**
  Halves 30-layer GDN recurrent state storage (`60 -> 30 MiB/slot`, finite-clamped FP16 storage with FP32 register math and bit-exact per-token FP16 state rounding across `M = 1..8`, `cos = 0.999933–0.999973`) and replaces the 9-slot speculative state ring with zero-write read-only verify + `< 0.3 ms` in-place `ReplaySSM` commit (**`-382 MiB` UMA RAM** across live + 3 `PrefixSlot`s, including `100 µs` `DFlash 2` KV-ring prefix snapshots), combined with `ShadowBurstDrafter` / OpenAI `"prediction"` and exact `accept_or_resample_f32` sampling.
- **Multi-Chunk Prefill & UMA Oversubscription Optimizations:**
  Skips unread final-layer (`blk.39`) `Q`/FA2/256-expert MoE work on middle prefill chunks, deduplicates repeated per-chunk Layer-1 PLE n-gram rows in L1 with overlapped next-chunk `MADV_WILLNEED` / NVMe prefetch (plus automatic `exFAT` random-read filesystem warning), and slices oversized `.qsc` sidecars into `256 MiB` decayed-hotness `MTLResidencySet` windows on 16–36 GiB Macs.

## Development & Testing

```bash
# Unit & synthetic GPU kernel tests (no large model files required)
cargo test --workspace

# GPU-vs-CPU kernel parity tests (synthetic tensors, runs on local Vulkan GPU)
cargo test --release -p kernels --test inkling_ops --test qwen35_ops --test vit_ops --test flint_ops -- --nocapture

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

## License

Copyright 2026 LunaRoute, Inc.

Licensed under the [Apache License, Version 2.0](LICENSE). See [NOTICE](NOTICE) for attribution details.
