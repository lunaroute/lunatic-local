# Qwen4-35B-A3B on NVIDIA RTX 5090 (`sm_120a`, 32 GB)

Native Blackwell (`sm_120a`) CUDA support for **`Qwen4-35B-A3B`** in `lunatic-local` — loading
**unmodified HuggingFace safetensors** (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`)
directly in a single zero-CUDA-runtime-dependency binary (`dlopen("libcuda.so.1")`, `GLIBC <= 2.35`,
no `libcublas`, no Python, no PyTorch, no checkpoint repacking).

## Choosing expert precision for HF checkpoints

These RTX 5090 benchmarks use **native NVFP4**. For `Qwen/Qwen4-35B-A3B-FP8`, CUDA instead defaults to `experts=mxfp8` at TP=1 or TP=2. It converts 128×128 E4M3 blocks to E4M3 with a power-of-two scale per 32 values. This keeps 8-bit codes, **not** the exact HF values. There is no automatic downgrade on allocation failure. The routed experts alone occupy about 30.94 GiB at TP=1 (14.06 GiB more than NVFP4), before dense weights, scratch, KV, PLE or a draft. Use two cards or a higher-memory GPU for this path.

```bash
# Preserve 8-bit expert storage across two cards
./target/release/lunatic-local serve ./Qwen4-35B-A3B-FP8 --tp 2 --devices 0,1 --ctx 8192
# Explicitly request the previous lossy 4-bit conversion on a single 32 GB card
./target/release/lunatic-local serve ./Qwen4-35B-A3B-FP8 --nvfp4-moe --ctx 8192
```

Both `serve` and `perf_qwen4_cuda` accept `--nvfp4-moe` or `LUNATIC_QWEN4_NVFP4_MOE=1`. Check `experts=` in startup output. `--bf16` applies to dense projections, the head and MTP, **not** routed experts. BF16/F32 expert checkpoints still use NVFP4 round-to-nearest conversion with a warning. Native NVFP4 checkpoints and GGUF loading are unchanged.

## Verified Live 575 W RTX 5090 Benchmarks

Measured live on a stock 575 W NVIDIA GeForce RTX 5090 (32 GB GDDR7) over `/v1/chat/completions`
SSE and `perf_qwen4_cuda` using `RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`:

| Workload | Config | Throughput | Avg TTFT | VRAM | Notes |
|---|---|---:|---:|---:|---|
| **64-Slot Batching — Structured JSON (512 tok)** | `--slots 64 --ctx 4096` | **6,511.0 tok/s** (e2e SSE) | `79.4 ms` | `28.2 GiB` | Dual-graphed Batched Speculative DFlash2 + `SuffixHashTable`, 100% lossless (`32,768` tok in `5.03 s`) |
| **64-Slot Batching — Code (256 tok)** | `--slots 64 --ctx 4096` | **4,094.6 tok/s** (e2e SSE) | `80.5 ms` | `28.2 GiB` | Lossless batched DFlash2 (`16,384` tok in `4.00 s`) |
| **64-Slot Batching — Prose (256 tok)** | `--slots 64 --ctx 4096` | **2,836.2 tok/s** (e2e SSE) | `80.4 ms` | `28.2 GiB` | Adaptive batched DFlash2 + plain fallback (`16,384` tok in `5.78 s`) |
| **32-Slot Batching — Structured JSON (512 tok)** | `--slots 64 --ctx 4096` | **4,601–4,705 tok/s** (e2e SSE) | `61–64 ms` | `28.2 GiB` | Dual-graphed Batched Speculative DFlash2 |
| **64-Slot Batching — Stochastic (`temp=1.0, top_p=0.95`)** | `--slots 64 --ctx 4096` | **2,075–2,183 tok/s** (decode) | `141–144 ms` | `25.6 GiB` | On-GPU `ink2_sample_rows_f32` nucleus sampling |
| **Single-User — Structured JSON (`c=1`)** | `--ctx 32768` | **1,092–1,130 tok/s** (decode) | `18–31 ms` | `21.4 GiB` | 1-sync CUDA-Graphed DFlash2 + `SuffixHashTable` (`w ∈ {4,8,12,16,32}`), lossless |
| **Single-User — Thinking (`effort=high`, `c=1`)** | `--ctx 32768` | **714–807 tok/s** (decode) | `19–29 ms` | `21.4 GiB` | Native `<think>` + `reasoning_content` SSE |
| **Single-User — Code Edit / Refactor (`c=1`)** | `--ctx 32768` | **667–883 tok/s** (decode) | `21–28 ms` | `21.4 GiB` | Lossless DFlash2 + `SuffixHashTable` |
| **Single-User — Prose (`c=1`)** | `--ctx 32768` | **325.8 tok/s** (decode) | `18.0 ms` | `22.5 GiB` | Adaptive `w = 4` (`ema_acc < 2.15`) |
| **Single-User — Plain `m=1` (`--no-draft`)** | `--ctx 32768` | **241.4 tok/s** (`256.8` w/ `Q4_HC_DOWN_M1=1`) | `17–21 ms` | `21.1 GiB` | CUDA-Graphed `m=1` decode |
| **Cold Prefill (`pp4096` / `pp16384`)** | `--chunk 4096 --ctx 32768` | **15,889 / 14,460 tok/s** | — | `21.9 GiB` | 8-way V-Split WY TC GDN + dense-prefix FA2 + 4-warp `uint4` TC QSA |
| **64K Needle-in-a-Haystack** | `--ctx 66000 --chunk 4096` | **12,133.1 tok/s** prefill, **PASS** | — | `22.3 GiB` | Exact retrieval (`"739184"`) with FP8 KV + Lightning k-pool indexer |
| **Correctness & Safety** | `--verify-parity` + `memcheck` | **3/3 bit-exact greedy parity**, **0 `memcheck` errors** | — | — | Verified against plain non-speculative decode |

## Quick Start

### 1. Download Checkpoints

```bash
huggingface-cli download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./Qwen4-35B-A3B-NVFP4
huggingface-cli download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./Qwen4-35B-A3B-Dflash2
```

### 2. Build (CUDA `sm_120a` only)

```bash
LUNATIC_CUDA_ARCH=sm_120a cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_qwen4_cuda
```

### 3. Serve OpenAI / Anthropic HTTP API

Single-user low-latency (`32K` context, ~22.5 GiB VRAM):

```bash
./target/release/lunatic-local serve ./Qwen4-35B-A3B-NVFP4 \
  --draft ./Qwen4-35B-A3B-Dflash2 \
  --ctx 32768 --port 8080
```

High-concurrency 64-slot batched speculative serving (`6,511 tok/s` structured / `4,095 tok/s` code / `2,836 tok/s` prose):

```bash
LUNATIC_SLOTS=64 ./target/release/lunatic-local serve ./Qwen4-35B-A3B-NVFP4 \
  --draft ./Qwen4-35B-A3B-Dflash2 \
  --ctx 4096 --port 8080
```

### 4. Benchmark & Parity Verification

```bash
# Bit-exact greedy parity (speculative vs plain m=1)
./target/release/perf_qwen4_cuda --model ./Qwen4-35B-A3B-NVFP4 --draft ./Qwen4-35B-A3B-Dflash2 --ctx 32768 --verify-parity

# Prefill & 64K NIAH
./target/release/perf_qwen4_cuda --model ./Qwen4-35B-A3B-NVFP4 --no-draft --ctx 32768 --chunk 4096 --pp 16384
./target/release/perf_qwen4_cuda --model ./Qwen4-35B-A3B-NVFP4 --no-draft --ctx 66000 --chunk 4096 --niah 64000
```

## Swift-Qwen4-35B-A3B on RTX 5090 (`sm_120a`, 32 GB)

`lunatic-local` supports **`Swift-Qwen4-35B-A3B`** on RTX 5090 in both native HuggingFace safetensors (Transformers v5 fused-3D experts) and quantized GGUF (`GSQ-RCO IQ3_S` / `UD-IQ4_XS` / `Q4_K_M`) with `BK=128` `IMMA32`, `chunk=2048/4096`, `sm_120a` PDL, and deterministic QSA top-k:

```bash
# 1. Native HuggingFace safetensors (ukisai/Swift-Qwen4-35B-A3B, on-load GPU NVFP4 ~21 GiB VRAM, chunk=4096)
./target/release/lunatic-local serve ./Swift-Qwen4-35B-A3B \
  --ctx 32768 --port 8080

# 2. Quantized GGUF + external PLE table (HostMmap zero-copy default, ~17 GiB VRAM, chunk=2048)
./target/release/lunatic-local serve ./Swift-Qwen4-35B-A3B-IQ3_S.gguf \
  --ple ./Swift-Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --ctx 32768 --n-draft 2 --port 8080

# 3. Quantized GGUF with full 20.5B IQ4_NL PLE pinned in 32 GB RTX 5090 VRAM (~29 GiB total, zero host I/O!)
./target/release/lunatic-local serve ./Swift-Qwen4-35B-A3B-IQ3_S.gguf \
  --ple ./Swift-Qwen4-35B-A3B-engram-IQ4_NL.gguf_file \
  --ple-gpu --ctx 32768 --n-draft 2 --port 8080
```

## Architecture Highlights

- **4-Stream Hyper-Connections (`qwen4_hc_ple.cu`):** Fused hardware FP8→F16 Tensor-Core `q4_hc_up_mix_tc`, Split-K=8 Tensor-Core `q4_hc_down_splitk_fp8` (plus opt-in zero-smem `q4_hc_down_m1_fp8` via `Q4_HC_DOWN_M1=1`), and Layer-2 zero-copy `mmap` PLE Engram (`q4_ple_gate_norm`, `q4_ple_conv_add`, `q4_ple_commit_hist`).
- **Gated DeltaNet (`qwen4_gdn.cu`):** Packed `[QKVZ|b|a]` projections, parallel `grid.y = B` `q4_gdn_prep`, 8-token staged `q4_gdn_deltarule_fast`, 2-stage 8-way V-Split parallel WY Tensor-Core `q4_gdn_wy_prep_chunk32` + `q4_gdn_prefill_chunk32` (`256` CTAs), and single-launch 30-layer `q4_gdn_commit_all`.
- **Qwen Sparse Attention + Lightning k-Pool Indexer (`qwen4_qsa.cu`):** Dense-prefix FA2 (`q4_qsa_prefill_fa2`) for `pos < 2048`, 4-byte radix `q4_qsa_indexer_topk`, and 4-warp `uint4` scalar-scale-hoisted GQA-8 Tensor-Core `q4_qsa_attend_tc_splitk`.
- **Dual-Graphed DFlash 2 Drafter (`qwen4_dflash2.cu`, `qwen4_dflash2.rs`):** Per-slot KV rings (up to 64 slots), VRAM selector codebooks (with automatic host-mapped fallback), 40,960-row ASCII/code-weighted FP8 shortlist, `ink2_fp8_tc_gemm_64x64` (`4×` CTAs for `M = 32..512`), and per-slot `SuffixHashTable` (`w ∈ {4, 8, 12, 16, 32}`).

## UVA Pinned Host-RAM KV (`--host-kv` / Auto-Spill)

When requested `slots × ctx` exceeds free 32 GB VRAM on RTX 5090 (or explicitly via `--host-kv` / `LUNATIC_HOST_KV=1`), both `Qwen4` HF (`qwen4_runner.rs`, with write-through VRAM hot ring + 1-layer VRAM prefill staging) and `Qwen4` GGUF (`qwen4.rs`, with 1-layer VRAM prefill staging) automatically spill QSA K/V/scales to GPU-mapped pinned host RAM while keeping `idx_k_pool`, GDN states, and CUDA Graphs intact (`100%` bit-exact parity verified on both HF `M=1` / `DFlash-2` / hot-ring wrap-around + rollback / 4-slot `clone_slot` and GGUF `M=1` / `MTP` / prefix-cache Turn-2).

Measured on **1× RTX 5090 32 GB (123 GB host RAM, PCIe Gen5 x16; note: test container used overlayfs-backed `dev_ple=false` mmap PLE, bounding absolute speed on both VRAM and UVA arms equally)**:

| Mode / Workload | VRAM (`--no-host-kv`) | UVA Host KV (`--host-kv` / Auto) | VRAM / Pinned Host KV | Notes |
|---|---:|---:|---:|---|
| **HF `60K` NIAH (`ctx=65536`)** | `1,673.0` pf / `56.7` dec (`PASS`) | **`1,688.0` pf / `52.9` dec (`PASS`)** | `21.59` / `0.63 GiB` | Zero prefill regression (`1L` stage) |
| **HF `500K` NIAH (`ctx=524288`)** | *(tight VRAM)* | **`661.0` pf / `34.1` dec (`PASS`)** | **`22.29`** / `5.04 GiB` | **Unlocked** (`1M` loads in `23.09 GiB` + `10.08 GiB` host) |
| **HF `64`-slot `ctx=29760` (`p=2048`)** | *(clamped to `4K`)* | **`303.6 tok/s` agg** (`4K` hot ring) | **`29.46`** / `18.31 GiB` | **7.3× larger per-slot ctx** (`4K → 29.8K`), auto-clamped to `123 GB` host budget |
| **HF `64`-slot `ctx=29760` (`p=8192`, shared)** | *(OOM)* | **`79,513` pf (`6.59s`) / `230.1` dec** | **`29.46`** / `18.31 GiB` | `524,288` active tokens across 64 slots |
| **GGUF `UD-IQ4_XS` `32K` (`M=1` / `MTP`)** | `61.4 / 81.5 tok/s` (`24/24`) | `58.5 / 75.8 tok/s` (`24/24`) | `20.29` / `0.37 GiB` | `-4.6% / -7.1%` vs VRAM |
| **GGUF `UD-IQ4_XS` `250K` NIAH** | *(OOM on 1× 32 GB)* | **`1,248.4` pf / `68.7` T2 dec (`PASS`)** | **`20.36`** / `2.92 GiB` | **Unlocked**, `100.0%` T2 prefix hit (`216.1 ms` TTFT) |

```bash
# 64 concurrent ~30K-context slots on 1x RTX 5090 (auto UVA host KV: 29.46 GiB VRAM + 18.31 GiB pinned RAM)
./target/release/lunatic-local serve ./Qwen4-35B-A3B-NVFP4 \
  --draft ./Qwen4-35B-A3B-Dflash2 --slots 64 --ctx 32768 --port 8080
```
