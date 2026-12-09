# Qwen4-35B-A3B on NVIDIA RTX 5090 (`sm_120a`, 32 GB)

Native Blackwell (`sm_120a`) CUDA support for **`Qwen4-35B-A3B`** in `lunatic-local` — loading
**unmodified HuggingFace safetensors** (`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`)
directly in a single zero-CUDA-runtime-dependency binary (`dlopen("libcuda.so.1")`, `GLIBC <= 2.35`,
no `libcublas`, no Python, no PyTorch, no checkpoint repacking).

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

## Architecture Highlights

- **4-Stream Hyper-Connections (`qwen4_hc_ple.cu`):** Fused hardware FP8→F16 Tensor-Core `q4_hc_up_mix_tc`, Split-K=8 Tensor-Core `q4_hc_down_splitk_fp8` (plus opt-in zero-smem `q4_hc_down_m1_fp8` via `Q4_HC_DOWN_M1=1`), and Layer-2 zero-copy `mmap` PLE Engram (`q4_ple_gate_norm`, `q4_ple_conv_add`, `q4_ple_commit_hist`).
- **Gated DeltaNet (`qwen4_gdn.cu`):** Packed `[QKVZ|b|a]` projections, parallel `grid.y = B` `q4_gdn_prep`, 8-token staged `q4_gdn_deltarule_fast`, 2-stage 8-way V-Split parallel WY Tensor-Core `q4_gdn_wy_prep_chunk32` + `q4_gdn_prefill_chunk32` (`256` CTAs), and single-launch 30-layer `q4_gdn_commit_all`.
- **Qwen Sparse Attention + Lightning k-Pool Indexer (`qwen4_qsa.cu`):** Dense-prefix FA2 (`q4_qsa_prefill_fa2`) for `pos < 2048`, 4-byte radix `q4_qsa_indexer_topk`, and 4-warp `uint4` scalar-scale-hoisted GQA-8 Tensor-Core `q4_qsa_attend_tc_splitk`.
- **Dual-Graphed DFlash 2 Drafter (`qwen4_dflash2.cu`, `qwen4_dflash2.rs`):** Per-slot KV rings (up to 64 slots), VRAM selector codebooks (with automatic host-mapped fallback), 40,960-row ASCII/code-weighted FP8 shortlist, `ink2_fp8_tc_gemm_64x64` (`4×` CTAs for `M = 32..512`), and per-slot `SuffixHashTable` (`w ∈ {4, 8, 12, 16, 32}`).
