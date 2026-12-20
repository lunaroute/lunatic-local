# NVIDIA Nemotron 3 / 3.5 Hybrid on RTX 5060 Ti 16GB (`lunatic-local`)

Run the Nemotron Hybrid CUDA family on **1× RTX 5060 Ti 16GB (`TP=1`)** and **2× RTX 5060 Ti 16GB PCIe (`TP=2`, zero NVLink / NCCL / cuBLAS)**:

| Model | 1× RTX 5060 Ti (`TP=1`) | 2× RTX 5060 Ti (`TP=2`) |
|---|---|---|
| **Nemotron-3-Nano-4B** (`Q4_K_M` 2.84 GB, `Q8_0` 4.23 GB) | Fits easily (3.4 GiB VRAM @ 16K) | Supported; single-GPU `TP=1` is faster for prefill |
| **Nemotron-3.5-Decision-8B** (`Q4_K_M` 5.77 GB, `Q8_0` 9.03 GB) | Fits (5.1 GiB @ 8K), decision-only `/v1/decisions` & `/v1/systemone` | Single-GPU `TP=1` |
| **Nemotron-3.5-Lightning-30B-A3B** (`Q4_0` 18.9 GB + external MTP, `UD-Q4_K_M` 25.3 GB inline MTP) | Does **not** fit 16 GiB | **Fits at TP=2** (9.7–12.4 GiB/card @ 8K; 10.1 GiB/card @ 128K for Q4_0), MTP+Burst exact parity |

Verified on `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`16,311 MiB` each, `sm_120a`, 36 SMs, 32 MiB L2, driver `615.71.09`, CUDA `13.2`).

## 1. Build

```bash
CUDA_ARCHS=sm_120a,sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_nemotron
```

## 2. Download Models

```bash
# 2× 16 GiB: Nemotron-3.5-Lightning-30B-A3B Q4_0 + external MTP (smallest / fastest TP=2)
hf download ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF \
  NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf \
  mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf \
  --local-dir models/nemotron-lightning

# Optional higher-quality UD-Q4_K_M (inline MTP, 25.3 GB total, 12.4 GiB/card at TP=2)
hf download unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF \
  NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf \
  --local-dir models/nemotron-lightning-ud

# 1× 16 GiB models
hf download lmstudio-community/NVIDIA-Nemotron-3-Nano-4B-GGUF \
  NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf NVIDIA-Nemotron-3-Nano-4B-Q8_0.gguf \
  --local-dir models/nemotron-nano
hf download ggml-org/NVIDIA-Nemotron-3.5-Decision-8B-GGUF \
  NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf NVIDIA-Nemotron-3.5-Decision-8B-Q8_0.gguf \
  --local-dir models/nemotron-decision
```

## 3. Serve

```bash
# 2× RTX 5060 Ti 16GB: Lightning-30B-A3B Q4_0 + MTP at TP=2
./target/release/lunatic-local serve models/nemotron-lightning/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf \
  --draft models/nemotron-lightning/mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --tp 2 --devices 0,1

# 2× RTX 5060 Ti 16GB: UD-Q4_K_M (inline MTP, 12.4 GiB/card)
./target/release/lunatic-local serve models/nemotron-lightning-ud/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --tp 2 --devices 0,1

# 1× RTX 5060 Ti 16GB: Nano-4B
./target/release/lunatic-local serve models/nemotron-nano/NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --tp 1 --devices 0

# 1× RTX 5060 Ti 16GB: Decision-8B (decision surfaces only)
./target/release/lunatic-local serve models/nemotron-decision/NVIDIA-Nemotron-3.5-Decision-8B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --tp 1 --devices 0
```

## 4. Benchmarks

Prefill and `tg128` from `perf_nemotron` (`ctx 8192`, `chunk 512`, `pp512`), plus `--verify-mtp-parity` (plain vs MTP+Burst greedy, 3 prompts):

| Model / GPUs | Quant | `pp512` (t/s) | Plain decode (t/s) | MTP+Burst (t/s) | MTP parity | VRAM / card |
|---|---|---:|---:|---:|---|---:|
| **Lightning-30B-A3B / 2× TP=2** | `Q4_0` (18.9 GB) | **1,910.8** | **183.3** | **212–249** | **128/128 × 3** | 9.73 GiB @ 8K · 10.14 @ 128K |
| **Lightning-30B-A3B / 2× TP=2** | `UD-Q4_K_M` (25.3 GB) | 1,700.2 | **163.3** | **197–226** | **64/64 × 3** | 12.37 GiB @ 8K |
| **Lightning-30B-A3B / 2× TP=2** | `NVFP4` (19.8 GB, tested) | 1,797.5 | 152.1 | 204–242 | **128/128 × 3** | 13.34 GiB @ 8K (down-expert Q8 repack) |
| **Lightning-30B-A3B / 2× TP=2** | `UD-Q5_K_M` (30.2 GB, inline MTP) | **1,860.2** | 158.6 | **210–266** | **64/64 × 3** | **14.62 GiB @ 8K** (tight; use Q4_K_M for >8K ctx) |
| **Nano-4B / 1× TP=1** | `Q4_K_M` / `Q8_0` | **5,859.1** / 6,409.6 | **135.6** / 97.7 | — | — | 3.41 / 4.56 GiB |
| **Nano-4B / 2× TP=2** | `Q4_K_M` / `Q8_0` | 4,045.9 / 4,085.6 | 192.2 / 158.1 | — | — | 2.08 / 2.56 GiB |
| **Decision-8B / 1× TP=1** | `Q4_K_M` / `Q8_0` | — | single `/v1/decisions` 96 ms (cold); Q8 PASS | — | — | 5.13 / 7.98 GiB |

Direct commands:

```bash
./target/release/perf_nemotron --model models/nemotron-lightning/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf \
  --mtp models/nemotron-lightning/mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf \
  --tp 2 --devices 0,1 --ctx 8192 --chunk 512 --pp 512 --n-gen 128 --verify-mtp-parity
./target/release/perf_nemotron --model models/nemotron-nano/NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf \
  --tp 1 --device 0 --no-mtp --ctx 8192 --chunk 512 --pp 512 --n-gen 128
```

**Quantization coverage:** `Q4_0` is the fastest and smallest 2×16 GiB path. `UD-Q4_K_M` (25.3 GB) fits with ~3 GiB/card headroom and exact MTP parity. `UD-Q5_K_M` (30.2 GB, near the 2×16 GiB ceiling) also passes exact MTP parity at **14.62 GiB/card @ 8K**, but leaves little room for long context; use `UD-Q4_K_M` for 128K. `NVFP4` (19.8 GB) also runs exact, but the 928-wide TP=2 down-expert slice forces a lossless Q8 repack, so it uses 13.3 GiB/card and is not faster; use Q4_0/UD-Q4_K_M/UD-Q5_K_M. `Q6_K_XL` (35 GB) exceeds 2×16 GiB.

How TP=2 works:
- Attention heads (`32Q/2KV`), Mamba-2 heads (`64` heads / `8` groups), dense/shared FFN intermediate widths and MoE expert intermediate dimensions are split per rank; norms, routers, embeddings and the output head are replicated. Each trunk layer's row-parallel partial `d_sub` is summed across both ranks with the existing host-mapped F32 `tpn_push_sum_f32` ring (`GlimmerTpComm`).
- MTP weights are sharded identically. The MoE `ReLU^2` up-projection m=1 vs batched paths must use the same `amax * (1/127)` activation scale to stay bit-identical; `perf_nemotron --verify-mtp-parity` checks this on every run.
- `Nemotron-3.5-Lightning-30B-A3B` uses `Q5_0/Q5_1` expert tensors in the `UD-Q4_K_M` export and `Q4_0` in the `ggml-org` export; both fit 2×16 GiB and achieve exact plain-vs-MTP parity.
