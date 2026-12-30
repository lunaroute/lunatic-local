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

| Model / GPUs | Quant | `pp512` (t/s) | Plain decode (t/s) | MTP+Burst (t/s) | `tg128` (t/s) | MTP parity | VRAM / card |
|---|---|---:|---:|---:|---:|---|---:|
| **Lightning-30B-A3B / 2× TP=2** | `Q4_0` (18.9 GB) | **5,511.5** (`92.9 ms`) | **204.5** | **235.6–269.6** | **344.4** | **128/128 × 3** | 9.57 GiB @ 8K · 9.98 @ 128K |
| **Lightning-30B-A3B / 2× TP=2** | `UD-Q4_K_M` (25.3 GB) | **5,174.6** (`98.9 ms`) | **193.0** | **231.6–268.0** | **341.9** | **128/128 × 3** | 12.20 GiB @ 8K |
| **Lightning-30B-A3B / 2× TP=2** | `UD-Q5_K_M` (30.2 GB, inline MTP) | **4,983.6** (`102.7 ms`) | **173.8** | **248.4–292.1** | **393.1** | **128/128 × 3** | **14.45 GiB @ 8K** (tight; use Q4_K_M for >8K ctx) |
| **Nano-4B / 1× TP=1** | `Q4_K_M` / `Q8_0` | **5,859.1** / 6,409.6 | **135.6** / 97.7 | — | — | — | 3.41 / 4.56 GiB |
| **Nano-4B / 2× TP=2** | `Q4_K_M` / `Q8_0` | 4,045.9 / 4,085.6 | 192.2 / 158.1 | — | — | — | 2.08 / 2.56 GiB |
| **Decision-8B / 1× TP=1** | `Q4_K_M` / `Q8_0` | — | single `/v1/decisions` 96 ms (cold); Q8 PASS | — | — | — | 5.13 / 7.98 GiB |

Direct commands:

```bash
./target/release/perf_nemotron --model models/nemotron-lightning/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf \
  --mtp models/nemotron-lightning/mtp-NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_0.gguf \
  --tp 2 --devices 0,1 --ctx 8192 --chunk 512 --pp 512 --n-gen 128 --verify-mtp-parity
./target/release/perf_nemotron --model models/nemotron-nano/NVIDIA-Nemotron-3-Nano-4B-Q4_K_M.gguf \
  --tp 1 --device 0 --no-mtp --ctx 8192 --chunk 512 --pp 512 --n-gen 128
```

**Quantization coverage:** `Q4_0` (`9.57 GiB/card @ 8K`, `5,511.5 tok/s` `pp512`, `204.5 tok/s` plain, `236–270 tok/s` MTP+Burst) is the smallest and fastest prefill path on `2×16 GiB`. `UD-Q4_K_M` (`12.20 GiB/card @ 8K`, `5,174.6 tok/s` `pp512`, `193.0 tok/s` plain, `232–268 tok/s` MTP+Burst) fits with `>3 GiB/card` headroom and exact `128/128 × 3` MTP parity. `UD-Q5_K_M` (`14.45 GiB/card @ 8K`, `4,983.6 tok/s` `pp512`, `248–292 tok/s` MTP+Burst, `393.1 tok/s` `tg128`) also passes exact `128/128 × 3` MTP parity near the `2×16 GiB` ceiling; use `UD-Q4_K_M` or `Q4_0` for `128K` context. `Q6_K_XL` (`35 GB`) exceeds `2×16 GiB`.

How TP=2 works:
- Attention heads (`32Q/2KV -> 16Q/1KV`), Mamba-2 heads (`64` heads / `8` groups -> `32` heads / `4` groups), dense/shared FFN intermediate widths, MoE expert intermediate dimensions (`1856 -> 928`), and `output.weight` (`131072 -> 65536` rows/rank) are split per rank; norms, routers, and host-mapped token embeddings are replicated.
- Small-M decode/verify (`M <= 16`) uses in-graph BF16 host-mapped push-sum (`tpn_push_sum_bf16`, `2 B/elem`, token-independent so `M=1` and `M=2..4` verify remain bit-identical; set `NH_TP_F32=1` to force FP32), while prefill (`M >= 18`) uses Copy-Engine FP8 DMA (`1.0625 B/elem`), and greedy token selection exchanges 64-part argmax candidates in-graph (`tpn_vocab_argmax_parts`).
- MoE prefill (`total_pairs > 128`) dispatches `IMMA32` Tensor-Core grouped kernels (`nh_moe_up_relu2_{q4_0,q5_0,q5_1,iq4nl,q8}_imma32` and 32-elem-tail `qsc_moe_w2_{q4_0,q5_0,q5_1,iq4nl,q8}_imma32`), lifting `pp512` `2.68×–3.04×` to `4,984–5,512 tok/s` while preserving `128/128 × 3` exact `--verify-mtp-parity`.
- **PCIe Gen5 x8 `PHB` verification:** `Lightning-30B-A3B Q4_0 + MTP` hits **`6,211.5 tok/s` `pp2048`** (`203` plain / `220–249` MTP+Burst / `291.7` burst `tg128`, `128/128 × 3` exact, `9.66 GiB/card @ 32K`), `Nano-4B Q4_K_M` hits **`5,312.4 tok/s` `pp2048`** / `126.8 tok/s`, and `Decision-8B Q4_K_M` scores a 3-question `/v1/systemone` batch in **`218.3 ms`** (`5.02 GiB`). External `mtp-*.gguf` auto-discovery now requires a matching model stem so mixed directories never attach a mismatched MTP head.
