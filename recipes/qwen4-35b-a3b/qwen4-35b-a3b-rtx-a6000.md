# Qwen4-35B-A3B (`qwen4exp`) on NVIDIA RTX A6000 (`1× 48 GB` & `2× 96 GB` PCIe / NVLink `TP=2`)

Native zero-`cuBLAS` / zero-`NCCL` CUDA inference for **Qwen4-35B-A3B** (`35B` MoE + `20.5B` Engram PLE + `2B` native `blk.40` MTP = `56.4B` total parameters, `unsloth/Qwen4-35B-A3B-GGUF` `UD-IQ4_XS` 2-shard) on **1× or 2× NVIDIA RTX A6000** (`sm_86`, 48 GB GDDR6 per card).

Unlike 24 GB cards (which stream shard-2 PLE via `HostPread` at `TP=1`), a single **48 GB RTX A6000 automatically promotes the entire 20.5B Engram PLE table (`11.5 GiB`) into GPU VRAM at `TP=1`** (zero NVMe I/O!) alongside full `128K` context (`34.32 GiB` total VRAM), while raising the default prefill chunk to `2048` and allocating `4` GPU `PrefixSlot`s.

## Download Model & Serve

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "*UD-IQ4_XS*" --local-dir ./models/Qwen4-35B-A3B-UD-IQ4_XS

# 1× RTX A6000 (TP=1, auto VramSharded PLE + chunk=2048, 34.32 GiB @ 128K!)
./target/release/lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 1 --devices 0 --ctx 131072 --n-draft 2 --port 8080

# 2× RTX A6000 (TP=2, auto NVLink 3.0 or PCIe PeerDmaFp8 + VramSharded PLE, 18.99 GiB/card @ 128K)
./target/release/lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --ctx 131072 --n-draft 2 --port 8080
```

## Measured Benchmarks (`1×`, `2×` PCIe, & `2×` NVLink 3.0 Full-300 W RTX A6000 vs `llama.cpp` `3a4d304`)

| GPUs | Engine / Mode | `pp512` (t/s) | `pp2048` (t/s) | `tg128` Plain | `tg128` MTP (`nd=2`) | `125K` Sparse-QSA NIAH & Turn-2 Prefix Cache | VRAM / Card |
|---:|---|---:|---:|---:|---:|---|---:|
| **1× A6000** (`TP=1`) | **`lunatic-local` CUDA (Auto VRAM PLE, `chunk=2048`)** | **`3,914.9`** *(**+44.1%**!)* | **`5,043.8`** *(**+52.9%**!)* | **`141.5 t/s`** *(+34.0%)* | **`177.9 t/s`** *(**+68.5%**!)* | **PASS** (`582139`, `2,068.5 t/s` pf, `123.4 t/s` dec; Turn-2 **`68.6 ms`** TTFT @ `133.6 t/s`) | **32.71 GiB** *(34.32 @ 128K)* |
| **1× A6000** | `llama.cpp` `3a4d304` CUDA (`-ngl 99 -fa 1`) | 2,717.4 | 3,298.1 | 105.57 t/s | — | — | ~30.5 GiB |
| **2× A6000** (`TP=2` PCIe) | **`lunatic-local` CUDA (PCIe `TP=2`, VRAM PLE)** | **`4,868.5`** *(+34.2%)* | **`6,055.0`** *(**+33.8%**!)* | **`164.6 t/s`** *(+48.3%)* | **`204.5 t/s`** *(**+84.3%**!, 24/24 exact)* | **PASS** (`582139`, `2,412.0 t/s` pf; Turn-2 **`57.3 ms`** TTFT @ `137.4 t/s`) | **17.84 GiB** *(18.99 @ 128K)* |
| **2× A6000** (`TP=2` **NVLink**) | **`lunatic-local` CUDA (auto NVLink `PeerBarPush`)** | **`5,320.7`** *(**+46.7%**!)* | **`6,737.7`** *(**+48.9%**!)* | **`167.5 t/s`** *(+50.9%)* | **`215.7 t/s`** *(**+94.3%**!, 24/24 exact)* | **PASS** (`18.99 GiB/card`) | **17.96 GiB** *(18.99 @ 128K)* |
| **2× A6000** | `llama.cpp` `3a4d304` CUDA (`-sm layer`) | 3,627.8 | 4,526.2 | 110.97 t/s | — | — | ~16.0 GiB |

Live HTTP E2E verified on `2× RTX A6000` (`--tp 2 --ctx 32768`): `/health`, `/v1/chat/completions`, `/v1/messages`, `/v1/decisions` (`is_billing=0.9999`, `team=billing 0.9995`, `65.6%` prefix cache hit), and `/v1/systemone` (`dept=engineering 0.9948`, `urgency=Low 0.7516`).
