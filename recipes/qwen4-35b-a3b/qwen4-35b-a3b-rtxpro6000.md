# Qwen4-35B-A3B on `1× NVIDIA RTX PRO 6000` (`96 GB`, `600 W`, `sm_120a`)

Verified on `1× NVIDIA RTX PRO 6000 Blackwell Workstation Edition` (`97,887 MiB` GDDR7 @ `1,792 GB/s`, `188` SMs, `128 MiB` L2, `600.00 W` power limit, driver `620.70.10`, CUDA `13.2`, ECC `Disabled`) with zero-`cuBLAS` / zero-`NCCL` `lunatic-local` `0.5.11` binaries. Full all-model report: [`docs/superpowers/specs/2026-12-21-rtxpro6000-allmodels-benchmarks.md`](../../docs/superpowers/specs/2026-12-21-rtxpro6000-allmodels-benchmarks.md).

On 96 GB discrete Blackwell GPUs, `lunatic-local` automatically uploads the entire **20.5B Engram PLE n-gram table** into GPU GDDR7 (`dev_ple=true` for both single-user and `--slots 64` continuous batching — zero host `mmap` page faults and zero env flags required!), sets `--chunk 4096`, overlaps Shared-Expert projections on `shexp_stream` concurrently with routed `NVFP4` MoE inside captured CUDA Graphs, and enables `T >= 0` GPU `DFlash-2` speculative rejection sampling.

## 1. Build

```bash
CUDA_ARCHS=sm_120a,sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_qwen4 --bin perf_qwen4_cuda
```

## 2. Option A — Native HF `NVFP4` + `DFlash2` (`735–888 tok/s` `c=1`, `5,884 tok/s` `c=64`)

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./models/Qwen4-35B-A3B-Dflash2

# Bit-exact greedy & T=0.6 sampled speculative parity + single-user benchmark (auto dev_ple=true, chunk=4096)
./target/release/perf_qwen4_cuda \
  --model ./models/Qwen4-35B-A3B-NVFP4 \
  --draft ./models/Qwen4-35B-A3B-Dflash2 \
  --ctx 32768 --verify-parity
./target/release/perf_qwen4_cuda \
  --model ./models/Qwen4-35B-A3B-NVFP4 \
  --draft ./models/Qwen4-35B-A3B-Dflash2 \
  --ctx 32768 --iters 512

# Single-user HTTP server (42.79 GiB VRAM @ 32K, 43.80 GiB @ 128K)
./target/release/lunatic-local serve ./models/Qwen4-35B-A3B-NVFP4 \
  --draft ./models/Qwen4-35B-A3B-Dflash2 --ctx 32768 --port 8080

# 64-slot high-concurrency continuous batching server (49.53 GiB VRAM w/ GPU-resident 20.5B PLE!)
./target/release/lunatic-local serve ./models/Qwen4-35B-A3B-NVFP4 \
  --draft ./models/Qwen4-35B-A3B-Dflash2 --slots 64 --ctx 4096 --port 8080
```

| Workload | Measured Throughput | TTFT | VRAM | Notes |
|---|---:|---:|---:|---|
| **64-Slot Batching — Structured JSON (`64 × 512`)** | **`5,883.8 tok/s` E2E** | `57.0 ms` p50 | `49.53 GiB` | Auto GPU PLE (`0` cold page faults) |
| **64-Slot Batching — Python Code (`64 × 256`)** | **`4,748.7 tok/s` E2E** | `57.3 ms` p50 | `49.53 GiB` | **`+16.0%`** over RTX 5090 (`4,094.6 tok/s`) |
| **64-Slot Batching — Prose (`64 × 256`)** | **`2,707.3 tok/s` E2E** | `56.8 ms` p50 | `49.53 GiB` | Adaptive batched DFlash2 |
| **64-Slot Batching — Stochastic (`temp=1.0, top_p=0.95`)** | **`3,225.4 tok/s` E2E** (`2,647.7` distinct) | `102.5 ms` p50 | `49.53 GiB` | **`+48%..+55%`** over RTX 5090 (`2,075–2,183`) |
| **Single-User CLI — JSON / Code / Prose** | **`888.2 / 735.5 / 343.0 tok/s`** | `15.5–16.6 ms` | `42.79 GiB` | `3/3` exact greedy parity; plain `M=1` **`259.0 tok/s`** |
| **Single-User CLI — Sampled `T=0.6` (`JSON / code / prose`)** | **`829.3 / 620.7 / 328.7 tok/s`** | `15.7–16.8 ms` | `42.79 GiB` | `3/3` exact `--verify-sampled` |
| **Cold Prefill (`pp4096` / `pp16384`)** | **`15,074.4 / 13,528.3 tok/s`** | `0.27 / 1.21 s` | `42.15 GiB` | `--no-draft`, auto `chunk=4096` |
| **`128K` Sparse-QSA NIAH (`128,000` tok)** | **`10,002.9 tok/s` pf · `177.6 tok/s` dec** | `12.80 s` | `43.80 GiB` | **PASS** (`"739184"`) |
| **Live HTTP SSE (`512` tok) — JSON / Code / Prose** | **`792.8 / 699.8 / 357.2 tok/s` E2E** | `17.5–19.8 ms` | `42.79 GiB` | Post-TTFT decode: **`815.1 / 717.8 / 361.0 tok/s`** |

## 3. Option B — GGUF `UD-IQ4_XS` + `DFlash-2` (`606–877 tok/s`, `17,514 tok/s` `pp4096`)

On `>= 80 GiB` GPUs, `Qwen4` GGUF automatically keeps lossless `FP16` QSA KV up to `131,072` (`128K`) tokens alongside `VramSharded` 20.5B PLE (`32.17 GiB` @ `32K`, `34.10 GiB` @ `128K`):

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include "*UD-IQ4_XS*" --local-dir ./models/Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF --include "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf" --local-dir ./models/Qwen4-35B-A3B-GGUF

./target/release/perf_qwen4 \
  --model ./models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash ./models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --tp 1 --ctx 32768 --gen 128

./target/release/lunatic-local serve \
  ./models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --draft ./models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --ctx 131072 --port 8080
```

- **CLI Decode (`tg128`)**: Plain `M=1` **`295.0 tok/s`** (`24/24` exact vs `llama.cpp`) · `DFlash-2` **`605.9 tok/s`** math (`128/128` exact) · **`756.3 tok/s`** Python · **`877.4 tok/s`** JSON (`128/128` exact, `90.2%` accept, `7.11 tok/rnd`).
- **Prefill & `125K` NIAH**: `pp4096` **`17,514.0 tok/s`** (`233.9 ms`); `125K` NIAH **PASS** (`582139`, **`16,760.4 tok/s`** prefill in `7.46 s`, Turn-2 `100.0%` prefix-cache hit in **`17.4 ms`**, **`304.4 tok/s`** depth decode).
- **Live HTTP SSE (`256` tok)**: **`587.4 / 694.5 / 251.0 tok/s` E2E** (code / JSON / prose; `612.5 / 729.5 / 254.6 tok/s` decode) · **`BurstEdit` `"prediction"`: `698.2 tok/s` E2E (`715.5 tok/s` decode)**.

## 4. UVA Pinned Host-RAM KV (`--host-kv` / Auto-Spill + Write-Through VRAM Hot Ring)

When requested `slots × ctx` exceeds free VRAM on discrete GPUs (or explicitly via `--host-kv` / `LUNATIC_HOST_KV=1`; disable with `--no-host-kv`), Qwen4 keeps `idx_k_pool`, GDN states, DFlash-2 rings, and 20.5B GPU PLE in VRAM while allocating QSA K/V/scales in GPU-mapped pinned host RAM (`HostMappedBuffer`, `CU_MEMHOSTALLOC_DEVICEMAP | PORTABLE`). A write-through VRAM hot ring (`4,096` tok/slot) + single-layer shared VRAM prefill staging buffer keeps single-launch CUDA Graphs intact (`0` CPU syncs, `100%` bit-exact parity across `M=1`, `DFlash-2`, hot-ring wrap-around + rollback, and `clone_slot`).

Measured on **RTX PRO 6000 Blackwell Workstation Edition (96 GB VRAM, 378 GB cgroup / 755 GB host RAM, PCIe Gen5 x16, HF `NVFP4 + DFlash2 + dev_ple=true`)**:

| Workload | VRAM (`--no-host-kv`) | UVA Host KV (`--host-kv` / Auto) | VRAM / Pinned Host KV | Delta vs VRAM |
|---|---:|---:|---:|---|
| **Single-slot `32K` (code / JSON / prose)** | `703.5 / 952.4 / 313.8 tok/s` | **`703.1 / 952.4 / 313.8 tok/s`** | `42.55` / `0.31 GiB` | **`0.0%`** (hot ring hit) |
| **Single-slot `125K` NIAH** | `10,049.3` pf / `232.7` dec (`PASS`) | **`9,711.4` pf / `162.0` dec (`PASS`)** | `42.71` / `1.26 GiB` | **`-3.4%` pf** (`6.3×` vs pure UVA) |
| **Single-slot `1M` (`1,000,000` tok) NIAH** | `3,445.3` pf / `227.3` dec (`53.12 GiB`) | **`3,212.3` pf / `180.6` dec (`PASS`)** | **`44.10`** / `10.08 GiB` | **`-9.02 GiB` VRAM**, `-6.8%` pf |
| **64-slot `4K` DFlash2 (`p=2048`)** | `16,976` pf / `3,105.3` dec | **`16,901` pf / `3,103.7` dec** | `49.54` / `2.52 GiB` | **`-0.4%` pf / `-0.05%` dec** |
| **64-slot `4K` Plain (`p=2048`)** | `17,154` pf / `3,393.2` dec | **`17,059` pf / `3,392.3` dec** | `46.61` / `2.52 GiB` | **`-0.5%` pf / `-0.03%` dec** |
| **64-slot `128K` (`p=4096`, `dev_ple=true`)** | *(OOM: needs ~120 GiB VRAM)* | **`15,792.1` pf / `1,607.0` dec** | **`53.60`** / **`80.62 GiB`** | **Unlocked** (`8.4M` slot-ctx cap) |
| **64-slot `128K` (`p=16384`, shared prefix)** | *(OOM)* | **`632,558` pf (`1.66s`) / `858.8` dec** | **`53.60`** / **`80.62 GiB`** | **`1,048,576` active tokens** |

```bash
# 64 concurrent 128K-context slots with GPU-resident 20.5B PLE (auto UVA host KV: 53.60 GiB VRAM + 80.62 GiB pinned RAM)
./target/release/lunatic-local serve ./models/Qwen4-35B-A3B-NVFP4 \
  --draft ./models/Qwen4-35B-A3B-Dflash2 --slots 64 --ctx 131072 --port 8080
```
