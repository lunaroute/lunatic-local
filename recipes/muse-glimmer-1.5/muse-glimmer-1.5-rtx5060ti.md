# Muse Glimmer 1.5 30B on 1× / 2× NVIDIA RTX 5060 Ti 16GB (`lunatic-local`)

Run Meta Muse Glimmer 1.5 30B (`muse-glimmer`, 30B dense, SWA-2048 + Global NoPE + DFlash-2) on:

- **1× RTX 5060 Ti 16GB (`TP=1`)**: low-bit GGUF (`IQ2_XS` / `Q3_K_XL`) via `GlimmerCuda`, accelerated by 4-CTA/SM `BM=8/16, BN=64` `IMMA32` verify tiles (`_m8_tc`/`_m16_tc`) and `64×128` short-prefill tiles (`71.2–71.5 tok/s` DFlash-2 on `UD-IQ2_XS`).
- **2× RTX 5060 Ti 16GB (`TP=2`, PCIe, zero NVLink / NCCL / cuBLAS)**:
  - **Official Meta `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`** via `TpNGlimmer` (`64×128` compact Q4_K prefill + 102,400-row DFlash-2 best-first tree verify: **`1,707.3 tok/s` `pp512`, `55.1 ms` 40-tok TTFT, `302.5–303.5 tok/s` decode**).
  - **Official QAT `Muse-Glimmer-1.5-30B-NVFP4.gguf` + `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`** via native Blackwell `GlimmerCuda` `TP=2` (`W4A4` `OMMA.SF.16864` FFN + `W4A16` Attention + FP16 KV + 16-node DFlash-2 tree verify: **`2,504.6 tok/s` `pp512` (`2,037 tok/s @ 32K`), `204.3 tok/s` prose/code decode, `760.0 tok/s` Burst/code continuation**, `10.72 / 7.71 GiB` VRAM, `16/16` exact `--gpu-parity`).
  - Mixed K-quant **`UD-Q5_K_M`** also runs at `TP=2` (`12.15 / 9.10 GiB/card`).
- NVFP4 does **not** fit 1× 16 GiB (`15.24 GiB` weights + `1.75 GiB` DFlash-2 > 16 GiB), so use `TP=2` for `NVFP4` / `Q4_K` and `TP=1` `UD-IQ2_XS` for single-card 16 GiB.

Verified on `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`16,311 MiB` each, `sm_120a`, 36 SMs, 32 MiB L2, 448 GB/s GDDR7/card, driver `615.71.09`, CUDA `13.2`), cross-socket PCIe x8 (`HostMappedPush`).

## 1. Build

```bash
CUDA_ARCHS=sm_120a,sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_glimmer
```

## 2. Download Models

```bash
# 2× 16 GiB TP=2 (official Meta Q4_K + DFlash-2: fastest prose/code decode)
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --local-dir models/glimmer-q4k

# 2× 16 GiB TP=2 (QAT Blackwell NVFP4 + NVFP4 DFlash-2: fastest prefill & BurstEdit)
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-NVFP4.gguf dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --local-dir models/glimmer-nvfp4

# 1× 16 GiB TP=1 (unsloth low-bit + compatible Q4_K_M DFlash-2)
hf download unsloth/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf Muse-Glimmer-1.5-30B-UD-Q3_K_XL.gguf \
  dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --local-dir models/glimmer-iq
```

The first load builds a sibling `.qsc` sidecar (`~1–3 min` for these sizes); keep it between runs.

## 3. Serve

```bash
# 1× RTX 5060 Ti 16GB: IQ2_XS + DFlash-2 (13.7 GiB VRAM @ ctx 8192)
./target/release/lunatic-local serve models/glimmer-iq/Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf \
  --draft models/glimmer-iq/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --tp 1 --devices 0

# 2× RTX 5060 Ti 16GB PCIe: Q4_K + DFlash-2 TP=2 (11.7 / 7.4 GiB VRAM @ ctx 8192)
./target/release/lunatic-local serve models/glimmer-q4k/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft models/glimmer-q4k/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --tp 2 --devices 0,1

# 2× RTX 5060 Ti 16GB PCIe: NVFP4 + NVFP4 DFlash-2 TP=2 (10.7 / 7.7 GiB VRAM @ ctx 8192)
./target/release/lunatic-local serve models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --draft models/glimmer-nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --tp 2 --devices 0,1
```

## 4. Benchmarks (`1×` and `2×` RTX 5060 Ti 16GB)

| Config | Checkpoint | `pp512` (t/s) | Plain `M=1` (t/s) | DFlash-2 (t/s) | VRAM (GiB) |
|---|---|---:|---:|---:|---|
| **1× RTX 5060 Ti** | `UD-IQ2_XS` | 1,068.3 (`640.4` @ 93t) | 33.2 | **71.2–71.5** (`6.31 tok/rnd`) | 11.51 (plain) / 13.75 (draft) |
| **1× RTX 5060 Ti** | `UD-Q3_K_XL` | 1,156.4 | 28.0* | — | 13.82 (plain) |
| **2× RTX 5060 Ti TP=2** | `INT4-Q4_K` | **1,818.9** (`1,707` Gen4) | 50.1–52.6 | **244.4–303.5** (`7.11–9.29 tok/rnd`) | 7.37 / 7.37 (plain) · 11.77 / 7.38 (draft) |
| **2× RTX 5060 Ti TP=2** | **`NVFP4`** *(W4A4 + MXFP8 FA3)* | **4,627.2** (`4,674` `pp2048`, **`4,707.5`** `pp4096`, **`4,421.8`** @ 32K) | **48.0** | **242.1** LRU-512 (`7.20 tok/rnd`, `39.9 ms` TTFT) · **760.0** burst | 9.60 / 9.39 (plain) · 13.56 / 9.39 (draft; `13.83/9.66` @ 36K NIAH PASS) |
| **2× RTX 5060 Ti TP=2** | `UD-Q5_K_M` (mixed K-quant) | — | — | 134.4 (`7.88 tok/rnd`) | 12.15 / 9.10 (draft) |

\* 7-token generation sample on the default prompt; use IQ2_XS + DFlash-2 for interactive 1×16 GiB decode.

Direct benchmark commands:

```bash
# 1×16 GiB
./target/release/perf_glimmer --model models/glimmer-iq/Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf \
  --tp 1 --devices 0 --ctx 8192 --chunk 512 --no-draft --pp 512 --iters 3 --n-gen 0
./target/release/perf_glimmer --model models/glimmer-iq/Muse-Glimmer-1.5-30B-UD-IQ2_XS.gguf \
  --dflash models/glimmer-iq/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --tp 1 --devices 0 --ctx 8192 --chunk 512 --n-gen 512

# 2×16 GiB TP=2
./target/release/perf_glimmer --model models/glimmer-q4k/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --tp 2 --devices 0,1 --ctx 8192 --chunk 512 --no-draft \
  --bench-verify --pp 512 --iters 3 --n-gen 0
./target/release/perf_glimmer --model models/glimmer-q4k/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --dflash models/glimmer-q4k/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --tp 2 --devices 0,1 --ctx 8192 --chunk 512 --n-gen 512
# 2×16 GiB TP=2 (NVFP4 + NVFP4 DFlash-2)
./target/release/perf_glimmer --model models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --tp 2 --devices 0,1 --ctx 8192 --chunk 512 --no-draft --gpu-parity
./target/release/perf_glimmer --model models/glimmer-nvfp4/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --dflash models/glimmer-nvfp4/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --tp 2 --devices 0,1 --ctx 36864 --chunk 512 --n-gen 128 --context-sweep 128,512,2048,8192,32768
```

Notes:
- **2× TP=2 (`Q4_K` vs `NVFP4`):** `NVFP4` now enables compact-Blackwell (`sm_120a`, `<= 64` SMs) `W4A4` `OMMA.SF.16864` all-prefill + `BF16` intra-prefill `d_h` + `QMMA.MXFP8` FA3 + slim `Q8_0` DFlash-2 conv & `W4A4` shortlist head, lifting `pp512` to **`4,627.2 tok/s`** (`+84.7%` vs `2,504.6`), `pp4096` to **`4,707.5 tok/s`**, `32K` NIAH prefill to **`4,421.8 tok/s`** (`2.17×` faster, `PASS`), `68`-tok TTFT `51.7 -> 39.9 ms`, and LRU-512 decode to **`242.1 tok/s`** (matching `Q4_K`'s `244.4 tok/s` on the same prompt with **`16/16`, `32/32`, `64/64` exact `--gpu-parity`**).
- **1× TP=1 (`UD-IQ2_XS` + W8A8 CUDA Vision):** 4-CTA/SM `BM=8/16, BN=64` `IMMA32` verify tiles (`_m8_tc`/`_m16_tc`) deliver `71.5 tok/s` DFlash-2, and a sibling `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` materializes lazily in **`1,966 MiB`** (W8A8 int8 ViT, `521 ms` warm `448×448` image E2E on a single 16 GB card).
- Low-bit checkpoints can store `token_embd.weight` with trailing singleton GGUF dims (`[H, V, 1, 1]`); `GlimmerCuda` and `GlimmerDFlash2Cuda` accept these.
