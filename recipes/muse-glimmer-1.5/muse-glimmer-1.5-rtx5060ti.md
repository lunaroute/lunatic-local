# Muse Glimmer 1.5 30B on 1× / 2× NVIDIA RTX 5060 Ti 16GB (`lunatic-local`)

Run Meta Muse Glimmer 1.5 30B (`muse-glimmer`, 30B dense, SWA-2048 + Global NoPE + DFlash-2) on:

- **1× RTX 5060 Ti 16GB (`TP=1`)**: low-bit GGUF (`IQ2_XS` / `Q3_K_XL`) via the generic `GlimmerCuda` `.qsc` engine, optionally with the Q4_K_M DFlash-2 drafter.
- **2× RTX 5060 Ti 16GB (`TP=2`, PCIe, zero NVLink / NCCL / cuBLAS)**: official Meta **`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`** via `TpNGlimmer` (FP16 KV). Mixed K-quant **`UD-Q5_K_M`** also works at TP=2 (12.15 / 9.10 GiB/card) via the generic `.qsc` fallback, but is slower than tiled Q4_K.
- NVFP4 does **not** fit 1× 16 GiB (15.24 GiB weights + 1.75 GiB DFlash-2 + scratch/KV > usable VRAM). NVFP4 `TP=2` is single-GPU only (the generic `TpNGlimmer` path rejects NVFP4); Q4_K + DFlash-2 is the recommended 2×16 GiB path.

Verified on `2× NVIDIA GeForce RTX 5060 Ti 16GB` (`16,311 MiB` each, `sm_120a`, 36 SMs, 32 MiB L2, 448 GB/s GDDR7/card, driver `615.71.09`, CUDA `13.2`), cross-socket PCIe x8 (`HostMappedPush`).

## 1. Build

```bash
CUDA_ARCHS=sm_120a,sm_86 cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_glimmer
```

## 2. Download Models

```bash
# 2× 16 GiB TP=2 (official Meta Q4_K + DFlash-2)
hf download meta-models/Muse-Glimmer-1.5-30B-GGUF \
  Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --local-dir models/glimmer-q4k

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

# 2× RTX 5060 Ti 16GB PCIe: Q4_K + DFlash-2 TP=2 (11.5 / 7.4 GiB VRAM @ ctx 8192)
./target/release/lunatic-local serve models/glimmer-q4k/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --draft models/glimmer-q4k/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --tp 2 --devices 0,1
```

## 4. Benchmarks (`1×` and `2×` RTX 5060 Ti 16GB)

| Config | Checkpoint | `pp512` (t/s) | Plain `M=1` (t/s) | DFlash-2 (t/s) | VRAM (GiB) |
|---|---|---:|---:|---:|---|
| **1× RTX 5060 Ti** | `UD-IQ2_XS` | 1,068.3 | 33.2 | **51.3** (`7.10 tok/rnd`) | 11.51 (plain) / 13.74 (draft) |
| **1× RTX 5060 Ti** | `UD-Q3_K_XL` | 1,156.4 | 28.0* | — | 13.82 (plain) |
| **2× RTX 5060 Ti TP=2** | `INT4-Q4_K` | **1,349.3** | 52.6 | **256.6** (`8.68 tok/rnd`) | 7.37 / 7.37 (plain) · 11.48 / 7.37 (draft) |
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
```

Notes:
- **2× TP=2:** `--bench-verify` measured verify block-16 at `24.70 ms/step` and `M=1` at `19.0 ms/tok` (`52.6 tok/s`); `--gpu-parity` reported `15/16` exact argmax matches for TP=2 (multi-GPU floating-point reduction differences), while `--no-draft` and DFlash greedy runs are repeatable. On `1×`, `UD-IQ2_XS` plain decode reaches ~85% of the 448 GB/s GDDR7 ceiling.
- Low-bit checkpoints can store `token_embd.weight` with trailing singleton GGUF dims (`[H, V, 1, 1]`); `GlimmerCuda` and `GlimmerDFlash2Cuda` accept these.
- `--kv-q8` forces Q8_0 global KV on 2× TP=2 only if you also drop `--draft`/use Q4_K? TP=2 requires FP16 KV (`LUNATIC_GLIMMER_KV_Q8` is not supported with the Q4_K TP engine).
