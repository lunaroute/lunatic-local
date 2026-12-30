# RecursiveSI Flint v1.1 (`flint`) on 1× or 2× NVIDIA RTX 5060 Ti 16GB (`lunatic-local`)

Native zero-`cuBLAS` / zero-`NCCL` CUDA inference for **RecursiveSI Flint v1.1** (`39.8B` total / `2.5B` active MoE, 49 layers: 2 dense lead + 47 MoE with 256 routed top-6 + always-active shared expert, 35 SWA-513 RoPE + 14 Global NoPE with learned `attn_sinks`, `Q8_0` KV cache) on **1× NVIDIA GeForce RTX 5060 Ti 16GB (`TP=1`)** and **2× NVIDIA GeForce RTX 5060 Ti 16GB PCIe (`TP=2`)**.

- **1× RTX 5060 Ti 16GB (`--tp 1`):**
  - **`UD-IQ2_XXS` (`11.77 GiB` @ `32K`):** **`179.09 tok/s`** `tg128` (**`+41.1%`** faster than `llama.cpp` `126.93 tok/s`), **`3,654.2 tok/s`** `pp512` (`+15.2%`), **`3,688.4 tok/s`** `pp2048` (`+17.7%`).
  - **`UD-Q2_K_XL` (`13.04 GiB` @ `16K`):** **`170.47 tok/s`** `tg128` (**`+42.5%`** faster than `llama.cpp` `119.60 tok/s`), **`3,598.9 tok/s`** `pp512` (`+14.9%`), **`3,666.4 tok/s`** `pp2048` (`+18.3%`).
- **2× RTX 5060 Ti 16GB PCIe (`--tp 2`, zero NVLink / zero NCCL):**
  - **Native `Flint-v1.1-NVFP4` (`10.96 GiB / card` @ `32K`, `11.63 GiB / card` @ `128K`):** **`221.74 tok/s`** `tg128` (**`+89.2%` / `1.89×`** faster than `llama.cpp` `117.20 tok/s`), **`4,057.5 tok/s`** `pp512` (**`+41.3%`** vs `2,871.4`), **`5,116.9 tok/s`** `pp2048` (**`+37.1%`** vs `3,731.3`).
  - **128K NIAH PASS** (`118,145` tok, `"AMBER-QUARTZ-94812"`, `1,541.3 tok/s` prefill, `53.73 tok/s` decode, **`11.63 GiB / card`**) and **Turn-2 Prefix Cache** (`99.2%` hit, **`43.5 ms`** vs `459.2 ms` = **`10.6×`** faster TTFT, `16/16` exact).

---

## Hardware & Build

- **Verified Host:** 2× NVIDIA GeForce RTX 5060 Ti 16GB (`16,311 MiB` each, `sm_120a`, 36 SMs, 32 MiB L2, 448 GB/s GDDR7), cross-socket `SYS` PCIe x8 (`HostMappedPush`), driver `580.126.09`, CUDA `13.0.48`, `glibc <= 2.34`.
- **Build (dual-arch `sm_120a + sm_86`, zero `libcublas.so` / `libnccl.so`):**
  ```bash
  cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_flint
  ```

---

## 1. Download Models

```bash
# Single 16 GB card (11.77 GiB UD-IQ2_XXS @ 32K or 13.04 GiB UD-Q2_K_XL @ 16K)
hf download unsloth/Flint-v1.1-GGUF \
  --include "flint-v1.1-UD-IQ2_XXS.gguf" "flint-v1.1-UD-Q2_K_XL.gguf" \
  --local-dir ./models/Flint-v1.1

# Dual 16 GB cards (native NVFP4 — 10.96 GiB/card @ 32K, 11.63 GiB/card @ 128K)
hf download ggml-org/Flint-v1.1-GGUF \
  --include "Flint-v1.1-NVFP4.gguf" \
  --local-dir ./models/Flint-v1.1
```

---

## 2. Serving Commands

```bash
# 1× RTX 5060 Ti 16GB (UD-IQ2_XXS, 179.1 tok/s tg128, 11.77 GiB @ 32K)
./target/release/lunatic-local serve ./models/Flint-v1.1/flint-v1.1-UD-IQ2_XXS.gguf \
  --tp 1 --devices 0 --ctx 32768 --port 8080

# 1× RTX 5060 Ti 16GB (UD-Q2_K_XL, 170.5 tok/s tg128, 13.04 GiB @ 16K)
./target/release/lunatic-local serve ./models/Flint-v1.1/flint-v1.1-UD-Q2_K_XL.gguf \
  --tp 1 --devices 0 --ctx 16384 --port 8080

# 2× RTX 5060 Ti 16GB PCIe (native NVFP4, 221.7 tok/s tg128, 5,117 tok/s pp2048, up to 128K in 11.63 GiB/card!)
./target/release/lunatic-local serve ./models/Flint-v1.1/Flint-v1.1-NVFP4.gguf \
  --tp 2 --devices 0,1 --ctx 131072 --port 8080
```

---

## 3. Verified Benchmarks (`1×` & `2×` RTX 5060 Ti 16GB vs `llama.cpp` `5e2a182` CUDA `sm_120`)

All `llama.cpp` baselines run with `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0` (`-sm layer` on `2×` because `-sm row` fails on split buffers):

| GPUs | Quant | Engine / Mode | `pp512` (t/s) | `pp2048` (t/s) | `tg128` (t/s) | NIAH & Prefix Cache | VRAM / Card |
|---:|---|---|---:|---:|---:|---|---:|
| **1× 5060 Ti** | `UD-IQ2_XXS` | **`lunatic-local` CUDA (`sm_120a` PDL + IQ2_XXS IMMA32/2-row)** | **3,654.2** *(**+15.2%**)* | **3,688.4** *(**+17.7%**)* | **179.09** *(**+41.1%**)* | — | **11.77 GiB** *(32K)* |
| **1× 5060 Ti** | `UD-IQ2_XXS` | `llama.cpp` `5e2a182` CUDA | 3,172.6 | 3,133.8 | 126.93 | — | ~11.8 GiB |
| **1× 5060 Ti** | `UD-Q2_K_XL` | **`lunatic-local` CUDA (`sm_120a` PDL + Q2_K MoE M=1/IMMA32)** | **3,598.9** *(**+14.9%**)* | **3,666.4** *(**+18.3%**)* | **170.47** *(**+42.5%**)* | — | **13.04 GiB** *(16K)* |
| **1× 5060 Ti** | `UD-Q2_K_XL` | `llama.cpp` `5e2a182` CUDA | 3,131.8 | 3,100.2 | 119.60 | — | ~13.1 GiB |
| **1× 5060 Ti** | `UD-IQ2_XXS` + **`Flint-DFlash2`** | **`lunatic-local` CUDA `TP=1` + `Flint-DFlash2-Q8_0`** | **3,613.2** | — | **198.5** plain · **256.6** *(code)* / **325.2** *(JSON)* | **`128/128 × 3` exact** (`--verify-dflash-parity`) | **12.10 GiB** *(16K)* |
| **2× 5060 Ti** | **`NVFP4` + `Flint-DFlash2`** | **`lunatic-local` CUDA `TP=2` (`W4A4` pf + fused `m<=8` AR + `DFlash-2`, Gen5 x8 PHB)** | **4,741.3** | **6,170.0** *(**5,985** `pp4096`)* | **235.5** plain · **306.6** *(tg128 JSON)* / **368.2** *(tg256 JSON)* | **`128/128 × 3` exact** · **32K NIAH PASS** (`3,838 t/s` pf, `12.32 GiB`) · **118K PASS** | **11.06 GiB** *(11.61 DFlash · 12.32 @ 128K)* |
| **2× 5060 Ti** | `NVFP4` | `llama.cpp` `5e2a182` CUDA (`-sm layer`) | 2,871.4 | 3,731.3 | 117.20 | — | ~11.1 GiB |

## Key RTX 5060 Ti `sm_120a` Highlights

- **Blackwell PDL Decode Chain:** All 8 `flint_ops.cu` decode kernels + fast `.qsc` MoE kernels issue `lf_pdl_wait()`/`lf_pdl_launch()` on `sm_120a`, hiding launch latency across 49 layers on 36 SMs (`0` hazards under `compute-sanitizer --tool racecheck`, `STACK:0, LOCAL:0`).
- **Live A/B-Tuned NVFP4 Prefill:** Dense `NVFP4` prefill uses full-rate lossless W4A8 `qsc_gemm_imma32_nvfp4_128x128`, while grouped 256-expert `NVFP4` MoE prefill gates native `m16n8k64` (`OMMA.SF.16864`) on compute-bound `M_e >= 64` (keeping bandwidth-bound `M_e = 24` on 2-CTA/SM `qsc_moe_w13/w2_nvfp4_hmma` for a live-measured **`+38%`** `pp2048` speedup -> **`5,116.9 tok/s`**).
- **Zero-Cost 2-Slot SWA Prefix Cache:** `FlintPrefixSlot` only copies the 513-token SWA window (`~10 MiB/slot`), preserving 2 prefix slots even on 16 GB cards (`99.2%` hit, `43.5 ms` vs `459.2 ms` TTFT).
