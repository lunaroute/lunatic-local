# Qwen3.5 (`9B` & `27B`, `qwen35`) on 1× or 2× NVIDIA RTX 5060 Ti 16GB (`lunatic-local`)

Native zero-`cuBLAS` / zero-`NCCL` CUDA inference for **`qwen35`** dense/GDN hybrid models across **1× NVIDIA GeForce RTX 5060 Ti 16GB (`TP=1`)** (`9B Q8_0`, `27B UD-IQ2_XXS`, `27B UD-IQ3_XXS`, `27B Q3_K_S`) and **2× NVIDIA GeForce RTX 5060 Ti 16GB PCIe (`TP=2`)** (`27B IQ4_XS`, `27B Q4_K_M`, `27B Q6_K`).

- **1× RTX 5060 Ti 16GB (`--tp 1`, auto `Q8_0` KV + specialized 1–3 bit `2-row M=1` & `BK=128 IMMA32` kernels):**
  - **`Qwen3.5-9B Q8_0` (`8.70 GiB` @ `16K`):** **`47.54 tok/s`** `tg64` (`94.2%` of 448 GB/s GDDR7, faster than `llama.cpp` `47.13 tok/s`), `3,478.3 tok/s` `pp512`.
  - **`Qwen3.5-27B UD-IQ2_XXS` (`9.31 GiB` @ `16K`):** **`40.99 tok/s`** `tg64` (**`+18.5%`** vs `llama.cpp` `34.58`), **`1,038.0 tok/s`** `pp512` (`+5.6%`), **`1,008.5 tok/s`** `pp2048` (`+2.7%`).
  - **`Qwen3.5-27B UD-IQ3_XXS` (`11.96 GiB` @ `16K`):** **`33.83 tok/s`** `tg64` (**`+11.4%`** vs `30.36`), `947.8 tok/s` `pp512`.
  - **`Qwen3.5-27B Q3_K_S` (`12.76 GiB` @ `16K`):** **`33.13 tok/s`** `tg64` (**`+8.2%`** vs `30.61`).
- **2× RTX 5060 Ti 16GB PCIe (`--tp 2`, zero NVLink / zero NCCL, `1.83×–1.86×` faster decode than `llama.cpp`!):**
  - **`Qwen3.5-27B IQ4_XS` (`8.31 GiB / card` @ `32K`, `9.91 GiB / card` @ `128K`):** **`49.01 tok/s`** `tg64` (**`1.83×`** vs `llama.cpp` `26.80`), **`1,438.6 tok/s`** `pp512` (**`+31.5%`** vs `1,094.2`); **114K NIAH PASS** (`"AMBER-QUARTZ-94812<|im_end|>"`, `9.91 GiB / card`).
  - **`Qwen3.5-27B Q4_K_M` (`9.14 GiB / card` @ `32K`):** **`44.34 tok/s`** `tg64` (**`1.83×`** vs `24.22`), **`1,300.6 tok/s`** `pp512` (**`+35.0%`** vs `963.5`).
  - **`Qwen3.5-27B Q6_K` (`11.55 GiB / card` @ `32K`):** **`34.56 tok/s`** `tg64` (**`1.86×`** vs `18.62`), **`1,057.4 tok/s`** `pp512` (**`+33.1%`** vs `794.4`).

---

## Hardware & Build

- **Verified Host:** 2× NVIDIA GeForce RTX 5060 Ti 16GB (`16,311 MiB` each, `sm_120a`, 36 SMs, 32 MiB L2, 448 GB/s GDDR7), cross-socket `SYS` PCIe x8 (`HostMappedPush`), driver `580.126.09`, CUDA `13.0.48`, `glibc <= 2.34`.
- **Build:**
  ```bash
  cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_qwen35
  ```

---

## 1. Download Models

```bash
# Single 16 GB card options
hf download unsloth/Qwen3.5-9B-GGUF --include "Qwen3.5-9B-Q8_0.gguf" --local-dir ./models/Qwen3.5
hf download unsloth/Qwen3.5-27B-GGUF \
  --include "Qwen3.5-27B-UD-IQ2_XXS.gguf" "Qwen3.5-27B-UD-IQ3_XXS.gguf" "Qwen3.5-27B-Q3_K_S.gguf" \
  --local-dir ./models/Qwen3.5

# Dual 16 GB card options (1.83x-1.86x faster decode over PCIe TP=2!)
hf download unsloth/Qwen3.5-27B-GGUF \
  --include "Qwen3.5-27B-IQ4_XS.gguf" "Qwen3.5-27B-Q4_K_M.gguf" "Qwen3.5-27B-Q6_K.gguf" \
  --local-dir ./models/Qwen3.5
```

---

## 2. Serving Commands

```bash
# 1× RTX 5060 Ti 16GB: Qwen3.5-9B Q8_0 (47.5 tok/s, 8.70 GiB @ 16K)
./target/release/lunatic-local serve ./models/Qwen3.5/Qwen3.5-9B-Q8_0.gguf \
  --tp 1 --devices 0 --ctx 32768 --port 8080

# 1× RTX 5060 Ti 16GB: Qwen3.5-27B UD-IQ3_XXS (33.8 tok/s, 11.96 GiB @ 16K)
./target/release/lunatic-local serve ./models/Qwen3.5/Qwen3.5-27B-UD-IQ3_XXS.gguf \
  --tp 1 --devices 0 --ctx 16384 --port 8080

# 2× RTX 5060 Ti 16GB PCIe: Qwen3.5-27B IQ4_XS (49.0 tok/s, 8.31 GiB/card @ 32K, 9.91 GiB/card @ 128K!)
./target/release/lunatic-local serve ./models/Qwen3.5/Qwen3.5-27B-IQ4_XS.gguf \
  --tp 2 --devices 0,1 --ctx 131072 --port 8080

# 2× RTX 5060 Ti 16GB PCIe: Qwen3.5-27B Q6_K (34.6 tok/s, 11.55 GiB/card @ 32K)
./target/release/lunatic-local serve ./models/Qwen3.5/Qwen3.5-27B-Q6_K.gguf \
  --tp 2 --devices 0,1 --ctx 32768 --port 8080
```

---

## 3. Verified Benchmarks (`1×` & `2×` RTX 5060 Ti 16GB vs `llama.cpp` `5e2a182` CUDA `sm_120`)

All `llama.cpp` baselines run with `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0` (`-sm layer` on `2×`):

| GPUs | Model / Quant | Engine | `pp512` (t/s) | `pp2048` (t/s) | `tg64` (t/s) | Speedup (`tg64`) | VRAM / Card |
|---:|---|---|---:|---:|---:|---:|---:|
| **1× 5060 Ti** | `9B Q8_0` | **`lunatic-local`** / `llama.cpp` | **3,478.3** / 3,523.4 | 3,381.1 / 3,592.1 | **47.54** / 47.13 | **+0.9%** (`94.2%` BW) | **8.70 GiB** *(16K)* |
| **1× 5060 Ti** | `27B UD-IQ2_XXS` | **`lunatic-local`** / `llama.cpp` | **1,038.0** / 982.6 | **1,008.5** / 981.7 | **40.99** / 34.58 | **+18.5%** | **9.31 GiB** *(16K)* |
| **1× 5060 Ti** | `27B UD-IQ3_XXS` | **`lunatic-local`** / `llama.cpp` | 947.8 / 949.9 | 924.9 / 951.7 | **33.83** / 30.36 | **+11.4%** | **11.96 GiB** *(16K)* |
| **1× 5060 Ti** | `27B Q3_K_S` | **`lunatic-local`** / `llama.cpp` | 771.9 / 791.2 | 756.0 / 793.0 | **33.13** / 30.61 | **+8.2%** | **12.76 GiB** *(16K)* |
| **2× 5060 Ti** | `27B IQ4_XS` | **`lunatic-local` `TP=2`** / `llama.cpp` `-sm layer` | **1,438.6** / 1,094.2 | 1,533.6 / 1,608.1 | **49.01** / 26.80 | **+82.9% (`1.83×`)** | **8.31 GiB** *(9.91 @ 128K, **114K NIAH PASS**)* |
| **2× 5060 Ti** | `27B Q4_K_M` | **`lunatic-local` `TP=2`** / `llama.cpp` `-sm layer` | **1,300.6** / 963.5 | 1,382.2 / 1,404.1 | **44.34** / 24.22 | **+83.1% (`1.83×`)** | **9.14 GiB** *(32K)* |
| **2× 5060 Ti** | `27B Q6_K` | **`lunatic-local` `TP=2`** / `llama.cpp` `-sm layer` | **1,057.4** / 794.4 | 1,122.3 / 1,174.3 | **34.56** / 18.62 | **+85.6% (`1.86×`)** | **11.55 GiB** *(32K)* |

### 3b. Qwen3.5 / 3.6 / 3.8 `NVFP4`, `MTP`, `DFlash-2` & Multi-Slot (`1×` & `2×` RTX 5060 Ti 16GB, PCIe Gen5 x8 `PHB`)

With Blackwell `W4A4` (`OMMA.SF.16864`) FFN prefill + `MXFP8` (`QMMA.SF.16832`) attention prefill + `W4A16` Split-K decode + fixed repacked-`NVFP4` `DFlash-2` verification (`launch_verify_splitk` guard) + fused `m <= 2` `TP=2` AllReduce:

| GPUs | Model / Quant | `pp4096` (t/s) | Plain `M=1` | `MTP-2` (`64/64×3` exact) | `DFlash-2` (Math / Code / JSON) | NIAH / Multi-Slot | VRAM / Card |
|---:|---|---:|---:|---:|---|---|---:|
| **1× 5060 Ti** | **`Qwen3.5-4B Q8_0`** + `mtp-Q8_0` | **5,203.9** | **88.7–110.8** | **151.0–155.5** (`1.64×`) | — | — | **5.76 GiB** *(16K)* |
| **1× 5060 Ti** | **`Qwen3.5-9B-MTP-NVFP4`** *(inline MTP)* | **5,397.6** *(**2.48×** vs W4A8)* | **73.5–90.9** | **115.1–122.4** (`1.53×`) | — | **32K NIAH PASS** (`89.6 t/s` @ 31K) · **`--slots 16`: `628.7 tok/s` agg** (`C=16`) | **5.64 GiB** *(6.01 @ 36K)* |
| **1× 5060 Ti** | **`Qwen3.6-35B-A3B UD-IQ2_M`** *(inline MTP)* | **3,188.0** | **152.7–180.8** | **215.1–228.5** (`1.43×`) | — | — | **11.67 GiB** *(16K)* |
| **2× 5060 Ti** | **`Qwen3.6-35B-A3B UD-IQ4_XS`** + `DFlash-2` | **5,788.9** | **189.4–197.3** | **253.8–271.2** (`1.37×`) | **270.2 / 362.9 / 438.2** *(`128/128` code & JSON)* | **32K NIAH PASS** (`201.0 t/s` @ 31K) | **9.00 GiB** *(10.15 DFlash)* |
| **2× 5060 Ti** | **`Qwen3.8-27B-NVFP4`** + `mtp` / `DFlash-2` | **2,288.9** *(**1.82×** vs W4A8)* | **38.2–38.8** | **63.8–64.6** (`1.65×`) | **180.9 / 112.8 / 193.5** *(`128/128` math & JSON, `5.0×` vs plain!)* | **32K NIAH PASS** (`53.4 t/s` @ 31K) | **10.80 GiB** *(13.62 DFlash)* |
