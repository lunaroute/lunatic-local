# Running Inkling 2 Mini on 1× or 2× NVIDIA RTX 5060 Ti 16GB (`lunatic-local`)

Step-by-step recipe to run Thinking Machines' **Inkling 2 Mini** (`26.1B` total / `1.8B` active looped MoE — **both** native HuggingFace safetensors `+ mtp.safetensors` **and** `.gguf`/`.qsc` `+ dspark-Q8_0.gguf`) on **1× NVIDIA GeForce RTX 5060 Ti 16GB (`TP=1`)** or **2× NVIDIA GeForce RTX 5060 Ti 16GB PCIe (`TP=2`, zero NVLink, zero NCCL, zero cuBLAS)**:

- **1× RTX 5060 Ti 16GB (`--tp 1 --ctx 32768`, auto `FP8 E4M3` KV):**
  - **GGUF `UD-IQ3_XXS` + `dspark-Q8_0.gguf` (`14.05 GiB` VRAM):** **`123.03 tok/s`** `tg128` lossless DSpark (**`1.84×`** faster than `llama.cpp` `66.92 tok/s`), **`73.64 tok/s`** plain `m=1` (`+10.0%`, `13.13 GiB`), **`2,105.3 tok/s`** `pp512` (`+22.2%`), **`2,440.1 tok/s`** `pp2048` (**`+55.6%`** vs `1,568.6`).
- **2× RTX 5060 Ti 16GB PCIe (`--tp 2 --ctx 32768`, zero NVLink / zero NCCL):**
  - **Native HF `thinkingmachines/Inkling-2-Mini` + `mtp.safetensors` (`10.83 GiB / card`):** **`251.01 tok/s`** `tg128` lossless MTP (**`7.21×`** vs `llama.cpp` `2×` `-sm layer`), **`111.29 tok/s`** plain `m=1` (`9.92 GiB / card`), **`3,202.5 tok/s`** `pp512`, **`3,857–4,052 tok/s`** `pp2048`.
  - **128K Long-Context (`--ctx 135168`):** **PASS** exact `124,000`-token NIAH (`"739184<|end_message|>"`, **`3,456.3 tok/s`** avg prefill [`35.88s`], **`126.11 tok/s`** `121K`-depth DSpark `tg128`, **`12.00 GiB / card`**).
  - **GGUF `UD-IQ4_XS` + `dspark-Q8_0.gguf` (`10.09 GiB / card`):** **`217.42 tok/s`** `tg128` lossless DSpark (**`6.25×`** vs `llama.cpp` `34.79 tok/s`, where `-sm layer` OOMs CUDA0 compute buffer on 16 GB), **`111.03 tok/s`** plain `m=1` (`9.17 GiB / card`), **`2,770.4 tok/s`** `pp512` (**`3.31×`**), **`3,657.5 tok/s`** `pp2048` (**`4.65×`**).

---

## Hardware & Build

- **Verified Host:** 2× NVIDIA GeForce RTX 5060 Ti 16GB (`16,311 MiB` each, `sm_120a`, 36 SMs, 32 MiB L2, 448 GB/s GDDR7), cross-socket `SYS` PCIe x8 (`HostMappedPush`), driver `580.126.09`, CUDA `13.0.48`, `glibc <= 2.34`.
- **Build:**
  ```bash
  cargo build --release --no-default-features --features cuda --bin lunatic-local --bin perf_inkling
  ```

---

## 1. Download Models

```bash
# Option A: Native HF checkpoint (best for 2× RTX 5060 Ti 16GB — 10.83 GiB/card @ 32K, 12.00 GiB/card @ 128K)
hf download thinkingmachines/Inkling-2-Mini --local-dir ./models/Inkling-2-Mini

# Option B: GGUF + DSpark (UD-IQ3_XXS fits 1× 16 GB; UD-IQ4_XS shines on 2× 16 GB)
hf download unsloth/Inkling-2-Mini-GGUF \
  --include "Inkling-2-Mini-UD-IQ3_XXS.gguf" "Inkling-2-Mini-UD-IQ4_XS.gguf" "dspark-Inkling-2-Mini-Q8_0.gguf" \
  --local-dir ./models/Inkling-2-Mini-GGUF
```

---

## 2. Serving Commands

```bash
# 1× RTX 5060 Ti 16GB: GGUF UD-IQ3_XXS + DSpark (123.0 tok/s lossless, 14.05 GiB @ 32K, auto FP8 KV)
./target/release/lunatic-local serve ./models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ3_XXS.gguf \
  --draft ./models/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --tp 1 --devices 0 --ctx 32768 --port 8080

# 2× RTX 5060 Ti 16GB: Native HF + mtp.safetensors (251.0 tok/s lossless, 10.83 GiB/card @ 32K, 12.00 GiB/card @ 128K!)
./target/release/lunatic-local serve ./models/Inkling-2-Mini \
  --tp 2 --devices 0,1 --ctx 135168 --port 8080

# 2× RTX 5060 Ti 16GB: GGUF UD-IQ4_XS + DSpark (217.4 tok/s lossless, 10.09 GiB/card @ 32K)
./target/release/lunatic-local serve ./models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --draft ./models/Inkling-2-Mini-GGUF/dspark-Inkling-2-Mini-Q8_0.gguf \
  --tp 2 --devices 0,1 --ctx 32768 --port 8080
```

---

## 3. Verified Benchmarks (`1×` & `2×` RTX 5060 Ti 16GB vs `llama.cpp` `5e2a182` CUDA `sm_120`)

| GPUs | Format / Quant | Engine / Mode | `pp512` (t/s) | `pp2048` (t/s) | `tg128` Plain | `tg128` Spec (DSpark / MTP) | `124K` NIAH | VRAM / Card |
|---:|---|---|---:|---:|---:|---:|---|---:|
| **1× 5060 Ti** | GGUF `UD-IQ3_XXS` + `dspark` | **`lunatic-local` CUDA (`kv_fp8`, IQ `dp4a` MoE)** | **2,105.3** *(**+22.2%**)* | **2,440.1** *(**+55.6%**)* | **73.64 t/s** *(**+10.0%**)* | **123.03 t/s** *(**1.84×**, `75.2%` acc)* | — | **14.05 GiB** *(13.13 plain)* |
| **1× 5060 Ti** | GGUF `UD-IQ3_XXS` | `llama.cpp` `5e2a182` CUDA | 1,723.5 | 1,568.6 | 66.92 t/s | — | — | ~13.0 GiB |
| **2× 5060 Ti** | **Native HF + `mtp.safetensors`** | **`lunatic-local` CUDA `TP=2` (`kv_fp8`, L2 prefetch)** | **3,202.5** | **3,857–4,052** | **111.29 t/s** | **251.01 t/s** *(**7.21×**, `65.0%` acc)* | **124K PASS** (`3,456 t/s` pf, **`126.1 t/s`** @ 121K) | **10.83 GiB** *(12.00 @ 128K)* |
| **2× 5060 Ti** | GGUF `UD-IQ4_XS` + `dspark` | **`lunatic-local` CUDA `TP=2` (`kv_fp8`)** | **2,770.4** *(**3.31×**)* | **3,657.5** *(**4.65×**)* | **111.03 t/s** *(**3.19×**)* | **217.42 t/s** *(**6.25×**, `62.9%` acc)* | — | **10.09 GiB** *(9.17 plain)* |
| **2× 5060 Ti** | GGUF `UD-IQ4_XS` | `llama.cpp` `5e2a182` CUDA (`-sm layer`) | 836.2 *(CUDA0 OOM spill)* | 785.8 *(CUDA0 OOM spill)* | 34.79 t/s | — | — | OOM compute buf |

## Key RTX 5060 Ti `sm_120a` Tuning Notes

- **Automatic `FP8 E4M3` KV on `< 20 GiB` GPUs:** Cuts per-token KV cache footprint in half by default on 16 GB cards so `UD-IQ3_XXS + DSpark` fits `32K` on `1× 5060 Ti` (`14.05 GiB`) and native HF fits `128K` on `2× 5060 Ti` (`12.00 GiB/card`).
- **Specialized Non-O1 IQ1/IQ2/IQ3 `dp4a` MoE Fallbacks:** Added specialized `qsc_moe_{w13,w2}_{iq3s,iq3xxs,iq2xxs,iq2s,iq2xs,iq1s,iq1m}_dp4a` kernels for `M = 2..8` DSpark verification, boosting `1× UD-IQ3_XXS + DSpark` by **`+38.4%`** (`88.90 -> 123.03 tok/s`).
- **32 MiB L2 Prefetch Kept Active on Blackwell:** Live RTX 5060 Ti A/B showed `INK_L2_PREFETCH=1` improves `2×` HF speculative decode by **`+4.3%`** (`240.75 -> 251.01 tok/s`) and plain decode by **`+2.4%`** (`108.72 -> 111.29 tok/s`).
- **PCIe Gen5 x8 `PHB` + 16 GB Default Chunk Update:** On a single-socket Ryzen 9600X Gen5 x8 `PHB` host (`perf_inkling` now auto-defaults `--chunk 512` at `TP=1` / `1024` at `TP=2` on `<= 18 GiB` cards), `1× UD-IQ3_XXS + DSpark` reached **`128.9 tok/s`** (`12.64 GiB`, `2,210.9 tok/s` `pp512`), `2× HF + MTP` reached **`317.4 tok/s`** (`4,006.2` `pp512`, **`4,501.5`** `pp2048`, `9.85 GiB/card`), and `2× UD-IQ4_XS + DSpark` reached **`306.1 tok/s`** (`4,473.0` `pp2048`, `9.10 GiB/card`).
