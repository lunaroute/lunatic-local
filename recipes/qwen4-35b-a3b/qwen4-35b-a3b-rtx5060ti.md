# Running Qwen4-35B-A3B on 1× or 2× NVIDIA RTX 5060 Ti 16GB (`lunatic-local`)

Step-by-step recipe to run **Qwen4-35B-A3B** (`56.4B` total parameters: `35B` MoE + `20.5B` Engram PLE n-gram table + `2B` native MTP / `DFlash 2` drafter) on **1× NVIDIA GeForce RTX 5060 Ti 16GB (`TP=1`, 16 GB GDDR7 @ 448 GB/s, `sm_120a`, 36 SMs)** or **2× NVIDIA GeForce RTX 5060 Ti 16GB over standard PCIe (`TP=2`, 32 GB @ 896 GB/s, zero NVLink, zero NCCL, zero cuBLAS)** — supporting **both** GGUF (`UD-IQ2_M`, `UD-IQ3_XXS`, `UD-IQ4_XS`) **and** native HuggingFace **`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`** with PCIe `TP=2`!

- **1× RTX 5060 Ti 16GB (`--tp 1`, `HostPread` 20.5B PLE — `0 GiB` extra VRAM):**
  - **GGUF `UD-IQ2_M` (`14.26–15.12 GiB` @ `32K`):** **`201.68 tok/s`** `tg128` MTP `n_draft=2` (**`2.52×`** faster than `llama.cpp` `79.98 tok/s`, `24/24` exact vs plain), **`123.62 tok/s`** plain `m=1` (`+54.6%`), **`2,979.8 tok/s`** `pp512` (**`2.06×`** vs `1,443.9`), **`2,893.3 tok/s`** `pp2048` (`+19.0%`). **60K NIAH PASS** (`"582139"`, `14.64 GiB`, **`2,584.5 tok/s`** cold prefill, **`71.5 ms`** Turn-2 `99.9%` prefix-cache TTFT = **`325×`** faster).
- **2× RTX 5060 Ti 16GB PCIe (`--tp 2`, zero NVLink / zero NCCL):**
  - **Native HF `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2` (`11.32 GiB / card` @ `32K`, `11.85 GiB / card` @ `128K`):** **`339.4 tok/s`** structured JSON (`6.38 tok/rnd`, `30.4 ms` TTFT), **`220.0 tok/s`** Python code (`2.93 tok/rnd`, `30.8 ms` TTFT), **`138.5–140.1 tok/s`** plain `m=1` (`10.73 GiB / card`), **`4,012.9 tok/s`** `pp512`, **`4,777.8 tok/s`** `pp2048`; **124K NIAH PASS** (`"739184"`, **`2,579.9 tok/s`** prefill, **`11.85 GiB / card`**).
  - **GGUF `UD-IQ3_XXS` (`9.27 GiB / card` @ `32K`):** **`234.26 tok/s`** `tg128` MTP `n_draft=2` (**`2.84×`** vs `llama.cpp` `82.35 tok/s`), **`166.24 tok/s`** plain (`2.02×`), **`3,460.6 tok/s`** `pp512` (`+83.5%`), **`4,061.6 tok/s`** `pp2048` (`+53.2%`).
  - **GGUF `UD-IQ4_XS` (`10.74 GiB / card` @ `32K`, `24/24` bit-exact vs `llama.cpp`, auto `HostPread` OOM-protected):** **`219.01 tok/s`** `tg128` MTP `n_draft=2` (**`2.52×`** vs `llama.cpp` `86.90 tok/s`), **`142.23 tok/s`** plain (`+63.7%`), **`3,073.4 tok/s`** `pp512` (`+43.1%`), **`3,793.1 tok/s`** `pp2048` (`+81.9%`); **125K NIAH PASS** (`"582139"`, **`3,100.9 tok/s`** cold prefill, **`186.61 tok/s`** depth MTP decode, **`58.1 ms`** Turn-2 `100.0%` prefix-cache TTFT = **`694×`** faster, **`11.44 GiB / card`**).

---

## Hardware & Build

- **Verified Host:** 2× NVIDIA GeForce RTX 5060 Ti 16GB (`16,311 MiB` VRAM each, `sm_120a`, 36 SMs, 32 MiB L2, 448 GB/s GDDR7/card), cross-socket `SYS` PCIe x8 (automatic `HostMappedPush` zero-NCCL transport), driver `580.126.09`, CUDA `13.0.48`, `glibc <= 2.34`.
- **Build (dual-arch `sm_120a + sm_86`, zero `libcublas.so` / `libnccl.so` / `libcudart.so`):**
  ```bash
  cargo build --release --no-default-features --features cuda --bins
  ```

---

## 1. Download Models

### Option A: Native HF `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2` (`2× RTX 5060 Ti 16GB` — Fastest!)

```bash
pip install -U "huggingface_hub[cli]"
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ./models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ./models/Qwen4-35B-A3B-Dflash2
```
*(Tip: keep the 41 GB `per_layer_token_embd` safetensors warm in host RAM page cache when host RAM >= 64 GB so diverse prose avoids cold NVMe page faults: `cat ./models/Qwen4-35B-A3B-NVFP4/*.safetensors > /dev/null`.)*

### Option B: Unsloth GGUF 2-Shard Checkpoints (`1×` or `2× RTX 5060 Ti 16GB`)

```bash
# Single 16 GB card (14.26-15.12 GiB @ 32K, 14.64 GiB @ 64K)
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ2_M/*" --local-dir ./models/Qwen4-35B-A3B-GGUF

# Dual 16 GB cards (9.27 GiB/card UD-IQ3_XXS or 10.74 GiB/card UD-IQ4_XS @ 32K)
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-IQ3_XXS/*" "UD-IQ4_XS/*" --local-dir ./models/Qwen4-35B-A3B-GGUF
```

---

## 2. Start the Local HTTP Server (`TP=1` or `TP=2` PCIe)

```bash
# 1× RTX 5060 Ti 16GB: GGUF UD-IQ2_M (201.7 tok/s MTP, 15.12 GiB @ 32K; use --n-draft 0 --ctx 65536 for 64K in 14.64 GiB)
./target/release/lunatic-local serve \
  ./models/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf \
  --tp 1 --devices 0 --ctx 32768 --n-draft 2 --port 8080

# 2× RTX 5060 Ti 16GB: Native HF Qwen4-35B-A3B-NVFP4 + DFlash2 (up to 339.4 tok/s, 11.32 GiB/card @ 32K, 11.85 GiB/card @ 128K!)
./target/release/lunatic-local serve ./models/Qwen4-35B-A3B-NVFP4 \
  --draft ./models/Qwen4-35B-A3B-Dflash2 \
  --tp 2 --devices 0,1 --ctx 131072 --port 8080

# 2× RTX 5060 Ti 16GB: GGUF UD-IQ4_XS (219.0 tok/s MTP, 24/24 bit-exact, 10.74 GiB/card @ 32K, 11.44 GiB/card @ 128K!)
./target/release/lunatic-local serve \
  ./models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --devices 0,1 --ctx 131072 --n-draft 2 --port 8080
```

---

## 3. Verified Benchmarks (`1×` & `2×` RTX 5060 Ti 16GB vs `llama.cpp` `5e2a182` CUDA `sm_120`)

| GPUs | Model / Quant | Engine / Mode | `pp512` (t/s) | `pp2048` (t/s) | `tg128` Plain | `tg128` Spec (MTP / DFlash2) | Long-Context NIAH & Prefix Cache | VRAM / Card |
|---:|---|---|---:|---:|---:|---:|---|---:|
| **1× 5060 Ti** | `UD-IQ2_M` (2-shard) | **`lunatic-local` CUDA (`HostPread` PLE, `q8_0` KV)** | **2,979.8** *(**2.06×**)* | **2,893.3** *(**+19.0%**)* | **123.62 t/s** *(**+54.6%**)* | **201.68 t/s** *(**2.52×**, `24/24`)* | **60K PASS** (`2,585 t/s` pf, `71.5 ms` T2 TTFT `325×`) | **14.27–15.12 GiB** *(14.64 @ 64K)* |
| **1× 5060 Ti** | `UD-IQ2_M` | `llama.cpp` `5e2a182` CUDA | 1,443.9 | 2,431.0 | 79.98 t/s | — | — | ~14.5 GiB |
| **2× 5060 Ti** | `UD-IQ3_XXS` (2-shard) | **`lunatic-local` CUDA `TP=2`** | **3,460.6** *(**+83.5%**)* | **4,061.6** *(**+53.2%**)* | **166.24 t/s** *(**2.02×**)* | **234.26 t/s** *(**2.84×**, `24/24`)* | — | **9.27–9.29 GiB** |
| **2× 5060 Ti** | `UD-IQ3_XXS` | `llama.cpp` `5e2a182` CUDA (`-sm layer`) | 1,885.7 | 2,650.5 | 82.35 t/s | — | — | ~9.5 GiB |
| **2× 5060 Ti** | `UD-IQ4_XS` (2-shard) | **`lunatic-local` CUDA `TP=2`** | **3,073.4** *(**+43.1%**)* | **3,793.1** *(**+81.9%**)* | **142.23 t/s** *(**+63.7%**)* | **219.01 t/s** *(**2.52×**, `24/24` exact)* | **125K PASS** (`3,101 t/s` pf, `186.6 t/s` dec, `58.1 ms` T2 `694×`) | **10.74 GiB** *(11.44 @ 128K)* |
| **2× 5060 Ti** | `UD-IQ4_XS` | `llama.cpp` `5e2a182` CUDA (`-sm layer`) | 2,147.8 | 2,085.1 | 86.90 t/s | — | — | ~11.0 GiB |
| **2× 5060 Ti** | **HF `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`** | **`lunatic-local` CUDA `TP=2` (`Tp2Qwen4Hf`, `kv_fp8`)** | **4,012.9** | **4,777.8** | **138.5–140.1 t/s** | **220.0 t/s** *(code)* / **339.4 t/s** *(JSON)* | **124K PASS** (`2,580 t/s` pf, `67.0 t/s` dec, `11.85 GiB/card`) | **10.73–11.32 GiB** *(11.85 @ 128K)* |

## 4. Live HTTP E2E Smoke Verification (`1×` & `2×` RTX 5060 Ti 16GB)

Verified all 5 surfaces live against `lunatic-local serve` on both `1×` (`UD-IQ2_M`) and `2×` (native HF `NVFP4 + DFlash2` `--tp 2`):
- `GET /v1/models` -> `surfaces: ["chat", "decisions", "systemone"]`
- `POST /v1/chat/completions` (`reasoning_effort: "none"`, `17 * 19`) -> `"323"`
- `POST /v1/messages` (`Capital of Japan?`) -> `"Tokyo"`, `stop_reason: "end_turn"`
- `POST /v1/decisions` -> `is_duplicate = 0.9999` (`1×`) / `0.9991` (`2×`), `team = "billing"`
- `POST /v1/systemone` -> `outage = 0.9194` (`1×`) / `0.8903` (`2×`), `owner = "engineering"`
