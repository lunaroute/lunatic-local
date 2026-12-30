# Running Qwen4-35B-A3B on 1× or 2× NVIDIA RTX 5060 Ti 16GB (`lunatic-local`)

Step-by-step recipe to run **Qwen4-35B-A3B** (`56.4B` total parameters: `35B` MoE + `20.5B` Engram PLE n-gram table + `2B` native MTP / `DFlash 2` drafter) on **1× NVIDIA GeForce RTX 5060 Ti 16GB (`TP=1`, 16 GB GDDR7 @ 448 GB/s, `sm_120a`, 36 SMs)** or **2× NVIDIA GeForce RTX 5060 Ti 16GB over standard PCIe (`TP=2`, 32 GB @ 896 GB/s, zero NVLink, zero NCCL, zero cuBLAS)** — supporting **both** GGUF (`UD-IQ2_M`, `UD-IQ3_XXS`, `UD-IQ4_XS`) **and** native HuggingFace **`RadixArk/Qwen4-35B-A3B-NVFP4` + `RadixArk/Qwen4-35B-A3B-Dflash2`** with PCIe `TP=2`!

- **1× RTX 5060 Ti 16GB (`--tp 1`, `HostPread` 20.5B PLE — `0 GiB` extra VRAM):**
  - **GGUF `UD-IQ2_M` (`14.26–15.12 GiB` @ `32K`):** **`201.68 tok/s`** `tg128` MTP `n_draft=2` (**`2.52×`** faster than `llama.cpp` `79.98 tok/s`, `24/24` exact vs plain), **`123.62 tok/s`** plain `m=1` (`+54.6%`), **`2,979.8 tok/s`** `pp512` (**`2.06×`** vs `1,443.9`), **`2,893.3 tok/s`** `pp2048` (`+19.0%`). **60K NIAH PASS** (`"582139"`, `14.64 GiB`, **`2,584.5 tok/s`** cold prefill, **`71.5 ms`** Turn-2 `99.9%` prefix-cache TTFT = **`325×`** faster).
- **2× RTX 5060 Ti 16GB PCIe (`--tp 2`, zero NVLink / zero NCCL):**
  - **GGUF `UD-IQ3_XXS` + Block-8 `DFlash-2` (`dflash-Qwen4-35B-A3B-Q8_0.gguf`, `ple=VramSharded`, `14.72 GiB / card` @ `8K`):** **`400.0 tok/s`** math (`5.12 tok/rnd`), **`427.0 tok/s`** Python code (`5.57 tok/rnd`, `128/128` exact), **`488.3 tok/s`** structured JSON (`6.68 tok/rnd`, `128/128` exact), **`182.2–183.6 tok/s`** plain `m=1` (or `234.26 tok/s` with built-in 2-tok MTP at `9.27 GiB/card` @ `32K`).
  - **GGUF `UD-IQ4_XS` + Block-8 `DFlash-2` (`dflash-Qwen4-35B-A3B-Q8_0.gguf`, `ple=HostPread`, `10.78 GiB / card` @ `8K`):** **`322.7 tok/s`** math (`4.92 tok/rnd`), **`328.2 tok/s`** Python code (`4.92 tok/rnd`), **`457.6 tok/s`** structured JSON (`6.68 tok/rnd`, `128/128` exact, `24/24` bit-exact vs `llama.cpp`), **`153.6–157.4 tok/s`** plain `m=1` (or `219.01 tok/s` built-in 2-tok MTP at `10.74 GiB/card` @ `32K`; **125K NIAH PASS** `"582139"`, **`3,100.9 tok/s`** cold prefill, **`58.1 ms`** Turn-2 `100.0%` prefix-cache TTFT, `11.44 GiB / card`).
  - **Native HF `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2` (`10.98 / 10.40 GiB` VRAM @ `16K`, `11.31 / 10.65 GiB` @ `32K`):** **`363.1–363.6 tok/s`** structured JSON (`6.35 tok/rnd`, `28.5 ms` TTFT), **`283.0 tok/s`** Python code (`4.10 tok/rnd`, `29.1 ms` TTFT), **`306.0 tok/s`** E2E HTTP `BurstEdit` + `PromptCache` (`cached_tokens: 768/843`), **`164.0 tok/s`** prose, **`149.6 tok/s`** plain `m=1` (`3/3` exact `--verify-parity`), **`4,012.9 tok/s`** `pp512`, **`4,777.8 tok/s`** `pp2048`; **124K NIAH PASS** (`"739184"`, **`2,579.9 tok/s`** prefill, **`11.85 GiB / card`**).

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

# Dual 16 GB cards (UD-IQ3_XXS or UD-IQ4_XS + optional block-8 DFlash-2 drafter!)
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ3_XXS/*" --local-dir ./models/Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF --include "UD-IQ4_XS/*" --local-dir ./models/Qwen4-35B-A3B-GGUF
hf download unsloth/Qwen4-35B-A3B-GGUF --include "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf" --local-dir ./models/Qwen4-35B-A3B-GGUF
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

# 2× RTX 5060 Ti 16GB: GGUF UD-IQ3_XXS + Block-8 DFlash-2 (400-488 tok/s, VramSharded PLE, 14.72 GiB/card @ 8K!)
./target/release/lunatic-local serve \
  ./models/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  --draft ./models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --tp 2 --devices 0,1 --ctx 8192 --port 8080

# 2× RTX 5060 Ti 16GB: GGUF UD-IQ4_XS + Block-8 DFlash-2 (323-458 tok/s, 10.78 GiB/card @ 8K, or omit --draft for 219 tok/s MTP @ 128K!)
./target/release/lunatic-local serve \
  ./models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --draft ./models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --tp 2 --devices 0,1 --ctx 32768 --port 8080
```

---

## 3. Verified Benchmarks (`1×` & `2×` RTX 5060 Ti 16GB vs `llama.cpp` `5e2a182` CUDA `sm_120`)

| GPUs | Model / Quant | Engine / Mode | `pp512` (t/s) | `pp2048` (t/s) | `tg128` Plain | `tg128` Spec (MTP / DFlash2) | Long-Context NIAH & Prefix Cache | VRAM / Card |
|---:|---|---|---:|---:|---:|---:|---|---:|
| **1× 5060 Ti** | `UD-IQ2_M` (2-shard) | **`lunatic-local` CUDA (`HostPread` PLE, `q8_0` KV)** | **2,979.8** *(**2.06×**)* | **2,893.3** *(**+19.0%**)* | **123.62 t/s** *(**+54.6%**)* | **201.68 t/s** *(**2.52×**, `24/24`)* | **60K PASS** (`2,585 t/s` pf, `71.5 ms` T2 TTFT `325×`) | **14.27–15.12 GiB** *(14.64 @ 64K)* |
| **1× 5060 Ti** | `UD-IQ2_M` | `llama.cpp` `5e2a182` CUDA | 1,443.9 | 2,431.0 | 79.98 t/s | — | — | ~14.5 GiB |
| **2× 5060 Ti** | `UD-IQ3_XXS` (2-shard) | **`lunatic-local` CUDA `TP=2` + `DFlash-2` (`VramSharded` PLE)** | **3,460.6** | **4,061.6** | **182.2–183.6 t/s** | **400.0 t/s** *(math)* / **427.0 t/s** *(code)* / **488.3 t/s** *(JSON)* · `234.3` *(MTP)* | `128/128` exact code & JSON | **14.72 GiB** *(9.27 MTP)* |
| **2× 5060 Ti** | `UD-IQ3_XXS` | `llama.cpp` `5e2a182` CUDA (`-sm layer`) | 1,885.7 | 2,650.5 | 82.35 t/s | — | — | ~9.5 GiB |
| **2× 5060 Ti** | `UD-IQ4_XS` (2-shard) | **`lunatic-local` CUDA `TP=2` + `DFlash-2` (`HostPread` PLE)** | **3,073.4** | **3,793.1** | **153.6–157.4 t/s** | **322.7 t/s** *(math)* / **328.2 t/s** *(code)* / **457.6 t/s** *(JSON)* · `219.0` *(MTP)* | **125K PASS** (`3,101 t/s` pf, `58.1 ms` T2 `694×`) | **10.78 GiB** *(11.44 @ 128K)* |
| **2× 5060 Ti** | `UD-IQ4_XS` | `llama.cpp` `5e2a182` CUDA (`-sm layer`) | 2,147.8 | 2,085.1 | 86.90 t/s | — | — | ~11.0 GiB |
| **2× 5060 Ti** | **HF `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2`** | **`lunatic-local` CUDA `TP=2` (`Tp2Qwen4Hf`, Rank-0 `df2`, `kv_fp8`)** | **4,012.9** | **4,777.8** | **149.6 t/s** | **283.0 t/s** *(code)* / **363.6 t/s** *(JSON)* / **164.0 t/s** *(prose)* | **124K PASS** (`2,580 t/s` pf) · **306.0 t/s** HTTP BurstEdit+Cache | **10.98 / 10.40 GiB** *(11.85 @ 128K)* |

## 4. Live HTTP E2E Smoke Verification (`1×` & `2×` RTX 5060 Ti 16GB)

Verified all 5 surfaces live against `lunatic-local serve` on both `1×` (`UD-IQ2_M`) and `2×` (native HF `NVFP4 + DFlash2` `--tp 2`):
- `GET /v1/models` -> `surfaces: ["chat", "decisions", "systemone"]`
- `POST /v1/chat/completions` (`reasoning_effort: "none"`, `17 * 19`) -> `"323"`
- `POST /v1/messages` (`Capital of Japan?`) -> `"Tokyo"`, `stop_reason: "end_turn"`
- `POST /v1/decisions` -> `is_duplicate = 0.9999` (`1×`) / `0.9991` (`2×`), `team = "billing"`
- `POST /v1/systemone` -> `outage = 0.9194` (`1×`) / `0.8903` (`2×`), `owner = "engineering"`

## 5. UVA Pinned Host-RAM KV (`--host-kv` / Auto-Spill for 256K–512K on 16 GB Cards)

When requested `--ctx` exceeds free 16 GB VRAM (or via `--host-kv` / `LUNATIC_HOST_KV=1`), Qwen4 automatically spills QSA K/V to GPU-mapped pinned host RAM with 1-layer shared VRAM prefill staging (and a write-through `4,096`-tok VRAM hot ring on HF `TP=2`), keeping single-launch CUDA Graphs and `100%` bit-exact parity (`qwen4_gguf_uva_host_kv_matches_vram_exact` PASS on `1× 5060 Ti`).

Measured on **RTX 5060 Ti 16 GB (PCIe Gen4 x8, 126 GB cgroup RAM)**:

| Config / Workload | VRAM (`--no-host-kv`) | UVA Host KV (`--host-kv` / Auto) | VRAM / Card + Host KV | Notes |
|---|---|---|---|---|
| **1× 5060 Ti GGUF `UD-IQ2_M` `32K` (`M=1` / `MTP`)** | `128.9 / 202.1 tok/s` | **`127.1 / 193.8 tok/s`** | `14.64` + `0.37 GiB` | `-1.4% / -4.1%` vs VRAM |
| **1× 5060 Ti GGUF `UD-IQ2_M` `250K` NIAH** | *(OOM on 16 GB)* | **`2,061.9` pf (`5.0×` vs pure UVA) / `96.1` T2 dec (`PASS`)** | **`15.09`** + `2.92 GiB` | **Unlocked (`4×` ctx vs 64K)**, `100%` T2 hit (`303.7 ms` TTFT); `512K` loads in `15.13 GiB` + `5.84 GiB` host |
| **2× 5060 Ti HF `NVFP4` TP=2 `32K` (code / JSON / prose)** | `303.3 / 421.9 / 214.8` | **`302.9 / 477.8 / 215.0 tok/s`** | `11.20` + `0.31 GiB` | `0%` overhead (`4K` hot ring) |
| **2× 5060 Ti HF `NVFP4` TP=2 `60K` NIAH** | `3,715.0` pf / `144.9` dec (`PASS`) | **`3,529.9` pf / `110.6` dec (`PASS`)** | `11.25` + `0.63 GiB` | `-5.0%` pf (`3.6×` vs pure UVA) |
| **2× 5060 Ti HF `NVFP4` TP=2 `124K` NIAH** | `2,975.3` pf / `97.4` dec (`PASS`) | **`2,774.8` pf / `76.4` dec (`PASS`)** | `11.32` + `1.26 GiB` | `-6.7%` pf, exact match |

```bash
# 1x RTX 5060 Ti 16GB: 256K Sparse-QSA context (auto UVA host KV: 15.09 GiB VRAM + 2.92 GiB pinned RAM)
./target/release/lunatic-local serve ./models/Qwen4-35B-A3B-GGUF/UD-IQ2_M/Qwen4-35B-A3B-UD-IQ2_M-00001-of-00002.gguf \
  --tp 1 --devices 0 --ctx 262144 --n-draft 2 --port 8080

# 1x RTX 5060 Ti 16GB: Full 4-bit UD-IQ4_XS via CUDA NVMe MoE streaming (101.9 tok/s E2E warm, 81 ms TTFT, 11.74 GiB pool!)
./target/release/lunatic-local serve ./models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 1 --devices 0 --ctx 8192 --moe-stream on --no-draft --port 8080
```

- **PCIe Gen5 x8 `PHB` + `<64`-SM `chunk16` GDN update:** `1× UD-IQ2_M` `pp2048` rose from `2,893.3 -> 3,390.3 tok/s` (`+17.2%`), and `2× UD-IQ4_XS` reached **`5,111.3 tok/s`** `pp2048` and **`434.2 tok/s`** Python / **`449.6 tok/s`** JSON `DFlash-2` (`128/128` exact, `6.74 tok/rnd`). Note: GGUF `--slots N > 1` requires a GPU-resident PLE table (`>= 48 GiB`); use `Qwen3.5/3.6/3.8` for multi-slot batching on `1× 16 GB`.
