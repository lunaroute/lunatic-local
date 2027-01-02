# Running Qwen4-35B-A3B on 1×, 2× and 4× NVIDIA RTX 3090 (`lunatic-local`)

Step-by-step recipe to run **Qwen4-35B-A3B** (`qwen4exp`, `35B` MoE + `20.5B` Engram PLE n-gram table + `2B` native `blk.40` MTP = `56.4B` total parameters) on **1× NVIDIA GeForce RTX 3090 (`TP=1`, 24 GB)**, **2× NVIDIA GeForce RTX 3090 over standard PCIe (`TP=2`, 48 GB)** or **4× RTX 3090 (`--tp 4` native 4-way TP or `PP × TP`, 96 GB)**, with `UD-IQ4_XS`, `Swift-Qwen4` and `Q8_0` 2-shard GGUFs (zero NVLink, zero NCCL, zero cuBLAS):

- **1× RTX 3090 (`--tp 1`, `HostPread` 20.5B PLE — `0 GiB` extra VRAM)**:
  - **Qwen4-35B-A3B (`UD-IQ4_XS`):** **256.1 tok/s** `tg128` MTP `nd=2` (**176.1 tok/s** plain `m=1`, `24/24` exact vs `llama.cpp`, **4,900.5 tok/s** `pp512`, **6,070.7 tok/s** `pp2048` w/ auto `chunk=2048`, `21.31–22.38 GiB` VRAM); **125K NIAH PASS** (`"582139"`, **4,792.6 tok/s** cold `125K` prefill [`26.1s`], **216.8 tok/s** depth decode, **46.2 ms** Turn-2 `100%`-hit GPU Prefix Cache TTFT).
  - **Swift-Qwen4-35B-A3B (`GSQ-RCO IQ3_S` + `engram-IQ4_NL` via `--ple`):** **272.7 tok/s** `tg128` MTP `nd=2` (**194.8 tok/s** plain `m=1`, `24/24`, **4,594.2 tok/s** `pp512`, **5,751.2 tok/s** `pp2048` w/ auto `chunk=2048`, `17.15–18.12 GiB` VRAM); **125K NIAH PASS** (**4,577.7 tok/s** cold `125K` prefill [`27.3s`], **208.2 tok/s** depth decode, **49.5 ms** Turn-2 TTFT).
- **2× RTX 3090 PCIe-Only (`--tp 2`, auto `VramSharded` 20.5B PLE when it fits, `HostPread` PLE for `Q8_0`/`Q6_K`):**
  - **Qwen4-35B-A3B (`UD-IQ4_XS`):** **336.5 tok/s** `tg128` MTP `nd=2` (`24/24` exact vs `llama.cpp`, **211.9 tok/s** plain `m=1`, **5,698.3 tok/s** `pp512`, **7,225.5 tok/s** `pp2048`, **`16.84–17.41 GiB / card` VRAM**); **125K NIAH PASS** (**6,496.7 tok/s** cold `125K` prefill [`19.2s`], **238.1 tok/s** Turn-2 depth decode, **36.9 ms** Turn-2 TTFT); **500K NIAH PASS** (`ctx=524288`, **5,621.6 tok/s** [`88.9s`], **43.6 ms** Turn-2 TTFT, **157.9 tok/s** depth decode, `15.24 GiB/card` `HostPread`).
  - **Swift-Qwen4-35B-A3B (`GSQ-RCO IQ3_S` + `engram-IQ4_NL` via `--ple`):** **315.1 tok/s** `tg128` MTP `nd=2` (**247.7 tok/s** plain `m=1`, **5,480.5 tok/s** `pp512`, **7,036.9 tok/s** `pp2048`, **`14.85–15.37 GiB / card` VRAM**); **125K NIAH PASS** (**6,335.4 tok/s** cold `125K` prefill [`19.7s`], **255.6 tok/s** Turn-2 depth decode, **39.1 ms** Turn-2 TTFT); **500K NIAH PASS** (`ctx=524288`, **5,860.6 tok/s** [`85.3s`], **41.8 ms** Turn-2 TTFT, **186.0 tok/s** depth decode, **`18.55 GiB/card` with `VramSharded` PLE**!).
  - **Qwen4-35B-A3B (`Q8_0`, 35.61 GiB trunk + 20.27 GiB PLE, `HostPread` BF16-cached PLE):** **309.2–318.0 tok/s** `tg128` MTP `nd=2` (**215.5–224.3 tok/s** plain `m=1`, `24/24` exact vs `llama.cpp` & `24/24` MTP vs plain, **6,211.8 tok/s** `pp512`, **7,961.5 tok/s** `pp2048`, **`19.08–19.80 GiB / card`**); with block-8 **`DFlash 2`**: **397.4 tok/s** math / **512.7–524.0 tok/s** Python / **578.1–603.7 tok/s** JSON (`19.44 GiB/card`); **125K NIAH PASS** (**6,911.6 tok/s** cold `125K` prefill [`18.09s`], **300.8 tok/s** Turn-2 depth decode, **34.6 ms** Turn-2 TTFT).
- **4× RTX 3090 (`--tp 4` native 4-way TP, `--pp 2 --tp 2`, or `--pp 4 --tp 1` — auto `VramSharded` PLE for `Q8_0`)**:
  - **Qwen4-35B-A3B (`Q8_0`) Native `TP=4` (`--tp 4`):** **391.7–394.1 tok/s** MTP `nd=2` (**281.7–284.4 tok/s** plain `m=1`, `24/24` exact vs `llama.cpp` & `24/24` MTP vs plain), **6,764.7 tok/s** `pp512`, **8,535.0 tok/s** `pp2048`; with block-8 **`DFlash 2`**: **562.6 tok/s** math / **626.9 tok/s** Python / **781.7 tok/s** JSON (`515.9 tok/s` live `/v1/chat/completions` e2e, `15.91 GiB/card`); **125K NIAH PASS** (**7,107.9 t/s** [`17.59s`], **334.5 tok/s** Turn-2 depth decode, **31.9 ms** TTFT), **`15.23–16.02 GiB / card`**.
  - **Qwen4-35B-A3B (`Q8_0`) `PP=2×TP=2`:** **355.0 tok/s** MTP `nd=2` (**214.3 tok/s** plain), **5,812.0 tok/s** `pp512`, **8,590.0 tok/s** `pp2048`, **125K NIAH PASS** (**11,192 t/s** [`11.17s`], **336.9 tok/s** depth decode, **31.2 ms** TTFT), **`14.59–14.96 GiB / card`**.
  - **Qwen4-35B-A3B (`Q8_0`) `PP=4×TP=1`:** **241.7 tok/s** MTP `nd=2` (**163.1 tok/s** plain), **5,031.3 tok/s** `pp512`, **9,031.5 tok/s** `pp2048`, **125K NIAH PASS** (**17,644 t/s** [`7.08s`], **268.6 tok/s** depth decode, **36.5 ms** TTFT), **`14.80–15.22 GiB / card`**.

---

## 1. Download `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ4_XS`, 2 Shards, ~31 GB)

Keep both shards (`-00001-of-00002.gguf` trunk + MTP and `-00002-of-00002.gguf` 20.5B PLE table) in the same directory:

```bash
HF_HUB_ENABLE_HF_TRANSFER=1 hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "*UD-IQ4_XS*" \
  --local-dir ./models/Qwen4-35B-A3B-UD-IQ4_XS
```
*(On first launch, `lunatic-local` automatically builds the faithful `.qsc` sidecar next to shard 1; shard 2 is read directly via parallel `POSIX_FADV_RANDOM` `pread` at `TP=1` or stream-sharded directly into GPU VRAM at `TP=2`.)*

---

## 2. Start the Local HTTP Server (`TP=1` or `TP=2` PCIe)

### Single RTX 3090 (`--tp 1` — `HostPread` PLE, `256.1 tok/s` MTP / `176.1 tok/s` plain, `6,071 tok/s` `pp2048`, `21.31–22.38 GiB` @ 128K)

```bash
# Standard 32K serving (auto Q8_0 KV past 8K)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 1 --devices 0 --port 8080 --ctx 32768 --n-draft 2

# Full 128K Sparse-QSA serving on 1x RTX 3090 (22.38 GiB VRAM w/ chunk=2048!)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 1 --devices 0 --port 8080 --ctx 131072
```

### Dual RTX 3090 PCIe Tensor Parallelism (`--tp 2` — Auto `VramSharded` 20.5B PLE, `336.5 tok/s` MTP / `211.9 tok/s` plain, `7,226 tok/s` `pp2048`, `16.84–17.41 GiB / card`)

```bash
# Automatic co-quadrant PCIe pair + automatic VramSharded 20.5B PLE (zero NVMe I/O!)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --port 8080 --ctx 32768 --n-draft 2

# 128K Sparse-QSA serving across 2x RTX 3090 with 100% VRAM-resident PLE (17.41 GiB / card!)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --port 8080 --ctx 131072

# 512K Sparse-QSA serving across 2x RTX 3090 (15.24 GiB / card w/ auto HostPread PLE, 5,622 t/s 500K prefill!)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --port 8080 --ctx 524288

# Optional: force HostPread PLE even at TP=2 (drops VRAM to ~10.9 GiB / card)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --ple-cpu --port 8080 --ctx 131072
```

---

## 3. Running `Swift-Qwen4-35B-A3B` (`GSQ-RCO IQ3_S` + `--ple`) on 1× & 2× RTX 3090

Pair any `Swift-Qwen4-35B-A3B` GGUF (`GSQ-RCO-IQ3_S`, etc.) with a standalone Engram PLE shard via `--ple` (or `LUNATIC_PLE_PATH`), or serve a Hugging Face safetensors directory directly on `1×` GPU:

```bash
# 1x RTX 3090 (5,751 t/s pp2048, 194.8 t/s plain / 272.7 t/s MTP, 4,578 t/s 125K prefill, 17.15-18.12 GiB)
./lunatic-local serve ./models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --ple ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --reasoning-effort xhigh --tp 1 --devices 0 --port 8080 --ctx 131072 --n-draft 2

# 2x RTX 3090 PCIe (7,037 t/s pp2048, 247.7 t/s plain / 315.1 t/s MTP, 6,335 t/s 125K / 5,861 t/s 500K prefill, 14.85-15.37 GiB/card @ 128K)
./lunatic-local serve ./models/Swift-Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
  --ple ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --reasoning-effort xhigh --tp 2 --devices 0,1 --port 8080 --ctx 131072 --n-draft 2
```

---

## 4. Q8_0 Trunk on 2× & 4× RTX 3090 (`--tp 2`, `--tp 4`, `--pp 2 --tp 2`, `--pp 4 --tp 1`)

`unsloth/Qwen4-35B-A3B-GGUF` `Q8_0` (`35.61 GiB` trunk+`blk.40` MTP + `20.27 GiB` standalone PLE table, `56.4B` params) fits 24 GB RTX 3090 cards across `2×` (`--tp 2`) and `4×` GPUs (`--tp 4` for lowest decode latency & highest single-stream throughput across all 4 GDDR6X buses simultaneously, or `--pp 2 --tp 2` / `--pp 4 --tp 1` for highest long-prompt prefill throughput). Because the `20.27 GiB` `Q8_0` PLE table cannot be VRAM-sharded on two 24 GB cards, `lunatic-local` keeps it host-paged with an async BF16 row cache (`HostPread`, `0 GiB` VRAM) at `TP=2`; on **four** GPUs (`--tp 4` or `PP × TP`, `world = 4`) it auto-selects **`VramSharded`** PLE (`~5.07 GiB`/card, zero host I/O). KV is `Q8_0` automatically above `ctx = 8192`.

```bash
# Download both Q8_0 shards (trunk + 20.5B PLE table) + optional block-8 DFlash 2 drafter into one directory
HF_HUB_ENABLE_HF_TRANSFER=1 hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "Q8_0/*" "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf" --local-dir ./models/Qwen4-35B-A3B-Q8_0
mv ./models/Qwen4-35B-A3B-Q8_0/Q8_0/*.gguf ./models/Qwen4-35B-A3B-Q8_0/
mv ./models/Qwen4-35B-A3B-Q8_0/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf ./models/Qwen4-35B-A3B-Q8_0/
```

*(First launch builds the ~36 GiB `.qsc` sidecar next to shard 1; `lunatic-local sidecar build <shard1.gguf>` prebuilds it separately. If `dflash-Qwen4-35B-A3B-Q8_0.gguf` is present in `./` or `./MTP/`, `serve` auto-discovers it for block-8 `DFlash 2` speculative decoding; pass `--no-draft` for plain `M=1` or move `dflash-*` aside and pass `--n-draft 2` for built-in `blk.40` MTP.)*

```bash
# 2x RTX 3090 (TP=2, HostPread PLE, 19.08 GiB/card @ 32K, 19.80 GiB/card @ 128K)
./lunatic-local serve ./models/Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --tp 2 --devices 0,1 --port 8080 --ctx 32768 --n-draft 2

# 4x RTX 3090: Native TP=4 (recommended for decode: 282-284 t/s plain, 392-394 t/s MTP, up to 781.7 t/s DFlash 2, 15.28-16.02 GiB/card)
./lunatic-local serve ./models/Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --tp 4 --devices 0,1,2,3 --port 8080 --ctx 131072

# 4x RTX 3090: PP=2 x TP=2, auto VramSharded PLE (14.59 GiB/card @ 4K, 14.96 GiB/card @ 128K)
./lunatic-local serve ./models/Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --pp 2 --tp 2 --devices 0,1,2,3 --port 8080 --ctx 131072 --n-draft 2

# 4x RTX 3090: PP=4 x TP=1 (fastest 128K prefill: 17,644 t/s, 15.22 GiB/card)
./lunatic-local serve ./models/Qwen4-35B-A3B-Q8_0/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --pp 4 --tp 1 --devices 0,1,2,3 --port 8080 --ctx 131072 --n-draft 2
```

Measured on the same `AMD EPYC 7262` + RTX 3090 PCIe host (`driver 620.70.10`, CUDA `13.5`), `ctx = 4096` unless noted:

| Config | `pp512` | `pp2048` | Plain `m=1` | MTP `nd=2` / `DFlash 2` (`B=8`) | `125K` NIAH | VRAM / card |
|---|---:|---:|---:|---:|---|---:|
| **2× 3090 `TP=2`** (`HostPread` PLE) | 6,211.8 t/s | 7,961.5 t/s | 215.5–224.3 t/s | **309.2–318.0 t/s** *(MTP)* · **397.4 / 512.7 / 578.1 t/s** *(DFlash 2 math / Python / JSON)* | **PASS** (`6,912 t/s` [`18.09s`], T2 TTFT `34.6 ms`, depth decode `300.8 t/s`) | **19.08 GiB** (`19.80` @ 128K; `19.44` w/ DF2) |
| **4× 3090 `TP=4`** (`VramSharded` PLE) | 6,764.7 t/s | 8,535.0 t/s | **281.7–284.4 t/s** | **391.7–394.1 t/s** *(MTP)* · **562.6 / 626.9 / 781.7 t/s** *(DFlash 2 math / Python / JSON; `515.9 t/s` HTTP e2e)* | **PASS** (`7,108 t/s` [`17.59s`], T2 TTFT `31.9 ms`, depth decode `334.5 t/s`) | **15.28 GiB** (`16.02` @ 128K; `15.91` w/ DF2) |
| **4× 3090 `PP=2×TP=2`** (`VramSharded` PLE) | 5,812.0 t/s | 8,590.0 t/s | 214.3 t/s | 355.0 t/s *(MTP)* | **PASS** (`11,192 t/s` [`11.17s`], T2 TTFT `31.2 ms`, depth decode `336.9` → `274.0 t/s`) | **14.59 GiB** (`14.96` @ 128K) |
| **4× 3090 `PP=4×TP=1`** (`VramSharded` PLE) | 5,031.3 t/s | 9,031.5 t/s | 163.1 t/s | 241.7 t/s *(MTP)* | **PASS** (`17,644 t/s` [`7.08s`], T2 TTFT `36.5 ms`, depth decode `268.6` → `256.1 t/s`) | **14.80 GiB** (`15.22` @ 128K) |
| **2× 3090 `PP=2×TP=1`** (`HostPread` PLE) | — | — | — | — | — | **18.44 GiB** |

- **Perplexity (`README.md`, 1400 tok):** `Q8_0` **4.8156** at `TP=2`, **4.8204** at `TP=4`, and **4.8505** at `PP×TP=1`, vs **4.9145** for `UD-IQ4_XS` at `TP=2` (same host).
- **Greedy parity:** `M=1` output matches upstream `llama.cpp` `24/24` at `TP=2`, `TP=4`, and `PP×TP`, and `blk.40` MTP (`--n-draft 2`) matches plain greedy `24/24` on the short fixture across both `TP=2` and `TP=4`. Over longer 128-token generations, batched `M > 1` verification can flip near-tie FP16/BF16 argmaxes (`94/128` MTP @ `TP=4`, `128/128` DFlash 2 on JSON); pass `--no-draft` when strict `M=1` bit-reproducibility is required.
- **PLE mode:** `--ple-gpu` forces VRAM PLE (needs `--tp 4` or `PP×TP` with `world >= 4` for a `Q8_0` table on 24 GB cards; it will OOM at `TP=2`), `--ple-cpu` forces `HostPread`. The auto selector keeps `TP=2` on BF16-cached host paging (`HostPread`) and automatically enables 4-way `VramSharded` PLE for `--tp 4` and 4-card `PP×TP` runs.
- **Design & kernel optimization notes:** See [`docs/superpowers/specs/2026-12-23-qwen4-q8-tp2-tp4-rtx3090-design.md`](../../docs/superpowers/specs/2026-12-23-qwen4-q8-tp2-tp4-rtx3090-design.md).

---

## 5. Inspect Per-Card VRAM Budget & Run Offline Benchmarks

```bash
# Per-card VRAM budget at 32K and 128K (TP=1 HostPread vs TP=2 VramSharded PLE)
./lunatic-local info ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ctx 131072 --tp 1
./lunatic-local info ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --ctx 131072 --tp 2

# 24/24 llama.cpp fixture + 128/128 bit-exact plain-vs-MTP parity & tg128 benchmark
./perf_qwen4 --model ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 1 --n-draft 2 --gen 128 --parity
./perf_qwen4 --model ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 2 --n-draft 2 --gen 128 --parity

# 125K Sparse-QSA Needle-in-a-Haystack + Turn-2 100%-hit GPU Prefix Cache benchmark
./perf_qwen4 --model ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 1 --ctx 131072 --long-test 125000
./perf_qwen4 --model ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --tp 2 --ctx 131072 --long-test 125000
```

- **External `DFlash 2` Speculative Decoding (`1×` RTX 3090, `19.40 GiB` VRAM):** Pair with `dflash-Qwen4-35B-A3B-Q8_0.gguf` (`--draft` or sibling auto-discovery) for up to **`509.4 tok/s`** JSON (**`2.99×`**, `7.11 tok/rnd`), **`453.2 tok/s`** Python (`2.68×`), **`322.0 tok/s`** math (`1.91×`), and **`301 ms`** live `/v1/chat/completions` (128 tok JSON). See [`recipes/dflash-rtx3090.md`](../dflash-rtx3090.md).

---

## 6. Multi-Slot Concurrent Batching (`--slots 1..64` at `TP=2` and `TP=4`)

`Qwen4-35B-A3B` GGUF supports `--slots 1..64` with `VramSharded` PLE and per-slot prefix snapshots at `--tp 1`, `--tp 2`, and `--tp 4` (requiring GPU-resident PLE and VRAM KV):

```bash
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --devices 3,4 --slots 16 --ctx 8192 --no-draft --host 127.0.0.1 --port 8080
```

Measured on PCIe x16 RTX 3090s (`Qwen4-35B-A3B-UD-IQ4_XS`, `--slots 16 --ctx 8192 --no-draft`, `128` output tokens/req over `/v1/chat/completions`):

| Concurrency | **`TP=2` (`18.0 GiB`/card)** | **`TP=4` (`11.8 GiB`/card)** |
|---|---:|---:|
| `C = 1` (`T = 0.0`) | `187.8 tok/s` (`0.68 s`) | `193.0 tok/s` (`0.66 s`) |
| `C = 2` (`T = 0.0`) | **`309.0 tok/s`** (`0.83 s`) | **`340.2 tok/s`** (`0.75 s`) |
| `C = 4` (`T = 0.0`) | **`425.6 tok/s`** (`1.20 s`) | **`469.8 tok/s`** (`1.09 s`) |
| `C = 8` (`T = 0.0`) | **`536.4 tok/s`** (`1.91 s`) | **`614.6 tok/s`** (`1.67 s`) |
| `C = 16` (`T = 0.0`) | **`647.6 tok/s`** (`3.16 s`, **3.45×**) | `566.3 tok/s` (early EOS on short rows) |
| `C = 8 / 16` (`T = 0.6` sampled) | **`424.5 / 491.1 tok/s`** | **`480.1 / 499.6 tok/s`** |

## 7. Reproducible TP=1/2 tuning sweeps

See the [RTX 3090 hill-climb log](qwen4-35b-a3b-rtx3090-hillclimb.md) for
`scripts/bench_qwen4_3090.py`, output-fingerprint checks, repeated controls,
profiling results and rejected experiments. Keep prefill, plain decode, MTP and
DFlash workloads separate; a faster speculative run with different output is not
an apples-to-apples kernel speedup. The initial sweep did not change engine defaults.

## 8. Faster sampled coding and agentic decode

The [coding/agentic follow-up](qwen4-35b-a3b-rtx3090-agentic.md) retains exact GPU
top-64 compaction for local TP sampled DFlash: **13–17% faster** on TP=2 coding
completions and **11–12% faster decode** across cached 9.6K–14K-token agent turns
(**8.6% higher end-to-end throughput**), with unchanged outputs and cache counts.
Enabled by default for the GGUF engine on `sm_86`; set
`LUNATIC_Q4_TP_SAMPLE_TOP64=0` for the former full-logits transfer path. TP=4 has
synthetic parity coverage; TP=1, greedy/MTP, and HF defaults are unchanged.

The [requested-k refinement](qwen4-35b-a3b-rtx3090-adaptive-topk.md) adds another
**1.5–1.6%** on the same sampled coding workloads and **1.1%** end-to-end on the
cached agent loop, with identical outputs/cache counts. It selects only the host
sampler's effective k (20 in these runs), instead of always selecting 64.
`LUNATIC_Q4_TP_SAMPLE_ADAPTIVE_K=0` restores fixed-64 selection.

The [warp-selector and eight-row fusion follow-up](qwen4-35b-a3b-rtx3090-warp-fusion.md)
adds **2.4–2.6%** sampled decode at k=20, **3.0–3.1%** at k=40, and **~2%** greedy
DFlash throughput on TP=2, again with identical outputs. It keeps the same sampler,
weights and BF16 communication. Defaults are limited to the measured `sm_86`
geometry; `LUNATIC_Q4_TP_SAMPLE_WARP=0` and `LUNATIC_Q4_FUSED_AR_HC8=0` independently
restore the preceding paths. That TP=2 follow-up leaves plain M=1, prefill,
TP=1 and native MTP defaults unchanged.

The [TP=1 exact-kernel/sampler follow-up](qwen4-35b-a3b-rtx3090-tp1-exact.md)
retains static M8 Q5_K and HC projections plus checked on-GPU sampling compaction.
The three-repeat sweep gained **1.66–1.78%** sampled DFlash; the cleaned,
unset-default binary confirmed **1.31–1.43%**, with **~1% lower HTTP wall time**
and identical tested outputs/cache counts. Plain greedy and prefill remain flat.
Defaults require `sm_86`, TP=1, PP=1 and hidden 2048, with further measured shape
and sampling guards. `LUNATIC_Q4_TP1_Q5_M8=0`, `LUNATIC_Q4_TP1_HC_M8=0` and
`LUNATIC_Q4_TP1_SAMPLE_COMPACT=0` independently restore the previous paths.
