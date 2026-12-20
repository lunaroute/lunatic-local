# Running Qwen4-35B-A3B on 1× or 2× NVIDIA RTX 3090 (`lunatic-local`)

Step-by-step recipe to run **Qwen4-35B-A3B** (`qwen4exp`, `35B` MoE + `20.5B` Engram PLE n-gram table + `2B` native `blk.40` MTP = `56.4B` total parameters, `UD-IQ4_XS` 2-shard GGUF) on **1× NVIDIA GeForce RTX 3090 (`TP=1`, 24 GB)** or **2× NVIDIA GeForce RTX 3090 over standard PCIe (`TP=2`, 48 GB, zero NVLink, zero NCCL, zero cuBLAS)**:

- **1× RTX 3090 (`--tp 1`, `HostPread` 20.5B PLE — `0 GiB` extra VRAM)**:
  - **Qwen4-35B-A3B (`UD-IQ4_XS`):** **256.1 tok/s** `tg128` MTP `nd=2` (**176.1 tok/s** plain `m=1`, `24/24` exact vs `llama.cpp`, **4,900.5 tok/s** `pp512`, **6,070.7 tok/s** `pp2048` w/ auto `chunk=2048`, `21.31–22.38 GiB` VRAM); **125K NIAH PASS** (`"582139"`, **4,792.6 tok/s** cold `125K` prefill [`26.1s`], **216.8 tok/s** depth decode, **46.2 ms** Turn-2 `100%`-hit GPU Prefix Cache TTFT).
  - **Swift-Qwen4-35B-A3B (`GSQ-RCO IQ3_S` + `engram-IQ4_NL` via `--ple`):** **272.7 tok/s** `tg128` MTP `nd=2` (**194.8 tok/s** plain `m=1`, `24/24`, **4,594.2 tok/s** `pp512`, **5,751.2 tok/s** `pp2048` w/ auto `chunk=2048`, `17.15–18.12 GiB` VRAM); **125K NIAH PASS** (**4,577.7 tok/s** cold `125K` prefill [`27.3s`], **208.2 tok/s** depth decode, **49.5 ms** Turn-2 TTFT).
- **2× RTX 3090 PCIe-Only (`--tp 2`, Auto `VramSharded` 20.5B PLE — ZERO NVMe I/O!)**:
  - **Qwen4-35B-A3B (`UD-IQ4_XS`):** **336.5 tok/s** `tg128` MTP `nd=2` (`24/24` exact vs `llama.cpp`, **211.9 tok/s** plain `m=1`, **5,698.3 tok/s** `pp512`, **7,225.5 tok/s** `pp2048`, **`16.84–17.41 GiB / card` VRAM**); **125K NIAH PASS** (**6,496.7 tok/s** cold `125K` prefill [`19.2s`], **238.1 tok/s** Turn-2 depth decode, **36.9 ms** Turn-2 TTFT); **500K NIAH PASS** (`ctx=524288`, **5,621.6 tok/s** [`88.9s`], **43.6 ms** Turn-2 TTFT, **157.9 tok/s** depth decode, `15.24 GiB/card` `HostPread`).
  - **Swift-Qwen4-35B-A3B (`GSQ-RCO IQ3_S` + `engram-IQ4_NL` via `--ple`):** **315.1 tok/s** `tg128` MTP `nd=2` (**247.7 tok/s** plain `m=1`, **5,480.5 tok/s** `pp512`, **7,036.9 tok/s** `pp2048`, **`14.85–15.37 GiB / card` VRAM**); **125K NIAH PASS** (**6,335.4 tok/s** cold `125K` prefill [`19.7s`], **255.6 tok/s** Turn-2 depth decode, **39.1 ms** Turn-2 TTFT); **500K NIAH PASS** (`ctx=524288`, **5,860.6 tok/s** [`85.3s`], **41.8 ms** Turn-2 TTFT, **186.0 tok/s** depth decode, **`18.55 GiB/card` with `VramSharded` PLE**!).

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

## 4. Inspect Per-Card VRAM Budget & Run Offline Benchmarks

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
