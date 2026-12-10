# Running Qwen4-35B-A3B on 1× or 2× NVIDIA RTX 3090 (`lunatic-local`)

Step-by-step recipe to run **Qwen4-35B-A3B** (`qwen4exp`, `35B` MoE + `20.5B` Engram PLE n-gram table + `2B` native `blk.40` MTP = `56.4B` total parameters, `UD-IQ4_XS` 2-shard GGUF) on **1× NVIDIA GeForce RTX 3090 (`TP=1`, 24 GB)** or **2× NVIDIA GeForce RTX 3090 over standard PCIe (`TP=2`, 48 GB, zero NVLink, zero NCCL, zero cuBLAS)**:

- **1× RTX 3090 (`--tp 1`, `HostPread` 20.5B PLE — `0 GiB` extra VRAM)**:
  - **Lossless Native MTP (`--n-draft 2`):** **180.8–191.5 tok/s** `tg128` (**154.93 tok/s** plain `m=1`, **4,368.4 tok/s** `pp512`, **4,246.9 tok/s** `pp2048`, `19.10–19.97 GiB` VRAM — **100% clean sweep over `llama.cpp` CUDA `sm_86`**: `+43.6%` `pp512`, `+20.8%` `pp2048`, `+18.0%` plain decode, `+38–46%` MTP decode!).
  - **128K Sparse-QSA Long-Context (`--ctx 131072`, auto `Q8_0` KV):** **PASS** exact `125,000`-token NIAH (`"582139"`, **101.71 tok/s** decode, **128.8 ms** Turn-2 `100%`-hit GPU Prefix Cache TTFT, **`21.17 GiB`** VRAM — fits cleanly on a single 24 GB card!).
- **2× RTX 3090 PCIe-Only (`--tp 2`, Auto `VramSharded` 20.5B PLE — ZERO NVMe I/O!)**:
  - **Lossless Native MTP (`--n-draft 2`):** **221.6–224.8 tok/s** `tg128` (`24/24` exact vs `llama.cpp`, **177.04 tok/s** plain `m=1`, **5,139.4 tok/s** `pp512`, **5,864.2 tok/s** `pp2048` @ `chunk=1024`, **`15.56–16.34 GiB / card` VRAM** — **100% clean sweep over `llama.cpp` `2× RTX 3090` `-sm layer`**: `+31.1%` `pp512`, `+19.4%` `pp2048`, `+34.6%` plain decode, `+68–71%` MTP decode, where `-sm row` fails to load!).
  - **128K Sparse-QSA Long-Context (`--tp 2 --ctx 131072`):** **PASS** exact `125,000`-token NIAH (`"582139"`, **`121.49 tok/s` depth decode @ `125K`**, **`105.3 ms` Turn-2 Prefix Cache TTFT**, **`16.75 GiB / card` VRAM** with **all 20.5B PLE parameters resident in VRAM!**).
  - **Live HTTP Serving (`/v1/chat/completions`, `/v1/messages`, `/v1/decisions`, `/v1/systemone`):** `133.8 tok/s` greedy / `90.0 tok/s` sampled, `360 ms` 3-question `/v1/decisions` (`120 ms/q` via GPU prefix caching).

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

### Single RTX 3090 (`--tp 1` — `HostPread` PLE, 137.2 tok/s MTP, `19.75 GiB` @ 4K / `21.17 GiB` @ 128K)

```bash
# Standard 32K serving (auto Q8_0 KV past 8K -> 19.6 GiB VRAM)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 1 --devices 0 --port 8080 --ctx 32768 --n-draft 2

# Full 128K Sparse-QSA serving on 1x RTX 3090 (21.17 GiB VRAM!)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 1 --devices 0 --port 8080 --ctx 131072
```

### Dual RTX 3090 PCIe Tensor Parallelism (`--tp 2` — Auto `VramSharded` 20.5B PLE, 154.4 tok/s MTP, `15.96–16.75 GiB / card`)

```bash
# Automatic co-quadrant PCIe pair + automatic VramSharded 20.5B PLE (zero NVMe I/O!)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --port 8080 --ctx 32768 --n-draft 2

# 128K Sparse-QSA serving across 2x RTX 3090 with 100% VRAM-resident PLE (16.75 GiB / card!)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --port 8080 --ctx 131072

# Optional: force HostPread PLE even at TP=2 (drops VRAM to ~10.9 GiB / card)
./lunatic-local serve ./models/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --tp 2 --ple-cpu --port 8080 --ctx 131072
```

---

## 3. Inspect Per-Card VRAM Budget & Run Offline Benchmarks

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
