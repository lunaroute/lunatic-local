# Qwen4-35B-A3B Multi-Quantization Guide on NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GB UMA)

Verified on **`sparky1`** (`1× NVIDIA GB10` Grace Blackwell Superchip, `sm_121a` / Compute Capability `12.1`, `48 SMs`, `20` ARM64 cores `10× Cortex-X925 + 10× Cortex-A725`, `121.69 GiB` unified LPDDR5x @ `~273 GB/s`, driver `580.196.07`, CUDA `13.0`) with zero-`cuBLAS` / zero-`NCCL` `lunatic-local` binaries (`dlopen("libcuda.so.1")` only).

On DGX Spark's 128 GB unified memory, **every Qwen4-35B-A3B quantization from 3-bit `UD-IQ3_XXS` up to full 8-bit `Q8_0` and native HF `FP8` (`MXFP8`) fits on a single chip** with the entire **20.5B Engram PLE n-gram table automatically uploaded to device memory** (`dev_ple=true` / `ple=VramSharded`, zero cold `mmap` page faults, cgroup-v2 + OS page-cache reclaimable headroom aware), lossless `FP16` QSA KV on GGUF up to `128K` context, `Q6KP`/`Q8P` 4-bit screened 248,320-row LM heads, O(1) LPT MoE across `IQ3`..`Q6_K`/`Q8_0`, and on-GPU `T >= 0` `DFlash-2` speculative verification.

---

## 1. Build on DGX Spark (`aarch64-unknown-linux-gnu`)

`crates/cuda/build.rs` automatically targets `sm_121a` on `aarch64` Linux:

```bash
cargo build --release --locked --no-default-features --features cuda \
  --bin lunatic-local --bin perf_qwen4 --bin perf_qwen4_cuda

./target/release/lunatic-local probe --ctx 32768
```

---

## 2. Measured Multi-Quantization Matrix (`ctx = 32,768`, `TP = 1`, `256` output tokens)

All 7 configurations below run with **automatic GPU-resident 20.5B PLE** (no environment flags needed) and block-8 **`DFlash-2`** speculative decoding (`RadixArk/Qwen4-35B-A3B-Dflash2` for HF checkpoints; `unsloth/Qwen4-35B-A3B-GGUF` `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` for GGUF checkpoints):

| Format / Checkpoint | Engine & KV | Total Mem (`@32K`, incl. GPU PLE) | `pp4096` Prefill | Plain `M=1` Decode | `DFlash-2` Greedy (`T=0`) JSON / Code / Math | `DFlash-2` Sampled (`T=0.6`) JSON / Code / Math | Best Use Case on GB10 |
|---|---|---:|---:|---:|---:|---:|---|
| **GGUF `UD-IQ3_XXS`** (`+ IQ4_NL` PLE) | `.qsc` + `FP16` KV + `Q6KP` | `~30.4 GiB` | `3,563.7 tok/s` | **`72.8 tok/s`** | **`250.2 / 188.9 / 221.5 tok/s`** | **`235.2 / 164.4 / 216.1 tok/s`** | Highest single-stream `tok/s` (`3.47×` over `M=1`) & lowest memory |
| **GGUF `UD-IQ4_XS`** (`+ IQ4_NL` PLE) | `.qsc` + `FP16` KV + `Q6KP` | `~33.8 GiB` | `3,668.8 tok/s` | `69.2 tok/s` | **`230.2 / 204.5 / 171.8 tok/s`** | **`229.3 / 163.9 / 193.9 tok/s`** | Best GGUF speed/quality sweet spot (`24/24` `llama.cpp` exact) |
| **HF `NVFP4`** (`RadixArk/Qwen4-35B-A3B-NVFP4`) | Native Blackwell `FP4` + `FP8` KV | `~42.8 GiB` | **`3,843.4 tok/s`** | `63.7 tok/s` | **`224.2 / 184.5 / 85.0* tok/s`** | **`212.6 / 156.2 / 83.2* tok/s`** | Fastest cold prefill (`chunk=4096`) & `--slots 16..64` batching (`762 tok/s` @ `c=16`) |
| **GGUF `UD-Q4_K_M`** (`+ IQ4_NL` PLE) | `.qsc` + `FP16` KV + `Q8P` | `~36.1 GiB` | `3,515.0 tok/s` | `68.6 tok/s` | **`218.8 / 187.7 / 151.7 tok/s`** | **`218.6 / 170.4 / 146.1 tok/s`** | Higher-precision 4/5/6-bit dynamic mix (`256/256` JSON exact) |
| **GGUF `UD-Q6_K`** (`+ Q8_0` PLE) | `.qsc` + `FP16` KV + `Q6KP` | `~50.5 GiB` | `3,308.3 tok/s` | `66.7 tok/s` | **`186.5 / 150.9 / 151.4 tok/s`** | **`184.9 / 158.9 / 158.1 tok/s`** | Near-FP16 quality with `Q6KP` head + O(1) LPT `Q6_K` MoE |
| **GGUF `Q8_0`** (`+ Q8_0` PLE) | `.qsc` + `FP16` KV + `Q8P` | `~56.9 GiB` | `2,924.7 tok/s` | `60.5 tok/s` | **`171.8 / 166.2 / 128.9 tok/s`** | **`171.2 / 149.4 / 126.0 tok/s`** | Reference-grade 8-bit GGUF + lossless `FP16` KV (`24/24` `llama.cpp` exact) |
| **HF `FP8` (`MXFP8`)** (`Qwen/Qwen4-35B-A3B-FP8`) | Native Blackwell `MXFP8` + `FP8` KV | `~57.5 GiB` | `3,375.9 tok/s` | `57.3 tok/s` | **`156.0 / 136.7 / 72.0* tok/s`** | **`146.7 / 132.1 / 70.6* tok/s`** | Official HF `FP8` safetensors on 1 chip (`3/3` greedy & sampled exact) |

*\*Note: `perf_qwen4_cuda`'s third HF prompt is open-ended long-form `prose` (`85.0 / 72.0 tok/s`), whereas `perf_qwen4`'s third GGUF prompt is `math` derivation (`128.9–221.5 tok/s`); open-ended GGUF prose runs `75.8–95.2 tok/s` across `Q8_0`..`UD-Q4_K_M`.*

### GB10 Silicon Optimization Highlights
- **Automatic UMA 20.5B GPU PLE (`dev_ple=true` / `VramSharded`):** Uses cgroup-v2 + OS page-cache reclaimable memory (`Context::memory_for_slots()`) so reading multi-GB `.gguf` / `.safetensors` files into Linux page cache never tricks PLE admission into falling back to CPU `mmap`/`pread`, while releasing consumed `MXFP8` and PLE `mmap` pages via `MADV_DONTNEED`. Opt out anytime with `LUNATIC_NO_DEVICE_PLE=1` (HF) or `--ple-cpu` (GGUF).
- **`Q8P` & `Q6KP` 4-Bit Screened 248k-Vocab LM Head:** Cuts 675 MiB `Q8_0` `output.weight` DRAM traffic in half on `M=1` steps (`57.5 -> 60.5 tok/s` `+5.1%` on `Q8_0`, `63.6 -> 68.6 tok/s` `+7.9%` on `UD-Q4_K_M`) with `100%` bit-exact greedy argmax.
- **On-GPU `T > 0` GGUF `DFlash-2` & `MTP` Speculative Verification:** Full-vocabulary position-seeded `ink2_sample_rows_f32` keeps `DFlash-2` and `MTP` active at `temperature > 0` (`top_k = 20`, `top_p = 0.95`, or `top_k = 0`) with zero `1 MB/tok` host logits readback (`201.7 tok/s` E2E HTTP SSE at `T = 0.6` on `UD-IQ4_XS`).
- **2-Queue Integrated `shexp_stream` Overlap:** Overlaps Shared-Expert projections on GB10's second hardware compute queue inside captured CUDA Graphs (`+2.7%..+3.4%` across all HF `NVFP4` & `FP8` workloads).

---

## 3. Quick-Start Commands

### Option A — GGUF `UD-IQ4_XS` / `UD-Q4_K_M` / `UD-Q6_K` / `Q8_0` + `DFlash-2`

```bash
# Download drafter, shared Engram PLE tables, and desired trunk quantization(s)
hf download unsloth/Qwen4-35B-A3B-GGUF \
  MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf \
  --local-dir ~/models/Qwen4-35B-A3B-GGUF

# CLI greedy + T=0.6 sampled DFlash-2 benchmark & parity check
./target/release/perf_qwen4 \
  --model ~/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash ~/models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --tp 1 --ctx 32768 --gen 256 --parity --sampled

# Serve OpenAI / Anthropic / Responses / Decisions HTTP API (auto VramSharded PLE + FP16 KV up to 128K!)
./target/release/lunatic-local serve \
  ~/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --draft ~/models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --ctx 131072 --host 127.0.0.1 --port 8080
```

- **Measured Live HTTP (`UD-IQ4_XS` + `DFlash-2`, `ctx=32768`):**
  - `T = 0.0` JSON (`256` tok): **`190.2 tok/s` E2E**
  - `T = 0.6, top_k = 20, top_p = 0.95` JSON (`256` tok): **`201.7 tok/s` E2E**
  - OpenAI `"prediction"` `BurstEdit` (`531` prompt + `256` output tok): **`202.3 tok/s` E2E**
  - 2-Turn Prefix-Cached Chat (`2,004` prompt tok): **`1,076.4 ms` Turn 1 -> `498.4 ms` Turn 2 (`cached_tokens = 1,981 / 2,004`, `98.9%` hit)**

### Option B — Native HF `NVFP4` or `FP8` (`MXFP8`) + `DFlash2` (Single-User & Multi-Slot Batching)

```bash
hf download RadixArk/Qwen4-35B-A3B-NVFP4 --local-dir ~/models/Qwen4-35B-A3B-NVFP4
hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/models/Qwen4-35B-A3B-Dflash2
# Optional 8-bit HF checkpoint (fits on 1× GB10 with auto GPU PLE!):
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/models/Qwen4-35B-A3B-FP8

# Verify greedy & T=0.6 sampled parity + benchmark (auto dev_ple=true, chunk=4096)
./target/release/perf_qwen4_cuda \
  --model ~/models/Qwen4-35B-A3B-NVFP4 \
  --draft ~/models/Qwen4-35B-A3B-Dflash2 \
  --ctx 32768 --verify-parity
./target/release/perf_qwen4_cuda \
  --model ~/models/Qwen4-35B-A3B-NVFP4 \
  --draft ~/models/Qwen4-35B-A3B-Dflash2 \
  --ctx 32768 --iters 256

# 16-slot continuous batching HTTP server (762.1 tok/s JSON, 488.1 tok/s code, 489.4 tok/s T=0.6 JSON)
./target/release/lunatic-local serve ~/models/Qwen4-35B-A3B-NVFP4 \
  --draft ~/models/Qwen4-35B-A3B-Dflash2 \
  --slots 16 --ctx 4096 --host 127.0.0.1 --port 8080
```
