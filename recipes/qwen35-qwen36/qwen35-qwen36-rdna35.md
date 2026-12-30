# Qwen 3.5 / 3.6 / 3.8 (Dense + MoE + NVFP4 + Vision) on AMD Strix Point (`RDNA 3.5`, Radeon 890M Vulkan)

Native Vulkan 1.3 (`Wave32`, `16×16×16` FP16/INT8 Cooperative Matrix) support for **Qwen 3.5**
(`4B / 9B` dense `qwen35`), **Qwen 3.6** (`35B-A3B` MoE `qwen35moe`), and **Qwen 3.8**
(`27B` dense `qwen35`) on AMD Ryzen AI 300 Series (Strix Point / Radeon 890M `gfx1150`) — covering
GGUF K/IQ quants, dense and MoE `NVFP4` GGUFs (with `.scale` companions), inline/external `MTP`,
`BurstEdit` (`"prediction"`), `qwen3vl` vision (`mmproj-F16.gguf`), `/v1/systemone` & `/v1/decisions`
(including `box` bounding-box grounding), `presence_penalty`, multi-slot `--slots N` concurrent
decode with per-slot prefix reuse, and `--kv-snapshot` / proxy `kv_cache: true` persistence.

---

## 1. Quick Start

```bash
# Check memory budget before serving (auto-discovers sibling mmproj & external mtp-*.gguf)
./lunatic-local info models/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf --ctx 32768

# Single-slot interactive chat + vision + KV snapshot across restarts/proxy switches
./lunatic-local serve models/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
  --host 127.0.0.1 --port 8080 --ctx 32768 --kv-snapshot /dev/shm/qwen36.kv

# Multi-slot concurrent server (up to 8 greedy slots, per-slot prefix reuse + truthful cached_tokens)
./lunatic-local serve models/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
  --host 127.0.0.1 --port 8080 --ctx 32768 --slots 4 --no-draft

# Dense 27B with inline MTP enabled (`--n-draft 1` gives 1.67x greedy decode on Radeon 890M)
./lunatic-local serve models/Qwen3.8-27B/Qwen3.8-27B-UD-IQ4_XS.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --n-draft 1
```

> **Note:** On the first run, `lunatic-local` writes a lossless 4 KiB-aligned `<model>.qsc` sidecar next to the `.gguf` file. Keep `<model>.qsc` between runs for fast startup. Dense models with >= 48 recurrent layers (`Qwen3.8-27B`) automatically keep Gated DeltaNet state in FP32 for long-context stability (`QWEN35_GDN_F32=0` opts out). HF `NVFP4` safetensors directories remain CUDA-only; use GGUF `NVFP4` on Vulkan.

---

## 2. Verified Live Benchmarks — AMD Ryzen AI 9 HX 370 / Radeon 890M (`60.43 GiB` UMA)

Hardware: AMD Ryzen AI 9 HX 370 / Radeon 890M `gfx1150` (16 CU, ~80.5 GB/s raw DRAM read, RADV STRIX1, 60.43 GiB UMA / 36.29 GiB safe Vulkan heap, Linux kernel 7.3.10). Measured via loopback HTTP SSE (`--ctx 8192 --no-mmproj`, `reasoning_effort: "none"`, `128`-token prose/code completions, warm `.qsc` sidecar, `main @ fd8baed`).

### 2a. Dense & MoE Core Matrix (K/IQ + Dense & MoE `NVFP4`)

| Checkpoint (`arch`) | `info` @ 8K (weights / total) | `pp580` | `pp2775` | Greedy `tg128` | Sampled `T=0.6` | `BurstEdit` (`"prediction"`) | `/v1/systemone` (3 Qs: `noul`, `choice`, `score`) |
|---|---:|---:|---:|---:|---:|---:|---|
| **Qwen3.5-4B** `Q4_K_M` (plain) | 2.54 / 3.32 GiB | 712 t/s | 810 t/s | 28.8 t/s | 27.3 t/s | **83.8 t/s** | **350 ms** (`0.995`, `billing`, `1.99`) |
| **Qwen3.5-4B-MTP** `Q4_K_M` (inline MTP) | 2.72 / 3.53 GiB | — | — | **48.4 t/s** *(code, 1.68×)* | 27.3 t/s | — | — |
| **Qwen3.5-4B-MTP** `NVFP4` (inline MTP) | 2.51 / 3.32 GiB | 713 t/s | 791 t/s | **43.5 t/s** *(1.51×)* | 28.8 t/s | **106.9 t/s** | **360 ms** (`0.999`, `billing`, `1.99`) |
| **Qwen3.5-9B** `IQ4_XS` (plain) | 4.80 / 5.58 GiB | 261 t/s | 365 t/s | 17.6 t/s | 16.7 t/s | 17.6 t/s | **1,137 ms** (`0.997`, `billing`, `1.98`) |
| **Qwen3.5-9B-MTP** `NVFP4` (inline MTP) | 5.21 / 6.01 GiB | 210 t/s | 339 t/s | **24.9 t/s** *(1.58×)* | 15.8 t/s | **29.8 t/s** | **1,160 ms** (`0.993`, `billing`, `1.99`) |
| **Qwen3.8-27B** `UD-IQ4_XS` (plain / `--n-draft 1` MTP) | 13.53 / 14.68 GiB | 92 t/s | 123 t/s | 5.7 / **9.5 t/s** *(code, 1.67×)* | 5.8 t/s | 5.8 t/s | **2,701 ms** (`0.998`, `billing`, `2.00`) |
| **Qwen3.8-27B** `NVFP4` (mixed `F8_E4M3` + `NVFP4`, `.scale`) | 17.66 / 18.78 GiB | 83 t/s | 114 t/s | 4.4 t/s | 4.4 t/s | 4.4 t/s | **3,562 ms** (`0.997`, `billing`, `1.99`) |
| **Qwen3.6-35B-A3B** `UD-IQ4_XS` (`qwen35moe`) | 16.50 / 17.20 GiB | 528 t/s | **683 t/s** | **29.0 t/s** | **28.1 t/s** | **46.7 t/s** | **812 ms** (`1.000`, `billing`, `1.99`) |
| **Qwen3.6-35B-A3B** `NVFP4` (`qwen35moe`, 280 `.scale`) | 20.94 / 21.64 GiB | 437 t/s | 550 t/s | 15.2 t/s *(BF16 attn/head)* | 15.2 t/s | 15.2 t/s | **982 ms** (`1.000`, `billing`, `1.99`) |

### 2b. MTP vs Wave32 DFlash on Radeon 890M

On a 16-CU RDNA 3.5 APU, **inline/external MTP (`--n-draft 1`, `M=2` verify)** is the best general-purpose speculative choice for greedy prose and code (`1.51×–1.68×` speedup across 4B/9B/27B). Wave32 **DFlash (`--draft`)** runs cleanly on dense `qwen35` models and boosts `BurstEdit` (`"prediction"`) substantially, but on unconstrained prose/code its `M=8/16` verify pass costs roughly the same as the tokens accepted:

| Model + Wave32 DFlash Drafter | Plain `tg0` | DFlash `tg0` (prose / code) | DFlash `T=0.6` (prose / code) | Plain → DFlash `BurstEdit` |
|---|---:|---:|---:|---:|
| **Qwen3.5-4B** `Q4_K_M` + `qwen35-4b-dflash-Q4_0` | 28.8 t/s | 28.3 / 28.5 t/s | 26.7 / 27.0 t/s | 83.8 → **92.3 t/s** |
| **Qwen3.5-9B** `IQ4_XS` + `Qwen3.5-9B-DFlash.Q8_0` | 17.6 t/s | 16.7 / 16.8 t/s | 15.8 / 16.0 t/s | 17.6 → **26.2 t/s** (`1.49×`) |
| **Qwen3.8-27B** `UD-IQ4_XS` + `Qwen3.8-27B-DFlash-bootstrap-Q8_0` | 5.7 t/s | 5.5 / 5.6 t/s | 5.4 / 5.6 t/s | 5.8 → **11.3 t/s** (`1.95×`) |

---

## 3. Long Context (`32K` NIAH) & Vision (`mmproj-F16.gguf`)

Measured on **`Qwen3.6-35B-A3B-UD-IQ4_XS`** (`--ctx 36864 --no-draft`, auto-discovered sibling `mmproj-F16.gguf`):

| Test | Input | Latency / Prefill | Decode / Output | Result |
|---|---|---:|---:|---|
| **16K NIAH** (`16,044` tok) | Needle `ALPHA-7942` at 50% depth | **578 t/s** (`TTFT 27.75 s`) | **25.0 t/s** | **PASS** (`ALPHA-7942`) |
| **32K NIAH** (`32,046` tok) | Needle `OMEGA-5183` at 50% depth | **466 t/s** (`TTFT 68.82 s`) | **21.8 t/s** | **PASS** (`OMEGA-5183`) |
| **Vision Chat** (`336×336` PNG) | Red square at `[0.60..0.89, 0.60..0.89]` on blue | **1,074 ms** e2e | *"The square is red and it is in the bottom right corner."* | **PASS** |
| **Vision `/v1/systemone`** (`noul` + `box`) | Same `336×336` PNG (`TypeSafe-Danger-Zone-Images: true`) | **2,312 ms** e2e | `has_red = 0.9995`, `box = [top 0.625, bottom 0.875, left 0.625, right 0.875]` | **PASS** |

---

## 4. Multi-Slot Concurrency (`--slots 4`), Per-Slot Prefix Reuse & KV Snapshots

### 4a. Concurrent Decode Scaling (`--slots 4 --no-draft --ctx 4096`, `128` output tokens, distinct prompts)

| Model | `C = 1` E2E | `C = 2` E2E | `C = 4` E2E | Scaling |
|---|---:|---:|---:|---:|
| **Qwen3.6-35B-A3B** `UD-IQ4_XS` | 26.0 tok/s | **40.4 tok/s** | **59.3 tok/s** | **2.28×** |
| **Qwen3.6-35B-A3B** `NVFP4` | 14.7 tok/s | **25.4 tok/s** | **39.6 tok/s** | **2.70×** |

### 4b. Per-Slot Batched Prefix Reuse & Truthful `cached_tokens` (`--slots 4 --ctx 8192`)

Each batched slot retains a frozen post-prefill GDN + conv snapshot (split before a trailing `<think>` token so ChatML `reasoning_effort: "none"` Turn-2 requests strictly extend it; `LUNATIC_NO_BATCH_PREFIX=1` opts out) and routes returning conversations back via `batched_slot_hint`:

- **Two interleaved ~5.2K–5.4K-token conversations** (`Qwen3.6-35B-A3B-UD-IQ4_XS`, Turn-2 order reversed B/A):
  - Turn 2 (`C = 2`): **`16,359 ms → 858 ms` (`19.1×`)**, byte-identical outputs.
  - Turn 3 (`C = 1` solo): **`8,378 ms → 478 ms` (`17.5×`)**.
- **HTTP accounting:** warm batched turns report exact `usage.prompt_tokens_details.cached_tokens`, `x-lunatic-prefix-hit`, `x-lunatic-prefix-reason: prefix-hit`, and Anthropic `usage.cache_read_input_tokens` / uncached `input_tokens` (cold turns report `disabled` / `0`).

### 4c. KV Snapshots Across Restarts & Proxy Switches (`--kv-snapshot` / `kv_cache: true`)

Both `--slots 1` banked mode (`Q35HistoryBank` + up to 4 anchors) and `--slots > 1` batched mode (`Q35BatchSlotSnap` + per-slot KV regions) persist to `/dev/shm` (`tmpfs`) via atomic `<path>.tmp → <path>` rename (`Q35S` v1):

| Mode (`Qwen3.6-35B-A3B-UD-IQ4_XS`, `/dev/shm`) | Snapshot Size | Dump | Restore | Turn-2 Result |
|---|---:|---:|---:|---|
| Standalone `--slots 1` (`2,749` tok, 4 anchors) | 159.8 MiB | **45.4 ms** | **54.8 ms** | `4.12 s → 0.55 s` (`cached 2,743 / 2,768`, `prefix-hit`) |
| Proxy `--slots 4` (`qwen36 → dory2 → qwen36`, 2 convs, `5,428` tok) | 122.0 MiB | **43.7 ms** | **40.1 ms** | Both reversed convs hit `prefix-hit` (`2,743 / 2,765` & `2,685 / 2,707`) |

See [`recipes/proxy/amd-rdna35-64gb.yaml`](../proxy/amd-rdna35-64gb.yaml) for a ready-to-run Strix Point proxy config pairing `qwen36` (`--slots 4`, `kv_cache: true`) with `qwen4`, `glimmer`, `inkling`, `dory2`, and always-resident CPU TinyASR + Vulkan diarization.

---

## 5. Sampling (`presence_penalty`) & Verification Tests

OpenAI `presence_penalty` (`-2.0..=2.0`, default `0.0`) is supported across `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages` (non-zero values route cleanly to exact `M=1` full-logits sampling; `0.0` keeps all speculative and batched fast paths untouched).

```bash
# Synthetic GPU-vs-CPU parity: MoE NVFP4 scales, batched prefix reuse, and banked + batched KV snapshots
cargo test --release --locked --features vulkan -p model --test moe_nvfp4_vk -- --test-threads=1 --nocapture

# Real-checkpoint 3-slot multislot parity
LUNATIC_TEST_MODEL=$PWD/models/Qwen3.6-35B-A3B/Qwen3.6-35B-A3B-UD-IQ4_XS.gguf \
  cargo test --release --locked --features vulkan -p model --test qwen35_multislot -- --ignored --nocapture
```
