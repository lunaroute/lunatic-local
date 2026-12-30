# Inkling-2-Mini (`inkling2_loop` + `dspark` + Vision) on AMD Strix Point (`RDNA 3.5`, Radeon 890M Vulkan)

Native Vulkan 1.3 (`Wave32`) support for **Thinking Machines Inkling-2-Mini** (`24` physical layers
looped into `48` logical visits, SWA-256 + 8 full-attention visits + short-conv + NVFP4/IQ MoE) on
AMD Ryzen AI 300 Series (Strix Point / Radeon 890M `gfx1150`) — covering `dspark` Q8_0 speculative
decoding (greedy and `T > 0` sampled), `BurstEdit` (`"prediction"`), `mmproj-F16.gguf` multimodal
vision + `/v1/systemone` `box` grounding, `30K+` long-context NIAH, `presence_penalty`, multi-slot
`--slots N` concurrent decode with per-slot SWA+conv prefix reuse (`70×` Turn-2 TTFT), and
`--kv-snapshot` / proxy `kv_cache: true` persistence (including `dspark` draft state).

---

## 1. Quick Start

```bash
# Check memory budget before serving
./lunatic-local info models/Inkling-2-Mini-UD-IQ4_XS.gguf --ctx 16384

# Single-slot interactive chat + dspark Q8_0 + vision + KV snapshot across restarts/proxy switches
./lunatic-local serve models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --host 127.0.0.1 --port 8080 --ctx 16384 \
  --draft models/dspark-Inkling-2-Mini-Q8_0.gguf \
  --mmproj models/vision-Inkling-2-Mini/mmproj-F16.gguf \
  --kv-snapshot /dev/shm/inkling.kv

# Multi-slot concurrent server (up to 8 greedy slots, per-slot SWA+conv prefix reuse)
./lunatic-local serve models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192 --slots 4 --no-draft --no-mmproj
```

> **Note:** On the first run, `lunatic-local` writes a lossless 4 KiB-aligned `Inkling-2-Mini-UD-IQ4_XS.qsc` sidecar next to the GGUF. Keep it between runs for fast startup and proxy switches.

---

## 2. Memory Budgets (`lunatic-local info`)

Measured on AMD Ryzen AI 9 HX 370 / Radeon 890M `gfx1150` (`60.43 GiB` UMA / `36.29 GiB` safe Vulkan heap):

| Configuration (`Inkling-2-Mini-UD-IQ4_XS.gguf`) | Weights | State | Estimated Total |
|---|---:|---:|---:|
| `--ctx 8192 --slots 1` | 14.18 GiB | 0.02 GiB | **15.05 GiB** |
| `--ctx 32768 --slots 1` | 14.18 GiB | 0.02 GiB | **15.80 GiB** |
| `--ctx 8192 --slots 4` *(incl. per-slot conv + SWA snapshots)* | 14.18 GiB | 1.32 GiB | **18.05 GiB** |

*(Add ~0.50 GiB for `dspark-Inkling-2-Mini-Q8_0.gguf` and ~0.64 GiB for `vision-Inkling-2-Mini/mmproj-F16.gguf`.)*

---

## 3. Verified Live Benchmarks — Radeon 890M (`RADV STRIX1`, `main @ 4b0b350`)

Loopback HTTP SSE, `--ctx 8192 --no-mmproj`, `reasoning_effort: "none"`, `128`-token prose and Python code completions after warmup:

### 3a. Plain vs `dspark` Q8_0 Speculative Decode & `BurstEdit`

| Mode | `pp620` / `pp2676` | Greedy `tg` (prose / code) | Sampled `T=0.6` (prose / code) | `BurstEdit` (`"prediction"`) | `/v1/systemone` (3 Qs) |
|---|---:|---:|---:|---:|---|
| **Plain** (`--no-draft`) | 225 / 335 t/s | 20.0 / 19.7 t/s | 19.5 / 19.2 t/s | 19.4 t/s | **2,426 ms** (`1.000`, `billing`, `2.00`) |
| **`dspark` Q8_0** (`--draft`) | 225 / 335 t/s | **21.3 / 28.9 t/s** *(code **1.47×**, 100% exact)* | 18.7 / **27.9 t/s** *(code **1.45×**)* | **77.3 t/s** *(**3.98×**)* | — |

Greedy `dspark` outputs matched `--no-draft` character-for-character on both the prose and Python code prompts.

### 3b. Vision (`mmproj-F16.gguf`) & Long-Context NIAH (`--ctx 36864`)

| Test | Input | Latency / Prefill | Decode / Output | Result |
|---|---|---:|---:|---|
| **Vision Chat** (`336×336` PNG) | Red square at `[0.60..0.89, 0.60..0.89]` on blue | **1,045 ms** e2e | *"Red, bottom-right corner."* | **PASS** |
| **Vision `/v1/systemone`** (`noul` + `box`) | Same `336×336` PNG (`TypeSafe-Danger-Zone-Images: true`) | **3,130 ms** e2e | `has_red = 1.000`, `box = [top 0.556, bottom 0.889, left 0.556, right 0.889]` | **PASS** |
| **15K NIAH** (`15,113` tok) | Needle `MAPLE-7942` at 50% depth | **380 t/s** (`TTFT 39.80 s`) | **19.9 t/s** | **PASS** (`MAPLE-7942`) |
| **30K NIAH** (`30,170` tok) | Needle `CEDAR-5183` at 50% depth | **379 t/s** (`TTFT 79.62 s`) | **17.6 t/s** | **PASS** (`CEDAR-5183`) |

---

## 4. Multi-Slot Concurrency (`--slots 4`), Per-Slot Prefix Reuse & KV Snapshots

### 4a. Concurrent Decode Scaling (`--slots 4 --no-draft --ctx 4096`, `128`-token distinct prompts)

| Concurrency | Wall Time | Total Tokens | Aggregate E2E | Scaling |
|---:|---:|---:|---:|---:|
| `C = 1` | 6.70 s | 121 | 18.1 tok/s | 1.00× |
| `C = 2` | 8.40 s | 223 | **26.5 tok/s** | **1.46×** |
| `C = 4` | 12.27 s | 479 | **39.0 tok/s** | **2.15×** |

### 4b. Per-Slot Batched Prefix Reuse & Truthful `cached_tokens` (`--slots 4 --ctx 8192`)

Each batched slot retains a frozen GPU-resident conv + SWA-ring snapshot (~15.5 MiB/slot, split before a trailing `<|message_model|>` so `reasoning_effort: "none"` Turn 2 strictly extends the cached prefix; `LUNATIC_NO_BATCH_PREFIX=1` opts out) with `batched_slot_hint` routing:

- **Two interleaved ~4.5K-token conversations** (Turn-2 submission order reversed B/A):
  - Turn 2 (`C = 2`): **`41,133 ms → 587 ms` (`70.1×`)**, byte-identical outputs.
  - Turn 3 (`C = 1` solo): **`20,844 ms → 525 ms` (`39.7×`)**.
- **HTTP accounting:** warm batched turns report exact `usage.prompt_tokens_details.cached_tokens`, `x-lunatic-prefix-hit`, and `x-lunatic-prefix-reason: prefix-hit` (cold misses report `disabled` / `0`).

### 4c. KV Snapshots Across Restarts & Proxy Switches (`--kv-snapshot` / `kv_cache: true`)

`InklingGpu` persists snapshots atomically (`INKS` v1) in both `--slots 1` mode (writing up to 2 host-resident `InklingPrefixEntry` entries including `DsparkGpu` draft state straight from RAM with zero GPU copies) and `--slots > 1` batched mode:

| Mode (`Inkling-2-Mini-UD-IQ4_XS`, `/dev/shm`) | Snapshot Size | Dump | Restore | Turn-2 Result |
|---|---:|---:|---:|---|
| Proxy `--slots 1` + `dspark` (`2,831` tok, `2` entries) | 1,497 MiB | **206.1 ms** | **506.3 ms** | `cached 2,831 / 2,856` (`prefix-hit`, `dspark` active) |
| Standalone `--slots 4` (2 convs, `5,942` tok) | 833.0 MiB | **219.5 ms** | **223.1 ms** | Both reversed convs hit `prefix-hit` (`3,111/3,131` & `2,831/2,851`) |

See [`recipes/proxy/amd-rdna35-64gb.yaml`](../proxy/amd-rdna35-64gb.yaml) for a verified Strix Point proxy configuration running `inkling` (`dspark` + `mmproj` + `kv_cache: true`) alongside `qwen4`, `qwen36`, `glimmer`, `dory2`, and always-resident CPU TinyASR + Vulkan diarization.

---

## 5. Verification Tests

```bash
# Real-checkpoint batched prefix reuse + SWA wrap (270 steps past 256-entry ring) exact parity
INKLING_GGUF=$PWD/models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  cargo test --release --locked --features vulkan -p model --test inkling_gpu \
  inkling_gpu_batched_slot_prefix_reuse_and_hint -- --ignored --nocapture

# DSpark parity check
./target/release/perf_inkling --model models/Inkling-2-Mini-UD-IQ4_XS.gguf \
  --ctx 8192 --draft models/dspark-Inkling-2-Mini-Q8_0.gguf --n-draft 3 --verify-parity
```
