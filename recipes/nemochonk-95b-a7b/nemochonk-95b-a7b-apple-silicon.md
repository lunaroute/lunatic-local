# Recipe: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`) on Apple Silicon (`16–512 GiB` UMA)

Run **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, `95.2B` total / `6.7B` active)** on **Apple Silicon (Metal 4 / Metal 3)** in two modes:
- **GGUF + Shortcut-MoE NVMe Expert Streaming (`16–36 GiB` UMA, e.g. `16 GiB` Apple M4 Mac Mini)** or **Full-Resident GGUF `.qsc` + optional `mtp-*.gguf` (`>= 48 GiB` UMA)** across all 24 canonical `.qsc` formats (including `MXFP4`, `DMix-IQ2_XXS`, `UD-Q2_K_XL`, `UD-IQ3_XXS`). On `16 GiB` M4 (`DMix-IQ2_XXS`, `24.9 GiB` GGUF), the `2.78 GiB` trunk pins in GPU memory alongside a `~6.8 GiB` wired `ExpertSlotPool` (`~4,458–4,508` expert slots) while `token_embd.weight` stays demand-paged on host and Shortcut-MoE overlaps `[Ready Hit Experts + GDP/DSA Mixer + Shared Expert]` with async `F_NOCACHE` NVMe expert DMA (`13.5 tok/s` warm `perf_nemochonk` TG64 @ `90.7%` hit rate, `0` OS swapouts).
- **Native Consolidated Safetensors (`>= 96 GiB` UMA)** directly from Mistral's checkpoint (`consolidated-00001..00004.safetensors` + `params.json` + `tekken.json`, zero conversion step) using MXFP4 routed experts, MXFP8 dense projections, `fp8_ds_mla` sparse KV cache, built-in depth-3 MTP speculative decoding, and Metal 4 `RecordedCmd` graph replay.

---

## 1. Build `lunatic-local` for Apple Silicon Metal

Requires Xcode / Command Line Tools targeting macOS 15+:

```bash
DEVELOPER_DIR=/Library/Developer/CommandLineTools MACOSX_DEPLOYMENT_TARGET=15.0 \
  cargo build --release --locked --features metal \
  -p lunatic-local --bin lunatic-local --bin perf_nemochonk
```

---

## 2. Choose Your Checkpoint (`GGUF` for `16–96+ GiB` Macs or Native Consolidated for `>= 96 GiB` Macs)

### Option A: GGUF (`16–36 GiB` NVMe Expert Streaming & `48–128+ GiB` Full-Resident `.qsc`)

`lunatic-local` runs standard `nemochonk` GGUF quantizations across all 24 `.qsc` formats (including `MXFP4`, `DMix-IQ2_XXS`, `DMix-Q2_K`, `UD-Q2_K_XL`, `UD-IQ3_XXS`, `Q4_K_XL`, `Q8_K_XL`):
- **16–36 GiB Macs (automatic Shortcut-MoE NVMe streaming):** `lunatic-local` automatically builds a compact trunk-only `<model>.moe.qsc` (`~2.8–4.3 GiB`), keeps `token_embd.weight` (`262,144 × 3,072`) demand-paged on host (`0 GiB` wired GPU VRAM), wires the rest of the Metal working set as a GPU `ExpertSlotPool` seeded from `<model>.moe.prof`, and overlaps `[Ready Hit Experts + GDP/DSA Mixer + Shared Expert]` with async `F_NOCACHE` NVMe expert reads (`0` OS swapouts).
- **48–128+ GiB Macs (automatic full-resident `.qsc` + optional `mtp-*.gguf`):** When the full GGUF fits the Metal working set (`30.7G-DMix-Q2_K` on 48 GiB Macs, `41.4G-DMix-Q3_K_S` / `UD-IQ3_XXS` on 64 GiB Macs, `MXFP4.gguf` / `UD-Q4_K_XL` on 96+ GiB Macs), `lunatic-local` zero-copy imports all experts from `<model>.qsc`, enables full Metal 4 `RecordedCmd` replay, defaults to **`--chunk 1024`** (the Metal ceiling, ~18–21% faster prefill than `512` while NVMe streaming keeps `512`), and auto-discovers inline or sibling `mtp-*.gguf` depth-3 speculative decoding.

```bash
# Check memory & NVMe streaming fit on your Mac
./target/release/lunatic-local info /path/to/NemoChonk-Nano-95B-A7B-Preview-30.7G-DMix-Q2_K.gguf --ctx 8192 --slots 1

# Serve over HTTP (/v1/chat/completions, /v1/responses, /v1/messages, /v1/decisions, /v1/systemone)
./target/release/lunatic-local serve /path/to/NemoChonk-Nano-95B-A7B-Preview-30.7G-DMix-Q2_K.gguf \
  --host 127.0.0.1 --port 8080 --ctx 8192

# Standalone Metal 4 benchmark
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview-30.7G-DMix-Q2_K.gguf \
  --ctx 8192 --chunk 512 --n-gen 128 --runs 2 --warmup 1
```

### Option B: Native Consolidated Checkpoint (`~58.9 GiB`, `>= 96 GiB` UMA)

Ensure the checkpoint directory contains Mistral's 7 consolidated files:

```text
NemoChonk-Nano-95B-A7B-Preview/
├── consolidated-00001-of-00004.safetensors
├── consolidated-00002-of-00004.safetensors
├── consolidated-00003-of-00004.safetensors
├── consolidated-00004-of-00004.safetensors
├── consolidated.safetensors.index.json
├── params.json
└── tekken.json
```

Inspect the Metal working-set budget before serving:

```bash
./target/release/lunatic-local info /path/to/NemoChonk-Nano-95B-A7B-Preview --ctx 131072
./target/release/lunatic-local probe
```

On a **128 GiB Apple M4 Max**, `--ctx 131072` reports `53.52 GiB / 107.52 GiB GPU heap` (`weights 51.93 GiB`, `kv 0.79 GiB`, `state 0.03 GiB`, `fixed 0.78 GiB`). `info` honors `--chunk` and rejects `--slots > 1` for NemoChonk.

**Checkpoint profile validation:** the Metal loader rejects an unsupported `params.json` with a clear error instead of miscomputing: FP8 DSA KV cache requires `head_dim == 256`, MTP must be one MoE layer (`mtp.n_layers == 1`, `mtp.is_moe == true`), and `dsa.fp8_indexer` / `moe.expert_latent_rms_norm` must be enabled. `moe.shortcut_moe_pos1` and `dsa.fp8_kv_cache` are honored when disabled.

---

## 3. Start the HTTP Server

```bash
./target/release/lunatic-local serve /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --host 127.0.0.1 \
  --port 8080 \
  --ctx 131072 \
  --chunk 512
```

- **Direct non-thinking responses**: pass `"reasoning_effort": "none"`.
- **Mistral v15 `[THINK]...[/THINK]` reasoning**: pass `"reasoning_effort": "low" | "high" | "max"`.
- **Code / file edits (`BurstEdit`)**: pass `"prediction": {"type": "content", "content": "<existing file text>"}`.
- **Anthropic Messages & Decisions**: `/v1/messages` and `/v1/systemone` are supported on the same server.

---

## 4. Direct Silicon Benchmarks (`Apple M4 Max`, 128 GiB)

Directly measured on **Apple M4 Max (128 GiB UMA, macOS 27.2)** with `chunk=512`, `recorded=true`, `kv=fp8_ds_mla`, `w=mxfp4+mxfp8`:

- **Load time**: `19.60–25.29 s` (`36.08 s` on cold 64K NIAH run; `weights=51.93 GiB`, `total_alloc=52.89 GiB` @ 32K ctx, `53.51 GiB` @ 128K ctx)
- **Prefill (`--runs 3 --warmup 1`)**:
  - `pp512`: **`701.9 tok/s`** median (`729.33 / 730.62 / 729.48 ms`, **3.45×** vs `chunk=128` baseline `203.4 tok/s`)
  - `pp2048`: **`597.9 tok/s`** median (`3,425.35 / 3,426.32 / 3,425.42 ms`)
  - `pp4096`: **`535.7 tok/s`** median (`7,578.52 / 7,646.16 / 7,958.87 ms`, peak `540.5 tok/s`)
- **Decode & 256-token Greedy Parity (`--n-gen 256 --verify-parity --runs 3 --warmup 1`)**:
  - Adaptive MTP (default, `recorded=true`): **`39.9 tok/s`** median (`39.9 / 39.9 / 40.2 tok/s`, `1.74 tok/verify`, `108/197` accepted across `146` rounds, `draft=4.99 ms/rnd`, `verify=38.72 ms/rnd`, **+10.2%** over plain `M=1`)
  - Plain `M=1` (no draft): **`36.2 tok/s`** (`35.9–36.7 tok/s` across parity runs)
  - SHA-256 greedy parity across all 256 tokens: `a10b7f683ca09f961ce761552a5d49b6f99a63d321f7bbbe792304e1cd0a130e` — **100% token-exact match** across `recorded=true`, `plain M=1`, `LUNATIC_NEMOCHONK_NO_RECORD=1` (`40.9 / 36.7 tok/s`), `LUNATIC_NEMOCHONK_MPP=0` (`40.3 / 35.9 tok/s`), and `LUNATIC_NEMOCHONK_MPP=1` (`39.9 / 36.2 tok/s`, `pp512=494.4 tok/s` on non-NAX M4 Max)
- **Multi-turn Agentic Prefix Cache (`--ctx 131072 --agentic-bench 4096,16384,32768,65536 --n-gen 64`)**:
  - `4,095`: cold `7,787.3 ms` (`525.9 tok/s`) -> warm **`204.3 ms`** (`38.1×` faster, `99.7%` cached)
  - `16,354`: cold `34,731.9 ms` (`470.9 tok/s`) -> warm **`210.1 ms`** (`165.3×` faster, `99.9%` cached)
  - `32,754`: cold `74,410.4 ms` (`440.2 tok/s`) -> warm **`217.5 ms`** (`342.1×` faster, `100.0%` cached)
  - `65,513`: cold `162,631.2 ms` (`402.8 tok/s`) -> warm **`215.9 ms`** (`753.3×` faster, `100.0%` cached, `T2_DEC=41.5 tok/s`)
- **Needle-in-a-Haystack (`--ctx 131072`)**:
  - `32,768` tokens: **exact pass** (`"73918426"`, TTFT **`71.0 s`** / `71,007.2 ms`)
  - `65,536` tokens: **exact pass** (`"73918426"`, TTFT **`141.3 s`** / `141,317.9 ms`)

```bash
# 512-token prefill + 256-token MTP decode + 100% SHA-256 parity check vs plain M=1
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 32768 \
  --chunk 512 \
  --pp 512 \
  --n-gen 256 \
  --verify-parity \
  --runs 3 --warmup 1

# Multi-turn Cold vs Warm Append-Hit sweep (4K..64K)
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 131072 \
  --chunk 512 \
  --n-gen 64 \
  --agentic-bench 4096,16384,32768,65536

# 32K / 64K Needle-in-a-Haystack retrieval test
./target/release/perf_nemochonk \
  --model /path/to/NemoChonk-Nano-95B-A7B-Preview \
  --ctx 131072 \
  --chunk 512 \
  --niah 65536
```

---

## 5. Direct Silicon Benchmarks on `16 GiB` Apple M4 Mac Mini (Shortcut-MoE NVMe Streaming)

Directly measured on **Apple M4 Mac Mini (`16.0 GiB` UMA, `11.84 GiB` Metal 4 working set, internal Apple NVMe SSD, macOS 26.6.2)** at `--ctx 8192 --chunk 512` (`kv=fp8_ds_mla`, `total_alloc = 10.10 GiB`, **`0` OS swapouts** across startup + 5-endpoint live HTTP serving):

| Checkpoint (`Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF`) | Quality (`KL` / `GSM8K`) | Disk (`.gguf` + `.moe.qsc`) | Pinned Trunk + Wired Pool | Warm Load | `PP128` / `PP512` | Warm `TG64` / `TG128` (`perf_nemochonk`) | Live HTTP SSE (`serve`) | Swapouts |
|---|---|---|---|---:|---:|---:|---:|---:|
| **`26.8G-DMix-IQ2_XXS.gguf`** | `0.127` / `95.0%` | `24.92` + `2.78 GiB` | `2.78` + `6.78 GiB` (`4,444` / `14,336` slots = `31.0%`) | **`4.07 s`** | `46.6` / **`105.5 tok/s`** | **`13.5`** (`90.7%` hit) / **`11.4 tok/s`** (`84.4%` hit) | `8.0–9.8+ tok/s` | **`0`** |
| **`30.7G-DMix-Q2_K.gguf`** *(48 GB Mac tier)* | **`0.0924`** / **`96.5%`** | `28.21` + `3.35 GiB` | `3.35` + `6.21 GiB` (`3,617` / `14,336` slots = `25.2%`) | **`3.67 s`** | `35.5` / **`88.0 tok/s`** | **`11.7`** / **`10.5 tok/s`** (`81.4%` hit) | `6.2–8.5 tok/s` | **`0`** |

---

## 6. Full-Resident GGUF Benchmarks on `192 GiB` Apple M2 Ultra (Community Report, issue #239)

Reported by `@gutelius` on **Apple M2 Ultra (`Apple8`, 60-core GPU, 192 GiB UMA, macOS 26.7.4, default `iogpu.wired_limit_mb`)** with published `lunatic-local v0.7.1`, `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` `MXFP4` (`53.38 GB`) + sibling `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf` (`3.53 GB`, `info --ctx 8192 --slots 1`: `50.40 GiB` weights / `51.02 GiB` total of `161.28 GiB` working set; `metal4 nemochonk (Apple M2 Ultra) mtp-d3, kv=fp8_ds_mla, w=gguf-qsc`). Greedy, `--reasoning-effort none`, `max_tokens=256`, decode from warm repeat (single run per row except where both directions are shown; ±3% noise):

| Config | 623-tok decode | 17.7K-tok decode | 623-tok prefill | 17.7K-tok prefill |
|---|---:|---:|---:|---:|
| Defaults (`--chunk 512`, MTP depth 3) | `34.9 tok/s` | `27.3 tok/s` | `1,977 ms` | `62.5 s` |
| **`--chunk 1024`** (MTP depth 3) | `35.7 tok/s` | `26.6 tok/s` | **`1,639 ms`** | **`53.0 s`** |
| `--chunk 1024`, `--n-draft 1` | `30.7 tok/s` | `22.1 tok/s` | `1,630 ms` | `53.0 s` |
| **`--chunk 1024`, `--n-draft 2`** | **`37.2 tok/s`** | **`27.0 tok/s`** | `1,631 ms` | `53.0 s` |
| `--chunk 1024`, `--no-draft` | `26.9 tok/s` | `17.3 tok/s` | `1,564 ms` | `50.1 s` |
| `--chunk 1024`, `LUNATIC_SUFFIX=0` | `36.6 tok/s` | `26.6 tok/s` | `1,622 ms` | `52.6 s` |
| `--chunk 1024`, `--n-draft 2`, `MPP=1` *(2 dirs)* | `37.1 / 38.0 tok/s` | `27.6 / 27.3 tok/s` | `1,603 / 1,587 ms` | `52.2 / 52.1 s` |

- **Tuning takeaways on Apple8 (`M2 Ultra`):** **`--chunk 1024`** (the Metal clamp ceiling, now the default on full-resident Macs while NVMe streaming keeps `512`) speeds up prefill by **~18–21%** across both short and 17.7K prompts (`1,977 → 1,639 ms`, `62.5 → 53.0 s`); MTP depth 2 and depth 3 match within noise and lift decode **+33–58%** over `--no-draft`, while `--n-draft 1` is slower; `LUNATIC_NEMOCHONK_MPP=1` (`36.5 tok/s` / `1,623 ms`), `LUNATIC_NEMOCHONK_NO_RECORD=1` (`35.0` / `1,620 ms`), and `LUNATIC_METAL4=0` (`35.3` / `1,654 ms`) measured within noise on 623-token prompts (M2 has no NAX).
- **Correctness checks (M2 Ultra):**
  - **NIAH:** `3/3` exact pass (`"73918426"` at 25% depth) at **`8,251` (`24.3 s`), `32,713` (`97.8 s`), and `65,361` (`198.1 s`)** prompt tokens (`~330 tok/s` sustained prefill).
  - **MTP parity:** `12/12` identical greedy replies and finish reasons (seed 42, MTP depth 3 vs `--no-draft`).
  - **HumanEval+ anchor (60 problems, own harness, greedy):** `32/60` (`53.3%`, median `2.0 s`/problem).

### Hardware Notes & Diagnostics
- **16–36 GiB Macs:** Use GGUF (`26.8G-DMix-IQ2_XXS` or `30.7G-DMix-Q2_K`); `--moe-stream auto` enables Shortcut-MoE NVMe expert streaming automatically with `0` swapouts.
- **48–64 GiB Macs:** `30.7G-DMix-Q2_K` (`28.2 GiB`) fits 48 GiB Macs 100%-resident; `41.4G-DMix-Q3_K_S` / `UD-IQ3_XXS` (`~38.5 GiB`) fits 64 GiB Macs 100%-resident.
- **96+ GiB Macs:** Run either full-fidelity `MXFP4.gguf` / `UD-Q4_K_XL` (+ optional `mtp-*.gguf`) or Mistral's native consolidated safetensors directory (`>= 96 GiB` required for consolidated safetensors).
- On M5 Max (`Apple10` / NAX), Metal 4 MPP paths in `OP 10`/`OP 12` use `SUB_M=16, SUB_N=16` and `(N, M)` cooperative tensor output coordinates; M5 hardware itself has not yet been benchmarked.
- Diagnostic env vars: `LUNATIC_NEMOCHONK_NO_RECORD=1` (disable `RecordedCmd` graph replay), `LUNATIC_NEMOCHONK_MPP=0|1` (force `simdgroup_float8x8` vs Metal 4 MPP), `LUNATIC_NEMOCHONK_PROFILE=1` (per-stage GPU timing breakdown).
