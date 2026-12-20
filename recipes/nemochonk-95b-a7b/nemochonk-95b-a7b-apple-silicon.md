# Recipe: `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`Mistral 5 Nano`) on Apple Silicon (`>= 96 GiB` UMA)

Run **Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`, `95.2B` total / `6.7B` active)** directly from Mistral's native consolidated checkpoint (`consolidated-00001..00004.safetensors` + `params.json` + `tekken.json`, zero conversion step) on **Apple Silicon (`>= 96 GiB` unified memory, Metal 4 / Metal 3)** using MXFP4 routed experts, MXFP8 dense projections, `fp8_ds_mla` sparse KV cache, built-in depth-3 MTP speculative decoding, and Metal 4 `RecordedCmd` graph replay.

---

## 1. Build `lunatic-local` for Apple Silicon Metal

Requires Xcode / Command Line Tools targeting macOS 15+:

```bash
DEVELOPER_DIR=/Library/Developer/CommandLineTools MACOSX_DEPLOYMENT_TARGET=15.0 \
  cargo build --release --locked --features metal \
  -p lunatic-local --bin lunatic-local --bin perf_nemochonk
```

---

## 2. Download Checkpoint (`~58.9 GiB`)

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

### Hardware Notes & Diagnostics
- Requires `>= 96 GiB` unified memory (not runnable on 64 GiB or smaller Macs).
- On M5 Max (`Apple10` / NAX), Metal 4 MPP paths in `OP 10`/`OP 12` use `SUB_M=16, SUB_N=16` and `(N, M)` cooperative tensor output coordinates; M5 hardware itself has not yet been benchmarked.
- Diagnostic env vars: `LUNATIC_NEMOCHONK_NO_RECORD=1` (disable `RecordedCmd` graph replay), `LUNATIC_NEMOCHONK_MPP=0|1` (force `simdgroup_float8x8` vs Metal 4 MPP), `LUNATIC_NEMOCHONK_PROFILE=1` (per-stage GPU timing breakdown).
