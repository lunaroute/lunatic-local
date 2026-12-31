# Two-Node NVIDIA DGX Spark Cluster (`TP=2` over Dual-Rail RoCEv2 RDMA)

Verified on **`sparky1` + `sparky2`** (`2× NVIDIA DGX Spark`, `2× GB10` `sm_121a`, `256 GiB` combined unified LPDDR5x, `~467 GB/s` combined DRAM read bandwidth) linked via a **200GbE direct QSFP DAC** across dual ConnectX-7 RoCEv2 rails (`rocep1s0f1` + `roceP2p1s0f1`).

`lunatic-local` runs all 9 `TP=2`-capable CUDA LLM families across two Sparks with **zero NCCL, zero cuBLAS, and zero link-time RDMA dependencies**: `libibverbs.so.1` is loaded dynamically via `dlopen` only when `--peer` is active, registering each node's coherent GB10 UMA ring buffers directly on both ConnectX-7 rails (`cuMemHostAlloc` coherent UMA MR with automatic `mmap` + `mlock` + `cuMemHostRegister` fallback). Small decode/verify payloads (`< 32 KiB`) mirror directly into peer GPU memory on Rail 0 with zero peer-CPU hop, while large prefill payloads (`>= 32 KiB`) stripe 50/50 across both rails.

---

## 1. Hardware, Link & Verified RDMA Microbenchmarks

Measured directly between `sparky1` and `sparky2` (200GbE direct QSFP DAC, ConnectX-7 `rocep1s0f1` + `roceP2p1s0f1`, Ethernet MTU `1500` / RoCEv2 `active_mtu = 1024`, `cuMemHostAlloc` direct UMA MR):

| Benchmark | Measured Result | Notes |
|---|---:|---|
| Raw `ib_write_lat` | **`1.48 µs`** typical (`1.59 µs` p99.9) | Direct QSFP DAC RoCEv2 RC QP |
| Raw dual-rail `ib_write_bw` | **`185.2 Gbps`** (`92.58 + 92.57 Gbps`) | Aggregate across both ConnectX-7 rails |
| CUDA-Graphed `M=1` 8 KiB AllReduce | **`7.14 µs`** median (`7.08 µs` min) | Single-rail direct GPU-flag write |
| 4 MiB dual-rail AllReduce | **`17.18 GB/s`** unidir / **`34.36 GB/s`** bidir | `1.58×` over single-rail (`10.89 GB/s`) |
| `RdmaMailbox` 16 B one-way | **`2.42 µs`** | Inline RDMA per-token & speculative lockstep sync |

---

## 2. Cluster Prerequisites & Setup

### 2.1 Direct QSFP RoCEv2 Link & Networking
1. Connect `sparky1` and `sparky2` with a 200GbE QSFP DAC cable and assign static point-to-point IPv4 addresses on dedicated `/24` subnets per rail (e.g. `192.168.100.10/24` + `192.168.101.10/24` on `sparky1`, `192.168.100.11/24` + `192.168.101.11/24` on `sparky2`) so both ConnectX-7 rails expose active IPv4-mapped RoCEv2 GIDs (`rocep1s0f1` + `roceP2p1s0f1`).
2. Confirm both ports report `state: 4: ACTIVE` and `200 Gb/sec (4X HDR)`:
   ```bash
   for d in /sys/class/infiniband/*; do
     echo "$d: $(cat "$d/ports/1/state") · $(cat "$d/ports/1/rate")"
   done
   ```
3. Configure passwordless SSH from Rank 0 (`sparky1`) to Rank 1 (`sparky2`) and verify batch mode works:
   ```bash
   ssh -o BatchMode=yes sparky2 hostname
   ```
4. **Power & cooling:** Keep each DGX Spark on its own dedicated AC power brick with unobstructed intake/exhaust airflow. Sustained two-node `TP=2` prefill plus dual-rail 200GbE ConnectX-7 traffic exercises full SoC + NIC power envelopes on both nodes simultaneously; avoid under-rated power strips or stacked chassis that trap exhaust heat.

### 2.2 Build & Sync Binaries and Checkpoints
1. Build release CUDA binaries on `sparky1` (`crates/cuda/build.rs` auto-targets `sm_121a` on ARM64 Linux) and sync to the identical path on `sparky2` (or set `LUNATIC_PEER_BIN` to the remote path):
   ```bash
   cargo build --release --locked --no-default-features --features cuda \
     --bin lunatic-local --bin perf_qwen4 --bin perf_qwen35 --bin perf_flint --bin perf_glimmer

   rsync -az target/release/lunatic-local sparky2:"$PWD/target/release/lunatic-local"
   ```
2. Place model (and optional draft/PLE) checkpoints at the same filesystem path on both nodes (via shared storage or `rsync`). During the TCP handshake, Rank 1 validates `protocol_version`, `build_fingerprint` (version + `tp_comm` cubin SHA-256), and file existence before allocating any GPU memory, failing fast on drift or missing files.

### 2.3 Verify Cluster Discovery (`probe --peer`)
```bash
./target/release/lunatic-local probe --peer sparky2
./target/release/lunatic-local probe --peer sparky2 --json
```
`probe --peer sparky2` queries local + peer GB10 UMA budgets over SSH and inspects local active RoCEv2 rails, reporting `2` GPUs, `TP=1|2`, the combined `256 GiB` cluster memory budget (`min(local_budget, peer_budget)` per node), and `--peer sparky2` launch hints for models promoted to `TP=2` (such as `Qwen3.8-Flash-Next Q8_0`). Running `probe` without `--peer` on a single Spark remains unchanged (`1` GPU, `TP=1`, `128 GiB`).

---

## 3. Running Models with `--peer` and `worker`

### Option A — Auto-Launched SSH Worker (Recommended)
Run `serve` on Rank 0 (`sparky1`) with `--peer sparky2` (or `LUNATIC_PEER=sparky2`):

```bash
./target/release/lunatic-local serve \
  /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --draft /path/to/dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
  --peer sparky2 \
  --ctx 32768 --host 127.0.0.1 --port 8080
```

`--peer sparky2` automatically launches `lunatic-local worker --listen 0.0.0.0:0 --oneshot` on `sparky2` over SSH (`BatchMode=yes`), establishes the dual-rail RoCEv2 rings, and synchronously waits (up to 5 s) for the remote worker to exit on `SIGTERM` / shutdown so no 60+ GiB orphan remains resident on `sparky2`.

### Option B — Persistent Worker (`--peer host:port`)
Start the Rank 1 worker explicitly on `sparky2`:
```bash
./target/release/lunatic-local worker --listen 192.168.100.11:29500
```
Then connect from `sparky1` without SSH:
```bash
./target/release/lunatic-local serve /path/to/model.gguf \
  --peer 192.168.100.11:29500 --ctx 32768 --host 127.0.0.1 --port 8080
```

### Benchmark Harnesses
All `TP=2` CUDA benchmark runners accept `--peer <host[:port]>` (implying `--tp 2`):
```bash
./target/release/perf_qwen4 --model /path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  --dflash /path/to/dflash-Qwen4-35B-A3B-Q4_K_M.gguf --peer sparky2 --ctx 8192 --gen 128

./target/release/perf_qwen35 --model /path/to/Qwen3.6-35B-A3B-NVFP4 --peer sparky2 --ctx 8192 --iters 128
./target/release/perf_flint --model /path/to/Flint-v1.1-NVFP4.gguf --peer sparky2 --ctx 8192
./target/release/perf_glimmer --model /path/to/Muse-Glimmer-1.5-30B-NVFP4 --peer sparky2 --ctx 8192 --n-gen 128
```

### Rules, Environment Overrides & Crash Semantics
- **Flags:** `--peer` implies `--tp 2 --pp 1 --slots 1`. Explicit `--tp 1`, `--tp 4`, `--pp > 1`, `--slots > 1`, or `--cpu` are rejected immediately.
- **Environment variables:**
  - `LUNATIC_PEER=<host[:port]>` — default `--peer` for `serve`, `probe`, and `perf_*`.
  - `LUNATIC_PEER_BIN=<path>` — override the remote `lunatic-local` binary path when `sparky2` uses a different path.
  - `LUNATIC_PEER_DEVICE=<ordinal>` — CUDA device ordinal on Rank 1 (default `0`).
  - `LUNATIC_RDMA_DEVS=dev0,dev1` / `LUNATIC_RDMA_GID_IDX=N` — override automatic RoCEv2 rail or GID selection.
- **Peer crash lifecycle:** If Rank 1 dies or the TCP/RDMA link drops mid-request, `RdmaProxy` writes `u64::MAX` into `rx_flags` to unblock any spinning GPU collective within `< 50 ms`, fails the in-flight request, and `serve` exits non-zero (matching `exit_if_device_lost`) instead of wedging.

---

## 4. Proxy Mode Configuration (`lunatic-local proxy`)

`lunatic-local proxy` allows `args: ["--peer", "sparky2"]` on `TP=2`-capable LLM entries and rejects invalid combinations (`--tp 1`, `--tp 4`, `--pp > 1`, `--slots > 1`, `--cpu`, decision/audio/single-node models) during `--check` before spawning any child. Because Rank 0 synchronously reaps the remote Rank 1 worker on `SIGTERM`, pooled switches cleanly release memory on **both** Sparks before loading the replacement group.

```yaml
host: 127.0.0.1
port: 8080
default_model: qwen4-cluster
wait_timeout_s: 300

models:
  qwen4-cluster:
    name: "Qwen4-35B-A3B (2x DGX Spark RDMA TP=2)"
    path: /models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
    ctx: 32768
    args: ["--peer", "sparky2", "--draft", "/models/Qwen4-35B-A3B-GGUF/MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf"]

  flint-cluster:
    name: "Flint v1.1 NVFP4 (2x DGX Spark RDMA TP=2)"
    path: /models/Flint-v1.1-NVFP4.gguf
    ctx: 32768
    args: ["--peer", "sparky2"]

  dory2-local:
    name: "Dory 2.0 4B (single-node Spark)"
    path: /models/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf
    ctx: 32768

groups:
  qwen4:
    models: [qwen4-cluster]
    startup: eager
    exclusive_pool: spark-cluster
  flint:
    models: [flint-cluster]
    startup: lazy
    exclusive_pool: spark-cluster
  local_small:
    models: [dory2-local]
    startup: lazy
    exclusive_pool: spark-cluster
```

Validate before launching:
```bash
./target/release/lunatic-local proxy cluster.yaml --check
./target/release/lunatic-local proxy cluster.yaml
```

---

## 5. Measured Two-Spark Benchmarks & Verification Matrix

### 5.1 Live Two-Spark (`sparky1` + `sparky2`) Measured Results

| Model & Checkpoint | Config | Prefill | Plain Decode | Speculative Decode | Speedup vs 1× Spark & Parity |
|---|---|---:|---:|---:|---|
| **`Qwen4-35B-A3B-UD-IQ4_XS`** (GGUF) | `--ctx 8192` | `pp1024`: **`4,475.1 tok/s`** (vs `3,463.6`, **`1.29×`**) | `tg128`: **`119.9 tok/s`** (vs `78.5`, **`1.53×`**) | MTP: **`172.6 tok/s`** (vs `116.1`, **`1.49×`**)<br>DFlash-2 prose / math / python / JSON: **`135.5 / 299.2 / 364.3 / 381.8 tok/s`** (vs `92.2 / 180.9 / 246.1 / 246.2`, **`1.47–1.65×`**) | `24/24` `llama.cpp` parity on plain `tg128` |
| **`Qwen4-35B-A3B-NVFP4`** (HF + DFlash-2) | HTTP `serve --peer sparky2` | — | — | **`107.3 tok/s`** E2E HTTP | `/v1/systemone` `0.9998`; clean `SIGTERM` worker reap |
| **`Qwen3.5-4B-Q8_0`** (GGUF + ext MTP + DFlash) | `TP=2` `--peer sparky2` | — | — | MTP: **`134.5–143.9 tok/s`** (`1.51×` vs 1-Spark)<br>DFlash: **`250.1–341.2 tok/s`** | MTP `64/64 × 3` exact |
| **`Qwen3.6-35B-A3B-NVFP4`** (HF) | `TP=2` `--peer sparky2`, `8K` NIAH | `8K` NIAH: **`2,242.6 tok/s`** | — | MTP: **`181.6–194.2 tok/s`** (`1.60×` vs 1-Spark)<br>`8K` NIAH decode: **`175.8 tok/s`** | MTP `64/64 × 3` exact; `8K` NIAH **PASS** |
| **`Flint-v1.1-NVFP4`** (GGUF + `Flint-DFlash2`) | `TP=2` `--peer sparky2` | `pp2048`: **`6,907 tok/s`** | **`163–165 tok/s`** | `Flint-DFlash2` JSON: **`240.0 tok/s`** | `Flint-DFlash2` `128/128 × 3` exact |
| **`Muse-Glimmer-1.5-30B-NVFP4`** (HF + `DFlash-2`) | `TP=2` `--peer sparky2` | `PP2048`: **`4,131 tok/s`** | `tg128`: **`28.77 tok/s`** (vs `14.77`, **`1.95×`**) | `DFlash-2` Tree-32 `tg128`: **`97.30 tok/s`** | `16/16` & `32/32` verify exact (`63/64` at `M=64`) |

### 5.2 Model Family Coverage & Verification Honesty

All 9 `TP=2`-capable CUDA LLM families are wired into the `--peer` RDMA cluster control plane:

| Architecture / Family | `--peer` `TP=2` Status | Verification Basis |
|---|---|---|
| `qwen4` / `qwen4exp` (GGUF) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoint (`UD-IQ4_XS` + MTP + DFlash-2) |
| `Qwen4` (HF `NVFP4` / `FP8`) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoint (`NVFP4` + DFlash-2 HTTP & SystemOne) |
| `qwen35` / `qwen35moe` (GGUF & HF `NVFP4`) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoints (`Qwen3.5-4B-Q8_0` & `Qwen3.6-35B-A3B-NVFP4`) |
| `flint` (GGUF + `Flint-DFlash2`) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoint (`Flint-v1.1-NVFP4` + `Flint-DFlash2`) |
| `muse-glimmer` (HF `NVFP4` & GGUF) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoint (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`) |
| `inkling2_loop` (GGUF & HF) | Supported | Verified via dual-rail loopback RDMA `TP=2` synthetic/toy parity tests *(real checkpoint not on disk on `sparky1`; 2-node throughput unmeasured)* |
| `nemochonk` (Consolidated & GGUF) | Supported | Verified via dual-rail loopback RDMA `TP=2` synthetic/toy parity tests *(real checkpoint not on disk on `sparky1`; 2-node throughput unmeasured)* |
| `nemotron_h` / `nemotron_h_moe` (GGUF) | Supported | Verified via dual-rail loopback RDMA `TP=2` synthetic/toy parity tests *(real checkpoint not on disk on `sparky1`; 2-node throughput unmeasured)* |
| `neutrino2` (`FV51` dir + EAGLE3) | Supported | Verified via dual-rail loopback RDMA `TP=2` synthetic/toy parity tests *(real checkpoint not on disk on `sparky1`; 2-node throughput unmeasured)* |

**Single-node only (not supported with `--peer`):** `hunyuan-dense` (Hy-MT3-1.8B), `dory2` (Dory 2.0 4B), `mistral3` (Nemotron-3.5-Decision-8B), and all audio/voice models (Cohere ASR, Whisper, Nemotron ASR/Transcribe, Nemotron-3-Diarization, Qwen3-TTS, Caramel-2, SpeechBrain Voice ID).
