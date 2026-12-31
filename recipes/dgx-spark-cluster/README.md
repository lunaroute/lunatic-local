# Two-Node NVIDIA DGX Spark Cluster (`TP=2` over Dual-Rail RoCEv2 RDMA)

Verified on **`sparky1` + `sparky2`** (`2× NVIDIA DGX Spark`, `2× GB10` `sm_121a`, `256 GiB` combined unified LPDDR5x, `~467 GB/s` combined DRAM read bandwidth) linked via a **200GbE direct QSFP DAC** across dual ConnectX-7 RoCEv2 rails (`rocep1s0f1` + `roceP2p1s0f1`).

`lunatic-local` runs all 9 `TP=2`-capable CUDA LLM families across two Sparks with **zero NCCL, zero cuBLAS, and zero link-time RDMA dependencies**: `libibverbs.so.1` is loaded dynamically via `dlopen` only when `--peer` is active, registering each node's coherent GB10 UMA ring buffers directly on both ConnectX-7 rails (`cuMemHostAlloc` coherent UMA MR with automatic `mmap` + `mlock` + `cuMemHostRegister` fallback). Small decode/verify payloads (`< 32 KiB`) mirror directly into peer GPU memory on Rail 0 with zero peer-CPU hop, while large prefill payloads (`>= 32 KiB`) stripe 50/50 across both rails.

---

## 1. Hardware, Link & Verified RDMA Microbenchmarks

Measured directly between `sparky1` and `sparky2` (200GbE direct QSFP DAC, ConnectX-7 `rocep1s0f1` + `roceP2p1s0f1`, `cuMemHostAlloc` direct UMA MR):

| Benchmark | MTU 1500 (`active_mtu 1024`) | MTU 9000 (`active_mtu 4096`) | Notes |
|---|---:|---:|---|
| Raw `ib_write_lat` (2 B / 8 KiB) | `1.48 µs` (2 B, p99.9 `1.59 µs`) | **`3.45 µs`** (8 KiB, p99 `3.55 µs`) | Direct QSFP DAC RoCEv2 RC QP |
| Raw dual-rail `ib_write_bw` (64 KiB) | `185.2 Gbps` (`92.58 × 2`) | **`196.04 Gbps`** (`98.02 × 2`, **+5.9%**) | Aggregate across both ConnectX-7 rails (98% of 200GbE line rate) |
| CUDA-Graphed `M=1` 8 KiB AllReduce | **`7.14 µs`** median (`7.08 µs` min) | — | Single-rail direct GPU-flag write |
| 4 MiB dual-rail AllReduce | **`17.18 GB/s`** unidir / **`34.36 GB/s`** bidir | — | `1.58×` over single-rail (`10.89 GB/s`) |
| `RdmaMailbox` 16 B one-way | **`2.42 µs`** | — | Inline RDMA per-token & speculative lockstep sync |

---

## 2. Cluster Prerequisites & Setup

### 2.1 Direct QSFP RoCEv2 Link, Jumbo Frames (`mtu: 9000`) & Power-Drain Gotcha

1. **Plug one 200GbE QSFP DAC cable** into the same rear QSFP port on both Sparks (pull-tab facing up; e.g. right port → `enp1s0f1np1` + `enP2p1s0f1np1`). A single cable already saturates both PCIe Gen5 ×4 paths from the GB10 SoC to ConnectX-7 (`~196 Gbps` aggregate); a second cable does not double 2-node bandwidth.
2. **Assign static IPs + Jumbo Frames (`mtu: 9000`)** on both nodes so ConnectX-7 negotiates **RoCEv2 `active_mtu = 4096`** (`lunatic-local` auto-detects `active_mtu` with zero code changes, cutting packet count 4× and boosting raw wire throughput from `185.2` to `196.04 Gbps`):

   On **`sparky1`** (drop any NetworkManager auto-DHCP profiles on `enp1s0f1np1` / `enP2p1s0f1np1` first if present):
   ```bash
   sudo tee /etc/netplan/40-cx7.yaml >/dev/null <<'EOF'
   network:
     version: 2
     renderer: NetworkManager
     ethernets:
       enp1s0f1np1:
         addresses: [192.168.100.10/24]
         dhcp4: no
         mtu: 9000
       enP2p1s0f1np1:
         addresses: [192.168.101.10/24]
         dhcp4: no
         mtu: 9000
   EOF
   sudo chmod 600 /etc/netplan/40-cx7.yaml && sudo netplan apply
   ```

   On **`sparky2`** (use `.11` addresses):
   ```bash
   sudo tee /etc/netplan/40-cx7.yaml >/dev/null <<'EOF'
   network:
     version: 2
     renderer: NetworkManager
     ethernets:
       enp1s0f1np1:
         addresses: [192.168.100.11/24]
         dhcp4: no
         mtu: 9000
       enP2p1s0f1np1:
         addresses: [192.168.101.11/24]
         dhcp4: no
         mtu: 9000
   EOF
   sudo chmod 600 /etc/netplan/40-cx7.yaml && sudo netplan apply
   ```

   Add both hostnames to `/etc/hosts` on **both** nodes so `sparky1` / `sparky2` resolve directly over the 200GbE link (not Wi-Fi/Tailscale):
   ```bash
   printf '192.168.100.10 sparky1\n192.168.100.11 sparky2\n' | sudo tee -a /etc/hosts
   ```

3. **Verify `ACTIVE`, `200 Gb/sec`, and `active_mtu: 4096 (5)` on BOTH nodes:**
   ```bash
   ibdev2netdev
   ibv_devinfo -d rocep1s0f1 | grep -E 'state:|active_mtu:'
   ibv_devinfo -d roceP2p1s0f1 | grep -E 'state:|active_mtu:'
   ```
   Confirm `ping -c3 192.168.100.11 && ping -c3 192.168.101.11` pass from `sparky1`.

4. **Known DGX Spark hot-plug bug (`~13 Gbps` cap → full AC power drain fix):**
   - If you plug in the QSFP cable while the Sparks are powered on, `ethtool` reports `200000Mb/s` with zero errors, yet actual `ib_write_bw` / TCP throughput caps at **~13 Gbps per interface (~26 Gbps total)**, and a soft `reboot` often does **not** clear it.
   - **Fix:** Leave the QSFP cable plugged in, run `sudo poweroff` on **both** Sparks, **unplug both AC power cords for 60 seconds**, plug back in, and boot. Never replug the QSFP cable hot afterward.
   - **Verify full line rate (`>= 184 Gbps` aggregate, expect `~196 Gbps` at MTU 9000):**
     ```bash
     # From sparky1 (after passwordless SSH below):
     ssh sparky2 'ib_write_bw -d rocep1s0f1 -F --report_gbits -q 4 -D 5 -p 19211 >/dev/null 2>&1 & \
                  ib_write_bw -d roceP2p1s0f1 -F --report_gbits -q 4 -D 5 -p 19212 >/dev/null 2>&1 & wait' &
     sleep 1.5
     ib_write_bw -d rocep1s0f1 -F --report_gbits -q 4 -D 5 -p 19211 192.168.100.11 | grep -A1 '^ #bytes' &
     ib_write_bw -d roceP2p1s0f1 -F --report_gbits -q 4 -D 5 -p 19212 192.168.101.11 | grep -A1 '^ #bytes' &
     wait
     ```

5. **Configure bidirectional passwordless SSH** (same username on both Sparks):
   ```bash
   # On each node:
   [ -f ~/.ssh/id_ed25519 ] || ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519 -N ''
   cat ~/.ssh/id_ed25519.pub >> ~/.ssh/authorized_keys
   # On sparky1:
   ssh-copy-id -i ~/.ssh/id_ed25519.pub "$USER@192.168.100.11"
   # On sparky2:
   ssh-copy-id -i ~/.ssh/id_ed25519.pub "$USER@192.168.100.10"
   # Verify both directions:
   ssh -o BatchMode=yes sparky2 'ssh -o BatchMode=yes sparky1 hostname'
   ```

6. **Power & cooling:** Keep each DGX Spark on its own dedicated AC power brick with unobstructed intake/exhaust airflow. Sustained two-node `TP=2` prefill plus dual-rail 200GbE ConnectX-7 traffic exercises full SoC + NIC power envelopes on both nodes simultaneously; avoid under-rated power strips or stacked chassis that trap exhaust heat.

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
  - `LUNATIC_RDMA_PIN_CPU=<cpu|-1>` — `RdmaProxy` automatically pins to the last highest-frequency Cortex-X925 P-core (CPU `19` on GB10, avoiding the 2.8 GHz A725 E-cores); set `-1`/`off` to disable or pass an explicit CPU index.
  - `LUNATIC_RDMA_FP8=1` — opt-in FP8 AllReduce packing on `Tp2Comm` engines (auto-synchronized from Rank 0 to Rank 1 via `RdmaRingHandshake`). **Keep default exact BF16 (`0`) on GB10:** `tp2_push_sum_bf16` uses coalesced 16 B `uint4` writes (`pp4096 = 4,464 tok/s`), whereas `tp2_push_sum_fp8` does narrow 2 B writes into L2-bypassing `cuMemHostAlloc` memory (`pp4096 = 3,051 tok/s`, though `24/24` parity holds).
  - `LUNATIC_RDMA_DUAL_MIN_BYTES=<N>` — byte threshold for dual-rail 50/50 striping (default `32768`).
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
| **`Qwen4-35B-A3B-UD-IQ4_XS`** (GGUF) | `--ctx 8192` | `pp1024`: **`4,475.1 tok/s`** (`1.29×` vs `3,463.6`)<br>`pp4096` (MTU 9000): **`4,463.7 tok/s`** | `tg128`: **`119.9 tok/s`** (vs `78.5`, **`1.53×`**) | MTP: **`172.6 tok/s`** (vs `116.1`, **`1.49×`**)<br>DFlash-2 prose / math / python / JSON: **`135.5 / 299.2 / 364.3 / 381.8 tok/s`** (vs `92.2 / 180.9 / 246.1 / 246.2`, **`1.47–1.65×`**) | `24/24` `llama.cpp` parity on plain `tg128` |
| **`Qwen4-35B-A3B-NVFP4`** (HF + DFlash-2) | HTTP `serve --peer sparky2` | — | — | **`107.3 tok/s`** E2E HTTP | `/v1/systemone` `0.9998`; clean `SIGTERM` worker reap |
| **`Qwen3.5-4B-Q8_0`** (GGUF + ext MTP + DFlash) | `TP=2` `--peer sparky2` | — | — | MTP: **`134.5–143.9 tok/s`** (`1.51×` vs 1-Spark)<br>DFlash: **`250.1–341.2 tok/s`** | MTP `64/64 × 3` exact |
| **`Qwen3.6-35B-A3B-NVFP4`** (HF) | `TP=2` `--peer sparky2`, `8K` NIAH | `8K` NIAH: **`2,242.6 tok/s`** | — | MTP: **`181.6–194.2 tok/s`** (`1.60×` vs 1-Spark)<br>`8K` NIAH decode: **`175.8 tok/s`** | MTP `64/64 × 3` exact; `8K` NIAH **PASS** |
| **`Flint-v1.1-NVFP4`** (GGUF + `Flint-DFlash2`) | `TP=2` `--peer sparky2` | `pp2048`: **`6,907 tok/s`** | **`163–165 tok/s`** | `Flint-DFlash2` JSON: **`240.0 tok/s`** | `Flint-DFlash2` `128/128 × 3` exact |
| **`Muse-Glimmer-1.5-30B-NVFP4`** (HF + `DFlash-2`) | `TP=2` `--peer sparky2` (MTU 9000) | `PP2048`: **`4,445.5 tok/s`**<br>68-tok TTFT: **`55.3 ms`** (vs `87.3 ms`, **`1.58×`**) | `tg128`: **`28.77 tok/s`** (vs `14.77`, **`1.95×`**) | `DFlash-2` Tree-32 `tg128`: **`97.3 tok/s`** (vs `54.7`, **`1.78×`**)<br>`DFlash-2` Tree-32 `tg512`: **`146.0 tok/s`** (vs `82.1`, **`1.78×`**; `143.9` E2E) | `16/16` & `32/32` verify exact (`63/64` at `M=64`) |
| **`NemoChonk-Nano-95B-A7B-Preview`** (Consolidated MXFP4+MXFP8, `fp8_ds_mla` KV) | `TP=2` `--peer sparky2` (MTU 9000, `33.8–34.8 GiB`/Spark) | `PP4096` (`chunk=2048`): **`2,621.5 tok/s`** (`1.34×`)<br>`PP4096` (`chunk=4096`): **`2,671–2,821 tok/s`** (`1.37–1.44×`) | `tg128`: **`65.5 tok/s`** (vs `38.2`, **`1.71×`**) | Depth-3 MTP `tg128`: **`75.6 tok/s`** (vs `48.8`, **`1.55×`**; `draft=1.69 ms`, `verify=18.07 ms`) | 3/3 run-to-run SHA-256 deterministic; `34.4 GiB`/Spark @ `135K` ctx |
| **`GLM-5.3-Flash-NVFP4`** (HF NVFP4+BF16, 321B / 18B active, `DFlash-2` + lazy 24L Vision) | `TP=2` `--peer sparky2` (`~88.8 GiB`/Spark BF16 dense, or `~72 GiB`/Spark opt-in `--quant q8_0` / `LUNATIC_GLM5_DENSE_Q8=1`, loads in **`61 s`**, `--chunk 1024`, `--ctx 131072`) | `pp1024`: **`677.2 tok/s`** (`1.51 s`, `q8_0`)<br>cold `4K` agentic: **`544.0 tok/s`** (`7.53 s`)<br>warm `4K / 8K` T2 (+128): **`613.7 / 629.9 ms`** (`98.5%` cached) | `tg128` (LRU): **`17.31`** BF16 / **`22.69 tok/s`** `q8_0` | `DFlash-2` (CUDA-graphed adaptive `m ∈ 2..=8`, `T ≥ 0`): BF16 **`32.34 tok/s`** LRU; **`--quant q8_0`**: **`46.9–56.2 tok/s`** code (`104.2 ms/rnd`), **`25.8 tok/s`** prose (`84.8 ms/rnd`), **`44.2 / 48.1 tok/s`** sampled `T=0.6 / 1.0`, **`44.6–48.8 tok/s`** `4K / 8K` agentic | `8K` NIAH **PASS** (`11.27 s`); lazy 24L CUDA ViT (`6.3 s` cold, **`2.0 s` cached**, `0 MiB` idle); streaming & buffered tool calls, `/v1/responses`, `/v1/messages`, `/v1/systemone` (`0.9999`), `/v1/decisions` + clean `SIGTERM` reap |

#### `NemoChonk-Nano-95B-A7B-Preview` Long-Context Agentic Sweep (`--ctx 135168 --chunk 2048 --n-gen 128`, `34.43 GiB` VRAM / Spark)

| Context | Cold Turn 1 Prefill | Warm Append T2 (+81 tok) | Warm Branch T3 (+243 tok) | MTP Decode (`tg128`) | Speedup vs 1× Spark |
|---:|---:|---:|---:|---:|---|
| **16K** (`16,384`) | **`2,472.5 tok/s`** (`6.63 s`) | **`125.8 ms`** (`52.7×`, `99.5%` cached) | **`198.8 ms`** (`33.3×`) | **`73.2–79.1 tok/s`** | `1.30×` cold pf · `1.65×` T2 TTFT · `1.64–1.74×` dec |
| **32K** (`32,768`) | **`2,452.1 tok/s`** (`13.36 s`) | **`132.0 ms`** (`101.3×`, `99.8%` cached) | **`216.8 ms`** (`61.6×`) | **`72.6–77.3 tok/s`** | `1.28×` cold pf · `1.62×` T2 TTFT · `1.63–1.78×` dec |
| **64K** (`65,536`) | **`2,171.8 tok/s`** (`30.18 s`) | **`136.7 ms`** (`220.8×`, `99.9%` cached) | **`248.0 ms`** (`121.7×`) | **`68.7–78.8 tok/s`** | `1.24×` cold pf · `1.59×` T2 TTFT · `1.60×` dec |
| **128K** (`131,072`) | **`1,882.8 tok/s`** (`69.62 s`) | **`150.4 ms`** (`462.7×`, `99.9%` cached) | **`279.5 ms`** (`249.1×`) | **`64.9–78.9 tok/s`** | `1.18×` cold pf · `1.51×` T2 TTFT · `1.70–1.87×` dec |

### 5.2 Measured GB10 UMA Design Findings (What Was Tested and Discarded)

Three plausible optimizations were implemented and A/B-measured live on `sparky1` ↔ `sparky2` (`mtu: 9000`) and intentionally **not** enabled by default because exact-BF16 hidden-sliced `TP=2` beat all three:

1. **Zero-copy UMA `Glimmer` FP8 bulk AllReduce (`bulk_dma.dev_ptr()`):** Regressed `Muse-Glimmer-1.5-30B-NVFP4` `PP2048` by **`-16%`** (`4,429 → 3,700 tok/s`). On GB10, `cuMemHostAlloc` bypasses GPU L2 for narrow 1 B / 2 B SM reads/writes in `tpn_pack_fp8` / `tpn_bulk_sum_fp8`; Copy-Engine DMA bursts to/from L2-cached `DeviceBuffer` are ~20% faster.
2. **L2-staged Copy-Engine `HostDmaFp8` bulk RDMA prefill (`Tp2Comm`):** Regressed 4 MiB dual-rail AllReduce by **`+25.0%`** latency (`237.5 → 296.8 µs`), slowed prefill across `NemoChonk` (`-2.2%` to `-3.4%`), `Qwen4` (`-1.0%` to `-2.1%`), and `Flint` (`-1.5%`), and reduced `NemoChonk` MTP acceptance (`-10.4%`). Staging adds ~`145 µs` of LPDDR5x copy traffic on GB10's shared 233 GB/s bus, outweighing the ~`85 µs` saved on the 196 Gbps dual-rail wire. Exact 1-kernel coalesced `tp2_push_sum_bf16` stays default.
3. **Interleaved Expert Parallelism (`EP=2`, `eid % 2 == rank`, full `4096` hidden dim) on `NemoChonk-Nano-95B`:** Verified `0` spills and `12/12` synthetic `TP=1` parity, but lost to hidden-sliced `TP=2` on every metric (`PP4096` `2,794` vs `2,821 tok/s` `-1.0%`, plain `tg128` `62.7` vs `64.2 tok/s` `-2.3%`, MTP `tg128` `62.4` vs `74.8 tok/s` `-16.6%` / verify `+3.6%`). With `top_k = 10` per token, per-layer `Binomial(10, 0.5)` straggler skew averages `E[max(K, 10-K)] = 6.23` full experts on the slower Spark vs exact `5.00` full-expert equivalents under `TP=2` hidden slicing.

### 5.3 Model Family Coverage & Verification Honesty

All 10 `TP=2`-capable CUDA LLM families are wired into the `--peer` RDMA cluster control plane:

| Architecture / Family | `--peer` `TP=2` Status | Verification Basis |
|---|---|---|
| `qwen4` / `qwen4exp` (GGUF) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoint (`UD-IQ4_XS` + MTP + DFlash-2) |
| `Qwen4` (HF `NVFP4` / `FP8`) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoint (`NVFP4` + DFlash-2 HTTP & SystemOne) |
| `qwen35` / `qwen35moe` (GGUF & HF `NVFP4`) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoints (`Qwen3.5-4B-Q8_0` & `Qwen3.6-35B-A3B-NVFP4`) |
| `flint` (GGUF + `Flint-DFlash2`) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoint (`Flint-v1.1-NVFP4` + `Flint-DFlash2`) |
| `muse-glimmer` (HF `NVFP4` & GGUF) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoint (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2`) |
| `nemochonk` (Consolidated & GGUF) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real checkpoint (`NemoChonk-Nano-95B-A7B-Preview`, 4K–128K agentic sweep) |
| `glm5_next` (`GLM-5.3-Flash-NVFP4` HF dir, text-only v1) | Supported | Live 2-Spark (`sparky1` + `sparky2`) real 321B checkpoint (`~88.8 GiB`/Spark, `8K` NIAH PASS, HTTP chat/SystemOne/decisions) |
| `inkling2_loop` (GGUF & HF) | Supported | Verified via dual-rail loopback RDMA `TP=2` synthetic/toy parity tests *(2-node real checkpoint unmeasured)* |
| `nemotron_h` / `nemotron_h_moe` (GGUF) | Supported | Verified via dual-rail loopback RDMA `TP=2` synthetic/toy parity tests *(2-node real checkpoint unmeasured)* |
| `neutrino2` (`FV51` dir + EAGLE3) | Supported | Verified via dual-rail loopback RDMA `TP=2` synthetic/toy parity tests *(2-node real checkpoint unmeasured)* |

**Single-node only (not supported with `--peer`):** `hunyuan-dense` (Hy-MT3-1.8B), `dory2` (Dory 2.0 4B), `mistral3` (Nemotron-3.5-Decision-8B), and all audio/voice models (Cohere ASR, Whisper, Nemotron ASR/Transcribe, Nemotron-3-Diarization, Qwen3-TTS, Caramel-2, SpeechBrain Voice ID).
