# Design: Two-Node DGX Spark Cluster (`TP=2` over Dual-Rail RoCEv2 RDMA)

**Date:** 2026-12-30  
**Status:** Draft (pending review)  
**Hardware target:** 2× NVIDIA DGX Spark (`GB10`, `sm_121a`, 128 GiB unified LPDDR5x each = 256 GiB combined, ~467 GB/s combined memory bandwidth) linked directly by a 200GbE QSFP cable (dual ConnectX-7 PCIe Gen5 ×4 interfaces per node: `rocep1s0f1` / `enp1s0f1np1` and `roceP2p1s0f1` / `enP2p1s0f1np1`).

---

## 1. Intent & Why

A single DGX Spark has 128 GiB of unified memory and a ~233.5 GB/s memory bus. Connecting two Sparks with the direct 200GbE QSFP cable gives us **256 GiB of unified memory** and **~467 GB/s of combined memory bandwidth** — enough to both accelerate existing 30B–122B models (`~1.7–1.9×` decode and prefill) and unlock 200B+ models that do not fit on one Spark.

Measured point-to-point RDMA performance on the target cluster (`sparky1` ↔ `sparky2`):
- **Latency (`ib_write_lat`):** `1.48 µs` typical (`1.59 µs` p99.9)
- **Bandwidth (`ib_write_bw`, dual-rail):** `92.58 + 92.57 = 185.2 Gbps` (`~23.1 GB/s`) aggregate

Every `TP=2`-capable CUDA LLM engine in `lunatic-local` already runs zero-NCCL tensor parallelism over coherent host-mapped ring buffers (`HostMappedBuffer`) and fused CUDA-Graph-capturable collectives. On GB10 unified memory, those same ring buffers can be registered directly with `libibverbs` (`dlopen`, zero new build/link dependencies), enabling all existing `TP=2` LLM engines to span two DGX Sparks with minimal code and without sacrificing CUDA Graphs or fused kernels.

---

## 2. Goals, Non-Goals, and Anti-Goals

### Goals
1. Run all **9 supported `TP=2`-capable CUDA LLM families** across two connected DGX Sparks via a single `--peer <host>` flag on `serve` and `perf_*`:
   - `Qwen4` GGUF (`qwen4` / `qwen4exp`)
   - `Qwen4` HF (`NVFP4` / `FP8`)
   - `Qwen3.5 / 3.6 / 3.8` (`qwen35`, `qwen35moe`, GGUF + HF `NVFP4`, including `Qwen3.5-122B-A10B`)
   - `Flint v1.1` (`flint`)
   - `Inkling-2-Mini` (`inkling2_loop`, GGUF + HF)
   - `NemoChonk-Nano-95B` (`nemochonk`, consolidated HF + GGUF)
   - `Muse Glimmer 1.5` (`muse-glimmer`, HF `NVFP4` + GGUF)
   - `Nemotron 3 / 3.5 Hybrid` (`nemotron_h`, `nemotron_h_moe` — Nano-4B, Lightning-30B, Super-120B)
   - `Neutrino-2` (`neutrino2`)
2. Preserve **zero NCCL / zero cuBLAS / zero compile-time RDMA link dependencies** (`dlopen("libibverbs.so.1")` at runtime, matching `libcuda.so.1`).
3. Preserve **CUDA Graphs** and **fused `tp_comm.cu` / `glimmer_q4k_ops.cu` kernels** on decode and speculative verify (`MTP`, `DFlash` / `DFlash-2`, `BurstEdit`), with `< 5 µs` small-message AllReduce overhead and dual-rail (`~185 Gbps`) bulk prefill transfers.
4. Keep single-node `TP=1` and single-host multi-GPU `TP=2/4` (`PeerBarPush`, `HostMappedPush`) **bit-identical and zero-overhead**.
5. Single-command operator UX from `sparky1` (auto-launching and cleanly reaping the worker on `sparky2` over passwordless SSH), with an explicit manual `lunatic-local worker` mode for containers/debugging.
6. Update `catalog` and `probe` so `nvidia-dgx-spark` advertises 2-node `TP=2` (256 GiB UMA) accurately.

### Non-Goals
- **Small `TP=1`-only LLMs** (`hunyuan-dense` Hy-MT3-1.8B, `dory2` Dory-2-4B, `mistral3` Nemotron-Decision-8B): all are `< 9 GiB` and stay single-node.
- **Audio / Voice models** (ASR, TTS, diarization, Voice ID): stay single-node.
- **3+ node clusters or switched topologies** (`TP > 2` across hosts, `PP` across hosts): out of scope for this milestone; keep the transport structs clean enough that N-node can be added later without redesigning, but do not build N-node machinery now.
- **Automatic model file sync / NFS**: model files (and `.qsc` sidecars) are assumed present at the same path on both Sparks' local NVMes (with a clear startup error if missing on the peer).
- **Multi-slot batched serving (`--slots > 1`) across 2 nodes**: existing `TP=2` CUDA engines are single-slot (`--slots 1`), and multi-node `TP=2` keeps that constraint.
- **New `TP=2` multimodal vision engines**: 2-node `TP=2` preserves multimodal vision on every engine that already supports `TP=2` vision today (GGUF `Qwen4`, GGUF `Qwen3.5`, `Inkling`, `TpNGlimmer` `Q4_K`/`Q8_0`), and keeps `GlimmerCuda` NVFP4/HF, HF `Qwen3.5`, and HF `Qwen4` text-only on `TP=2` (matching existing single-host `TP=2` behavior).
- **In-place hot worker reconnect / self-healing inside `serve`**: on a lost peer or worker crash, Rank 0 aborts the in-flight request cleanly and exits non-zero (matching `exit_if_device_lost` in `crates/serve/src/lib.rs`) so an external supervisor (`systemd` or `proxy`) restarts the pair cleanly.

### Anti-Goals (Failure Modes to Avoid)
- Adding NCCL or linking `-libverbs` at build time (would break portable Linux release binaries on hosts without RDMA libraries).
- Dropping CUDA Graphs or introducing CPU-GPU `cuStreamSynchronize` barriers on every layer during decode.
- Leaving a rank-1 GPU spinning forever in a `tp2_push_sum_bf16` acquire loop if the HTTP client cancels or rank 0 exits.
- Introducing `ptxas` register spills on `sm_121a` (invariant: `0` stack spills across all `crates/cuda/cu/*.cu`).

---

## 3. Approaches Considered

| Approach | Summary | Tradeoffs | Verdict |
|---|---|---|---|
| **A. Native zero-NCCL Dual-Rail RDMA (`TP=2`) + TCP Worker** | `dlopen("libibverbs.so.1")` registers coherent UMA ring buffers; a pinned CPU proxy mirrors ring writes over both ConnectX-7 rails (`rocep1s0f1` + `roceP2p1s0f1`). Existing `tp_comm.cu` / `glimmer_q4k_ops.cu` kernels and CUDA Graphs run unchanged with a 1-word descriptor in the unused 128B flag cacheline. TCP control RPC replaces in-process `mpsc` to rank 1. | ~2.5–4 µs decode AllReduce, ~23 GB/s dual-rail prefill, doubles both memory (256 GiB) and bandwidth (~1.7–1.9× tok/s), reuses all 9 `TP=2` engines, zero NCCL. Requires a Step-0 spike confirming `ibv_reg_mr` on GB10 UMA pages and wiring TCP RPC + RDMA mailbox for speculative sync. | **Chosen** |
| **B. `libnccl.so` + Multi-Node Worker** | Install NCCL on both Sparks, `dlopen("libnccl.so")`, replace ring collectives with NCCL calls. | Violates zero-NCCL design, loses fused AllReduce+RMSNorm+Q8 and in-graph vocab kernels, achieves roughly half raw RDMA bandwidth on DGX Spark (~10 GB/s vs ~23 GB/s), and still needs the same worker/control plane. | Rejected |
| **C. Pipeline Parallelism (`PP=2`) over TCP** | Split layers across nodes, send activations once per forward pass over TCP. | Zero decode speedup (only one 233 GB/s bus active at a time), and only `Qwen4` GGUF implements `PP` today — the other 8 families would need full PP rewrites. | Rejected |

---

## 4. Architecture & Design

### 4.1 High-Level Topology

```
sparky1 (Rank 0 — HTTP server / CLI)                  sparky2 (Rank 1 — worker process)
┌─────────────────────────────────────┐               ┌─────────────────────────────────────┐
│ lunatic-local serve <model>         │   TCP ctrl    │ lunatic-local worker                │
│   --peer sparky2 [--tp 2]           │◄─────────────►│   (auto-launched via SSH or manual) │
│                                     │  (192.168.100)│                                     │
│  Engine Rank 0 (GB10, CUDA Graphs)  │               │  Engine Rank 1 (GB10, CUDA Graphs)  │
│   ├── TX ring (UMA + MR) ───────────┼──┐         ┌──┼──► RX ring (UMA + MR)               │
│   ├── RX ring (UMA + MR) ◄──────────┼──┼─┐     ┌─┼──┼─── TX ring (UMA + MR)               │
│   └── RdmaProxy thread (2 rails) ───┼──┴─┼─────┼─┴──┼─── RdmaProxy thread (2 rails)       │
│       ├── Rail 0: rocep1s0f1 (100G) │◄───┴─────┴───►│       ├── Rail 0: rocep1s0f1 (100G) │
│       └── Rail 1: roceP2p1s0f1(100G)│◄─────────────►│       └── Rail 1: roceP2p1s0f1(100G)│
│   └── RdmaMailbox (4 KiB, Rail 0) ──┼──────────────►│   └── RdmaMailbox (lockstep sync)   │
└─────────────────────────────────────┘               └─────────────────────────────────────┘
```

### 4.2 Zero-NCCL RDMA Runtime (`crates/cuda/src/rdma.rs`)

- **Dynamic loading:** `dlopen("libibverbs.so.1")` with `RTLD_NOW | RTLD_LOCAL` (same pattern as `libcuda.so.1` in `runtime.rs`). Missing library returns a clear error only when `--peer` / RDMA is requested; single-node paths never touch it.
- **Rail discovery:** Enumerate `ibv_get_device_list`, select active Ethernet/RoCE ports (`IBV_PORT_ACTIVE`, `IBV_LINK_LAYER_ETHERNET`) whose bound netdev has a configured IPv4 address matching the peer subnet (or explicitly listed via `LUNATIC_RDMA_DEVS=rocep1s0f1,roceP2p1s0f1`). Automatically select the RoCEv2 GID index (`sysfs /sys/class/infiniband/<dev>/ports/1/gid_attrs/types/<idx> == "RoCE v2"` matching the interface's IPv4 address; override with `LUNATIC_RDMA_GID_IDX`). Works with 2 rails (full 185 Gbps) or gracefully degrades to 1 rail if only one interface is configured.
- **UMA Memory Registration (`RdmaHostBuffer` — Step-0 verification invariant):**
  - On GB10 UMA, GPU-visible coherent host memory must be registered with `ibv_reg_mr(pd, ptr, len, LOCAL_WRITE | REMOTE_WRITE | REMOTE_READ)`.
  - **Primary path:** `HostMappedBuffer::alloc_zeroed` (`cuMemHostAlloc` with `DEVICEMAP | PORTABLE`, **never** `WRITECOMBINED`) -> `ibv_reg_mr`.
  - **Fallback path (if the GB10 kernel rejects `cuMemHostAlloc` pages for DMA-MR):** `mmap(MAP_ANONYMOUS | MAP_PRIVATE | MAP_POPULATE)` (2 MiB aligned when `>= 2 MiB`) + `mlock` + `cuMemHostRegister(DEVICEMAP | PORTABLE)` + `cuMemHostGetDevicePointer_v2` + `ibv_reg_mr`.
  - Step 0 of implementation validates which path succeeds and locks it into `RdmaHostBuffer` with a unit test on `sparky1`.
- **QP Bring-Up:** Per rail, create `PD`, `CQ` (depth 256), and `RC QP` (`max_send_wr = 128`, `max_recv_wr = 16`, `max_inline_data = 256`). Exchange `(qpn, psn, gid, active_mtu, mr_vaddr, mr_rkey)` over the TCP control socket and transition `RESET -> INIT -> RTR -> RTS` (matching the smaller `active_mtu` of both endpoints, `sl = 0`, `min_rnr_timer = 12`, `retry_cnt = 7`, `rnr_retry = 7`, `timeout = 14`).

### 4.3 In-Graph GPU Ring Protocol & Dual-Rail Proxy (`crates/cuda/src/rdma_proxy.rs`)

Across the entire codebase, **only 4 `.cu` files** perform cross-GPU synchronization (`tp_comm.cu`, `glimmer_q4k_ops.cu`, `nemochonk_ops.cu`, `neutrino_ops.cu`). Every one of them already uses 128-byte cacheline-aligned flag slots (`16 × uint64_t` per slot, where only word `[0]` stores `seq`).

#### Flag-Slot Descriptor Convention
Immediately before the existing system-scope release store `st.release.sys(&rem_flag[0], seq)`, each TP=2 kernel writes a single 64-bit descriptor to `rem_flag[1]` (same cacheline, ordinary store ordered before the release store):

```c
// rem_flag[1] layout:
//   bits [63:56] = region_id (0 = inbox, 1 = pkt, 2 = bulk_inbox, 3 = flag_only)
//   bits [55:32] = byte_offset within slot (24 bits, up to 16 MiB — 0 for all standard ops)
//   bits [31:0]  = byte_len (exact bytes to mirror to peer)
rem_flag[1] = ((uint64_t)region_id << 56) | ((uint64_t)byte_off << 32) | (uint64_t)byte_len;
```

Exact `(region_id, byte_len)` per kernel family:
| File | Kernel(s) | `region_id` | `byte_len` |
|---|---|---|---|
| `tp_comm.cu` | `tp2_push_sum_bf16`, `tp2_push_sum_bf16_fast`, `tp2_dma_sync_flag` (BF16) | `0` (inbox) | `rows * hidden * 2` |
| `tp_comm.cu` | `tp2_push_sum_fp8`, `tp2_dma_sync_flag` (FP8) | `0` (inbox) | `((total / 32) * 34 + 15) & ~15` |
| `tp_comm.cu` | `tp2_vocab_argmax_reduce`, `tp2_sample_verify_reduce` | `1` (pkt) | `rows * 16` |
| `tp_comm.cu` | `tp2_sample_reduce` | `1` (pkt) | `64 * 16` (`1024`) |
| `tp_comm.cu` | `tp2_q8p_sync_thr` | `1` (pkt) | `16` |
| `nemochonk_ops.cu` | `nc_dsa_topk_merge` (TP=2 branch) | `0` (inbox) | `rows * topk_bytes` (exact per-row byte count) |
| `glimmer_q4k_ops.cu` | `tpn_push_sum_f32` (`n_ranks == 2`) | `0` (inbox) | `rows * hidden * 4` |
| `glimmer_q4k_ops.cu` | `tpn_push_sum_bf16` (`n_ranks == 2`) | `0` (inbox) | `rows * hidden * 2` |
| `glimmer_q4k_ops.cu` | `tpn_vocab_argmax`, `tpn_vocab_argmax_parts` (`n_ranks == 2`) | `1` (pkt) | `rows * 16` |
| `glimmer_q4k_ops.cu` | `tpn_bulk_release` / `tpn_bulk_release_wait` (`n_ranks == 2`) | `2` (bulk_inbox) | `rows * hidden * elem_bytes` (or FP8 packed bytes) |
| `neutrino_ops.cu` | TP=2 exchange kernel (4-slot ring) | `0` (inbox) | `byte_len` |

- **Zero local regression:** On local `PeerBarPush` / `HostMappedPush`, `rem_flag[1]` is unused cacheline padding and adds 0 extra memory transactions and 0 registers spilled.
- **Bulk DMA mode in RDMA:** When `TpTransportMode::RdmaProxy` is active, `TpRankEndpoints` sets `bulk_mode = TpBulkMode::DirectPush` (or `TpBulkMode::RdmaFp8` if FP8 prefill packing is beneficial — default exact BF16 first, FP8 packing opt-in via `LUNATIC_RDMA_FP8=1`) so prefill never touches local 4-slice sub-flags (`rem_flag[0..3]`).

#### Proxy Data Path (Single-Rail Low-Latency + Dual-Rail High-Bandwidth)
Each node allocates its own local TX and RX `RdmaHostBuffer`s (`tx_inbox`, `rx_inbox`, `tx_pkt`, `rx_pkt`, `tx_flags`, `rx_flags`, plus `rx_rail_flags[2][4]` for dual-rail completion, and `tx_bulk`/`rx_bulk` for `GlimmerTpEndpoints`).
- GPU on Rank `r` writes into its own `tx_*` and spins on its own `rx_flags[slot * 16]`.
- Pinned CPU **RdmaProxy thread** on Rank `r` polls `tx_flags[slot * 16]` (Acquire) for `slot in 0..4` and tracks `last_sent_seq[slot]`:
  1. **Small / Medium (`byte_len < dual_rail_threshold`, default `32 KiB`, covers 100% of `M=1` decode and small-M verify):**
     - Uses Rail 0 (or alternates rail per slot if single-rail is saturated — default Rail 0 for minimal state).
     - Posts a 2-WR linked list in a single `ibv_post_send`:
       - WR 1: `IBV_WR_RDMA_WRITE` from local `tx_region[slot][off..off+len]` → peer `rx_region[slot][off..off+len]` (uses `IBV_SEND_INLINE` when `len <= 256`!).
       - WR 2: `IBV_WR_RDMA_WRITE` (`IBV_SEND_INLINE`, 8 bytes) writing `seq` directly into peer `rx_flags[slot * 16]`.
     - **Zero peer-CPU hop:** RC QP ordering guarantees every payload byte hits peer RAM before `seq` wakes the peer GPU (~2.5–4 µs total!).
  2. **Bulk (`byte_len >= 32 KiB`, prefill, when 2 rails are active):**
     - Splits `[off..off+len)` into two 64B-aligned halves: `half0` on Rail 0 and `half1` on Rail 1.
     - Rail 0 posts `[RDMA_WRITE(half0), RDMA_WRITE_INLINE(seq -> peer.rx_rail_flags[0][slot])]`.
     - Rail 1 posts `[RDMA_WRITE(half1), RDMA_WRITE_INLINE(seq -> peer.rx_rail_flags[1][slot])]`.
     - Peer's proxy thread (already polling in the same loop) checks `rx_rail_flags[0][slot] == s && rx_rail_flags[1][slot] == s && s > last_rx_dual_seq[slot]`, executes an Acquire/Release fence, and writes `rx_flags[slot * 16] = s` to wake the peer GPU.
     - **Zero cross-root-port PCIe ordering hazards** (both ConnectX-7 PCIe root ports are explicitly joined before releasing to the GPU) while achieving the full **~185 Gbps** aggregate wire rate.
- **Ring safety & SQ flow control:**
  - Every `TP=2` collective is symmetric, so by the time the GPU reuses ring slot `s` (4 syncs later), the peer has already completed sync `k` and entered `k+3`.
  - The proxy signals `IBV_SEND_SIGNALED` at least every 32 WRs (and on every bulk transfer) and reaps CQs inside the poll loop so the Send Queue never overflows.
- **Idle CPU backoff:** When no TX or dual-rail RX event occurs for `2 ms`, the proxy parks in short `50–200 µs` sleeps (waking immediately on the first active flag or via a lightweight wake signal from Rank 0/1's control thread before launching a forward pass).
- **Abort, teardown & post-crash lifecycle:** On shutdown (`SIGTERM`/`Drop`) or peer TCP disconnect, the proxy sets `abort = true` and writes `u64::MAX` to all `rx_flags[slot * 16]` so any GPU kernel spinning in `ld.acquire.sys` exits immediately instead of hanging the GPU context! (And `tp_comm.cu` / `glimmer_q4k_ops.cu` / `nemochonk_ops.cu` / `neutrino_ops.cu` treat `flag == UINT64_MAX` as immediate early return.)
  - **Graceful shutdown:** Rank 0 sends `Shutdown`, waits synchronously (up to 5 s, then closes SSH / kills child) for the remote worker process to confirm exit and release its UMA before `serve` exits — ensuring clean reuse by `lunatic-local proxy` `exclusive_pool` switches within `proxy`'s 10 s drain budget.
  - **Peer crash / lost link:** After aborting the spinning GPU kernel and failing the in-flight HTTP request cleanly, `serve` exits non-zero (matching `exit_if_device_lost` in `crates/serve/src/lib.rs`) rather than staying up wedged or attempting an in-place weight reload.

### 4.4 Inline RDMA Mailbox (`RdmaMailbox`) for Per-Token & Speculative Sync

Existing `TP=2` engines use 4 tiny host-side lockstep mailboxes between Rank 0 and Rank 1:
- `TpTokenGate` (`nemochonk_tp.rs`, `engine.rs`): 1 `u64` per token (`keep`/`stop` for HTTP cancel).
- `TpDraftSync` (`qwen4.rs`, `qwen4_runner.rs`, `qwen35.rs`): 72 B pre-verify + 16 B post-verify per speculative round.
- `TpInklingDraftSync` (`runner.rs`): ~76 B pre-verify + ~72 B verdict per round.
- `TpQ35TreeSync` (`qwen35.rs`): variable `DraftTree` / post-path struct (~200–512 B) per DFlash round.

For multi-node `TP=2`, each of these gains a thin `Remote(Arc<RdmaMailbox>)` variant (same method signatures, zero change to call sites inside the engines!):
- `RdmaMailbox` registers a small 16 KiB `RdmaHostBuffer` on Rail 0 (dedicated lightweight RC QP so it never contends with bulk GPU prefill WRs).
- `send(slot, bytes)` issues a single `IBV_WR_RDMA_WRITE` (`IBV_SEND_INLINE` for `<= 256 B`, standard RDMA WRITE for larger `DraftTree` payloads) + 8-byte sequence tail directly into the peer's mailbox slot (**~1.5 µs latency**, zero TCP syscalls or kernel jitter).
- `recv(seq)` spins briefly with `abort` check and returns `None` immediately on peer disconnect.

### 4.5 Control Plane, Worker Process & CLI UX (`crates/cuda/src/cluster.rs`, `crates/cli`, `crates/serve`)

#### CLI Surface
- **Head node (`sparky1`):**
  ```bash
  ./lunatic-local serve /home/eran/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/model.gguf \
    --peer sparky2 --ctx 32768 --port 8080
  ./perf_qwen4 --model /path/to/model.gguf --peer sparky2 --ctx 32768
  ./lunatic-local probe --peer sparky2 --json
  ```
  - `--peer <host[:port]>` (env fallback `LUNATIC_PEER`):
    - If `<host>` has no port (e.g. `--peer sparky2` or `--peer 192.168.100.11`): auto-launches the worker over `ssh -o BatchMode=yes -o ConnectTimeout=10 <host> <worker_bin> worker --listen 0.0.0.0:0` (`<worker_bin>` defaults to `std::env::current_exe()` path, overrideable via `LUNATIC_PEER_BIN`). The worker binds an ephemeral TCP port, prints `LUNATIC_WORKER_READY <port>\n` on stdout, and exits automatically when stdin/SSH closes or Rank 0 sends `Shutdown`.
    - If `<host:port>` is given (e.g. `--peer 192.168.100.11:29500`): connects directly to an already-running `lunatic-local worker --listen 192.168.100.11:29500` (useful for Docker containers, systemd services, or manual debugging).
  - When `--peer` is supplied, `--tp` defaults to `2`; passing `--tp` other than `2` or `--pp > 1` fails fast with a clear message.
- **Worker subcommand (`sparky2`):**
  ```bash
  ./lunatic-local worker --listen 192.168.100.11:29500 [--device 0]
  ```
  - Accepts one session at a time (or exits after session ends in SSH auto-launch `--oneshot` mode).
  - Handshake checks `(protocol_version, build_fingerprint)` and validates that `model_path` (and optional `draft_path` / `ple_path`) exist locally before allocating GPU memory.

#### Engine Command RPC
Every `TP=2` wrapper in `engine.rs` / `nemochonk_tp.rs` / `nemotron_h_runner.rs` / `glimmer.rs` / `glimmer_q4k.rs` / `neutrino.rs` currently drives Rank 1 with a small closed command enum (`Reset`, `Prefill`, `StepM1`, `StepLogits`, `EvalLogits`, `RestorePrefixOrReset`, `SavePrefixCkpt`, `GenerateGreedy`, `GenerateMtp`, `GenerateDFlash`, `GenerateBurst`, `Shutdown`, etc.).
- Rather than adding serde dependencies to every internal type or inventing a heavy RPC framework, we define a compact length-prefixed binary framing (`crates/cuda/src/cluster.rs`, ~250 lines using `std::net::TcpStream` with `TCP_NODELAY`) for `ClusterCmd` / `ClusterAck` messages over the 200GbE link.
- Each `TP=2` engine keeps its local `mpsc` path untouched for single-host multi-GPU and swaps in a `RemoteRank1` adapter when constructed in cluster mode (`open_tp2_cluster(...)`).
- Multimodal inputs on engines that already support `TP=2` vision (GGUF `Qwen4`, GGUF `Qwen3.5`, `Inkling`, `TpNGlimmer` `Q4_K`/`Q8_0`): Rank 0 encodes images once on its ViT and serializes the existing `OwnedSegment` / `EncodedImage` embedding slices inside the `PrefillMm` / `EvalLogitsMm` RPC message over the 200GbE link (~1–4 MB = `< 0.5 ms`), so Rank 1 never loads a vision tower. Engines whose `TP=2` path is text-only today (`GlimmerCuda` NVFP4/HF, HF `Qwen3.5`, HF `Qwen4`) remain text-only on 2-node `TP=2`.

### 4.6 `catalog.rs`, `probe.rs`, and `proxy` Updates
- Update `nvidia-dgx-spark` in `crates/cli/src/catalog.rs` from `tp_modes: &[1]` to `tp_modes: &[1, 2]`, and update its summary string to note `2-node 200GbE RDMA TP=2 (256 GiB UMA)`.
- Add `--peer <host>` support to `lunatic-local probe` (querying the peer's GB10 UMA headroom + active RoCEv2 rails over SSH/worker probe) so `probe --peer sparky2 --json` computes accurate 256 GiB fit rows for large models (e.g., `Qwen3.5-122B`, `NemoChonk-95B`, `Nemotron-3.5-Super-120B`, and future 200B+ checkpoints).
- Allow `--peer <host[:port]>` in `crates/cli/src/proxy/config.rs`'s `serve` flag allowlist so `lunatic-local proxy` (including `exclusive_pool` switches) can manage 2-node models cleanly once synchronous remote worker shutdown is in place.

---

## 5. Phased Implementation Order

1. **Phase 0 — Hardware Spike & Core RDMA Transport (`rdma.rs` + `rdma_proxy.rs` + `rdma_mailbox.rs`)**
   - Verify `ibv_reg_mr` on GB10 UMA (`cuMemHostAlloc` vs `mmap`+`cuMemHostRegister`) and lock in `RdmaHostBuffer`.
   - Implement `dlopen("libibverbs.so.1")`, dual-rail QP bring-up, `RdmaProxy`, `RdmaMailbox`, and the `rem_flag[1]` descriptor writes + `UINT64_MAX` abort check in `tp_comm.cu` (0 `ptxas` spills on `sm_121a`).
   - Prove on `sparky1` ↔ `sparky2` with a dedicated `rdma_tp2_bench` test: `M=1` AllReduce latency (`< 5 µs`), dual-rail 4 MiB AllReduce bandwidth (`> 18 GB/s`), and bit-exact FP16/BF16 AllReduce + vocab-argmax parity vs single-GPU reference.

2. **Phase 1 — End-to-End Vertical Slice: `Qwen4-35B-A3B-GGUF` + CLI/Worker/Serve**
   - Implement `cluster.rs` (TCP framing, SSH auto-launcher, `lunatic-local worker`, `--peer` flag in `cli` and `serve`).
   - Wire `Tp2Qwen4` (plain `M=1`, `MTP`, `DFlash-2`, `BurstEdit`, prefix cache, HTTP `/v1/chat/completions`, `/v1/responses`, `/v1/messages`, `/v1/decisions`, `/v1/systemone`, cancellation).
   - Verify on `sparky1` + `sparky2` with the existing `Qwen4-35B-A3B-GGUF` checkpoint: greedy parity vs single-node, `pp4096` and `tg128` speedup, clean Ctrl-C / client-disconnect teardown.

3. **Phase 2 — Remaining `TpRankEndpoints` Engines (5 Families)**
   - Wire `Qwen3.5/3.6/3.8` (`Tp2Qwen35`, GGUF + HF `NVFP4`, incl. `Qwen3.5-122B-A10B` + `TpQ35TreeSync`), `Qwen4 HF` (`Tp2Qwen4Hf`), `Flint v1.1` (`Tp2Flint`), `Inkling-2-Mini` (`TpNInkling` + `TpInklingDraftSync`), and `NemoChonk-95B` (`NemoChonkTp` + `nc_dsa_topk_merge` descriptor + `TpTokenGate`).
   - Verify parity and throughput on available GB10 checkpoints (`Qwen3.5-122B-A10B-NVFP4`, `Qwen3.6-35B-A3B-NVFP4`, `Qwen4-35B-A3B-NVFP4`, `Flint`, etc.).

4. **Phase 3 — `GlimmerTpEndpoints` & `Neutrino-2` (3 Families)**
   - Add `rem_flag[1]` descriptor + `UINT64_MAX` abort check to `glimmer_q4k_ops.cu` and `neutrino_ops.cu`.
   - Wire `Muse Glimmer 1.5` (`GlimmerCuda` NVFP4/general + `TpNGlimmer` Q4_K/Q8_0, including DFlash-2 tree sync), `Nemotron-H` (`NemotronHRunner` Lightning-30B / Super-120B), and `Neutrino-2` (`NeutrinoCuda`).
   - Verify parity and throughput on `Muse-Glimmer-1.5-30B-NVFP4` and synthetic/real checkpoints for Nemotron-H and Neutrino-2.

5. **Phase 4 — Discovery, Proxy Allowlist, Docs & Recipe**
   - Update `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, `crates/cli/src/proxy/config.rs` (`--peer` allowlist), `AGENTS.md`, and write `recipes/dgx-spark-cluster/README.md` with measured 2-Spark benchmarks across models.

---

## 6. Verification & Acceptance Criteria

- **Build & Spills:** `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` passes cleanly, and `nvcc -arch=sm_121a -Xptxas=-v` shows **0 stack spills** on `tp_comm.cu`, `glimmer_q4k_ops.cu`, `nemochonk_ops.cu`, and `neutrino_ops.cu`.
- **Single-node regression:** Existing single-node `cargo test --release --locked --no-default-features --features cuda -p cuda --lib -- --test-threads=1` passes with zero regressions.
- **Transport parity:** 2-node RDMA AllReduce, vocab-argmax, top-k sampling, and dual-rail bulk tests pass exact parity vs CPU reference across sizes from `16 B` to `16 MiB`.
- **Model parity & performance:** On `sparky1` + `sparky2`, greedy decode matches single-node / reference within expected TP=2 floating-point tolerance (bit-exact on toy checkpoints; verified real-checkpoint parity + NIAH + HTTP streaming + cancel safety) with measurable decode and prefill speedup over 1× GB10.
- **Failure / cancel hygiene:** Killing the HTTP client mid-stream cancels cleanly without desyncing subsequent requests; killing `sparky2`'s worker aborts rank 0 cleanly with an error instead of wedging the GPU.

---

## 7. Left to the Builder

- Exact struct layout and wire tags of the binary TCP framing in `cluster.rs`.
- Optimal `dual_rail_threshold` (`16 KiB` vs `32 KiB` vs `64 KiB`) and whether optional FP8 prefill packing (`LUNATIC_RDMA_FP8`) beats exact BF16 dual-rail on GB10 (benchmark in Phase 0).
- Whether `RdmaProxy` pins itself to a specific non-primary CPU core (`sched_setaffinity`) and exact idle backoff timings.
- Whether `perf_*` binaries share a single `--peer` parser helper in `crates/cuda/src/cluster.rs`.
