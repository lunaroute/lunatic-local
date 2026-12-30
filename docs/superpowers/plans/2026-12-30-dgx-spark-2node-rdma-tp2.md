# Two-Node DGX Spark Cluster (`TP=2` over Dual-Rail RoCEv2 RDMA) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Enable all 9 `TP=2`-capable CUDA LLM families in `lunatic-local` to run across two directly connected NVIDIA DGX Sparks (`sparky1` + `sparky2`, 256 GiB unified memory, ~467 GB/s combined DRAM bandwidth) via a zero-NCCL dual-rail RoCEv2 RDMA transport and a `--peer` CLI/worker control plane.

**Architecture:** Dynamically `dlopen("libibverbs.so.1")` to register each node's coherent GB10 UMA ring buffers on both ConnectX-7 rails (`rocep1s0f1` + `roceP2p1s0f1`). All 4 cross-GPU `.cu` files (`tp_comm.cu`, `glimmer_q4k_ops.cu`, `nemochonk_ops.cu`, `neutrino_ops.cu`) write a 1-word `(region_id, byte_off, byte_len)` descriptor into the unused word `[1]` of their existing 128-byte flag slot before `st.release.sys`, allowing a pinned CPU `RdmaProxy` thread to mirror small decode/verify payloads (`< 32 KiB`) directly into peer GPU memory on Rail 0 (`~2.5–4 µs`, zero peer-CPU hop) and stripe large prefill payloads (`>= 32 KiB`) 50/50 across both rails (`~185 Gbps`). A lightweight length-prefixed JSON+binary TCP RPC over `192.168.100.x` drives a `lunatic-local worker` process on `sparky2` (auto-launched over SSH by `--peer sparky2` or connected directly via `--peer host:port`), while a 16 KiB inline `RdmaMailbox` carries per-token/speculative lockstep sync (`TpTokenGate`, `TpDraftSync`, `TpInklingDraftSync`, `TpQ35TreeSync`).

**Tech Stack:** Rust (workspace `crates/cuda`, `crates/serve`, `crates/cli`), CUDA PTX/nvcc (`sm_86`, `sm_120a`, `sm_121a`), `libibverbs.so.1` via `libc::dlopen`, `serde`/`serde_json` (already in `crates/cuda/Cargo.toml`), `std::net::TcpStream` + `ssh -o BatchMode=yes`.

**Spec:** `docs/superpowers/specs/2026-12-30-dgx-spark-2node-rdma-tp2-design.md`

## Global Constraints

- **Zero external C build/link dependencies:** Never add `-libverbs`, `cuBLAS`, or `NCCL` to Cargo or `build.rs`; `libibverbs.so.1` is loaded exclusively at runtime via `dlopen` when `--peer` / RDMA is requested.
- **Zero `ptxas` register/stack spills on `sm_121a`:** Every modified `.cu` file (`tp_comm.cu`, `glimmer_q4k_ops.cu`, `nemochonk_ops.cu`, `neutrino_ops.cu`) must compile with `0 bytes spill stores, 0 bytes spill loads` under `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v`.
- **Multi-arch build cleanliness:** `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace` must pass at the end of every task that edits CUDA or Rust code.
- **GB10 test serialization:** Always run CUDA tests on DGX Spark with `-- --test-threads=1` (`sm_121a` exposes 2 hardware compute queues).
- **Single-node & single-host `TP=2`/`TP=4` invariance:** Existing `PeerBarPush`, `HostMappedPush`, and `TP=1` paths must stay bit-identical and zero-overhead.
- **Scope boundaries:** Leave `hunyuan-dense`, `dory2`, `mistral3`, and all audio/voice engines single-node. Preserve existing `TP=2` vision paths (GGUF `Qwen4`, GGUF `Qwen3.5`, `Inkling`, `TpNGlimmer` Q4_K/Q8_0) without inventing new `TP=2` vision paths for `GlimmerCuda` NVFP4/HF or HF `Qwen3.5`/`Qwen4`.
- **Peer crash lifecycle:** On lost peer, poison `rx_flags` with `u64::MAX`, fail the in-flight request, and exit non-zero in `serve` (matching `exit_if_device_lost` in `crates/serve/src/lib.rs`).
- **Git hygiene:** Configure `git config user.name` / `user.email` locally if unset before the first commit, and commit only files belonging to each task.

## Review Focus

1. **GB10 `ibv_reg_mr` failure on `cuMemHostAlloc` pages or `WRITECOMBINED` CPU read stalls:** `RdmaHostBuffer` must allocate cached coherent memory (never `WRITECOMBINED`), fall back automatically to `mmap` + `mlock` + `cuMemHostRegister` if `ibv_reg_mr` rejects `cuMemHostAlloc`, and pass a GPU-write → RDMA-WRITE → GPU-read test on `sparky1` (pinned in **Task 1**).
2. **Dual-rail split alignment & cross-root-port ordering on odd payload sizes:** Striping payloads `>= 32 KiB` across `rocep1s0f1` and `roceP2p1s0f1` must split cleanly on 64B boundaries without dropping trailing bytes (even for odd BF16 sizes like `32770 B`) and join both rails before releasing to the peer GPU (pinned in **Task 2**).
3. **Mid-stream HTTP cancel or peer `SIGKILL` wedging a GPU kernel in `ld.acquire.sys`:** Writing `u64::MAX` to `rx_flags` must unblock any spinning GPU collective within `< 50 ms`, and `serve` must exit non-zero on peer loss without hanging (pinned in **Tasks 2, 3, 4**).
4. **Handshake mismatch (binary ABI/version drift or missing model/draft file on `sparky2`):** Worker must fail fast with a clear diagnostic before loading any weights if `protocol_version` / `build_fingerprint` differ or `model_path`/`draft_path` do not exist on `sparky2` (pinned in **Task 3**).
5. **Orphan 60+ GiB worker surviving `SIGTERM` on `sparky2` (breaking `proxy` `exclusive_pool` switches):** Rank 0's `SIGTERM` / `Drop` path must synchronously wait (up to 5 s) for the remote worker to confirm exit before returning, and `proxy --check` must reject invalid `--peer` combinations such as `--peer sparky2 --tp 1` or `--pp 2` (pinned in **Tasks 3, 9**).

---

## File Structure

| File | Action | Responsibility |
|---|---|---|
| `crates/cuda/src/rdma.rs` | Create | `dlopen("libibverbs.so.1")` FFI bindings, `RdmaHostBuffer` (coherent UMA + MR registration), active RoCEv2 rail + IPv4 GID auto-discovery, RC QP creation & `INIT→RTR→RTS` transition, `RdmaQpInfo` serde struct. |
| `crates/cuda/src/rdma_proxy.rs` | Create | `RdmaRingRegion`, `RdmaProxy` pinned CPU thread (single-rail `< 32 KiB` direct GPU-flag + dual-rail `>= 32 KiB` striped join + idle backoff + `u64::MAX` abort), and `RdmaMailbox` (16 KiB inline RDMA ring for per-token/speculative sync). |
| `crates/cuda/src/cluster.rs` | Create | `PeerSpec`, length-prefixed JSON+binary TCP framing (`ClusterConn`), `ClusterHandshake`, `SshWorkerChild` (auto-launch + synchronous 5 s reap), `ClusterRole`/`ClusterSession`, `ClusterCmd`/`ClusterAck` envelopes, `is_cluster_peer_lost`, and the `run_worker` entrypoint for `lunatic-local worker`. |
| `crates/cuda/cu/tp_comm.cu` | Modify | Write `rem_flag[1]` descriptor in all 7 TP=2 kernels; break acquire spin on `flag == UINT64_MAX`. |
| `crates/cuda/cu/nemochonk_ops.cu` | Modify | Write `rem_flag[1]` descriptor + `UINT64_MAX` abort check in `nc_dsa_topk_merge` TP=2 branch. |
| `crates/cuda/cu/glimmer_q4k_ops.cu` | Modify | Write `rem_flag[1]` descriptor + `UINT64_MAX` abort check in all 4 `tpn_*` TP=2 kernels. |
| `crates/cuda/cu/neutrino_ops.cu` | Modify | Write `rem_flag[1]` descriptor + `UINT64_MAX` abort check in TP=2 4-slot exchange kernel. |
| `crates/cuda/src/tp.rs` | Modify | Add `TpTransportMode::RdmaProxy`, `Tp2Comm::open_rdma`, and `TpRankEndpoints` RDMA ring constructor. |
| `crates/cuda/src/lib.rs` | Modify | Export `rdma`, `rdma_proxy`, `cluster` modules under `#[cfg(feature = "cuda")]`. |
| `crates/cuda/src/qwen4.rs`, `qwen4_runner.rs`, `qwen35.rs`, `flint.rs`, `runner.rs`, `nemochonk_tp.rs`, `nemochonk_runner.rs` | Modify | Add single-rank TP=2 constructors (`open_single_tp_rank` / `open_cluster`) and `Remote(Arc<RdmaMailbox>)` variants on `TpDraftSync`, `TpQ35TreeSync`, `TpInklingDraftSync`, `TpTokenGate`. |
| `crates/cuda/src/glimmer_q4k.rs`, `glimmer.rs`, `nemotron_h_runner.rs`, `neutrino.rs` | Modify | Add `GlimmerTpComm::open_rdma`, `open_cluster` constructors, and `RdmaMailbox` sync for Glimmer DFlash-2 tree, Nemotron-H, and Neutrino-2. |
| `crates/cuda/src/engine.rs` | Modify | Wire remote Rank 1 RPC transport (`Rank1Link::Local | Remote`) into `Tp2Qwen4`, `Tp2Qwen4Hf`, `Tp2Qwen35`, `Tp2Flint`, `TpNInkling`, `CudaEngine::open_auto`, plus worker command handlers. |
| `crates/serve/src/lib.rs` | Modify | Accept `peer: Option<&str>` in server load/startup, route to cluster `TP=2`, treat `is_cluster_peer_lost` like `device_lost` in `exit_if_device_lost`, and run synchronous remote worker teardown on `SIGTERM`. |
| `crates/cli/src/main.rs`, `lib.rs`, `bin/perf_*.rs` | Modify | Add `--peer <host[:port]>` (`LUNATIC_PEER`) to `serve`, `probe`, and `perf_{qwen4,qwen35,flint,inkling,nemochonk,glimmer,glimmer_cuda,nemotron,neutrino}`; add `worker` subcommand. |
| `crates/cli/src/catalog.rs`, `probe.rs`, `proxy/config.rs` | Modify | Set `nvidia-dgx-spark` `tp_modes: &[1, 2]`, add `--peer` probe support for 256 GiB UMA fit budgeting, allow `--peer` in `proxy/config.rs` with validation. |
| `AGENTS.md`, `recipes/dgx-spark-cluster/README.md` | Modify / Create | Document 2-Spark `--peer` usage, architecture invariants, and measured multi-model benchmarks. |
| `crates/cuda/tests/{rdma_transport,rdma_tp2_bench,cluster_control}.rs` | Create | Hardware spike/loopback tests, 2-node RDMA AllReduce/vocab parity & microbench, and cluster control/handshake/failure tests. |

---

### Task 1: Zero-NCCL `libibverbs` Runtime & `RdmaHostBuffer` (Phase 0a)

**Files:**
- Create: `crates/cuda/src/rdma.rs`
- Modify: `crates/cuda/src/lib.rs`
- Test: `crates/cuda/tests/rdma_transport.rs`

**Interfaces:**
- Consumes: `crate::runtime::{Context, Device, HostMappedBuffer, Stream}`
- Produces:
  - `pub struct IbvLib` (`IbvLib::load() -> Result<Arc<Self>>`)
  - `pub struct RdmaRailInfo { pub dev_name: String, pub port_num: u8, pub gid_index: u8, pub gid: [u8; 16], pub active_mtu: u32, pub netdev: String, pub ipv4: Option<std::net::Ipv4Addr> }`
  - `pub fn discover_roce_rails(peer_ip: Option<std::net::Ipv4Addr>) -> Result<Vec<RdmaRailInfo>>`
  - `pub struct RdmaHostBuffer` with `alloc_zeroed(ctx: &Context, len: usize) -> Result<Self>`, `host_ptr(&self) -> *mut u8`, `dev_ptr(&self) -> u64`, `len(&self) -> usize`, `alloc_kind(&self) -> RdmaAllocKind` (`CuMemHostAlloc` | `MmapRegistered`)
  - `pub struct RdmaMr` (`reg_mr(&RdmaRail, &RdmaHostBuffer) -> Result<Self>`, `lkey(&self) -> u32`, `rkey(&self) -> u32`, `addr(&self) -> u64`)
  - `pub struct RdmaQpInfo { pub qpn: u32, pub psn: u32, pub lid: u16, pub gid: [u8; 16], pub gid_index: u8, pub active_mtu: u32 }` (`Serialize, Deserialize`)
  - `pub struct RdmaRail` (`open(&Arc<IbvLib>, &RdmaRailInfo) -> Result<Self>`, `create_qp(&self, send_depth: u32, max_inline: u32) -> Result<RdmaQp>`, `connect_qp(&self, qp: &RdmaQp, peer: &RdmaQpInfo) -> Result<()>`, `post_write_chain(...)`, `poll_cq(...)`)

- [ ] **Step 1: Write the failing hardware spike & loopback test in `crates/cuda/tests/rdma_transport.rs`**

```rust
#[test]
fn rdma_discovers_dual_rails_and_loopback_writes_gpu_uma() -> anyhow::Result<()> {
    let rails = cuda::rdma::discover_roce_rails(None)?;
    assert!(!rails.is_empty(), "expected at least 1 active RoCEv2 rail on DGX Spark");
    assert!(rails.iter().all(|r| r.gid != [0u8; 16]), "each rail must resolve a non-zero RoCEv2 GID");

    let dev = cuda::runtime::Device::get(0)?;
    let ctx = cuda::runtime::Context::new(&dev)?;
    let stream = cuda::runtime::Stream::new(&ctx)?;
    let lib = cuda::rdma::IbvLib::load()?;
    let rail = cuda::rdma::RdmaRail::open(&lib, &rails[0])?;

    let tx = cuda::rdma::RdmaHostBuffer::alloc_zeroed(&ctx, 64 * 1024)?;
    let rx = cuda::rdma::RdmaHostBuffer::alloc_zeroed(&ctx, 64 * 1024)?;
    let tx_mr = rail.reg_mr(&tx)?;
    let rx_mr = rail.reg_mr(&rx)?;

    // Self-connect two QPs on rail 0 to test real NIC DMA out of & into GPU-visible UMA
    let qp_a = rail.create_qp(64, 256)?;
    let qp_b = rail.create_qp(64, 256)?;
    rail.connect_qp(&qp_a, &qp_b.local_info())?;
    rail.connect_qp(&qp_b, &qp_a.local_info())?;

    // Write pattern via CUDA stream copy into tx.dev_ptr(), RDMA WRITE to rx, verify via CUDA DtoH
    let pat: Vec<u32> = (0..1024u32).map(|i| 0xA500_0000 ^ i).collect();
    let bytes = bytemuck::cast_slice::<u32, u8>(&pat);
    unsafe { cuda::runtime::copy_htod_raw_async(tx.dev_ptr(), bytes.as_ptr(), bytes.len(), &stream)?; }
    stream.sync()?;

    rail.post_rdma_write_signaled(&qp_a, tx.host_ptr() as u64, tx_mr.lkey(), bytes.len() as u32, rx.host_ptr() as u64, rx_mr.rkey(), 1, false)?;
    rail.wait_cq_one(&qp_a, std::time::Duration::from_secs(2))?;

    let mut out = vec![0u32; 1024];
    unsafe { cuda::runtime::copy_dtoh_raw_async(bytemuck::cast_slice_mut(&mut out).as_mut_ptr(), rx.dev_ptr(), bytes.len(), &stream)?; }
    stream.sync()?;
    assert_eq!(out, pat);
    Ok(())
}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test rdma_transport -- --test-threads=1`
Expected: FAIL (`unresolved module cuda::rdma`).

- [ ] **Step 3: Implement `crates/cuda/src/rdma.rs` and export `pub mod rdma;` in `crates/cuda/src/lib.rs`**

Implementation notes (exact ABI values pinned):
- Load `libibverbs.so.1` via `libc::dlopen(c"libibverbs.so.1".as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL)`. Resolve `ibv_get_device_list`, `ibv_free_device_list`, `ibv_get_device_name`, `ibv_open_device`, `ibv_close_device`, `ibv_alloc_pd`, `ibv_dealloc_pd`, `ibv_reg_mr_iova2` / `ibv_reg_mr` (handle both inline-macro `ibv_reg_mr` and `ibv_reg_mr_iova2` symbol exported by `libibverbs.so.1.14`!), `ibv_dereg_mr`, `ibv_create_cq`, `ibv_destroy_cq`, `ibv_create_qp`, `ibv_destroy_qp`, `ibv_modify_qp`, `ibv_query_port` (or `_ibv_query_port`), `ibv_query_gid`. Note that `ibv_post_send` and `ibv_poll_cq` are function pointers inside `ibv_context.ops` (`struct ibv_context_ops`), matching `<infiniband/verbs.h>` on Ubuntu 24.04 aarch64 — verify exact struct offsets against `/usr/include/infiniband/verbs.h` during implementation!
- `discover_roce_rails`: honor `LUNATIC_RDMA_DEVS` (comma-separated) and `LUNATIC_RDMA_GID_IDX` overrides. Otherwise scan `/sys/class/infiniband/<dev>/ports/1/{state,link_layer,gid_attrs/types/*,gid_attrs/ndevs/*,gids/*}` to pick active Ethernet ports with RoCE v2 IPv4-mapped GIDs (`::ffff:a.b.c.d`) whose netdev has an IPv4 address (on `sparky1`/`sparky2` this finds `[rocep1s0f1, roceP2p1s0f1]`). Sort stably so both nodes agree on Rail 0 (`rocep1s0f1`) and Rail 1 (`roceP2p1s0f1`).
- `RdmaHostBuffer::alloc_zeroed`: allocate cached coherent memory via `HostMappedBuffer::alloc_zeroed` (never `WRITECOMBINED`); inside `RdmaRail::reg_mr` (or a probe helper called once per process), if `ibv_reg_mr` returns null on `cuMemHostAlloc` pages, automatically switch `RdmaHostBuffer` to `mmap(MAP_ANONYMOUS | MAP_PRIVATE | MAP_POPULATE)` + `mlock` + `cuMemHostRegister(DEVICEMAP | PORTABLE)` + `cuMemHostGetDevicePointer_v2` (and free cleanly via `cuMemHostUnregister` + `munmap` on `Drop`). Log the chosen allocation kind once (`RDMA UMA reg: cuMemHostAlloc` vs `mmap+cuMemHostRegister`).
- Add unit test `rdma_discover_filters_inactive_ports` (verifies `rocep1s0f0` / `roceP2p1s0f0` Down ports are excluded and only the 2 active rails are returned).

- [ ] **Step 4: Run test and multi-arch check to verify PASS**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test rdma_transport -- --test-threads=1 --nocapture`
Expected: PASS (`2 passed`, logs both rails `rocep1s0f1` & `roceP2p1s0f1` and UMA registration mode).

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/rdma.rs crates/cuda/src/lib.rs crates/cuda/tests/rdma_transport.rs
git commit -m "cuda: add zero-NCCL libibverbs runtime and GB10 UMA RdmaHostBuffer"
```

---

### Task 2: `tp_comm.cu` Descriptor Protocol, `RdmaProxy`, `RdmaMailbox`, & `Tp2Comm::open_rdma` (Phase 0b)

**Files:**
- Modify: `crates/cuda/cu/tp_comm.cu`
- Create: `crates/cuda/src/rdma_proxy.rs`
- Modify: `crates/cuda/src/tp.rs`, `crates/cuda/src/lib.rs`
- Test: `crates/cuda/tests/rdma_tp2_bench.rs`

**Interfaces:**
- Consumes: Task 1 (`IbvLib`, `RdmaRail`, `RdmaHostBuffer`, `RdmaMr`, `RdmaQpInfo`, `discover_roce_rails`)
- Produces:
  - `tp_comm.cu`: every TP=2 kernel writes `rem_flag[1] = ((uint64_t)region_id << 56) | ((uint64_t)byte_off << 32) | (uint64_t)byte_len;` immediately before `tp2_st_release_sys_u64(rem_flag, seq)`, and exits immediately if `tp2_ld_acquire_sys_u64(loc_flag) == UINT64_MAX`.
  - `pub struct RdmaRingHandshake { pub rails: Vec<RdmaRailExchange> }` (`Serialize, Deserialize`, carrying QP info + `(vaddr, rkey)` for `rx_inbox`, `rx_pkt`, `rx_flags`, `rx_rail_flags`, optional `rx_bulk`, and mailbox).
  - `pub struct RdmaProxy` (`start(...) -> Result<Self>`, `wake(&self)`, `abort(&self)`, `join_and_drop(self)` — poisons `rx_flags` with `u64::MAX` on abort).
  - `pub struct RdmaMailbox` (`send_bytes(&self, seq: u64, payload: &[u8]) -> Result<()>`, `recv_bytes(&self, seq: u64) -> Option<Vec<u8>>`, `abort(&self)`).
  - `TpTransportMode::RdmaProxy` in `crates/cuda/src/tp.rs`.
  - `Tp2Comm::open_rdma(ctx: &Context, rank: usize, slot_stride_elems: usize, syncs_per_step: i32, exchange: impl FnOnce(RdmaRingHandshake) -> Result<RdmaRingHandshake>) -> Result<(Self, Arc<RdmaMailbox>)>` returning a single-rank `Tp2Comm` whose `endpoints[rank]` points at local TX/RX `RdmaHostBuffer`s and holds the `RdmaProxy` alive.

- [ ] **Step 1: Write the failing test in `crates/cuda/tests/rdma_tp2_bench.rs`**

Tests to include:
1. `rdma_proxy_loopback_allreduce_small_and_dual_rail_odd_sizes`: spins up two `RdmaProxy` endpoints on `sparky1` (Rank 0 & Rank 1 over self-connected QPs on both rails), runs `tp2_push_sum_bf16` (including `FAST_RELEASE`), `tp2_vocab_argmax_reduce`, `tp2_sample_reduce`, and `tp2_q8p_sync_thr` across payload sizes `16 B`, `8192 B` (`M=1, H=4096`), `32768 B`, `32770 B` (odd BF16 crossing dual-rail threshold!), `65536 B`, `4 MiB`, and `16 MiB`, asserting exact parity vs CPU reference.
2. `rdma_proxy_abort_unblocks_spinning_gpu_kernel`: launches `tp2_push_sum_bf16` on Rank 0 without Rank 1, calls `proxy.abort()` after 10 ms, and asserts `stream.sync()` returns within `< 50 ms` (proving `UINT64_MAX` prevents GPU deadlock!).
3. `rdma_mailbox_inline_and_large_roundtrip`: verifies `RdmaMailbox` delivers both `16 B` inline payloads and `512 B` `DraftTree` payloads in order and returns `None` immediately on `abort()`.
4. `#[ignore] rdma_two_node_spark_bench`: runnable across `sparky1` + `sparky2` (env `LUNATIC_RDMA_BENCH_ROLE=rank0|rank1`, `LUNATIC_RDMA_BENCH_ADDR=<ip:port>`) printing `M=1` AllReduce median µs (target `< 5 µs`) and 4 MiB dual-rail AllReduce GB/s (target `> 18 GB/s`).

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test rdma_tp2_bench -- --test-threads=1`
Expected: FAIL (`RdmaProxy` / `Tp2Comm::open_rdma` not defined).

- [ ] **Step 3: Update `crates/cuda/cu/tp_comm.cu` and verify 0 `ptxas` spills on `sm_121a`**

Add helper `LF_DEV void tp2_release_desc(uint64_t* rem_flag, uint64_t seq, uint32_t region_id, uint32_t byte_off, uint32_t byte_len)` that writes `rem_flag[1]` before `tp2_st_release_sys_u64(rem_flag, seq)`, and update every TP=2 acquire loop (`while ((v = tp2_ld_acquire_sys_u64(loc_flag)) < seq) {}` → early-return if `v == UINT64_MAX`) across all 7 TP=2 kernels (`tp2_push_sum_bf16_impl`, `tp2_push_sum_fp8`, `tp2_dma_sync_flag`, `tp2_vocab_argmax_reduce`, `tp2_sample_reduce`, `tp2_sample_verify_reduce`, `tp2_q8p_sync_thr`) with the exact `(region_id, byte_len)` values from Spec §4.3.

Verify 0 spills immediately:
Run: `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v crates/cuda/cu/tp_comm.cu -o /tmp/tp_comm.cubin 2>&1 | grep -E 'spill|error'`
Expected: every `spill` line shows `0 bytes spill stores, 0 bytes spill loads`, zero errors.

- [ ] **Step 4: Implement `crates/cuda/src/rdma_proxy.rs` and `Tp2Comm::open_rdma` in `crates/cuda/src/tp.rs`**

Key algorithm details pinned by Spec §4.3–4.4:
- `dual_rail_threshold`: `32 * 1024` bytes (overrideable via `LUNATIC_RDMA_DUAL_MIN_BYTES`).
- Single-rail (`byte_len < dual_rail_threshold` or 1 rail active): 2-WR linked `ibv_post_send` on Rail 0: WR 0 = payload (`IBV_SEND_INLINE` if `<= 256 B`), WR 1 = 8-byte `seq` (`IBV_SEND_INLINE`) directly into peer `rx_flags[slot * 16]`. Skip WR 0 if `region_id == 3` (`flag_only`) or `byte_len == 0`.
- Dual-rail (`byte_len >= dual_rail_threshold` and 2 rails active): `half0 = (byte_len / 2) & !63` (aligned to 64B, at least 64B), `half1 = byte_len - half0`. Rail 0 posts `[RDMA_WRITE(off..off+half0), RDMA_WRITE_INLINE(seq -> peer.rx_rail_flags[0][slot])]`; Rail 1 posts `[RDMA_WRITE(off+half0..off+byte_len), RDMA_WRITE_INLINE(seq -> peer.rx_rail_flags[1][slot])]`. Peer proxy checks `rx_rail_flags[0][slot] == s && rx_rail_flags[1][slot] == s && s > last_rx_dual_seq[slot]`, issues `Acquire`/`Release` fence, writes `rx_flags[slot * 16] = s`.
- Reap CQs in every loop iteration (`ibv_poll_cq`); signal at least every 16 WRs (and every bulk WR) so SQ depth 128 never overflows.
- Idle backoff after `2 ms` of no activity (`50 µs` sleep, immediately woken by `wake()` or any active flag).
- On `abort()`, set atomic `aborted = true` and write `u64::MAX` (`Ordering::Release`) to all 4 `rx_flags[slot * 16]`.
- In `TpRankEndpoints::launch_allreduce_bf16`, when `self.mode == TpTransportMode::RdmaProxy`, set `bulk_mode = TpBulkMode::DirectPush` (exact BF16) unless `LUNATIC_RDMA_FP8=1` selects `tp2_push_sum_fp8`, so prefill never uses local 4-slice `HostDmaFp8` sub-flags.

- [ ] **Step 5: Run loopback tests AND live 2-node benchmark on `sparky1` ↔ `sparky2`**

Run:
1. `cargo test --release --locked --no-default-features --features cuda -p cuda --test rdma_tp2_bench -- --test-threads=1 --nocapture`
2. Copy test binary to `sparky2` (or build on `sparky2` via shared repo path) and run `rdma_two_node_spark_bench` across `sparky1` + `sparky2`.
Expected: All loopback tests PASS; 2-node `M=1` AllReduce `< 5 µs`, 4 MiB dual-rail `> 18 GB/s`, bit-exact parity.

- [ ] **Step 6: Commit**

```bash
git add crates/cuda/cu/tp_comm.cu crates/cuda/src/rdma_proxy.rs crates/cuda/src/tp.rs crates/cuda/src/lib.rs crates/cuda/tests/rdma_tp2_bench.rs
git commit -m "cuda: add dual-rail RDMA ring proxy, inline mailbox, and Tp2Comm::open_rdma"
```

---

### Task 3: Cluster Control Plane, SSH Auto-Launcher, & `lunatic-local worker` CLI (Phase 1a)

**Files:**
- Create: `crates/cuda/src/cluster.rs`
- Modify: `crates/cuda/src/lib.rs`, `crates/cli/src/main.rs`, `crates/cli/src/lib.rs`, `crates/serve/src/lib.rs`
- Test: `crates/cuda/tests/cluster_control.rs`

**Interfaces:**
- Consumes: Task 2 (`RdmaRingHandshake`, `Tp2Comm::open_rdma`, `RdmaMailbox`)
- Produces:
  - `pub enum PeerSpec { Ssh { host: String }, Direct { addr: String } }` (`PeerSpec::parse(s: &str) -> Result<Self>`)
  - `pub struct ClusterConn` (`send_frame<T: Serialize>(&mut self, msg: &T, blob: &[u8]) -> Result<()>`, `recv_frame<T: DeserializeOwned>(&mut self) -> Result<(T, Vec<u8>)>`)
  - `pub struct ClusterHandshake { pub protocol_version: u32, pub build_fingerprint: String, pub engine_kind: ClusterEngineKind, pub model_path: String, pub draft_path: Option<String>, pub ple_path: Option<String>, pub ctx_len: usize, pub chunk: usize, pub n_draft: usize, pub opts_json: String }` (`Serialize, Deserialize`)
  - `pub struct ClusterMaster` (`connect_or_spawn(peer: &PeerSpec, hs: &ClusterHandshake) -> Result<Self>`, `exchange_rdma(&mut self, local: RdmaRingHandshake) -> Result<RdmaRingHandshake>`, `conn_mut(&mut self) -> &mut ClusterConn`, `shutdown_sync(&mut self, timeout: Duration)`) — `Drop` calls `shutdown_sync(5s)` and kills/reaps SSH child so `sparky2` never keeps an orphan worker.
  - `pub fn run_worker(listen: &str, oneshot: bool, device: usize, dispatch: impl FnMut(ClusterHandshake, ClusterConn) -> Result<()>) -> Result<()>`
  - `pub fn is_cluster_peer_lost(err: &anyhow::Error) -> bool` (wired into `exit_if_device_lost` in `crates/serve/src/lib.rs`!)
  - CLI: `--peer <host[:port]>` (env `LUNATIC_PEER`) parsed in `crates/cli/src/main.rs` (`serve`, `probe`) and `lunatic-local worker --listen <addr> [--oneshot] [--device N]`.

- [ ] **Step 1: Write the failing test in `crates/cuda/tests/cluster_control.rs`**

Tests to include:
1. `peer_spec_parses_ssh_host_and_direct_host_port`: verifies `"sparky2"` -> `Ssh`, `"192.168.100.11"` -> `Ssh`, `"192.168.100.11:29500"` -> `Direct`, rejects empty string.
2. `cluster_conn_roundtrips_json_and_binary_blob`: sends a `ClusterHandshake` + 256 KiB binary blob over loopback TCP and verifies byte-for-byte identity.
3. `worker_handshake_rejects_version_mismatch_and_missing_model_before_load`: starts `run_worker("127.0.0.1:0", true, 0, ...)` on a background thread, sends mismatched `protocol_version` (expects explicit error containing `"protocol version mismatch"`), then sends non-existent `model_path` (expects error containing `"model path not found on peer"`), verifying `dispatch` is never called.
4. `cluster_master_shutdown_sync_reaps_worker_within_5s`: spawns a loopback child worker, sends `Shutdown`, verifies `shutdown_sync` returns cleanly and the child PID is gone within 1 s.
5. `cluster_peer_lost_error_classified_for_serve_exit`: closes the worker TCP socket mid-command, verifies `ClusterMaster` returns an error for which `is_cluster_peer_lost(&err)` is `true`.

- [ ] **Step 2: Run test to verify it fails**

Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test cluster_control -- --test-threads=1`
Expected: FAIL (`unresolved module cuda::cluster`).

- [ ] **Step 3: Implement `crates/cuda/src/cluster.rs`, CLI `worker`/`--peer`, and `serve` peer-loss exit**

Key details pinned by Spec §4.5:
- Wire framing: `[u32_le json_len][u32_le blob_len][json_bytes][blob_bytes]` over `TcpStream` with `set_nodelay(true)` and cap `json_len <= 16 MiB`, `blob_len <= 256 MiB`.
- `BUILD_FINGERPRINT`: `concat!(env!("CARGO_PKG_VERSION"), "-", env!("LUNATIC_CUBIN_HASH"))` (already computed in `crates/cuda/build.rs` or `env!("CARGO_PKG_VERSION")` + `tp_comm.cu` hash via `option_env!`).
- `SshWorkerChild`: spawns `ssh -o BatchMode=yes -o ConnectTimeout=10 -o ServerAliveInterval=5 -o ServerAliveCountMax=2 <host> <remote_bin> worker --listen 0.0.0.0:0 --oneshot`, reads `LUNATIC_WORKER_READY <port>\n` from stdout (bounded 15 s timeout, forwarding stderr lines prefixed with `[peer:<host>]`), connects to `<host>:<port>`, and on `shutdown_sync(5s)` sends `Shutdown`, waits for EOF/child exit up to 5 s, then sends `SIGKILL` and reaps.
- `run_worker` in `--oneshot` mode monitors stdin EOF on a tiny watcher thread so if SSH drops unexpectedly, the worker exits immediately and releases GB10 UMA!
- In `crates/serve/src/lib.rs`, wire `cuda::cluster::is_cluster_peer_lost(e)` into `exit_if_device_lost` so any lost peer causes `serve` to abort cleanly and exit non-zero.
- In `crates/cli/src/main.rs`, when `--peer` (or `LUNATIC_PEER`) is present on `serve`, default `tp = 2` and reject explicit `--tp != 2` or `--pp > 1` with a clear error.

- [ ] **Step 4: Run tests and multi-arch workspace check**

Run:
- `cargo test --release --locked --no-default-features --features cuda -p cuda --test cluster_control -- --test-threads=1`
- `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/src/cluster.rs crates/cuda/src/lib.rs crates/cli/src/main.rs crates/cli/src/lib.rs crates/serve/src/lib.rs crates/cuda/tests/cluster_control.rs
git commit -m "cuda/cli/serve: add cluster TCP control plane, SSH worker launcher, and --peer flag"
```

---

### Task 4: Vertical Slice — `Qwen4-35B-A3B-GGUF` End-to-End 2-Node `TP=2` (Phase 1b)

**Files:**
- Modify: `crates/cuda/src/qwen4.rs`
- Modify: `crates/cuda/src/engine.rs`
- Modify: `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/bin/perf_qwen4.rs`
- Modify: `crates/cli/src/main.rs` (wire `worker` dispatch to `cuda::engine::run_cluster_worker`)

**Interfaces:**
- Consumes: Task 2 (`Tp2Comm::open_rdma`, `RdmaMailbox`), Task 3 (`ClusterMaster`, `ClusterConn`, `PeerSpec`, `run_worker`)
- Produces:
  - `TpDraftSync::Remote { mailbox: Arc<RdmaMailbox>, is_rank0: bool }` (same public methods: `publish`, `wait`, `publish_post`, `wait_post`, `abort`, `reset`)
  - `TpTokenGate::Remote { mailbox: Arc<RdmaMailbox>, is_rank0: bool }` (reused by all engines in `engine.rs` & `nemochonk_tp.rs`)
  - `Qwen4Cuda::open_single_tp_rank(gguf_path, draft_path, ctx_len, chunk, kv_q8, ple_pref, dev: Device, tp_ep: TpRankEndpoints) -> Result<Self>`
  - `Tp2Qwen4::open_cluster(model_path, draft_path, ctx_len, chunk, kv_q8, ple_pref, n_draft, peer: &PeerSpec) -> Result<Self>`
  - `cuda::engine::run_cluster_worker(listen: &str, oneshot: bool, device: usize) -> Result<()>` (initial handler: `ClusterEngineKind::Qwen4Gguf`)

- [ ] **Step 1: Add `TpDraftSync::Remote` & `TpTokenGate::Remote` + unit tests**

Write unit tests in `crates/cuda/src/qwen4.rs` (`#[cfg(test)]`) and `crates/cuda/src/engine.rs` verifying `TpDraftSync::Remote` and `TpTokenGate::Remote` round-trip over a loopback `RdmaMailbox` and unblock cleanly on `abort()`.
Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --lib tp_draft_sync_remote -- --test-threads=1`
Expected: FAIL before implementation, PASS after Step 2.

- [ ] **Step 2: Implement `Qwen4Cuda::open_single_tp_rank`, `Tp2Qwen4::open_cluster`, `worker` Qwen4 handler, and `perf_qwen4 --peer`**

- Refactor `Qwen4Cuda::open_tp2_with_slots` so both local (`Tp2Comm::open_auto`) and cluster (`Tp2Comm::open_rdma`) share `open_single_tp_rank` without duplicating weight/KV/MTP setup.
- Abstract `Tp2Qwen4`'s rank-1 command sender (`Q4Rank1Link::Local { tx, rx, worker, done }` vs `Q4Rank1Link::Remote(ClusterMaster)`) using `serde` `Q4Rank1Cmd` / `Q4Rank1Ack` (with raw trailing binary blob for `PrefillMm` / `EvalLogitsMm` `EncodedImage` embeddings so GGUF Qwen4 vision works across 2 nodes!).
- Wire `CudaEngine::open_auto` / `serve` to pass `peer: Option<&PeerSpec>` into `Tp2Qwen4::open_cluster`, and add `--peer` to `perf_qwen4`.
- Ensure on `Drop` or `SIGTERM` of `Tp2Qwen4`, `Q4Rank1Link::Remote` sends `Shutdown`, aborts `RdmaProxy`, and synchronously waits up to 5 s for `sparky2`'s worker to exit.

- [ ] **Step 3: Build on both `sparky1` and `sparky2` (sync binary to `sparky2`) and verify end-to-end on `Qwen4-35B-A3B-GGUF`**

Run on `sparky1` (using existing `/home/eran/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS/...` on both Sparks):
1. `./target/release/perf_qwen4 --model <qwen4_gguf> --peer sparky2 --ctx 8192 --pp 1024 --n-gen 128 --no-draft` and compare greedy tokens & tok/s against `--tp 1` on `sparky1`.
2. Repeat with MTP (`--n-draft 1`) and DFlash-2 (if drafter present on both Sparks).
3. Start `./target/release/lunatic-local serve <qwen4_gguf> --peer sparky2 --ctx 8192 --port 18080`, test:
   - `GET /v1/models`
   - `POST /v1/chat/completions` (non-streaming + SSE streaming)
   - `POST /v1/decisions` & `POST /v1/systemone`
   - Mid-stream HTTP client disconnect (`curl --max-time 0.5 ...`) followed by a normal request (must succeed cleanly with zero desync!)
   - `SIGTERM` to `serve` → verify `ssh sparky2 'pgrep -af "lunatic-local worker"'` is empty within 5 s!
   - `ssh sparky2 'pkill -9 -f "lunatic-local worker"'` during a request → verify `serve` on `sparky1` exits non-zero within 5 s without wedging the GPU!

- [ ] **Step 4: Commit**

```bash
git add crates/cuda/src/qwen4.rs crates/cuda/src/engine.rs crates/serve/src/lib.rs crates/cli/src/main.rs crates/cli/src/bin/perf_qwen4.rs
git commit -m "cuda/serve: add 2-node RDMA TP=2 vertical slice for Qwen4 GGUF"
```

---

### Task 5: `Qwen3.5 / 3.6 / 3.8` (GGUF + HF `NVFP4`, incl. `122B-A10B`) & `Qwen4 HF` (Phase 2a)

**Files:**
- Modify: `crates/cuda/src/qwen35.rs`, `crates/cuda/src/qwen4_runner.rs`, `crates/cuda/src/engine.rs`, `crates/serve/src/lib.rs`, `crates/cli/src/bin/perf_qwen35.rs`

**Interfaces:**
- Consumes: Task 2 (`Tp2Comm::open_rdma`, `RdmaMailbox`), Task 3 (`ClusterMaster`), Task 4 (`TpDraftSync::Remote`, `TpTokenGate::Remote`, `run_cluster_worker`)
- Produces:
  - `TpQ35TreeSync::Remote { mailbox: Arc<RdmaMailbox>, is_rank0: bool }`
  - `Qwen35Cuda::open_single_tp_rank(...) -> Result<Self>` and `Tp2Qwen35::open_cluster(...) -> Result<Self>` (covers both GGUF + HF `NVFP4` via `qwen35_hf`, including GGUF `PrefillMm`/`EvalLogitsMm` embedding forwarding)
  - `Qwen4Cuda (qwen4_runner)::open_single_tp_rank(...) -> Result<Self>` and `Tp2Qwen4Hf::open_cluster(...) -> Result<Self>`
  - Worker handlers for `ClusterEngineKind::Qwen35` and `ClusterEngineKind::Qwen4Hf`.

- [ ] **Step 1: Add `TpQ35TreeSync::Remote` unit test**

Verify `Q35TreeStepMsg` (`M1`, `Linear`, `DraftTree`) and `Q35TreePostMsg` round-trip cleanly over loopback `RdmaMailbox` and handle `abort()`.
Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --lib tp_q35_tree_sync_remote -- --test-threads=1`
Expected: FAIL before implementation, PASS after Step 2.

- [ ] **Step 2: Implement `Tp2Qwen35::open_cluster`, `Tp2Qwen4Hf::open_cluster`, worker handlers, and `perf_qwen35 --peer`**

- Refactor `Qwen35Cuda::open_tp2_with_slots` and `qwen4_runner::Qwen4Cuda::open_tp2` to call `open_single_tp_rank`.
- Add `Q35Rank1Link::Remote` (including binary blob framing for GGUF `PrefillMm`/`EvalLogitsMm`) and `Q4HfRank1Link::Remote` in `engine.rs`.
- Wire `serve` (`Qwen4HfTp2`, `Qwen35Tp2`) and `perf_qwen35 --peer`.

- [ ] **Step 3: Verify on `sparky1` + `sparky2` (including `Qwen3.5-122B-A10B-NVFP4` or `Qwen3.6-35B-A3B-NVFP4` + `Qwen4-35B-A3B-NVFP4`)**

- Sync test checkpoint(s) as needed (or copy `Qwen3.6-35B-A3B-NVFP4` / `Qwen3.5-122B-A10B-NVFP4` / `Qwen4-35B-A3B-NVFP4` over the 200GbE link to `sparky2`!) and run `perf_qwen35 --peer sparky2 --verify-mtp-parity` and `serve --peer sparky2` smoke checks.
- Run `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`.

- [ ] **Step 4: Commit**

```bash
git add crates/cuda/src/qwen35.rs crates/cuda/src/qwen4_runner.rs crates/cuda/src/engine.rs crates/serve/src/lib.rs crates/cli/src/bin/perf_qwen35.rs
git commit -m "cuda/serve: add 2-node RDMA TP=2 support for Qwen3.5/3.6/3.8 and Qwen4 HF"
```

---

### Task 6: `Flint v1.1`, `Inkling-2-Mini`, & `NemoChonk-95B` (Phase 2b)

**Files:**
- Modify: `crates/cuda/cu/nemochonk_ops.cu`
- Modify: `crates/cuda/src/flint.rs`, `crates/cuda/src/runner.rs`, `crates/cuda/src/nemochonk_tp.rs`, `crates/cuda/src/engine.rs`, `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/bin/perf_flint.rs`, `crates/cli/src/bin/perf_inkling.rs`, `crates/cli/src/bin/perf_nemochonk.rs`

**Interfaces:**
- Consumes: Task 2 (`Tp2Comm::open_rdma`, `RdmaMailbox`), Task 3 (`ClusterMaster`), Task 4 (`TpTokenGate::Remote`, `run_cluster_worker`)
- Produces:
  - `nemochonk_ops.cu`: `nc_dsa_topk_merge` TP=2 branch writes `rem_flag[1]` descriptor (`region_id = 0`, exact topk bytes) and breaks on `UINT64_MAX`, with `0` spills on `sm_121a`.
  - `TpInklingDraftSync::Remote { mailbox: Arc<RdmaMailbox>, is_rank0: bool }`
  - `Tp2Flint::open_cluster`, `TpNInkling::open_cluster`, `NemoChonkTp::open_cluster` + worker handlers (`ClusterEngineKind::{Flint, Inkling, NemoChonk}`).

- [ ] **Step 1: Update `crates/cuda/cu/nemochonk_ops.cu` and verify 0 `ptxas` spills on `sm_121a`**

Run: `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v crates/cuda/cu/nemochonk_ops.cu -o /tmp/nemochonk_ops.cubin 2>&1 | grep -E 'spill|error'`
Expected: `0 bytes spill stores, 0 bytes spill loads`, zero errors.

- [ ] **Step 2: Add `TpInklingDraftSync::Remote` unit test + implement `Flint`, `Inkling`, and `NemoChonk` cluster paths**

- Verify `TpInklingDraftSync::Remote` round-trip & abort over loopback `RdmaMailbox`.
- Wire `Tp2Flint::open_cluster` (including `DFlash-2`), `TpNInkling::open_cluster` (GGUF + HF, including `PrefillMm`/`EvalLogitsMm` binary blob forwarding), and `NemoChonkTp::open_cluster` (consolidated HF + GGUF, reusing `NemoChonkCuda::open_rank` / `open_rank_gguf` which already take a single `TpRankEndpoints`!).
- Add `--peer` to `perf_flint`, `perf_inkling`, and `perf_nemochonk`.

- [ ] **Step 3: Verify parity & multi-arch build**

- Run `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`.
- Run toy-checkpoint loopback/2-node parity tests for `Flint`, `Inkling`, and `NemoChonk`, plus live 2-Spark run on `flint-gb10` (already on `sparky1`, sync to `sparky2`).

- [ ] **Step 4: Commit**

```bash
git add crates/cuda/cu/nemochonk_ops.cu crates/cuda/src/flint.rs crates/cuda/src/runner.rs crates/cuda/src/nemochonk_tp.rs crates/cuda/src/engine.rs crates/serve/src/lib.rs crates/cli/src/bin/perf_flint.rs crates/cli/src/bin/perf_inkling.rs crates/cli/src/bin/perf_nemochonk.rs
git commit -m "cuda/serve: add 2-node RDMA TP=2 support for Flint, Inkling-2-Mini, and NemoChonk"
```

---

### Task 7: `GlimmerTpEndpoints` RDMA Adapter — `Muse Glimmer 1.5` & `Nemotron-H` (Phase 3a)

**Files:**
- Modify: `crates/cuda/cu/glimmer_q4k_ops.cu`
- Modify: `crates/cuda/src/glimmer_q4k.rs`, `crates/cuda/src/glimmer.rs`, `crates/cuda/src/nemotron_h_runner.rs`, `crates/cuda/src/engine.rs`, `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/bin/perf_glimmer.rs`, `crates/cli/src/bin/perf_glimmer_cuda.rs`, `crates/cli/src/bin/perf_nemotron.rs`

**Interfaces:**
- Consumes: Task 1 (`RdmaHostBuffer`, `RdmaRail`), Task 2 (`RdmaProxy`, `RdmaMailbox`), Task 3 (`ClusterMaster`), Task 4 (`run_cluster_worker`)
- Produces:
  - `glimmer_q4k_ops.cu`: `tpn_push_sum_f32`, `tpn_push_sum_bf16`, `tpn_vocab_argmax`, `tpn_vocab_argmax_parts`, `tpn_bulk_release`, `tpn_bulk_release_wait` write `rem_flag[1]` descriptor (`region_id = 0` inbox / `1` pkt / `2` bulk_inbox) and exit on `UINT64_MAX`, with `0` spills on `sm_121a`.
  - `GlimmerTpComm::open_rdma(ctx: &Context, rank: usize, small_slot_elems: usize, bulk_slot_elems: usize, syncs_per_step: i32, exchange: ...) -> Result<(Self, Arc<RdmaMailbox>)>` (reusing `RdmaProxy` with `GlimmerTpEndpoints`'s `[slot * 2 + rank]` layout where `slot * 2 + own_rank` is local TX and `slot * 2 + peer_rank` is local RX!).
  - `GlimmerCuda::open_cluster`, `TpNGlimmer::open_cluster`, `NemotronHRunner::open_cluster` + worker handlers (`ClusterEngineKind::{Glimmer, GlimmerQ4k, NemotronH}`).

- [ ] **Step 1: Update `crates/cuda/cu/glimmer_q4k_ops.cu` and verify 0 `ptxas` spills on `sm_121a`**

Run: `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v crates/cuda/cu/glimmer_q4k_ops.cu -o /tmp/glimmer_q4k_ops.cubin 2>&1 | grep -E 'spill|error'`
Expected: `0 bytes spill stores, 0 bytes spill loads`, zero errors.

- [ ] **Step 2: Write loopback test for `GlimmerTpComm::open_rdma` (`tpn_push_sum_f32`, `tpn_push_sum_bf16`, `tpn_vocab_argmax`, `tpn_bulk_release_wait`)**

Add test in `crates/cuda/tests/rdma_tp2_bench.rs` verifying all 4 `GlimmerTpEndpoints` collectives + `UINT64_MAX` abort over dual-rail loopback RDMA.
Run: `cargo test --release --locked --no-default-features --features cuda -p cuda --test rdma_tp2_bench glimmer_tp_rdma -- --test-threads=1`
Expected: FAIL before Step 3, PASS after Step 3.

- [ ] **Step 3: Implement `GlimmerTpComm::open_rdma`, `GlimmerCuda::open_cluster`, `TpNGlimmer::open_cluster`, `NemotronHRunner::open_cluster`, and CLI `--peer`**

- For `GlimmerCuda` DFlash-2 tree verification (`Tree-16`/`Tree-32`), sync tree parents / draft tokens Rank 0 → Rank 1 over `RdmaMailbox`.
- For `TpNGlimmer` (`Q4_K`/`Q8_0`), forward `PrefillMm` `EncodedImage` embeddings over `ClusterConn` binary blob (preserving its existing `TP=2` vision path); leave `GlimmerCuda` NVFP4/HF text-only on `TP=2` per spec.
- Wire `NemotronHRunner::open_cluster` (covers Nano-4B, Lightning-30B, Super-120B, including MTP) and add `--peer` to `perf_glimmer`, `perf_glimmer_cuda`, `perf_nemotron`.

- [ ] **Step 4: Verify on `sparky1` + `sparky2` with `Muse-Glimmer-1.5-30B-NVFP4` and toy `Nemotron-H`**

- Run `glimmer_tp_rdma` loopback test + live 2-Spark `perf_glimmer --model <glimmer_nvfp4> --peer sparky2 --gpu-parity` and `serve --peer sparky2` smoke check.
- Run `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`.

- [ ] **Step 5: Commit**

```bash
git add crates/cuda/cu/glimmer_q4k_ops.cu crates/cuda/src/glimmer_q4k.rs crates/cuda/src/glimmer.rs crates/cuda/src/nemotron_h_runner.rs crates/cuda/src/engine.rs crates/serve/src/lib.rs crates/cli/src/bin/perf_glimmer.rs crates/cli/src/bin/perf_glimmer_cuda.rs crates/cli/src/bin/perf_nemotron.rs crates/cuda/tests/rdma_tp2_bench.rs
git commit -m "cuda/serve: add 2-node RDMA TP=2 support for Muse Glimmer 1.5 and Nemotron-H"
```

---

### Task 8: `Neutrino-2` 2-Node `TP=2` (Phase 3b)

**Files:**
- Modify: `crates/cuda/cu/neutrino_ops.cu`
- Modify: `crates/cuda/src/neutrino.rs`, `crates/cuda/src/engine.rs`, `crates/serve/src/lib.rs`
- Modify: `crates/cli/src/bin/perf_neutrino.rs`

**Interfaces:**
- Consumes: Task 1 (`RdmaHostBuffer`, `RdmaRail`), Task 2 (`RdmaProxy`, `RdmaMailbox`), Task 3 (`ClusterMaster`), Task 4 (`run_cluster_worker`)
- Produces:
  - `neutrino_ops.cu`: 4-slot exchange kernel writes `rem_flag[1]` descriptor and exits on `UINT64_MAX`, with `0` spills on `sm_121a`.
  - `NeutrinoCuda::open_cluster(dir: &Path, draft: Option<&Path>, ctx_len: usize, peer: &PeerSpec) -> Result<Self>` + worker handler `ClusterEngineKind::Neutrino`.

- [ ] **Step 1: Update `crates/cuda/cu/neutrino_ops.cu` and verify 0 `ptxas` spills on `sm_121a`**

Run: `nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v crates/cuda/cu/neutrino_ops.cu -o /tmp/neutrino_ops.cubin 2>&1 | grep -E 'spill|error'`
Expected: `0 bytes spill stores, 0 bytes spill loads`, zero errors.

- [ ] **Step 2: Implement `NeutrinoCuda::open_cluster`, worker handler, and `perf_neutrino --peer` + unit parity check**

- Reuse `RdmaProxy` for Neutrino's 4-slot host-mapped exchange ring (same `HostMappedBuffer` layout) and `ClusterMaster` for Rank 1 control (`Reset`, `Prefill`, `Step`, `Generate`, `Shutdown`).
- Verify synthetic `Neutrino-2` loopback RDMA `TP=2` parity vs `TP=1` (and multi-arch workspace check).

- [ ] **Step 3: Commit**

```bash
git add crates/cuda/cu/neutrino_ops.cu crates/cuda/src/neutrino.rs crates/cuda/src/engine.rs crates/serve/src/lib.rs crates/cli/src/bin/perf_neutrino.rs
git commit -m "cuda/serve: add 2-node RDMA TP=2 support for Neutrino-2"
```

---

### Task 9: `catalog.rs`, `probe.rs --peer`, `proxy` Allowlist, Docs & Recipe (Phase 4)

**Files:**
- Modify: `crates/cli/src/catalog.rs`, `crates/cli/src/probe.rs`, `crates/cli/src/proxy/config.rs`, `crates/cli/src/main.rs`
- Modify: `AGENTS.md`
- Create: `recipes/dgx-spark-cluster/README.md`

**Interfaces:**
- Consumes: Task 1 (`discover_roce_rails`), Task 3 (`PeerSpec`, `ClusterConn`)
- Produces:
  - `nvidia-dgx-spark` target in `catalog.rs` with `tp_modes: &[1, 2]` and updated summary.
  - `lunatic-local probe --peer <host> [--json]` querying local + remote GB10 UMA and active RoCEv2 rails to compute 2-node (`256 GiB`) `TP=2` fit rows.
  - `--peer` allowed in `crates/cli/src/proxy/config.rs` with validation rejecting `--peer` alongside `--tp 1`, `--tp 4`, `--pp > 1`, or `--slots > 1`.

- [ ] **Step 1: Write failing unit tests in `crates/cli/src/catalog.rs` and `crates/cli/src/proxy/config.rs`**

Tests to include:
1. `dgx_spark_catalog_advertises_tp1_and_tp2`: asserts `nvidia-dgx-spark` has `tp_modes == &[1, 2]` and `qwen35moe` / `qwen4exp` / `nemochonk` / `muse-glimmer` / `nemotron_h_moe` / `flint` / `inkling2_loop` / `neutrino2` support `TP=2` while `dory2` / `hunyuan-dense` / `mistral3` stay `TP=1`.
2. `proxy_config_accepts_peer_and_rejects_invalid_combinations`: verifies `args: ["--peer", "sparky2"]` passes `--check`, while `args: ["--peer", "sparky2", "--tp", "1"]` and `args: ["--peer", "sparky2", "--pp", "2"]` fail with clear diagnostics.

- [ ] **Step 2: Run tests to verify they fail**

Run: `cargo test --release --locked --no-default-features --features cuda -p lunatic-local --lib`
Expected: FAIL on the two new tests.

- [ ] **Step 3: Implement `catalog.rs`, `probe.rs --peer`, `proxy/config.rs`, `AGENTS.md`, and `recipes/dgx-spark-cluster/README.md`**

- Update `crates/cli/src/catalog.rs` (`nvidia-dgx-spark` `tp_modes: &[1, 2]`, verify existing catalog unit tests stay green).
- Add `--peer <host>` handling in `crates/cli/src/probe.rs` (running `ssh -o BatchMode=yes <host> <exe> probe --json` or querying local/peer UMA + RoCEv2 link speed, combining `gpu_count = 2`, `tp_max = 2`, per-node UMA = `min(local_uma, peer_uma)`).
- Add `"--peer"` (arity 1) to `crates/cli/src/proxy/config.rs` allowlist + validation rule for `--tp`/`--pp`/`--slots`.
- Document the 2-Spark setup, `--peer`, `worker`, and measured benchmarks in `recipes/dgx-spark-cluster/README.md` and add a concise pointer in `AGENTS.md`.

- [ ] **Step 4: Run full verification suite**

Run:
1. `CUDA_ARCHS=sm_120a,sm_86,sm_121a cargo check --locked --no-default-features --features cuda --workspace`
2. `for f in tp_comm.cu glimmer_q4k_ops.cu nemochonk_ops.cu neutrino_ops.cu; do nvcc -arch=sm_121a -cubin -O3 -std=c++17 -I crates/cuda/cu -Xptxas=-v "crates/cuda/cu/$f" -o "/tmp/$f.cubin" 2>&1 | grep -E 'spill|error'; done`
3. `cargo test --release --locked --no-default-features --features cuda -p cuda --lib --test rdma_transport --test rdma_tp2_bench --test cluster_control -- --test-threads=1`
4. `cargo test --release --locked --no-default-features --features cuda -p lunatic-local --lib`
5. `./target/release/lunatic-local probe --peer sparky2 --json`
Expected: All checks and tests PASS, `0` `ptxas` spills across all 4 `.cu` files, `probe --peer sparky2` reports 2× GB10 256 GiB UMA cluster.

- [ ] **Step 5: Commit**

```bash
git add crates/cli/src/catalog.rs crates/cli/src/probe.rs crates/cli/src/proxy/config.rs crates/cli/src/main.rs AGENTS.md recipes/dgx-spark-cluster/README.md
git commit -m "cli/docs: add 2-node DGX Spark catalog/probe/proxy support and cluster recipe"
```
